"""LeJEPA model.

Reference: https://arxiv.org/abs/2511.08544
"""

from typing import override

import torch
from torch import Tensor, nn

from jepalib.base import JEPAModel
from jepalib.evaluation import collapse_metrics
from jepalib.nn import ClassTokenTransformer, VisionTransformer, init_weights
from jepalib.variants.lejepa.config import LeJEPAConfig, ProjectorConfig
from jepalib.variants.lejepa.views import LeJEPABatch


def build_projector(input_dim: int, config: ProjectorConfig) -> nn.Sequential:
    """Build the MLP that maps image features to embeddings.

    Args:
        input_dim: Dimension of the image features.
        config: Size of the projector.

    Returns:
        Linear layers with batch normalization and ReLU between them.
    """
    layers: list[nn.Module] = []
    for _ in range(config.num_layers - 1):
        layers += [
            nn.Linear(input_dim, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(inplace=True),
        ]
        input_dim = config.hidden_dim
    layers.append(nn.Linear(input_dim, config.output_dim))
    return nn.Sequential(*layers)


class LeJEPA(JEPAModel):
    """Joint embedding predictive architecture regularized toward a Gaussian.

    Every crop of an image is pulled toward the mean embedding of its large crops. SIGReg keeps the
    embeddings from collapsing, so there is no target encoder, stop-gradient, or predictor.

    Attributes:
        config: Configuration of the model.
        encoder: Vision Transformer meant for downstream use.
        class_head: Linear layer that turns the class token into image features, or None if the
            features are the mean of the patches.
        projector: MLP whose output the loss acts on.
        direction_seed: Seed of the next SIGReg directions, saved so that a resumed run continues
            the sequence.
    """

    direction_seed: Tensor

    def __init__(self, config: LeJEPAConfig | None = None) -> None:
        """Initialize the encoder and projector.

        Args:
            config: Configuration of the model, or None for ViT-B/16 at 224x224.
        """
        super().__init__()
        self.config = config if config is not None else LeJEPAConfig()
        class_token_dim = self.config.class_token_dim
        encoder_type = VisionTransformer if class_token_dim is None else ClassTokenTransformer
        self.encoder = encoder_type(
            self.config.encoder,
            grid_size=self.config.grid_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
        )
        feature_dim = self.config.encoder.embed_dim
        self.class_head: nn.Linear | None = None
        if class_token_dim is not None:
            self.class_head = nn.Linear(feature_dim, class_token_dim)
            self.class_head.apply(init_weights)
            feature_dim = class_token_dim
        self.projector = build_projector(feature_dim, self.config.projector)
        self.register_buffer("direction_seed", torch.zeros((), dtype=torch.int64))
        self._metrics: dict[str, Tensor] = {}

    @override
    def forward(self, batch: LeJEPABatch) -> Tensor:
        """Compute the weighted sum of the prediction loss and SIGReg.

        Args:
            batch: Large and small crops of every image.

        Returns:
            The scalar loss.
        """
        embeddings = self.embed(batch).float()
        targets = embeddings[: batch.large.shape[1]].mean(0)
        prediction_loss = (targets - embeddings).square().mean()
        sigreg = self.config.sigreg(embeddings, seed=int(self.direction_seed.item()))

        self._metrics = {
            "prediction_loss": prediction_loss.detach(),
            "sigreg": sigreg.detach(),
            **collapse_metrics(embeddings.transpose(0, 1)),
        }
        weight = self.config.sigreg_weight
        return (1.0 - weight) * prediction_loss + weight * sigreg

    def embed(self, batch: LeJEPABatch) -> Tensor:
        """Compute the projector output of every crop.

        Args:
            batch: Large and small crops of every image.

        Returns:
            Embeddings with shape (V, B, K), large crops first.
        """
        batch_size = batch.large.shape[0]
        crops = [batch.large] if batch.small is None else [batch.large, batch.small]
        features = [self.encode(views.transpose(0, 1).flatten(0, 1)).mean(1) for views in crops]
        return self.projector(torch.cat(features)).unflatten(0, (-1, batch_size))

    @override
    def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete images.

        Args:
            images: Images with shape (B, C, H, W).
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Patch representations with shape (B, N, num_layers * D), before the projector. With a
            class token, the image features as a single token with shape (B, 1, class_token_dim).

        Raises:
            ValueError: If several layers are requested from a model with a class token.
        """
        return self.summarize_tokens(self.encode_tokens(images, num_layers))

    @override
    def encode_tokens(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete images into every token that the encoder puts out.

        Args:
            images: Images with shape (B, C, H, W).
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Token representations with shape (B, N, num_layers * D). A class token comes before the
            patches.

        Raises:
            ValueError: If several layers are requested from a model with a class token.
        """
        self.check_feature_layers(num_layers)
        return self.encoder(images, num_layers=num_layers)

    @override
    def summarize_tokens(self, tokens: Tensor) -> Tensor:
        """Reduce the tokens to the image features of a model with a class token.

        Args:
            tokens: Output of encode_tokens.

        Returns:
            The projected class token with shape (B, 1, class_token_dim), or the patch tokens
            unchanged without a class token.
        """
        return tokens if self.class_head is None else self.class_head(tokens[:, :1])

    @override
    def check_feature_layers(self, num_layers: int) -> None:
        """Refuse several layers with a class token, whose head only fits the last one.

        Args:
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Raises:
            ValueError: If several layers are requested from a model with a class token.
        """
        if self.class_head is not None and num_layers != 1:
            raise ValueError(
                "a LeJEPA with a class token only has features of the last layer, got "
                f"feature_layers={num_layers}"
            )

    @override
    def trainable_parameters(self) -> list[nn.Parameter]:
        """List the parameters of the encoder, the class head, and the projector.

        Returns:
            The parameters in a stable order, which optimizer checkpoints rely on.
        """
        head = [] if self.class_head is None else [*self.class_head.parameters()]
        return [*self.encoder.parameters(), *head, *self.projector.parameters()]

    @override
    def on_step_end(self, step: int, total_steps: int) -> dict[str, float]:
        """Move on to new SIGReg directions.

        Args:
            step: Index of the optimizer step that just ran.
            total_steps: Number of optimizer steps that the schedules are stretched over.

        Returns:
            Both loss terms, and the collapse metrics of the embeddings. SIGReg pushes their
            standard deviation toward one.
        """
        self.direction_seed += 1
        return {name: value.item() for name, value in self._metrics.items()}
