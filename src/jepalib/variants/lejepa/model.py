"""LeJEPA model.

Reference: https://arxiv.org/abs/2511.08544
"""

from typing import override

import torch
from torch import Tensor, nn

from jepalib.base import JEPAModel
from jepalib.evaluation import collapse_metrics
from jepalib.nn import VisionTransformer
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
        self.encoder = VisionTransformer(
            self.config.encoder,
            grid_size=self.config.grid_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
        )
        self.projector = build_projector(self.config.encoder.embed_dim, self.config.projector)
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
        features = [self.encoder(views.transpose(0, 1).flatten(0, 1)).mean(1) for views in crops]
        return self.projector(torch.cat(features)).unflatten(0, (-1, batch_size))

    @override
    def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete images.

        Args:
            images: Images with shape (B, C, H, W).
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Patch representations with shape (B, N, num_layers * D), before the projector.
        """
        return self.encoder(images, num_layers=num_layers)

    @override
    def trainable_parameters(self) -> list[nn.Parameter]:
        """List the parameters of the encoder and the projector.

        Returns:
            The parameters in a stable order, which optimizer checkpoints rely on.
        """
        return [*self.encoder.parameters(), *self.projector.parameters()]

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
