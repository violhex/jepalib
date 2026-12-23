"""I-JEPA model.

Reference: https://arxiv.org/abs/2301.08243
"""

from collections.abc import Callable
from typing import Self, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepalib.base import JEPAModel
from jepalib.evaluation import collapse_metrics
from jepalib.nn import Predictor, VisionTransformer, gather_tokens, normalize_targets, sincos_2d
from jepalib.variants.ijepa.config import IJEPAConfig
from jepalib.variants.ijepa.masking import IJEPABatch

type Distance = Callable[[Tensor, Tensor], Tensor]


class IJEPA(JEPAModel):
    """Image-based Joint Embedding Predictive Architecture.

    Attributes:
        config: Configuration of the model.
        distance: Function that compares predicted and target representations.
        context_encoder: Encoder trained by gradient descent.
        target_encoder: Moving average of context_encoder that receives no gradients.
        predictor: Narrow Vision Transformer trained by gradient descent.
    """

    def __init__(
        self,
        config: IJEPAConfig | None = None,
        distance: Distance = F.smooth_l1_loss,
    ) -> None:
        """Initialize the context encoder, target encoder, and predictor.

        Args:
            config: Configuration of the model, or None for ViT-B/16 at 224x224.
            distance: Function that maps predicted and target representations to a scalar loss.
        """
        super().__init__()
        self.config = config if config is not None else IJEPAConfig()
        self.distance = distance
        self.context_encoder = VisionTransformer(
            self.config.encoder,
            grid_size=self.config.grid_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
        )
        self.target_encoder = self.config.target.build(self.context_encoder)
        self.predictor = Predictor(
            self.config.predictor,
            encoder_dim=self.config.encoder.embed_dim,
            positions=sincos_2d(self.config.predictor.embed_dim, self.config.grid_size),
        )
        self._metrics: dict[str, Tensor] = {}

    @override
    def train(self, mode: bool = True) -> Self:
        """Set the training mode, keeping the target encoder in evaluation mode.

        Args:
            mode: Whether to enable training mode for the other submodules.

        Returns:
            The model itself.
        """
        super().train(mode)
        self.target_encoder.eval()
        return self

    @override
    def forward(self, batch: IJEPABatch) -> Tensor:
        """Compute the distance between predicted and target representations.

        The targets are normalized once more, without learned weights. Every target block is
        predicted on its own, so the predictor never sees the mask tokens of the other blocks.

        Args:
            batch: Images with their context and target patch indices.

        Returns:
            The scalar loss.
        """
        images, context_ids, target_ids = batch

        with torch.no_grad():
            representations = self.target_encoder(images)
            targets = gather_tokens(normalize_targets(representations), target_ids.flatten(1))
        self._metrics = collapse_metrics(representations)

        context_tokens = self.context_encoder(images, context_ids)
        num_blocks = target_ids.shape[1]
        predictions = self.predictor(
            context_tokens.repeat_interleave(num_blocks, dim=0),
            context_ids.repeat_interleave(num_blocks, dim=0),
            target_ids.flatten(0, 1),
        )
        return self.distance(predictions.float(), targets.reshape_as(predictions))

    @override
    def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete images with the target encoder.

        Args:
            images: Images with shape (B, C, H, W).
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Patch representations with shape (B, N, num_layers * D).
        """
        return self.target_encoder(images, num_layers=num_layers)

    @property
    @override
    def max_feature_layers(self) -> int:
        """Largest num_layers that encode accepts, the depth of the encoder."""
        return self.config.encoder.depth

    @override
    def trainable_parameters(self) -> list[nn.Parameter]:
        """List the parameters of the context encoder and the predictor.

        Returns:
            The parameters in a stable order, which optimizer checkpoints rely on.
        """
        return [*self.context_encoder.parameters(), *self.predictor.parameters()]

    @override
    def on_step_end(self, step: int, total_steps: int) -> dict[str, float]:
        """Move the target encoder toward the context encoder.

        Args:
            step: Index of the optimizer step that just ran.
            total_steps: Number of optimizer steps that the schedules are stretched over.

        Returns:
            The momentum that was used, and the collapse metrics of the target representations.
        """
        momentum = self.config.target.momentum(step, total_steps)
        self.config.target.update(self.target_encoder, self.context_encoder, momentum)
        metrics = {name: value.item() for name, value in self._metrics.items()}
        return {"ema_momentum": momentum, **metrics}
