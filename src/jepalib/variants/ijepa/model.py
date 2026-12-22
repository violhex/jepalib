"""I-JEPA model.

Reference: https://arxiv.org/abs/2301.08243
"""

from collections.abc import Callable
from typing import Self, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepalib.base import JEPAModel
from jepalib.nn import (
    VisionTransformer,
    build_blocks,
    gather_tokens,
    init_weights,
    rescale_residuals,
    sincos_2d,
)
from jepalib.variants.ijepa.config import IJEPAConfig
from jepalib.variants.ijepa.masking import IJEPABatch

type Distance = Callable[[Tensor, Tensor], Tensor]


class Predictor(nn.Module):
    """Narrow Vision Transformer that predicts target representations from context tokens."""

    def __init__(self, config: IJEPAConfig) -> None:
        """Initialize the projections, mask token, position embedding, and Transformer blocks.

        Args:
            config: Configuration of I-JEPA.
        """
        super().__init__()
        encoder_dim = config.encoder.embed_dim
        embed_dim = config.predictor.embed_dim
        self.input_proj = nn.Linear(encoder_dim, embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(sincos_2d(embed_dim, config.grid_size), requires_grad=False)
        self.blocks = build_blocks(config.predictor)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.output_proj = nn.Linear(embed_dim, encoder_dim)

        self.apply(init_weights)
        rescale_residuals(self.blocks)

    def forward(self, context_tokens: Tensor, context_ids: Tensor, target_ids: Tensor) -> Tensor:
        """Predict the target encoder's representations at the target positions.

        Args:
            context_tokens: Context encoder output with shape (B, Nc, encoder_dim).
            context_ids: Indices of the context patches with shape (B, Nc).
            target_ids: Indices of the target patches with shape (B, Nt).

        Returns:
            Predicted representations with shape (B, Nt, encoder_dim).
        """
        positions = self.pos_embed.expand(context_tokens.shape[0], -1, -1)
        context = self.input_proj(context_tokens) + gather_tokens(positions, context_ids)
        targets = self.mask_token + gather_tokens(positions, target_ids)

        tokens = torch.cat([context, targets], dim=1)
        for block in self.blocks:
            tokens = block(tokens)

        num_context = context_ids.shape[1]
        return self.output_proj(self.norm(tokens)[:, num_context:])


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
        self.predictor = Predictor(self.config)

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

        Args:
            batch: Images with their context and target patch indices.

        Returns:
            The scalar loss.
        """
        images, context_ids, target_ids = batch

        with torch.no_grad():
            targets = gather_tokens(self.target_encoder(images), target_ids)

        context_tokens = self.context_encoder(images, context_ids)
        predictions = self.predictor(context_tokens, context_ids, target_ids)
        return self.distance(predictions, targets)

    @override
    def encode(self, images: Tensor) -> Tensor:
        """Encode complete images with the target encoder.

        Args:
            images: Images with shape (B, C, H, W).

        Returns:
            Patch representations with shape (B, N, D).
        """
        return self.target_encoder(images)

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
            total_steps: Number of optimizer steps in the whole run.

        Returns:
            The momentum that was used.
        """
        momentum = self.config.target.momentum(step, total_steps)
        self.config.target.update(self.target_encoder, self.context_encoder, momentum)
        return {"ema_momentum": momentum}
