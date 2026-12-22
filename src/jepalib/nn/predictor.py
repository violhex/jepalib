"""Predictor of hidden token representations."""

import torch
from torch import Tensor, nn

from jepalib.nn.tokens import gather_tokens
from jepalib.nn.transformer import (
    TransformerConfig,
    build_blocks,
    init_weights,
    rescale_residuals,
)


class Predictor(nn.Module):
    """Narrow Transformer that predicts target representations from context tokens."""

    def __init__(self, config: TransformerConfig, *, encoder_dim: int, positions: Tensor) -> None:
        """Initialize the projections, mask token, position embedding, and Transformer blocks.

        Args:
            config: Size of the Transformer.
            encoder_dim: Dimension of the encoder's tokens.
            positions: Position embeddings of every token with shape (1, N, config.embed_dim).
        """
        super().__init__()
        self.input_proj = nn.Linear(encoder_dim, config.embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(positions, requires_grad=False)
        self.blocks = build_blocks(config)
        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.output_proj = nn.Linear(config.embed_dim, encoder_dim)

        self.apply(init_weights)
        rescale_residuals(self.blocks)

    def forward(self, context_tokens: Tensor, context_ids: Tensor, target_ids: Tensor) -> Tensor:
        """Predict the target encoder's representations at the target positions.

        Args:
            context_tokens: Context encoder output with shape (B, Nc, encoder_dim).
            context_ids: Positions of the context tokens with shape (B, Nc).
            target_ids: Positions of the target tokens with shape (B, Nt).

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
