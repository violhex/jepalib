"""Predictor of hidden token representations."""

from collections.abc import MutableMapping
from typing import Any, cast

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

    def __init__(
        self,
        config: TransformerConfig,
        *,
        encoder_dim: int,
        positions: Tensor,
        num_mask_tokens: int = 1,
        zero_init_mask_tokens: bool = False,
    ) -> None:
        """Initialize the projections, mask token, position embedding, and Transformer blocks.

        Args:
            config: Size of the Transformer.
            encoder_dim: Dimension of the encoder's tokens.
            positions: Position embeddings of every token with shape (1, N, config.embed_dim).
            num_mask_tokens: Number of learned mask tokens, one for each kind of mask.
            zero_init_mask_tokens: Whether the mask tokens start at zero instead of at random.
        """
        super().__init__()
        self.input_proj = nn.Linear(encoder_dim, config.embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(num_mask_tokens, 1, config.embed_dim))
        if not zero_init_mask_tokens:
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(positions, requires_grad=False)
        self.blocks = build_blocks(config)
        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.output_proj = nn.Linear(config.embed_dim, encoder_dim)

        self.apply(init_weights)
        rescale_residuals(self.blocks)
        cast(Any, self).register_load_state_dict_pre_hook(_share_mask_token)

    def forward(
        self,
        context_tokens: Tensor,
        context_ids: Tensor,
        target_ids: Tensor,
        mask_index: int = 0,
    ) -> Tensor:
        """Predict the target encoder's representations at the target positions.

        Args:
            context_tokens: Context encoder output with shape (B, Nc, encoder_dim).
            context_ids: Positions of the context tokens with shape (B, Nc).
            target_ids: Positions of the target tokens with shape (B, Nt).
            mask_index: Index of the mask token that stands for the target tokens.

        Returns:
            Predicted representations with shape (B, Nt, encoder_dim).
        """
        positions = self.pos_embed.expand(context_tokens.shape[0], -1, -1)
        context = self.input_proj(context_tokens) + gather_tokens(positions, context_ids)
        targets = self.mask_token[mask_index] + gather_tokens(positions, target_ids)

        tokens = torch.cat([context, targets], dim=1)
        for block in self.blocks:
            tokens = block(tokens)

        num_context = context_ids.shape[1]
        return self.output_proj(self.norm(tokens)[:, num_context:])


def _share_mask_token(
    module: nn.Module, state_dict: MutableMapping[str, Tensor], prefix: str, *_: object
) -> None:
    """Give every mask token the value of the only one in an older checkpoint.

    Args:
        module: Predictor that is about to load.
        state_dict: Weights to load, changed in place.
        prefix: Text before the names of the predictor's weights.
        *_: Other arguments that PyTorch passes to the hook.
    """
    name = f"{prefix}mask_token"
    expected = module.get_parameter("mask_token").shape
    if name in state_dict and state_dict[name].shape[0] == 1 < expected[0]:
        state_dict[name] = state_dict[name].expand(expected)
