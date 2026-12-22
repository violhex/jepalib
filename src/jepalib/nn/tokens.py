"""Token selection."""

import torch
from torch import Tensor


def gather_tokens(tokens: Tensor, ids: Tensor) -> Tensor:
    """Select tokens by position.

    Args:
        tokens: Tokens with shape (B, N, D).
        ids: Token positions with shape (B, K).

    Returns:
        The selected tokens with shape (B, K, D).
    """
    return torch.gather(tokens, 1, ids.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
