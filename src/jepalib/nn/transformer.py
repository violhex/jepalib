"""Pre-norm Transformer blocks."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True, slots=True, kw_only=True)
class TransformerConfig:
    """Size and regularization of a Transformer.

    Attributes:
        embed_dim: Dimension of the tokens.
        depth: Number of blocks.
        num_heads: Number of attention heads.
        mlp_ratio: Ratio of the MLP hidden dimension to embed_dim.
        attn_p: Dropout probability of the attention weights.
        proj_p: Dropout probability of the attention output projection.
        mlp_p: Dropout probability of the MLP layers.
        fused_attention: Whether to use PyTorch's fused scaled dot-product attention.
    """

    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    attn_p: float = 0.0
    proj_p: float = 0.0
    mlp_p: float = 0.0
    fused_attention: bool = True

    def __post_init__(self) -> None:
        """Validate the dimensions."""
        if min(self.embed_dim, self.depth, self.num_heads) < 1:
            raise ValueError("embed_dim, depth, and num_heads must be positive")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )


class SelfAttention(nn.Module):
    """Multi-head self-attention layer."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize the attention projections.

        Args:
            config: Configuration of the Transformer.
        """
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attention = config.fused_attention
        self.attn_p = config.attn_p
        self.qkv = nn.Linear(config.embed_dim, config.embed_dim * 3)
        self.attn_drop = nn.Dropout(config.attn_p)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.proj_drop = nn.Dropout(config.proj_p)

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply self-attention to a token sequence.

        Args:
            tokens: Input tokens with shape (B, N, D).

        Returns:
            Attended tokens with shape (B, N, D).
        """
        batch_size, num_tokens, embed_dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        if self.fused_attention:
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.attn_p if self.training else 0.0,
            )
        else:
            weights = (query @ key.transpose(-2, -1)) * self.scale
            attended = self.attn_drop(weights.softmax(dim=-1)) @ value

        attended = attended.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        return self.proj_drop(self.proj(attended))


class MLP(nn.Module):
    """Two-layer feed-forward network."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize the feed-forward layers.

        Args:
            config: Configuration of the Transformer.
        """
        super().__init__()
        hidden_dim = int(config.embed_dim * config.mlp_ratio)
        self.fc1 = nn.Linear(config.embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(config.mlp_p)
        self.fc2 = nn.Linear(hidden_dim, config.embed_dim)
        self.drop2 = nn.Dropout(config.mlp_p)

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply the feed-forward network.

        Args:
            tokens: Input tokens with shape (B, N, D).

        Returns:
            Transformed tokens with shape (B, N, D).
        """
        hidden = self.drop1(self.act(self.fc1(tokens)))
        return self.drop2(self.fc2(hidden))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with residual attention and MLP layers."""

    def __init__(self, config: TransformerConfig) -> None:
        """Initialize the attention, MLP, and normalization layers.

        Args:
            config: Configuration of the Transformer.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.attn = SelfAttention(config)
        self.norm2 = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.mlp = MLP(config)

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply the residual attention and MLP layers.

        Args:
            tokens: Input tokens with shape (B, N, D).

        Returns:
            Transformed tokens with shape (B, N, D).
        """
        tokens = tokens + self.attn(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


def build_blocks(config: TransformerConfig) -> nn.ModuleList:
    """Build a stack of Transformer blocks.

    Args:
        config: Configuration of the Transformer.

    Returns:
        The blocks in order.
    """
    return nn.ModuleList([TransformerBlock(config) for _ in range(config.depth)])


def init_weights(module: nn.Module) -> None:
    """Initialize the weights of one submodule, for use with `nn.Module.apply`.

    Args:
        module: Submodule to initialize in place.
    """
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv3d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


def rescale_residuals(blocks: Iterable[nn.Module]) -> None:
    """Rescale residual projections by 1 / sqrt(2 * layer) to limit representation growth.

    Args:
        blocks: Transformer blocks to rescale in place.
    """
    for layer, module in enumerate(blocks, start=1):
        block = cast(TransformerBlock, module)
        block.attn.proj.weight.data.div_(math.sqrt(2.0 * layer))
        block.mlp.fc2.weight.data.div_(math.sqrt(2.0 * layer))
