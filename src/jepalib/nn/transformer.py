"""Pre-norm Transformer blocks."""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

EXECUTION_ONLY = "execution_only"
"""Marks configuration fields that change how a model is computed, but not which model it is."""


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
        drop_path: Probability that the last block skips a residual layer for a sample while
            training. It grows linearly from zero at the first block.
        fused_attention: Whether to use PyTorch's fused scaled dot-product attention.
        checkpoint_activations: Whether to recompute the activations of every block in the backward
            pass instead of keeping them. Training is slower, takes far less memory, and gives the
            same result.
    """

    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    attn_p: float = 0.0
    proj_p: float = 0.0
    mlp_p: float = 0.0
    drop_path: float = 0.0
    fused_attention: bool = field(default=True, metadata={EXECUTION_ONLY: True})
    checkpoint_activations: bool = field(default=False, metadata={EXECUTION_ONLY: True})

    def __post_init__(self) -> None:
        """Validate the dimensions."""
        if min(self.embed_dim, self.depth, self.num_heads) < 1:
            raise ValueError("embed_dim, depth, and num_heads must be positive")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError(f"drop_path must be at least 0 and below 1, got {self.drop_path}")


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


class DropPath(nn.Module):
    """Stochastic depth, which removes a residual layer from random samples of a batch.

    Reference: https://arxiv.org/abs/1603.09382
    """

    def __init__(self, p: float) -> None:
        """Initialize the layer.

        Args:
            p: Probability of removing the residual of a sample.
        """
        super().__init__()
        self.p = p

    def forward(self, residual: Tensor) -> Tensor:
        """Remove the residual of random samples while training.

        Args:
            residual: Output of a residual layer with shape (B, N, D).

        Returns:
            The residual, rescaled so that its expected value does not change.
        """
        if not self.training or self.p == 0.0:
            return residual
        keep = 1.0 - self.p
        kept = residual.new_empty(residual.shape[0], 1, 1).bernoulli_(keep)
        return residual * kept / keep


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with residual attention and MLP layers."""

    def __init__(self, config: TransformerConfig, drop_path: float = 0.0) -> None:
        """Initialize the attention, MLP, and normalization layers.

        Args:
            config: Configuration of the Transformer.
            drop_path: Probability of skipping a residual layer for a sample while training.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.attn = SelfAttention(config)
        self.norm2 = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.mlp = MLP(config)
        self.drop_path = DropPath(drop_path)
        self.checkpoint_activations = config.checkpoint_activations

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply the residual attention and MLP layers.

        Args:
            tokens: Input tokens with shape (B, N, D).

        Returns:
            Transformed tokens with shape (B, N, D).
        """
        if self.checkpoint_activations and torch.is_grad_enabled():
            return checkpoint(self._add_residuals, tokens, use_reentrant=False)
        return self._add_residuals(tokens)

    def _add_residuals(self, tokens: Tensor) -> Tensor:
        """Add the output of the attention and MLP layers to the tokens.

        Args:
            tokens: Input tokens with shape (B, N, D).

        Returns:
            Transformed tokens with shape (B, N, D).
        """
        tokens = tokens + self.drop_path(self.attn(self.norm1(tokens)))
        return tokens + self.drop_path(self.mlp(self.norm2(tokens)))


def build_blocks(config: TransformerConfig) -> nn.ModuleList:
    """Build a stack of Transformer blocks.

    Args:
        config: Configuration of the Transformer.

    Returns:
        The blocks in order.
    """
    last = max(config.depth - 1, 1)
    return nn.ModuleList(
        [TransformerBlock(config, config.drop_path * layer / last) for layer in range(config.depth)]
    )


def run_blocks(blocks: nn.ModuleList, norm: nn.Module, tokens: Tensor, num_layers: int) -> Tensor:
    """Apply Transformer blocks and collect the normalized output of the last ones.

    Args:
        blocks: Transformer blocks in order.
        norm: Normalization applied to every collected output.
        tokens: Input tokens with shape (B, N, D).
        num_layers: Number of blocks at the end whose outputs are collected.

    Returns:
        The collected outputs, concatenated in order, with shape (B, N, num_layers * D).

    Raises:
        ValueError: If there are fewer than num_layers blocks.
    """
    if not 1 <= num_layers <= len(blocks):
        raise ValueError(f"num_layers must be between 1 and {len(blocks)}, got {num_layers}")

    outputs = []
    for index, block in enumerate(blocks):
        tokens = block(tokens)
        if index >= len(blocks) - num_layers:
            outputs.append(norm(tokens))
    return torch.cat(outputs, dim=-1)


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
