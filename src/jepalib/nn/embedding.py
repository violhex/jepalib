"""Patch and position embeddings."""

import torch
from torch import Tensor, nn


class PatchEmbed(nn.Module):
    """Projection of non-overlapping image patches to token embeddings."""

    def __init__(self, patch_size: int, in_channels: int, embed_dim: int) -> None:
        """Initialize the patch projection.

        Args:
            patch_size: Height and width of each square patch in pixels.
            in_channels: Number of input image channels.
            embed_dim: Dimension of the token embeddings.
        """
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: Tensor) -> Tensor:
        """Embed image patches as a token sequence.

        Args:
            images: Images with shape (B, C, H, W).

        Returns:
            Patch tokens with shape (B, N, D).
        """
        return self.proj(images).flatten(2).transpose(1, 2)


class TubeletEmbed(nn.Module):
    """Projection of non-overlapping video tubelets to token embeddings."""

    def __init__(
        self, tubelet_size: int, patch_size: int, in_channels: int, embed_dim: int
    ) -> None:
        """Initialize the tubelet projection.

        Args:
            tubelet_size: Number of frames in each tubelet.
            patch_size: Height and width of each tubelet in pixels.
            in_channels: Number of input video channels.
            embed_dim: Dimension of the token embeddings.
        """
        super().__init__()
        size = (tubelet_size, patch_size, patch_size)
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=size, stride=size)

    def forward(self, clips: Tensor) -> Tensor:
        """Embed video tubelets as a token sequence.

        Args:
            clips: Clips with shape (B, C, T, H, W).

        Returns:
            Tubelet tokens with shape (B, N, D), ordered by time, then height, then width.
        """
        return self.proj(clips).flatten(2).transpose(1, 2)


def sincos_1d(embed_dim: int, positions: Tensor) -> Tensor:
    """Compute 1D sine-cosine position embeddings.

    Args:
        embed_dim: Embedding dimension, which must be even.
        positions: Positions with shape (N,).

    Returns:
        Position embeddings with shape (N, embed_dim).

    Raises:
        ValueError: If embed_dim is odd.
    """
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}")

    freqs = torch.arange(embed_dim // 2, dtype=torch.float32)
    freqs = 1.0 / (10000 ** (freqs / (embed_dim / 2)))
    angles = positions[:, None] * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def sincos_2d(embed_dim: int, grid_size: int) -> Tensor:
    """Compute 2D sine-cosine position embeddings for a square patch grid.

    Args:
        embed_dim: Embedding dimension, which must be divisible by four.
        grid_size: Number of patches along each side of the grid.

    Returns:
        Position embeddings with shape (1, grid_size**2, embed_dim).

    Raises:
        ValueError: If embed_dim is not divisible by four.
    """
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by four, got {embed_dim}")

    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="xy")

    emb_h = sincos_1d(embed_dim // 2, grid_h.reshape(-1))
    emb_w = sincos_1d(embed_dim // 2, grid_w.reshape(-1))
    return torch.cat([emb_h, emb_w], dim=1).unsqueeze(0)


def sincos_3d(embed_dim: int, num_steps: int, grid_size: int) -> Tensor:
    """Compute 3D sine-cosine position embeddings for a sequence of square patch grids.

    Half of the dimensions encode time, and a quarter each encode height and width.

    Args:
        embed_dim: Embedding dimension, which must be divisible by eight.
        num_steps: Number of time steps.
        grid_size: Number of patches along each side of the grid.

    Returns:
        Position embeddings with shape (1, num_steps * grid_size**2, embed_dim).

    Raises:
        ValueError: If embed_dim is not divisible by eight.
    """
    if embed_dim % 8 != 0:
        raise ValueError(f"embed_dim must be divisible by eight, got {embed_dim}")

    time = sincos_1d(embed_dim // 2, torch.arange(num_steps, dtype=torch.float32))
    space = sincos_2d(embed_dim // 2, grid_size).squeeze(0)
    return torch.cat(
        [time.repeat_interleave(len(space), dim=0), space.repeat(num_steps, 1)], dim=1
    ).unsqueeze(0)
