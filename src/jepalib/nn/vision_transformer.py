"""Vision Transformer encoders."""

from typing import override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepalib.nn.embedding import PatchEmbed, sincos_2d
from jepalib.nn.tokens import gather_tokens
from jepalib.nn.transformer import (
    TransformerConfig,
    build_blocks,
    init_weights,
    rescale_residuals,
    run_blocks,
)


class VisionTransformer(nn.Module):
    """Vision Transformer that encodes all or a subset of image patches."""

    def __init__(
        self, config: TransformerConfig, *, grid_size: int, patch_size: int, in_channels: int
    ) -> None:
        """Initialize the patch embedding, position embedding, and Transformer blocks.

        Args:
            config: Size of the Transformer.
            grid_size: Number of patches along each side of a full-size image.
            patch_size: Height and width of each square patch in pixels.
            in_channels: Number of input image channels.
        """
        super().__init__()
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(patch_size, in_channels, config.embed_dim)
        self.pos_embed = nn.Parameter(sincos_2d(config.embed_dim, grid_size), requires_grad=False)
        self.blocks = build_blocks(config)
        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-6)

        self.apply(init_weights)
        rescale_residuals(self.blocks)

    def forward(
        self, images: Tensor, patch_ids: Tensor | None = None, num_layers: int = 1
    ) -> Tensor:
        """Encode image patches.

        Args:
            images: Images with shape (B, C, H, W), of any size that patch_size divides.
            patch_ids: Indices of the patches the encoder may see with shape (B, K), or None to use
                every patch.
            num_layers: Number of blocks at the end whose normalized outputs are concatenated.

        Returns:
            Normalized tokens with shape (B, K, num_layers * D), or (B, N, num_layers * D) if
            patch_ids is None.
        """
        height, width = (side // self.patch_size for side in images.shape[-2:])
        tokens = self.patch_embed(images) + self._positions(height, width)
        if patch_ids is not None:
            tokens = gather_tokens(tokens, patch_ids)

        return run_blocks(self.blocks, self.norm, tokens, num_layers)

    def _positions(self, height: int, width: int) -> Tensor:
        """Fit the position embeddings to a patch grid.

        Args:
            height: Number of patches along the height of the image.
            width: Number of patches along the width of the image.

        Returns:
            Position embeddings with shape (1, height * width, D), interpolated if the grid differs
            from the full-size one.
        """
        if (height, width) == (self.grid_size, self.grid_size):
            return self.pos_embed

        grid = self.pos_embed.unflatten(1, (self.grid_size, self.grid_size)).permute(0, 3, 1, 2)
        resized = F.interpolate(grid, size=(height, width), mode="bicubic", align_corners=False)
        return resized.flatten(2).transpose(1, 2)


class ClassTokenTransformer(VisionTransformer):
    """Vision Transformer with a class token, learned positions, and the initial weights of timm."""

    def __init__(
        self, config: TransformerConfig, *, grid_size: int, patch_size: int, in_channels: int
    ) -> None:
        """Initialize the encoder and its class token.

        Args:
            config: Size of the Transformer.
            grid_size: Number of patches along each side of a full-size image.
            patch_size: Height and width of each square patch in pixels.
            in_channels: Number of input image channels.
        """
        super().__init__(
            config, grid_size=grid_size, patch_size=patch_size, in_channels=in_channels
        )
        self.class_token = nn.Parameter(torch.empty(1, 1, config.embed_dim))
        self.class_position = nn.Parameter(torch.empty(1, 1, config.embed_dim))
        self.pos_embed.requires_grad_(True)

        self.blocks.apply(init_weights)
        self.patch_embed.proj.reset_parameters()
        nn.init.normal_(self.class_token, std=1e-6)
        for positions in (self.class_position, self.pos_embed):
            nn.init.trunc_normal_(positions, std=0.02)

    @override
    def forward(
        self, images: Tensor, patch_ids: Tensor | None = None, num_layers: int = 1
    ) -> Tensor:
        """Encode image patches together with the class token.

        Args:
            images: Images with shape (B, C, H, W), of any size that patch_size divides.
            patch_ids: Indices of the patches the encoder may see with shape (B, K), or None to use
                every patch.
            num_layers: Number of blocks at the end whose normalized outputs are concatenated.

        Returns:
            The class token followed by the patch tokens, normalized, with shape
            (B, 1 + K, num_layers * D).
        """
        height, width = (side // self.patch_size for side in images.shape[-2:])
        patches = self.patch_embed(images) + self._positions(height, width)
        if patch_ids is not None:
            patches = gather_tokens(patches, patch_ids)

        class_token = (self.class_token + self.class_position).expand(len(images), -1, -1)
        tokens = torch.cat([class_token, patches], dim=1)
        return run_blocks(self.blocks, self.norm, tokens, num_layers)
