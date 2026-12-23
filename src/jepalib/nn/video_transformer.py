"""Video Transformer encoder."""

import torch.nn.functional as F
from torch import Tensor, nn

from jepalib.nn.embedding import TubeletEmbed, sincos_3d
from jepalib.nn.tokens import gather_tokens
from jepalib.nn.transformer import (
    TransformerConfig,
    build_blocks,
    init_weights,
    rescale_residuals,
    run_blocks,
)


class VideoTransformer(nn.Module):
    """Vision Transformer that encodes all or a subset of the tubelets of a clip."""

    def __init__(
        self,
        config: TransformerConfig,
        *,
        num_steps: int,
        grid_size: int,
        tubelet_size: int,
        patch_size: int,
        in_channels: int,
    ) -> None:
        """Initialize the tubelet embedding, position embedding, and Transformer blocks.

        Args:
            config: Size of the Transformer.
            num_steps: Number of time steps in a full-length clip, each tubelet_size frames long.
            grid_size: Number of patches along each side of a full-size frame.
            tubelet_size: Number of frames in each tubelet.
            patch_size: Height and width of each tubelet in pixels.
            in_channels: Number of input video channels.
        """
        super().__init__()
        self.num_steps = num_steps
        self.grid_size = grid_size
        self.tubelet_size = tubelet_size
        self.patch_size = patch_size
        self.patch_embed = TubeletEmbed(tubelet_size, patch_size, in_channels, config.embed_dim)
        self.pos_embed = nn.Parameter(
            sincos_3d(config.embed_dim, num_steps, grid_size), requires_grad=False
        )
        self.blocks = build_blocks(config)
        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-6)

        self.apply(init_weights)
        rescale_residuals(self.blocks)

    def forward(
        self, clips: Tensor, token_ids: Tensor | None = None, num_layers: int = 1
    ) -> Tensor:
        """Encode the tubelets of a clip.

        Args:
            clips: Clips with shape (B, C, T, H, W), at most as long as a full-length clip.
            token_ids: Indices of the tokens the encoder may see with shape (B, K), or None to use
                every token.
            num_layers: Number of blocks at the end whose normalized outputs are concatenated.

        Returns:
            Normalized tokens with shape (B, K, num_layers * D), or (B, N, num_layers * D) if
            token_ids is None.
        """
        num_steps = clips.shape[2] // self.tubelet_size
        height, width = (side // self.patch_size for side in clips.shape[-2:])
        tokens = self.patch_embed(clips) + self._positions(num_steps, height, width)
        if token_ids is not None:
            tokens = gather_tokens(tokens, token_ids)

        return run_blocks(self.blocks, self.norm, tokens, num_layers)

    def _positions(self, num_steps: int, height: int, width: int) -> Tensor:
        """Fit the position embeddings to a clip.

        Args:
            num_steps: Number of time steps in the clip.
            height: Number of patches along the height of a frame.
            width: Number of patches along the width of a frame.

        Returns:
            Position embeddings with shape (1, num_steps * height * width, D). Shorter clips use the
            first time steps, and other frame sizes are interpolated.

        Raises:
            ValueError: If the clip is longer than a full-length one.
        """
        if num_steps > self.num_steps:
            raise ValueError(
                f"clips may have at most {self.num_steps * self.tubelet_size} frames, "
                f"got {num_steps * self.tubelet_size}"
            )

        positions = self.pos_embed[:, : num_steps * self.grid_size**2]
        if (height, width) == (self.grid_size, self.grid_size):
            return positions

        grids = positions.unflatten(1, (num_steps, self.grid_size, self.grid_size)).squeeze(0)
        resized = F.interpolate(
            grids.permute(0, 3, 1, 2), size=(height, width), mode="bicubic", align_corners=False
        )
        return resized.permute(0, 2, 3, 1).flatten(0, 2).unsqueeze(0)
