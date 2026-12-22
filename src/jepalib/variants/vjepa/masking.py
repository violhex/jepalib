"""Tube masking for V-JEPA."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from jepalib.variants.vjepa.config import MaskConfig

MAX_ATTEMPTS = 1000


class TubeMasks(NamedTuple):
    """Token indices that one mask leaves visible and hides, for a batch of clips.

    Attributes:
        visible_ids: Tokens the encoder sees with shape (B, Nv).
        hidden_ids: Tokens to predict with shape (B, Nh).
        hidden_share: Fraction of every frame that is hidden with shape (B,), before the masks of a
            batch are cut to equal size.
    """

    visible_ids: Tensor
    hidden_ids: Tensor
    hidden_share: Tensor


class VJEPABatch(NamedTuple):
    """Training batch of V-JEPA.

    Attributes:
        clips: Clips with shape (B, C, T, H, W).
        short_range: Masks made of many small rectangles.
        long_range: Masks made of a few large rectangles.
    """

    clips: Tensor
    short_range: TubeMasks
    long_range: TubeMasks


class TubeMaskSampler:
    """Sampler of masks that hide the same patches in every time step."""

    def __init__(self, grid_size: int, num_steps: int, config: MaskConfig) -> None:
        """Initialize the mask sampler.

        Args:
            grid_size: Number of patches along each side of a frame.
            num_steps: Number of time steps in the tokens of a clip.
            config: Shape of the mask.
        """
        self.grid_size = grid_size
        self.num_steps = num_steps
        self.config = config

    def sample(self, batch_size: int) -> TubeMasks:
        """Sample one mask per clip.

        Clips keep a random subset of their patches, so that all have as many visible and as many
        hidden ones as the clip with the fewest. A patch is kept in all time steps or in none.

        Args:
            batch_size: Number of clips to sample masks for, at least one.

        Returns:
            The token indices, in ascending order.
        """
        masks = [self.sample_frame_mask().flatten() for _ in range(batch_size)]
        return TubeMasks(
            visible_ids=self._to_token_ids([~mask for mask in masks]),
            hidden_ids=self._to_token_ids(masks),
            hidden_share=torch.stack(masks).float().mean(1),
        )

    def sample_frame_mask(self) -> Tensor:
        """Sample the patches to hide in every frame of one clip.

        Returns:
            A (grid_size, grid_size) mask that is True where a patch is hidden.

        Raises:
            ValueError: If the masks never leave enough patches visible.
        """
        for _ in range(MAX_ATTEMPTS):
            height, width = self._sample_block_size()
            mask = torch.zeros(self.grid_size, self.grid_size, dtype=torch.bool)
            for _ in range(self.config.num_blocks):
                top = int(torch.randint(self.grid_size - height + 1, (1,)))
                left = int(torch.randint(self.grid_size - width + 1, (1,)))
                mask[top : top + height, left : left + width] = True

            visible_share = 1.0 - mask.float().mean().item()
            if visible_share > self.config.min_visible:
                return mask

        raise ValueError(
            f"{self.config.num_blocks} blocks of scale {self.config.scale} on a grid of "
            f"{self.grid_size} patches per side never leave more than {self.config.min_visible} "
            f"visible; use more patches, or fewer or smaller blocks"
        )

    def _sample_block_size(self) -> tuple[int, int]:
        """Sample the height and width shared by the rectangles of one mask.

        Returns:
            The height and width in patches.
        """
        low, high = self.config.aspect_ratio
        ratio = low + (high - low) * torch.rand(1).item()
        area = self.config.scale * self.grid_size**2

        height = min(max(round(math.sqrt(area * ratio)), 1), self.grid_size)
        width = min(max(round(math.sqrt(area / ratio)), 1), self.grid_size)
        return height, width

    def _to_token_ids(self, selections: Sequence[Tensor]) -> Tensor:
        """Turn selected patches into token indices of equal number per clip.

        Args:
            selections: Boolean masks of the selected patches with shape (grid_size**2,).

        Returns:
            Token indices with shape (B, num_steps * smallest number of selected patches).
        """
        patch_ids = [torch.nonzero(selection).squeeze(1) for selection in selections]
        count = min(len(ids) for ids in patch_ids)
        kept = torch.stack(
            [ids[torch.randperm(len(ids))[:count]].sort().values for ids in patch_ids]
        )

        step_offsets = self.grid_size**2 * torch.arange(self.num_steps)
        return (step_offsets[None, :, None] + kept[:, None, :]).flatten(1)


class VJEPACollator:
    """Collate function that adds both kinds of masks to a batch of clips."""

    def __init__(self, short_range: TubeMaskSampler, long_range: TubeMaskSampler) -> None:
        """Initialize the collate function.

        Args:
            short_range: Sampler of the masks made of many small rectangles.
            long_range: Sampler of the masks made of a few large rectangles.
        """
        self.short_range = short_range
        self.long_range = long_range

    def __call__(self, samples: Sequence[tuple[Tensor, int]]) -> VJEPABatch:
        """Collate samples into a batch.

        Args:
            samples: Pairs of clip and class label. The labels are ignored.

        Returns:
            The clips with their masks.
        """
        return VJEPABatch(
            clips=torch.stack([clip for clip, _ in samples]),
            short_range=self.short_range.sample(len(samples)),
            long_range=self.long_range.sample(len(samples)),
        )
