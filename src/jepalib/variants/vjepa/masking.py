"""Tube masking for V-JEPA."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from jepalib.base import StepCollate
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

    def sample(self, batch_size: int, size_generator: torch.Generator | None = None) -> TubeMasks:
        """Sample one mask per clip.

        All rectangles in the batch have the same size and differ in position. The clips are cut to
        as many visible and as many hidden tokens as the clip with the fewest. The cut removes the
        last tokens, so it falls on the last time steps.

        Args:
            batch_size: Number of clips to sample masks for, at least one.
            size_generator: Source of the rectangle size, or None for the global one. The positions
                always come from the global one.

        Returns:
            The token indices, in ascending order.
        """
        block_size = self.sample_block_size(size_generator)
        masks = [self.sample_frame_mask(block_size).flatten() for _ in range(batch_size)]
        return TubeMasks(
            visible_ids=self._to_token_ids([~mask for mask in masks]),
            hidden_ids=self._to_token_ids(masks),
            hidden_share=torch.stack(masks).float().mean(1),
        )

    def sample_frame_mask(self, block_size: tuple[int, int]) -> Tensor:
        """Sample the patches to hide in every frame of one clip.

        Args:
            block_size: Height and width of the rectangles in patches.

        Returns:
            A (grid_size, grid_size) mask that is True where a patch is hidden.

        Raises:
            ValueError: If the masks never leave enough patches visible.
        """
        height, width = block_size
        for _ in range(MAX_ATTEMPTS):
            mask = torch.zeros(self.grid_size, self.grid_size, dtype=torch.bool)
            for _ in range(self.config.num_blocks):
                top = int(torch.randint(self.grid_size - height + 1, (1,)))
                left = int(torch.randint(self.grid_size - width + 1, (1,)))
                mask[top : top + height, left : left + width] = True

            visible_share = 1.0 - mask.float().mean().item()
            if visible_share > self.config.min_visible:
                return mask

        raise ValueError(
            f"{self.config.num_blocks} blocks of {height}x{width} patches on a grid of "
            f"{self.grid_size} patches per side never leave more than {self.config.min_visible} "
            f"visible; use more patches, or fewer or smaller blocks"
        )

    def sample_block_size(self, generator: torch.Generator | None = None) -> tuple[int, int]:
        """Sample the height and width shared by the rectangles of a batch.

        Meta's code first draws a duration and an area, which are fixed in its settings. Those two
        numbers are drawn and dropped here, so that the same seed gives the same shape.

        Args:
            generator: Source of the random shape, or None for the global one.

        Returns:
            The height and width in patches.
        """
        low, high = self.config.aspect_ratio
        ratio = low + (high - low) * torch.rand(3, generator=generator)[2].item()
        area = int(self.config.scale * self.grid_size**2)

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
        count = self.num_steps * min(int(selection.sum()) for selection in selections)
        return torch.stack(
            [
                torch.nonzero(selection.repeat(self.num_steps)).squeeze(1)[:count]
                for selection in selections
            ]
        )


class VJEPACollator(StepCollate):
    """Collate function that adds both kinds of masks to a batch of clips."""

    def __init__(self, short_range: TubeMaskSampler, long_range: TubeMaskSampler) -> None:
        """Initialize the collate function.

        Args:
            short_range: Sampler of the masks made of many small rectangles.
            long_range: Sampler of the masks made of a few large rectangles.
        """
        super().__init__()
        self.short_range = short_range
        self.long_range = long_range

    def __call__(self, samples: Sequence[tuple[Tensor, int]]) -> VJEPABatch:
        """Collate samples into a batch.

        Args:
            samples: Pairs of clip and class label. The labels are ignored.

        During training, both kinds of masks get the same aspect ratio, as in Meta's code.

        Returns:
            The clips with their masks.
        """
        state = self.step_generator()
        repeated = None if state is None else state.clone_state()
        return VJEPABatch(
            clips=torch.stack([clip for clip, _ in samples]),
            short_range=self.short_range.sample(len(samples), state),
            long_range=self.long_range.sample(len(samples), repeated),
        )
