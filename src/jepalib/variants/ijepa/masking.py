"""Multi-block masking for I-JEPA."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from jepalib.base import StepCollate
from jepalib.variants.ijepa.config import MaskConfig


class PatchMasks(NamedTuple):
    """Patch indices of the context and target blocks.

    Attributes:
        context_ids: Context patches with shape (B, Nc).
        target_ids: Target patches with shape (B, num_targets, Nt).
    """

    context_ids: Tensor
    target_ids: Tensor


class IJEPABatch(NamedTuple):
    """Training batch of I-JEPA.

    Attributes:
        images: Images with shape (B, C, H, W).
        context_ids: Context patches with shape (B, Nc).
        target_ids: Target patches with shape (B, num_targets, Nt).
    """

    images: Tensor
    context_ids: Tensor
    target_ids: Tensor


class IJEPAMaskSampler:
    """Sampler of context and target patch indices."""

    def __init__(self, grid_size: int, config: MaskConfig | None = None) -> None:
        """Initialize the mask sampler.

        Args:
            grid_size: Number of patches along each side of the image.
            config: Shape of the blocks, or None for the defaults.
        """
        self.grid_size = grid_size
        self.config = config if config is not None else MaskConfig()

    def _sample_block_size(
        self,
        scale: tuple[float, float],
        aspect_ratio: tuple[float, float],
        generator: torch.Generator | None,
    ) -> tuple[int, int]:
        """Sample the height and width of one block.

        Args:
            scale: Range of the image fraction covered by the block.
            aspect_ratio: Range of block aspect ratios (height / width).
            generator: Source of the random size, or None for the global one.

        Returns:
            The block height and width in patches.
        """
        rand = torch.rand(1, generator=generator).item()

        min_scale, max_scale = scale
        area = int(self.grid_size**2 * (min_scale + rand * (max_scale - min_scale)))

        min_ratio, max_ratio = aspect_ratio
        ratio = min_ratio + rand * (max_ratio - min_ratio)

        height = min(round(math.sqrt(area * ratio)), self.grid_size - 1)
        width = min(round(math.sqrt(area / ratio)), self.grid_size - 1)
        return height, width

    def _sample_block(
        self,
        block_size: tuple[int, int],
        allowed_regions: Sequence[Tensor] = (),
    ) -> tuple[Tensor, Tensor]:
        """Sample the position of one rectangular block.

        Args:
            block_size: Block height and width in patches.
            allowed_regions: Binary masks that restrict where patches may be kept. The last ones are
                dropped one at a time when no valid block is found.

        Returns:
            The flattened indices of the kept patches, and a (grid_size, grid_size) binary mask that
            is zero inside the block and one elsewhere.

        Raises:
            ValueError: If the block can never keep enough patches.
        """
        height, width = block_size
        if height * width <= self.config.min_keep:
            raise ValueError(
                f"a {height}x{width} block on a grid of {self.grid_size} patches per side cannot "
                f"exceed min_keep={self.config.min_keep}; use more patches or larger blocks"
            )

        attempts_per_region = 20
        attempt = 0

        while True:
            top = int(torch.randint(0, self.grid_size - height, (1,)).item())
            left = int(torch.randint(0, self.grid_size - width, (1,)).item())
            block = (slice(top, top + height), slice(left, left + width))

            mask = torch.zeros((self.grid_size, self.grid_size), dtype=torch.int32)
            mask[block] = 1

            num_regions = max(len(allowed_regions) - attempt // attempts_per_region, 0)
            for region in allowed_regions[:num_regions]:
                mask *= region

            patch_ids = torch.nonzero(mask.flatten()).squeeze(1)
            if len(patch_ids) > self.config.min_keep:
                break
            attempt += 1

        complement = torch.ones((self.grid_size, self.grid_size), dtype=torch.int32)
        complement[block] = 0
        return patch_ids, complement

    def sample(self, batch_size: int, size_generator: torch.Generator | None = None) -> PatchMasks:
        """Sample context and target patch indices.

        Args:
            batch_size: Number of images to sample masks for, at least one.
            size_generator: Source of the block sizes, or None for the global one. The positions
                always come from the global one.

        Returns:
            The patch indices, with every block cut to the smallest patch count in the batch.
        """
        target_size = self._sample_block_size(
            self.config.target_scale, self.config.aspect_ratio, size_generator
        )
        context_size = self._sample_block_size(
            self.config.context_scale, (1.0, 1.0), size_generator
        )

        contexts: list[Tensor] = []
        targets: list[Tensor] = []

        for _ in range(batch_size):
            blocks = [self._sample_block(target_size) for _ in range(self.config.num_targets)]
            targets.extend(patch_ids for patch_ids, _ in blocks)

            allowed_regions = (
                [] if self.config.allow_overlap else [complement for _, complement in blocks]
            )
            context, _ = self._sample_block(context_size, allowed_regions)
            contexts.append(context)

        return PatchMasks(
            context_ids=_stack_to_shortest(contexts),
            target_ids=_stack_to_shortest(targets).unflatten(
                0, (batch_size, self.config.num_targets)
            ),
        )


class IJEPACollator(StepCollate):
    """Collate function that adds sampled masks to a batch of images."""

    def __init__(self, mask_sampler: IJEPAMaskSampler) -> None:
        """Initialize the collate function.

        Args:
            mask_sampler: Sampler of the context and target patch indices.
        """
        super().__init__()
        self.mask_sampler = mask_sampler

    def __call__(self, samples: Sequence[tuple[Tensor, int]]) -> IJEPABatch:
        """Collate samples into a batch.

        Args:
            samples: Pairs of image tensor and class label. The labels are ignored.

        Returns:
            The images with their context and target patch indices.
        """
        images = torch.stack([image for image, _ in samples])
        masks = self.mask_sampler.sample(len(samples), self.step_generator())
        return IJEPABatch(images, masks.context_ids, masks.target_ids)


def _stack_to_shortest(sequences: Sequence[Tensor]) -> Tensor:
    """Stack 1D tensors after cutting them to the shortest one.

    Args:
        sequences: Tensors with shape (N_i,).

    Returns:
        The stacked tensor with shape (len(sequences), min(N_i)).
    """
    shortest = min(len(sequence) for sequence in sequences)
    return torch.stack([sequence[:shortest] for sequence in sequences])
