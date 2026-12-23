"""Multi-crop views for LeJEPA."""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms
from torchvision.transforms import v2

from jepalib.base import ImageTransform
from jepalib.data import IMAGENET_MEAN, IMAGENET_STD, GaussianBlur
from jepalib.variants.lejepa.config import ViewConfig


class ImageViews(NamedTuple):
    """Random crops of one image.

    Attributes:
        large: Large crops with shape (C, H, W).
        small: Small crops with shape (C, h, w).
    """

    large: list[Tensor]
    small: list[Tensor]


class LeJEPABatch(NamedTuple):
    """Training batch of LeJEPA.

    Attributes:
        large: Large crops with shape (B, num_large, C, H, W).
        small: Small crops with shape (B, num_small, C, h, w), or None without small crops.
    """

    large: Tensor
    small: Tensor | None


class MultiCrop:
    """Image transform that takes several augmented crops of different sizes."""

    def __init__(self, image_size: int, config: ViewConfig | None = None) -> None:
        """Initialize the augmentations.

        Args:
            image_size: Height and width of the large crops in pixels.
            config: Number and shape of the crops, or None for the defaults.
        """
        self.config = config if config is not None else ViewConfig()
        self.large = crop_transform(image_size, self.config.large_scale, self.config)
        self.small = crop_transform(self.config.small_size, self.config.small_scale, self.config)

    def __call__(self, image: Image.Image) -> ImageViews:
        """Take the crops.

        Args:
            image: Image to crop.

        Returns:
            The large and small crops.
        """
        return ImageViews(
            large=[self.large(image) for _ in range(self.config.num_large)],
            small=[self.small(image) for _ in range(self.config.num_small)],
        )


def crop_transform(size: int, scale: tuple[float, float], config: ViewConfig) -> ImageTransform:
    """Build the random crop and augmentations of one view.

    Args:
        size: Height and width of the crop in pixels.
        scale: Range of the image fraction covered by the crop.
        config: Strength of the color jitter, size of the blur kernel, and share of solarized crops.

    Returns:
        The transform.
    """
    brightness, contrast, saturation, hue = config.color_jitter
    jitter = transforms.ColorJitter(brightness, contrast, saturation, hue)
    blur = (
        GaussianBlur()
        if config.blur_kernel_size is None
        else transforms.RandomApply([v2.GaussianBlur(config.blur_kernel_size, (0.1, 2.0))], p=0.5)
    )
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            blur,
            transforms.RandomSolarize(threshold=128, p=config.solarize_probability),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def collate_views(samples: Sequence[tuple[ImageViews, int]]) -> LeJEPABatch:
    """Collate the crops of several images into a batch.

    Args:
        samples: Pairs of image crops and class label. The labels are ignored.

    Returns:
        The crops, grouped by size.
    """
    large = torch.stack([torch.stack(views.large) for views, _ in samples])
    if not samples[0][0].small:
        return LeJEPABatch(large, None)
    return LeJEPABatch(large, torch.stack([torch.stack(views.small) for views, _ in samples]))
