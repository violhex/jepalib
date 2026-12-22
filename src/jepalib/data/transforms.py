"""Image transforms for training and evaluation."""

from typing import Any

import torch
from PIL import Image, ImageFilter
from torch import Tensor
from torchvision import transforms
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GaussianBlur:
    """Random Gaussian blur image augmentation."""

    def __init__(self, p: float = 0.5, radius_min: float = 0.1, radius_max: float = 2.0) -> None:
        """Initialize the augmentation.

        Args:
            p: Probability of blurring an image.
            radius_min: Smallest blur radius.
            radius_max: Largest blur radius.
        """
        self.p = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, image: Image.Image) -> Image.Image:
        """Blur an image at random.

        Args:
            image: Image to augment.

        Returns:
            The blurred image, or the input image if no blur is drawn.
        """
        if torch.bernoulli(torch.tensor(self.p)) == 0:
            return image

        radius = self.radius_min + torch.rand(1).item() * (self.radius_max - self.radius_min)
        return image.filter(ImageFilter.GaussianBlur(radius=radius))


def color_distortion(strength: float = 1.0) -> transforms.Compose:
    """Build a random color jitter and grayscale augmentation.

    Args:
        strength: Multiplier of the color jitter ranges.

    Returns:
        The composed color distortion transform.
    """
    color_jitter = transforms.ColorJitter(
        brightness=0.8 * strength,
        contrast=0.8 * strength,
        saturation=0.8 * strength,
        hue=0.2 * strength,
    )
    return transforms.Compose(
        [
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
        ]
    )


def train_transform(
    image_size: int = 224,
    crop_scale: tuple[float, float] = (0.3, 1.0),
    horizontal_flip: bool = False,
    color_strength: float | None = None,
    gaussian_blur: bool = False,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build the training image transform.

    Args:
        image_size: Height and width of the random resized crop in pixels.
        crop_scale: Range of the image area fraction covered by the crop.
        horizontal_flip: Whether to flip images horizontally at random.
        color_strength: Strength of the random color distortion, or None for no distortion.
        gaussian_blur: Whether to blur images at random.
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.

    Returns:
        The composed training transform.
    """
    steps: list[Any] = [transforms.RandomResizedCrop(image_size, crop_scale)]

    if horizontal_flip:
        steps.append(transforms.RandomHorizontalFlip())
    if color_strength is not None:
        steps.append(color_distortion(color_strength))
    if gaussian_blur:
        steps.append(GaussianBlur())

    steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(steps)


def eval_transform(
    image_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build the deterministic evaluation transform.

    Args:
        image_size: Height and width of the center crop in pixels.
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.

    Returns:
        A transform that resizes the short side to 8/7 of image_size, then crops the center.
    """
    return transforms.Compose(
        [
            transforms.Resize(image_size * 8 // 7),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def clip_train_transform(
    image_size: int = 224,
    crop_scale: tuple[float, float] = (0.3, 1.0),
    aspect_ratio: tuple[float, float] = (0.75, 1.35),
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> v2.Compose:
    """Build the training transform of video clips.

    Every frame gets the same crop and flip, so that the augmentation adds no motion.

    Args:
        image_size: Height and width of the random resized crop in pixels.
        crop_scale: Range of the frame fraction covered by the crop.
        aspect_ratio: Range of crop aspect ratios (width / height).
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.

    Returns:
        A transform from frames with shape (T, C, H, W) to a clip with shape (C, T, H, W).
    """
    return v2.Compose(
        [
            v2.RandomResizedCrop(image_size, crop_scale, aspect_ratio, antialias=True),
            v2.RandomHorizontalFlip(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
            channels_first,
        ]
    )


def clip_eval_transform(
    image_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> v2.Compose:
    """Build the deterministic evaluation transform of video clips.

    Args:
        image_size: Height and width of the center crop in pixels.
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.

    Returns:
        A transform from frames with shape (T, C, H, W) to a clip with shape (C, T, H, W).
    """
    return v2.Compose(
        [
            v2.Resize(image_size * 8 // 7, antialias=True),
            v2.CenterCrop(image_size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
            channels_first,
        ]
    )


def channels_first(frames: Tensor) -> Tensor:
    """Turn a sequence of frames into the clip layout that models expect.

    Args:
        frames: Frames with shape (T, C, H, W).

    Returns:
        The clip with shape (C, T, H, W).
    """
    return frames.transpose(0, 1)
