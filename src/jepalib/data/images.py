"""Folders of labelled images."""

from pathlib import Path

from torchvision.datasets import ImageFolder

from jepalib.base import LabelledDataset
from jepalib.data.transforms import eval_transform


def image_eval_dataset(folder: Path, image_size: int = 224) -> LabelledDataset:
    """Build center-cropped images with their classes.

    Args:
        folder: Folder that holds one subfolder of images per class.
        image_size: Height and width of the center crop in pixels.

    Returns:
        The labelled images.
    """
    images = ImageFolder(folder, transform=eval_transform(image_size))
    return LabelledDataset(samples=images, targets=images.targets, classes=images.classes)
