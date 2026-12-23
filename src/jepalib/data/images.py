"""Folders of labelled images."""

from pathlib import Path

from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import IMG_EXTENSIONS, make_dataset

from jepalib.base import LabelledDataset
from jepalib.data.transforms import eval_transform


def image_files(folder: Path) -> list[Path]:
    """List regular image files recursively under each class, in path order.

    Args:
        folder: Split folder containing one subfolder per class.

    Returns:
        Image paths, using ImageFolder's traversal and extension rules.
    """
    classes = sorted(path.name for path in folder.iterdir() if path.is_dir())
    if not classes:
        return []

    def is_image(name: str) -> bool:
        return name.lower().endswith(IMG_EXTENSIONS) and Path(name).is_file()

    samples = make_dataset(
        folder,
        {name: index for index, name in enumerate(classes)},
        is_valid_file=is_image,
        allow_empty=True,
    )
    return sorted(Path(name) for name, _ in samples)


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
