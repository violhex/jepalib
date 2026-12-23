"""Preparation of labelled images for benchmarks.

A benchmark needs three splits: train for the encoder and the probes, dev for choosing
hyperparameters, and val for the reported numbers only. Public datasets ship without dev, so it is
taken out of train here.

Files are named after their content. The splits therefore come out the same on every machine, exact
duplicates are dropped, and one fingerprint tells whether two results used the same images.
"""

import hashlib
import json
import logging
import os
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

RECORD_NAME = "dataset.json"
SPLITS = ("train", "dev", "val")
PARQUET_SPLITS = {"train": ("train",), "val": ("validation", "val")}
SYNSET = re.compile(r"_(n\d{8})\.\w+$")
IMAGE_SUFFIXES = {b"\xff\xd8\xff": ".jpg", b"\x89PNG": ".png"}


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedDataset:
    """Identity of a prepared dataset.

    Attributes:
        num_classes: Number of classes.
        num_images: Number of images by split.
        fingerprint: Hash over the split, class, and content of every image.
    """

    num_classes: int
    num_images: dict[str, int]
    fingerprint: str


def prepare_images(
    source: Path,
    output: Path,
    dev_images_per_class: int = 50,
    classes: Collection[str] | None = None,
) -> PreparedDataset:
    """Write a labelled dataset as train, dev, and val folders with one subfolder per class.

    The images are copied byte for byte. Interrupted runs can be repeated.

    Args:
        source: Folder with train and val folders of images, or with the Parquet files of a
            Hugging Face image dataset. It is only read.
        output: Folder to write.
        dev_images_per_class: Training images per class that move to the dev split.
        classes: Names of the classes to keep, or None for all. ImageNet classes are named by their
            synset, such as n01440764.

    Returns:
        The identity of the dataset, which is also written to dataset.json.

    Raises:
        FileExistsError: If output already holds a prepared dataset.
        ValueError: If the splits hold different classes, if a class is too small, or if one of the
            requested classes is missing.
    """
    if (output / RECORD_NAME).exists():
        raise FileExistsError(f"{output} already holds a prepared dataset")
    if dev_images_per_class < 1:
        raise ValueError(f"dev_images_per_class must be positive, got {dev_images_per_class}")

    wanted = None if classes is None else set(classes)
    found: dict[str, set[str]] = {"train": set(), "val": set()}
    val_digests: set[str] = set()
    train_digests: dict[str, set[str]] = defaultdict(set)
    skipped = 0
    for split in ("val", "train"):
        for class_name, content in _read_split(source, split):
            if wanted is not None and class_name not in wanted:
                continue
            found[split].add(class_name)
            digest = hashlib.sha256(content).hexdigest()[:32]
            if split == "val":
                val_digests.add(digest)
            elif digest in val_digests or digest in train_digests[class_name]:
                skipped += 1
                continue
            else:
                train_digests[class_name].add(digest)

            folder = output / split / class_name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{digest}{_image_suffix(content)}").write_bytes(content)
        if wanted is not None and wanted != found[split]:
            missing = sorted(wanted - found[split])
            raise ValueError(
                f"{len(missing)} requested classes have no {split} images, such as {missing[0]}"
            )
    if skipped:
        logger.info("dropped %d training images that also appear elsewhere", skipped)

    for class_folder in sorted((output / "train").iterdir()):
        images = sorted(class_folder.iterdir())
        if len(images) <= dev_images_per_class:
            raise ValueError(f"class {class_folder.name} has only {len(images)} training images")
        dev_folder = output / "dev" / class_folder.name
        dev_folder.mkdir(parents=True, exist_ok=True)
        for image in images[:dev_images_per_class]:
            os.replace(image, dev_folder / image.name)

    dataset = identify_images(output)
    (output / RECORD_NAME).write_text(json.dumps(asdict(dataset), indent=2), encoding="utf-8")
    logger.info("prepared %s: %s", output, dataset)
    return dataset


def identify_images(root: Path) -> PreparedDataset:
    """Identify a prepared dataset by its file names, without opening the images.

    Args:
        root: Folder written by prepare_images.

    Returns:
        The identity of the images that are there now.

    Raises:
        ValueError: If the splits hold different classes.
    """
    counts: Counter[str] = Counter()
    classes: dict[str, set[str]] = {}
    fingerprint = hashlib.sha256()
    for split in SPLITS:
        folders = sorted(path for path in (root / split).iterdir() if path.is_dir())
        classes[split] = {folder.name for folder in folders}
        for folder in folders:
            for name in sorted(os.listdir(folder)):
                counts[split] += 1
                fingerprint.update(f"{split}/{folder.name}/{name}\n".encode())

    if not classes["train"] == classes["dev"] == classes["val"]:
        raise ValueError(f"the splits in {root} hold different classes")
    return PreparedDataset(
        num_classes=len(classes["train"]),
        num_images=dict(counts),
        fingerprint=fingerprint.hexdigest()[:16],
    )


def _read_split(source: Path, split: str) -> Iterator[tuple[str, bytes]]:
    """Read the images of one split.

    Args:
        source: Folder with image folders or Parquet files.
        split: Either train or val.

    Yields:
        The class name and the encoded bytes of every image.

    Raises:
        FileNotFoundError: If the source does not hold the split.
    """
    folder = source / split
    if folder.is_dir() and any(path.is_dir() for path in folder.iterdir()):
        for class_folder in sorted(path for path in folder.iterdir() if path.is_dir()):
            for path in sorted(class_folder.iterdir()):
                yield class_folder.name, path.read_bytes()
        return

    files = sorted(
        path
        for path in source.rglob("*.parquet")
        if path.name.startswith(PARQUET_SPLITS[split]) or path.parent.name in PARQUET_SPLITS[split]
    )
    if not files:
        raise FileNotFoundError(f"{source} holds no {split} images, as folders or Parquet files")
    yield from _read_parquet(files)


def _read_parquet(files: list[Path]) -> Iterator[tuple[str, bytes]]:
    """Read the images of Parquet files written by Hugging Face Datasets.

    ImageNet files carry their synset in the image name, which then names the class. Other classes
    are named after their label.

    Args:
        files: Files with an image column and a label column.

    Yields:
        The class name and the encoded bytes of every image.

    Raises:
        ImportError: If the parquet extra is not installed.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError(
            "Parquet files need the parquet extra: uv sync --extra parquet"
        ) from error

    for path in files:
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=256, columns=["image", "label"]):
                for row in batch.to_pylist():
                    synset = SYNSET.search(row["image"]["path"] or "")
                    name = synset[1] if synset else f"class_{row['label']:04d}"
                    yield name, row["image"]["bytes"]


def _image_suffix(content: bytes) -> str:
    """Choose the file extension of an encoded image.

    Args:
        content: Encoded bytes of the image.

    Returns:
        The extension with its dot.

    Raises:
        ValueError: If the bytes are neither JPEG nor PNG.
    """
    for signature, suffix in IMAGE_SUFFIXES.items():
        if content.startswith(signature):
            return suffix
    raise ValueError("images must be JPEG or PNG files")
