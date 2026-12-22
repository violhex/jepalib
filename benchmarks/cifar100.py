"""Score a checkpoint on CIFAR-100 and compare it with a published linear probe.

The I-JEPA paper reports 87.5% for ViT-H/14 pretrained on ImageNet-1K (Table 3). Its probe trains on
randomly cropped and flipped images, and takes the better of two feature sets. This one sees every
image once, uncropped, and uses only the last layer, so it is expected to score somewhat lower.

    uv run jepalib convert ijepa IN1K-vit.h.14-300e.pth.tar --output work_dir/ijepa_vith14
    uv run python benchmarks/cifar100.py work_dir/ijepa_vith14/official --published 0.875
"""

import logging
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100

from jepalib.data import IMAGENET_MEAN, IMAGENET_STD
from jepalib.evaluation import collapse_metrics, extract_features, score_knn, score_linear
from jepalib.logs import configure_logging
from jepalib.training import load_model, load_recipe

logger = logging.getLogger("jepalib.cifar100")


def build_loader(
    folder: Path, *, train: bool, image_size: int, limit: int | None, batch_size: int, workers: int
) -> tuple[DataLoader[tuple[Tensor, Tensor]], Tensor]:
    """Build a split of CIFAR-100, resized to the resolution of the model.

    Args:
        folder: Folder that holds the dataset, which is downloaded if missing.
        train: Whether to load the training split instead of the test split.
        image_size: Height and width of the resized images in pixels.
        limit: Number of images to keep, or None for all.
        batch_size: Images per batch.
        workers: Number of data loading processes.

    Returns:
        The loader and the class of every image.
    """
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    images = CIFAR100(folder, train=train, transform=transform, download=True)
    count = len(images) if limit is None else min(limit, len(images))
    loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        Subset(images, range(count)), batch_size=batch_size, num_workers=workers
    )
    return loader, torch.tensor(images.targets[:count])


def main(argv: Sequence[str] | None = None) -> None:
    """Run the benchmark.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Checkpoint folder inside a run folder")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Folder for CIFAR-100")
    parser.add_argument("--published", type=float, help="Published top-1 accuracy to compare with")
    parser.add_argument("--train_images", type=int, help="Training images, all by default")
    parser.add_argument("--test_images", type=int, help="Test images, all by default")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args(argv)
    configure_logging()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, model_config = load_recipe(args.checkpoint)
    model = load_model(args.checkpoint).to(device)

    features: list[Tensor] = []
    labels: list[Tensor] = []
    for train, limit in ((True, args.train_images), (False, args.test_images)):
        loader, targets = build_loader(
            args.data,
            train=train,
            image_size=model_config.image_size,
            limit=limit,
            batch_size=args.batch_size,
            workers=args.num_workers,
        )
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            features.append(extract_features(model, loader))
        labels.append(targets)
        logger.info("encoded %d images", len(targets))

    del model
    collapse = collapse_metrics(features[1])
    logger.info(
        "embedding_std=%.4f effective_rank=%.1f of %d",
        collapse["embedding_std"].item(),
        collapse["effective_rank"].item(),
        features[1].shape[1],
    )
    knn = score_knn(features[0], labels[0], features[1], labels[1])
    logger.info("k-NN top1=%.4f top5=%.4f", knn.top1, knn.top5)
    linear = score_linear(features[0], labels[0], features[1], labels[1], device=device)
    logger.info("linear top1=%.4f top5=%.4f penalty=%g", linear.top1, linear.top5, linear.penalty)
    if args.published is not None:
        logger.info(
            "published top1=%.4f, difference %+.4f", args.published, linear.top1 - args.published
        )


if __name__ == "__main__":
    main()
