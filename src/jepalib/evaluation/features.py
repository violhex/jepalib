"""Frozen features of labelled samples."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from jepalib.base import JEPAModel, Recipe


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureConfig:
    """Samples that an evaluation encodes. The command line turns every field into a flag."""

    val_split: str = field(default="val", metadata={"help": "Folder with the validation samples"})
    train_images_per_class: int = field(
        default=100, metadata={"help": "Labelled training samples per class"}
    )
    val_images_per_class: int = field(default=50, metadata={"help": "Validation samples per class"})
    eval_batch_size: int = field(default=256, metadata={"help": "Samples per evaluation batch"})
    feature_layers: int = field(
        default=1, metadata={"help": "Last encoder layers to concatenate into the features"}
    )

    def __post_init__(self) -> None:
        """Validate the counts."""
        if min(self.train_images_per_class, self.val_images_per_class) < 1:
            raise ValueError("the samples per class must be positive")
        if self.feature_layers < 1:
            raise ValueError(f"feature_layers must be positive, got {self.feature_layers}")


@dataclass(frozen=True, slots=True, kw_only=True)
class LabelledFeatures:
    """Frozen features of a training and a validation split, on the CPU.

    Attributes:
        train_features: One feature vector per training sample with shape (N, D).
        train_labels: Classes of the training samples with shape (N,).
        val_features: One feature vector per validation sample with shape (M, D).
        val_labels: Classes of the validation samples with shape (M,).
    """

    train_features: Tensor
    train_labels: Tensor
    val_features: Tensor
    val_labels: Tensor


@torch.no_grad()
def extract_features(
    model: JEPAModel, loader: DataLoader[tuple[Tensor, Tensor]], num_layers: int = 1
) -> Tensor:
    """Encode images or clips and average their tokens.

    Args:
        model: Model to evaluate.
        loader: Loader of input and label batches.
        num_layers: Number of encoder layers at the end whose outputs are concatenated.

    Returns:
        One feature vector per sample with shape (N, num_layers * D), on the CPU.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    features = [
        model.encode(images.to(device), num_layers).float().mean(1).cpu() for images, _ in loader
    ]
    model.train(was_training)
    return torch.cat(features)


def collect_features[ConfigT](
    model: JEPAModel,
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    path_to_data: Path,
    config: FeatureConfig | None = None,
    num_workers: int = 0,
) -> LabelledFeatures:
    """Encode the first samples of every class.

    Args:
        model: Model to evaluate.
        recipe: Recipe of the variant, which builds the labelled datasets.
        model_config: Configuration of the variant.
        path_to_data: Data root with a training and a validation split.
        config: Samples to encode, or None for the defaults.
        num_workers: Number of data loading processes.

    Returns:
        The features of both splits.

    Raises:
        ValueError: If the two splits do not hold the same classes.
    """
    config = config if config is not None else FeatureConfig()
    train_set = recipe.build_eval_dataset(model_config, path_to_data, "train")
    val_set = recipe.build_eval_dataset(model_config, path_to_data, config.val_split)
    if train_set.classes != val_set.classes:
        raise ValueError(f"train and {config.val_split} must hold the same classes")

    features: list[Tensor] = []
    labels: list[Tensor] = []
    for dataset, limit in (
        (train_set, config.train_images_per_class),
        (val_set, config.val_images_per_class),
    ):
        indices = _first_per_class(dataset.targets, limit)
        loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
            Subset(dataset.samples, indices),
            batch_size=config.eval_batch_size,
            num_workers=num_workers,
        )
        features.append(extract_features(model, loader, config.feature_layers))
        labels.append(torch.tensor(dataset.targets)[indices])

    return LabelledFeatures(
        train_features=features[0],
        train_labels=labels[0],
        val_features=features[1],
        val_labels=labels[1],
    )


def _first_per_class(targets: Sequence[int], limit: int) -> list[int]:
    """Select the first samples of every class.

    Args:
        targets: Class of each sample.
        limit: Largest number of samples per class.

    Returns:
        Indices of the selected samples.
    """
    seen: Counter[int] = Counter()
    indices = []
    for index, target in enumerate(targets):
        if seen[target] < limit:
            seen[target] += 1
            indices.append(index)
    return indices
