"""Frozen features of labelled samples."""

from collections import Counter
from collections.abc import Sequence, Sized
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from jepalib.base import JEPAModel, Recipe

HOLDOUT_STRIDE = 5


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
        train_tokens: Half-precision tokens of the training samples with shape (N, T, D), or None
            if they were not kept.
        val_tokens: Half-precision tokens of the validation samples with shape (M, T, D), or None
            if they were not kept.
    """

    train_features: Tensor
    train_labels: Tensor
    val_features: Tensor
    val_labels: Tensor
    train_tokens: Tensor | None = None
    val_tokens: Tensor | None = None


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
    return _encode(model, loader, num_layers, keep_tokens=False)[0]


def collect_features[ConfigT](
    model: JEPAModel,
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    path_to_data: Path,
    config: FeatureConfig | None = None,
    num_workers: int = 0,
    keep_tokens: bool = False,
) -> LabelledFeatures:
    """Encode the first samples of every class.

    Args:
        model: Model to evaluate.
        recipe: Recipe of the variant, which builds the labelled datasets.
        model_config: Configuration of the variant.
        path_to_data: Data root with a training and a validation split.
        config: Samples to encode, or None for the defaults.
        num_workers: Number of data loading processes.
        keep_tokens: Whether to also keep every token, which an attentive probe needs. This takes
            2 * T * D bytes of memory per sample.

    Returns:
        The features of both splits.

    Raises:
        ValueError: If the two splits do not hold the same classes, or if the model cannot return
            that many layers.
    """
    config = config if config is not None else FeatureConfig()
    available = model.max_feature_layers
    if available is not None and config.feature_layers > available:
        raise ValueError(
            f"this model has features of at most {available} layers, got "
            f"feature_layers={config.feature_layers}"
        )
    train_set = recipe.build_eval_dataset(model_config, path_to_data, "train")
    val_set = recipe.build_eval_dataset(model_config, path_to_data, config.val_split)
    if train_set.classes != val_set.classes:
        raise ValueError(f"train and {config.val_split} must hold the same classes")

    features: list[Tensor] = []
    labels: list[Tensor] = []
    tokens: list[Tensor | None] = []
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
        split_features, split_tokens = _encode(
            model, loader, config.feature_layers, keep_tokens=keep_tokens
        )
        features.append(split_features)
        tokens.append(split_tokens)
        labels.append(torch.tensor(dataset.targets)[indices])

    return LabelledFeatures(
        train_features=features[0],
        train_labels=labels[0],
        val_features=features[1],
        val_labels=labels[1],
        train_tokens=tokens[0],
        val_tokens=tokens[1],
    )


def hold_out(labels: Tensor) -> Tensor:
    """Mark every fifth sample of each class, for choosing the settings of a probe.

    Args:
        labels: Classes of the training samples with shape (N,).

    Returns:
        A mask with shape (N,) that is true for the held-out samples.

    Raises:
        ValueError: If no class has enough samples to hold any out.
    """
    seen: Counter[int] = Counter()
    held_out = torch.zeros(len(labels), dtype=torch.bool)
    for index, label in enumerate(labels.tolist()):
        seen[label] += 1
        held_out[index] = seen[label] % HOLDOUT_STRIDE == 0
    if not held_out.any():
        raise ValueError(
            f"choosing probe settings needs a class with at least {HOLDOUT_STRIDE} training "
            "samples, set them instead"
        )
    return held_out


@torch.no_grad()
def _encode(
    model: JEPAModel,
    loader: DataLoader[tuple[Tensor, Tensor]],
    num_layers: int,
    *,
    keep_tokens: bool,
) -> tuple[Tensor, Tensor | None]:
    """Encode images or clips with a frozen model.

    Args:
        model: Model to evaluate.
        loader: Loader of input and label batches.
        num_layers: Number of encoder layers at the end whose outputs are concatenated.
        keep_tokens: Whether to also return every token.

    Returns:
        The mean of the tokens that the model summarizes a sample with, with shape
        (N, num_layers * D), or (N, class_token_dim) for a model with a class head. Then all
        half-precision tokens with shape (N, T, num_layers * D) or None. Both are on the CPU.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    features: list[Tensor] = []
    tokens: Tensor | None = None
    start = 0
    try:
        for images, _ in loader:
            encoded = model.encode_tokens(images.to(device), num_layers)
            features.append(model.summarize_tokens(encoded).float().mean(1).cpu())
            if keep_tokens:
                if tokens is None:
                    num_samples = len(cast(Sized, loader.dataset))
                    tokens = torch.empty(num_samples, *encoded.shape[1:], dtype=torch.float16)
                tokens[start : start + len(encoded)] = encoded.float().cpu()
                start += len(encoded)
    finally:
        model.train(was_training)
    return torch.cat(features), tokens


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
