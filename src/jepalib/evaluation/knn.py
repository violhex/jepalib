"""Weighted k-nearest-neighbor classification on frozen features.

Follows the k-NN evaluation of PyTorch-Adventures and DINO (https://arxiv.org/abs/2104.14294).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from jepalib.base import JEPAModel, Recipe


@dataclass(frozen=True, slots=True, kw_only=True)
class KNNConfig:
    """Data and voting of a k-NN evaluation. The command line turns every field into a flag."""

    k: int = field(default=20, metadata={"help": "Number of neighbors that vote"})
    temperature: float = field(
        default=0.07, metadata={"help": "Softmax temperature of the vote weights"}
    )
    val_split: str = field(default="val", metadata={"help": "Folder with the validation samples"})
    train_images_per_class: int = field(
        default=100, metadata={"help": "Labelled training samples per class"}
    )
    val_images_per_class: int = field(default=50, metadata={"help": "Validation samples per class"})
    eval_batch_size: int = field(default=256, metadata={"help": "Samples per evaluation batch"})

    def __post_init__(self) -> None:
        """Validate the counts."""
        if min(self.k, self.train_images_per_class, self.val_images_per_class) < 1:
            raise ValueError("k and the samples per class must be positive")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")


@dataclass(frozen=True, slots=True, kw_only=True)
class KNNResult:
    """Accuracy of a k-NN evaluation.

    Attributes:
        top1: Fraction of samples whose best class is correct.
        top5: Fraction of samples with the correct class among the best five.
    """

    top1: float
    top5: float


@torch.no_grad()
def extract_features(model: JEPAModel, loader: DataLoader[tuple[Tensor, Tensor]]) -> Tensor:
    """Encode images or clips and average their tokens.

    Args:
        model: Model to evaluate.
        loader: Loader of input and label batches.

    Returns:
        One feature vector per sample with shape (N, D), on the CPU.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    features = [model.encode(images.to(device)).float().mean(1).cpu() for images, _ in loader]
    model.train(was_training)
    return torch.cat(features)


def score_knn(
    train_features: Tensor,
    train_labels: Tensor,
    val_features: Tensor,
    val_labels: Tensor,
    *,
    k: int = 20,
    temperature: float = 0.07,
    chunk_size: int = 512,
) -> KNNResult:
    """Classify features by a similarity-weighted vote of their nearest neighbors.

    Args:
        train_features: Labelled features with shape (N, D).
        train_labels: Classes with shape (N,).
        val_features: Features to classify with shape (M, D).
        val_labels: Correct classes with shape (M,).
        k: Number of neighbors that vote.
        temperature: Softmax temperature of the vote weights.
        chunk_size: Number of features classified at once.

    Returns:
        The accuracy.
    """
    bank = F.normalize(train_features, dim=1)
    queries = F.normalize(val_features, dim=1)
    num_classes = int(train_labels.max().item()) + 1

    predictions = []
    for chunk in queries.split(chunk_size):
        similarity, neighbors = (chunk @ bank.T).topk(min(k, len(bank)), dim=1)
        votes = torch.zeros(len(chunk), num_classes, device=chunk.device)
        votes.scatter_add_(1, train_labels[neighbors], (similarity / temperature).exp())
        predictions.append(votes.topk(min(5, num_classes), dim=1).indices)

    correct = torch.cat(predictions) == val_labels[:, None]
    return KNNResult(
        top1=correct[:, 0].float().mean().item(),
        top5=correct.any(dim=1).float().mean().item(),
    )


def evaluate_knn[ConfigT](
    model: JEPAModel,
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    path_to_data: Path,
    config: KNNConfig | None = None,
    num_workers: int = 0,
) -> KNNResult:
    """Measure how well frozen features separate the classes of a dataset.

    Args:
        model: Model to evaluate.
        recipe: Recipe of the variant, which builds the labelled datasets.
        model_config: Configuration of the variant.
        path_to_data: Data root with a training and a validation split.
        config: Data and voting, or None for the defaults.
        num_workers: Number of data loading processes.

    Returns:
        The accuracy on the validation samples.

    Raises:
        ValueError: If the two splits do not hold the same classes.
    """
    config = config if config is not None else KNNConfig()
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
        features.append(extract_features(model, loader))
        labels.append(torch.tensor(dataset.targets)[indices])

    return score_knn(
        features[0],
        labels[0],
        features[1],
        labels[1],
        k=config.k,
        temperature=config.temperature,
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
