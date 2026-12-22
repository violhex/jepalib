"""Weighted k-nearest-neighbor classification on frozen features.

Follows the k-NN evaluation of PyTorch-Adventures and DINO (https://arxiv.org/abs/2104.14294).
"""

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from jepalib.base import JEPAModel, Recipe
from jepalib.evaluation.features import FeatureConfig, collect_features


@dataclass(frozen=True, slots=True, kw_only=True)
class KNNConfig(FeatureConfig):
    """Samples and voting of a k-NN evaluation. The command line turns every field into a flag."""

    k: int = field(default=20, metadata={"help": "Number of neighbors that vote"})
    temperature: float = field(
        default=0.07, metadata={"help": "Softmax temperature of the vote weights"}
    )

    def __post_init__(self) -> None:
        """Validate the counts and the temperature."""
        FeatureConfig.__post_init__(self)
        if self.k < 1:
            raise ValueError(f"k must be positive, got {self.k}")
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
        config: Samples and voting, or None for the defaults.
        num_workers: Number of data loading processes.

    Returns:
        The accuracy on the validation samples.

    Raises:
        ValueError: If the two splits do not hold the same classes.
    """
    config = config if config is not None else KNNConfig()
    features = collect_features(
        model, recipe, model_config, path_to_data, config, num_workers=num_workers
    )
    return score_knn(
        features.train_features,
        features.train_labels,
        features.val_features,
        features.val_labels,
        k=config.k,
        temperature=config.temperature,
    )
