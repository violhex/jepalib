"""Linear classification on frozen features.

The probe is a logistic regression with an L2 penalty, fitted to the whole training split at once by
L-BFGS. That needs no learning rate and gives the same result every time. Papers often train the
probe on augmented images instead, which costs an encoder pass per epoch and usually scores higher.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from jepalib.base import JEPAModel, Recipe
from jepalib.evaluation.features import FeatureConfig, collect_features

PENALTIES = (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
HOLDOUT_STRIDE = 5
CHUNK_SIZE = 16384


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearProbeConfig:
    """Fitting of a linear probe. The command line turns every field into a flag."""

    penalty: float | None = field(
        default=None,
        metadata={"help": "L2 penalty of the probe, by default the best on held-out training data"},
    )
    max_iterations: int = field(
        default=200, metadata={"help": "Largest number of L-BFGS iterations per fit"}
    )

    def __post_init__(self) -> None:
        """Validate the penalty and the iteration count."""
        if self.penalty is not None and self.penalty < 0:
            raise ValueError(f"penalty must not be negative, got {self.penalty}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearProbeResult:
    """Accuracy of a linear probe.

    Attributes:
        top1: Fraction of samples whose best class is correct.
        top5: Fraction of samples with the correct class among the best five.
        penalty: L2 penalty of the probe.
    """

    top1: float
    top5: float
    penalty: float


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearProbe:
    """Fitted linear classifier.

    Attributes:
        weight: Weights with shape (D, C).
        bias: Biases with shape (C,).
        mean: Mean of the training features with shape (D,).
        std: Standard deviation of the training features with shape (D,).
    """

    weight: Tensor
    bias: Tensor
    mean: Tensor
    std: Tensor

    def predict(self, features: Tensor) -> Tensor:
        """Rank the most likely classes.

        Args:
            features: Features with shape (N, D).

        Returns:
            Up to five classes per sample with shape (N, min(5, C)), best first, on the CPU.
        """
        num_ranked = min(5, len(self.bias))
        ranked = []
        for chunk in features.split(CHUNK_SIZE):
            inputs = (chunk.to(self.mean.device) - self.mean) / self.std
            ranked.append((inputs @ self.weight + self.bias).topk(num_ranked, dim=1).indices.cpu())
        return torch.cat(ranked)


def fit_probe(
    features: Tensor,
    labels: Tensor,
    *,
    num_classes: int,
    penalty: float,
    max_iterations: int = 200,
    start: LinearProbe | None = None,
    device: torch.device | str = "cpu",
) -> LinearProbe:
    """Fit a linear probe.

    The loss is the mean cross-entropy plus half the penalty times the squared norm of the weights,
    on features standardized with the training mean and standard deviation.

    Args:
        features: Training features with shape (N, D).
        labels: Classes with shape (N,).
        num_classes: Number of classes C.
        penalty: L2 penalty of the weights.
        max_iterations: Largest number of L-BFGS iterations.
        start: Probe to start from, or None to start from zero.
        device: Device that fits the probe. The features are moved there in chunks.

    Returns:
        The probe.
    """
    mean = features.mean(0).to(device)
    std = features.std(0, correction=0).clamp(min=1e-6).to(device)
    if start is None:
        weight = torch.zeros(features.shape[1], num_classes, device=device)
        bias = torch.zeros(num_classes, device=device)
    else:
        weight, bias = start.weight.clone(), start.bias.clone()
    weight.requires_grad_()
    bias.requires_grad_()

    optimizer = torch.optim.LBFGS(
        [weight, bias],
        max_iter=max_iterations,
        tolerance_grad=1e-6,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        """Compute the loss and its gradients over all chunks."""
        optimizer.zero_grad()
        total = 0.5 * penalty * weight.square().sum()
        total.backward()
        total = total.detach()
        for inputs, targets in zip(
            features.split(CHUNK_SIZE), labels.split(CHUNK_SIZE), strict=True
        ):
            logits = (inputs.to(device) - mean) / std @ weight + bias
            loss = F.cross_entropy(logits, targets.to(device), reduction="sum") / len(features)
            loss.backward()
            total += loss.detach()
        return total

    with torch.enable_grad():
        optimizer.step(closure)
    return LinearProbe(weight=weight.detach(), bias=bias.detach(), mean=mean, std=std)


def score_linear(
    train_features: Tensor,
    train_labels: Tensor,
    val_features: Tensor,
    val_labels: Tensor,
    config: LinearProbeConfig | None = None,
    device: torch.device | str = "cpu",
) -> LinearProbeResult:
    """Fit a linear probe and classify the validation features.

    Without a fixed penalty, every fifth training sample of each class is held out to choose one,
    and the final probe is fitted to all of them. The validation labels only score the final probe.

    Args:
        train_features: Labelled features with shape (N, D).
        train_labels: Classes with shape (N,).
        val_features: Features to classify with shape (M, D).
        val_labels: Correct classes with shape (M,).
        config: Fitting of the probe, or None for the defaults.
        device: Device that fits the probe.

    Returns:
        The accuracy.

    Raises:
        ValueError: If no class has enough training samples to hold any out.
    """
    config = config if config is not None else LinearProbeConfig()
    num_classes = int(train_labels.max().item()) + 1
    penalty = config.penalty
    if penalty is None:
        penalty = _choose_penalty(
            train_features, train_labels, num_classes, config.max_iterations, device
        )

    probe = fit_probe(
        train_features,
        train_labels,
        num_classes=num_classes,
        penalty=penalty,
        max_iterations=config.max_iterations,
        device=device,
    )
    correct = probe.predict(val_features) == val_labels[:, None]
    return LinearProbeResult(
        top1=correct[:, 0].float().mean().item(),
        top5=correct.any(dim=1).float().mean().item(),
        penalty=penalty,
    )


def evaluate_linear[ConfigT](
    model: JEPAModel,
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    path_to_data: Path,
    config: LinearProbeConfig | None = None,
    feature_config: FeatureConfig | None = None,
    num_workers: int = 0,
) -> LinearProbeResult:
    """Measure how well a linear classifier separates the classes of a dataset.

    Args:
        model: Model to evaluate.
        recipe: Recipe of the variant, which builds the labelled datasets.
        model_config: Configuration of the variant.
        path_to_data: Data root with a training and a validation split.
        config: Fitting of the probe, or None for the defaults.
        feature_config: Samples to encode, or None for the defaults.
        num_workers: Number of data loading processes.

    Returns:
        The accuracy on the validation samples.
    """
    features = collect_features(
        model, recipe, model_config, path_to_data, feature_config, num_workers=num_workers
    )
    return score_linear(
        features.train_features,
        features.train_labels,
        features.val_features,
        features.val_labels,
        config,
        device=next(model.parameters()).device,
    )


def _choose_penalty(
    features: Tensor,
    labels: Tensor,
    num_classes: int,
    max_iterations: int,
    device: torch.device | str,
) -> float:
    """Find the penalty with the best accuracy on held-out training samples.

    Args:
        features: Training features with shape (N, D).
        labels: Classes with shape (N,).
        num_classes: Number of classes.
        max_iterations: Largest number of L-BFGS iterations per fit.
        device: Device that fits the probes.

    Returns:
        The best of PENALTIES, and the largest one if several are equally good.

    Raises:
        ValueError: If no class has enough training samples to hold any out.
    """
    seen: Counter[int] = Counter()
    held_out = torch.zeros(len(labels), dtype=torch.bool)
    for index, label in enumerate(labels.tolist()):
        seen[label] += 1
        held_out[index] = seen[label] % HOLDOUT_STRIDE == 0
    if not held_out.any():
        raise ValueError(
            f"choosing a penalty needs a class with at least {HOLDOUT_STRIDE} training samples, "
            "set penalty instead"
        )

    best_penalty, best_accuracy = PENALTIES[0], -1.0
    probe: LinearProbe | None = None
    for penalty in PENALTIES:
        probe = fit_probe(
            features[~held_out],
            labels[~held_out],
            num_classes=num_classes,
            penalty=penalty,
            max_iterations=max_iterations,
            start=probe,
            device=device,
        )
        correct = probe.predict(features[held_out])[:, 0] == labels[held_out]
        accuracy = correct.float().mean().item()
        if accuracy > best_accuracy:
            best_penalty, best_accuracy = penalty, accuracy
    return best_penalty
