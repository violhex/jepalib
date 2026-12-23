"""Linear regression of known quantities on frozen features.

A classification probe asks which category a sample belongs to. This one asks whether a measured
quantity, such as a position or a direction, can be read from the features. A good score shows that
the quantity is there, not that the model uses it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

HOLDOUT_STRIDE = 5
PENALTIES = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class RidgeProbe:
    """Fitted linear regression.

    Attributes:
        weight: Weights with shape (D, K).
        bias: Mean of the training targets with shape (K,).
        mean: Mean of the training features with shape (D,).
        std: Standard deviation of the training features with shape (D,).
    """

    weight: Tensor
    bias: Tensor
    mean: Tensor
    std: Tensor

    def predict(self, features: Tensor) -> Tensor:
        """Predict the quantities.

        Args:
            features: Features with shape (N, D).

        Returns:
            Predictions in double precision with shape (N, K).
        """
        return (features.double() - self.mean) / self.std @ self.weight + self.bias


def score_states(
    train_features: Tensor,
    train_states: Mapping[str, Tensor],
    val_features: Tensor,
    val_states: Mapping[str, Tensor],
) -> dict[str, float]:
    """Measure how much of every quantity a linear probe reads from frozen features.

    Every quantity gets its own probe. Every fifth training sample is held out to choose the
    penalty, and the final probe is fitted to all of them. Write an angle as its sine and cosine,
    because a line cannot follow the jump from 360 to 0 degrees.

    Args:
        train_features: Features with shape (N, D).
        train_states: Quantities of the training samples by name, each with shape (N, K).
        val_features: Features to predict from with shape (M, D).
        val_states: Quantities of the validation samples by name, each with shape (M, K).

    Returns:
        The explained share of the variance (R squared) by name. It is 1 for perfect predictions, 0
        for always predicting the mean, and negative for anything worse.

    Raises:
        ValueError: If the two splits do not hold the same quantities, or if there are too few
            training samples to hold any out.
    """
    if train_states.keys() != val_states.keys():
        raise ValueError("both splits must hold the same quantities")
    held_out = torch.arange(len(train_features)) % HOLDOUT_STRIDE == HOLDOUT_STRIDE - 1
    if not held_out.any():
        raise ValueError(f"a state probe needs at least {HOLDOUT_STRIDE} training samples")

    scores = {}
    for name, states in train_states.items():
        candidates = fit_ridge(train_features[~held_out], states[~held_out], PENALTIES)
        fits = [
            explained_variance(probe.predict(train_features[held_out]), states[held_out])
            for probe in candidates
        ]
        penalty = PENALTIES[fits.index(max(fits))]
        (probe,) = fit_ridge(train_features, states, [penalty])
        scores[name] = explained_variance(probe.predict(val_features), val_states[name])
    return scores


def fit_ridge(features: Tensor, states: Tensor, penalties: Sequence[float]) -> list[RidgeProbe]:
    """Fit one linear regression per penalty.

    The loss is the mean squared error plus the penalty times the squared norm of the weights, on
    features standardized with the training mean and standard deviation.

    Args:
        features: Training features with shape (N, D).
        states: Quantities to predict with shape (N, K).
        penalties: Positive L2 penalties.

    Returns:
        The probes, in the order of the penalties.
    """
    mean = features.double().mean(0)
    std = features.double().std(0, correction=0).clamp(min=1e-6)
    inputs = (features.double() - mean) / std
    bias = states.double().mean(0)

    eigenvalues, directions = torch.linalg.eigh(inputs.T @ inputs / len(inputs))
    projected = directions.T @ (inputs.T @ (states.double() - bias) / len(inputs))
    return [
        RidgeProbe(
            weight=directions @ (projected / (eigenvalues.clamp(min=0) + penalty)[:, None]),
            bias=bias,
            mean=mean,
            std=std,
        )
        for penalty in penalties
    ]


def explained_variance(predictions: Tensor, states: Tensor) -> float:
    """Compute R squared over all dimensions of a quantity together.

    Args:
        predictions: Predictions with shape (N, K).
        states: Correct values with shape (N, K).

    Returns:
        One minus the squared error over the variance, or NaN if the quantity never changes.
    """
    states = states.double()
    error = (predictions - states).square().sum()
    spread = (states - states.mean(0)).square().sum()
    return (1 - error / spread).item() if spread > 0 else float("nan")
