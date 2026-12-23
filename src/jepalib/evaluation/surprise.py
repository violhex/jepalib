"""Violation of expectation: is a model more surprised by what cannot happen?

Follows the pairwise test of Garrido et al. (https://arxiv.org/abs/2502.11831), where surprise is
the distance between predicted and observed representations. Impossible clips can also be harder to
predict for boring reasons, so the clips here come in sets of four. Two possible clips, A and B,
swap their endings to make two impossible ones. Every beginning and every ending then appears once
on each side.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class SurpriseResult:
    """Outcome of a violation-of-expectation test.

    Attributes:
        accuracy: Fraction of sets whose impossible clips surprise more. Chance is 0.5.
        relative_surprise: Mean surprise at impossible clips over the mean at possible ones, minus
            one.
    """

    accuracy: float
    relative_surprise: float


def swap_endings(first: Tensor, second: Tensor, num_frames: int) -> tuple[Tensor, Tensor]:
    """Exchange everything after the first frames of two batches of clips.

    Args:
        first: Clips with shape (B, C, T, H, W).
        second: Clips with the same shape.
        num_frames: Number of frames that stay.

    Returns:
        The beginnings of first with the endings of second, and the other way around.

    Raises:
        ValueError: If the shapes differ, or if one of the parts would be empty.
    """
    if first.shape != second.shape:
        raise ValueError(f"the clips have shapes {first.shape} and {second.shape}")
    if not 0 < num_frames < first.shape[2]:
        raise ValueError(f"num_frames must be between 0 and {first.shape[2]}, got {num_frames}")
    return (
        torch.cat([first[:, :, :num_frames], second[:, :, num_frames:]], dim=2),
        torch.cat([second[:, :, :num_frames], first[:, :, num_frames:]], dim=2),
    )


def score_surprise(possible: Tensor, impossible: Tensor) -> SurpriseResult:
    """Compare the surprise at possible and impossible clips.

    Args:
        possible: Surprise at both possible clips of every set with shape (N, 2).
        impossible: Surprise at both impossible clips of every set with shape (N, 2).

    Returns:
        The result. A tie counts as half a success.

    Raises:
        ValueError: If the shapes differ or do not hold two clips per set.
    """
    if possible.shape != impossible.shape or possible.ndim != 2 or possible.shape[1] != 2:
        raise ValueError(
            f"expected two tensors with shape (N, 2), got {possible.shape} and {impossible.shape}"
        )
    expected, unexpected = possible.double().sum(1), impossible.double().sum(1)
    wins = (unexpected > expected).double() + 0.5 * (unexpected == expected).double()
    return SurpriseResult(
        accuracy=wins.mean().item(),
        relative_surprise=(unexpected.mean() / expected.mean() - 1).item(),
    )
