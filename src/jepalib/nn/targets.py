"""Sources of the representations that a JEPA predicts."""

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True, slots=True, kw_only=True)
class EMATarget:
    """Target encoder that follows the trained encoder as an exponential moving average.

    Attributes:
        start: Momentum at the first step.
        end: Momentum at the last step.
    """

    start: float = 0.996
    end: float = 1.0

    def __post_init__(self) -> None:
        """Validate the momentum range."""
        if not 0.0 <= self.start <= self.end <= 1.0:
            raise ValueError(
                f"momentum must satisfy 0 <= start <= end <= 1, got {self.start} and {self.end}"
            )

    def build[ModuleT: nn.Module](self, encoder: ModuleT) -> ModuleT:
        """Copy an encoder into a frozen target encoder.

        Args:
            encoder: Encoder trained by gradient descent.

        Returns:
            The copy, in evaluation mode and without gradients.
        """
        target = copy.deepcopy(encoder)
        target.requires_grad_(False)
        return target.eval()

    def momentum(self, step: int, total_steps: int) -> float:
        """Compute the momentum of a linear schedule.

        Args:
            step: Current optimizer step.
            total_steps: Number of optimizer steps that the schedules are stretched over.

        Returns:
            The momentum at the current step.
        """
        return self.start + (self.end - self.start) * step / total_steps

    @torch.no_grad()
    def update(self, target: nn.Module, encoder: nn.Module, momentum: float) -> None:
        """Move the target encoder toward the trained encoder.

        Args:
            target: Target encoder to update in place.
            encoder: Encoder trained by gradient descent.
            momentum: Fraction of the target encoder to keep.
        """
        for target_param, param in zip(target.parameters(), encoder.parameters(), strict=True):
            target_param.mul_(momentum).add_(param, alpha=1.0 - momentum)


def normalize_targets(representations: Tensor) -> Tensor:
    """Normalize the representations that a predictor has to match, token by token.

    Args:
        representations: Output of the target encoder with shape (..., D).

    Returns:
        Representations in float32, each with zero mean and unit variance over its dimensions.
    """
    return F.layer_norm(representations.float(), representations.shape[-1:])
