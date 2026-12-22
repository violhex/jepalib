"""Sketched isotropic Gaussian regularization (SIGReg).

Reference: https://arxiv.org/abs/2511.08544, Algorithm 1
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.functional_collectives import all_reduce


@dataclass(frozen=True, slots=True, kw_only=True)
class SIGReg:
    """Penalty for embeddings that do not look like a standard Gaussian.

    Projects the embeddings onto random directions, then compares the characteristic function of
    every projection with that of a standard Gaussian (the Epps-Pulley test).

    Attributes:
        num_directions: Number of random directions.
        limit: Bound of the integration interval [-limit, limit].
        num_points: Number of integration points. Too few of them miss a wrong variance.
    """

    num_directions: int = 1024
    limit: float = 5.0
    num_points: int = 17

    def __post_init__(self) -> None:
        """Validate the sketch and the integration grid."""
        if self.num_directions < 1:
            raise ValueError(f"num_directions must be positive, got {self.num_directions}")
        if self.limit <= 0:
            raise ValueError(f"limit must be positive, got {self.limit}")
        if self.num_points < 2:
            raise ValueError(f"num_points must be at least 2, got {self.num_points}")

    def __call__(self, embeddings: Tensor, seed: int) -> Tensor:
        """Compute the penalty in float32, over the batches of all processes.

        Every process must pass a batch of the same size and the same seed.

        Args:
            embeddings: Embeddings with shape (..., B, K). Each batch of B is tested on its own.
            seed: Seed of the random directions.

        Returns:
            The scalar penalty, averaged over directions and leading dimensions. It is about 1.06
            for standard Gaussian embeddings at any batch size.
        """
        with torch.autocast(embeddings.device.type, enabled=False):
            projections = embeddings.float() @ self._directions(embeddings, seed)
            points = torch.linspace(
                -self.limit, self.limit, self.num_points, device=embeddings.device
            )
            gaussian = torch.exp(-points.square() / 2)

            angles = projections.unsqueeze(-1) * points
            real, imaginary, batch_size = _mean_over_processes(
                angles.cos().mean(-3), angles.sin().mean(-3), embeddings.shape[-2]
            )

            gap = (real - gaussian).square() + imaginary.square()
            return batch_size * torch.trapezoid(gap * gaussian, points, dim=-1).mean()

    def _directions(self, embeddings: Tensor, seed: int) -> Tensor:
        """Draw random unit vectors.

        Args:
            embeddings: Embeddings to match in dimension and device.
            seed: Seed of the draw.

        Returns:
            Directions with shape (K, num_directions).
        """
        device = embeddings.device
        generator = torch.Generator(device=device).manual_seed(seed)
        directions = torch.randn(
            embeddings.shape[-1], self.num_directions, generator=generator, device=device
        )
        return directions / directions.norm(dim=0)


def _mean_over_processes(
    real: Tensor, imaginary: Tensor, batch_size: int
) -> tuple[Tensor, Tensor, int]:
    """Average a characteristic function over processes, keeping gradients.

    Args:
        real: Real part on this process.
        imaginary: Imaginary part on this process.
        batch_size: Number of embeddings on this process.

    Returns:
        Both parts for the global batch, and its size.
    """
    group = dist.group.WORLD if dist.is_initialized() else None
    if group is None or group.size() == 1:
        return real, imaginary, batch_size

    world_size = group.size()
    total = all_reduce(torch.stack([real, imaginary]), "sum", group)
    mean_real, mean_imaginary = (total / world_size).unbind(0)
    return mean_real, mean_imaginary, batch_size * world_size
