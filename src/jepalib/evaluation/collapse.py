"""Measures of representation collapse.

A model collapses to a point when every input gets the same representation, and to a subspace when
the representations differ in only a few directions. The standard deviation catches the first and
the effective rank the second, so neither is enough alone.
"""

import torch
from torch import Tensor


@torch.no_grad()
def collapse_metrics(representations: Tensor) -> dict[str, Tensor]:
    """Measure how much representations differ between the samples of a batch.

    Args:
        representations: Representations with shape (B, D), or (B, N, D) for N per sample.

    Returns:
        The standard deviation over samples, averaged over positions and dimensions, as
        embedding_std, and the effective rank of the mean representation of each sample as
        effective_rank.
    """
    representations = representations.float()
    per_sample = representations if representations.ndim == 2 else representations.mean(1)
    return {
        "embedding_std": representations.std(0).mean(),
        "effective_rank": effective_rank(per_sample),
    }


@torch.no_grad()
def effective_rank(features: Tensor) -> Tensor:
    """Count the directions that features spread over, weighted by their variance.

    This is the exponential of the entropy of the normalized covariance eigenvalues (Roy and
    Vetterli, 2007). It does not depend on the scale of the features.

    Args:
        features: Features with shape (B, D).

    Returns:
        A scalar between 1 and min(B - 1, D), or NaN if any feature is not finite.
    """
    with torch.autocast(features.device.type, enabled=False):
        centered = features.float() - features.float().mean(0)
        num_samples, dim = centered.shape
        gram = centered @ centered.T if num_samples < dim else centered.T @ centered
        if not gram.isfinite().all():
            return gram.new_tensor(float("nan"))

        eigenvalues = torch.linalg.eigvalsh(gram).clamp(min=0)
        shares = eigenvalues / eigenvalues.sum().clamp(min=torch.finfo(gram.dtype).tiny)
        return torch.special.entr(shares).sum().exp()
