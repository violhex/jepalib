"""Finding the same sample again among many others.

A probe on a few classes can do well on features that only keep the class. This asks for more: given
one view of a sample, find another view of that same sample. The score is the information recovered
in bits (https://arxiv.org/abs/2608.20516), which is 0 for guessing.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalResult:
    """Quality of a search for the same sample.

    Attributes:
        bits: Recovered information per sample. Guessing gives 0 on average.
        max_bits: Bits of a perfect search among this many samples.
        top1: Fraction of samples whose other view is the closest. Views that tie share the credit.
    """

    bits: float
    max_bits: float
    top1: float


@torch.no_grad()
def score_retrieval(queries: Tensor, candidates: Tensor, chunk_size: int = 512) -> RetrievalResult:
    """Search for the other view of every sample by cosine similarity.

    Args:
        queries: Features of one view of every sample with shape (N, D).
        candidates: Features of the other view, in the same order, with shape (N, D).
        chunk_size: Number of queries searched at once.

    Returns:
        The recovered bits. Candidates that are equally similar share their ranks, so features that
        are the same for every sample score exactly 0.

    Raises:
        ValueError: If the two views do not match, or if there are fewer than two samples.
    """
    if queries.shape != candidates.shape:
        raise ValueError(f"the views have shapes {queries.shape} and {candidates.shape}")
    num_samples = len(queries)
    if num_samples < 2:
        raise ValueError("retrieval needs at least two samples")

    bank = F.normalize(candidates.double(), dim=1)
    better, tied = [], []
    for start, chunk in enumerate(queries.split(chunk_size)):
        similarity = F.normalize(chunk.double(), dim=1) @ bank.T
        rows = torch.arange(len(chunk), device=chunk.device)
        correct = similarity[rows, start * chunk_size + rows, None]
        ties = (similarity - correct).abs() <= 1e-12
        better.append(((similarity > correct) & ~ties).sum(1))
        tied.append(ties.sum(1))

    above, equal = torch.cat(better).double(), torch.cat(tied).double()
    mean_log_rank = (torch.lgamma(above + equal + 1) - torch.lgamma(above + 1)) / equal
    chance = math.lgamma(num_samples + 1) / num_samples
    return RetrievalResult(
        bits=(chance - mean_log_rank.mean().item()) / math.log(2),
        max_bits=chance / math.log(2),
        top1=((above == 0) / equal).mean().item(),
    )
