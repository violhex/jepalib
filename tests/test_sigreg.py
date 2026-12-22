import math
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from jepalib.nn import SIGReg

GAUSSIAN_MEAN = math.sqrt(2 * math.pi) - math.sqrt(2 * math.pi / 3)


def mean_penalty(embeddings: list[Tensor]) -> float:
    sigreg = SIGReg()
    return sum(sigreg(x, seed).item() for seed, x in enumerate(embeddings)) / len(embeddings)


@pytest.mark.parametrize("batch_size", [128, 1024])
def test_gaussian_embeddings_score_the_analytic_mean(batch_size: int) -> None:
    torch.manual_seed(0)
    score = mean_penalty([torch.randn(batch_size, 64) for _ in range(20)])
    assert score == pytest.approx(GAUSSIAN_MEAN, rel=0.1)


def test_broken_embeddings_score_higher() -> None:
    torch.manual_seed(0)
    basis = torch.linalg.qr(torch.randn(64, 8))[0].T * math.sqrt(8)

    assert mean_penalty([torch.zeros(256, 64)]) == pytest.approx(104.7, abs=0.1)
    assert mean_penalty([2 * torch.randn(256, 64) for _ in range(5)]) == pytest.approx(63, rel=0.1)
    assert mean_penalty([torch.randn(256, 8) @ basis for _ in range(5)]) > 5


def test_matches_the_formula_written_out() -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(6, 3, dtype=torch.float32)
    sigreg = SIGReg(num_directions=2, num_points=5)
    generator = torch.Generator().manual_seed(7)
    directions = torch.randn(3, 2, generator=generator)
    directions /= directions.norm(dim=0)

    points = [-5.0, -2.5, 0.0, 2.5, 5.0]
    total = 0.0
    for direction in directions.T:
        shadow = (embeddings @ direction).tolist()
        heights = []
        for t in points:
            gaussian = math.exp(-(t**2) / 2)
            real = sum(math.cos(t * u) for u in shadow) / 6
            imaginary = sum(math.sin(t * u) for u in shadow) / 6
            heights.append(((real - gaussian) ** 2 + imaginary**2) * gaussian)
        total += 6 * 2.5 * (sum(heights) - (heights[0] + heights[-1]) / 2)

    assert sigreg(embeddings, seed=7).item() == pytest.approx(total / 2, rel=1e-5)


def test_leading_dimensions_are_separate_batches() -> None:
    torch.manual_seed(0)
    views = torch.randn(3, 32, 8) * torch.tensor([0.5, 1.0, 2.0])[:, None, None]
    sigreg = SIGReg(num_directions=16)
    expected = torch.stack([sigreg(view, seed=1) for view in views]).mean()
    torch.testing.assert_close(sigreg(views, seed=1), expected)


def test_seed_selects_the_directions() -> None:
    embeddings = torch.randn(32, 8)
    sigreg = SIGReg(num_directions=4)
    assert sigreg(embeddings, seed=1) == sigreg(embeddings, seed=1)
    assert sigreg(embeddings, seed=1) != sigreg(embeddings, seed=2)


def test_autocast_does_not_lower_the_precision() -> None:
    embeddings = torch.randn(32, 8)
    expected = SIGReg()(embeddings, seed=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert SIGReg()(embeddings, seed=0) == expected


def test_gradients_spread_out_nearly_collapsed_embeddings() -> None:
    torch.manual_seed(0)
    embeddings = (0.01 * torch.randn(256, 32)).requires_grad_()
    optimizer = torch.optim.Adam([embeddings], lr=0.05)
    sigreg = SIGReg(num_directions=256)
    for step in range(100):
        optimizer.zero_grad()
        sigreg(embeddings, seed=step).backward()
        optimizer.step()
    assert embeddings.std(0).mean().item() == pytest.approx(1.0, abs=0.1)


def _penalize_half_of_the_batch(rank: int, folder: Path) -> None:
    dist.init_process_group("gloo", init_method=(folder / "init").as_uri(), rank=rank, world_size=2)
    embeddings, weight = torch.load(folder / "input.pt")
    weight.requires_grad_()
    penalty = SIGReg()(embeddings.chunk(2)[rank] @ weight, seed=0)
    penalty.backward()
    dist.all_reduce(weight.grad)
    if rank == 0:
        torch.save((penalty.detach(), weight.grad / 2), folder / "output.pt")
    dist.destroy_process_group()


def test_two_processes_match_one(tmp_path: Path) -> None:
    torch.manual_seed(0)
    embeddings, weight = torch.randn(64, 16), torch.randn(16, 16)
    torch.save((embeddings, weight), tmp_path / "input.pt")
    mp.spawn(partial(_penalize_half_of_the_batch, folder=tmp_path), nprocs=2)
    penalty, gradient = torch.load(tmp_path / "output.pt")

    weight.requires_grad_()
    expected = SIGReg()(embeddings @ weight, seed=0)
    expected.backward()
    torch.testing.assert_close(penalty, expected.detach())
    torch.testing.assert_close(gradient, weight.grad)


@pytest.mark.parametrize("field", ["num_directions", "limit", "num_points"])
def test_invalid_config_raises(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        SIGReg(**{field: 0})
