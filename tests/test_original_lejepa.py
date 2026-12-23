"""Tests of the runner for the authors' own LeJEPA."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn

SCRIPT = Path(__file__).parents[1] / "originals" / "lejepa_imagenette" / "authors.py"
PROGRAM = """
import torch, wandb
from torch import nn

def draw(values):
    return [values[i] for i in range(len(values))]

def main():
    wandb.init(project="LeJEPA", config={})
    torch.manual_seed(0)
    net, probe = nn.Linear(2, 2), nn.Linear(2, 1)
    opt = torch.optim.AdamW([*net.parameters(), *probe.parameters()], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LinearLR(opt, 0.1, total_iters=6)
    scaler = torch.amp.GradScaler(enabled=False)
    for epoch in range(6):
        loss = probe(net(torch.rand(4, 2))).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        wandb.log({"train/lejepa": loss.item()})
        wandb.log({"test/acc": sum(draw([0.25, 0.5])), "test/epoch": epoch})
    wandb.finish()

if __name__ == "__main__":
    main()
"""


@pytest.fixture(scope="module")
def authors() -> ModuleType:
    """Load the script, which is not part of the package."""
    spec = importlib.util.spec_from_file_location("authors", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_changed_page_is_refused(authors: ModuleType) -> None:
    with pytest.raises(ValueError, match="hash"):
        authors.extract_code(b"```python\nprint()\n```")


def test_a_resumed_run_ends_like_an_uninterrupted_one(authors: ModuleType, tmp_path: Path) -> None:
    whole = authors.Recorder(tmp_path / "whole", save_every=2)
    authors.run_code(PROGRAM, whole, [])

    broken = authors.Recorder(tmp_path / "broken", save_every=2)
    log = broken.log

    def stop_early(values: dict[str, float]) -> None:
        log(values)
        if values.get("test/epoch") == 4:
            raise KeyboardInterrupt

    broken.log = stop_early
    with pytest.raises(KeyboardInterrupt):
        authors.run_code(PROGRAM, broken, [])
    assert [path.name for path in broken.checkpoints()] == [
        "checkpoint_0002.pt",
        "checkpoint_0004.pt",
    ]
    again = authors.Recorder(tmp_path / "broken", save_every=2)
    authors.run_code(PROGRAM, again, [])

    assert again.steps.read_bytes() == whole.steps.read_bytes()
    rows = [json.loads(line) for line in again.epochs.read_text().splitlines()]
    assert [row["test/epoch"] for row in rows] == list(range(6))
    ends = [torch.load(run.checkpoints()[-1], weights_only=False) for run in (whole, again)]
    assert [end["epoch"] for end in ends] == [6, 6]
    for name in ("net", "probe"):
        for first, second in zip(*(end[name].values() for end in ends), strict=True):
            assert torch.equal(first, second)


def test_a_new_run_ignores_logs_without_a_checkpoint(authors: ModuleType, tmp_path: Path) -> None:
    recorder = authors.Recorder(tmp_path)
    recorder.steps.write_text("left over\n")
    assert recorder.restore({"net": nn.Linear(1, 1)}) == 0
    assert not recorder.steps.exists()


def test_a_short_run_is_no_result(authors: ModuleType, tmp_path: Path) -> None:
    recorder = authors.Recorder(tmp_path)
    recorder.log({"test/acc": 0.9, "test/epoch": 0})
    with pytest.raises(ValueError, match="1 epochs instead of 800"):
        authors.summarize(recorder)
