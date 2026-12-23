import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "benchmark.sh"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="requires a Linux shell")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    stub = tmp_path / "bin" / "uv"
    stub.parent.mkdir()
    stub.write_text('#!/bin/bash\necho "$*"\n')
    stub.chmod(0o755)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "dataset.json").touch()
    checkpoint = tmp_path / "earlier" / "seed_0" / "checkpoint_20"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_text("earlier")
    monkeypatch.setenv("PATH", f"{stub.parent}:{os.defpath}")
    monkeypatch.setenv("DATA_DIR", "data")
    monkeypatch.setenv("RESULTS_DIR", "results")
    monkeypatch.setenv("UPLOAD_DIR", "earlier")
    return tmp_path


def run_script(folder: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", SCRIPT, *arguments], cwd=folder, capture_output=True, text=True, timeout=10
    )


def test_an_earlier_run_continues_in_an_empty_folder(folder: Path) -> None:
    saved_step = folder / "earlier/seed_0/non_finite.pt"
    saved_step.touch()
    (folder / "results_upload.part/interrupted").mkdir(parents=True)
    result = run_script(folder, "ijepa", "0")
    assert result.returncode == 0, result.stderr
    assert saved_step.exists() and not (folder / "results/ijepa/seed_0/non_finite.pt").exists()
    weights = folder / "results/ijepa/seed_0/checkpoint_20/model.safetensors"
    assert weights.read_text() == "earlier"
    assert weights.samefile(folder / "earlier/seed_0/checkpoint_20/model.safetensors")
    assert not (folder / "results_upload.part").exists()
    assert "--seeds 0\n" in result.stdout
    assert "--save_failed_step" not in result.stdout


def test_a_failed_step_is_only_saved_when_asked_for(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAVE_FAILED_STEP", "0")
    assert "--save_failed_step" not in run_script(folder, "ijepa", "0").stdout
    monkeypatch.setenv("SAVE_FAILED_STEP", "1")
    assert "--save_failed_step" in run_script(folder, "lejepa", "0").stdout


def test_an_earlier_run_never_mixes_with_another(folder: Path) -> None:
    weights = folder / "results/ijepa/seed_0/checkpoint_20/model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_text("other")
    result = run_script(folder, "ijepa", "0")
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert "--seeds" not in result.stdout
    assert weights.read_text() == "other"


def test_a_call_without_seeds_stops(folder: Path) -> None:
    result = run_script(folder, "ijepa")
    assert result.returncode != 0
    assert "compare" not in result.stdout
