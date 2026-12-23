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
    (tmp_path / "earlier" / "plan.json").touch()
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
    result = run_script(folder, "ijepa", "0")
    assert result.returncode == 0, result.stderr
    assert saved_step.exists() and not (folder / "results/ijepa/seed_0/non_finite.pt").exists()
    weights = folder / "results/ijepa/seed_0/checkpoint_20/model.safetensors"
    assert weights.read_text() == "earlier"
    assert weights.samefile(folder / "earlier/seed_0/checkpoint_20/model.safetensors")
    assert not list((folder / "results").glob(".import.*"))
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


def test_an_earlier_run_needs_its_plan(folder: Path) -> None:
    (folder / "earlier/plan.json").unlink()
    result = run_script(folder, "ijepa", "0")
    assert result.returncode == 1 and "no plan.json" in result.stderr
    assert not (folder / "results/ijepa").exists()


def test_an_earlier_run_can_lie_in_the_results_folder(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (folder / "earlier").rename(folder / "results")
    monkeypatch.setenv("UPLOAD_DIR", "results")
    result = run_script(folder, "ijepa", "0")
    assert result.returncode == 0, result.stderr
    for run in ("results", "results/ijepa"):
        weights = folder / run / "seed_0/checkpoint_20/model.safetensors"
        assert weights.read_text() == "earlier"
    assert not list((folder / "results").glob("**/.import.*"))


def test_two_runs_of_a_variant_never_share_a_folder(folder: Path) -> None:
    (folder / "results").mkdir()
    lock = folder / "results/.ijepa.lock"
    with subprocess.Popen(
        ["flock", lock, "-c", "echo locked; read"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as other:
        assert other.stdout is not None and other.stdout.readline() == "locked\n"
        result = run_script(folder, "ijepa", "0")
        assert run_script(folder, "lejepa", "0").returncode == 0
        other.communicate("\n")
    assert result.returncode == 1 and "another benchmark of ijepa is running" in result.stderr
    assert not (folder / "results/ijepa").exists()
    assert run_script(folder, "ijepa", "0").returncode == 0


def test_a_call_without_seeds_stops(folder: Path) -> None:
    result = run_script(folder, "ijepa")
    assert result.returncode != 0
    assert "compare" not in result.stdout


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_failed_seed_is_retried_once_before_moving_on(
    folder: Path, monkeypatch: pytest.MonkeyPatch, retry_succeeds: bool
) -> None:
    monkeypatch.setenv("FAIL_ATTEMPTS", "1" if retry_succeeds else "2")
    (folder / "bin" / "uv").write_text("""#!/bin/bash
if [[ $3 == accelerate ]]; then
    seed=${@: -1}
    echo "seed $seed" >> calls
    if [[ $seed == 0 ]] && [[ $(wc -l < calls) -le $FAIL_ATTEMPTS ]]; then
        echo "attempt failed" >&2
        exit 17
    fi
    echo "attempt succeeded"
else
    echo "compare" >> calls
    echo "comparison report"
fi
""")

    result = run_script(folder, "ijepa", "0", "1")

    calls = (folder / "calls").read_text().splitlines()
    log = (folder / "results" / "ijepa_seed0.log").read_text().splitlines()
    report = folder / "results" / "ijepa.md"
    if retry_succeeds:
        assert result.returncode == 0, result.stderr
        assert calls == ["seed 0", "seed 0", "seed 1", "compare"]
        assert log == ["attempt failed", "attempt succeeded"]
        assert report.read_text() == "comparison report\n"
    else:
        assert result.returncode == 17
        assert calls == ["seed 0", "seed 0"]
        assert log == ["attempt failed", "attempt failed"]
        assert not report.exists()


def test_unprepared_dataset_is_rejected_before_training(folder: Path) -> None:
    (folder / "data" / "dataset.json").unlink()

    result = run_script(folder, "ijepa", "0")

    assert result.returncode == 1
    assert "data is not a prepared dataset" in result.stderr
    assert not (folder / "results").exists()
