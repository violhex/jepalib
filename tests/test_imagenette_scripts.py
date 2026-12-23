import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
DATA = "data/imagenette2-320"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="requires a Linux shell")


@pytest.fixture
def commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "nproc": "echo 64",
        "curl": 'printf "%s\\n" "$@" > curl.args; cat imagenette.tgz',
        "nvidia-smi": 'if [[ "$*" == *--loop* ]]; then exec sleep 30; fi',
        "uv": """\
[[ "$1 $2" == 'run --no-sync' ]] || exit 9
shift 2
case "$1 $2" in
    'python scripts/describe_images.py')
        [[ -d "$3" ]] || exit 8
        printf '{"dataset":"%s"}\\n' "${3##*/}"
        ;;
    'python -') cat >/dev/null; echo "initialize ${*:3}" >>calls ;;
    'jepalib evaluate') echo "evaluate $3" >>calls; printf '%s\\n' "${@:3}" ;;
    'accelerate launch') echo "train ${*:3}" >>calls ;;
    *) exit 9 ;;
esac
""",
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.defpath}")
    monkeypatch.setenv("RESULTS_DIR", "reported results")
    return tmp_path / "reported results"


def assert_evaluations(default_log: Path, all_log: Path, checkpoint: str) -> None:
    default = [checkpoint, "--path_to_data", DATA, "--num_workers", "24"]
    assert default_log.read_text().splitlines() == default
    assert all_log.read_text().splitlines() == [
        *default,
        "--train_images_per_class",
        "2000",
        "--val_images_per_class",
        "1000",
    ]


@pytest.mark.parametrize("cached", [True, False])
def test_score_uses_320px_data_and_writes_both_evaluations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path, cached: bool
) -> None:
    if cached:
        (tmp_path / DATA).mkdir(parents=True)
    else:
        with tarfile.open(tmp_path / "imagenette.tgz", "w:gz") as archive:
            directory = tarfile.TarInfo("imagenette2-320")
            directory.type = tarfile.DIRTYPE
            directory.mode = 0o755
            archive.addfile(directory)

    monkeypatch.setenv("UPLOAD_DIR", "uploaded models" if cached else "uploaded models//")
    models = ("seed0/last", "seed0/checkpoint_1", "seed/0_last", ".hidden/last")
    for model in models:
        checkpoint = tmp_path / "uploaded models" / model
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.safetensors").touch()
    linked = tmp_path / "elsewhere" / "last"
    (linked / "deeper" / "copy").mkdir(parents=True)
    (linked / "model.safetensors").touch()
    (linked / "deeper" / "copy" / "model.safetensors").touch()
    (tmp_path / "uploaded models" / "linked").symlink_to(linked.parent)
    (tmp_path / "uploaded models" / "seed0" / "last" / "loop").symlink_to(tmp_path)
    models = (*models, "linked/last")

    subprocess.run(["bash", SCRIPTS / "score.sh"], cwd=tmp_path, check=True, timeout=10)

    curl_args = tmp_path / "curl.args"
    if cached:
        assert not curl_args.exists()
    else:
        assert curl_args.read_text().splitlines()[-1].endswith("/imagenette2-320.tgz")
    assert (commands / "dataset.json").read_text().strip() == '{"dataset":"imagenette2-320"}'
    for model in models:
        scores = commands / "scores" / model
        assert_evaluations(scores / "default.log", scores / "all.log", f"uploaded models/{model}")


def test_interrupted_download_is_not_used(tmp_path: Path, commands: Path) -> None:
    broken = tmp_path / "imagenette.tgz"
    with tarfile.open(broken, "w:gz") as archive:
        directory = tarfile.TarInfo("imagenette2-320")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        archive.add(__file__, "imagenette2-320/image")
    complete = broken.read_bytes()
    script = ["bash", str(SCRIPTS / "fetch_imagenette.sh"), "320"]

    broken.write_bytes(complete[: len(complete) // 2])
    assert subprocess.run(script, cwd=tmp_path, capture_output=True, timeout=10).returncode
    assert not (tmp_path / DATA).exists()

    broken.write_bytes(complete)
    subprocess.run(script, cwd=tmp_path, check=True, timeout=10)
    assert (tmp_path / DATA / "image").read_bytes() == Path(__file__).read_bytes()
    assert [path.name for path in (tmp_path / "data").iterdir()] == ["imagenette2-320"]


@pytest.mark.parametrize("exists", [True, False])
def test_score_needs_a_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path, exists: bool
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    if exists:
        (tmp_path / "nothing").mkdir()
    monkeypatch.setenv("UPLOAD_DIR", "nothing")
    result = subprocess.run(
        ["bash", SCRIPTS / "score.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    problem = "no checkpoints" if exists else "could not list every checkpoint"
    assert f"{problem} in nothing" in result.stderr
    assert [path.name for path in commands.iterdir()] == ["dataset.json"]


@pytest.mark.parametrize("folder", ["run", "benchmark/lejepa/seed_0/checkpoint_1"])
def test_score_leaves_no_checkpoint_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path, folder: str
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    monkeypatch.setenv("UPLOAD_DIR", "models")
    for name in ("good/last", folder):
        (tmp_path / "models" / name).mkdir(parents=True)
        (tmp_path / "models" / name / "model.safetensors").touch()
    script = ["bash", SCRIPTS / "score.sh"]
    result = subprocess.run(script, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 1
    assert f"scored: {folder}/model.safetensors" in result.stderr
    assert "good" not in result.stderr
    assert not (tmp_path / "calls").exists()


def test_score_refuses_names_that_cannot_be_copied_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    monkeypatch.setenv("UPLOAD_DIR", "models")
    for name in ("lambda0.05_seed0", "odd\\name", "odd name"):
        checkpoint = tmp_path / "models" / name / "last"
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.safetensors").touch()
    result = subprocess.run(
        ["bash", SCRIPTS / "score.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "rename odd name/last/model.safetensors",
        "rename odd\\name/last/model.safetensors",
    ]
    assert not (tmp_path / "calls").exists()


def test_imagenette_scores_before_and_after_training(tmp_path: Path, commands: Path) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    checkpoint = tmp_path / "work_dir" / "lejepa_seed7" / "checkpoint_1"
    checkpoint.mkdir(parents=True)
    (checkpoint.parent / "config.json").touch()
    (checkpoint / "model.safetensors").touch()

    subprocess.run(
        ["bash", SCRIPTS / "imagenette.sh", "2", "7"], cwd=tmp_path, check=True, timeout=10
    )

    assert not (tmp_path / "curl.args").exists()
    assert (commands / "dataset.json").read_text().strip() == '{"dataset":"imagenette2-320"}'
    untrained, trained = (
        "work_dir/lejepa_seed7_untrained/initial",
        "work_dir/lejepa_seed7/checkpoint_1",
    )
    for label, model in (("untrained", untrained), ("eval", trained)):
        log = commands / f"lejepa_seed7_{label}.log"
        assert_evaluations(log, log.with_stem(f"{log.stem}_all"), model)

    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[0] == "initialize lejepa_seed7 7"
    assert calls[1:3] == [f"evaluate {untrained}"] * 2
    assert calls[4:] == [f"evaluate {trained}"] * 2
    training = f" {calls[3]} "
    assert training.startswith(" train ")
    for flags in (f"--path_to_data {DATA}", "--epochs 2", "--seed 7"):
        assert f" {flags} " in training
