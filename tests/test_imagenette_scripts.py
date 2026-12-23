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
    'python -') cat >/dev/null ;;
    'jepalib evaluate') printf '%s\\n' "${@:3}" ;;
    'accelerate launch') ;;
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
            archive.addfile(directory)

    monkeypatch.setenv("UPLOAD_DIR", "uploaded models")
    checkpoints = ("run_a/last", "run/a_last")
    for name in checkpoints:
        checkpoint = tmp_path / "uploaded models" / name
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.safetensors").touch()

    subprocess.run(["bash", SCRIPTS / "score.sh"], cwd=tmp_path, check=True, timeout=10)

    curl_args = tmp_path / "curl.args"
    if cached:
        assert not curl_args.exists()
    else:
        assert curl_args.read_text().splitlines()[-1].endswith("/imagenette2-320.tgz")
    assert (commands / "dataset.json").read_text().strip() == '{"dataset":"imagenette2-320"}'
    for name in checkpoints:
        logs = commands / "runs" / name
        assert_evaluations(logs / "default.log", logs / "all.log", f"uploaded models/{name}")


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
    assert_evaluations(
        commands / "lejepa_seed7_untrained.log",
        commands / "lejepa_seed7_untrained_all.log",
        "work_dir/lejepa_seed7_untrained/initial",
    )
    assert_evaluations(
        commands / "lejepa_seed7_eval.log",
        commands / "lejepa_seed7_eval_all.log",
        "work_dir/lejepa_seed7/checkpoint_1",
    )
