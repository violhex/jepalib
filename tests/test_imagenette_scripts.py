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
if [[ $1 == sync ]]; then exit 0; fi
[[ "$1 $2" == 'run --no-sync' ]] || exit 9
shift 2
case "$1 $2" in
    'python scripts/describe_images.py')
        [[ -d "$3" ]] || exit 8
        printf '{"dataset":"%s"}\\n' "${3##*/}"
        ;;
    'python scripts/check_flags.py') exec "$PYTHON" "$CHECK_FLAGS" "${@:3}" ;;
    'jepalib prepare')
        echo "prepare ${*:3}" >>calls
        mkdir "$5"
        [[ ! -e stop ]] || exit 1
        touch "$5/dataset.json"
        ;;
    'jepalib sweep')
        echo "sweep ${*:3}" >>calls
        mkdir -p work_dir/lejepa_sweep/ray/{earlier,trial}
        echo earlier >work_dir/lejepa_sweep/ray/earlier/result.json
        touch -d yesterday work_dir/lejepa_sweep/ray/earlier/result.json
        sleep 0.05
        echo finished >work_dir/lejepa_sweep/ray/trial/result.json
        touch work_dir/lejepa_sweep/sweep.json
        ;;
    'python -') cat >/dev/null; echo "initialize ${*:3}" >>calls ;;
    'jepalib evaluate') echo "evaluate $3" >>calls; printf '%s\\n' "${@:3}" ;;
    'accelerate launch')
        echo "train ${*:3}" >>calls
        mkdir -p work_dir/lejepa_seed7/checkpoint_1
        touch work_dir/lejepa_seed7/{config.json,checkpoint_1/model.safetensors}
        ;;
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
    monkeypatch.setenv("PYTHON", sys.executable)
    monkeypatch.setenv("CHECK_FLAGS", str(SCRIPTS / "check_flags.py"))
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

    monkeypatch.setenv("UPLOAD_DIR", "uploaded models")
    models = ("seed0/last", "seed0/checkpoint_1", "seed/0_last")
    for model in models:
        checkpoint = tmp_path / "uploaded models" / model
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.safetensors").touch()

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


def test_score_needs_a_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    monkeypatch.setenv("UPLOAD_DIR", "nothing")
    result = subprocess.run(
        ["bash", SCRIPTS / "score.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    assert "no checkpoints in nothing" in result.stderr
    assert [path.name for path in commands.iterdir()] == ["dataset.json"]


def test_score_refuses_names_that_cannot_be_copied_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    monkeypatch.setenv("UPLOAD_DIR", "models")
    for name in ("lambda0.05_seed0", "odd\\name"):
        checkpoint = tmp_path / "models" / name / "last"
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.safetensors").touch()
    result = subprocess.run(
        ["bash", SCRIPTS / "score.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    assert "rename odd\\name/last/model.safetensors" in result.stderr
    assert not (tmp_path / "calls").exists()


def test_imagenette_scores_before_and_after_training(tmp_path: Path, commands: Path) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    subprocess.run(
        ["bash", SCRIPTS / "imagenette.sh", "2", "7", "--", "--drop_path", "0.1"],
        cwd=tmp_path,
        check=True,
        timeout=60,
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
    model, training = (f" {calls[index]} " for index in (0, 3))
    assert model.startswith(" initialize ") and training.startswith(" train ")
    assert model.split()[1:] == training.split()[training.split().index("--experiment_name") :]
    assert calls[1:3] == [f"evaluate {untrained}"] * 2
    assert calls[4:] == [f"evaluate {trained}"] * 2
    for flags in (f"--path_to_data {DATA}", "--epochs 2", "--seed 7", "--drop_path 0.1"):
        assert f" {flags} " in training


def test_imagenette_does_not_score_an_earlier_checkpoint(tmp_path: Path, commands: Path) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    (tmp_path / "work_dir" / "lejepa_seed7" / "checkpoint_1").mkdir(parents=True)
    result = subprocess.run(
        ["bash", SCRIPTS / "imagenette.sh", "2", "7"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1
    assert "exists already" in result.stderr
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("flag", [["--epochs", "3"], ["--epoch=3"], ["--seed", "8"]])
def test_imagenette_keeps_its_own_settings(tmp_path: Path, commands: Path, flag: list[str]) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    result = subprocess.run(
        ["bash", SCRIPTS / "imagenette.sh", "2", "7", "--", *flag],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert "extra flags cannot" in result.stderr
    assert not (tmp_path / "calls").exists()


def test_sweep_prepares_the_data_completely_and_ranks_on_dev(
    tmp_path: Path, commands: Path
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    script = ["bash", str(SCRIPTS / "sweep_imagenette.sh"), "4", "20"]

    (tmp_path / "stop").touch()
    assert subprocess.run(script, cwd=tmp_path, capture_output=True, timeout=60).returncode
    assert not (tmp_path / "data" / "imagenette_dev").exists()

    (tmp_path / "stop").unlink()
    subprocess.run([*script, "--seeds", "2"], cwd=tmp_path, check=True, timeout=60)
    prepared, sweep = (tmp_path / "calls").read_text().splitlines()[1:]
    assert prepared.startswith("prepare ")
    for flags in ("--val_split dev", "--num_trials 4", "--epochs 20", "--seeds 2"):
        assert f" {flags} " in f"{sweep} "
    assert (commands / "finished_trials.jsonl").read_text() == "finished\n"
    assert (commands / "sweep.json").exists()
    assert not (commands / "sweep.json.part").exists()


def test_only_one_sweep_runs_at_a_time(tmp_path: Path, commands: Path) -> None:
    (tmp_path / "work_dir").mkdir()
    commands.mkdir(exist_ok=True)
    (commands / "sweep.json").write_text("running sweep")
    script = ["flock", "work_dir/lejepa_sweep.lock", "bash", SCRIPTS / "sweep_imagenette.sh"]
    result = subprocess.run(
        [*script, "4", "20"], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 1
    assert "another sweep is running" in result.stderr
    assert (commands / "sweep.json").read_text() == "running sweep"
    assert not (tmp_path / "calls").exists()


def test_failed_sweep_leaves_no_earlier_results(tmp_path: Path, commands: Path) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    commands.mkdir(exist_ok=True)
    (commands / "sweep.json").write_text("earlier sweep")
    (tmp_path / "stop").touch()
    script = ["bash", SCRIPTS / "sweep_imagenette.sh", "4", "20"]
    assert subprocess.run(script, cwd=tmp_path, capture_output=True, timeout=60).returncode
    assert not (commands / "sweep.json").exists()


@pytest.mark.parametrize("flag", ["--val_split=val", "--experiment_name=x", "--work=elsewhere"])
def test_sweep_keeps_its_own_settings(tmp_path: Path, commands: Path, flag: str) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    (tmp_path / "data" / "imagenette_dev").mkdir()
    (tmp_path / "data" / "imagenette_dev" / "dataset.json").touch()
    result = subprocess.run(
        ["bash", SCRIPTS / "sweep_imagenette.sh", "4", "20", flag],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert "extra flags cannot" in result.stderr
    assert not (tmp_path / "calls").exists()
