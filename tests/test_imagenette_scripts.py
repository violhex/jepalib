import os
import signal
import subprocess
import sys
import tarfile
import time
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
        echo finished >work_dir/lejepa_sweep/finished_trials.jsonl
        if [[ -e fail_sweep ]]; then exit 1; fi
        if [[ -e slow_sweep ]]; then exec sleep 30; fi
        echo 'best setting' >work_dir/lejepa_sweep/sweep.json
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


@pytest.mark.parametrize(("setting", "precision"), [({}, "bf16"), ({"PRECISION": "no"}, "no")])
def test_imagenette_trains_in_the_chosen_precision(
    tmp_path: Path, commands: Path, setting: dict[str, str], precision: str
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    script = ["bash", SCRIPTS / "imagenette.sh", "2", "7"]
    inherited = {name: value for name, value in os.environ.items() if name != "PRECISION"}
    subprocess.run(script, cwd=tmp_path, check=True, timeout=10, env=inherited | setting)
    assert f" --mixed_precision {precision} " in (tmp_path / "calls").read_text()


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
    assert "imagenette_dev" in (commands / "sweep_dataset.json").read_text()
    assert (commands / "sweep.json").exists()
    assert not (commands / "sweep.json.part").exists()


def test_sweep_can_report_into_its_own_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Path
) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    run_dir = tmp_path / "work_dir" / "lejepa_sweep"
    run_dir.mkdir(parents=True)
    (run_dir / "finished_trials.jsonl").symlink_to(run_dir / "finished_trials.jsonl")
    monkeypatch.setenv("RESULTS_DIR", "work_dir/lejepa_sweep")
    script = ["bash", SCRIPTS / "sweep_imagenette.sh", "4", "20"]
    subprocess.run(script, cwd=tmp_path, check=True, timeout=60)
    assert (run_dir / "finished_trials.jsonl").read_text() == "finished\n"
    assert not (run_dir / "finished_trials.jsonl").is_symlink()
    assert (run_dir / "sweep.json").exists()


def test_sweep_prints_a_result_that_it_cannot_copy(tmp_path: Path, commands: Path) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    (commands / "sweep.json.part").mkdir(parents=True)
    (commands / "sweep.json.part" / "sweep.json").mkdir()
    script = ["bash", SCRIPTS / "sweep_imagenette.sh", "4", "20"]
    result = subprocess.run(script, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert "sweep.json, its content is:\nbest setting" in result.stderr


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
    run_dir = tmp_path / "work_dir" / "lejepa_sweep"
    run_dir.mkdir(parents=True)
    script = ["bash", SCRIPTS / "sweep_imagenette.sh", "4", "20"]
    for failure, sweeps in (("stop", 0), ("fail_sweep", 1)):
        for path in (commands / "sweep.json", commands / "gpu.csv", run_dir / "sweep.json"):
            path.write_text("earlier sweep")
        (commands / "lejepa_sweep.log").write_text("earlier sweep")
        (tmp_path / failure).touch()
        assert subprocess.run(script, cwd=tmp_path, capture_output=True, timeout=60).returncode
        (tmp_path / failure).unlink()
        calls = (tmp_path / "calls").read_text().splitlines()
        assert sum(call.startswith("sweep ") for call in calls) == sweeps
        assert not (commands / "sweep.json").exists()
        assert not any("earlier sweep" in path.read_text() for path in commands.iterdir())


def test_results_folder_takes_one_sweep_at_a_time(tmp_path: Path, commands: Path) -> None:
    commands.mkdir()
    script = ["flock", commands, "bash", SCRIPTS / "sweep_imagenette.sh", "4", "20"]
    result = subprocess.run(script, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert "another sweep is writing" in result.stderr


def test_killed_sweep_keeps_its_finished_trials(tmp_path: Path, commands: Path) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    (tmp_path / "slow_sweep").touch()
    script = ["bash", SCRIPTS / "sweep_imagenette.sh", "4", "20"]
    finished = commands / "finished_trials.jsonl"
    lock = ["flock", "--nonblock", "work_dir/lejepa_sweep.lock", "true"]
    with subprocess.Popen(
        script,
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as running:
        give_up_at = time.monotonic() + 30
        while not (finished.exists() and finished.read_text()):
            assert time.monotonic() < give_up_at
            time.sleep(0.05)
        assert subprocess.run(lock, cwd=tmp_path).returncode == 1
        os.killpg(running.pid, signal.SIGKILL)
    assert finished.read_text() == "finished\n"
    assert not finished.is_symlink()
    assert subprocess.run(lock, cwd=tmp_path).returncode == 0


@pytest.mark.parametrize(
    "flag", ["--val_split=val", "--work=elsewhere", "--learn=1e-3", "--drop_path=0.1"]
)
def test_sweep_keeps_its_own_settings(tmp_path: Path, commands: Path, flag: str) -> None:
    (tmp_path / DATA).mkdir(parents=True)
    (tmp_path / "data" / "imagenette_dev").mkdir()
    (tmp_path / "data" / "imagenette_dev" / "dataset.json").touch()
    commands.mkdir()
    (commands / "sweep.json").write_text("earlier sweep")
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
    assert (commands / "sweep.json").read_text() == "earlier sweep"


@pytest.mark.parametrize(
    ("counts", "flags", "problem"),
    [
        (("0", "20"), (), "num_trials"),
        (("4", "0"), (), "epochs must be positive"),
        (("4", "20"), ("--train_images_per_class", "0"), "samples per class"),
        (("4", "20"), ("--patch_size", "7"), "patch_size"),
    ],
)
def test_sweep_with_a_refused_value_keeps_earlier_results(
    tmp_path: Path, commands: Path, counts: tuple[str, str], flags: tuple[str, ...], problem: str
) -> None:
    commands.mkdir()
    (commands / "sweep.json").write_text("earlier sweep")
    script = ["bash", SCRIPTS / "sweep_imagenette.sh", *counts, *flags]
    result = subprocess.run(script, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert problem in result.stderr
    assert not (tmp_path / "calls").exists()
    assert (commands / "sweep.json").read_text() == "earlier sweep"
