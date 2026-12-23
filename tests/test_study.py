import json
import math
import subprocess
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from PIL import Image

from jepalib.cli import main
from jepalib.study import (
    Step,
    Study,
    StudyError,
    add_evidence,
    format_report,
    redo,
    review_form,
    write_match,
)
from jepalib.study import runner as study_runner
from jepalib.study.gate import MATCH_PARTS, permutation_p_value, verdict

FLAGS = [
    *("--img_size", "32", "--patch_size", "4", "--small_crop_size", "16"),
    *("--encoder_embed_dim", "16", "--encoder_depth", "1", "--encoder_num_heads", "2"),
    *("--num_directions", "32", "--projector_hidden_dim", "32", "--per_gpu_batch_size", "8"),
]
TRIALS = 10


def make_plan() -> dict[str, Any]:
    earlier = {"0": 0.50, "1": 0.51, "2": 0.52}
    return {
        "question": "Does tuning help?",
        "expected": "a gain of 2 points",
        "disproved_by": "no gain",
        "data_licence": "made up here",
        "data_bias": "random colors",
        "misuse": "none known",
        "author": "ada",
        "metric": "knn_top1",
        "min_gain": 0.01,
        "arms": [
            {"name": "tuned", "variant": "lejepa", "flags": FLAGS},
            {
                "name": "old",
                "variant": "lejepa",
                "untuned_because": "it is the current default",
                "scores": {"knn_top1": earlier, "linear_top1": earlier},
                "source": "README.md",
            },
        ],
        "sources": {"paper": "a", "official_code": "b"},
        "no_independent_code_because": "none was found",
        "tolerances": dict.fromkeys(MATCH_PARTS, 1e-3),
        "trials": TRIALS,
        "sweep_epochs": 1,
        "sweep_seeds": [0],
        "short_epochs": 2,
        "confirm_epochs": 1,
        "confirm_seeds": [10, 11, 12],
        "tuning_images": {"train": 16, "dev": 8},
        "confirm_images": {"train": 16, "val": 8},
        "scored_per_class": {"train": 8, "dev": 4, "val": 4},
        "min_embedding_std": 1e-9,
        "min_effective_rank": 1.0,
        "script": "scripts/study_imagenette.sh",
        "max_cost": {"short": 1, "sweep": 1, "confirm": 1},
        "max_hours": {"short": 1, "sweep": 1, "confirm": 1},
    }


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "study"
    folder.mkdir()
    write_plan(folder, make_plan())
    return folder


@pytest.fixture
def data(tmp_path: Path) -> Path:
    generator = torch.Generator().manual_seed(0)
    for split, count in (("train", 8), ("dev", 4), ("val", 4)):
        for label in range(2):
            folder = tmp_path / "images" / split / f"class_{label}"
            folder.mkdir(parents=True)
            for index in range(count):
                pixels = torch.randint(0, 100, (40, 40, 3), generator=generator, dtype=torch.uint8)
                pixels[..., label] += 150
                Image.fromarray(pixels.numpy()).save(folder / f"{index}.png")
    return tmp_path / "images"


def write_plan(root: Path, plan: dict[str, Any]) -> None:
    (root / "plan.json").write_text(json.dumps(plan))


def add_match(root: Path, error: float = 0.0, parts: tuple[str, ...] = MATCH_PARTS) -> None:
    rows = [
        {
            "arm": "tuned",
            "part": part,
            "against": "official_code",
            "name": part,
            "ours": 1.0 + error,
            "reference": 1.0,
        }
        for part in parts
    ]
    write_match(
        Study(root),
        rows,
        command="python compare.py",
        reference="b",
        differences=["the probe"],
        not_checked=["speed"],
    )


def add_review(root: Path, step: Step, reviewer: str = "grace", passed: bool = True) -> list[str]:
    study = Study(root)
    form = review_form(study, step)
    form["reviewer"] = reviewer
    for answer in form["criteria"].values():
        answer |= {"passed": passed, "evidence": "log.txt"}
    path = root.parent / "review.json"
    path.write_text(json.dumps(form))
    return add_evidence(study, step, path)


def add_sweep(root: Path, count: int = TRIALS, **changes: Any) -> list[str]:
    study = Study(root)
    trials = [
        {
            "params": {"training": {"learning_rate": 1e-3 * (index + 1)}},
            "metrics": {"knn_top1": 0.1 * index, "train_loss": math.inf if index == 0 else 1.0},
        }
        for index in range(count)
    ]
    space = {"training": {"learning_rate": {"low": 1e-3, "high": 1e-2, "log": True}}}
    evidence = {
        **study.stamp(Step.SWEEP),
        "data": study.read(Step.SHORT)["data"],
        "split": "dev",
        "epochs": 1,
        "seeds": [0],
        "arms": {"tuned": {"space": space, "trials": trials}},
        **changes,
    }
    path = root.parent / "sweep.json"
    path.write_text(json.dumps(evidence))
    return add_evidence(study, Step.SWEEP, path)


def add_short(root: Path, **changes: Any) -> list[str]:
    study = Study(root)
    run = {
        "losses": [1.0, 0.5],
        "trained": {"embedding_std": 0.5, "effective_rank": 5.0},
        "seconds_per_epoch": 1.0,
        "scoring_seconds": 1.0,
        **changes,
    }
    evidence = {
        **study.stamp(Step.SHORT),
        "data": {"images": {"train": 16, "dev": 8, "val": 8}, "fingerprint": "0" * 16},
        "arms": {"tuned": {"run": run, "sweep_trials": 1}},
    }
    path = root.parent / "short.json"
    path.write_text(json.dumps(evidence))
    return add_evidence(study, Step.SHORT, path)


def add_confirm(root: Path, **changes: Any) -> list[str]:
    study = Study(root)
    result = {
        "params": study.best_params(study.plan.tuned_arms[0]),
        "runs": [
            {"seed": seed, "trained": {"knn_top1": score, "linear_top1": score}}
            for seed, score in zip((10, 11, 12), (0.6, 0.61, 0.62), strict=True)
        ],
        **changes,
    }
    evidence = {
        **study.stamp(Step.CONFIRM),
        "data": {"images": {"train": 16, "val": 8}, "fingerprint": "0" * 16},
        "split": "val",
        "epochs": 1,
        "arms": {"tuned": result},
    }
    path = root.parent / "confirm.json"
    path.write_text(json.dumps(evidence))
    return add_evidence(study, Step.CONFIRM, path)


def advance(root: Path, last: Step) -> None:
    for step in Step:
        match step:
            case Step.MATCH:
                add_match(root)
            case Step.MATCH_REVIEW | Step.FINAL_REVIEW:
                assert add_review(root, step) == []
            case Step.SHORT:
                assert add_short(root) == []
            case Step.SWEEP:
                assert add_sweep(root) == []
            case Step.CONFIRM:
                assert add_confirm(root) == []
        if step is last:
            return


def passed(root: Path) -> list[Step]:
    return [status.step for status in Study(root).status() if status.passed]


@pytest.mark.parametrize("step", list(Step)[1:])
def test_no_step_can_be_skipped(root: Path, step: Step) -> None:
    with pytest.raises(StudyError, match=f"{step} may not start, because match is open"):
        Study(root).require_ready(step)


def test_complete_study_reports_a_verdict(root: Path) -> None:
    advance(root, Step.FINAL_REVIEW)
    assert passed(root) == list(Step)
    report = format_report(Study(root))
    assert "Not final" not in report
    assert "tuned against old: better (+10.0 points, p = 0.05)" in report
    assert "**not tuned**: it is the current default" in report
    assert "close to the edge" in report
    assert "## Failed trials\n\n- tuned: " in report


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"confirm_seeds": [0, 1, 2]}, "must not appear"),
        ({"confirm_seeds": [10, 11]}, "3 confirmation seeds"),
        ({"disproved_by": " "}, "disproved_by is empty"),
        ({"trials": 3}, "at least 10 trials"),
        ({"no_independent_code_because": None}, "independent_code"),
        ({"tolerances": {}}, "tolerance for loss"),
        ({"max_cost": {}}, "max_cost"),
    ],
)
def test_incomplete_plan_is_refused(root: Path, change: dict[str, Any], problem: str) -> None:
    write_plan(root, make_plan() | change)
    with pytest.raises(StudyError, match=problem):
        Study(root)


def test_match_needs_every_part_within_tolerance(root: Path) -> None:
    add_match(root, error=0.01, parts=("loss",))
    problems = Study(root).status()[0].problems
    assert any("loss is 1.01 instead of 1" in problem for problem in problems)
    assert any("gradients was not compared" in problem for problem in problems)


def test_author_cannot_review_and_doubts_block(root: Path) -> None:
    add_match(root)
    assert add_review(root, Step.MATCH_REVIEW, reviewer="Ada")
    redo(Study(root), Step.MATCH_REVIEW, "reviewed by the author")
    assert add_review(root, Step.MATCH_REVIEW, passed=False)
    with pytest.raises(StudyError, match="did not pass"):
        Study(root).require_ready(Step.SHORT)


@pytest.mark.parametrize(
    "changes",
    [
        {"losses": [1.0, float("nan")]},
        {"losses": [1.0, 1.1]},
        {"trained": {"embedding_std": 0.0, "effective_rank": 5.0}},
        {"trained": {"embedding_std": 0.5, "effective_rank": float("nan")}},
        {"seconds_per_epoch": 3600.0},
    ],
)
def test_broken_or_slow_short_run_blocks_the_sweep(root: Path, changes: dict[str, Any]) -> None:
    advance(root, Step.MATCH_REVIEW)
    assert add_short(root, **changes)
    with pytest.raises(StudyError, match="because short is open"):
        Study(root).require_ready(Step.SWEEP)


@pytest.mark.parametrize("changes", [{"count": 9}, {"split": "val"}, {"seeds": [5]}])
def test_unequal_sweep_blocks_the_confirmation(root: Path, changes: dict[str, Any]) -> None:
    advance(root, Step.SHORT)
    assert add_sweep(root, **changes)
    with pytest.raises(StudyError, match="because sweep is open"):
        Study(root).require_ready(Step.CONFIRM)


def test_confirmation_must_use_the_best_setting(root: Path) -> None:
    advance(root, Step.SWEEP)
    assert add_confirm(root, params={"training": {"learning_rate": 0.5}})
    with pytest.raises(StudyError):
        format_report(Study(root))


def test_later_changes_undo_the_steps(root: Path) -> None:
    advance(root, Step.FINAL_REVIEW)
    write_plan(root, make_plan() | {"min_gain": 0.02})
    assert passed(root) == []
    write_plan(root, make_plan())
    assert passed(root) == list(Step)

    path = root / "short.json"
    path.write_text(path.read_text().replace("0.5", "0.4"))
    assert passed(root) == list(Step)[:3]
    assert all(not status.passed for status in Study(root, code="0" * 16).status())


def test_redo_keeps_the_old_evidence_and_its_reason(root: Path) -> None:
    advance(root, Step.CONFIRM)
    with pytest.raises(StudyError, match="already has evidence"):
        Study(root).require_ready(Step.SWEEP)
    folder = redo(Study(root), Step.SWEEP, "a wider range")
    assert {path.name for path in folder.iterdir()} == {
        "plan.json",
        "sweep.json",
        "confirm.json",
        "reason.txt",
    }
    add_sweep(root)
    add_confirm(root)
    assert "01-sweep: a wider range" in format_report(Study(root))


def test_verdict_needs_a_gain_beyond_chance() -> None:
    assert permutation_p_value([3, 4, 5], [0, 1, 2]) == pytest.approx(0.05)
    assert verdict([0.83, 0.84, 0.85], [0.80, 0.81, 0.82], 0.01) == "better"
    assert verdict([0.80, 0.81, 0.82], [0.83, 0.84, 0.85], 0.01) == "worse"
    assert verdict([0.81, 0.84, 0.85], [0.80, 0.81, 0.82], 0.01) == "no clear difference"
    assert verdict([0.803, 0.804, 0.805], [0.80, 0.801, 0.802], 0.01) == "no clear difference"


def test_training_steps_run_as_planned(
    root: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_sweep(*args: Any) -> None:
        config, sweep_config = args[2], args[3]
        trials = [
            {
                "params": {"training": {"learning_rate": 1e-4 * (index + 1)}},
                "metrics": {"knn_top1": 0.5},
            }
            for index in range(sweep_config.num_trials)
        ]
        config.run_dir.mkdir(parents=True, exist_ok=True)
        (config.run_dir / "sweep_trials.json").write_text(json.dumps(trials))

    monkeypatch.setattr(study_runner, "sweep", fake_sweep)
    folders = ["--path_to_data", str(data), "--working_directory", str(tmp_path / "work")]
    folders += ["--output", str(tmp_path / "out"), "--num_workers", "0"]
    with pytest.raises(SystemExit, match="may not start"):
        main(["study", "run", str(root), "short", *folders])

    advance(root, Step.MATCH_REVIEW)
    for step in ("short", "sweep", "confirm"):
        main(["study", "run", str(root), step, *folders])
        source = tmp_path / "out" / f"{step}.json"
        if step == "short":
            record = json.loads(source.read_text())
            record["arms"]["tuned"]["run"]["losses"] = [1.0, 0.5]
            source.write_text(json.dumps(record))
        main(["study", "add", str(root), step, str(source)])
    runs = json.loads((root / "confirm.json").read_text())["arms"]["tuned"]["runs"]
    assert [run["seed"] for run in runs] == [10, 11, 12]
    assert len({run["losses"][0] for run in runs}) == 3


def test_nothing_is_rented_for_a_step_that_may_not_start(
    vast: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse() -> None:
        raise AssertionError("asked Vast.ai")

    monkeypatch.setattr(vast, "connect_to_vast", refuse)
    with pytest.raises(SystemExit, match="sweep may not start"):
        vast.main(["run", "--name", "x", "--study", str(root), "--step", "sweep"])
    with pytest.raises(SystemExit):
        vast.main(["run", "--name", "x", "--", "scripts/imagenette.sh", "1", "0"])


def test_rental_takes_command_and_limits_from_the_plan(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vast, "ROOT", tmp_path)
    root = tmp_path / "studies" / "tuning"
    root.mkdir(parents=True)
    write_plan(root, make_plan())
    advance(root, Step.MATCH_REVIEW)
    for command in (["init", "-q"], ["add", "."]):
        subprocess.run(["git", *command], check=True, cwd=tmp_path)
    args = Namespace(study=root, step="short", commit=None, command=[], max_hours=9, max_cost=9)
    with pytest.raises(SystemExit, match="commit and push"):
        vast.apply_study(args)
    identity = ["-c", "user.name=a", "-c", "user.email=a@b.c"]
    subprocess.run(["git", *identity, "commit", "-qm", "x"], check=True, cwd=tmp_path)
    vast.apply_study(args)
    assert args.command == ["scripts/study_imagenette.sh", "studies/tuning", "short"]
    assert (args.max_hours, args.max_cost) == (1, 1)
