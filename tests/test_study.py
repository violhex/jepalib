import hashlib
import json
import math
import shutil
import subprocess
from argparse import Namespace
from collections.abc import Callable
from dataclasses import replace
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
    gate,
    redo,
    review_form,
    write_match,
)
from jepalib.study import runner as study_runner
from jepalib.study.gate import MATCH_PARTS, hash_file, permutation_p_value, verdict
from jepalib.tuning.sweep import run_trial

FLAGS = [
    *("--img_size", "32", "--patch_size", "4", "--small_crop_size", "16"),
    *("--encoder_embed_dim", "16", "--encoder_depth", "1", "--encoder_num_heads", "2"),
    *("--num_directions", "32", "--projector_hidden_dim", "32", "--per_gpu_batch_size", "8"),
]
TRIALS = 10


def digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def save_models(folder: Path, *names: str) -> None:
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / f"{digest(name)}.safetensors").write_bytes(name.encode())


def make_plan() -> dict[str, Any]:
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
                "flags": FLAGS,
                "models": {str(seed): digest(f"old {seed}") for seed in range(3)},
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
        "max_rescore_gap": 0.002,
        "min_batch_std": 1e-9,
        "min_embedding_std": 1e-9,
        "min_effective_rank": 1.0,
        "script": "scripts/study_imagenette.sh",
        "max_cost": {"short": 1, "sweep": 1, "confirm": 1, "rescore": 1},
        "max_hours": {"short": 1, "sweep": 1, "confirm": 1, "rescore": 1},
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
    rows = study.read(Step.MATCH)["rows"] if step is Step.MATCH_REVIEW else None
    form = review_form(study, step, rows)
    form["reviewer"] = reviewer
    for answer in form["criteria"].values():
        answer |= {"passed": passed, "evidence": "log.txt"}
    path = root.parent / "review.json"
    path.write_text(json.dumps(form))
    return add_evidence(study, step, path)


def add_sweep(
    root: Path,
    count: int = TRIALS,
    diverged: int = 1,
    space: dict[str, Any] | None = None,
    **changes: Any,
) -> list[str]:
    study = Study(root)
    trials = [
        {
            "params": {"training": {"learning_rate": 1e-3 * (index + 1)}},
            "metrics": {
                "knn_top1": 0.1 * index,
                "train_loss": math.inf if index < diverged else 1.0,
            },
            "models": [digest(f"trial {index}")] if index >= diverged else [],
        }
        for index in range(count)
    ]
    space = space or {"training": {"learning_rate": {"low": 1e-3, "high": 1e-2, "log": True}}}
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
    save_models(path.parent / "models", *(f"trial {index}" for index in range(count)))
    return add_evidence(study, Step.SWEEP, path)


def add_short(root: Path, *, untuned: dict[str, Any] | None = None, **changes: Any) -> list[str]:
    study = Study(root)
    run = {
        "losses": [1.0, 0.5],
        "batches": {"embedding_std": 0.5, "effective_rank": 5.0},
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
    if untuned is not None:
        evidence["arms"]["old"] = {"run": run | untuned, "sweep_trials": 0}
    path = root.parent / "short.json"
    path.write_text(json.dumps(evidence))
    return add_evidence(study, Step.SHORT, path)


def add_confirm(root: Path, **changes: Any) -> list[str]:
    study = Study(root)
    result = {
        "params": study.best_params(study.plan.tuned_arms[0]),
        "runs": [
            {
                "seed": seed,
                "trained": {"knn_top1": score, "linear_top1": score},
                "model": digest(f"new {seed}"),
            }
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
    save_models(path.parent / "models", "new 10", "new 11", "new 12")
    return add_evidence(study, Step.CONFIRM, path)


def add_rescore(root: Path, change: Callable[[dict[str, Any]], None] | None = None) -> list[str]:
    study = Study(root)
    confirm, sweep = study.read(Step.CONFIRM), study.read(Step.SWEEP)
    earlier = dict(zip(study.plan.arms[1].models.items(), (0.50, 0.51, 0.52), strict=True))
    evidence = {
        **study.stamp(Step.RESCORE),
        "data": confirm["data"],
        "tuning_data": sweep["data"],
        "arms": {
            "tuned": {
                "val": [
                    {"seed": str(run["seed"]), "model": run["model"], "scores": run["trained"]}
                    for run in confirm["arms"]["tuned"]["runs"]
                ],
                "dev": [
                    {
                        "models": trial["models"],
                        "knn_top1": trial["metrics"]["knn_top1"] if trial["models"] else None,
                    }
                    for trial in sweep["arms"]["tuned"]["trials"]
                ],
            },
            "old": {
                "val": [
                    {
                        "seed": seed,
                        "model": model,
                        "scores": {"knn_top1": score, "linear_top1": score},
                    }
                    for (seed, model), score in earlier.items()
                ],
                "dev": [],
            },
        },
    }
    if change:
        change(evidence)
    path = root.parent / "rescore.json"
    path.write_text(json.dumps(evidence))
    return add_evidence(study, Step.RESCORE, path)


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
            case Step.RESCORE:
                assert add_rescore(root) == []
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
        ({"max_rescore_gap": 0.01}, "max_rescore_gap"),
        ({"confirm_seeds": [10, 11, 12, 12]}, "appears twice"),
        ({"sweep_seeds": [0, 5]}, "count up by one"),
        ({"metric": "loss"}, "metric must be one of"),
        ({"min_gain": 0, "max_rescore_gap": 0}, "min_gain must be positive"),
        ({"sweep_epochs": 0}, "at least one epoch"),
        ({"short_epochs": 1}, "short_epochs must be at least two"),
        ({"tuning_images": {"train": 16}}, "tuning_images needs train, dev"),
    ],
)
def test_incomplete_plan_is_refused(root: Path, change: dict[str, Any], problem: str) -> None:
    write_plan(root, make_plan() | change)
    with pytest.raises(StudyError, match=problem):
        Study(root)


@pytest.mark.parametrize(
    ("arm", "change", "problem"),
    [
        (1, {"name": "tuned"}, "two arms with different names"),
        (0, {"untuned_because": "no time"}, "at least one arm must be tuned"),
        (0, {"flags": [*FLAGS, "--seed", "3"]}, "must leave --seed to the plan"),
        (1, {"untuned_because": " "}, "needs a reason for not being tuned"),
        (0, {"models": {"5": digest("a")}, "source": "a"}, "cannot bring earlier models"),
        (1, {"source": ""}, "needs the source of its earlier models"),
        (1, {"models": {"0": digest("a")}}, "needs 3 earlier models"),
    ],
)
def test_incomplete_arm_is_refused(
    root: Path, arm: int, change: dict[str, Any], problem: str
) -> None:
    plan = make_plan()
    plan["arms"][arm] |= change
    write_plan(root, plan)
    with pytest.raises(StudyError, match=problem):
        Study(root)


def test_plan_needs_two_arms_and_a_file(root: Path) -> None:
    plan = make_plan()
    write_plan(root, plan | {"arms": plan["arms"][:1]})
    with pytest.raises(StudyError, match="two arms"):
        Study(root)
    (root / "plan.json").unlink()
    with pytest.raises(StudyError, match="does not exist"):
        Study(root)


@pytest.mark.parametrize(
    ("step", "keys", "value", "problem"),
    [
        (Step.MATCH, "command", " ", "command is empty"),
        (Step.MATCH, "not_checked", "speed", "must be a list"),
        (Step.SHORT, "step", "sweep", "this is evidence for sweep"),
        (Step.MATCH_REVIEW, "attempt", 2, "it comes from attempt 2, but this is 1"),
        (Step.SHORT, "data fingerprint", "", "no fingerprint"),
        (Step.SHORT, "arms tuned sweep_trials", 0, "the sweep itself was not tried"),
        (Step.SWEEP, "data fingerprint", "1" * 16, "not those of the short test"),
        (Step.SWEEP, "arms tuned trials 1 params training learning_rate", 1e-3, "9 different"),
        (Step.SWEEP, "arms tuned trials 1 models", [], "a trial has 0 saved models"),
        (Step.SWEEP, "arms tuned trials 1 models 0", "a", "no SHA-256 of its saved model"),
        (Step.SWEEP, "arms tuned trials 1 metrics knn_top1", math.nan, "no finite score"),
        (Step.CONFIRM, "split", "dev", "from dev instead of val"),
        (Step.CONFIRM, "epochs", 5, "5 epochs instead of 1"),
        (Step.CONFIRM, "arms tuned runs 0 seed", 13, "seeds are not those of the plan"),
        (Step.CONFIRM, "arms tuned runs 0 trained knn_top1", math.nan, "no finite score"),
    ],
)
def test_changed_evidence_is_refused(
    root: Path, step: Step, keys: str, value: Any, problem: str
) -> None:
    advance(root, Step.RESCORE)
    path = root / f"{step}.json"
    evidence = json.loads(path.read_text())
    *parents, last = [int(key) if key.isdigit() else key for key in keys.split()]
    target = evidence
    for key in parents:
        target = target[key]
    target[last] = value
    path.write_text(json.dumps(evidence))
    statuses = Study(root).status()
    assert problem in "; ".join(statuses[list(Step).index(step)].problems)
    following = statuses[list(Step).index(step) + 1]
    assert f"{step} has not passed" in following.problems


def test_review_criteria_need_evidence(root: Path) -> None:
    add_match(root)
    add_review(root, Step.MATCH_REVIEW)
    path = root / "match_review.json"
    form = json.loads(path.read_text())
    first, second, *_ = form["criteria"]
    form["criteria"][first]["evidence"] = " "
    form["criteria"][second] = {"passed": False, "evidence": "the masks differ"}
    path.write_text(json.dumps(form))
    assert Study(root).status()[1].problems == [
        f"{first} passed without evidence",
        f"{second} did not pass: the masks differ",
    ]


def test_independent_code_has_to_be_compared_for_every_tuned_arm(root: Path) -> None:
    plan = make_plan() | {"no_independent_code_because": None}
    plan["sources"]["independent_code"] = "c"
    write_plan(root, plan)
    add_match(root)
    problem = "tuned: nothing was compared with the independent code"
    assert Study(root).status()[0].problems == [problem]
    evidence = json.loads((root / "match.json").read_text())
    row = {**evidence["rows"][0], "against": "independent_code"}
    for arm, problems in (("old", [problem]), ("tuned", [])):
        rows = [*evidence["rows"], {**row, "arm": arm}]
        (root / "match.json").write_text(json.dumps(evidence | {"rows": rows}))
        assert Study(root).status()[0].problems == problems


def test_retired_run_cannot_come_back(root: Path) -> None:
    advance(root, Step.SHORT)
    old = (root / "short.json").read_bytes()
    redo(Study(root), Step.SHORT, "wrong machine")
    path = root.parent / "late.json"
    path.write_bytes(old)
    with pytest.raises(StudyError, match="it comes from attempt 1, but this is 2"):
        add_evidence(Study(root), Step.SHORT, path)
    assert not Study(root).path(Step.SHORT).exists()


def test_second_evidence_does_not_replace_the_first(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    advance(root, Step.SHORT)
    first = (root / "short.json").read_bytes()
    monkeypatch.setattr(Study, "require_ready", lambda self, step: None)
    with pytest.raises(StudyError, match="someone else"):
        add_evidence(Study(root), Step.SHORT, root / "match.json")
    assert (root / "short.json").read_bytes() == first


def test_time_of_the_rescoring_counts_earlier_models(root: Path) -> None:
    plan = make_plan()
    plan["arms"][1]["models"] = {str(seed): digest(f"old {seed}") for seed in range(9)}
    write_plan(root, plan)
    advance(root, Step.MATCH_REVIEW)
    problems = add_short(root, scoring_seconds=600.0)
    assert any(problem.startswith("rescore would take 4.3 h") for problem in problems)


def test_time_of_the_confirmation_grows_with_its_images(root: Path) -> None:
    images = {"confirm_images": {"train": 32, "val": 16}}
    write_plan(root, make_plan() | images | {"confirm_epochs": 10})
    advance(root, Step.MATCH_REVIEW)
    problems = add_short(root, seconds_per_epoch=60.0, scoring_seconds=90.0)
    assert "confirm would take 1.7 h, the plan allows 1" in problems


def test_plan_cannot_bring_scores(root: Path) -> None:
    plan = make_plan()
    plan["arms"][1]["scores"] = {"knn_top1": {"0": 0.9}}
    write_plan(root, plan)
    with pytest.raises(StudyError, match="scores"):
        Study(root)
    plan = make_plan()
    for value in ("0.9", "0" * 64, plan["arms"][1]["models"]["1"]):
        plan["arms"][1]["models"]["0"] = value
        write_plan(root, plan)
        with pytest.raises(StudyError, match="SHA-256"):
            Study(root)


def test_reviewer_has_to_get_the_same_numbers(root: Path) -> None:
    add_match(root)
    study = Study(root)
    path = root.parent / "review.json"
    rows = study.read(Step.MATCH)["rows"]
    for rerun, problem in (
        ([], "did not run the same comparison"),
        ([{**row, "ours": 1.1} for row in rows], "the reviewer got 1.1"),
    ):
        form = review_form(study, Step.MATCH_REVIEW, rerun)
        form["reviewer"] = "grace"
        for answer in form["criteria"].values():
            answer |= {"passed": True, "evidence": "log.txt"}
        path.write_text(json.dumps(form))
        assert problem in add_evidence(study, Step.MATCH_REVIEW, path)[0]
        redo(study, Step.MATCH_REVIEW, "next case")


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
        {"batches": {"embedding_std": 0.0, "effective_rank": 5.0}},
        {"batches": {"embedding_std": math.nan, "effective_rank": 5.0}},
        {"trained": {"embedding_std": 0.0, "effective_rank": 5.0}},
        {"trained": {"embedding_std": 0.5, "effective_rank": float("nan")}},
        {"seconds_per_epoch": 3600.0},
        {"seconds_per_epoch": math.nan},
        {"seconds_per_epoch": 1000.0},
    ],
)
def test_broken_or_slow_short_run_blocks_the_sweep(root: Path, changes: dict[str, Any]) -> None:
    advance(root, Step.MATCH_REVIEW)
    assert add_short(root, **changes)
    with pytest.raises(StudyError, match="because short is open"):
        Study(root).require_ready(Step.SWEEP)


@pytest.mark.parametrize("embedding_std", [0.0, 0.5])
def test_short_checks_untuned_arms_without_requiring_a_sweep(
    root: Path, embedding_std: float
) -> None:
    plan = make_plan()
    del plan["arms"][1]["models"]
    write_plan(root, plan)
    advance(root, Step.MATCH_REVIEW)
    problems = add_short(
        root, untuned={"trained": {"embedding_std": embedding_std, "effective_rank": 5.0}}
    )
    assert problems == (["old: embedding_std is 0"] if embedding_std == 0 else [])


def claim_confirmed_score(evidence: dict[str, Any]) -> None:
    evidence["arms"]["tuned"]["val"][0]["scores"] = {"knn_top1": 0.6, "linear_top1": 0.5}


def claim_trial_score(evidence: dict[str, Any]) -> None:
    evidence["arms"]["tuned"]["dev"][3]["knn_top1"] -= 0.1


def score_another_model(evidence: dict[str, Any]) -> None:
    evidence["arms"]["old"]["val"][0]["model"] = digest("another")


def repeat_a_model(evidence: dict[str, Any]) -> None:
    rows = evidence["arms"]["old"]["val"]
    rows += [{**rows[0], "scores": {"knn_top1": 0.1, "linear_top1": 0.1}}] * 9


def skip_a_trial(evidence: dict[str, Any]) -> None:
    evidence["arms"]["tuned"]["dev"].pop()


def use_other_images(evidence: dict[str, Any]) -> None:
    evidence["data"] = {**evidence["data"], "fingerprint": "1" * 16}


def leave_out_a_number(evidence: dict[str, Any]) -> None:
    evidence["arms"]["old"]["val"][0]["scores"]["linear_top1"] = math.nan


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (claim_confirmed_score, "linear_top1 of seed 10 was given as 0.6000"),
        (claim_trial_score, "knn_top1 of trial 3 was given as 0.3000"),
        (score_another_model, "not the models of the confirmation"),
        (repeat_a_model, "not the models of the confirmation"),
        (skip_a_trial, "not the models of the sweep"),
        (use_other_images, "not those of the confirm step"),
        (leave_out_a_number, "no finite score"),
    ],
)
def test_scores_need_a_model_that_gives_them(
    root: Path, change: Callable[[dict[str, Any]], None], problem: str
) -> None:
    advance(root, Step.CONFIRM)
    assert problem in " ".join(add_rescore(root, change))
    with pytest.raises(StudyError):
        format_report(Study(root))


def test_every_run_needs_a_model_of_its_own(root: Path) -> None:
    advance(root, Step.SWEEP)
    score = {"knn_top1": 0.6, "linear_top1": 0.6}
    runs = [{"seed": seed, "trained": score, "model": digest("same")} for seed in (10, 11, 12)]
    save_models(root.parent / "models", "same")
    assert add_confirm(root, runs=runs) == ["two runs have the same model"]


@pytest.mark.parametrize(
    "changes",
    [
        {"count": 9},
        {"split": "val"},
        {"seeds": [5]},
        {"space": {"training": {"learning_rate": {"low": 1e-3, "high": 2e-3, "log": True}}}},
        {"diverged": 6},
    ],
)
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


def test_match_cannot_stamp_results_with_a_changed_plan(root: Path) -> None:
    study = Study(root)
    plan = make_plan()
    (root / "plan.json").write_text(json.dumps(plan, sort_keys=True))
    assert study.stamp(Step.MATCH) == Study(root).stamp(Step.MATCH)

    plan["arms"][0]["flags"] = ["--learning_rate", "0.002"]
    write_plan(root, plan)
    with pytest.raises(StudyError, match="the plan changed since it was loaded"):
        write_match(study, [], command="compare", reference="ref", differences=[], not_checked=[])
    assert not study.path(Step.MATCH).exists()


def test_damaged_folders_are_described_instead_of_crashing(root: Path) -> None:
    advance(root, Step.FINAL_REVIEW)
    plan = root / "plan.json"
    plan.write_text(plan.read_text(), encoding="utf-16")
    assert passed(root) == list(Step)
    (root / "sweep.json").unlink()
    problems = {status.step: status.problems for status in Study(root).status()}
    assert "sweep.json is missing" in problems[Step.RESCORE]
    redo(Study(root), Step.CONFIRM, "the sweep is gone")
    (root / "superseded" / ".DS_Store").touch()
    advance_from_sweep(root)
    assert "01-confirm: the sweep is gone" in format_report(Study(root))


def advance_from_sweep(root: Path) -> None:
    assert add_sweep(root) == []
    assert add_confirm(root) == []
    assert add_rescore(root) == []


def test_scoring_code_is_part_of_the_digest(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Path(gate.__file__).parents[1]
    copy = tmp_path / "src" / "jepalib"
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(gate, "__file__", str(copy / "study" / "gate.py"))
    compare = root / "compare.py"
    script = tmp_path / make_plan()["script"]
    script.parent.mkdir()
    for path in (compare, script):
        path.touch()
    advance(root, Step.MATCH)
    for path, changes in (
        (copy / "study" / "report.py", False),
        (copy / "study" / "runner.py", True),
        (compare, True),
        (script, True),
    ):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        assert passed(root) == ([] if changes else [Step.MATCH])
        path.write_bytes(original)
    (copy / "base.py").rename(copy / "bases.py")
    assert passed(root) == []


def test_study_fingerprint_ignores_non_images(data: Path) -> None:
    before = study_runner.describe_data(data)
    folder = data / "train" / "class_0"
    (folder / ".DS_Store").touch()
    (folder / "cache.jpg").mkdir()
    assert study_runner.describe_data(data) == before


def test_study_fingerprint_notices_other_images_of_the_same_size(data: Path) -> None:
    before = study_runner.describe_data(data)
    image = data / "val" / "class_0" / "session" / "extra.png"
    image.parent.mkdir()
    shutil.copyfile(image.parent.parent / "0.png", image)
    nested = study_runner.describe_data(data)
    assert nested["images"]["val"] == before["images"]["val"] + 1
    content = bytearray(image.read_bytes())
    content[-20] ^= 1
    image.write_bytes(content)
    assert study_runner.describe_data(data)["fingerprint"] != nested["fingerprint"]


def test_best_trial_skips_failed_trials_and_preserves_tie_order(root: Path) -> None:
    advance(root, Step.SHORT)
    assert add_sweep(root) == []
    study = Study(root)
    evidence = study.read(Step.SWEEP)
    for trial in evidence["arms"]["tuned"]["trials"]:
        trial["metrics"]["knn_top1"] = 0
    study.path(Step.SWEEP).write_text(json.dumps(evidence))
    assert Step.SWEEP in passed(root)
    assert study.best_params(study.plan.tuned_arms[0]) == {"training": {"learning_rate": 0.002}}


def test_failed_write_preserves_the_last_completed_seed(
    root: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    advance(root, Step.SWEEP)
    output = tmp_path / "out"

    def confirm(*args: Any) -> None:
        evidence, save = args[-3:-1]
        evidence["completed"] = [10]
        save()
        evidence["completed"].append(11)
        save()

    dump = json.dump

    def interrupt(record: dict[str, Any], file: Any, **kwargs: Any) -> None:
        if record["completed"] == [10, 11]:
            file.write("{")
            raise OSError("disk is full")
        dump(record, file, **kwargs)

    monkeypatch.setattr(study_runner, "_run_confirm", confirm)
    monkeypatch.setattr(study_runner.json, "dump", interrupt)
    folders = ["--path_to_data", str(data), "--working_directory", str(tmp_path)]
    with pytest.raises(OSError, match="disk is full"):
        main(["study", "run", str(root), "confirm", *folders, "--output", str(output)])
    evidence = output / "confirm.json"
    assert json.loads(evidence.read_text())["completed"] == [10]
    assert list(output.iterdir()) == [evidence]


def test_diverged_confirmation_keeps_the_other_seeds(
    root: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def train_and_score(*args: Any) -> dict[str, Any]:
        seed = args[2].seed
        if seed == 11:
            raise FloatingPointError("the loss is nan")
        return {"seed": seed, "trained": {"knn_top1": 0.6, "linear_top1": 0.6}}

    monkeypatch.setattr(study_runner, "train_and_score", train_and_score)
    monkeypatch.setattr(study_runner, "_keep_model", lambda *args: digest(str(args[1].seed)))
    advance(root, Step.SWEEP)
    folders = ["--path_to_data", str(data), "--working_directory", str(tmp_path / "work")]
    main(["study", "run", str(root), "confirm", *folders, "--output", str(tmp_path / "out")])
    evidence = tmp_path / "out" / "confirm.json"
    runs = json.loads(evidence.read_text())["arms"]["tuned"]["runs"]
    assert [run["seed"] for run in runs] == [10, 11, 12]
    save_models(evidence.parent / "models", "10", "12")
    assert add_evidence(Study(root), Step.CONFIRM, evidence) == [
        "tuned: seed 11 failed: the loss is nan"
    ]


def test_redo_keeps_the_old_evidence_and_its_reason(root: Path) -> None:
    advance(root, Step.RESCORE)
    with pytest.raises(StudyError, match="already has evidence"):
        Study(root).require_ready(Step.SWEEP)
    folder = redo(Study(root), Step.SWEEP, "a wider range")
    assert {path.name for path in folder.iterdir()} == {
        "plan.json",
        "sweep.json",
        "confirm.json",
        "rescore.json",
        "reason.txt",
    }
    add_sweep(root)
    add_confirm(root)
    add_rescore(root)
    assert "01-sweep: a wider range" in format_report(Study(root))


def test_numbers_that_are_not_finite_never_match() -> None:
    assert gate.relative_gap(math.nan, 1.0) == gate.relative_gap(1.0, math.inf) == math.inf


def test_verdict_needs_a_gain_beyond_chance() -> None:
    assert permutation_p_value([3, 4, 5], [0, 1, 2]) == pytest.approx(0.05)
    assert verdict([0.83, 0.84, 0.85], [0.80, 0.81, 0.82], 0.01) == "better"
    assert verdict([0.80, 0.81, 0.82], [0.83, 0.84, 0.85], 0.01) == "worse"
    assert verdict([0.35] * 3, [0.34] * 3, 0.01) == "better"
    assert verdict([0.351, 0.35, 0.349], [0.341, 0.34, 0.339], 0.01) == "better"
    assert verdict([0.81, 0.84, 0.85], [0.80, 0.81, 0.82], 0.01) == "no clear difference"
    assert verdict([0.80, 0.81, 0.82], [0.81, 0.84, 0.85], 0.01) == "no clear difference"
    assert verdict([0.803, 0.804, 0.805], [0.80, 0.801, 0.802], 0.01) == "no clear difference"


def test_invented_scores_do_not_survive_real_models(
    root: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_sweep(*args: Any, on_trial_end: Callable[[dict[str, Any]], None]) -> None:
        recipe, model_config, config, sweep_config, knn_config = args
        for index in range(sweep_config.num_trials):
            params = {"training": {"learning_rate": 3.1e-4 * (index + 1)}}
            name = f"{config.experiment_name}/trial_{index}"
            trial = replace(config, experiment_name=name)
            metrics = run_trial(params, recipe, model_config, trial, knn_config, sweep_config.seeds)
            on_trial_end({"params": params, "metrics": metrics, "experiment_name": name})

    monkeypatch.setattr(study_runner, "sweep", fake_sweep)
    work, out, models = tmp_path / "work", tmp_path / "out", tmp_path / "models"
    folders = ["--path_to_data", str(data), "--working_directory", str(work), "--num_workers", "0"]
    models.mkdir()
    plan = make_plan()
    for seed in range(3):
        run = ["--experiment_name", f"old_{seed}", "--seed", str(seed), "--epochs", "1"]
        main(["train", "lejepa", *FLAGS, *folders, *run])
        weights = work / f"old_{seed}" / "checkpoint_0" / "model.safetensors"
        shutil.copy(weights, models / f"old_{seed}.safetensors")
        plan["arms"][1]["models"][str(seed)] = hash_file(weights)
    write_plan(root, plan)

    folders += ["--output", str(out)]
    with pytest.raises(SystemExit, match="may not start"):
        main(["study", "run", str(root), "short", *folders])
    advance(root, Step.MATCH_REVIEW)
    for step in ("short", "sweep", "confirm"):
        main(["study", "run", str(root), step, *folders])
        source = out / f"{step}.json"
        if step == "short":
            record = json.loads(source.read_text())
            record["arms"]["tuned"]["run"]["losses"] = [1.0, 0.5]
            source.write_text(json.dumps(record))
        main(["study", "add", str(root), step, str(source)])
    runs = json.loads((root / "confirm.json").read_text())["arms"]["tuned"]["runs"]
    assert [run["seed"] for run in runs] == [10, 11, 12]
    assert len({run["losses"][0] for run in runs}) == 3

    rescore = ["study", "run", str(root), "rescore", *folders]
    rescore += ["--tuning_data", str(data), "--models", str(models)]
    with pytest.raises(SystemExit, match="lacks 13 models"):
        main(rescore)
    shutil.copytree(out / "models", models, dirs_exist_ok=True)
    main(rescore)
    honest = out / "rescore.json"
    main(["study", "add", str(root), "rescore", str(honest)])
    assert "tuned against old" in format_report(Study(root))

    record = json.loads((root / "confirm.json").read_text())
    for run in record["arms"]["tuned"]["runs"]:
        run["trained"] = {"knn_top1": 0.99, "linear_top1": 0.99}
    redo(Study(root), Step.CONFIRM, "plant invented scores")
    record |= Study(root).stamp(Step.CONFIRM)
    (tmp_path / "confirm.json").write_text(json.dumps(record))
    main(["study", "add", str(root), "confirm", str(tmp_path / "confirm.json")])
    main(rescore)
    with pytest.raises(SystemExit, match="was given as 0.9900, the saved model scores"):
        main(["study", "add", str(root), "rescore", str(honest)])

    weights = next(models.glob(f"{runs[0]['model']}*"))
    weights.write_bytes(weights.read_bytes()[:-1] + b"x")
    redo(Study(root), Step.RESCORE, "plant a changed model")
    with pytest.raises(SystemExit, match="lacks 1 models"):
        main(rescore)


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
    identity = ["-c", "user.name=a", "-c", "user.email=a@b.c"]
    for command in (["init", "-q"], ["add", "studies"], [*identity, "commit", "-qm", "plan"]):
        subprocess.run(["git", *command], check=True, cwd=tmp_path)
    models = tmp_path / "my_models"
    models.mkdir()
    (models / "a.safetensors").touch()
    args = Namespace(
        study=root, step="short", commit=None, command=[], max_hours=9, max_cost=9, upload=models
    )
    with pytest.raises(SystemExit, match=r"study_imagenette.sh does not exist"):
        vast.apply_study(args)
    script = tmp_path / "scripts" / "study_imagenette.sh"
    script.parent.mkdir()
    script.touch()
    with pytest.raises(SystemExit, match="commit and push"):
        vast.apply_study(args)
    for command in (["add", "scripts"], [*identity, "commit", "-qm", "x"]):
        subprocess.run(["git", *command], check=True, cwd=tmp_path)
    with pytest.raises(SystemExit, match="commit and push"):
        vast.apply_study(args)
    command = ["update-ref", "refs/remotes/origin/main", "HEAD"]
    subprocess.run(["git", *command], check=True, cwd=tmp_path)
    vast.apply_study(args)
    assert args.command == ["scripts/study_imagenette.sh", "studies/tuning", "short"]
    assert (args.max_hours, args.max_cost) == (1, 1)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=tmp_path)
    assert args.commit == head.strip()

    for other in ("unknown", "HEAD^"):
        args.commit = other
        with pytest.raises(SystemExit, match="commit and push"):
            vast.apply_study(args)
    args.commit = None

    args.upload = tmp_path
    script.write_text("# local edits")
    with pytest.raises(SystemExit, match="commit and push"):
        vast.apply_study(args)
    script.write_text("")
    vast.apply_study(args)

    for command in (
        ["rm", "--cached", "-q", "scripts/study_imagenette.sh"],
        [*identity, "commit", "-qm", "remove the runner"],
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
    ):
        subprocess.run(["git", *command], check=True, cwd=tmp_path)
    args.commit = "HEAD"
    with pytest.raises(SystemExit, match="not a regular file in the selected commit"):
        vast.apply_study(args)


def test_interrupted_redo_can_be_repeated(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    advance(root, Step.SHORT)
    rename = Path.rename

    def stop_at_the_review(path: Path, target: Path) -> Path:
        if path.name == "match_review.json":
            raise KeyboardInterrupt
        return rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", stop_at_the_review)
        with pytest.raises(KeyboardInterrupt):
            redo(Study(root), Step.MATCH_REVIEW, "a mistake")
    assert [status.passed for status in Study(root).status()][:3] == [True, True, False]
    assert (root / "superseded" / "01-match_review" / "reason.txt").read_text() == "a mistake\n"
    folder = redo(Study(root), Step.MATCH_REVIEW, "a mistake")
    assert folder.name == "02-match_review"
    assert Study(root).attempt(Step.MATCH_REVIEW) == Study(root).attempt(Step.SHORT) == 2


@pytest.mark.parametrize("step", [Step.SWEEP, Step.CONFIRM])
def test_evidence_without_its_models_is_refused(root: Path, tmp_path: Path, step: Step) -> None:
    advance(root, step)
    record = json.loads((root / f"{step}.json").read_text())
    redo(Study(root), step, "try again")
    source = tmp_path / "results" / f"{step}.json"
    source.parent.mkdir()
    source.write_text(json.dumps(record | Study(root).stamp(step)))
    names = [f"trial {index}" for index in range(1, TRIALS)]
    names = names if step is Step.SWEEP else ["new 10", "new 11", "new 12"]
    save_models(source.parent / "models", *names[:-1])
    with pytest.raises(StudyError, match=f"lacks the weights of 1 runs: {digest(names[-1])}"):
        add_evidence(Study(root), step, source)
    assert not Study(root).path(step).exists()
    save_models(source.parent / "models", names[-1])
    assert add_evidence(Study(root), step, source) == []


@pytest.mark.parametrize("changed", ["images", "tuning images", "nothing"])
def test_images_that_change_while_scoring_void_the_scores(
    root: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    tuning = tmp_path / "tuning"
    shutil.copytree(data, tuning)

    def rescore(*args: Any) -> None:
        args[3]()
        assert not (output / "rescore.json").exists()
        downloaded = tmp_path / "rescore.json"
        shutil.copyfile(output / "rescore.draft.json", downloaded)
        with pytest.raises(StudyError, match="attempt"):
            add_evidence(Study(root), Step.RESCORE, downloaded)
        if changed != "nothing":
            folder = data if changed == "images" else tuning
            next(folder.rglob("*.png")).write_bytes(b"other")

    monkeypatch.setattr(study_runner, "_run_rescore", rescore)
    advance(root, Step.CONFIRM)
    output = tmp_path / "out"
    run = ["study", "run", str(root), "rescore", "--path_to_data", str(data)]
    run += ["--working_directory", str(tmp_path), "--output", str(output)]
    run += ["--tuning_data", str(tuning), "--models", str(tmp_path)]
    if changed == "nothing":
        main(run)
    else:
        with pytest.raises(SystemExit, match="the images changed"):
            main(run)
    assert (output / "rescore.json").exists() == (changed == "nothing")


def test_weights_that_change_before_scoring_are_refused(
    root: Path, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    advance(root, Step.CONFIRM)
    save_models(tmp_path / "models", "swapped")
    swapped = tmp_path / "models" / f"{digest('swapped')}.safetensors"
    study = Study(root)
    files = {item: swapped for arm in study.plan.arms for item in study.models(arm).values()}
    monkeypatch.setattr(Study, "find_models", lambda *args: files)
    run = ["study", "run", str(root), "rescore", "--path_to_data", str(data)]
    run += ["--working_directory", str(tmp_path), "--output", str(tmp_path / "out")]
    run += ["--tuning_data", str(data), "--models", str(tmp_path)]
    with pytest.raises(SystemExit, match="changed while the models were scored"):
        main(run)


def test_missing_models_are_found_before_renting(
    vast: ModuleType, root: Path, tmp_path: Path
) -> None:
    advance(root, Step.CONFIRM)
    with pytest.raises(SystemExit, match="lacks"):
        vast.apply_study(Namespace(study=root, step="rescore", upload=tmp_path))


def test_untracked_evidence_is_refused_even_when_ignored(
    vast: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*command: str) -> str:
        return "" if "--exclude-standard" in command else answers.get(command[0], "x")

    answers = {"status": "", "ls-files": "short.json"}
    advance(root, Step.MATCH_REVIEW)
    script = root / "scripts" / "study_imagenette.sh"
    script.parent.mkdir()
    script.touch()
    monkeypatch.setattr(vast, "ROOT", root)
    monkeypatch.setattr(vast, "_git", git)
    with pytest.raises(SystemExit, match="commit and push"):
        vast.apply_study(Namespace(study=root, step="short", commit=None, upload=None))
    answers["ls-files"] = "__pycache__/compare.pyc"
    with pytest.raises(SystemExit, match="not a regular file"):
        vast.apply_study(Namespace(study=root, step="short", commit=None, upload=None))


def test_rental_rejects_a_study_outside_the_repository(
    vast: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    advance(root, Step.MATCH_REVIEW)
    monkeypatch.setattr(vast, "_git", lambda *command: "")
    with pytest.raises(SystemExit, match="outside this repository"):
        vast.apply_study(Namespace(study=root, step="short"))


@pytest.mark.parametrize("absolute", [True, False])
def test_rental_rejects_non_checkout_script(
    vast: ModuleType, root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute: bool
) -> None:
    checkout = tmp_path / "repo"
    root.rename(checkout)
    script = tmp_path / "script.sh"
    script.touch()
    monkeypatch.setattr(vast, "ROOT", checkout)
    monkeypatch.setattr(vast, "_git", lambda *command: "")
    plan_path = str(script) if absolute else "../script.sh"
    write_plan(checkout, make_plan() | {"script": plan_path})
    advance(checkout, Step.MATCH_REVIEW)
    with pytest.raises(SystemExit, match="must be relative to this repository"):
        vast.apply_study(Namespace(study=checkout, step="short"))
