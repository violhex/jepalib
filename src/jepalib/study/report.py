"""Changes to a study folder, and the report of its result."""

import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from jepalib.study.gate import (
    METRICS,
    MODELS_FOLDER,
    REVIEW_CRITERIA,
    STEPS,
    SUPERSEDED,
    Step,
    Study,
    StudyError,
    hash_file,
    permutation_p_value,
    verdict,
)


def write_match(
    study: Study,
    rows: Sequence[dict[str, Any]],
    *,
    command: str,
    reference: str,
    differences: Sequence[str],
    not_checked: Sequence[str],
) -> Path:
    """Save the side by side comparison with the reference code.

    Args:
        study: The study.
        rows: Compared numbers, each with arm, part, against, name, ours, and reference.
        command: Command that repeats the comparison.
        reference: Address and commit of the code compared with.
        differences: Differences that remain.
        not_checked: What the comparison does not cover.

    Returns:
        The evidence file.

    Raises:
        StudyError: If the step already has evidence.
    """
    study.require_ready(Step.MATCH)
    evidence = {
        **study.stamp(Step.MATCH),
        "command": command,
        "reference": reference,
        "rows": list(rows),
        "differences": list(differences),
        "not_checked": list(not_checked),
    }
    path = study.path(Step.MATCH)
    path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return path


def review_form(
    study: Study, step: Step, rerun: Sequence[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Build an empty review, tied to the study as it is now.

    Args:
        study: The study.
        step: One of the review steps.
        rerun: Rows of the comparison that the reviewer ran, which match_review needs.

    Returns:
        The form, in which every criterion counts as failed until it is filled in.

    Raises:
        StudyError: If the step is not a review or may not start.
    """
    if step not in REVIEW_CRITERIA:
        raise StudyError(f"{step} is not a review")
    study.require_ready(step)
    return {
        **study.stamp(step),
        "reviewer": "",
        **({"rerun": list(rerun or [])} if step is Step.MATCH_REVIEW else {}),
        "criteria": {
            name: {"question": question, "passed": False, "evidence": ""}
            for name, question in REVIEW_CRITERIA[step].items()
        },
    }


def add_evidence(study: Study, step: Step, source: Path) -> list[str]:
    """Copy evidence into a study, whether it passes or not.

    Args:
        study: The study.
        step: Step that the evidence is for.
        source: Evidence file.

    Returns:
        Why the evidence does not pass, or an empty list.

    Raises:
        StudyError: If the step may not start or already has evidence, or if the evidence comes
            from an attempt that was set aside or lost the weights of a run.
    """
    study.require_ready(step)
    content = source.read_bytes()
    evidence = json.loads(content)
    attempt = evidence.get("attempt")
    if attempt != study.attempt(step):
        raise StudyError(f"it comes from attempt {attempt}, but this is {study.attempt(step)}")
    if step in (Step.SWEEP, Step.CONFIRM):
        folder = source.parent / MODELS_FOLDER
        saved = {hash_file(path) for path in folder.glob("*.safetensors")}
        if lost := sorted(_named_models(evidence) - saved):
            raise StudyError(f"{folder} lacks the weights of {len(lost)} runs: {', '.join(lost)}")
    try:
        with study.path(step).open("xb") as file:
            file.write(content)
    except FileExistsError as error:
        raise StudyError(f"{step} got evidence from someone else in the meantime") from error
    return next(status.problems for status in study.status() if status.step == step)


def _named_models(value: Any) -> set[str]:
    """Collect the hashes of all models that evidence names, whatever its layout.

    Args:
        value: Evidence, or a part of it.

    Returns:
        The SHA-256 of every model.
    """
    if isinstance(value, list):
        return {digest for item in value for digest in _named_models(item)}
    if not isinstance(value, dict):
        return set()
    found = {digest for item in value.values() for digest in _named_models(item)}
    models = value.get("models")
    named = [value.get("model"), *(models if isinstance(models, list) else [])]
    return found | {digest for digest in named if isinstance(digest, str)}


def redo(study: Study, step: Step, reason: str) -> Path:
    """Set the evidence of a step and of all later ones aside, so that they can be repeated.

    The last step moves first, so that an interrupted call leaves a valid study, and calling it
    again sets the rest aside.

    Args:
        study: The study.
        step: First step to repeat.
        reason: Why it is repeated, which the report shows.

    Returns:
        The folder that keeps the old evidence.

    Raises:
        StudyError: If there is no reason or nothing to set aside.
    """
    if not reason.strip():
        raise StudyError("repeating a step needs a reason")
    old = [study.path(later) for later in STEPS[STEPS.index(step) :] if study.path(later).exists()]
    if not old:
        raise StudyError(f"{step} has no evidence to set aside")
    parent = study.root / SUPERSEDED
    parent.mkdir(exist_ok=True)
    folder = parent / f"{sum(1 for _ in parent.glob('[0-9]*')) + 1:02d}-{step}"
    draft = parent / ".draft"
    draft.mkdir(exist_ok=True)
    shutil.copyfile(study.root / "plan.json", draft / "plan.json")
    (draft / "reason.txt").write_text(f"{reason.strip()}\n", encoding="utf-8")
    draft.rename(folder)
    for path in reversed(old):
        path.rename(folder / path.name)
    return folder


def format_status(study: Study) -> str:
    """Describe which steps are done and what comes next.

    Args:
        study: The study.

    Returns:
        One line per step, with the problems below it.
    """
    lines = [f"{study.root.name}: {study.plan.question}"]
    following = None
    for status in study.status():
        state = "passed" if status.passed else "failed" if status.exists else "open"
        lines.append(f"  {status.step:<13} {state}")
        lines += [f"    - {problem}" for problem in status.problems]
        if not status.passed and following is None:
            following = status.step
    lines.append(f"next: {following}" if following else "all steps passed")
    return "\n".join(lines)


def format_report(study: Study) -> str:
    """Write the result of a study as Markdown.

    Args:
        study: The study.

    Returns:
        The report. It says at the top if a step is still open.

    Raises:
        StudyError: If the saved models have not been scored again.
    """
    statuses = study.status()
    if not next(status.passed for status in statuses if status.step is Step.RESCORE):
        raise StudyError("there is no result to report before rescore has passed")
    plan = study.plan
    lines = [f"# {plan.question}", ""]
    if missing := [status.step for status in statuses if not status.passed]:
        lines += [f"**Not final: {', '.join(missing)} has not passed.**", ""]

    lines += ["| arm | tuned | seeds | k-NN | linear |", "| --- | --- | --- | --- | --- |"]
    for arm in plan.arms:
        scores = study.scores(arm)
        cells = [
            f"{100 * fmean(scores[name]):.1f} ± {100 * stdev(scores[name]):.1f}" for name in METRICS
        ]
        tuned = f"{plan.trials} trials" if arm.tuned else f"**not tuned**: {arm.untuned_because}"
        lines.append(f"| {arm.name} | {tuned} | {len(scores[METRICS[0]])} | {' | '.join(cells)} |")

    lines += [
        "",
        "Every score comes from a saved model, loaded and scored again in a separate process.",
        "",
        f"Decided by {plan.metric}, with a smallest gain of {100 * plan.min_gain:g} points:",
    ]
    for index, arm in enumerate(plan.arms):
        for other in plan.arms[index + 1 :]:
            ours, theirs = study.scores(arm)[plan.metric], study.scores(other)[plan.metric]
            gain = fmean(ours) - fmean(theirs)
            higher, lower = (ours, theirs) if gain >= 0 else (theirs, ours)
            lines.append(
                f"- {arm.name} against {other.name}: {verdict(ours, theirs, plan.min_gain)} "
                f"({100 * gain:+.1f} points, p = {permutation_p_value(higher, lower):.2f})"
            )

    lines += ["", f"Expected: {plan.expected}", "", f"Disproved by: {plan.disproved_by}"]
    lines += _format_settings(study)
    match = study.read(Step.MATCH)
    for title, items in (
        ("Differences from the official code", match["differences"]),
        ("Not checked", match["not_checked"]),
        ("Known limits", plan.known_limits),
        ("Data and misuse", (plan.data_licence, plan.data_bias, plan.misuse)),
        ("Failed trials", _failed_trials(study)),
        ("Repeated steps", _repeated_steps(study)),
    ):
        lines += ["", f"## {title}", ""]
        lines += [f"- {item}" for item in items] or ["None."]
    return "\n".join(lines) + "\n"


def _format_settings(study: Study) -> list[str]:
    """List the best setting of every sweep, and which values sit at the edge of their range.

    Args:
        study: The study.

    Returns:
        Lines of Markdown.
    """
    lines = ["", "## Best settings", ""]
    for arm in study.plan.tuned_arms:
        space = study.read(Step.SWEEP)["arms"][arm.name]["space"]
        for group, values in study.best_params(arm).items():
            for name, value in values.items():
                low, high = space[group][name]["low"], space[group][name]["high"]
                position = (value - low) / (high - low)
                if space[group][name]["log"]:
                    position = math.log(value / low) / math.log(high / low)
                edge = not 0.05 < position < 0.95
                note = ", close to the edge, so a wider range may be better" if edge else ""
                lines.append(
                    f"- {arm.name}: {name} {value:.3g} (searched {low:g} to {high:g}{note})"
                )
    return lines


def _failed_trials(study: Study) -> list[str]:
    """Collect the settings that did not train to the end.

    Args:
        study: The study.

    Returns:
        One line per trial.
    """
    arms = study.read(Step.SWEEP)["arms"]
    return [
        f"{arm.name}: {json.dumps(trial['params'])}, {trial.get('error', 'no finite loss')}"
        for arm in study.plan.tuned_arms
        for trial in arms[arm.name]["trials"]
        if not math.isfinite(trial["metrics"]["train_loss"])
    ]


def _repeated_steps(study: Study) -> list[str]:
    """Collect why steps were repeated.

    Args:
        study: The study.

    Returns:
        One line per repetition.
    """
    folder = study.root / SUPERSEDED
    if not folder.exists():
        return []
    return [
        f"{path.name}: {(path / 'reason.txt').read_text(encoding='utf-8').strip()}"
        for path in sorted(folder.glob("[0-9]*"))
    ]
