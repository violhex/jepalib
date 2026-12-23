"""Rules that decide whether a study may take its next step.

A study is a folder with a plan and one file of evidence per step. Every file names the code it was
made with and a digest of everything before it, so changing the plan, the code, or earlier evidence
makes the later steps count as not done. Nothing is marked as done by hand: the status is worked out
from the files each time.

A plan has no field for a score, and no score of a run is reported as the run wrote it. Every score
has to come out again when a separate process loads the saved model, found by the hash of its file.

This module only needs the standard library, because scripts/vast.py loads it without PyTorch.
"""

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import combinations, pairwise
from pathlib import Path
from statistics import fmean
from typing import Any

MATCH_PARTS = ("loss", "gradients", "inputs", "schedule")
MIN_CONFIRM_SEEDS = 3
MIN_TRIALS = 10
SIGNIFICANCE = 0.05
SETUP_HOURS = 0.25
TIME_MARGIN = 1.1
METRICS = ("knn_top1", "linear_top1")
SOURCES = ("paper", "official_code", "independent_code")
WRITTEN_FIELDS = (
    "question",
    "expected",
    "disproved_by",
    "author",
    "data_licence",
    "data_bias",
    "misuse",
)
SUPERSEDED = "superseded"
MODELS_FOLDER = "models"
UNHASHED = ("study/__init__.py", "study/gate.py", "study/report.py")
RERUN_KEYS = ("arm", "part", "against", "name")
PLANNED_FLAGS = ("--epochs", "--seed", "--path_to_data", "--working_directory", "--experiment_name")
DIGEST = re.compile(r"[0-9a-f]{16}")
SHA256 = re.compile(r"[0-9a-f]{64}")


class StudyError(RuntimeError):
    """Raised when a study may not take a step."""


class Step(StrEnum):
    """Steps of a study, in the order they must happen."""

    MATCH = "match"
    MATCH_REVIEW = "match_review"
    SHORT = "short"
    SWEEP = "sweep"
    CONFIRM = "confirm"
    RESCORE = "rescore"
    FINAL_REVIEW = "final_review"


STEPS = tuple(Step)
RENTED_STEPS = (Step.SHORT, Step.SWEEP, Step.CONFIRM, Step.RESCORE)
REVIEW_CRITERIA: Mapping[Step, Mapping[str, str]] = {
    Step.MATCH_REVIEW: {
        "sources_read": "The paper and the official code were read, not only the notes about them",
        "comparison_rerun": "The comparison was run again and gave the same numbers",
        "differences_complete": "No difference from the official code is missing from the list",
        "plan_is_fair": "Every arm gets the same trials, data, and scoring, or the plan says not",
    },
    Step.FINAL_REVIEW: {
        "numbers_recomputed": "The reported numbers follow from the raw run files",
        "seeds_are_new": "The confirmation seeds were not used to choose the settings",
        "tuning_is_equal": "Every tuned arm had the same number of trials on the dev split",
        "failures_reported": "Failed runs and results against the expectation are in the report",
        "limits_stated": "The report states what was not tuned, not checked, or not comparable",
    },
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Arm:
    """One side of the comparison.

    Attributes:
        name: Name of the arm.
        variant: Registered name of the variant.
        flags: Command-line flags of the settings that the arm starts from.
        untuned_because: Why the arm is not tuned, or None if it is.
        models: SHA-256 of the weights of earlier runs by seed. Only an untuned arm may have them.
        source: Where those earlier runs are recorded.
    """

    name: str
    variant: str
    flags: tuple[str, ...] = ()
    untuned_because: str | None = None
    models: Mapping[str, str] = field(default_factory=dict)
    source: str | None = None

    @property
    def tuned(self) -> bool:
        """Whether the arm goes through the sweep."""
        return self.untuned_because is None


@dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """What a study asks and how it will decide, fixed before the first run.

    Attributes:
        question: What the study should answer.
        expected: The result that the author expects, and why.
        disproved_by: The result that would show the expectation to be wrong.
        author: Who wrote the plan. Reviews must come from someone else.
        metric: Score on the val split that decides the comparison.
        min_gain: Smallest difference in that score that matters.
        arms: Sides of the comparison, at least one of them tuned.
        sources: Where the paper, the official code, and an independent implementation are.
        no_independent_code_because: Why the last of those is missing, if it is.
        tolerances: Largest relative gap to the reference for every part of the comparison.
        trials: Sweep trials for every tuned arm.
        sweep_epochs: Epochs of every trial.
        sweep_seeds: Seeds of every trial.
        short_epochs: Epochs of the short test.
        confirm_epochs: Epochs of the confirmation runs.
        confirm_seeds: Seeds of the confirmation runs, none of them used before.
        tuning_images: Number of images by split that the short test and the sweep use.
        confirm_images: Number of images by split that the confirmation uses.
        scored_per_class: Labelled images per class that the scores use, by split.
        max_rescore_gap: Largest difference between a score and the one from the saved model.
        min_batch_std: Lowest embedding_std of the training batches that does not count as collapse.
            It is measured where the loss works, so it shows a collapse first.
        min_embedding_std: Lowest spread of the scored features that does not count as collapse.
        min_effective_rank: Lowest effective rank of the scored features that does not count as
            collapse.
        script: Script of the repository that runs a training step on a rented machine.
        max_cost: Highest cost in dollars of every rented step.
        max_hours: Longest rental in hours of every rented step.
        data_licence: Licence of the images and what it allows.
        data_bias: What the images leave out or over-represent.
        misuse: How the result or the models could do harm, and what is done about it.
        known_limits: What readers of the result should know.
    """

    question: str
    expected: str
    disproved_by: str
    author: str
    metric: str
    min_gain: float
    arms: tuple[Arm, ...]
    sources: Mapping[str, str]
    tolerances: Mapping[str, float]
    trials: int
    sweep_epochs: int
    sweep_seeds: tuple[int, ...]
    short_epochs: int
    confirm_epochs: int
    confirm_seeds: tuple[int, ...]
    tuning_images: Mapping[str, int]
    confirm_images: Mapping[str, int]
    scored_per_class: Mapping[str, int]
    max_rescore_gap: float
    min_batch_std: float
    min_embedding_std: float
    min_effective_rank: float
    script: str
    max_cost: Mapping[str, float]
    max_hours: Mapping[str, float]
    data_licence: str
    data_bias: str
    misuse: str
    no_independent_code_because: str | None = None
    known_limits: tuple[str, ...] = ()

    @property
    def tuned_arms(self) -> tuple[Arm, ...]:
        """Arms that go through the sweep."""
        return tuple(arm for arm in self.arms if arm.tuned)

    @property
    def arms_to_run(self) -> tuple[Arm, ...]:
        """Arms that the confirmation trains, which leaves out those with earlier models."""
        return tuple(arm for arm in self.arms if not arm.models)

    def problems(self) -> list[str]:
        """List what is missing from the plan.

        Returns:
            One sentence per problem.
        """
        found = []
        for name in WRITTEN_FIELDS:
            if not getattr(self, name).strip():
                found.append(f"{name} is empty")
        if self.metric not in METRICS:
            found.append(f"metric must be one of {', '.join(METRICS)}")
        if self.min_gain <= 0:
            found.append("min_gain must be positive")
        if not 0 < self.max_rescore_gap <= self.min_gain / 2:
            found.append("max_rescore_gap must be positive and at most half of min_gain")
        names = [arm.name for arm in self.arms]
        if len(names) < 2 or len(set(names)) != len(names):
            found.append("the plan needs at least two arms with different names")
        if not self.tuned_arms:
            found.append("at least one arm must be tuned")
        for arm in self.arms:
            if taken := [flag for flag in arm.flags if flag.split("=")[0] in PLANNED_FLAGS]:
                found.append(f"arm {arm.name} must leave {', '.join(taken)} to the plan")
            if arm.untuned_because is not None and not arm.untuned_because.strip():
                found.append(f"arm {arm.name} needs a reason for not being tuned")
            if arm.models and arm.tuned:
                found.append(f"arm {arm.name} is tuned, so it cannot bring earlier models")
            if arm.models and not arm.source:
                found.append(f"arm {arm.name} needs the source of its earlier models")
            if arm.models and len(arm.models) < MIN_CONFIRM_SEEDS:
                found.append(f"arm {arm.name} needs {MIN_CONFIRM_SEEDS} earlier models")
            digests = set(arm.models.values())
            if len(digests) != len(arm.models) or not all(
                SHA256.fullmatch(digest) and digest.strip("0") for digest in digests
            ):
                found.append(f"arm {arm.name} needs the SHA-256 of every earlier model")
        for name in SOURCES:
            excused = name == "independent_code" and self.no_independent_code_because
            if not self.sources.get(name, "").strip() and not excused:
                found.append(f"the plan needs the source {name}")
        for part in MATCH_PARTS:
            if not self.tolerances.get(part, 0) > 0:
                found.append(f"the plan needs a positive tolerance for {part}")
        if self.trials < MIN_TRIALS:
            found.append(f"a sweep needs at least {MIN_TRIALS} trials")
        if min(self.sweep_epochs, self.confirm_epochs) < 1:
            found.append("the sweep and confirmation need at least one epoch")
        if self.short_epochs < 2:
            found.append("short_epochs must be at least two to check that the loss falls")
        if not self.sweep_seeds or len(set(self.confirm_seeds)) < MIN_CONFIRM_SEEDS:
            found.append(f"the plan needs sweep seeds and {MIN_CONFIRM_SEEDS} confirmation seeds")
        if len(set(self.confirm_seeds)) != len(self.confirm_seeds):
            found.append("a confirmation seed appears twice")
        if any(after - before != 1 for before, after in pairwise(self.sweep_seeds)):
            found.append("the sweep seeds must count up by one")
        used = set(self.sweep_seeds) | {int(seed) for arm in self.arms for seed in arm.models}
        if used & set(self.confirm_seeds):
            found.append("confirmation seeds must not appear in the sweep or in earlier runs")
        for name, images, splits in (
            ("tuning_images", self.tuning_images, ("train", "dev")),
            ("confirm_images", self.confirm_images, ("train", "val")),
            ("scored_per_class", self.scored_per_class, ("train", "dev", "val")),
        ):
            if any(images.get(split, 0) < 1 for split in splits):
                found.append(f"{name} needs {', '.join(splits)}")
        for step in RENTED_STEPS:
            if not self.max_cost.get(step, 0) > 0 or not self.max_hours.get(step, 0) > 0:
                found.append(f"the plan needs max_cost and max_hours for {step}")
        return found


@dataclass(frozen=True, slots=True, kw_only=True)
class StepStatus:
    """Whether a step is done.

    Attributes:
        step: The step.
        problems: Why its evidence does not count, or an empty list.
        exists: Whether there is evidence at all.
    """

    step: Step
    problems: list[str]
    exists: bool

    @property
    def passed(self) -> bool:
        """Whether the next step may start."""
        return self.exists and not self.problems


class Study:
    """A study folder."""

    def __init__(self, root: Path, code: str | None = None) -> None:
        """Read the plan.

        Args:
            root: Folder with plan.json.
            code: Digest of the code in use, or None to compute it.

        Raises:
            StudyError: If the plan is missing or incomplete.
        """
        self.root = root
        self.plan, self._plan_contents = _read_plan(root / "plan.json")
        self.code = code if code is not None else digest_code(root, self.plan.script)

    def path(self, step: Step) -> Path:
        """Locate the evidence of a step.

        Args:
            step: The step.

        Returns:
            The file, which may not exist.
        """
        return self.root / f"{step}.json"

    def before(self, step: Step) -> str:
        """Hash the plan and the evidence of all earlier steps.

        Args:
            step: The step.

        Returns:
            The digest that the evidence of the step must carry.
        """
        return self._before(step, _canonical(self.root / "plan.json"))

    def _before(self, step: Step, plan_contents: bytes) -> str:
        """Hash the given canonical plan and the evidence of all earlier steps."""
        digest = hashlib.sha256(plan_contents)
        for earlier in STEPS[: STEPS.index(step)]:
            path = self.path(earlier)
            digest.update(_canonical(path) if path.exists() else b"missing")
        return digest.hexdigest()[:16]

    def attempt(self, step: Step) -> int:
        """Count how often a step was tried, so that a retired run cannot come back as evidence.

        Args:
            step: The step.

        Returns:
            One more than the number of times that its evidence was set aside.
        """
        return 1 + sum(1 for _ in self.root.glob(f"{SUPERSEDED}/*/{step}.json"))

    def stamp(self, step: Step) -> dict[str, Any]:
        """Describe what new evidence builds on.

        Args:
            step: Step that the evidence is for.

        Returns:
            The fields that tie the evidence to the study.

        Raises:
            StudyError: If the plan no longer matches the one loaded for this study.
        """
        try:
            current = _canonical(self.root / "plan.json")
        except (FileNotFoundError, ValueError) as error:
            raise StudyError("the plan is missing or unreadable since it was loaded") from error
        if current != self._plan_contents:
            raise StudyError("the plan changed since it was loaded")
        return {
            "step": step,
            "attempt": self.attempt(step),
            "code": self.code,
            "after": self._before(step, self._plan_contents),
        }

    def read(self, step: Step) -> dict[str, Any]:
        """Read the evidence of a step.

        Args:
            step: The step.

        Returns:
            The content of the file.
        """
        evidence: dict[str, Any] = json.loads(self.path(step).read_bytes())
        return evidence

    def status(self) -> list[StepStatus]:
        """Work out which steps are done.

        Returns:
            One status per step, in order.
        """
        statuses: list[StepStatus] = []
        for step in STEPS:
            if not self.path(step).exists():
                statuses.append(StepStatus(step=step, problems=[], exists=False))
                continue
            try:
                evidence = self.read(step)
                problems = self._stamp_problems(step, evidence)
                problems += _CHECKS[step](self, evidence)
            except FileNotFoundError as error:
                problems = [f"{Path(error.filename).name} is missing"]
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                problems = [f"the file cannot be read as evidence: {error!r}"]
            blocked = next((status.step for status in statuses if not status.passed), None)
            if blocked is not None:
                problems.insert(0, f"{blocked} has not passed")
            statuses.append(StepStatus(step=step, problems=problems, exists=True))
        return statuses

    def require_ready(self, step: Step) -> None:
        """Check that a step may start.

        Args:
            step: Step about to start.

        Raises:
            StudyError: If an earlier step has not passed, or if the step already has evidence.
        """
        for status in self.status():
            if status.step == step:
                if status.exists:
                    raise StudyError(f"{step} already has evidence, set it aside with redo first")
                return
            if not status.passed:
                reason = "; ".join(status.problems) or "it has no evidence yet"
                raise StudyError(f"{step} may not start, because {status.step} is open: {reason}")

    def best_params(self, arm: Arm) -> dict[str, dict[str, float]]:
        """Look up the best setting of a sweep.

        Args:
            arm: A tuned arm.

        Returns:
            The values of the swept fields, grouped as in the search space.
        """
        best = _best_trial(self.read(Step.SWEEP)["arms"][arm.name]["trials"])
        params: dict[str, dict[str, float]] = best["params"]
        return params

    def scores(self, arm: Arm) -> dict[str, list[float]]:
        """Collect the scores of the saved models of an arm on the val split.

        Args:
            arm: The arm.

        Returns:
            One score per seed for every metric.
        """
        runs = self.read(Step.RESCORE)["arms"][arm.name]["val"]
        return {name: [run["scores"][name] for run in runs] for name in METRICS}

    def models(self, arm: Arm) -> dict[str, str]:
        """List the models whose scores decide the study.

        Args:
            arm: The arm.

        Returns:
            The SHA-256 of the weights by seed.
        """
        if arm.models:
            return dict(arm.models)
        runs = self.read(Step.CONFIRM)["arms"][arm.name]["runs"]
        return {str(run["seed"]): run["model"] for run in runs}

    def trial_models(self, arm: Arm) -> list[list[str]]:
        """List the models that a sweep trained.

        Args:
            arm: The arm.

        Returns:
            The SHA-256 of the weights of every seed, for every trial. A trial whose loss stopped
            being finite has none.
        """
        if not arm.tuned:
            return []
        return [trial["models"] for trial in self.read(Step.SWEEP)["arms"][arm.name]["trials"]]

    def find_models(self, folder: Path) -> dict[str, Path]:
        """Find the weights of every model that the rescoring needs.

        Args:
            folder: Folder with the weights, at any depth.

        Returns:
            The files by the SHA-256 of their content.

        Raises:
            StudyError: If a model is missing.
        """
        files = {hash_file(path): path for path in sorted(folder.rglob("*.safetensors"))}
        arms = self.plan.arms
        needed = [digest for arm in arms for digest in self.models(arm).values()]
        needed += [digest for arm in arms for models in self.trial_models(arm) for digest in models]
        if missing := [digest for digest in needed if digest not in files]:
            raise StudyError(f"{folder} lacks {len(missing)} models: {', '.join(missing)}")
        return files

    def _stamp_problems(self, step: Step, evidence: Mapping[str, Any]) -> list[str]:
        """Check that evidence belongs to the study as it is now.

        Args:
            step: Step of the evidence.
            evidence: Content of the file.

        Returns:
            One sentence per problem.
        """
        found = []
        if evidence["step"] != step:
            found.append(f"this is evidence for {evidence['step']}")
        if evidence["attempt"] != self.attempt(step):
            found.append(
                f"it comes from attempt {evidence['attempt']}, but this is {self.attempt(step)}"
            )
        if evidence["code"] != self.code:
            found.append(f"it was made with other code ({evidence['code']}, now {self.code})")
        if evidence["after"] != self.before(step):
            found.append("the plan or an earlier step changed after it was made")
        return found


def hash_file(path: Path) -> str:
    """Hash the content of a file.

    Args:
        path: File to read.

    Returns:
        The SHA-256 in hexadecimal.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_plan(path: Path) -> Plan:
    """Read and check a plan.

    Args:
        path: The plan.json of a study.

    Returns:
        The plan.

    Raises:
        StudyError: If the plan is missing, has unknown fields, or is incomplete.
    """
    plan, _ = _read_plan(path)
    return plan


def _read_plan(path: Path) -> tuple[Plan, bytes]:
    """Read a validated plan and its canonical JSON from the same file contents."""
    try:
        record: dict[str, Any] = json.loads(path.read_bytes())
        contents = _canonical_json(record)
        record["arms"] = tuple(
            Arm(**{**arm, "flags": tuple(arm.get("flags", ()))}) for arm in record["arms"]
        )
        for name in ("sweep_seeds", "confirm_seeds", "known_limits"):
            record[name] = tuple(record.get(name, ()))
        plan = Plan(**record)
        problems = plan.problems()
    except FileNotFoundError as error:
        raise StudyError(f"{path} does not exist") from error
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise StudyError(f"{path} is not a valid plan: {error}") from error
    if problems:
        raise StudyError(f"{path} is incomplete: " + "; ".join(problems))
    return plan, contents


def digest_code(study_root: Path | None = None, script: str | None = None) -> str:
    """Hash the source code that decides results.

    The files that only check and report evidence are left out, since they are applied anew each
    time.

    Args:
        study_root: Folder containing the study's comparison script, if present.
        script: Checkout-relative path of the plan's training script.

    Returns:
        A short hash, the same on Windows and Linux.
    """
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda path: path.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix()
        if name not in UNHASHED:
            digest.update(name.encode())
            digest.update(path.read_text(encoding="utf-8").encode())
    producers = []
    if study_root is not None:
        producers.append(("comparison", study_root.resolve(), Path("compare.py")))
    if script is not None and not Path(script).is_absolute() and root.parent.name == "src":
        producers.append(("training", root.parents[1], Path(script)))
    for role, base, relative in producers:
        path = (base / relative).resolve()
        if path.is_relative_to(base) and path.is_file():
            digest.update(f"\0{role}\0".encode())
            digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()[:16]


def permutation_p_value(candidate: Sequence[float], reference: Sequence[float]) -> float:
    """Compute how often shuffled labels give a mean at least this much higher.

    Args:
        candidate: Scores expected to be higher.
        reference: Scores to compare with.

    Returns:
        The one-sided p-value of an exact permutation test. With three seeds each it is at least
        0.05, which needs every candidate above every reference.
    """
    scores = [*candidate, *reference]
    observed = math.fsum(candidate)
    extreme = sum(
        math.fsum(group) >= observed - 1e-12 for group in combinations(scores, len(candidate))
    )
    return extreme / math.comb(len(scores), len(candidate))


def verdict(candidate: Sequence[float], reference: Sequence[float], min_gain: float) -> str:
    """Say whether one arm is better than another.

    Args:
        candidate: Scores of the arm.
        reference: Scores of the arm to compare with.
        min_gain: Smallest difference that matters.

    Returns:
        Either better, worse, or no clear difference.
    """
    gain = fmean(candidate) - fmean(reference)
    limit = SIGNIFICANCE + 1e-9
    smallest = min_gain - 1e-9
    if gain >= smallest and permutation_p_value(candidate, reference) <= limit:
        return "better"
    if -gain >= smallest and permutation_p_value(reference, candidate) <= limit:
        return "worse"
    return "no clear difference"


def relative_gap(ours: float, reference: float) -> float:
    """Measure how far a number is from its reference.

    Args:
        ours: Number from this package.
        reference: Number from the reference implementation.

    Returns:
        The gap relative to the reference, or infinity if either is not finite.
    """
    if not math.isfinite(ours) or not math.isfinite(reference):
        return math.inf
    return abs(ours - reference) / max(abs(reference), 1e-12)


def _check_match(study: Study, evidence: Mapping[str, Any]) -> list[str]:
    """Check the side by side comparison with the reference code.

    Args:
        study: The study.
        evidence: Content of match.json.

    Returns:
        One sentence per problem.
    """
    found = []
    for name in ("command", "reference"):
        if not str(evidence[name]).strip():
            found.append(f"{name} is empty")
    for name in ("differences", "not_checked"):
        if not isinstance(evidence[name], list):
            found.append(f"{name} must be a list, even if it is empty")
    rows = evidence["rows"]
    for arm in study.plan.tuned_arms:
        for part in MATCH_PARTS:
            if not any(
                row["arm"] == arm.name and row["part"] == part and row["against"] == "official_code"
                for row in rows
            ):
                found.append(f"{arm.name}: {part} was not compared with the official code")
        if not study.plan.no_independent_code_because and not any(
            row["arm"] == arm.name and row["against"] == "independent_code" for row in rows
        ):
            found.append(f"{arm.name}: nothing was compared with the independent code")
    for row in rows:
        gap = relative_gap(row["ours"], row["reference"])
        if gap > study.plan.tolerances[row["part"]]:
            found.append(
                f"{row['arm']}: {row['name']} is {row['ours']:g} instead of {row['reference']:g}"
            )
    return found


def _check_review(study: Study, evidence: Mapping[str, Any]) -> list[str]:
    """Check that someone else approved every criterion.

    Args:
        study: The study.
        evidence: Content of a review.

    Returns:
        One sentence per problem.
    """
    found = []
    reviewer = str(evidence["reviewer"]).strip()
    if not reviewer or reviewer.casefold() == study.plan.author.strip().casefold():
        found.append("the reviewer must be named and must not be the author of the plan")
    step = Step(evidence["step"])
    if step is Step.MATCH_REVIEW:
        found += _rerun_problems(study, evidence["rerun"])
    for name in REVIEW_CRITERIA[step]:
        answer = evidence["criteria"].get(name, {})
        if answer.get("passed") is not True:
            found.append(f"{name} did not pass: {answer.get('evidence') or 'no answer'}")
        elif not str(answer.get("evidence", "")).strip():
            found.append(f"{name} passed without evidence")
    return found


def _rerun_problems(study: Study, rerun: Sequence[Mapping[str, Any]]) -> list[str]:
    """Check that the comparison gave the reviewer the same numbers.

    Args:
        study: The study.
        rerun: Rows of the comparison that the reviewer ran.

    Returns:
        One sentence per problem.
    """
    first = {tuple(row[key] for key in RERUN_KEYS): row for row in study.read(Step.MATCH)["rows"]}
    second = {tuple(row[key] for key in RERUN_KEYS): row for row in rerun}
    if first.keys() != second.keys():
        return ["the reviewer did not run the same comparison again"]
    return [
        f"{row['name']} was {first[key][side]:g}, the reviewer got {row[side]:g}"
        for key, row in second.items()
        for side in ("ours", "reference")
        if relative_gap(row[side], first[key][side]) > study.plan.tolerances[row["part"]]
    ]


def _check_short(study: Study, evidence: Mapping[str, Any]) -> list[str]:
    """Check that a short run learns, does not collapse, and fits the budget.

    Args:
        study: The study.
        evidence: Content of short.json.

    Returns:
        One sentence per problem.
    """
    plan = study.plan
    found = _data_problems(evidence["data"], plan.tuning_images)
    for arm in plan.arms_to_run:
        run = evidence["arms"][arm.name]["run"]
        losses, trained = run["losses"], run["trained"]
        if len(losses) != plan.short_epochs or not all(map(math.isfinite, losses)):
            found.append(f"{arm.name}: the loss is not finite for all {plan.short_epochs} epochs")
        elif losses[-1] >= losses[0]:
            found.append(f"{arm.name}: the loss did not fall")
        if not run["batches"]["embedding_std"] >= plan.min_batch_std:
            found.append(
                f"{arm.name}: embedding_std is {run['batches']['embedding_std']:.3g} in training"
            )
        if not trained["embedding_std"] >= plan.min_embedding_std:
            found.append(f"{arm.name}: embedding_std is {trained['embedding_std']:.3g}")
        if not trained["effective_rank"] >= plan.min_effective_rank:
            found.append(f"{arm.name}: effective_rank is {trained['effective_rank']:.3g}")
        if arm.tuned and evidence["arms"][arm.name]["sweep_trials"] < 1:
            found.append(f"{arm.name}: the sweep itself was not tried")
        if not all(0 < run[name] < math.inf for name in ("seconds_per_epoch", "scoring_seconds")):
            found.append(f"{arm.name}: the run was not timed")
    runs = {name: result["run"] for name, result in evidence["arms"].items()}
    longer_epoch = plan.confirm_images["train"] / plan.tuning_images["train"]
    longer_scoring = sum(plan.confirm_images[split] for split in ("train", "val")) / sum(
        plan.tuning_images[split] for split in ("train", "dev")
    )
    hours = {
        Step.SWEEP: sum(
            _run_hours(runs[arm.name], plan.sweep_epochs) * plan.trials * len(plan.sweep_seeds)
            for arm in plan.tuned_arms
        ),
        Step.CONFIRM: sum(
            _run_hours(runs[arm.name], plan.confirm_epochs, longer_epoch, longer_scoring)
            * len(plan.confirm_seeds)
            for arm in plan.arms_to_run
        ),
        Step.RESCORE: sum(
            (
                plan.trials * len(plan.sweep_seeds) + len(plan.confirm_seeds)
                if arm.tuned
                else len(arm.models or plan.confirm_seeds)
            )
            for arm in plan.arms
        )
        * longer_scoring
        * max(run["scoring_seconds"] for run in runs.values())
        / 3600,
    }
    for step, running in hours.items():
        needed = SETUP_HOURS + TIME_MARGIN * running
        if needed > plan.max_hours[step]:
            found.append(
                f"{step} would take {needed:.1f} h, the plan allows {plan.max_hours[step]}"
            )
    return found


def _run_hours(
    run: Mapping[str, Any], epochs: int, longer_epoch: float = 1.0, longer_scoring: float = 1.0
) -> float:
    """Predict how long a longer run takes, scored before and after training.

    Args:
        run: A short run.
        epochs: Number of epochs of the longer run.
        longer_epoch: How many times as long an epoch takes there.
        longer_scoring: How many times as long the scoring takes there.

    Returns:
        The time in hours.
    """
    seconds: float = (
        epochs * run["seconds_per_epoch"] * longer_epoch
        + 2 * run["scoring_seconds"] * longer_scoring
    )
    return seconds / 3600


def _check_sweep(study: Study, evidence: Mapping[str, Any]) -> list[str]:
    """Check that every tuned arm had all of its trials on the dev split.

    Args:
        study: The study.
        evidence: Content of sweep.json.

    Returns:
        One sentence per problem.
    """
    plan = study.plan
    found = _data_problems(evidence["data"], plan.tuning_images)
    if evidence["data"] != study.read(Step.SHORT)["data"]:
        found.append("the images are not those of the short test")
    if evidence["split"] != "dev":
        found.append(f"trials were ranked on {evidence['split']} instead of dev")
    if evidence["epochs"] != plan.sweep_epochs or evidence["seeds"] != list(plan.sweep_seeds):
        found.append("the epochs or seeds are not those of the plan")
    for arm in plan.tuned_arms:
        trials = evidence["arms"][arm.name]["trials"]
        settings = {json.dumps(trial["params"], sort_keys=True) for trial in trials}
        if len(trials) != plan.trials or len(settings) != plan.trials:
            found.append(
                f"{arm.name}: {len(settings)} different settings were tried, "
                f"the plan asks for {plan.trials}"
            )
        working = [trial for trial in trials if math.isfinite(trial["metrics"]["train_loss"])]
        if 2 * len(working) < plan.trials:
            found.append(f"{arm.name}: only {len(working)} of {plan.trials} trials worked")
        for trial in trials:
            expected = len(plan.sweep_seeds) if trial in working else 0
            if len(trial["models"]) != expected:
                found.append(f"{arm.name}: a trial has {len(trial['models'])} saved models")
            if not math.isfinite(trial["metrics"]["knn_top1"]):
                found.append(f"{arm.name}: a trial has no finite score")
        space = evidence["arms"][arm.name]["space"]
        for trial in trials:
            for group, values in trial["params"].items():
                for name, value in values.items():
                    if not space[group][name]["low"] <= value <= space[group][name]["high"]:
                        found.append(f"{arm.name}: {name} {value:g} is outside the search range")
    return found + _model_problems(
        digest for arm in plan.tuned_arms for models in study.trial_models(arm) for digest in models
    )


def _check_confirm(study: Study, evidence: Mapping[str, Any]) -> list[str]:
    """Check that the best settings were trained again with new seeds and scored on val.

    Args:
        study: The study.
        evidence: Content of confirm.json.

    Returns:
        One sentence per problem.
    """
    plan = study.plan
    found = _data_problems(evidence["data"], plan.confirm_images)
    if evidence["split"] != "val":
        found.append(f"the scores are from {evidence['split']} instead of val")
    if evidence["epochs"] != plan.confirm_epochs:
        found.append(f"the runs have {evidence['epochs']} epochs instead of {plan.confirm_epochs}")
    for arm in plan.arms_to_run:
        result = evidence["arms"][arm.name]
        if [run["seed"] for run in result["runs"]] != list(plan.confirm_seeds):
            found.append(f"{arm.name}: the seeds are not those of the plan")
        if arm.tuned and result["params"] != study.best_params(arm):
            found.append(f"{arm.name}: the settings are not the best ones of the sweep")
        for run in result["runs"]:
            if "error" in run:
                found.append(f"{arm.name}: seed {run['seed']} failed: {run['error']}")
            elif not all(math.isfinite(run["trained"][name]) for name in METRICS):
                found.append(f"{arm.name}: seed {run['seed']} has no finite score")
    if found:
        return found
    return _model_problems(digest for arm in plan.arms for digest in study.models(arm).values())


def _check_rescore(study: Study, evidence: Mapping[str, Any]) -> list[str]:
    """Check that the saved models give the scores that the runs claimed.

    Args:
        study: The study.
        evidence: Content of rescore.json.

    Returns:
        One sentence per problem.
    """
    plan = study.plan
    found = []
    for name, step in (("data", Step.CONFIRM), ("tuning_data", Step.SWEEP)):
        if evidence[name]["fingerprint"] != study.read(step)["data"]["fingerprint"]:
            found.append(f"the images are not those of the {step} step")
    for arm in plan.arms:
        result = evidence["arms"][arm.name]
        if [(run["seed"], run["model"]) for run in result["val"]] != [*study.models(arm).items()]:
            found.append(f"{arm.name}: these are not the models of the confirmation")
            continue
        if [trial["models"] for trial in result["dev"]] != study.trial_models(arm):
            found.append(f"{arm.name}: these are not the models of the sweep")
            continue
        for run in result["val"]:
            if not all(math.isfinite(run["scores"][name]) for name in METRICS):
                found.append(f"{arm.name}: seed {run['seed']} has no finite score")
        for name, claimed, scored in _claims(study, arm, result):
            if not abs(claimed - scored) <= plan.max_rescore_gap:
                found.append(
                    f"{arm.name}: {name} was given as {claimed:.4f}, "
                    f"the saved model scores {scored:.4f}"
                )
    return found


def _claims(
    study: Study, arm: Arm, rescored: Mapping[str, Any]
) -> Iterator[tuple[str, float, float]]:
    """Pair every score that a run wrote with the one of its saved model.

    Args:
        study: The study.
        arm: The arm.
        rescored: Scores of the saved models of the arm.

    Yields:
        A description, the score from the run, and the score of the saved model.
    """
    if not arm.models:
        runs = study.read(Step.CONFIRM)["arms"][arm.name]["runs"]
        for run, again in zip(runs, rescored["val"], strict=True):
            for name in METRICS:
                label = f"{name} of seed {run['seed']}"
                yield label, run["trained"][name], again["scores"][name]
    if arm.tuned:
        trials = study.read(Step.SWEEP)["arms"][arm.name]["trials"]
        for index, (trial, again) in enumerate(zip(trials, rescored["dev"], strict=True)):
            if trial["models"]:
                claimed = trial["metrics"]["knn_top1"]
                yield f"knn_top1 of trial {index}", claimed, again["knn_top1"]


def _model_problems(models: Iterable[str]) -> list[str]:
    """Check that every run has a model of its own.

    Args:
        models: SHA-256 of the weights of all runs.

    Returns:
        One sentence per problem.
    """
    digests = list(models)
    found = []
    if not all(SHA256.fullmatch(digest) for digest in digests):
        found.append("a run has no SHA-256 of its saved model")
    if len(set(digests)) != len(digests):
        found.append("two runs have the same model")
    return found


def _data_problems(data: Mapping[str, Any], expected: Mapping[str, int]) -> list[str]:
    """Check that a run used the images that the plan names.

    Args:
        data: Identity of the images of the run.
        expected: Number of images by split.

    Returns:
        One sentence per problem.
    """
    found = [
        f"{split} has {data['images'].get(split)} images instead of {count}"
        for split, count in expected.items()
        if data["images"].get(split) != count
    ]
    if not DIGEST.fullmatch(data["fingerprint"]):
        found.append("the images have no fingerprint")
    return found


def _best_trial(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pick the successful trial with the highest k-NN accuracy.

    Args:
        trials: Finished trials.

    Returns:
        The first of the best ones.
    """
    working = (trial for trial in trials if math.isfinite(trial["metrics"]["train_loss"]))
    return max(working, key=lambda trial: trial["metrics"]["knn_top1"])


def _canonical(path: Path) -> bytes:
    """Read a JSON file in a form that does not depend on its layout or line endings.

    Args:
        path: File to read.

    Returns:
        The content as compact JSON with sorted keys.
    """
    return _canonical_json(json.loads(path.read_bytes()))


def _canonical_json(record: Any) -> bytes:
    """Serialize a decoded JSON value in a consistent form for hashing."""
    return json.dumps(record, sort_keys=True).encode()


_CHECKS: Mapping[Step, Callable[[Study, Mapping[str, Any]], list[str]]] = {
    Step.MATCH: _check_match,
    Step.MATCH_REVIEW: _check_review,
    Step.SHORT: _check_short,
    Step.SWEEP: _check_sweep,
    Step.CONFIRM: _check_confirm,
    Step.RESCORE: _check_rescore,
    Step.FINAL_REVIEW: _check_review,
}
