"""Search for the hyperparameters with the most useful representations."""

import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, cast
from uuid import uuid4

import torch

from jepalib.base import Recipe, SearchRange, SearchSpace
from jepalib.data import preload_workers
from jepalib.evaluation import KNNConfig, evaluate_knn
from jepalib.training import EpochResult, TrainingConfig, train

logger = logging.getLogger(__name__)

METRIC = "knn_top1"
RESULTS_NAME = "sweep.json"
TRIALS_NAME = "finished_trials.jsonl"


@dataclass(frozen=True, slots=True, kw_only=True)
class SweepConfig:
    """Size and resources of a sweep. The command line turns every field into a flag."""

    num_trials: int = field(default=20, metadata={"help": "Number of settings to try"})
    seeds: int = field(default=3, metadata={"help": "Training runs averaged for each setting"})
    cpus_per_trial: int = field(default=4, metadata={"help": "CPUs reserved for each trial"})
    gpus_per_trial: float | None = field(
        default=None, metadata={"help": "GPUs reserved for each trial, one if available"}
    )

    def __post_init__(self) -> None:
        """Validate the counts."""
        if min(self.num_trials, self.seeds, self.cpus_per_trial) < 1:
            raise ValueError("num_trials, seeds, and cpus_per_trial must be positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class SweepResult:
    """Best setting found by a sweep.

    Attributes:
        params: Values of the swept fields, grouped as in the search space.
        metrics: Mean and standard deviation over seeds of the k-NN accuracy, and the mean loss.
    """

    params: dict[str, dict[str, float]]
    metrics: dict[str, float]


def run_trial[ConfigT](
    params: Mapping[str, Mapping[str, float]],
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    training_config: TrainingConfig,
    knn_config: KNNConfig,
    seeds: int,
) -> dict[str, float]:
    """Train one setting with several seeds and evaluate each run.

    Args:
        params: Values of the swept fields, grouped as in the search space.
        recipe: Recipe of the variant.
        model_config: Configuration of the variant to start from.
        training_config: Configuration of the run to start from. Its seed is the first one.
        knn_config: Configuration of the evaluation.
        seeds: Number of training runs.

    Returns:
        Mean and standard deviation over seeds of the k-NN accuracy, and the mean final loss.
    """
    model_config = replace_fields(model_config, params.get("model", {}))
    training_config = replace_fields(training_config, params.get("training", {}))

    scores: list[float] = []
    losses: list[float] = []
    for offset in range(seeds):
        seed = (training_config.seed or 0) + offset
        epoch_losses: list[float] = []
        model = train(
            recipe,
            model_config,
            replace(
                training_config,
                seed=seed,
                experiment_name=f"{training_config.experiment_name}/seed_{seed}",
            ),
            on_epoch_end=partial(_record_loss, epoch_losses),
        )
        result = evaluate_knn(
            model,
            recipe,
            model_config,
            training_config.path_to_data,
            knn_config,
            num_workers=training_config.num_workers,
        )
        scores.append(result.top1)
        losses.append(epoch_losses[-1])

    return {
        METRIC: fmean(scores),
        f"{METRIC}_std": pstdev(scores),
        "train_loss": fmean(losses),
    }


def sweep[ConfigT](
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    training_config: TrainingConfig,
    config: SweepConfig | None = None,
    knn_config: KNNConfig | None = None,
    space: SearchSpace | None = None,
) -> SweepResult:
    """Search for the setting with the highest k-NN accuracy.

    Trials are not ranked by training loss, because a collapsed model can reach a very low one.
    They run in the current environment: under `uv run`, Ray would otherwise copy the working
    directory, data included, and install the packages again for every worker.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant to start from.
        training_config: Configuration of the run to start from.
        config: Size and resources of the sweep, or None for the defaults.
        knn_config: Configuration of the evaluation, or None for the defaults.
        space: Ranges to search, or None for those of the recipe.

    Returns:
        The best setting, which is also written to sweep.json in the run folder, next to every
        finished trial and to all settings that training the winner again needs. While the sweep
        runs, finished_trials.jsonl gets a line for every trial that finishes. The lines of an
        earlier sweep move to a file with another name.

    Raises:
        ImportError: If the tune extra is not installed.
        OSError: If sweep.json cannot be written. The log then has its content.
        RuntimeError: If no trial finished.
    """
    if "ray" in sys.modules and "RAY_ENABLE_UV_RUN_RUNTIME_ENV" not in os.environ:
        logger.warning(
            "Ray was imported before the sweep; under uv run, set RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 "
            "first, or it copies the working directory for every worker"
        )
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    try:
        from ray import tune
        from ray.tune.search.optuna import OptunaSearch
    except ImportError as error:
        raise ImportError("sweeps need the tune extra: uv add 'jepalib[tune]'") from error

    config = config if config is not None else SweepConfig()
    knn_config = knn_config if knn_config is not None else KNNConfig()
    space = space if space is not None else recipe.search_space()
    base = replace(
        training_config,
        path_to_data=training_config.path_to_data.resolve(),
        working_directory=training_config.working_directory.resolve(),
    )

    names = (METRIC, f"{METRIC}_std", "train_loss")

    def trainable(params: dict[str, dict[str, float]]) -> dict[str, float]:
        """Run one trial inside a Ray worker."""
        preload_workers()
        trial_name = tune.get_context().get_trial_name()
        trial_config = replace(base, experiment_name=f"{base.experiment_name}/{trial_name}")
        return run_trial(params, recipe, model_config, trial_config, knn_config, config.seeds)

    def record_finished(*, trial: Any, **_: Any) -> None:
        """Record a finished trial from the process that runs the sweep, so writes never overlap."""
        metrics = {name: trial.last_result[name] for name in names if name in trial.last_result}
        _record_trial(base.run_dir / TRIALS_NAME, trial.config, metrics)

    recorder: Any = tune.Callback()
    recorder.on_trial_complete = record_finished

    def to_domain(search_range: SearchRange) -> Any:
        """Convert a range to its Ray Tune equivalent."""
        if search_range.integer:
            whole = tune.lograndint if search_range.log else tune.randint
            return whole(round(search_range.low), round(search_range.high) + 1)
        sampler = tune.loguniform if search_range.log else tune.uniform
        return sampler(search_range.low, search_range.high)

    warmup = space.get("training", {}).get("warmup_epochs")
    if warmup is not None and warmup.high >= base.epochs:
        logger.warning(
            "a warmup of up to %g epochs is searched, but trials train for %d: some never reach "
            "their peak learning rate",
            warmup.high,
            base.epochs,
        )

    gpus = config.gpus_per_trial
    if gpus is None:
        gpus = 1.0 if torch.cuda.is_available() else 0.0

    tuner = tune.Tuner(
        tune.with_resources(trainable, {"cpu": config.cpus_per_trial, "gpu": gpus}),
        param_space={
            group: {name: to_domain(value) for name, value in ranges.items()}
            for group, ranges in space.items()
        },
        tune_config=tune.TuneConfig(
            metric=METRIC,
            mode="max",
            num_samples=config.num_trials,
            search_alg=OptunaSearch(seed=base.seed),
        ),
        run_config=tune.RunConfig(name="ray", storage_path=str(base.run_dir), callbacks=[recorder]),
    )
    base.run_dir.mkdir(parents=True, exist_ok=True)
    _start_records(base.run_dir / TRIALS_NAME)
    results = tuner.fit()
    best = results.get_best_result()

    if best.config is None or best.metrics is None:
        raise RuntimeError("the sweep finished without a result")

    result = SweepResult(
        params=best.config,
        metrics={name: best.metrics[name] for name in names},
    )
    trials = [
        {"params": trial.config, "metrics": {name: trial.metrics[name] for name in names}}
        for trial in (results[index] for index in range(len(results)))
        if trial.metrics is not None and METRIC in trial.metrics
    ]
    logger.info("best setting: %s, %s", result.params, result.metrics)
    winner = {
        "variant": recipe.name,
        "model": asdict(replace_fields(cast(Any, model_config), result.params.get("model", {}))),
        "training": asdict(replace_fields(training_config, result.params.get("training", {}))),
        "evaluation": asdict(knn_config),
        "seeds": config.seeds,
        "mixed_precision": os.environ.get("ACCELERATE_MIXED_PRECISION", "no"),
    }
    _write_results(base.run_dir, result, trials, winner)
    return result


def replace_fields[ConfigT](config: ConfigT, changes: Mapping[str, float]) -> ConfigT:
    """Copy a configuration dataclass with some fields changed.

    Args:
        config: Dataclass instance to copy.
        changes: New values by field name. A dot reaches into a nested configuration, such as
            encoder.drop_path.

    Returns:
        The copy.
    """
    values: dict[str, Any] = {}
    nested: dict[str, dict[str, float]] = {}
    for name, value in changes.items():
        outer, _, inner = name.partition(".")
        if inner:
            nested.setdefault(outer, {})[inner] = value
        else:
            values[outer] = value
    for outer, inner_changes in nested.items():
        values[outer] = replace_fields(getattr(config, outer), inner_changes)
    copy: Any = config
    return replace(copy, **values)


def _write_results(
    run_dir: Path,
    result: SweepResult,
    trials: Sequence[Mapping[str, Any]],
    winner: Mapping[str, Any],
) -> None:
    """Replace the results of an earlier sweep.

    The best setting and all trials share one file that only appears once it is complete, so they
    always belong to the same sweep.

    Args:
        run_dir: Folder of the sweep.
        result: Best setting.
        trials: Settings and metrics of every finished trial.
        winner: All settings of the best trial, searched or not.

    Raises:
        OSError: If the file cannot be written. The log then has its content.
    """
    record = asdict(result) | {"winner": winner, "trials": trials}
    text = json.dumps(record, indent=2, default=str)
    path = run_dir / RESULTS_NAME
    part = path.with_name(f"{path.name}.part")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(path)
    except OSError:
        logger.error("could not write %s, its content is:\n%s", path, text)
        part.unlink(missing_ok=True)
        raise


def _start_records(path: Path) -> None:
    """Start an empty file for finished trials, and keep those of an earlier sweep next to it.

    Args:
        path: File to start. If it is a link, the file it points to is replaced, not the link.
    """
    path = path.resolve()
    if path.exists() and path.stat().st_size:
        earlier = path.with_name(f"{path.stem}.{uuid4().hex}{path.suffix}")
        path.replace(earlier)
        logger.info("kept the trials of an earlier sweep in %s", earlier)
    path.write_text("", encoding="utf-8")


def _record_trial(path: Path, params: Mapping[str, Any], metrics: Mapping[str, float]) -> None:
    """Add a finished trial to a file, so that it survives a sweep that is stopped.

    Ray keeps the result as well, so a full disk only causes a warning. The file then stays as it
    was, without half a line at its end. Only one process may write to it at a time.

    Args:
        path: File with one JSON object per line.
        params: Values of the swept fields, grouped as in the search space.
        metrics: Metrics of the trial.
    """
    line = json.dumps({"params": params, "metrics": metrics}) + "\n"
    try:
        with path.open("ab", buffering=0) as file:
            size = file.seek(0, os.SEEK_END)
            try:
                if file.write(line.encode()) != len(line):
                    raise OSError("the disk is full")
            except OSError:
                file.truncate(size)
                raise
    except OSError as error:
        logger.warning("could not add a trial to %s: %s", path, error)


def _record_loss(losses: list[float], result: EpochResult) -> None:
    """Append the loss of an epoch to a list.

    Args:
        losses: List to extend in place.
        result: Outcome of the epoch.
    """
    losses.append(result.loss)
