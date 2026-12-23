"""Search for the hyperparameters with the most useful representations."""

import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, cast

import torch

from jepalib.base import Recipe, SearchRange, SearchSpace
from jepalib.data import preload_workers
from jepalib.evaluation import KNNConfig, evaluate_knn
from jepalib.files import replace_text
from jepalib.training import EpochResult, TrainingConfig, train

logger = logging.getLogger(__name__)

if "ray" in sys.modules and "RAY_ENABLE_UV_RUN_RUNTIME_ENV" not in os.environ:
    logger.warning(
        "Ray was imported before jepalib. Under uv run, set RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 first, "
        "or it copies the working directory for every worker"
    )
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

METRIC = "knn_top1"
RESULTS_NAME = "sweep.json"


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
        Mean and standard deviation over seeds of the k-NN accuracy, and the mean final loss. A
        setting whose loss stops being finite with any seed gets an accuracy of zero and no loss.
    """
    model_config = replace_fields(model_config, params.get("model", {}))
    training_config = replace_fields(training_config, params.get("training", {}))

    scores: list[float] = []
    losses: list[float] = []
    for offset in range(seeds):
        seed = (training_config.seed or 0) + offset
        epoch_losses: list[float] = []
        try:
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
        except FloatingPointError as error:
            logger.warning("the setting diverged with seed %d: %s", seed, error)
            return {METRIC: 0.0, f"{METRIC}_std": 0.0, "train_loss": math.inf}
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
    on_trial_end: Callable[[dict[str, Any]], None] | None = None,
) -> SweepResult:
    """Search for the setting with the highest k-NN accuracy.

    Trials are not ranked by training loss, because a collapsed model can reach a very low one.
    They run in the current environment: under `uv run`, Ray would otherwise copy the working
    directory, data included, and install the packages again for every worker. Ray reads that
    setting when it is imported, so import this module before ray.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant to start from.
        training_config: Configuration of the run to start from.
        config: Size and resources of the sweep, or None for the defaults.
        knn_config: Configuration of the evaluation, or None for the defaults.
        space: Ranges to search, or None for those of the recipe.
        on_trial_end: Function called with every trial when it ends, or None. A trial has its
            params, metrics, and experiment_name. One that failed twice has an accuracy of zero, an
            infinite loss, and an error.

    Returns:
        The best setting, which is also written to sweep.json in the run folder, next to every
        trial and to all settings that training the winner again needs.

    Raises:
        ImportError: If the tune extra is not installed.
        OSError: If sweep.json cannot be written. The log then has its content.
        RuntimeError: If no trial finished.
    """
    try:
        import ray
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

    def trainable(params: dict[str, dict[str, float]]) -> dict[str, float | str]:
        """Run one trial inside a Ray worker."""
        preload_workers()
        trial_name = tune.get_context().get_trial_name()
        trial_config = replace(base, experiment_name=f"{base.experiment_name}/{trial_name}")
        scores = run_trial(params, recipe, model_config, trial_config, knn_config, config.seeds)
        return {**scores, "experiment_name": trial_config.experiment_name}

    trials: list[dict[str, Any]] = []
    names = (METRIC, f"{METRIC}_std", "train_loss")

    class Record(tune.Callback):
        """Collects every trial when it ends."""

        def on_trial_complete(
            self, iteration: int, trials: list[Any], trial: Any, **info: Any
        ) -> None:
            """Record a trial that returned its scores."""
            result = trial.last_result
            self.add(
                {
                    "params": trial.config,
                    "metrics": {name: result[name] for name in names},
                    "experiment_name": result["experiment_name"],
                }
            )

        def on_trial_error(
            self, iteration: int, trials: list[Any], trial: Any, **info: Any
        ) -> None:
            """Record a trial that failed twice."""
            reason = (trial.get_error() or "unknown error").strip().splitlines()[-1]
            self.add(
                {
                    "params": trial.config,
                    "metrics": dict(zip(names, (0.0, 0.0, math.inf), strict=True)),
                    "experiment_name": f"{base.experiment_name}/{trial}",
                    "error": str(reason),
                }
            )

        def add(self, record: dict[str, Any]) -> None:
            """Keep a record and pass it on."""
            trials.append(record)
            if on_trial_end:
                on_trial_end(record)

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

    if not ray.is_initialized():
        ray.init()
    cpus = min(config.cpus_per_trial, int(ray.cluster_resources()["CPU"]))
    if cpus < config.cpus_per_trial:
        logger.warning("this machine has only %d CPUs for a trial", cpus)

    tuner = tune.Tuner(
        tune.with_resources(trainable, {"cpu": cpus, "gpu": gpus}),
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
        run_config=tune.RunConfig(
            name="ray",
            storage_path=str(base.run_dir),
            failure_config=tune.FailureConfig(max_failures=1),
            callbacks=[Record()],
        ),
    )
    results = tuner.fit()
    best = results.get_best_result()

    if best.config is None or best.metrics is None:
        raise RuntimeError("the sweep finished without a result")

    result = SweepResult(
        params=best.config,
        metrics={name: best.metrics[name] for name in names},
    )
    logger.info("best setting: %s, %s", result.params, result.metrics)
    winner = {
        "variant": recipe.name,
        "model": asdict(replace_fields(cast(Any, model_config), result.params.get("model", {}))),
        "training": asdict(replace_fields(training_config, result.params.get("training", {}))),
        "evaluation": asdict(knn_config),
        "seeds": config.seeds,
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
    try:
        replace_text(path, text)
    except OSError:
        logger.error("could not write %s, its content is:\n%s", path, text)
        raise


def _record_loss(losses: list[float], result: EpochResult) -> None:
    """Append the loss of an epoch to a list.

    Args:
        losses: List to extend in place.
        result: Outcome of the epoch.

    Raises:
        FloatingPointError: If the loss is not finite.
    """
    if not math.isfinite(result.loss):
        raise FloatingPointError(f"the loss is {result.loss} in epoch {result.epoch}")
    losses.append(result.loss)
