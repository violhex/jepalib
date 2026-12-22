"""Search for the hyperparameters with the most useful representations."""

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from statistics import fmean, pstdev
from typing import Any

import torch

from jepalib.base import Recipe, SearchRange, SearchSpace
from jepalib.evaluation import KNNConfig, evaluate_knn
from jepalib.training import EpochResult, TrainingConfig, train

logger = logging.getLogger(__name__)

METRIC = "knn_top1"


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
    transform = recipe.build_eval_transform(model_config)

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
            transform,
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

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant to start from.
        training_config: Configuration of the run to start from.
        config: Size and resources of the sweep, or None for the defaults.
        knn_config: Configuration of the evaluation, or None for the defaults.
        space: Ranges to search, or None for those of the recipe.

    Returns:
        The best setting, which is also written to sweep.json in the run folder.

    Raises:
        ImportError: If the tune extra is not installed.
        RuntimeError: If no trial finished.
    """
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

    def trainable(params: dict[str, dict[str, float]]) -> dict[str, float]:
        """Run one trial inside a Ray worker."""
        trial_name = tune.get_context().get_trial_name()
        trial_config = replace(base, experiment_name=f"{base.experiment_name}/{trial_name}")
        return run_trial(params, recipe, model_config, trial_config, knn_config, config.seeds)

    def to_domain(search_range: SearchRange) -> Any:
        """Convert a range to its Ray Tune equivalent."""
        sampler = tune.loguniform if search_range.log else tune.uniform
        return sampler(search_range.low, search_range.high)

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
        run_config=tune.RunConfig(name="ray", storage_path=str(base.run_dir)),
    )
    best = tuner.fit().get_best_result()

    if best.config is None or best.metrics is None:
        raise RuntimeError("the sweep finished without a result")

    result = SweepResult(
        params=best.config,
        metrics={name: best.metrics[name] for name in (METRIC, f"{METRIC}_std", "train_loss")},
    )
    path = base.run_dir / "sweep.json"
    path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    logger.info("best setting: %s, %s", result.params, result.metrics)
    return result


def replace_fields[ConfigT](config: ConfigT, changes: Mapping[str, float]) -> ConfigT:
    """Copy a configuration dataclass with some fields changed.

    Args:
        config: Dataclass instance to copy.
        changes: New values by field name.

    Returns:
        The copy.
    """
    copy: Any = config
    return replace(copy, **changes)


def _record_loss(losses: list[float], result: EpochResult) -> None:
    """Append the loss of an epoch to a list.

    Args:
        losses: List to extend in place.
        result: Outcome of the epoch.
    """
    losses.append(result.loss)
