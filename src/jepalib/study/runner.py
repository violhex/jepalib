"""Runs the training steps of a study with the settings of its plan."""

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from accelerate.utils import set_seed

from jepalib.base import JEPAModel, Recipe
from jepalib.evaluation import (
    KNNConfig,
    collapse_metrics,
    collect_features,
    score_knn,
    score_linear,
)
from jepalib.study.gate import Arm, Step, Study, StudyError
from jepalib.training import EpochResult, TrainingConfig, train
from jepalib.tuning import SweepConfig, sweep
from jepalib.tuning.sweep import replace_fields

logger = logging.getLogger(__name__)

type Configure = Callable[[Arm, list[str]], tuple[Recipe[Any], Any, TrainingConfig]]


def run_step(
    study: Study,
    step: Step,
    configure: Configure,
    path_to_data: Path,
    working_directory: Path,
    output: Path,
    num_workers: int,
) -> Path:
    """Run the short test, the sweep, or the confirmation of a study.

    Epochs, seeds, trials, splits, and settings come from the plan and the sweep. The evidence is
    written after every run, so an interrupted step leaves what it finished.

    Args:
        study: The study.
        step: Step to run.
        configure: Function that turns the flags of an arm into its configurations.
        path_to_data: Data root with the splits that the step needs.
        working_directory: Folder that holds all runs.
        output: Folder that receives the evidence.
        num_workers: Number of data loading processes.

    Returns:
        The evidence file.

    Raises:
        StudyError: If the step may not start, does not train, or has other images than planned.
    """
    runners = {Step.SHORT: _run_short, Step.SWEEP: _run_sweep, Step.CONFIRM: _run_confirm}
    if step not in runners:
        raise StudyError(f"{step} is not a training step")
    study.require_ready(step)

    plan = study.plan
    data = describe_data(path_to_data)
    expected = plan.confirm_images if step is Step.CONFIRM else plan.tuning_images
    for split, count in expected.items():
        if data["images"].get(split) != count:
            raise StudyError(
                f"{path_to_data} has {data['images'].get(split)} {split} images, "
                f"the plan says {count}"
            )

    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{step}.json"
    evidence: dict[str, Any] = {**study.stamp(step), "data": data, "arms": {}}

    def save() -> None:
        """Write the evidence collected so far."""
        path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    def configure_arm(arm: Arm) -> tuple[Recipe[Any], Any, TrainingConfig]:
        """Build the configurations of an arm with the folders of this step."""
        folders = ["--path_to_data", str(path_to_data)]
        folders += ["--working_directory", str(working_directory)]
        folders += ["--experiment_name", f"{study.root.name}/{step}/{arm.name}"]
        return configure(arm, [*arm.flags, *folders, "--num_workers", str(num_workers)])

    runners[step](study, configure_arm, evidence, save)
    return path


def describe_data(root: Path) -> dict[str, Any]:
    """Identify the images of a data folder by their names and sizes.

    Args:
        root: Data root with one folder per split and one subfolder per class.

    Returns:
        The folder name, the number of images by split, and a fingerprint.
    """
    digest = hashlib.sha256()
    images: dict[str, int] = {}
    for split in sorted(path for path in root.iterdir() if path.is_dir()):
        files = sorted(path for path in split.glob("*/*") if path.is_file())
        images[split.name] = len(files)
        for path in files:
            name = path.relative_to(root).as_posix()
            digest.update(f"{name} {path.stat().st_size}\n".encode())
    return {
        "name": root.resolve().name,
        "images": images,
        "fingerprint": digest.hexdigest()[:16],
    }


def train_and_score(
    recipe: Recipe[Any],
    model_config: Any,
    config: TrainingConfig,
    knn_config: KNNConfig,
) -> dict[str, Any]:
    """Train with one seed and score the encoder before and after.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        config: Configuration of the run, with its seed.
        knn_config: Samples and split to score.

    Returns:
        The seed, the loss of every epoch, the scores, and the speed and memory of the run.
    """
    assert config.seed is not None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(config.seed)
    untrained = recipe.build_model(model_config).to(device)
    before = _score(untrained, recipe, model_config, config, knn_config)
    del untrained

    losses: list[float] = []
    ends = [time.perf_counter()]

    def record(result: EpochResult) -> None:
        """Remember the loss and the end of an epoch, or stop if the loss is not finite."""
        if not math.isfinite(result.loss):
            raise FloatingPointError(f"the loss is {result.loss} in epoch {result.epoch}")
        losses.append(result.loss)
        ends.append(time.perf_counter())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = train(recipe, model_config, config, on_epoch_end=record)
    memory = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    after = _score(model, recipe, model_config, config, knn_config)
    return {
        "seed": config.seed,
        "losses": losses,
        "untrained": before,
        "trained": after,
        "scoring_seconds": time.perf_counter() - ends[-1],
        "seconds_per_epoch": (ends[-1] - ends[0]) / len(losses),
        "peak_memory_gb": memory / 1e9,
    }


def _run_short(
    study: Study,
    configure: Callable[[Arm], tuple[Recipe[Any], Any, TrainingConfig]],
    evidence: dict[str, Any],
    save: Callable[[], None],
) -> None:
    """Train every arm for a few epochs, and try the sweep with one short trial.

    Args:
        study: The study.
        configure: Function that builds the configurations of an arm.
        evidence: Evidence to extend in place.
        save: Function that writes the evidence.
    """
    plan = study.plan
    for arm in plan.arms_to_run:
        recipe, model_config, config = configure(arm)
        config = replace(config, epochs=plan.short_epochs, seed=plan.sweep_seeds[0])
        run = train_and_score(recipe, model_config, config, _knn_config(study, "dev"))
        result = {"flags": list(arm.flags), "run": run, "sweep_trials": 0}
        evidence["arms"][arm.name] = result
        save()
        if arm.tuned:
            name = f"{config.experiment_name}/sweep"
            trial = replace(config, epochs=1, experiment_name=name)
            result["sweep_trials"] = len(_sweep_arm(study, recipe, model_config, trial, 1)[0])
            save()


def _run_sweep(
    study: Study,
    configure: Callable[[Arm], tuple[Recipe[Any], Any, TrainingConfig]],
    evidence: dict[str, Any],
    save: Callable[[], None],
) -> None:
    """Search for the best settings of every tuned arm.

    Args:
        study: The study.
        configure: Function that builds the configurations of an arm.
        evidence: Evidence to extend in place.
        save: Function that writes the evidence.
    """
    plan = study.plan
    evidence |= {"split": "dev", "epochs": plan.sweep_epochs, "seeds": list(plan.sweep_seeds)}
    for arm in plan.tuned_arms:
        recipe, model_config, config = configure(arm)
        config = replace(config, epochs=plan.sweep_epochs, seed=plan.sweep_seeds[0])
        trials, space = _sweep_arm(study, recipe, model_config, config, plan.trials)
        evidence["arms"][arm.name] = {"flags": list(arm.flags), "space": space, "trials": trials}
        save()


def _run_confirm(
    study: Study,
    configure: Callable[[Arm], tuple[Recipe[Any], Any, TrainingConfig]],
    evidence: dict[str, Any],
    save: Callable[[], None],
) -> None:
    """Train every arm with the confirmation seeds and score it on the val split.

    Args:
        study: The study.
        configure: Function that builds the configurations of an arm.
        evidence: Evidence to extend in place.
        save: Function that writes the evidence.
    """
    plan = study.plan
    evidence |= {"split": "val", "epochs": plan.confirm_epochs}
    for arm in plan.arms_to_run:
        params = study.best_params(arm) if arm.tuned else {}
        result: dict[str, Any] = {"flags": list(arm.flags), "params": params, "runs": []}
        evidence["arms"][arm.name] = result
        for seed in plan.confirm_seeds:
            recipe, model_config, config = configure(arm)
            config = replace(
                replace_fields(config, params.get("training", {})),
                epochs=plan.confirm_epochs,
                seed=seed,
                experiment_name=f"{config.experiment_name}/seed_{seed}",
            )
            model_config = replace_fields(model_config, params.get("model", {}))
            knn_config = _knn_config(study, "val")
            result["runs"].append(train_and_score(recipe, model_config, config, knn_config))
            save()


def _sweep_arm(
    study: Study, recipe: Recipe[Any], model_config: Any, config: TrainingConfig, trials: int
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """Sweep one arm on the dev split.

    Args:
        study: The study.
        recipe: Recipe of the variant.
        model_config: Configuration that the arm starts from.
        config: Configuration of the run that the arm starts from.
        trials: Number of trials.

    Returns:
        Every finished trial, and the lowest and highest value of every swept field.
    """
    space = recipe.search_space()
    seeds = len(study.plan.sweep_seeds)
    sweep(
        recipe,
        model_config,
        config,
        SweepConfig(num_trials=trials, seeds=seeds, cpus_per_trial=max(1, config.num_workers)),
        _knn_config(study, "dev"),
        space,
    )
    finished = json.loads((config.run_dir / "sweep_trials.json").read_text(encoding="utf-8"))
    ranges = {
        group: {name: asdict(item) for name, item in fields.items()}
        for group, fields in space.items()
    }
    return finished, ranges


def _knn_config(study: Study, split: str) -> KNNConfig:
    """Choose the labelled images that the scores use.

    Args:
        study: The study.
        split: Either dev or val.

    Returns:
        The configuration.
    """
    count: Mapping[str, int] = study.plan.scored_per_class
    return KNNConfig(
        val_split=split,
        train_images_per_class=count["train"],
        val_images_per_class=count[split],
    )


def _score(
    model: JEPAModel,
    recipe: Recipe[Any],
    model_config: Any,
    config: TrainingConfig,
    knn_config: KNNConfig,
) -> dict[str, float]:
    """Score a frozen encoder.

    Args:
        model: Model whose encoder is scored.
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        config: Data folder and number of data loading processes.
        knn_config: Samples and split to score.

    Returns:
        The k-NN and linear accuracy, and the collapse metrics.
    """
    features = collect_features(
        model, recipe, model_config, config.path_to_data, knn_config, config.num_workers
    )
    samples = (
        features.train_features,
        features.train_labels,
        features.val_features,
        features.val_labels,
    )
    knn = score_knn(*samples, k=knn_config.k, temperature=knn_config.temperature)
    linear = score_linear(*samples, device=next(model.parameters()).device)
    collapse = collapse_metrics(features.val_features)
    return {
        "knn_top1": knn.top1,
        "linear_top1": linear.top1,
        **{name: value.item() for name, value in collapse.items()},
    }
