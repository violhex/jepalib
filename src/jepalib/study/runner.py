"""Runs the training steps of a study with the settings of its plan."""

import hashlib
import json
import logging
import math
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from accelerate.utils import set_seed
from safetensors.torch import load

from jepalib.base import JEPAModel, Recipe
from jepalib.data.images import image_files
from jepalib.evaluation import (
    KNNConfig,
    collapse_metrics,
    collect_features,
    score_knn,
    score_linear,
)
from jepalib.study.gate import (
    MODELS_FOLDER,
    REVIEW_CRITERIA,
    Arm,
    Step,
    Study,
    StudyError,
    hash_file,
)
from jepalib.training import EpochResult, TrainingConfig, train
from jepalib.training.checkpoints import WEIGHTS_NAME, checkpoint_name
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
    tuning_data: Path | None = None,
    models: Path | None = None,
) -> Path:
    """Run the short test, the sweep, the confirmation, or the rescoring of a study.

    Epochs, seeds, trials, splits, and settings come from the plan and the sweep. The evidence is
    written after every run, so an interrupted step leaves what it finished.

    Args:
        study: The study.
        step: Step to run.
        configure: Function that turns the flags of an arm into its configurations.
        path_to_data: Data root with the splits that the step needs.
        working_directory: Folder that holds all runs.
        output: Folder that receives the evidence, and the models of the sweep and confirmation.
        num_workers: Number of data loading processes.
        tuning_data: Data root of the sweep, which only the rescoring needs.
        models: Folder with the models to score again, under any name, for the rescoring.

    Returns:
        The evidence file.

    Raises:
        StudyError: If the step may not start, does not train, or has other images than planned, or
            if the images change during the rescoring.
    """
    if step in REVIEW_CRITERIA or step is Step.MATCH:
        raise StudyError(f"{step} is not a step that runs here")
    study.require_ready(step)

    plan = study.plan
    tuning = step in (Step.SHORT, Step.SWEEP)
    data = _planned_data(path_to_data, plan.tuning_images if tuning else plan.confirm_images)

    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{step}.json"
    evidence: dict[str, Any] = {**study.stamp(step), "data": data, "arms": {}}

    def save(destination: Path = path) -> None:
        """Keep unfinished rescoring outside the evidence format, even if copied or renamed."""
        record = evidence if destination == path else {"progress": evidence}
        draft = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output, delete=False
            ) as temporary:
                draft = Path(temporary.name)
                json.dump(record, temporary, indent=2)
            draft.replace(destination)
        finally:
            if draft is not None:
                draft.unlink(missing_ok=True)

    def configure_arm(arm: Arm) -> tuple[Recipe[Any], Any, TrainingConfig]:
        """Build the configurations of an arm with the folders of this step."""
        folders = ["--path_to_data", str(path_to_data)]
        folders += ["--working_directory", str(working_directory)]
        folders += ["--experiment_name", f"{study.root.name}/{step}/{arm.name}"]
        return configure(arm, [*arm.flags, *folders, "--num_workers", str(num_workers)])

    keep = partial(_keep_model, output / MODELS_FOLDER)
    match step:
        case Step.SHORT:
            _run_short(study, configure_arm, evidence, save)
        case Step.SWEEP:
            _run_sweep(study, configure_arm, evidence, save, keep)
        case Step.CONFIRM:
            _run_confirm(study, configure_arm, evidence, save, keep)
        case _:
            if tuning_data is None or models is None:
                raise StudyError("rescore needs the data of the sweep and the saved models")
            evidence["tuning_data"] = _planned_data(tuning_data, plan.tuning_images)
            progress = output / "rescore.draft.json"
            save_progress = partial(save, progress)
            _run_rescore(study, configure_arm, evidence, save_progress, tuning_data, models)
            if (describe_data(path_to_data), describe_data(tuning_data)) != (
                data,
                evidence["tuning_data"],
            ):
                raise StudyError("the images changed while the models were scored, so start again")
            save()
            progress.unlink(missing_ok=True)
    return path


def _planned_data(root: Path, expected: Mapping[str, int]) -> dict[str, Any]:
    """Identify the images of a data folder, and check that they are the planned ones.

    Args:
        root: Data root.
        expected: Number of images by split.

    Returns:
        The identity of the images.

    Raises:
        StudyError: If a split has another number of images.
    """
    data = describe_data(root)
    for split, count in expected.items():
        if data["images"].get(split) != count:
            raise StudyError(
                f"{root} has {data['images'].get(split)} {split} images, the plan says {count}"
            )
    return data


def _keep_model(folder: Path, config: TrainingConfig) -> str:
    """Copy the last weights of a run next to the evidence.

    Args:
        folder: Folder that receives the weights, named after their hash.
        config: Configuration of the finished run.

    Returns:
        The SHA-256 of the weights.
    """
    source = config.run_dir / checkpoint_name(config.epochs - 1) / WEIGHTS_NAME
    digest = hash_file(source)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, folder / f"{digest}.safetensors")
    return digest


def describe_data(root: Path) -> dict[str, Any]:
    """Identify the images of a data folder by their names and contents.

    Args:
        root: Data root with one folder per split and one subfolder per class.

    Returns:
        The folder name, the number of images by split, and a fingerprint.
    """
    digest = hashlib.sha256()
    images: dict[str, int] = {}
    for split in sorted(path for path in root.iterdir() if path.is_dir()):
        files = image_files(split)
        images[split.name] = len(files)
        for path in files:
            name = path.relative_to(root).as_posix()
            digest.update(f"{name} {hash_file(path)}\n".encode())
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
        The seed, the loss of every epoch, the collapse metrics of the training batches in the last
        epoch, the scores, and the speed and memory of the run.
    """
    assert config.seed is not None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(config.seed)
    untrained = recipe.build_model(model_config).to(device)
    before = _score(untrained, recipe, model_config, config, knn_config)
    del untrained

    losses: list[float] = []
    batches: dict[str, float] = {}
    ends = [time.perf_counter()]

    def record(result: EpochResult) -> None:
        """Remember the loss and the end of an epoch, or stop if the loss is not finite."""
        if not math.isfinite(result.loss):
            raise FloatingPointError(f"the loss is {result.loss} in epoch {result.epoch}")
        losses.append(result.loss)
        batches.update({name: result.metrics[name] for name in ("embedding_std", "effective_rank")})
        ends.append(time.perf_counter())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = train(recipe, model_config, config, on_epoch_end=record)
    memory = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    after = _score(model, recipe, model_config, config, knn_config)
    return {
        "seed": config.seed,
        "losses": losses,
        "batches": batches,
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
            tried: list[dict[str, Any]] = []
            _sweep_arm(study, recipe, model_config, trial, 1, tried.append)
            result["sweep_trials"] = sum("error" not in item for item in tried)
            save()


def _run_sweep(
    study: Study,
    configure: Callable[[Arm], tuple[Recipe[Any], Any, TrainingConfig]],
    evidence: dict[str, Any],
    save: Callable[[], None],
    keep: Callable[[TrainingConfig], str],
) -> None:
    """Search for the best settings of every tuned arm.

    Args:
        study: The study.
        configure: Function that builds the configurations of an arm.
        evidence: Evidence to extend in place.
        save: Function that writes the evidence.
        keep: Function that saves the model of a run and returns its hash.
    """
    plan = study.plan
    evidence |= {"split": "dev", "epochs": plan.sweep_epochs, "seeds": list(plan.sweep_seeds)}
    for arm in plan.tuned_arms:
        recipe, model_config, config = configure(arm)
        config = replace(config, epochs=plan.sweep_epochs, seed=plan.sweep_seeds[0])
        config = replace(config, save_checkpoint_interval=plan.sweep_epochs)
        trials: list[dict[str, Any]] = []
        evidence["arms"][arm.name] = {
            "flags": list(arm.flags),
            "space": _describe_space(recipe),
            "trials": trials,
        }

        def record(
            trial: dict[str, Any],
            config: TrainingConfig = config,
            trials: list[dict[str, Any]] = trials,
        ) -> None:
            """Save a trial and its models as soon as it ends."""
            finished = math.isfinite(trial["metrics"]["train_loss"])
            models = [
                keep(replace(config, experiment_name=f"{trial['experiment_name']}/seed_{seed}"))
                for seed in (plan.sweep_seeds if finished else ())
            ]
            trials.append({**trial, "models": models})
            save()

        _sweep_arm(study, recipe, model_config, config, plan.trials, record)


def _run_confirm(
    study: Study,
    configure: Callable[[Arm], tuple[Recipe[Any], Any, TrainingConfig]],
    evidence: dict[str, Any],
    save: Callable[[], None],
    keep: Callable[[TrainingConfig], str],
) -> None:
    """Train every arm with the confirmation seeds and score it on the val split.

    Args:
        study: The study.
        configure: Function that builds the configurations of an arm.
        evidence: Evidence to extend in place.
        save: Function that writes the evidence.
        keep: Function that saves the model of a run and returns its hash.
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
                save_checkpoint_interval=plan.confirm_epochs,
                seed=seed,
                experiment_name=f"{config.experiment_name}/seed_{seed}",
            )
            model_config = replace_fields(model_config, params.get("model", {}))
            knn_config = _knn_config(study, "val")
            try:
                run = train_and_score(recipe, model_config, config, knn_config)
                result["runs"].append({**run, "model": keep(config)})
            except FloatingPointError as error:
                logger.warning("seed %d of %s diverged: %s", seed, arm.name, error)
                result["runs"].append({"seed": seed, "error": str(error)})
            save()


def _run_rescore(
    study: Study,
    configure: Callable[[Arm], tuple[Recipe[Any], Any, TrainingConfig]],
    evidence: dict[str, Any],
    save: Callable[[], None],
    tuning_data: Path,
    folder: Path,
) -> None:
    """Load the saved models and score them again, without looking at the claimed scores.

    The settings come from the plan and the sweep, not from a file next to the weights.

    Args:
        study: The study.
        configure: Function that builds the configurations of an arm.
        evidence: Evidence to extend in place.
        save: Function that writes the evidence.
        tuning_data: Data root of the sweep.
        folder: Folder with the weights.

    Raises:
        StudyError: If a model is missing, changes during the run, or does not fit its arm.
    """
    files = study.find_models(folder)

    def load_model(
        arm: Arm, digest: str, params: Mapping[str, Mapping[str, float]]
    ) -> tuple[JEPAModel, Any]:
        """Load one saved model with the settings of its run."""
        recipe, model_config, _ = configure(arm)
        model_config = replace_fields(model_config, params.get("model", {}))
        weights = files[digest].read_bytes()
        if hashlib.sha256(weights).hexdigest() != digest:
            raise StudyError(f"{files[digest]} changed while the models were scored")
        model = recipe.build_model(model_config)
        try:
            model.load_state_dict(load(weights))
        except RuntimeError as error:
            raise StudyError(f"{files[digest]} does not fit arm {arm.name}: {error}") from error
        return model, model_config

    def score(
        arm: Arm, digest: str, params: Mapping[str, Mapping[str, float]], split: str
    ) -> dict[str, float]:
        """Score one saved model."""
        recipe, _, config = configure(arm)
        if split == "dev":
            config = replace(config, path_to_data=tuning_data)
        model, model_config = load_model(arm, digest, params)
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        return _score(model, recipe, model_config, config, _knn_config(study, split))

    for arm in study.plan.arms:
        for digest in study.models(arm).values():
            load_model(arm, digest, study.best_params(arm) if arm.tuned else {})

    for arm in study.plan.arms:
        best = study.best_params(arm) if arm.tuned else {}
        result: dict[str, Any] = {"val": [], "dev": []}
        evidence["arms"][arm.name] = result
        for seed, digest in study.models(arm).items():
            scores = score(arm, digest, best, "val")
            result["val"].append({"seed": seed, "model": digest, "scores": scores})
            save()
        if not arm.tuned:
            continue
        trials = study.read(Step.SWEEP)["arms"][arm.name]["trials"]
        for trial in trials:
            digests: Sequence[str] = trial["models"]
            accuracies = [score(arm, item, trial["params"], "dev")["knn_top1"] for item in digests]
            again = fmean(accuracies) if accuracies else None
            result["dev"].append({"models": list(digests), "knn_top1": again})
            save()


def _sweep_arm(
    study: Study,
    recipe: Recipe[Any],
    model_config: Any,
    config: TrainingConfig,
    trials: int,
    on_trial_end: Callable[[dict[str, Any]], None],
) -> None:
    """Sweep one arm on the dev split.

    Args:
        study: The study.
        recipe: Recipe of the variant.
        model_config: Configuration that the arm starts from.
        config: Configuration of the run that the arm starts from.
        trials: Number of trials.
        on_trial_end: Function that gets every trial when it ends.
    """
    seeds = len(study.plan.sweep_seeds)
    sweep(
        recipe,
        model_config,
        config,
        SweepConfig(num_trials=trials, seeds=seeds, cpus_per_trial=max(1, config.num_workers)),
        _knn_config(study, "dev"),
        on_trial_end=on_trial_end,
    )


def _describe_space(recipe: Recipe[Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Write down the lowest and highest value of every swept field.

    Args:
        recipe: Recipe of the variant.

    Returns:
        The ranges by group and field.
    """
    return {
        group: {name: asdict(item) for name, item in fields.items()}
        for group, fields in recipe.search_space().items()
    }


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
