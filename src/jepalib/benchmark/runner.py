"""Train and score one variant under a protocol."""

import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from accelerate.utils import send_to_device, set_seed
from torch.utils.data import DataLoader

import jepalib
from jepalib.base import ADDED_LATER, JEPAModel, Recipe
from jepalib.benchmark.preflight import COST_IMAGES, MIN_STEPS, run_preflight
from jepalib.benchmark.protocol import Protocol
from jepalib.data.prepare import RECORD_NAME, PreparedDataset, identify_images
from jepalib.evaluation import (
    collapse_metrics,
    collect_features,
    score_attentive,
    score_knn,
    score_linear,
)
from jepalib.training import EpochResult, TrainingConfig, train
from jepalib.training.checkpoints import (
    CONFIG_NAME,
    WEIGHTS_NAME,
    checkpoint_epoch,
    checkpoint_name,
)

logger = logging.getLogger(__name__)

PLAN_NAME = "plan.json"
RESULT_NAME = "result.json"
CHECKPOINT_FILES = (WEIGHTS_NAME, "optimizer.bin", "random_states_0.pkl")


@dataclass(frozen=True, slots=True, kw_only=True)
class Scores:
    """Quality of one frozen encoder.

    Attributes:
        knn_top1: Accuracy of the k-NN classifier on mean pooled tokens.
        linear_top1: Accuracy of the linear probe on mean pooled tokens.
        attentive_top1: Accuracy of the attentive probe on all tokens.
        embedding_std: How much the pooled features differ between images.
        effective_rank: How many directions the pooled features spread over.
    """

    knn_top1: float
    linear_top1: float
    attentive_top1: float
    embedding_std: float
    effective_rank: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SeedResult:
    """Outcome of one seed of a benchmark.

    Attributes:
        variant: Name of the variant.
        run_name: Name of the benchmark run, which tells settings of one variant apart.
        seed: Seed of the run.
        protocol: Name of the protocol.
        protocol_digest: Hash of the conditions of the protocol.
        dataset_fingerprint: Hash of the images.
        epochs: Number of training epochs.
        training_flops: Floating point operations spent on training.
        training_seconds: Time spent on training, or None if the run was resumed.
        final_loss: Mean training loss of the last epoch, or None if scoring was repeated alone.
        untrained: Scores of the same encoder before training.
        trained: Scores after training.
        code_digest: Hash of the source code of this package.
        versions: Versions of the packages that produced the result.
        settings_digest: Hash of the variant's and the optimizer's settings, or None in older files.
        planned_seeds: All seeds of the protocol, or None in older files.
    """

    variant: str
    run_name: str
    seed: int
    protocol: str
    protocol_digest: str
    dataset_fingerprint: str
    epochs: int
    training_flops: float
    training_seconds: float | None
    final_loss: float | None
    untrained: Scores
    trained: Scores
    code_digest: str
    versions: dict[str, str]
    settings_digest: str | None = None
    planned_seeds: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """What a benchmark run will do, decided before training.

    Attributes:
        protocol_digest: Hash of the conditions of the protocol.
        dataset_fingerprint: Hash of the images.
        settings_digest: Hash of the variant's and the optimizer's settings.
        flops_per_image: Measured training cost of one image.
        images_per_epoch: Number of training images.
        epochs: Number of epochs that fit the compute budget.
        warmup_epochs: Number of those epochs that warm up the learning rate.
        num_workers: Number of data loading processes, or None in older files.
    """

    protocol_digest: str
    dataset_fingerprint: str
    settings_digest: str
    flops_per_image: float
    images_per_epoch: int
    epochs: int
    warmup_epochs: int
    num_workers: int | None = None


def run_benchmark[ConfigT](
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    training_config: TrainingConfig,
    protocol: Protocol,
    seeds: Sequence[int] | None = None,
) -> list[SeedResult]:
    """Train and score one variant with the seeds of a protocol.

    Finished seeds are read back instead of repeated, and an interrupted seed continues from its
    last checkpoint.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant, with the encoder of the protocol.
        training_config: Optimization settings of the variant, and the data and output folders. The
            protocol replaces the seed and the number of epochs, and warmup keeps its share.
        protocol: Conditions of the benchmark.
        seeds: Seeds of the protocol to run now, or None for all of them.

    Returns:
        One result per seed that was asked for.

    Raises:
        PreflightError: If the variant is visibly broken.
        ValueError: If the settings, the seeds, or the data do not fit the protocol, or if the run
            folder holds a run with other or unknown settings.
    """
    seeds = protocol.seeds if seeds is None else seeds
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(protocol.seeds):
        raise ValueError(f"seeds must be different ones of {protocol.seeds}, got {tuple(seeds)}")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("the benchmark runs in one process, start it without several GPUs")
    protocol.check_model(model_config)
    dataset = load_dataset_record(training_config.path_to_data, protocol)
    plan = _make_plan(recipe, model_config, training_config, protocol, dataset)
    _update_results(training_config.run_dir, plan, protocol)

    results = []
    for seed in seeds:
        seed_config = replace(
            training_config,
            experiment_name=f"{training_config.experiment_name}/seed_{seed}",
            seed=seed,
            epochs=plan.epochs,
            warmup_epochs=plan.warmup_epochs,
        )
        path = seed_config.run_dir / RESULT_NAME
        if path.exists():
            logger.info("seed %d is already finished", seed)
            weights = seed_config.run_dir / checkpoint_name(plan.epochs - 1) / WEIGHTS_NAME
            for needed in (weights, seed_config.run_dir / CONFIG_NAME):
                if not needed.exists():
                    logger.warning("its result is kept, but to load its model %s is needed", needed)
            results.append(read_result(path))
            continue
        result = _run_seed(recipe, model_config, seed_config, protocol, plan, seed)
        _write_record(path, result)
        results.append(result)
    return results


def measure_cost[ConfigT](
    recipe: Recipe[ConfigT], model_config: ConfigT, training_config: TrainingConfig
) -> float:
    """Run the preflight checks on real batches and measure the cost of training.

    The cost can change from batch to batch, since I-JEPA draws the size of its masks once per batch
    and cuts them to the shortest one. So this averages over thousands of images.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        training_config: Batch size, data folder, and number of data loading processes.

    Returns:
        Floating point operations per training image.

    Raises:
        PreflightError: If the variant is visibly broken.
        ValueError: If the dataset is smaller than the batches needed.
    """
    set_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = training_config.per_gpu_batch_size // training_config.gradient_accumulation_steps
    loader: DataLoader[Any] = DataLoader(
        recipe.build_dataset(model_config, training_config.path_to_data),
        batch_size=batch_size,
        shuffle=True,
        num_workers=training_config.num_workers,
        prefetch_factor=1 if training_config.num_workers else None,
        drop_last=True,
        collate_fn=recipe.build_collate(model_config),
    )
    if len(loader) < MIN_STEPS:
        raise ValueError(f"the dataset holds fewer than {MIN_STEPS} batches of {batch_size} images")
    steps = min(max(MIN_STEPS, math.ceil(COST_IMAGES / batch_size)), len(loader))
    batches = (send_to_device(batch, device) for batch in islice(loader, steps))

    config: Any = model_config
    model = recipe.build_model(model_config).to(device)
    return run_preflight(model, batches, batch_size, config.image_size, steps)


def score_encoder[ConfigT](
    model: JEPAModel,
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    training_config: TrainingConfig,
    protocol: Protocol,
) -> Scores:
    """Score a frozen encoder with every scorer of a protocol.

    Args:
        model: Model whose encoder is scored.
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        training_config: Data folder and number of data loading processes.
        protocol: Conditions of the benchmark.

    Returns:
        The scores on the val split.
    """
    device = next(model.parameters()).device
    features = collect_features(
        model,
        recipe,
        model_config,
        training_config.path_to_data,
        protocol.knn,
        num_workers=training_config.num_workers,
        keep_tokens=True,
    )
    assert features.train_tokens is not None and features.val_tokens is not None
    pooled = (
        features.train_features,
        features.train_labels,
        features.val_features,
        features.val_labels,
    )
    knn = score_knn(*pooled, k=protocol.knn.k, temperature=protocol.knn.temperature)
    linear = score_linear(*pooled, protocol.linear, device=device)
    attentive = score_attentive(
        features.train_tokens,
        features.train_labels,
        features.val_tokens,
        features.val_labels,
        protocol.attentive,
        device=device,
    )
    logger.info(
        "probe settings chosen on held-out training images: penalty=%g learning_rate=%g",
        linear.penalty,
        attentive.learning_rate,
    )
    collapse = collapse_metrics(features.val_features)
    return Scores(
        knn_top1=knn.top1,
        linear_top1=linear.top1,
        attentive_top1=attentive.top1,
        embedding_std=collapse["embedding_std"].item(),
        effective_rank=collapse["effective_rank"].item(),
    )


def load_dataset_record(root: Path, protocol: Protocol) -> PreparedDataset:
    """Check that a data folder is prepared, unchanged, and fits a protocol.

    Args:
        root: Folder written by prepare_images.
        protocol: Conditions of the benchmark.

    Returns:
        The identity of the dataset.

    Raises:
        FileNotFoundError: If the folder is not prepared.
        ValueError: If the images changed, or if the number of classes is wrong.
    """
    path = root / RECORD_NAME
    if not path.exists():
        raise FileNotFoundError(f"{root} is not prepared, run `jepalib prepare` first")
    recorded = PreparedDataset(**json.loads(path.read_text(encoding="utf-8")))
    if identify_images(root) != recorded:
        raise ValueError(f"the images in {root} changed since they were prepared")
    if recorded.num_classes != protocol.num_classes:
        raise ValueError(
            f"protocol {protocol.name} needs {protocol.num_classes} classes, "
            f"{root} has {recorded.num_classes}"
        )
    return recorded


def read_result(path: Path) -> SeedResult:
    """Read the result of one seed.

    Args:
        path: File written by run_benchmark.

    Returns:
        The result.
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    for name in ("untrained", "trained"):
        record[name] = Scores(**record[name])
    if record.get("planned_seeds") is not None:
        record["planned_seeds"] = tuple(record["planned_seeds"])
    return SeedResult(**record)


def digest_code() -> str:
    """Hash the source code of this package.

    The version number stays the same between commits, so it cannot tell whether two results came
    from the same code.

    Returns:
        A short hash.
    """
    root = Path(jepalib.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()[:12]


def _make_plan[ConfigT](
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    training_config: TrainingConfig,
    protocol: Protocol,
    dataset: PreparedDataset,
) -> Plan:
    """Decide the length of training, or read the decision of an earlier start.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        training_config: Optimization settings of the variant.
        protocol: Conditions of the benchmark.
        dataset: Identity of the dataset.

    Returns:
        The plan, which is also written to plan.json in the run folder.

    Raises:
        ValueError: If the run folder holds a plan with other settings, or seeds without a plan.
    """
    path = training_config.run_dir / PLAN_NAME
    settings_digest = _digest_settings(recipe.name, model_config, training_config)
    identity = (protocol.digest, dataset.fingerprint, settings_digest)
    if path.exists():
        plan = Plan(**json.loads(path.read_text(encoding="utf-8")))
        if (plan.protocol_digest, plan.dataset_fingerprint, plan.settings_digest) != identity:
            raise ValueError(
                f"{training_config.run_dir} holds a run with other settings, protocol, or data, "
                "choose another experiment_name"
            )
        if plan.num_workers not in (None, training_config.num_workers):
            logger.warning(
                "the run began with %d data loading processes and continues with %d, so its "
                "batches will differ from those of an uninterrupted run",
                plan.num_workers,
                training_config.num_workers,
            )
        return plan

    if any(training_config.run_dir.glob("seed_*")):
        raise ValueError(
            f"{training_config.run_dir} holds seeds without their {PLAN_NAME}, so their settings "
            "are not known"
        )
    flops_per_image = measure_cost(recipe, model_config, training_config)
    epochs = int(protocol.training_flops / (flops_per_image * dataset.num_images["train"]))
    if epochs < 1:
        raise ValueError(f"the budget of protocol {protocol.name} is less than one epoch")
    warmup = training_config.warmup_epochs / training_config.epochs * epochs
    plan = Plan(
        protocol_digest=protocol.digest,
        dataset_fingerprint=dataset.fingerprint,
        settings_digest=settings_digest,
        flops_per_image=flops_per_image,
        images_per_epoch=dataset.num_images["train"],
        epochs=epochs,
        warmup_epochs=max(1, round(warmup)) if warmup > 0 else 0,
        num_workers=training_config.num_workers,
    )
    training_config.run_dir.mkdir(parents=True, exist_ok=True)
    _write_record(path, plan)
    logger.info(
        "checks passed, %.2f GFLOPs per image, so the budget is %d epochs per seed",
        flops_per_image / 1e9,
        epochs,
    )
    return plan


def _update_results(run_dir: Path, plan: Plan, protocol: Protocol) -> None:
    """Make the finished seeds of a run agree on its name, settings, and planned seeds.

    A run can move to a folder with another name, a protocol can get more seeds, and older results
    lack their settings. The plan was checked against the current settings, so it holds for every
    seed in the folder.

    Args:
        run_dir: Folder of the run.
        plan: Plan of the run.
        protocol: Conditions of the benchmark.
    """
    for path in run_dir.glob(f"seed_*/{RESULT_NAME}"):
        recorded = read_result(path)
        result = replace(
            recorded,
            run_name=run_dir.name,
            settings_digest=recorded.settings_digest or plan.settings_digest,
            planned_seeds=tuple(sorted({*protocol.seeds, *(recorded.planned_seeds or ())})),
        )
        if result != recorded:
            _write_record(path, result)


def _write_record(path: Path, record: Plan | SeedResult) -> None:
    """Write a JSON file that is either complete or missing.

    Args:
        path: File to write.
        record: Content of the file.
    """
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")
    unfinished.replace(path)


def _run_seed[ConfigT](
    recipe: Recipe[ConfigT],
    model_config: ConfigT,
    config: TrainingConfig,
    protocol: Protocol,
    plan: Plan,
    seed: int,
) -> SeedResult:
    """Score, train, and score again with one seed.

    Args:
        recipe: Recipe of the variant.
        model_config: Configuration of the variant.
        config: Configuration of the training run.
        protocol: Conditions of the benchmark.
        plan: Length of training.
        seed: Seed of the run.

    Returns:
        The result.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    code_digest = digest_code()
    set_seed(seed)
    untrained = score_encoder(
        recipe.build_model(model_config).to(device), recipe, model_config, config, protocol
    )
    logger.info("seed %d untrained: %s", seed, untrained)

    checkpoint = _last_checkpoint(config.run_dir)
    if checkpoint is not None:
        config = replace(config, resume_from_checkpoint=checkpoint)
    losses: list[float] = []

    def record_loss(result: EpochResult) -> None:
        """Keep the loss of an epoch."""
        losses.append(result.loss)

    start = time.perf_counter()
    model = train(recipe, model_config, config, on_epoch_end=record_loss)
    seconds = time.perf_counter() - start
    trained = score_encoder(model, recipe, model_config, config, protocol)
    logger.info("seed %d trained: %s", seed, trained)

    return SeedResult(
        variant=recipe.name,
        run_name=config.run_dir.parent.name,
        seed=seed,
        protocol=protocol.name,
        protocol_digest=plan.protocol_digest,
        dataset_fingerprint=plan.dataset_fingerprint,
        epochs=plan.epochs,
        training_flops=plan.flops_per_image * plan.images_per_epoch * plan.epochs,
        training_seconds=seconds if checkpoint is None else None,
        final_loss=losses[-1] if losses else None,
        untrained=untrained,
        trained=trained,
        code_digest=code_digest,
        versions={name: version(name) for name in ("jepalib", "torch")},
        settings_digest=plan.settings_digest,
        planned_seeds=protocol.seeds,
    )


def _digest_settings(variant: str, model_config: Any, training_config: TrainingConfig) -> str:
    """Hash the settings that change what a variant learns.

    Args:
        variant: Name of the variant.
        model_config: Configuration of the variant.
        training_config: Optimization settings of the variant.

    Returns:
        A short hash that ignores folders, logging, the number of workers, and settings that were
        added later and still have their default, so that older runs can continue.
    """
    training = asdict(training_config)
    for name in (
        "experiment_name",
        "path_to_data",
        "working_directory",
        "resume_from_checkpoint",
        "save_checkpoint_interval",
        "num_workers",
        "seed",
        "save_failed_step",
        "log_wandb",
        "log_mlflow",
        "wandb_run_name",
    ):
        del training[name]
    record = {"variant": variant, "model": _settings(model_config), "training": training}
    encoded = json.dumps(record, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def _last_checkpoint(run_dir: Path) -> str | None:
    """Find the newest complete checkpoint of a run.

    The random states are written last, so once they are there, the other files are finished.

    Args:
        run_dir: Folder of the run.

    Returns:
        The checkpoint name, or None if there is no complete one.
    """
    names = [
        path.name
        for path in run_dir.glob("checkpoint_*")
        if all((path / name).exists() for name in CHECKPOINT_FILES)
    ]
    return max(names, key=checkpoint_epoch, default=None)


def _settings(config: Any) -> Any:
    """Turn a configuration into dictionaries, without unused settings that were added later.

    Args:
        config: Configuration, or a value inside one.

    Returns:
        The value, with every dataclass replaced by a dictionary.
    """
    if isinstance(config, (list, tuple)):
        return [_settings(value) for value in config]
    if isinstance(config, dict):
        return {key: _settings(value) for key, value in config.items()}
    if not is_dataclass(config):
        return config
    return {
        item.name: _settings(getattr(config, item.name))
        for item in fields(config)
        if not (item.metadata == ADDED_LATER and getattr(config, item.name) == item.default)
    }
