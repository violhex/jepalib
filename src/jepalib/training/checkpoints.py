"""Run configurations and trained weights on disk."""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_origin, get_type_hints
from uuid import uuid4

from safetensors.torch import load_file, save_file

from jepalib.base import JEPAModel, Recipe
from jepalib.files import claim_folder, replace_text
from jepalib.nn.transformer import EXECUTION_ONLY
from jepalib.registry import get_recipe
from jepalib.training.config import TrainingConfig

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
PART_SUFFIX = ".part"
UNFINISHED_NAME = re.compile(rf".+\.[0-9a-f]{{32}}{re.escape(PART_SUFFIX)}")


def checkpoint_name(epoch: int) -> str:
    """Name the checkpoint of an epoch.

    Args:
        epoch: Index of the finished epoch.

    Returns:
        The folder name.
    """
    return f"checkpoint_{epoch}"


def checkpoint_epoch(name: str) -> int:
    """Read the epoch from a checkpoint name.

    Args:
        name: Folder name written by checkpoint_name.

    Returns:
        Index of the finished epoch.

    Raises:
        ValueError: If the name does not end in an epoch.
    """
    suffix = name.rpartition("_")[2]
    if not suffix.isdecimal():
        raise ValueError(f"checkpoint name must look like checkpoint_9, got {name!r}")
    return int(suffix)


def save_run_config(variant: str, model_config: Any, training_config: TrainingConfig) -> None:
    """Record what a run was started with, next to its checkpoints.

    Args:
        variant: Name of the variant.
        model_config: Configuration of the variant.
        training_config: Configuration of the run.
    """
    record = {
        "variant": variant,
        "model": asdict(model_config),
        "training": asdict(training_config),
        "versions": {name: version(name) for name in ("jepalib", "torch")},
    }
    training_config.run_dir.mkdir(parents=True, exist_ok=True)
    path = training_config.run_dir / CONFIG_NAME
    replace_text(path, json.dumps(record, indent=2, default=str))


def check_run_folder(variant: str, model_config: Any, run_dir: Path, *, resuming: bool) -> None:
    """Refuse a run whose model differs from the weights already in its folder.

    All weights of a folder are read with its one configuration, which the run replaces. Settings
    that only change how the model is computed, such as checkpoint_activations, may differ.

    Args:
        variant: Name of the variant.
        model_config: Configuration of the variant.
        run_dir: Folder of the run.
        resuming: Whether the run continues from a checkpoint in the folder.

    Raises:
        FileExistsError: If the folder holds weights of another model, or if a new run finds weights
            without a configuration.
    """
    if not any(_holds_weights(path) for path in run_dir.glob("*")):
        return
    if not (run_dir / CONFIG_NAME).is_file():
        if resuming:
            return
        raise FileExistsError(f"{run_dir} holds weights without {CONFIG_NAME}, choose another name")
    record = json.loads((run_dir / CONFIG_NAME).read_text(encoding="utf-8"))
    same_variant = record["variant"] == variant
    earlier = _build_dataclass(type(model_config), record["model"]) if same_variant else None
    if earlier is None or _model_settings(earlier) != _model_settings(model_config):
        advice = "repeat its settings" if resuming else "choose another experiment_name"
        raise FileExistsError(
            f"{run_dir} holds weights of a model with other settings, {advice}: "
            f"saved {record['variant']} {record['model']}, requested {variant} {model_config}"
        )


def save_model(model: JEPAModel, variant: str, model_config: Any, run_dir: Path, name: str) -> Path:
    """Write a model that load_model and the evaluate command can read.

    Earlier versions wrote the weights before the configuration. Weights with this name and without
    a configuration therefore come from an interrupted export, and are set aside.

    Args:
        model: Model to write.
        variant: Name of the variant.
        model_config: Configuration of the variant.
        run_dir: Folder that receives the configuration, which must not hold a run yet.
        name: Name of the checkpoint folder inside run_dir.

    Returns:
        The checkpoint folder.

    Raises:
        FileExistsError: If run_dir already holds weights, or if another program is using it.
        ValueError: If the name ends like a folder that is still being written.
    """
    if name.endswith(PART_SUFFIX):
        raise ValueError(f"the name of a checkpoint must not end in {PART_SUFFIX}, got {name}")
    record = {
        "variant": variant,
        "model": asdict(model_config),
        "versions": {package: version(package) for package in ("jepalib", "torch")},
    }
    weights = {key: value.contiguous() for key, value in model.state_dict().items()}
    checkpoint = run_dir / name
    part = run_dir / f"{name}.{uuid4().hex}{PART_SUFFIX}"
    with claim_folder(run_dir):
        has_config = (run_dir / CONFIG_NAME).exists()
        leftover = checkpoint if not has_config and _holds_only_weights(checkpoint) else None
        if any(path != leftover and _holds_weights(path) for path in run_dir.glob("*")):
            raise FileExistsError(f"{run_dir} already holds a run")
        if leftover:
            leftover.replace(run_dir / f"{name}.{uuid4().hex}{PART_SUFFIX}")
        part.mkdir()
        save_file(weights, part / WEIGHTS_NAME)
        replace_text(run_dir / CONFIG_NAME, json.dumps(record, indent=2, default=str))
        part.replace(checkpoint)
    return checkpoint


def load_recipe(checkpoint: str | Path) -> tuple[Recipe[Any], Any]:
    """Find the variant and configuration that produced a checkpoint.

    Args:
        checkpoint: Checkpoint folder inside a run folder.

    Returns:
        The recipe and the configuration of the variant.
    """
    path = Path(checkpoint).resolve().parent / CONFIG_NAME
    record = json.loads(path.read_text(encoding="utf-8"))
    recipe = get_recipe(record["variant"])
    return recipe, _build_dataclass(recipe.config_type, record["model"])


def load_model(checkpoint: str | Path) -> JEPAModel:
    """Load a trained model.

    Args:
        checkpoint: Checkpoint folder inside a run folder.

    Returns:
        The model in evaluation mode, on the CPU.
    """
    recipe, config = load_recipe(checkpoint)
    model = recipe.build_model(config)
    model.load_state_dict(load_file(Path(checkpoint) / WEIGHTS_NAME))
    return model.eval()


def _holds_weights(folder: Path) -> bool:
    """Recognize a folder with a saved model.

    Args:
        folder: Folder inside a run folder.

    Returns:
        Whether it is a checkpoint of the trainer or was written by save_model.
    """
    if UNFINISHED_NAME.fullmatch(folder.name):
        return False
    return folder.name.startswith("checkpoint_") or (folder / WEIGHTS_NAME).is_file()


def _holds_only_weights(folder: Path) -> bool:
    """Recognize what save_model leaves behind, unlike the trainer, which also saves its state.

    Args:
        folder: Folder that may not exist.

    Returns:
        Whether the folder exists and holds nothing but weights.
    """
    return folder.is_dir() and {path.name for path in folder.iterdir()} <= {WEIGHTS_NAME}


def _model_settings(config: Any) -> dict[str, Any]:
    """Collect the settings that decide which model a configuration describes.

    Args:
        config: Dataclass instance, which may hold others.

    Returns:
        The values by field name, without fields marked as EXECUTION_ONLY.
    """
    values = {
        item.name: getattr(config, item.name)
        for item in fields(config)
        if not item.metadata.get(EXECUTION_ONLY)
    }
    return {
        name: _model_settings(value) if is_dataclass(value) else value
        for name, value in values.items()
    }


def _build_dataclass[ConfigT](config_type: type[ConfigT], values: Mapping[str, Any]) -> ConfigT:
    """Rebuild a nested configuration from decoded JSON.

    Args:
        config_type: Dataclass to build.
        values: Field values, with nested dataclasses as mappings and tuples as lists. Lists stay
            lists only where the dataclass asks for one.

    Returns:
        The configuration.
    """
    if not is_dataclass(config_type):
        raise TypeError(f"{config_type.__name__} must be a dataclass")

    hints = get_type_hints(config_type)
    kwargs: dict[str, Any] = {}
    for item in fields(config_type):
        if item.name not in values:
            continue
        value = values[item.name]
        hint = hints[item.name]
        if isinstance(value, Mapping) and is_dataclass(hint):
            value = _build_dataclass(hints[item.name], value)
        elif isinstance(value, list) and list not in (hint, get_origin(hint)):
            value = tuple(value)
        kwargs[item.name] = value
    return config_type(**kwargs)
