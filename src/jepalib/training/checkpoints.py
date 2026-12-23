"""Run configurations and trained weights on disk."""

import json
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_type_hints

from safetensors.torch import load_file, save_file

from jepalib.base import JEPAModel, Recipe
from jepalib.registry import get_recipe
from jepalib.training.config import TrainingConfig

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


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
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def check_run_folder(variant: str, model_config: Any, run_dir: Path) -> None:
    """Refuse a new run whose model differs from the checkpoints already in its folder.

    All checkpoints of a folder are read with its one configuration, which the new run replaces.

    Args:
        variant: Name of the variant.
        model_config: Configuration of the variant.
        run_dir: Folder of the new run.

    Raises:
        FileExistsError: If the folder holds checkpoints of another model.
    """
    checkpoint = next(run_dir.glob("checkpoint_*"), None)
    if checkpoint is None or not (run_dir / CONFIG_NAME).is_file():
        return
    recipe, earlier = load_recipe(checkpoint)
    if (recipe.name, earlier) != (variant, model_config):
        raise FileExistsError(
            f"{run_dir} holds checkpoints of a model with other settings, choose another "
            "experiment_name"
        )


def save_model(model: JEPAModel, variant: str, model_config: Any, run_dir: Path, name: str) -> Path:
    """Write a model that load_model and the evaluate command can read.

    Args:
        model: Model to write.
        variant: Name of the variant.
        model_config: Configuration of the variant.
        run_dir: Folder that receives the configuration, which must not hold a run yet.
        name: Name of the checkpoint folder inside run_dir.

    Returns:
        The checkpoint folder.

    Raises:
        FileExistsError: If run_dir already holds a run.
    """
    config_path = run_dir / CONFIG_NAME
    if config_path.exists():
        raise FileExistsError(f"{run_dir} already holds a run")

    checkpoint = run_dir / name
    checkpoint.mkdir(parents=True, exist_ok=True)
    weights = {key: value.contiguous() for key, value in model.state_dict().items()}
    save_file(weights, checkpoint / WEIGHTS_NAME)
    record = {
        "variant": variant,
        "model": asdict(model_config),
        "versions": {package: version(package) for package in ("jepalib", "torch")},
    }
    config_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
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


def _build_dataclass[ConfigT](config_type: type[ConfigT], values: Mapping[str, Any]) -> ConfigT:
    """Rebuild a nested configuration from decoded JSON.

    Args:
        config_type: Dataclass to build.
        values: Field values, with nested dataclasses as mappings and tuples as lists.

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
        if isinstance(value, Mapping) and is_dataclass(hints[item.name]):
            value = _build_dataclass(hints[item.name], value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[item.name] = value
    return config_type(**kwargs)
