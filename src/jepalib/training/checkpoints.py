"""Run configurations and trained weights on disk."""

import json
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_type_hints

from safetensors.torch import load_file, save_file

from jepalib.base import JEPAModel, Recipe
from jepalib.files import create_text, replace_text
from jepalib.nn.transformer import EXECUTION_ONLY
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


def save_run_config(
    variant: str, model_config: Any, training_config: TrainingConfig, *, new: bool = False
) -> None:
    """Record what a run was started with, next to its checkpoints.

    Args:
        variant: Name of the variant.
        model_config: Configuration of the variant.
        training_config: Configuration of the run.
        new: Whether the folder must not hold a configuration yet.

    Raises:
        FileExistsError: If new is set and the folder holds a configuration.
    """
    record = {
        "variant": variant,
        "model": asdict(model_config),
        "training": asdict(training_config),
        "versions": {name: version(name) for name in ("jepalib", "torch")},
    }
    training_config.run_dir.mkdir(parents=True, exist_ok=True)
    path = training_config.run_dir / CONFIG_NAME
    write = create_text if new else replace_text
    write(path, json.dumps(record, indent=2, default=str))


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
    saved = next((path for path in run_dir.glob("*") if _holds_weights(path)), None)
    if saved is None:
        return
    if not (run_dir / CONFIG_NAME).is_file():
        if resuming:
            return
        raise FileExistsError(f"{run_dir} holds weights without {CONFIG_NAME}, choose another name")
    recipe, earlier = load_recipe(saved)
    if (recipe.name, _model_settings(earlier)) != (variant, _model_settings(model_config)):
        advice = "repeat its settings" if resuming else "choose another experiment_name"
        raise FileExistsError(
            f"{run_dir} holds weights of a model with other settings, {advice}: "
            f"saved {recipe.name} {earlier}, requested {variant} {model_config}"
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
        FileExistsError: If run_dir already holds a run, or if one starts there in the meantime.
    """
    config_path = run_dir / CONFIG_NAME
    if config_path.exists() or any(_holds_weights(path) for path in run_dir.glob("*")):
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
    try:
        create_text(config_path, json.dumps(record, indent=2, default=str))
    except FileExistsError:
        (checkpoint / WEIGHTS_NAME).unlink()
        raise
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
    return folder.name.startswith("checkpoint_") or (folder / WEIGHTS_NAME).is_file()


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
