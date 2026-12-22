"""Command line of the package: list, train, evaluate, and sweep variants."""

import logging
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import Sequence
from dataclasses import MISSING, fields
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_type_hints

import torch

from jepalib.evaluation import KNNConfig, evaluate_knn
from jepalib.logs import configure_logging
from jepalib.registry import get_recipe, list_variants
from jepalib.training import TrainingConfig, load_model, load_recipe, train
from jepalib.tuning import SweepConfig, sweep

logger = logging.getLogger(__name__)


def add_config_arguments(parser: ArgumentParser, config_type: type[Any]) -> None:
    """Add one flag for every field of a flat configuration dataclass.

    Args:
        parser: Parser to extend in place.
        config_type: Dataclass with int, float, str, bool, or Path fields, optionally None.
    """
    group = parser.add_argument_group(config_type.__name__)
    hints = get_type_hints(config_type)

    for item in fields(config_type):
        value_type = hints[item.name]
        if isinstance(value_type, UnionType):
            value_type = next(arg for arg in get_args(value_type) if arg is not type(None))

        required = item.default is MISSING
        options: dict[str, Any] = {"help": item.metadata.get("help"), "required": required}
        if not required:
            options["default"] = item.default
        if value_type is bool:
            options["action"] = BooleanOptionalAction
        else:
            options["type"] = value_type
        group.add_argument(f"--{item.name}", **options)


def config_from_args[ConfigT](config_type: type[ConfigT], args: Namespace) -> ConfigT:
    """Build a configuration dataclass from the flags added by add_config_arguments.

    Args:
        config_type: Dataclass to build.
        args: Parsed flags.

    Returns:
        The configuration.
    """
    target: Any = config_type
    return config_type(**{item.name: getattr(args, item.name) for item in fields(target)})


def build_parser() -> ArgumentParser:
    """Build the command-line parser, with a subcommand for every registered variant.

    Returns:
        The parser.
    """
    parser = ArgumentParser(prog="jepalib", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    logging_options = ArgumentParser(add_help=False)
    logging_options.add_argument(
        "--log_level",
        default="INFO",
        type=str.upper,
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Lowest level of log messages to show",
    )

    commands.add_parser("list", help="List the available variants")

    evaluate = commands.add_parser(
        "evaluate", parents=[logging_options], help="Score a checkpoint with k-NN accuracy"
    )
    evaluate.add_argument("checkpoint", type=Path, help="Checkpoint folder inside a run folder")
    evaluate.add_argument("--path_to_data", required=True, type=Path, help="Data root")
    evaluate.add_argument("--num_workers", default=16, type=int, help="Data loading processes")
    add_config_arguments(evaluate, KNNConfig)

    for command, description in (
        ("train", "Train a variant"),
        ("sweep", "Search for good hyperparameters, ranked by k-NN accuracy"),
    ):
        variants = commands.add_parser(command, help=description).add_subparsers(
            dest="variant", required=True
        )
        for name in list_variants():
            recipe = get_recipe(name)
            variant = variants.add_parser(name, parents=[logging_options], help=recipe.summary)
            add_config_arguments(variant, TrainingConfig)
            variant.set_defaults(**recipe.training_defaults)
            recipe.add_arguments(variant)
            if command == "sweep":
                add_config_arguments(variant, SweepConfig)
                add_config_arguments(variant, KNNConfig)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    args = build_parser().parse_args(argv)
    if args.command == "list":
        for name in list_variants():
            print(f"{name}: {get_recipe(name).summary}")
        return

    configure_logging(args.log_level)

    if args.command == "evaluate":
        _evaluate(args)
        return

    recipe = get_recipe(args.variant)
    model_config = recipe.config_from_args(args)
    training_config = config_from_args(TrainingConfig, args)
    if args.command == "train":
        train(recipe, model_config, training_config)
    else:
        sweep(
            recipe,
            model_config,
            training_config,
            config_from_args(SweepConfig, args),
            config_from_args(KNNConfig, args),
        )


def _evaluate(args: Namespace) -> None:
    """Score a checkpoint.

    Args:
        args: Parsed flags of the evaluate command.
    """
    recipe, model_config = load_recipe(args.checkpoint)
    model = load_model(args.checkpoint)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    result = evaluate_knn(
        model,
        recipe.build_eval_transform(model_config),
        args.path_to_data,
        config_from_args(KNNConfig, args),
        num_workers=args.num_workers,
    )
    logger.info("k-NN top1=%.4f top5=%.4f", result.top1, result.top5)
