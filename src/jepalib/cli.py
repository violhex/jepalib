"""Command line of the package: train, evaluate, sweep, benchmark, and convert variants."""

import json
import logging
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import Collection, Sequence
from dataclasses import MISSING, fields
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_type_hints

import torch

from jepalib.base import Recipe
from jepalib.benchmark import PROTOCOLS, Protocol, compare, find_results, run_benchmark
from jepalib.data import preload_workers
from jepalib.data.prepare import prepare_images
from jepalib.evaluation import (
    AttentiveProbeConfig,
    KNNConfig,
    LinearProbeConfig,
    collapse_metrics,
    collect_features,
    score_attentive,
    score_knn,
    score_linear,
)
from jepalib.logs import configure_logging
from jepalib.registry import get_recipe, list_variants
from jepalib.study import (
    Arm,
    Step,
    Study,
    StudyError,
    add_evidence,
    format_report,
    format_status,
    redo,
    review_form,
    run_step,
)
from jepalib.training import TrainingConfig, load_model, load_recipe, save_model, train
from jepalib.tuning import SweepConfig, sweep
from jepalib.variants.ijepa import load_official_checkpoint

logger = logging.getLogger(__name__)

BENCHMARK_VARIANTS = ("ijepa", "lejepa")
PROTOCOL_FIELDS = ("epochs", "warmup_epochs", "seed", "resume_from_checkpoint")


def add_config_arguments(
    parser: ArgumentParser, config_type: type[Any], skip: Collection[str] = ()
) -> None:
    """Add one flag for every field of a flat configuration dataclass.

    Args:
        parser: Parser to extend in place.
        config_type: Dataclass with int, float, str, bool, or Path fields, optionally None.
        skip: Names of fields that get no flag and keep their defaults.
    """
    group = parser.add_argument_group(config_type.__name__)
    hints = get_type_hints(config_type)

    for item in fields(config_type):
        if item.name in skip:
            parser.set_defaults(**{item.name: item.default})
            continue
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
        "evaluate",
        parents=[logging_options],
        help="Score a checkpoint with k-NN, a linear probe, and optionally an attentive probe",
    )
    evaluate.add_argument("checkpoint", type=Path, help="Checkpoint folder inside a run folder")
    evaluate.add_argument("--path_to_data", required=True, type=Path, help="Data root")
    evaluate.add_argument("--num_workers", default=16, type=int, help="Data loading processes")
    evaluate.add_argument(
        "--attentive",
        action="store_true",
        help="Also train an attentive probe, which keeps every token in memory",
    )
    add_config_arguments(evaluate, KNNConfig)
    add_config_arguments(evaluate, LinearProbeConfig)
    add_config_arguments(evaluate, AttentiveProbeConfig)

    convert = commands.add_parser(
        "convert", parents=[logging_options], help="Convert official weights to a checkpoint"
    )
    convert.add_argument("variant", choices=("ijepa",), help="Variant of the official weights")
    convert.add_argument("source", type=Path, help="Downloaded file, such as a .pth.tar")
    convert.add_argument("--output", required=True, type=Path, help="New run folder to write")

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

    _add_benchmark_commands(commands, logging_options)
    _add_study_commands(commands, logging_options)
    return parser


def _add_study_commands(commands: Any, logging_options: ArgumentParser) -> None:
    """Add the commands that take a study through its steps.

    Args:
        commands: Subcommands of the package, extended in place.
        logging_options: Parser with the logging flags.
    """
    actions = commands.add_parser(
        "study", help="Match, test, tune, confirm, and review a variant, in that order"
    ).add_subparsers(dest="action", required=True)

    folder = ArgumentParser(add_help=False)
    folder.add_argument("study", type=Path, help="Study folder with a plan.json")
    step = ArgumentParser(add_help=False)
    step.add_argument("step", type=Step, choices=list(Step), help="Step of the study")

    actions.add_parser("status", parents=[folder], help="Show the steps and what comes next")
    actions.add_parser("report", parents=[folder], help="Print the result as Markdown")
    actions.add_parser("check", parents=[folder, step], help="Fail if a step may not start yet")
    form = actions.add_parser(
        "form", parents=[folder, step], help="Print an empty review to fill in"
    )
    form.add_argument(
        "--rerun", type=Path, help="Rows of the comparison that the reviewer ran, for match_review"
    )
    add = actions.add_parser("add", parents=[folder, step], help="Add the evidence of a step")
    add.add_argument("evidence", type=Path, help="JSON file written by the step")
    again = actions.add_parser(
        "redo", parents=[folder, step], help="Set a step and all later ones aside"
    )
    again.add_argument("--reason", required=True, help="Why, which the report shows")
    run = actions.add_parser(
        "run", parents=[folder, step, logging_options], help="Run a step on images as planned"
    )
    run.add_argument("--path_to_data", required=True, type=Path, help="Data root")
    run.add_argument("--working_directory", required=True, type=Path, help="Folder of all runs")
    run.add_argument("--output", required=True, type=Path, help="Folder that gets the evidence")
    run.add_argument("--num_workers", default=16, type=int, help="Data loading processes")
    run.add_argument("--tuning_data", type=Path, help="Data root of the sweep, for rescore")
    run.add_argument("--models", type=Path, help="Folder with all saved models, for rescore")


def _add_benchmark_commands(commands: Any, logging_options: ArgumentParser) -> None:
    """Add the commands that prepare, run, and compare benchmarks.

    Args:
        commands: Subcommands of the package, extended in place.
        logging_options: Parser with the logging flags.
    """
    prepare = commands.add_parser(
        "prepare", parents=[logging_options], help="Split a labelled image dataset for a benchmark"
    )
    prepare.add_argument("source", type=Path, help="Folder with train and val images, or Parquet")
    prepare.add_argument("--output", required=True, type=Path, help="New data root to write")
    prepare.add_argument(
        "--dev_images_per_class",
        default=50,
        type=int,
        help="Training images per class set aside for choosing hyperparameters",
    )
    prepare.add_argument(
        "--classes", type=Path, help="Text file with one class to keep per line, all by default"
    )

    compare_runs = commands.add_parser("compare", help="Compare finished benchmark runs")
    compare_runs.add_argument("runs", nargs="+", type=Path, help="Folders with benchmark runs")

    protocols = commands.add_parser(
        "benchmark", help="Train and score a variant under shared conditions"
    ).add_subparsers(dest="protocol", required=True)
    for protocol in PROTOCOLS.values():
        variants = protocols.add_parser(protocol.name, help=protocol.summary).add_subparsers(
            dest="variant", required=True
        )
        for name in BENCHMARK_VARIANTS:
            _add_benchmark_variant(variants, protocol, name, logging_options)


def _add_benchmark_variant(
    variants: Any, protocol: Protocol, name: str, logging_options: ArgumentParser
) -> None:
    """Add the command that benchmarks one variant.

    Args:
        variants: Subcommands of the protocol, extended in place.
        protocol: Conditions of the benchmark.
        name: Name of the variant.
        logging_options: Parser with the logging flags.
    """
    recipe = get_recipe(name)
    variant = variants.add_parser(name, parents=[logging_options], help=recipe.summary)
    add_config_arguments(variant, TrainingConfig, skip=PROTOCOL_FIELDS)
    recipe.add_arguments(variant)
    variant.set_defaults(
        **recipe.training_defaults, **protocol.variant_flags, **protocol.adapted_flags(name)
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line.

    Data loading processes start from a server that has already imported the package. Otherwise
    each of them spends seconds on imports, one after another, at the start of every epoch.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    args = build_parser().parse_args(argv)
    if args.command == "list":
        for name in list_variants():
            print(f"{name}: {get_recipe(name).summary}")
        return
    if args.command == "compare":
        print(compare(find_results(args.runs)))
        return
    if args.command == "study":
        _study(args)
        return

    configure_logging(args.log_level)
    preload_workers()

    if args.command == "evaluate":
        _evaluate(args)
        return
    if args.command == "prepare":
        classes = None if args.classes is None else args.classes.read_text("utf-8").split()
        prepare_images(args.source, args.output, args.dev_images_per_class, classes)
        return
    if args.command == "convert":
        model = load_official_checkpoint(args.source)
        checkpoint = save_model(model, args.variant, model.config, args.output, "official")
        logger.info("saved %s", checkpoint)
        return

    recipe = get_recipe(args.variant)
    model_config = recipe.config_from_args(args)
    training_config = config_from_args(TrainingConfig, args)
    if args.command == "train":
        train(recipe, model_config, training_config)
    elif args.command == "benchmark":
        results = run_benchmark(recipe, model_config, training_config, PROTOCOLS[args.protocol])
        print(compare(results))
    else:
        sweep(
            recipe,
            model_config,
            training_config,
            config_from_args(SweepConfig, args),
            config_from_args(KNNConfig, args),
        )


def _study(args: Namespace) -> None:
    """Show, check, or advance a study.

    Args:
        args: Parsed flags of the study command.

    Raises:
        SystemExit: If the study does not allow the action, or if its evidence does not pass.
    """
    try:
        study = Study(args.study)
        match args.action:
            case "status":
                print(format_status(study))
            case "report":
                print(format_report(study), end="")
            case "check":
                study.require_ready(args.step)
                print(f"{args.step} may start")
            case "form":
                rerun = json.loads(args.rerun.read_text("utf-8")) if args.rerun else None
                print(json.dumps(review_form(study, args.step, rerun), indent=2))
            case "add":
                if problems := add_evidence(study, args.step, args.evidence):
                    raise StudyError(f"{args.step} failed: {'; '.join(problems)}")
                print(f"{args.step} passed")
            case "redo":
                print(f"moved the old evidence to {redo(study, args.step, args.reason)}")
            case "run":
                configure_logging(args.log_level)
                preload_workers()
                evidence = run_step(
                    study,
                    args.step,
                    _configure_arm,
                    args.path_to_data,
                    args.working_directory,
                    args.output,
                    args.num_workers,
                    args.tuning_data,
                    args.models,
                )
                print(f"wrote {evidence}")
    except StudyError as error:
        raise SystemExit(f"error: {error}") from error


def _configure_arm(arm: Arm, flags: list[str]) -> tuple[Recipe[Any], Any, TrainingConfig]:
    """Build the configurations of one arm of a study.

    Args:
        arm: The arm.
        flags: Its flags, with those that the step adds.

    Returns:
        The recipe, the configuration of the variant, and the configuration of the run.
    """
    args = build_parser().parse_args(["train", arm.variant, *flags])
    recipe = get_recipe(arm.variant)
    return recipe, recipe.config_from_args(args), config_from_args(TrainingConfig, args)


def _evaluate(args: Namespace) -> None:
    """Score a checkpoint with k-NN, the probes, and the collapse metrics.

    Args:
        args: Parsed flags of the evaluate command.
    """
    recipe, model_config = load_recipe(args.checkpoint)
    model = load_model(args.checkpoint)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    knn_config = config_from_args(KNNConfig, args)
    features = collect_features(
        model,
        recipe,
        model_config,
        args.path_to_data,
        knn_config,
        num_workers=args.num_workers,
        keep_tokens=args.attentive,
    )

    knn = score_knn(
        features.train_features,
        features.train_labels,
        features.val_features,
        features.val_labels,
        k=knn_config.k,
        temperature=knn_config.temperature,
    )
    logger.info("k-NN top1=%.4f top5=%.4f", knn.top1, knn.top5)

    collapse = {
        name: value.item() for name, value in collapse_metrics(features.val_features).items()
    }
    logger.info(
        "embedding_std=%.4f effective_rank=%.1f of %d",
        collapse["embedding_std"],
        collapse["effective_rank"],
        features.val_features.shape[1],
    )

    linear = score_linear(
        features.train_features,
        features.train_labels,
        features.val_features,
        features.val_labels,
        config_from_args(LinearProbeConfig, args),
        device=next(model.parameters()).device,
    )
    logger.info("linear top1=%.4f top5=%.4f penalty=%g", linear.top1, linear.top5, linear.penalty)

    if features.train_tokens is not None and features.val_tokens is not None:
        attentive = score_attentive(
            features.train_tokens,
            features.train_labels,
            features.val_tokens,
            features.val_labels,
            config_from_args(AttentiveProbeConfig, args),
            device=next(model.parameters()).device,
        )
        logger.info(
            "attentive top1=%.4f top5=%.4f learning_rate=%g",
            attentive.top1,
            attentive.top5,
            attentive.learning_rate,
        )
