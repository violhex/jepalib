"""Plant known bugs in healthy variants and see whether the benchmark notices.

None of these bugs crashes. Each one trains, prints a loss that falls, and saves checkpoints. The
benchmark should stop a bug before training, or show it as a run that did not learn, or as a clear
drop against the healthy run. Run the healthy variants first, with the same working directory:

    uv run accelerate launch --mixed_precision bf16 -m jepalib benchmark smoke lejepa \
        --experiment_name lejepa --path_to_data data/imagenette --working_directory work_dir
    uv run accelerate launch --mixed_precision bf16 benchmarks/planted_bugs.py \
        --path_to_data data/imagenette --working_directory work_dir
    uv run jepalib compare work_dir
"""

import logging
from argparse import ArgumentParser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, override

from torch import Tensor, nn

import jepalib
from jepalib.benchmark import PROTOCOLS, PreflightError, run_benchmark
from jepalib.cli import build_parser, config_from_args
from jepalib.logs import configure_logging
from jepalib.nn import EMATarget
from jepalib.training import TrainingConfig
from jepalib.variants.ijepa import IJEPA, IJEPAConfig
from jepalib.variants.ijepa.recipe import IJEPARecipe

logger = logging.getLogger("jepalib.planted_bugs")


def _discard_output(module: nn.Module, args: tuple[Tensor], output: Tensor) -> Tensor:
    """Return the input of a block, as if `token = block(tokens)` had a typo in the name."""
    return args[0]


class DiscardedBlocksRecipe(IJEPARecipe):
    """I-JEPA whose encoder blocks run without their outputs being used."""

    @override
    def build_model(self, config: IJEPAConfig) -> IJEPA:
        """Build I-JEPA with the bug.

        Args:
            config: Configuration of I-JEPA.

        Returns:
            The broken model.
        """
        model = super().build_model(config)
        for encoder in (model.context_encoder, model.target_encoder):
            for block in encoder.blocks:
                block.register_forward_hook(_discard_output)
        return model


@dataclass(frozen=True, slots=True, kw_only=True)
class PlantedBug:
    """Known mistake in one variant.

    Attributes:
        variant: Name of the variant.
        break_config: Function that turns a healthy configuration into a broken one.
        recipe: Recipe that carries the bug, or None if the configuration does.
    """

    variant: str
    break_config: Callable[[Any], Any] = lambda config: config
    recipe: IJEPARecipe | None = None


BUGS = {
    "discarded_blocks": PlantedBug(variant="ijepa", recipe=DiscardedBlocksRecipe()),
    "frozen_target": PlantedBug(
        variant="ijepa",
        break_config=lambda config: replace(config, target=EMATarget(start=1.0, end=1.0)),
    ),
    "inverted_momentum": PlantedBug(
        variant="ijepa",
        break_config=lambda config: replace(config, target=EMATarget(start=0.0, end=0.004)),
    ),
    "visible_targets": PlantedBug(
        variant="ijepa",
        break_config=lambda config: replace(config, mask=replace(config.mask, allow_overlap=True)),
    ),
    "no_sigreg": PlantedBug(
        variant="lejepa", break_config=lambda config: replace(config, sigreg_weight=0.0)
    ),
}


def main(argv: Sequence[str] | None = None) -> None:
    """Run the chosen bugs through the smoke benchmark with one seed.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--path_to_data", type=Path, required=True, help="Prepared Imagenette")
    parser.add_argument("--working_directory", type=Path, required=True)
    parser.add_argument("--bugs", nargs="+", choices=list(BUGS), default=list(BUGS))
    parser.add_argument("--per_gpu_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args(argv)
    configure_logging()

    protocol = replace(PROTOCOLS["smoke"], seeds=(0,))
    for name in args.bugs:
        bug = BUGS[name]
        recipe = bug.recipe or jepalib.get_recipe(bug.variant)
        flags = ["benchmark", "smoke", bug.variant, "--experiment_name", f"bug_{name}"]
        for flag in ("path_to_data", "working_directory", "per_gpu_batch_size", "num_workers"):
            flags += [f"--{flag}", str(getattr(args, flag))]
        parsed = build_parser().parse_args(flags)
        try:
            run_benchmark(
                recipe,
                bug.break_config(recipe.config_from_args(parsed)),
                config_from_args(TrainingConfig, parsed),
                protocol,
            )
        except PreflightError as error:
            logger.info("%s was stopped before training: %s", name, error)


if __name__ == "__main__":
    main()
