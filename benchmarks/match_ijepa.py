"""Train I-JEPA with Meta's own code and with this package on the same batches, and compare them.

Meta's training function runs unchanged from a clone of its repository. This script only watches it:
it keeps the starting weights, every batch with its masks, and the numbers of every step. The
trainer of this package then starts from the same weights and gets the same batches. Whatever still
differs is a difference between the two implementations, or rounding.

    git clone https://github.com/facebookresearch/ijepa
    bash scripts/fetch_imagenette.sh 320
    uv run python benchmarks/match_ijepa.py ijepa data/imagenette2-320

It uses a few images of the folder, because it keeps every batch in memory, and runs on a CPU in
minutes. It cannot say how good the trained model is: that takes full training.
Meta's code is licensed for non-commercial use (CC BY-NC 4.0) and is not part of this package.
"""

import importlib
import logging
import sys
import tempfile
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, cast, override
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torchvision.datasets import ImageFolder

from jepalib.logs import configure_logging
from jepalib.training import TrainingConfig
from jepalib.training.trainer import Trainer
from jepalib.variants.ijepa import (
    IJEPA,
    IJEPABatch,
    IJEPACollator,
    IJEPAConfig,
    IJEPAMaskSampler,
    IJEPARecipe,
    load_official_checkpoint,
)

logger = logging.getLogger("jepalib.match_ijepa")


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """Numbers of one optimizer step.

    Attributes:
        loss: Training loss.
        learning_rate: Learning rate of the step.
        weight_decay: Weight decay of the step, for the weights that have any.
    """

    loss: float
    learning_rate: float
    weight_decay: float


@dataclass(slots=True, kw_only=True)
class Run:
    """What one implementation did.

    Attributes:
        initial: Weights before the first step.
        final: Weights after the last step.
        steps: Numbers of every step.
        batches: Images and masks of every step.
    """

    initial: IJEPA
    final: IJEPA
    steps: list[Step] = field(default_factory=list)
    batches: list[IJEPABatch] = field(default_factory=list)


class Replay:
    """Loader that hands out recorded batches in order, one epoch per iteration."""

    def __init__(
        self, batches: Sequence[IJEPABatch], steps_per_epoch: int, device: torch.device
    ) -> None:
        """Initialize the loader.

        Args:
            batches: Batches of all epochs.
            steps_per_epoch: Number of batches in an epoch.
            device: Device to put the batches on.
        """
        self.batches = iter(batches)
        self.steps_per_epoch = steps_per_epoch
        self.device = device

    def __len__(self) -> int:
        """Return the number of batches in an epoch."""
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[IJEPABatch]:
        """Yield the batches of the next epoch."""
        for _ in range(self.steps_per_epoch):
            yield IJEPABatch(*(tensor.to(self.device) for tensor in next(self.batches)))


def link_images(data: Path, folder: Path, count: int) -> None:
    """Make a small dataset out of a large one, with links to its images.

    Args:
        data: Folder with a train folder of images by class.
        folder: Folder to create, laid out in the same way.
        count: Number of images, spread evenly over the classes.
    """
    train = data / "train"
    samples = ImageFolder(train).samples
    count = min(count, len(samples))
    for index in range(count):
        image = Path(samples[index * len(samples) // count][0])
        link = folder / "train" / image.relative_to(train)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(image.resolve())


def import_official(source: Path, name: str) -> Any:
    """Import a module of Meta's repository.

    Args:
        source: Clone of the repository.
        name: Name of the module, such as src.train.

    Returns:
        The module.
    """
    folder = str(source.resolve())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    module = importlib.import_module(name)
    logging.getLogger().setLevel(logging.WARNING)
    return module


@contextmanager
def single_process_group(folder: Path) -> Iterator[None]:
    """Provide the process group that Meta's code needs, with this process alone in it.

    Args:
        folder: Existing folder for the rendezvous file.

    Yields:
        Nothing.
    """
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    address = f"file://{folder.resolve()}/rendezvous"
    dist.init_process_group(backend, init_method=address, rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def official_arguments(
    config: TrainingConfig, model: str, folder: Path, *, bfloat16: bool = False
) -> dict[str, Any]:
    """Write a configuration for Meta's training function.

    Everything that the training configuration does not decide is as in Meta's configuration files
    for ImageNet-1K, with the predictor depth that the paper gives for ViT-B/16.

    Args:
        config: Configuration of the run.
        model: Meta's name of the encoder, such as vit_small.
        folder: Existing folder for Meta's logs and checkpoints.
        bfloat16: Whether to train in mixed precision, which needs a GPU.

    Returns:
        The configuration.
    """
    return {
        "meta": {
            "use_bfloat16": bfloat16,
            "model_name": model,
            "load_checkpoint": False,
            "read_checkpoint": None,
            "copy_data": False,
            "pred_depth": 6,
            "pred_emb_dim": 384,
        },
        "data": {
            "use_gaussian_blur": False,
            "use_horizontal_flip": False,
            "use_color_distortion": False,
            "color_jitter_strength": 0.0,
            "batch_size": config.per_gpu_batch_size,
            "pin_mem": False,
            "num_workers": config.num_workers,
            "root_path": str(config.path_to_data),
            "image_folder": "",
            "crop_size": 224,
            "crop_scale": [0.3, 1.0],
        },
        "mask": {
            "allow_overlap": False,
            "patch_size": 16,
            "num_enc_masks": 1,
            "min_keep": 10,
            "enc_mask_scale": [0.85, 1.0],
            "num_pred_masks": 4,
            "pred_mask_scale": [0.15, 0.2],
            "aspect_ratio": [0.75, 1.5],
        },
        "optimization": {
            "ema": [0.996, 1.0],
            "ipe_scale": config.schedule_scale,
            "weight_decay": config.start_weight_decay,
            "final_weight_decay": config.final_weight_decay,
            "epochs": config.epochs,
            "warmup": config.warmup_epochs,
            "start_lr": config.start_lr,
            "lr": config.learning_rate,
            "final_lr": config.final_lr,
        },
        "logging": {"folder": str(folder), "write_tag": "jepa"},
    }


def run_official(source: Path, config: TrainingConfig, model: str, folder: Path) -> Run:
    """Run Meta's training function and record what it does.

    Args:
        source: Clone of Meta's repository.
        config: Configuration of the run.
        model: Meta's name of the encoder.
        folder: Existing folder for files of the run.

    Returns:
        The record of the run.
    """
    official = import_official(source, "src.train")
    first_file = folder / "first.pth.tar"
    batches: list[IJEPABatch] = []
    steps: list[Step] = []
    optimizers: list[torch.optim.Optimizer] = []
    init_model, init_opt = official.init_model, official.init_opt

    def watch_model(**kwargs: Any) -> tuple[nn.Module, nn.Module]:
        """Save the starting weights."""
        encoder, predictor = init_model(**kwargs)
        weights = encoder.state_dict()
        torch.save(
            {
                "encoder": weights,
                "target_encoder": weights,
                "predictor": predictor.state_dict(),
            },
            first_file,
        )
        return encoder, predictor

    def watch_optimizer(**kwargs: Any) -> Any:
        """Keep the optimizer, to read its hyperparameters."""
        built = init_opt(**kwargs)
        optimizers.append(built[0])
        return built

    class WatchedCollator(official.MBMaskCollator):
        """Meta's collate function, which also keeps its batches."""

        def __call__(self, batch: Any) -> Any:
            """Collate samples and keep a copy of the result."""
            (images, labels), context, targets = super().__call__(batch)
            batches.append(
                IJEPABatch(images.clone(), context[0].clone(), torch.stack(targets, dim=1))
            )
            return [images, labels], context, targets

    class WatchedLogger(official.CSVLogger):
        """Meta's log, which also keeps its numbers without rounding them."""

        def log(self, *values: Any) -> None:
            """Write a line and keep the numbers of the step."""
            super().log(*values)
            group = optimizers[0].param_groups[0]
            steps.append(
                Step(loss=values[2], learning_rate=group["lr"], weight_decay=group["weight_decay"])
            )

    with (
        single_process_group(folder),
        patch.object(official, "init_model", watch_model),
        patch.object(official, "init_opt", watch_optimizer),
        patch.object(official, "MBMaskCollator", WatchedCollator),
        patch.object(official, "CSVLogger", WatchedLogger),
    ):
        official.main(official_arguments(config, model, folder))
    return Run(
        initial=load_official_checkpoint(first_file),
        final=load_official_checkpoint(folder / "jepa-latest.pth.tar"),
        steps=steps,
        batches=batches,
    )


class StartFrom(IJEPARecipe):
    """Recipe of I-JEPA that starts from given weights."""

    def __init__(self, model: IJEPA) -> None:
        """Initialize the recipe.

        Args:
            model: Model to copy the weights from.
        """
        self.model = model

    @override
    def build_model(self, config: IJEPAConfig) -> IJEPA:
        """Build a model with the given weights.

        Args:
            config: Configuration of I-JEPA.

        Returns:
            The model.
        """
        model = super().build_model(config)
        model.load_state_dict(self.model.state_dict())
        return model


def run_ours(config: TrainingConfig, official: Run) -> Run:
    """Train with this package on the batches of another run, from the same weights.

    Args:
        config: Configuration of the run.
        official: Record of the run to repeat.

    Returns:
        The record of the run.
    """
    trainer = Trainer(StartFrom(official.initial), official.initial.config, config)
    trainer.loader = cast(
        Any, Replay(official.batches, trainer.steps_per_epoch, trainer.accelerator.device)
    )
    steps: list[Step] = []

    def keep(values: dict[str, float], **_: object) -> None:
        """Keep the numbers of the step."""
        steps.append(
            Step(
                loss=values["train_loss"],
                learning_rate=values["learning_rate"],
                weight_decay=values["weight_decay"],
            )
        )

    with patch.object(trainer.accelerator, "log", keep):
        final = cast(IJEPA, trainer.fit()).cpu()
    return Run(initial=official.initial, final=final, steps=steps, batches=official.batches)


def relative_distance(ours: nn.Module, official: nn.Module, start: nn.Module) -> float:
    """Compare two trained modules, relative to how far training moved the weights.

    Args:
        ours: Module trained by this package.
        official: The same module trained by Meta's code.
        start: The module before training.

    Returns:
        The distance between the trained weights, divided by the distance from the start.
    """
    pairs = zip(ours.parameters(), official.parameters(), start.parameters(), strict=True)
    apart = moved = 0.0
    for our_param, official_param, start_param in pairs:
        apart += (our_param - official_param).double().square().sum().item()
        moved += (official_param - start_param).double().square().sum().item()
    return (apart / moved) ** 0.5


def count_equal_masks(source: Path, config: IJEPAConfig, batches: int, batch_size: int) -> int:
    """Sample masks with both implementations from the same random numbers.

    Args:
        source: Clone of Meta's repository.
        config: Configuration of the model.
        batches: Number of batches to sample.
        batch_size: Images per batch.

    Returns:
        The number of batches whose masks are the same patch for patch.
    """
    collate = import_official(source, "src.masks.multiblock").MaskCollator(
        input_size=config.image_size,
        patch_size=config.patch_size,
        enc_mask_scale=config.mask.context_scale,
        pred_mask_scale=config.mask.target_scale,
        aspect_ratio=config.mask.aspect_ratio,
        nenc=1,
        npred=config.mask.num_targets,
        min_keep=config.mask.min_keep,
        allow_overlap=config.mask.allow_overlap,
    )
    our_collate = IJEPACollator(IJEPAMaskSampler(config.grid_size, config.mask))
    our_collate.start_epoch(first_step=0, batches_per_step=1)
    samples = [(torch.zeros(1), 0)] * batch_size
    equal = 0
    for index in range(batches):
        torch.manual_seed(index)
        _, context, targets = collate(samples)
        torch.manual_seed(index)
        _, context_ids, target_ids = our_collate(samples)
        equal += torch.equal(context_ids, context[0]) and torch.equal(
            target_ids, torch.stack(targets, dim=1)
        )
    return equal


def count_equal_crops(source: Path, config: IJEPAConfig, data: Path) -> tuple[int, int]:
    """Crop images with both implementations from the same random numbers.

    Args:
        source: Clone of Meta's repository.
        config: Configuration of the model.
        data: Folder with a train folder of images by class.

    Returns:
        The number of images whose pixels are the same, and the number of images.
    """
    make_transforms = import_official(source, "src.transforms").make_transforms
    folder = data / "train"
    official = ImageFolder(folder, make_transforms(crop_size=config.image_size))
    ours = cast(ImageFolder, IJEPARecipe().build_dataset(config, data))
    equal = 0
    for index in range(len(ours)):
        torch.manual_seed(index)
        expected = official[index][0]
        torch.manual_seed(index)
        equal += torch.equal(ours[index][0], expected)
    return equal, len(ours)


def largest_spread_gap(official: IJEPA) -> tuple[str, float]:
    """Compare the spread of the random starting weights, matrix by matrix.

    Args:
        official: Untrained model of Meta's code.

    Returns:
        The name of the trained matrix whose standard deviation differs most from the one in a new
        model of this package, and the relative difference.
    """
    ours = dict(IJEPA(official.config).named_parameters())
    gaps = {
        name: abs(ours[name].std().item() / weight.std().item() - 1)
        for name, weight in official.named_parameters()
        if ours[name].requires_grad and weight.ndim > 1
    }
    name = max(gaps, key=gaps.__getitem__)
    return name, gaps[name]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the comparison.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Clone of github.com/facebookresearch/ijepa")
    parser.add_argument("data", type=Path, help="Folder with a train folder of images by class")
    parser.add_argument("--model", default="vit_tiny", help="Meta's name of the encoder")
    parser.add_argument("--images", type=int, default=80, help="Images to train on")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args(argv)
    configure_logging()
    if args.images < args.batch_size:
        parser.error("--images must fill at least one batch")

    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "images"
        link_images(args.data, data, args.images)
        config = TrainingConfig(
            experiment_name="match_ijepa",
            path_to_data=data,
            working_directory=Path(folder),
            epochs=args.epochs,
            warmup_epochs=1,
            per_gpu_batch_size=args.batch_size,
            num_workers=0,
            start_lr=1e-4,
        )
        official = run_official(args.source, config, args.model, Path(folder))
        ours = run_ours(config, official)
        equal_crops, crops = count_equal_crops(args.source, official.initial.config, data)

    for name in ("loss", "learning_rate", "weight_decay"):
        pairs = [
            (getattr(mine, name), getattr(meta, name))
            for mine, meta in zip(ours.steps, official.steps, strict=True)
        ]
        gaps = [abs(mine - meta) / abs(meta) for mine, meta in pairs]
        logger.info(
            "%s over %d steps: first %.2g, median %.2g, largest %.2g (relative difference)",
            name,
            len(gaps),
            gaps[0],
            median(gaps),
            max(gaps),
        )
    for part in ("context_encoder", "predictor", "target_encoder"):
        modules = [getattr(run, part) for run in (ours.final, official.final, official.initial)]
        logger.info(
            "%s: weights end %.2g apart, as a share of how far training moved them",
            part,
            relative_distance(*modules),
        )

    model_config, count = official.initial.config, 40
    logger.info(
        "same random numbers: %d of %d batches of masks and %d of %d crops are identical",
        count_equal_masks(args.source, model_config, count, args.batch_size),
        count,
        equal_crops,
        crops,
    )
    name, gap = largest_spread_gap(official.initial)
    logger.info("starting weights: spread differs most in %s, by %.1f%%", name, 100 * gap)


if __name__ == "__main__":
    main()
