"""Time the full I-JEPA run of the paper on this machine, without shortening anything.

It trains ViT-B/16 with the paper's settings (224 px, 2,048 images per step) on full-size photos for
some steps, then multiplies the time of a step by the 375,000 steps of 600 epochs of ImageNet-1K. It
also times the encoder alone, for the 50 epochs of the paper's linear probe.

    scripts/time_ijepa.sh

The folder may hold few images: they are repeated, so reading them again from memory is faster than
the first read of a full ImageNet would be. Decoding and training cost the same.
"""

import json
import logging
import math
import os
import time
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any, cast, override
from unittest.mock import patch

import torch
from torch.utils.data import ConcatDataset, Dataset, Subset
from torchvision.datasets import ImageFolder

from jepalib.logs import configure_logging
from jepalib.training import TrainingConfig
from jepalib.training.trainer import Trainer
from jepalib.variants.ijepa import IJEPA, IJEPAConfig, IJEPARecipe

logger = logging.getLogger("jepalib.time_ijepa")

IMAGENET_IMAGES = 1_281_167
PAPER_EPOCHS = 600
PROBE_EPOCHS = 50


@dataclass(frozen=True, slots=True, kw_only=True)
class Timing:
    """Measured speed and what it means for the full run.

    Attributes:
        device: Name of the GPU, or cpu.
        cores: Number of CPU cores that this process may use.
        batch_size: Images per optimizer step.
        steps: Number of steps that were timed.
        seconds_per_step: Median time of a step, data loading included.
        slowest_step: Longest time of a step in seconds.
        images_per_second: Training speed.
        encoder_images_per_second: Speed of the encoder without training.
        peak_memory_gb: Most GPU memory in use, or 0 on a CPU.
        training_hours: Hours of the full pretraining on this machine.
        probe_hours: Hours of encoding for the linear probe, if loading keeps up.
    """

    device: str
    cores: int
    batch_size: int
    steps: int
    seconds_per_step: float
    slowest_step: float
    images_per_second: float
    encoder_images_per_second: float
    peak_memory_gb: float
    training_hours: float
    probe_hours: float


class RepeatedRecipe(IJEPARecipe):
    """Recipe of I-JEPA on a small folder of images, repeated or cut to a given size."""

    def __init__(self, num_images: int) -> None:
        """Initialize the recipe.

        Args:
            num_images: Number of images in the dataset.
        """
        self.num_images = num_images

    @override
    def build_dataset(self, config: IJEPAConfig, root: Path) -> Dataset[Any]:
        """Build the training images.

        Args:
            config: Configuration of I-JEPA.
            root: Folder with a train folder of images by class.

        Returns:
            The images, spread evenly over the folder.
        """
        images = cast(ImageFolder, super().build_dataset(config, root))
        copies = math.ceil(self.num_images / len(images))
        total = copies * len(images)
        chosen = [index * total // self.num_images for index in range(self.num_images)]
        return Subset(ConcatDataset([images] * copies), chosen)


def time_steps(config: TrainingConfig, num_images: int) -> tuple[list[float], IJEPA]:
    """Train for one epoch and time every step but the first ones.

    Args:
        config: Configuration of the run.
        num_images: Images to train on.

    Returns:
        The seconds of each timed step, and the model.
    """
    trainer = Trainer(RepeatedRecipe(num_images), IJEPAConfig(), config)
    finished: list[float] = []

    def note_time(*_: object, **__: object) -> None:
        """Note when the step ended. Reading the loss has already waited for the GPU."""
        finished.append(time.perf_counter())

    with patch.object(trainer.accelerator, "log", note_time):
        model = cast(IJEPA, trainer.fit())
    seconds = [after - before for before, after in zip(finished, finished[1:], strict=False)]
    skipped = len(seconds) // 5
    return seconds[skipped:], model


@torch.inference_mode()
def time_encoder(model: IJEPA, batch_size: int, batches: int) -> float:
    """Time the encoder on random pixels.

    Args:
        model: Model to encode with.
        batch_size: Images per batch.
        batches: Number of timed batches.

    Returns:
        Images per second.
    """
    device = next(model.parameters()).device
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    model.eval()
    start = 0.0
    with torch.autocast(device.type, torch.bfloat16):
        for index in range(batches + 1):
            if index == 1:
                start = time.perf_counter()
            model.encode(images, num_layers=4).float().mean().item()
    return batches * batch_size / (time.perf_counter() - start)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the timing.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="Folder with a train folder of full-size photos")
    parser.add_argument("output", type=Path, help="JSON file to write")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--accumulation", type=int, default=16, help="Batches in a step")
    parser.add_argument("--num_workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args(argv)
    configure_logging()
    if args.steps < 5:
        parser.error("--steps must be at least 5")
    if args.batch_size % args.accumulation:
        parser.error("--batch_size must be a multiple of --accumulation")
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        os.environ["ACCELERATE_MIXED_PRECISION"] = "bf16"

    with TemporaryDirectory() as folder:
        config = TrainingConfig(
            experiment_name="timing",
            path_to_data=args.data,
            working_directory=Path(folder),
            epochs=1,
            per_gpu_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accumulation,
            num_workers=args.num_workers,
        )
        seconds, model = time_steps(config, args.steps * args.batch_size)

    peak = torch.cuda.max_memory_allocated() / 1e9 if on_gpu else 0.0
    encoder_speed = time_encoder(model, min(256, args.batch_size), 20 if on_gpu else 2)
    step = median(seconds)
    total_steps = IMAGENET_IMAGES // args.batch_size * PAPER_EPOCHS
    timing = Timing(
        device=torch.cuda.get_device_name() if on_gpu else "cpu",
        cores=len(os.sched_getaffinity(0)),
        batch_size=args.batch_size,
        steps=len(seconds),
        seconds_per_step=step,
        slowest_step=max(seconds),
        images_per_second=args.batch_size / step,
        encoder_images_per_second=encoder_speed,
        peak_memory_gb=peak,
        training_hours=total_steps * step / 3600,
        probe_hours=IMAGENET_IMAGES * PROBE_EPOCHS / encoder_speed / 3600,
    )
    logger.info("%s", timing)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(asdict(timing), indent=2))


if __name__ == "__main__":
    main()
