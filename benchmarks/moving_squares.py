"""Check that V-JEPA learns motion, on generated clips of one drifting square.

The label is one of eight directions. A single frame says nothing about it, so a probe can only read
it from motion. Every seed trains V-JEPA and a copy without its collapse guard, and compares both
with the untrained encoder.

Results and the latest checkpoint go to the working directory, so the same command continues after
an interruption. The checkpoint is one of two archives that are overwritten in turn, which keeps an
intact one if a write is cut off. The weights of every finished V-JEPA stay, for
inspect_vjepa.py.

    uv run accelerate launch --mixed_precision bf16 benchmarks/moving_squares.py --time_only
    uv run accelerate launch --mixed_precision bf16 benchmarks/moving_squares.py
"""

import json
import logging
import math
import shutil
import tarfile
import time
from argparse import ArgumentParser, BooleanOptionalAction
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, override

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from jepalib.evaluation import score_knn
from jepalib.logs import configure_logging
from jepalib.nn import EMATarget, TransformerConfig
from jepalib.training import EpochResult, TrainingConfig, train
from jepalib.training.checkpoints import (
    CONFIG_NAME,
    checkpoint_epoch,
    checkpoint_name,
    save_model,
)
from jepalib.variants.vjepa import VJEPA, VJEPAConfig, VJEPARecipe

logger = logging.getLogger("jepalib.moving_squares")

NUM_DIRECTIONS = 8
NUM_EPOCHS = 20
WARMUP_EPOCHS = 3
TIMED_STEPS = 100
PROBE_TRAIN_CLIPS = 2000
PROBE_TEST_CLIPS = 1000
PROBE_SEED = 1_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Preset:
    """Size and optimization of the benchmark.

    Attributes:
        model: Configuration of V-JEPA.
        steps: Number of optimizer steps.
        learning_rate: Peak learning rate.
        final_weight_decay: Weight decay at the end of the schedule.
    """

    model: VJEPAConfig
    steps: int
    learning_rate: float
    final_weight_decay: float


PRESETS = {
    "gpu": Preset(
        model=VJEPAConfig(
            image_size=128,
            encoder=TransformerConfig(embed_dim=384, depth=12, num_heads=6),
            predictor=TransformerConfig(embed_dim=384, depth=12, num_heads=6),
        ),
        steps=10_000,
        learning_rate=3e-4,
        final_weight_decay=0.4,
    ),
    "toy": Preset(
        model=VJEPAConfig(
            image_size=32,
            patch_size=4,
            num_frames=8,
            encoder=TransformerConfig(embed_dim=64, depth=3, num_heads=2),
            predictor=TransformerConfig(embed_dim=48, depth=2, num_heads=3),
            target=EMATarget(start=0.99),
        ),
        steps=400,
        learning_rate=1e-3,
        final_weight_decay=0.04,
    ),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ProbeResult:
    """What can be read from frozen features.

    Attributes:
        token_std: Standard deviation of the tokens across clips, averaged over positions.
        knn: k-NN accuracy on the direction of motion.
        linear: Linear probe accuracy on the direction of motion.
        still_linear: Linear probe accuracy on clips that repeat one frame.
    """

    token_std: float
    knn: float
    linear: float
    still_linear: float


class MovingSquares(Dataset[tuple[Tensor, int]]):
    """Generated clips of one square that drifts in one of eight directions and wraps around."""

    def __init__(
        self, config: VJEPAConfig, length: int, seed: int | None = None, still: bool = False
    ) -> None:
        """Initialize the dataset.

        Args:
            config: Configuration that sets the size of the clips.
            length: Number of clips.
            seed: Seed that makes every index return the same clip, or None for new clips each time.
            still: Whether to repeat the first frame instead of moving the square.
        """
        self.config = config
        self.length = length
        self.seed = seed
        self.still = still

    def __len__(self) -> int:
        """Count the clips.

        Returns:
            The number of clips.
        """
        return self.length

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Draw one clip.

        Args:
            index: Index of the clip.

        Returns:
            The clip with shape (C, T, H, W) and its direction.
        """
        generator = None
        if self.seed is not None:
            generator = torch.Generator().manual_seed(self.seed + index)
        size, patch_size = self.config.image_size, self.config.patch_size

        direction = int(torch.randint(NUM_DIRECTIONS, (1,), generator=generator))
        start_y, start_x, side, shade = torch.rand(4, generator=generator).tolist()
        angle = 2 * math.pi * direction / NUM_DIRECTIONS
        travelled = 0.5 * patch_size * torch.arange(self.config.num_frames)
        half_side = 0.5 * patch_size * (1.25 + 1.25 * side)

        rows = self._covered(size * start_y + math.sin(angle) * travelled, half_side)
        columns = self._covered(size * start_x + math.cos(angle) * travelled, half_side)
        frames = (0.5 + 0.5 * shade) * (rows[:, :, None] & columns[:, None, :])
        frames = frames + 0.05 * torch.randn(frames.shape, generator=generator)
        if self.still:
            frames = frames[:1].expand_as(frames)
        return frames.expand(self.config.in_channels, -1, -1, -1).contiguous(), direction

    def _covered(self, centers: Tensor, half_side: float) -> Tensor:
        """Find the pixels that the square covers along one axis.

        Args:
            centers: Center of the square in every frame with shape (T,).
            half_side: Half the side of the square in pixels.

        Returns:
            A boolean mask with shape (T, image_size).
        """
        size = self.config.image_size
        distance = (torch.arange(size) - centers[:, None] + size / 2) % size - size / 2
        return distance.abs() < half_side


class UnguardedVJEPA(VJEPA):
    """V-JEPA that chases its own encoder and lets gradients through, so it can collapse."""

    @override
    def encode_targets(self, clips: Tensor) -> Tensor:
        """Encode complete clips with the encoder that is being trained.

        Args:
            clips: Clips with shape (B, C, T, H, W).

        Returns:
            Target representations of every token with shape (B, N, D).
        """
        return self.context_encoder(clips)

    @override
    def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete clips with the encoder that is being trained.

        Args:
            images: Clips with shape (B, C, T, H, W).
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Token representations with shape (B, N, num_layers * D).
        """
        return self.context_encoder(images, num_layers=num_layers)


class MovingSquaresRecipe(VJEPARecipe):
    """Recipe of V-JEPA on generated clips."""

    def __init__(self, clips_per_epoch: int, guarded: bool = True) -> None:
        """Initialize the recipe.

        Args:
            clips_per_epoch: Number of new clips in every epoch.
            guarded: Whether a moving average encoder supplies the targets.
        """
        self.clips_per_epoch = clips_per_epoch
        self.guarded = guarded

    @override
    def build_model(self, config: VJEPAConfig) -> VJEPA:
        """Build a randomly initialized model.

        Args:
            config: Configuration of V-JEPA.

        Returns:
            The model, with or without its collapse guard.
        """
        return VJEPA(config) if self.guarded else UnguardedVJEPA(config)

    @override
    def build_dataset(self, config: VJEPAConfig, root: Path) -> Dataset[Any]:
        """Build the training clips.

        Args:
            config: Configuration of V-JEPA.
            root: Unused, because the clips are generated.

        Returns:
            The dataset.
        """
        return MovingSquares(config, self.clips_per_epoch)


@torch.no_grad()
def encode_clips(model: VJEPA, clips: MovingSquares, workers: int) -> tuple[Tensor, Tensor, float]:
    """Encode a dataset.

    Args:
        model: Model to evaluate.
        clips: Clips to encode.
        workers: Number of data loading processes.

    Returns:
        Mean tokens with shape (N, D), directions with shape (N,), and the standard deviation of the
        tokens across clips.
    """
    device = next(model.parameters()).device
    model.eval()
    features: list[Tensor] = []
    labels: list[Tensor] = []
    total = torch.zeros((), dtype=torch.float64, device=device)
    total_square = torch.zeros((), dtype=torch.float64, device=device)

    for batch, directions in DataLoader(clips, batch_size=50, num_workers=workers):
        tokens = model.encode(batch.to(device)).double()
        total = total + tokens.sum(0)
        total_square = total_square + tokens.square().sum(0)
        features.append(tokens.mean(1).float().cpu())
        labels.append(directions)

    variance = (total_square - total.square() / len(clips)) / (len(clips) - 1)
    return torch.cat(features), torch.cat(labels), variance.clamp(min=0).sqrt().mean().item()


def linear_accuracy(features: Tensor, labels: Tensor) -> float:
    """Fit a ridge regression to the directions and score it on held-out clips.

    Args:
        features: Standardized features with shape (N, D), training clips first.
        labels: Directions with shape (N,).

    Returns:
        The accuracy on the clips after the first PROBE_TRAIN_CLIPS.
    """
    inputs = torch.cat([features, torch.ones(len(features), 1)], dim=1)
    train_inputs, test_inputs = inputs[:PROBE_TRAIN_CLIPS], inputs[PROBE_TRAIN_CLIPS:]
    one_hot = F.one_hot(labels[:PROBE_TRAIN_CLIPS], NUM_DIRECTIONS).float()
    penalty = 10.0 * torch.eye(inputs.shape[1])
    weights = torch.linalg.solve(train_inputs.T @ train_inputs + penalty, train_inputs.T @ one_hot)
    predictions = (test_inputs @ weights).argmax(1)
    return (predictions == labels[PROBE_TRAIN_CLIPS:]).float().mean().item()


def probe(model: VJEPA, workers: int) -> ProbeResult:
    """Measure what the frozen features say about the direction of motion.

    Args:
        model: Model to evaluate.
        workers: Number of data loading processes.

    Returns:
        The measurements.
    """
    length = PROBE_TRAIN_CLIPS + PROBE_TEST_CLIPS
    results = []
    for still in (False, True):
        clips = MovingSquares(model.config, length, seed=PROBE_SEED, still=still)
        features, labels, token_std = encode_clips(model, clips, workers)
        train_features = features[:PROBE_TRAIN_CLIPS]
        features = (features - train_features.mean(0)) / (train_features.std(0) + 1e-6)
        results.append((features, labels, token_std, linear_accuracy(features, labels)))

    (features, labels, token_std, linear), (_, _, _, still_linear) = results
    knn = score_knn(
        features[:PROBE_TRAIN_CLIPS],
        labels[:PROBE_TRAIN_CLIPS],
        features[PROBE_TRAIN_CLIPS:],
        labels[PROBE_TRAIN_CLIPS:],
    )
    return ProbeResult(token_std=token_std, knn=knn.top1, linear=linear, still_linear=still_linear)


def judge(results: dict[str, dict[str, ProbeResult]]) -> dict[str, bool]:
    """Compare the results with the thresholds that the spec fixed before any GPU run.

    Args:
        results: Measurements by seed, then by model: untrained, vjepa, and unguarded.

    Returns:
        Whether each expectation holds on every seed.
    """
    seeds = results.values()
    chance = 1 / NUM_DIRECTIONS
    return {
        "V-JEPA keeps over 20% of the untrained token SD": all(
            seed["vjepa"].token_std > 0.2 * seed["untrained"].token_std for seed in seeds
        ),
        "V-JEPA gains at least 20 points on the linear probe": all(
            seed["vjepa"].linear >= seed["untrained"].linear + 0.2 for seed in seeds
        ),
        "no guard keeps under 10% of the untrained token SD": all(
            seed["unguarded"].token_std < 0.1 * seed["untrained"].token_std for seed in seeds
        ),
        "no guard gains nothing on the linear probe": all(
            seed["unguarded"].linear <= seed["untrained"].linear for seed in seeds
        ),
        "still clips stay within 5 points of chance": all(
            abs(result.still_linear - chance) < 0.05
            for seed in seeds
            for name, result in seed.items()
            if name != "untrained"
        ),
    }


def time_training(preset: Preset, config: TrainingConfig, num_runs: int) -> None:
    """Measure the speed and memory of training.

    Args:
        preset: Size and optimization of the benchmark.
        config: Configuration of the run.
        num_runs: Number of runs in the whole benchmark.
    """
    finished: list[float] = []

    def record_time(result: EpochResult) -> None:
        """Note when an epoch ended."""
        finished.append(time.perf_counter())

    recipe = MovingSquaresRecipe(TIMED_STEPS * config.per_gpu_batch_size)
    timed = replace(config, experiment_name="timing", epochs=2, warmup_epochs=0)
    train(recipe, preset.model, timed, record_time)

    seconds = (finished[1] - finished[0]) / TIMED_STEPS
    logger.info(
        "%.3f s per step, about %.1f h for %d runs of %d steps",
        seconds,
        seconds * preset.steps * num_runs / 3600,
        num_runs,
        preset.steps,
    )
    if torch.cuda.is_available():
        logger.info("peak GPU memory %.1f GiB", torch.cuda.max_memory_allocated() / 2**30)


def archive_path(folder: Path, epoch: int) -> Path:
    """Choose the archive for an epoch, alternating between two files.

    Args:
        folder: Folder that holds the archives.
        epoch: Index of the finished epoch.

    Returns:
        The path of the archive.
    """
    return folder / f"latest_{epoch % 2}.tar"


def archive_checkpoint(folder: Path, config: TrainingConfig, epoch: int) -> None:
    """Pack the newest checkpoint of a run and drop the unpacked copy of the one before.

    The configuration goes last, so an archive without it is known to be incomplete.

    Args:
        folder: Folder that holds the archives.
        config: Configuration of the run.
        epoch: Index of the finished epoch.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path(folder, epoch), "w") as archive:
        for name in (checkpoint_name(epoch), CONFIG_NAME):
            archive.add(config.run_dir / name, arcname=f"{config.experiment_name}/{name}")

    previous = config.run_dir / checkpoint_name(epoch - 1)
    if previous.is_dir():
        shutil.rmtree(previous)


def restore_checkpoint(folder: Path, config: TrainingConfig) -> str | None:
    """Unpack the newest intact checkpoint of a run.

    Args:
        folder: Folder that holds the archives.
        config: Configuration of the run.

    Returns:
        The name of the checkpoint, or None if there is none for this run.
    """
    found: dict[int, Path] = {}
    for path in (archive_path(folder, 0), archive_path(folder, 1)):
        try:
            with tarfile.open(path) as archive:
                names = archive.getnames()
        except FileNotFoundError, tarfile.ReadError:
            continue
        if names and names[-1] == f"{config.experiment_name}/{CONFIG_NAME}":
            found[checkpoint_epoch(names[0])] = path

    if not found:
        return None
    epoch = max(found)
    with tarfile.open(found[epoch]) as archive:
        archive.extractall(config.working_directory, filter="data")
    return checkpoint_name(epoch)


def train_resumable(
    folder: Path, recipe: MovingSquaresRecipe, model_config: VJEPAConfig, config: TrainingConfig
) -> VJEPA:
    """Train one model, continuing from its archived checkpoint if there is one.

    Args:
        folder: Folder that holds the archives.
        recipe: Recipe of the run.
        model_config: Configuration of V-JEPA.
        config: Configuration of the run.

    Returns:
        The trained model.
    """

    def archive(result: EpochResult) -> None:
        """Archive the checkpoint of the epoch that ended."""
        archive_checkpoint(folder, config, result.epoch)

    resumed = replace(config, resume_from_checkpoint=restore_checkpoint(folder, config))
    model = train(recipe, model_config, resumed, archive)
    assert isinstance(model, VJEPA)
    return model


def export_model(model: VJEPA, variant: str, weights_dir: Path) -> None:
    """Save a trained model, unless a complete copy is there already.

    An interrupted export leaves the configuration or the weights without the other one. The model
    was just rebuilt from its archive, so such leftovers are replaced.

    Args:
        model: Trained model.
        variant: Name of the variant.
        weights_dir: Folder for the configuration and the weights.
    """
    name = checkpoint_name(NUM_EPOCHS - 1)
    has_config = (weights_dir / CONFIG_NAME).exists()
    if has_config and (weights_dir / name).exists():
        return
    if not has_config:
        shutil.rmtree(weights_dir / name, ignore_errors=True)
    save_model(model, variant, model.config, weights_dir, name)


def load_results(path: Path) -> dict[str, dict[str, ProbeResult]]:
    """Read the measurements of earlier runs.

    Args:
        path: File written by save_results.

    Returns:
        Measurements by seed, then by model, or nothing if the file does not exist.
    """
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    return {
        seed: {name: ProbeResult(**values) for name, values in models.items()}
        for seed, models in record.items()
    }


def save_results(path: Path, results: dict[str, dict[str, ProbeResult]]) -> None:
    """Write the measurements.

    Args:
        path: File to write.
        results: Measurements by seed, then by model.
    """
    record = {
        seed: {name: asdict(result) for name, result in models.items()}
        for seed, models in results.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the benchmark, or continue it if it was interrupted.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="gpu")
    parser.add_argument("--steps", type=int, help="Optimizer steps, set by the preset by default")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--working_directory", type=Path, default=Path("work_dir"))
    parser.add_argument(
        "--time_only", action=BooleanOptionalAction, default=False, help="Only measure the speed"
    )
    args = parser.parse_args(argv)
    configure_logging()

    preset = PRESETS[args.preset]
    if args.steps is not None:
        preset = replace(preset, steps=args.steps)
    if preset.steps < NUM_EPOCHS:
        parser.error(f"--steps must be at least {NUM_EPOCHS}")

    folder = args.working_directory / f"moving_squares_{args.preset}_{preset.steps}"
    with TemporaryDirectory() as scratch:
        config = TrainingConfig(
            experiment_name="run",
            path_to_data=folder,
            working_directory=Path(scratch),
            epochs=NUM_EPOCHS,
            warmup_epochs=WARMUP_EPOCHS,
            per_gpu_batch_size=args.batch_size,
            learning_rate=preset.learning_rate,
            final_weight_decay=preset.final_weight_decay,
            max_grad_norm=10.0,
            schedule_scale=1.25,
            save_checkpoint_interval=1,
            num_workers=args.num_workers,
            seed=0,
        )
        if args.time_only:
            time_training(preset, config, num_runs=2 * args.seeds)
            return

        clips_per_epoch = preset.steps // NUM_EPOCHS * args.batch_size
        path = folder / "results.json"
        results = load_results(path)
        for seed in range(args.seeds):
            models = results.setdefault(str(seed), {})
            if "untrained" not in models:
                torch.manual_seed(seed)
                untrained = VJEPA(preset.model).to("cuda" if torch.cuda.is_available() else "cpu")
                models["untrained"] = probe(untrained, args.num_workers)
                save_results(path, results)

            for name, guarded in (("vjepa", True), ("unguarded", False)):
                if name in models:
                    continue
                run_config = replace(config, experiment_name=f"{name}_{seed}", seed=seed)
                recipe = MovingSquaresRecipe(clips_per_epoch, guarded)
                model = train_resumable(folder, recipe, preset.model, run_config)
                weights_dir = folder / f"{name}_{seed}"
                if guarded:
                    export_model(model, recipe.name, weights_dir)
                models[name] = probe(model, args.num_workers)
                save_results(path, results)

            for name, result in models.items():
                logger.info("seed %d %s: %s", seed, name, result)

        for expectation, holds in judge(results).items():
            logger.info("%s: %s", "yes" if holds else "NO", expectation)


if __name__ == "__main__":
    main()
