"""Ask trained V-JEPA models what they know about generated clips of one drifting square.

The square is described by a few numbers, so every answer can be checked against the truth:

- Which of those numbers can be read from the features, and after which block?
- Can a clip be found again among many others when only the pixel noise differs?
- Is the model more surprised when the square jumps or turns around?

Every score comes with the same score for an untrained copy, which is the one to beat.

    uv run python benchmarks/inspect_vjepa.py work_dir/moving_squares_*/vjepa_*/checkpoint_19
"""

import json
import logging
import math
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from jepalib.evaluation import score_retrieval, score_states, score_surprise, swap_endings
from jepalib.logs import configure_logging
from jepalib.nn import normalize_targets
from jepalib.training import load_model
from jepalib.variants.vjepa import VJEPA, VJEPAConfig

logger = logging.getLogger("jepalib.inspect_vjepa")

NUM_DIRECTIONS = 8
TRAIN_CLIPS = 2000
VAL_CLIPS = 1000
SURPRISE_SETS = 1000
BATCH_SIZE = 50
SEED = 2_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Scenes:
    """What happens in a batch of clips.

    Attributes:
        center: Row and column of the square in the middle of the clip, as fractions of the frame,
            with shape (B, 2).
        direction: Direction of motion in eighths of a turn with shape (B,).
        side: Size of the square between 0 and 1 with shape (B,).
        brightness: Brightness of the square with shape (B,).
    """

    center: Tensor
    direction: Tensor
    side: Tensor
    brightness: Tensor

    @property
    def velocity(self) -> Tensor:
        """Unit vector of the motion along rows and columns with shape (B, 2)."""
        angle = 2 * math.pi * self.direction / NUM_DIRECTIONS
        return torch.stack([angle.sin(), angle.cos()], dim=1)

    def states(self) -> dict[str, Tensor]:
        """List the quantities to read from the features.

        Returns:
            Quantities by name, each with shape (B, K). The square leaves on one side and returns on
            the other, so its position is an angle.
        """
        angle = 2 * math.pi * self.center
        return {
            "position": torch.cat([angle.sin(), angle.cos()], dim=1),
            "direction": self.velocity,
            "size": self.side[:, None],
            "brightness": self.brightness[:, None],
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class Inspection:
    """Answers of one model.

    Attributes:
        states: R squared of every quantity after every block, by name.
        still_direction: R squared of the direction after the last block, on clips that repeat one
            frame. Anything above 0 would mean that the test leaks the answer.
        retrieval_bits: Bits recovered when searching for the same scene.
        retrieval_max_bits: Bits of a perfect search.
        surprise: Fraction of sets in which the impossible clips surprise more, by event.
        relative_surprise: Extra surprise at the impossible clips as a fraction, by event.
        copying: The same fraction as in surprise for a stand-in that predicts no change at all,
            by event.
    """

    states: dict[str, list[float]]
    still_direction: float
    retrieval_bits: float
    retrieval_max_bits: float
    surprise: dict[str, float]
    relative_surprise: dict[str, float]
    copying: dict[str, float]


def sample_scenes(count: int, generator: torch.Generator) -> Scenes:
    """Draw scenes from the distribution of the training clips.

    Args:
        count: Number of scenes.
        generator: Source of randomness.

    Returns:
        The scenes.
    """
    return Scenes(
        center=torch.rand(count, 2, generator=generator),
        direction=torch.randint(NUM_DIRECTIONS, (count,), generator=generator),
        side=torch.rand(count, generator=generator),
        brightness=0.5 + 0.5 * torch.rand(count, generator=generator),
    )


def alternative_scenes(scenes: Scenes) -> dict[str, Scenes]:
    """Change one thing about every scene.

    Swapping the endings of a scene and its alternative makes that change happen halfway. Both must
    be scenes that training could have shown, or the model is surprised by the possible clips too.
    That rules out a square that disappears, because its alternative is an empty clip.

    Args:
        scenes: Scenes to change.

    Returns:
        Changed scenes by event. Recoloring breaks no law of motion, so it shows how much of the
        surprise is only about a change in the pixels.
    """
    return {
        "jump": replace(scenes, center=(scenes.center + 0.5) % 1),
        "turn": replace(scenes, direction=(scenes.direction + NUM_DIRECTIONS // 2)),
        "recolor": replace(scenes, brightness=0.5 + (scenes.brightness - 0.25) % 0.5),
    }


def render(scenes: Scenes, config: VJEPAConfig, noise: Tensor) -> Tensor:
    """Draw clips the way moving_squares.py does.

    Args:
        scenes: What happens in the clips.
        config: Configuration that sets the size of the clips.
        noise: Pixel noise with shape (B, T, H, W).

    Returns:
        Clips with shape (B, C, T, H, W).
    """
    size, patch_size = config.image_size, config.patch_size
    travelled = 0.5 * patch_size * (torch.arange(config.num_frames) - config.num_frames // 2)
    centers = size * scenes.center[:, None] + scenes.velocity[:, None] * travelled[:, None]
    half_side = 0.5 * patch_size * (1.25 + 1.25 * scenes.side)

    distance = (torch.arange(size) - centers[..., None] + size / 2) % size - size / 2
    covered = distance.abs() < half_side[:, None, None, None]
    square = covered[:, :, 0, :, None] & covered[:, :, 1, None, :]
    frames = scenes.brightness[:, None, None, None] * square + noise
    return frames[:, None].expand(-1, config.in_channels, -1, -1, -1).contiguous()


def draw_noise(count: int, config: VJEPAConfig, generator: torch.Generator) -> Tensor:
    """Draw the pixel noise of a batch of clips.

    Args:
        count: Number of clips.
        config: Configuration that sets the size of the clips.
        generator: Source of randomness.

    Returns:
        Noise with shape (B, T, H, W).
    """
    shape = (count, config.num_frames, config.image_size, config.image_size)
    return 0.05 * torch.randn(shape, generator=generator)


@torch.no_grad()
def encode_layers(model: VJEPA, clips: Tensor) -> Tensor:
    """Average the tokens of clips after every block of the encoder.

    Args:
        model: Model to inspect.
        clips: Clips with shape (B, C, T, H, W).

    Returns:
        Features with shape (B, blocks, D), on the CPU.
    """
    depth = model.config.encoder.depth
    tokens = model.encode(clips.to(next(model.parameters()).device), num_layers=depth)
    return tokens.float().mean(1).unflatten(1, (depth, -1)).cpu()


@torch.no_grad()
def copying_error(model: VJEPA, clips: Tensor, num_context_steps: int) -> Tensor:
    """Measure the surprise of a stand-in that repeats the last step it saw.

    Args:
        model: Model whose target encoder supplies the representations.
        clips: Clips with shape (B, C, T, H, W).
        num_context_steps: Number of time steps to show.

    Returns:
        Mean absolute error with shape (B,).
    """
    steps = normalize_targets(model.encode_targets(clips)).unflatten(
        1, (model.config.num_steps, -1)
    )
    last, future = steps[:, num_context_steps - 1, None], steps[:, num_context_steps:]
    return (future - last).abs().flatten(1).mean(1)


def inspect_features(model: VJEPA) -> tuple[dict[str, list[float]], float, float, float]:
    """Probe the features for the scene and search for the same scene.

    Args:
        model: Model to inspect.

    Returns:
        R squared by quantity and block, R squared of the direction in still clips, the recovered
        bits, and the largest possible number of bits.
    """
    generator = torch.Generator().manual_seed(SEED)
    scenes = sample_scenes(TRAIN_CLIPS + VAL_CLIPS, generator)
    moving, still, again = [], [], []
    for start in range(0, TRAIN_CLIPS + VAL_CLIPS, BATCH_SIZE):
        batch = Scenes(
            center=scenes.center[start : start + BATCH_SIZE],
            direction=scenes.direction[start : start + BATCH_SIZE],
            side=scenes.side[start : start + BATCH_SIZE],
            brightness=scenes.brightness[start : start + BATCH_SIZE],
        )
        clips = render(batch, model.config, draw_noise(BATCH_SIZE, model.config, generator))
        middle = clips[:, :, model.config.num_frames // 2, None]
        moving.append(encode_layers(model, clips))
        still.append(encode_layers(model, middle.expand_as(clips))[:, -1])
        if start >= TRAIN_CLIPS:
            other_noise = draw_noise(BATCH_SIZE, model.config, generator)
            again.append(encode_layers(model, render(batch, model.config, other_noise))[:, -1])

    states = scenes.states()
    train_states = {name: values[:TRAIN_CLIPS] for name, values in states.items()}
    val_states = {name: values[TRAIN_CLIPS:] for name, values in states.items()}
    features = torch.cat(moving)
    by_block = [
        score_states(block[:TRAIN_CLIPS], train_states, block[TRAIN_CLIPS:], val_states)
        for block in features.unbind(1)
    ]

    still_features = torch.cat(still)
    still_scores = score_states(
        still_features[:TRAIN_CLIPS],
        {"direction": train_states["direction"]},
        still_features[TRAIN_CLIPS:],
        {"direction": val_states["direction"]},
    )
    retrieval = score_retrieval(features[TRAIN_CLIPS:, -1], torch.cat(again))
    return (
        {name: [scores[name] for scores in by_block] for name in states},
        still_scores["direction"],
        retrieval.bits,
        retrieval.max_bits,
    )


def inspect_surprise(model: VJEPA) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Compare the surprise at possible and impossible clips.

    Args:
        model: Model to inspect.

    Returns:
        Accuracy, relative surprise, and the accuracy of copying, all by event.
    """
    config = model.config
    device = next(model.parameters()).device
    context_steps = config.num_steps // 2
    context_frames = context_steps * config.tubelet_size
    generator = torch.Generator().manual_seed(SEED + 1)

    errors: dict[str, list[Tensor]] = {}
    for _ in range(0, SURPRISE_SETS, BATCH_SIZE):
        scenes = sample_scenes(BATCH_SIZE, generator)
        noise = draw_noise(BATCH_SIZE, config, generator)
        first = render(scenes, config, noise)
        for event, others in alternative_scenes(scenes).items():
            second = render(others, config, noise)
            clips = torch.stack([first, second, *swap_endings(first, second, context_frames)], 1)
            flat = clips.flatten(0, 1).to(device)
            surprise = model.surprise(flat, context_steps).mean(1)
            copying = copying_error(model, flat, context_steps)
            errors.setdefault(event, []).append(
                torch.stack([surprise, copying]).unflatten(1, (-1, 4)).cpu()
            )

    accuracy, relative, copied = {}, {}, {}
    for event, batches in errors.items():
        surprise, copying = torch.cat(batches, dim=1)
        result = score_surprise(surprise[:, :2], surprise[:, 2:])
        accuracy[event] = result.accuracy
        relative[event] = result.relative_surprise
        copied[event] = score_surprise(copying[:, :2], copying[:, 2:]).accuracy
    return accuracy, relative, copied


def inspect(model: VJEPA) -> Inspection:
    """Ask a model every question.

    Args:
        model: Model to inspect.

    Returns:
        The answers.
    """
    model.eval()
    states, still_direction, bits, max_bits = inspect_features(model)
    surprise, relative_surprise, copying = inspect_surprise(model)
    return Inspection(
        states=states,
        still_direction=still_direction,
        retrieval_bits=bits,
        retrieval_max_bits=max_bits,
        surprise=surprise,
        relative_surprise=relative_surprise,
        copying=copying,
    )


def describe(name: str, result: Inspection) -> str:
    """Write the answers of one model as text.

    Args:
        name: Name of the model.
        result: Answers of the model.

    Returns:
        Several lines of text.
    """
    lines = [name]
    for quantity, scores in result.states.items():
        blocks = " ".join(f"{score:6.2f}" for score in scores)
        lines.append(f"  R2 of {quantity:<10} by block: {blocks}")
    lines.append(f"  R2 of direction in still clips: {result.still_direction:.2f}")
    lines.append(
        f"  same scene: {result.retrieval_bits:.1f} of {result.retrieval_max_bits:.1f} bits"
    )
    for event, accuracy in result.surprise.items():
        lines.append(
            f"  surprised by {event:<8} {accuracy:4.0%} of the time "
            f"({result.relative_surprise[event]:+.1%} error, copying {result.copying[event]:.0%})"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Inspect checkpoints and an untrained copy of each.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__.partition("\n")[0] if __doc__ else None)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="Checkpoints of V-JEPA")
    parser.add_argument("--output", type=Path, help="JSON file to write the answers to")
    args = parser.parse_args(argv)
    configure_logging()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: dict[str, Inspection] = {}
    for index, checkpoint in enumerate(args.checkpoints):
        model = load_model(checkpoint)
        if not isinstance(model, VJEPA):
            parser.error(f"{checkpoint} is not a V-JEPA")
        torch.manual_seed(index)
        untrained = VJEPA(model.config)
        for name, candidate in (
            (f"untrained copy of {checkpoint}", untrained),
            (str(checkpoint), model),
        ):
            results[name] = inspect(candidate.to(device))
            logger.info("%s", describe(name, results[name]))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        record = {name: asdict(result) for name, result in results.items()}
        args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
