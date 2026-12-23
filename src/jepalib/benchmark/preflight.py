"""Quick checks of a variant before hours of training.

A broken JEPA rarely crashes. It trains, the loss falls, and only the final scores are bad. These
checks look for the mistakes that show within a few steps.
"""

import copy
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode

from jepalib.base import JEPAModel

MIN_STEPS = 2
COST_IMAGES = 4096


class PreflightError(RuntimeError):
    """Raised when a variant cannot be learning as intended."""


def run_preflight(
    model: JEPAModel,
    batches: Iterable[Any],
    batch_size: int,
    image_size: int,
    steps: int | None = None,
) -> float:
    """Train a copy of a model for a few steps and check that every part takes part.

    Args:
        model: Model to check. It is not changed.
        batches: Training batches on the device of the model, one per step.
        batch_size: Number of images in each batch.
        image_size: Height and width of the encoder input in pixels.
        steps: Number of batches, or None to load them all and count them.

    Returns:
        Floating point operations of the forward and backward pass per image.

    Raises:
        PreflightError: If the encoder ignores part of the image, the loss is not finite, a
            parameter gets no gradient, or training does not change the evaluated encoder.
    """
    if steps is None:
        batches = list(batches)
        steps = len(batches)
    model = copy.deepcopy(model)
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(2, 3, image_size, image_size, generator=generator).to(device)
    before = _encode(model, images)
    check_attention(model, images)

    parameters = [param for param in model.trainable_parameters() if param.requires_grad]
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    reached = [False] * len(parameters)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    model.train()
    flops = 0
    for step, batch in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        with FlopCounterMode(display=False) as counter:
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(batch)
            loss.backward()
        flops += counter.get_total_flops()
        if not loss.isfinite():
            raise PreflightError(f"the loss is {loss.item()} at step {step}")
        for index, parameter in enumerate(parameters):
            if parameter.grad is not None and parameter.grad.count_nonzero() > 0:
                reached[index] = True
        optimizer.step()
        model.on_step_end(step, steps)

    idle = [
        names.get(id(parameter), "unnamed")
        for parameter, was_reached in zip(parameters, reached, strict=True)
        if not was_reached
    ]
    if idle:
        raise PreflightError(
            f"{len(idle)} of {len(parameters)} trainable parameters get no gradient, "
            f"such as {idle[0]}"
        )
    if torch.equal(before, _encode(model, images)):
        raise PreflightError("training does not change the encoder that is evaluated")

    return flops / (batch_size * steps)


def check_attention(model: JEPAModel, images: Tensor) -> None:
    """Check that changing one corner of an image reaches the tokens of all other patches.

    Args:
        model: Model to check.
        images: Images with shape (B, C, H, W).

    Raises:
        PreflightError: If tokens far from the change stay the same.
    """
    changed = images.clone()
    changed[..., :4, :4] += 1.0
    tokens, changed_tokens = (
        _evaluate(model, model.encode_tokens, batch) for batch in (images, changed)
    )
    difference = (tokens - changed_tokens).abs().amax((0, 2))
    if (difference == 0).any():
        raise PreflightError(
            f"{int((difference == 0).sum())} of {len(difference)} tokens ignore the rest of the "
            "image, so the attention blocks have no effect"
        )


def _encode(model: JEPAModel, images: Tensor) -> Tensor:
    """Encode images the way an evaluation does.

    Args:
        model: Model to use.
        images: Images with shape (B, C, H, W).

    Returns:
        Tokens with shape (B, N, D).
    """
    return _evaluate(model, model.encode, images)


@torch.no_grad()
def _evaluate(model: JEPAModel, encode: Callable[[Tensor], Tensor], images: Tensor) -> Tensor:
    """Encode images in evaluation mode and return to the earlier mode.

    Args:
        model: Model to use.
        encode: Method of the model that encodes images.
        images: Images with shape (B, C, H, W).

    Returns:
        Tokens with shape (B, N, D).
    """
    was_training = model.training
    model.eval()
    tokens = encode(images)
    model.train(was_training)
    return tokens
