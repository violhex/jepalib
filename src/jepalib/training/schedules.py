"""Hyperparameter schedules."""

import math


def learning_rate_at(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    start_lr: float,
    peak_lr: float,
    final_lr: float,
) -> float:
    """Compute the learning rate of a linear warmup and cosine decay schedule.

    Args:
        step: Current optimizer step.
        warmup_steps: Number of linear warmup steps.
        total_steps: Number of optimizer steps in the whole schedule.
        start_lr: Learning rate at the start of warmup.
        peak_lr: Learning rate at the end of warmup.
        final_lr: Learning rate at the end of cosine decay.

    Returns:
        The learning rate at the current step.
    """
    if step < warmup_steps:
        return start_lr + (peak_lr - start_lr) * step / warmup_steps

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_lr + (peak_lr - final_lr) * cosine


def weight_decay_at(step: int, *, total_steps: int, start: float, final: float) -> float:
    """Compute the weight decay of a half-cosine schedule.

    The I-JEPA and V-JEPA papers call this schedule linear, but the weight decay stored in the
    optimizer state of Meta's released checkpoints lies on a cosine.

    Args:
        step: Current optimizer step.
        total_steps: Number of optimizer steps in the whole schedule.
        start: Weight decay at the first step.
        final: Weight decay at the last step.

    Returns:
        The weight decay at the current step.
    """
    return final + (start - final) * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
