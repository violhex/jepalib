"""Reader for the checkpoints that Meta released with I-JEPA.

The weights are licensed for non-commercial use (CC BY-NC 4.0) and are not part of this package.
Download links: https://github.com/facebookresearch/ijepa#pretrained-models
"""

import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from jepalib.nn import TransformerConfig
from jepalib.variants.ijepa.config import IJEPAConfig
from jepalib.variants.ijepa.model import IJEPA

NUM_HEADS = {192: 3, 384: 6, 768: 12, 1024: 16, 1280: 16, 1408: 16}

PREDICTOR_NAMES = {
    "predictor_embed": "input_proj",
    "predictor_pos_embed": "pos_embed",
    "predictor_blocks": "blocks",
    "predictor_norm": "norm",
    "predictor_proj": "output_proj",
}


def load_official_checkpoint(path: str | Path) -> IJEPA:
    """Load an official I-JEPA checkpoint, with both encoders and the predictor.

    Args:
        path: Downloaded file, such as IN1K-vit.h.14-300e.pth.tar.

    Returns:
        The model in evaluation mode, on the CPU.

    Raises:
        ValueError: If the file is not an official I-JEPA checkpoint, or has an unknown size.
    """
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    missing = {"encoder", "target_encoder", "predictor"} - set(checkpoint)
    if missing:
        raise ValueError(f"{path} is not an official I-JEPA checkpoint, it lacks {sorted(missing)}")

    encoder = _strip_wrapper(checkpoint["encoder"])
    target_encoder = _strip_wrapper(checkpoint["target_encoder"])
    predictor = {
        _rename_predictor_key(name): value
        for name, value in _strip_wrapper(checkpoint["predictor"]).items()
    }

    with torch.device("meta"):
        model = IJEPA(infer_config(encoder, predictor))
    model.context_encoder.load_state_dict(encoder, assign=True)
    model.target_encoder.load_state_dict(target_encoder, assign=True)
    model.predictor.load_state_dict(predictor, assign=True)
    return model.eval()


def infer_config(encoder: Mapping[str, Tensor], predictor: Mapping[str, Tensor]) -> IJEPAConfig:
    """Read the architecture from the shapes of the weights.

    The number of attention heads leaves no trace in the shapes. It is looked up by the width of the
    encoder, and the predictor has as many as the encoder.

    Args:
        encoder: Weights of the context encoder.
        predictor: Weights of the predictor, with the names of this package.

    Returns:
        The configuration.

    Raises:
        ValueError: If the encoder has an unknown width.
    """
    embed_dim, in_channels, patch_size, _ = encoder["patch_embed.proj.weight"].shape
    if embed_dim not in NUM_HEADS:
        raise ValueError(f"unknown encoder width {embed_dim}, expected one of {list(NUM_HEADS)}")

    grid_size = math.isqrt(encoder["pos_embed"].shape[1])
    return IJEPAConfig(
        image_size=grid_size * patch_size,
        patch_size=patch_size,
        in_channels=in_channels,
        encoder=_infer_transformer(encoder, NUM_HEADS[embed_dim]),
        predictor=_infer_transformer(predictor, NUM_HEADS[embed_dim]),
    )


def _infer_transformer(weights: Mapping[str, Tensor], num_heads: int) -> TransformerConfig:
    """Read the size of a Transformer from the shapes of its weights.

    Args:
        weights: Weights of the Transformer.
        num_heads: Number of attention heads.

    Returns:
        The configuration of the Transformer.
    """
    hidden_dim, embed_dim = weights["blocks.0.mlp.fc1.weight"].shape
    return TransformerConfig(
        embed_dim=embed_dim,
        depth=len({name.split(".")[1] for name in weights if name.startswith("blocks.")}),
        num_heads=num_heads,
        mlp_ratio=hidden_dim / embed_dim,
    )


def _strip_wrapper(weights: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Remove the prefix that distributed training adds to every name.

    Args:
        weights: Weights by name.

    Returns:
        The same weights by their original names.
    """
    return {name.removeprefix("module."): value for name, value in weights.items()}


def _rename_predictor_key(name: str) -> str:
    """Translate the name of a predictor weight.

    Args:
        name: Name in the official checkpoint.

    Returns:
        Name in this package.
    """
    head, separator, tail = name.partition(".")
    return PREDICTOR_NAMES.get(head, head) + separator + tail
