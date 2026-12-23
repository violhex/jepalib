"""Building blocks shared by JEPA variants."""

from jepalib.nn.embedding import PatchEmbed, TubeletEmbed, sincos_1d, sincos_2d, sincos_3d
from jepalib.nn.predictor import Predictor
from jepalib.nn.sigreg import SIGReg
from jepalib.nn.targets import EMATarget, normalize_targets
from jepalib.nn.tokens import gather_tokens
from jepalib.nn.transformer import (
    MLP,
    DropPath,
    SelfAttention,
    TransformerBlock,
    TransformerConfig,
    build_blocks,
    init_weights,
    rescale_residuals,
)
from jepalib.nn.video_transformer import VideoTransformer
from jepalib.nn.vision_transformer import ClassTokenTransformer, VisionTransformer

__all__ = [
    "MLP",
    "ClassTokenTransformer",
    "DropPath",
    "EMATarget",
    "PatchEmbed",
    "Predictor",
    "SIGReg",
    "SelfAttention",
    "TransformerBlock",
    "TransformerConfig",
    "TubeletEmbed",
    "VideoTransformer",
    "VisionTransformer",
    "build_blocks",
    "gather_tokens",
    "init_weights",
    "normalize_targets",
    "rescale_residuals",
    "sincos_1d",
    "sincos_2d",
    "sincos_3d",
]
