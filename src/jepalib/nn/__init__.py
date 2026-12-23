"""Building blocks shared by JEPA variants."""

from jepalib.nn.embedding import PatchEmbed, TubeletEmbed, sincos_1d, sincos_2d, sincos_3d
from jepalib.nn.predictor import Predictor
from jepalib.nn.sigreg import SIGReg
from jepalib.nn.targets import EMATarget
from jepalib.nn.tokens import gather_tokens
from jepalib.nn.transformer import (
    MLP,
    SelfAttention,
    TransformerBlock,
    TransformerConfig,
    build_blocks,
    init_weights,
    rescale_residuals,
)
from jepalib.nn.video_transformer import VideoTransformer
from jepalib.nn.vision_transformer import VisionTransformer

__all__ = [
    "MLP",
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
    "rescale_residuals",
    "sincos_1d",
    "sincos_2d",
    "sincos_3d",
]
