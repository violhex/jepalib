"""V-JEPA, the joint embedding predictive architecture for video."""

from jepalib.variants.vjepa.config import MaskConfig, VJEPAConfig
from jepalib.variants.vjepa.masking import TubeMasks, TubeMaskSampler, VJEPABatch, VJEPACollator
from jepalib.variants.vjepa.model import VJEPA
from jepalib.variants.vjepa.recipe import VJEPARecipe

__all__ = [
    "VJEPA",
    "MaskConfig",
    "TubeMaskSampler",
    "TubeMasks",
    "VJEPABatch",
    "VJEPACollator",
    "VJEPAConfig",
    "VJEPARecipe",
]
