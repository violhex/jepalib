"""I-JEPA, the image-based joint embedding predictive architecture."""

from jepalib.variants.ijepa.config import IJEPAConfig, MaskConfig
from jepalib.variants.ijepa.masking import IJEPABatch, IJEPACollator, IJEPAMaskSampler, PatchMasks
from jepalib.variants.ijepa.model import IJEPA, Predictor
from jepalib.variants.ijepa.recipe import IJEPARecipe

__all__ = [
    "IJEPA",
    "IJEPABatch",
    "IJEPACollator",
    "IJEPAConfig",
    "IJEPAMaskSampler",
    "IJEPARecipe",
    "MaskConfig",
    "PatchMasks",
    "Predictor",
]
