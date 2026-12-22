"""LeJEPA, a joint embedding predictive architecture without a target encoder."""

from jepalib.variants.lejepa.config import LeJEPAConfig, ProjectorConfig, ViewConfig
from jepalib.variants.lejepa.model import LeJEPA
from jepalib.variants.lejepa.recipe import LeJEPARecipe
from jepalib.variants.lejepa.views import ImageViews, LeJEPABatch, MultiCrop, collate_views

__all__ = [
    "ImageViews",
    "LeJEPA",
    "LeJEPABatch",
    "LeJEPAConfig",
    "LeJEPARecipe",
    "MultiCrop",
    "ProjectorConfig",
    "ViewConfig",
    "collate_views",
]
