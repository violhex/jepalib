"""JEPA variants that ship with the package."""

from jepalib.registry import register
from jepalib.variants import ijepa, lejepa, vjepa

__all__ = ["ijepa", "lejepa", "vjepa"]

register(ijepa.IJEPARecipe())
register(lejepa.LeJEPARecipe())
register(vjepa.VJEPARecipe())
