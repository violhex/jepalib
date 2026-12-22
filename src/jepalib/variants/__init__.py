"""JEPA variants that ship with the package."""

from jepalib.registry import register
from jepalib.variants import ijepa, lejepa

__all__ = ["ijepa", "lejepa"]

register(ijepa.IJEPARecipe())
register(lejepa.LeJEPARecipe())
