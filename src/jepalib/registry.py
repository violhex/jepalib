"""Registry that selects JEPA variants by name."""

from typing import Any

from jepalib.base import JEPAModel, Recipe

_RECIPES: dict[str, Recipe[Any]] = {}


def register(recipe: Recipe[Any]) -> None:
    """Make a variant available by name.

    Args:
        recipe: Recipe of the variant.

    Raises:
        ValueError: If the name is already taken.
    """
    if recipe.name in _RECIPES:
        raise ValueError(f"variant {recipe.name!r} is already registered")
    _RECIPES[recipe.name] = recipe


def get_recipe(name: str) -> Recipe[Any]:
    """Look up the recipe of a variant.

    Args:
        name: Name of the variant.

    Returns:
        The registered recipe.

    Raises:
        ValueError: If no variant has this name.
    """
    try:
        return _RECIPES[name]
    except KeyError:
        available = ", ".join(list_variants())
        raise ValueError(f"unknown variant {name!r}, available: {available}") from None


def list_variants() -> list[str]:
    """List the names of the available variants.

    Returns:
        The names in alphabetical order.
    """
    return sorted(_RECIPES)


def create(name: str, **config: Any) -> JEPAModel:
    """Create a randomly initialized model by name.

    Args:
        name: Name of the variant.
        **config: Fields of the variant's configuration that differ from the defaults.

    Returns:
        The model.
    """
    recipe = get_recipe(name)
    return recipe.build_model(recipe.config_type(**config))
