"""Train, run, and compare joint embedding predictive architectures in PyTorch."""

import logging

from jepalib import variants
from jepalib.base import JEPAModel, LabelledDataset, Recipe, SearchRange
from jepalib.registry import create, get_recipe, list_variants, register
from jepalib.training import TrainingConfig, load_model, train

__all__ = [
    "JEPAModel",
    "LabelledDataset",
    "Recipe",
    "SearchRange",
    "TrainingConfig",
    "create",
    "get_recipe",
    "list_variants",
    "load_model",
    "register",
    "train",
    "variants",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())
