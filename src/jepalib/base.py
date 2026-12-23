"""Contracts that every JEPA variant fulfills."""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset, get_worker_info

type ImageTransform = Callable[[Image.Image], Tensor]
type SearchSpace = Mapping[str, Mapping[str, SearchRange]]


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchRange:
    """Range of one hyperparameter in a sweep.

    Attributes:
        low: Smallest value.
        high: Largest value.
        log: Whether to sample on a logarithmic scale.
    """

    low: float
    high: float
    log: bool = False

    def __post_init__(self) -> None:
        """Validate the range."""
        if self.low >= self.high:
            raise ValueError(f"low must be below high, got {self.low} and {self.high}")
        if self.log and self.low <= 0:
            raise ValueError(f"a logarithmic range must be positive, got low={self.low}")


@dataclass(frozen=True, slots=True, kw_only=True)
class LabelledDataset:
    """Dataset whose classes are known without loading a sample.

    Attributes:
        samples: Pairs of model input and class index.
        targets: Class index of every sample.
        classes: Names of the classes.
    """

    samples: Dataset[Any]
    targets: Sequence[int]
    classes: Sequence[str]


class StepCollate:
    """Collate function that makes some random choices once per optimizer step.

    Meta's code draws the size of the mask blocks from a generator seeded with the number of the
    step, so all GPUs use the same size. Here that also holds for the batches that a step is split
    into. Data loading processes hand out batches in turn, so each one can work out the step of its
    batches without talking to the others.

    Without a call to start_epoch, every batch makes its own choices from the global random state.
    """

    def __init__(self) -> None:
        """Start without a known step."""
        self._first_step: int | None = None
        self._batches_per_step = 1
        self._num_batches = 0

    def start_epoch(self, first_step: int, batches_per_step: int) -> None:
        """Set the position in the run, before a data loader starts an epoch.

        Args:
            first_step: Number of optimizer steps before this epoch.
            batches_per_step: Batches that each optimizer step is split into.
        """
        self._first_step = first_step
        self._batches_per_step = batches_per_step
        self._num_batches = 0

    def step_generator(self) -> torch.Generator | None:
        """Build the generator for the next batch. Call it exactly once per batch.

        Returns:
            A generator that starts the same for all batches of a step, or None for the global one.
        """
        if self._first_step is None:
            return None
        worker = get_worker_info()
        num_workers, worker_id = (worker.num_workers, worker.id) if worker else (1, 0)
        batch = self._num_batches * num_workers + worker_id
        self._num_batches += 1
        return torch.Generator().manual_seed(self._first_step + batch // self._batches_per_step)


class JEPAModel(nn.Module, ABC):
    """Model that learns by predicting representations of what it cannot see."""

    @abstractmethod
    def forward(self, batch: Any) -> Tensor:
        """Compute the training loss.

        Args:
            batch: Batch produced by the collate function of the same variant.

        Returns:
            The scalar loss.
        """

    @abstractmethod
    def encode(self, images: Tensor, num_layers: int = 1) -> Tensor:
        """Encode complete images with the encoder meant for downstream use.

        Args:
            images: Images with shape (B, C, H, W). Video variants also accept clips with shape
                (B, C, T, H, W).
            num_layers: Number of Transformer blocks at the end whose outputs are concatenated.

        Returns:
            Token representations with shape (B, N, num_layers * D).
        """

    @abstractmethod
    def trainable_parameters(self) -> list[nn.Parameter]:
        """List the parameters given to the optimizer.

        Returns:
            The parameters in a stable order, which optimizer checkpoints rely on.
        """

    def on_step_end(self, step: int, total_steps: int) -> dict[str, float]:
        """Run variant-specific work after an optimizer step.

        Args:
            step: Index of the optimizer step that just ran.
            total_steps: Number of optimizer steps that the schedules are stretched over.

        Returns:
            Metrics to log for this step.
        """
        return {}


class Recipe[ConfigT](ABC):
    """Everything the library needs to build, train, and sweep one variant.

    Attributes:
        name: Name that selects the variant.
        summary: One-line description of the variant.
        config_type: Dataclass that configures the variant.
        training_defaults: Fields of the training configuration whose defaults do not suit the
            variant. The command line applies them, and flags override them.
    """

    name: str
    summary: str
    config_type: type[ConfigT]
    training_defaults: Mapping[str, Any] = {}

    @abstractmethod
    def build_model(self, config: ConfigT) -> JEPAModel:
        """Build a randomly initialized model.

        Args:
            config: Configuration of the variant.

        Returns:
            The model.
        """

    @abstractmethod
    def build_dataset(self, config: ConfigT, root: Path) -> Dataset[Any]:
        """Build the training dataset.

        Args:
            config: Configuration of the variant.
            root: Root folder of the data.

        Returns:
            The dataset, with augmentations applied.
        """

    @abstractmethod
    def build_collate(self, config: ConfigT) -> Callable[[Sequence[Any]], Any]:
        """Build the function that turns samples into a batch for the model.

        Args:
            config: Configuration of the variant.

        Returns:
            A picklable collate function.
        """

    @abstractmethod
    def build_eval_dataset(self, config: ConfigT, root: Path, split: str) -> LabelledDataset:
        """Build a labelled dataset for evaluation.

        Args:
            config: Configuration of the variant.
            root: Root folder of the data.
            split: Name of the part to load, such as train or val.

        Returns:
            The dataset, without random augmentations.
        """

    @abstractmethod
    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add the command-line flags of the variant.

        Args:
            parser: Parser to extend in place.
        """

    @abstractmethod
    def config_from_args(self, args: Namespace) -> ConfigT:
        """Build the configuration from parsed command-line flags.

        Args:
            args: Parsed flags.

        Returns:
            The configuration of the variant.
        """

    def search_space(self) -> SearchSpace:
        """Describe the hyperparameters worth sweeping.

        Returns:
            Ranges for fields of the training configuration under "training", and for fields of the
            variant configuration under "model".
        """
        return {"training": {"learning_rate": SearchRange(low=3e-4, high=3e-3, log=True)}}
