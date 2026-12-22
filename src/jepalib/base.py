"""Contracts that every JEPA variant fulfills."""

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset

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
    def encode(self, images: Tensor) -> Tensor:
        """Encode complete images with the encoder meant for downstream use.

        Args:
            images: Images with shape (B, C, H, W).

        Returns:
            Token representations with shape (B, N, D).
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
            total_steps: Number of optimizer steps in the whole run.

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
    def build_eval_transform(self, config: ConfigT) -> ImageTransform:
        """Build the deterministic image transform used for evaluation.

        Args:
            config: Configuration of the variant.

        Returns:
            The transform.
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
