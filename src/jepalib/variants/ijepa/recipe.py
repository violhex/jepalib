"""How to build, train, and sweep I-JEPA."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, override

from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from jepalib.base import LabelledDataset, Recipe, SearchRange, SearchSpace
from jepalib.data import image_eval_dataset, train_transform
from jepalib.nn import EMATarget, TransformerConfig
from jepalib.variants.ijepa.config import IJEPAConfig, MaskConfig
from jepalib.variants.ijepa.masking import IJEPACollator, IJEPAMaskSampler
from jepalib.variants.ijepa.model import IJEPA


class IJEPARecipe(Recipe[IJEPAConfig]):
    """Recipe of I-JEPA on a folder of images."""

    name = "ijepa"
    summary = "Predict the representations of hidden image blocks from one visible block."
    config_type = IJEPAConfig

    @override
    def build_model(self, config: IJEPAConfig) -> IJEPA:
        """Build a randomly initialized I-JEPA.

        Args:
            config: Configuration of I-JEPA.

        Returns:
            The model.
        """
        return IJEPA(config)

    @override
    def build_dataset(self, config: IJEPAConfig, root: Path) -> Dataset[Any]:
        """Build the training images.

        Args:
            config: Configuration of I-JEPA.
            root: Folder with a train folder that holds one subfolder per class.

        Returns:
            The dataset of randomly cropped images.
        """
        return ImageFolder(root / "train", transform=train_transform(config.image_size))

    @override
    def build_collate(self, config: IJEPAConfig) -> Callable[[Sequence[Any]], Any]:
        """Build the collate function that samples masks.

        Args:
            config: Configuration of I-JEPA.

        Returns:
            The collate function.
        """
        return IJEPACollator(IJEPAMaskSampler(config.grid_size, config.mask))

    @override
    def build_eval_dataset(self, config: IJEPAConfig, root: Path, split: str) -> LabelledDataset:
        """Build the center-cropped images used for evaluation.

        Args:
            config: Configuration of I-JEPA.
            root: Folder that holds the split.
            split: Folder that holds one subfolder of images per class.

        Returns:
            The labelled images.
        """
        return image_eval_dataset(root / split, config.image_size)

    @override
    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add the architecture, masking, and target encoder flags.

        Args:
            parser: Parser to extend in place.
        """
        group = parser.add_argument_group("I-JEPA")
        group.add_argument("--img_size", default=224, type=int, help="Image size in pixels")
        group.add_argument("--patch_size", default=16, type=int, help="Patch size in pixels")
        group.add_argument("--encoder_embed_dim", default=768, type=int)
        group.add_argument("--encoder_depth", default=12, type=int)
        group.add_argument("--encoder_num_heads", default=12, type=int)
        group.add_argument("--predictor_embed_dim", default=384, type=int)
        group.add_argument("--predictor_depth", default=6, type=int)
        group.add_argument("--predictor_num_heads", type=int, help="Same as the encoder by default")
        group.add_argument("--num_target_blocks", default=4, type=int)
        group.add_argument("--min_target_scale", default=0.15, type=float)
        group.add_argument("--max_target_scale", default=0.2, type=float)
        group.add_argument("--min_aspect_ratio", default=0.75, type=float)
        group.add_argument("--max_aspect_ratio", default=1.5, type=float)
        group.add_argument(
            "--min_keep", default=10, type=int, help="Patches that every block must exceed"
        )
        group.add_argument("--ema_momentum_start", default=0.996, type=float)
        group.add_argument("--ema_momentum_end", default=1.0, type=float)

    @override
    def config_from_args(self, args: Namespace) -> IJEPAConfig:
        """Build the I-JEPA configuration from parsed flags.

        Args:
            args: Parsed flags.

        Returns:
            The configuration of I-JEPA.
        """
        return IJEPAConfig(
            image_size=args.img_size,
            patch_size=args.patch_size,
            encoder=TransformerConfig(
                embed_dim=args.encoder_embed_dim,
                depth=args.encoder_depth,
                num_heads=args.encoder_num_heads,
            ),
            predictor=TransformerConfig(
                embed_dim=args.predictor_embed_dim,
                depth=args.predictor_depth,
                num_heads=args.predictor_num_heads or args.encoder_num_heads,
            ),
            target=EMATarget(start=args.ema_momentum_start, end=args.ema_momentum_end),
            mask=MaskConfig(
                target_scale=(args.min_target_scale, args.max_target_scale),
                aspect_ratio=(args.min_aspect_ratio, args.max_aspect_ratio),
                num_targets=args.num_target_blocks,
                min_keep=args.min_keep,
            ),
        )

    @override
    def search_space(self) -> SearchSpace:
        """Describe the hyperparameters worth sweeping.

        Returns:
            Ranges for the peak learning rate and the final weight decay.
        """
        return {
            "training": {
                "learning_rate": SearchRange(low=3e-4, high=3e-3, log=True),
                "final_weight_decay": SearchRange(low=0.05, high=0.5),
            }
        }
