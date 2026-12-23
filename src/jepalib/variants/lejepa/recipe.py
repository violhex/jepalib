"""How to build, train, and sweep LeJEPA."""

from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, override

from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from jepalib.base import LabelledDataset, Recipe, SearchRange, SearchSpace
from jepalib.data import image_eval_dataset
from jepalib.nn import SIGReg, TransformerConfig
from jepalib.variants.lejepa.config import LeJEPAConfig, ProjectorConfig, ViewConfig
from jepalib.variants.lejepa.model import LeJEPA
from jepalib.variants.lejepa.views import MultiCrop, collate_views


class LeJEPARecipe(Recipe[LeJEPAConfig]):
    """Recipe of LeJEPA on a folder of images."""

    name = "lejepa"
    summary = "Match the embeddings of many crops, kept from collapsing by a Gaussian penalty."
    config_type = LeJEPAConfig
    training_defaults = {
        "warmup_epochs": 1,
        "start_lr": 5e-6,
        "learning_rate": 5e-4,
        "final_lr": 5e-7,
        "start_weight_decay": 0.05,
        "final_weight_decay": 0.05,
        "decay_bias_and_norm": True,
    }

    @override
    def build_model(self, config: LeJEPAConfig) -> LeJEPA:
        """Build a randomly initialized LeJEPA.

        Args:
            config: Configuration of LeJEPA.

        Returns:
            The model.
        """
        return LeJEPA(config)

    @override
    def build_dataset(self, config: LeJEPAConfig, root: Path) -> Dataset[Any]:
        """Build the training images.

        Args:
            config: Configuration of LeJEPA.
            root: Folder with a train folder that holds one subfolder per class.

        Returns:
            The dataset of augmented crops.
        """
        return ImageFolder(root / "train", transform=MultiCrop(config.image_size, config.views))

    @override
    def build_collate(self, config: LeJEPAConfig) -> Callable[[Sequence[Any]], Any]:
        """Build the collate function that groups crops by size.

        Args:
            config: Configuration of LeJEPA.

        Returns:
            The collate function.
        """
        return collate_views

    @override
    def build_eval_dataset(self, config: LeJEPAConfig, root: Path, split: str) -> LabelledDataset:
        """Build the center-cropped images used for evaluation.

        Args:
            config: Configuration of LeJEPA.
            root: Folder that holds the split.
            split: Folder that holds one subfolder of images per class.

        Returns:
            The labelled images.
        """
        return image_eval_dataset(root / split, config.image_size)

    @override
    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add the architecture, view, and loss flags.

        Args:
            parser: Parser to extend in place.
        """
        group = parser.add_argument_group("LeJEPA")
        group.add_argument("--img_size", default=224, type=int, help="Large crop size in pixels")
        group.add_argument("--patch_size", default=16, type=int, help="Patch size in pixels")
        group.add_argument("--encoder_embed_dim", default=768, type=int)
        group.add_argument("--encoder_depth", default=12, type=int)
        group.add_argument("--encoder_num_heads", default=12, type=int)
        group.add_argument(
            "--drop_path", default=0.1, type=float, help="Stochastic depth of the last block"
        )
        group.add_argument(
            "--checkpoint_activations",
            default=False,
            action=BooleanOptionalAction,
            help="Recompute activations in the backward pass to save memory",
        )
        group.add_argument(
            "--class_token_dim",
            type=int,
            help="Read this many image features from a class token, by default average the patches",
        )
        group.add_argument("--projector_hidden_dim", default=2048, type=int)
        group.add_argument("--projector_output_dim", default=64, type=int)
        group.add_argument("--projector_num_layers", default=3, type=int)
        group.add_argument("--num_large_crops", default=2, type=int)
        group.add_argument("--num_small_crops", default=8, type=int)
        group.add_argument("--small_crop_size", default=96, type=int)
        group.add_argument("--min_large_scale", default=0.3, type=float)
        group.add_argument("--max_large_scale", default=1.0, type=float)
        group.add_argument("--min_small_scale", default=0.05, type=float)
        group.add_argument("--max_small_scale", default=0.3, type=float)
        group.add_argument(
            "--color_jitter",
            default=(0.4, 0.4, 0.2, 0.1),
            type=float,
            nargs=4,
            metavar=("BRIGHTNESS", "CONTRAST", "SATURATION", "HUE"),
        )
        group.add_argument(
            "--blur_kernel_size", type=int, help="Blur kernel in pixels, fits the radius by default"
        )
        group.add_argument(
            "--solarize_probability", default=0.2, type=float, help="Share of solarized crops"
        )
        group.add_argument("--num_directions", default=1024, type=int, help="SIGReg directions")
        group.add_argument(
            "--sigreg_limit", default=5.0, type=float, help="SIGReg integrates from -limit to limit"
        )
        group.add_argument(
            "--sigreg_points", default=17, type=int, help="Integration points of SIGReg"
        )
        group.add_argument(
            "--sigreg_weight", default=0.05, type=float, help="Share of SIGReg in the loss"
        )

    @override
    def config_from_args(self, args: Namespace) -> LeJEPAConfig:
        """Build the LeJEPA configuration from parsed flags.

        Args:
            args: Parsed flags.

        Returns:
            The configuration of LeJEPA.
        """
        return LeJEPAConfig(
            image_size=args.img_size,
            patch_size=args.patch_size,
            encoder=TransformerConfig(
                embed_dim=args.encoder_embed_dim,
                depth=args.encoder_depth,
                num_heads=args.encoder_num_heads,
                drop_path=args.drop_path,
                checkpoint_activations=args.checkpoint_activations,
            ),
            class_token_dim=args.class_token_dim,
            projector=ProjectorConfig(
                hidden_dim=args.projector_hidden_dim,
                output_dim=args.projector_output_dim,
                num_layers=args.projector_num_layers,
            ),
            views=ViewConfig(
                num_large=args.num_large_crops,
                num_small=args.num_small_crops,
                small_size=args.small_crop_size,
                large_scale=(args.min_large_scale, args.max_large_scale),
                small_scale=(args.min_small_scale, args.max_small_scale),
                color_jitter=tuple(args.color_jitter),
                blur_kernel_size=args.blur_kernel_size,
                solarize_probability=args.solarize_probability,
            ),
            sigreg=SIGReg(
                num_directions=args.num_directions,
                limit=args.sigreg_limit,
                num_points=args.sigreg_points,
            ),
            sigreg_weight=args.sigreg_weight,
        )

    @override
    def search_space(self) -> SearchSpace:
        """Describe the hyperparameters worth sweeping.

        Returns:
            Ranges for the peak learning rate, the warmup, the weight of SIGReg, and the
            stochastic depth.
        """
        return {
            "training": {
                "learning_rate": SearchRange(low=3e-4, high=4e-3, log=True),
                "warmup_epochs": SearchRange(low=1, high=15, integer=True),
            },
            "model": {
                "sigreg_weight": SearchRange(low=0.01, high=0.1, log=True),
                "encoder.drop_path": SearchRange(low=0.0, high=0.2),
            },
        }
