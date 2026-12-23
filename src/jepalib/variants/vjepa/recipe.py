"""How to build, train, and sweep V-JEPA."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, override

from torch.utils.data import Dataset

from jepalib.base import LabelledDataset, Recipe, SearchRange, SearchSpace
from jepalib.data import ClipReader, clip_eval_transform, clip_train_transform, video_folder
from jepalib.nn import EMATarget, TransformerConfig
from jepalib.variants.vjepa.config import MaskConfig, VJEPAConfig
from jepalib.variants.vjepa.masking import TubeMaskSampler, VJEPACollator
from jepalib.variants.vjepa.model import VJEPA


class VJEPARecipe(Recipe[VJEPAConfig]):
    """Recipe of V-JEPA on a folder of videos."""

    name = "vjepa"
    summary = "Predict the representations of video regions that are hidden in every frame."
    config_type = VJEPAConfig
    training_defaults = {
        "per_gpu_batch_size": 32,
        "warmup_epochs": 40,
        "learning_rate": 3e-4,
        "max_grad_norm": 10.0,
        "schedule_scale": 1.25,
    }

    @override
    def build_model(self, config: VJEPAConfig) -> VJEPA:
        """Build a randomly initialized V-JEPA.

        Args:
            config: Configuration of V-JEPA.

        Returns:
            The model.
        """
        return VJEPA(config)

    @override
    def build_dataset(self, config: VJEPAConfig, root: Path) -> Dataset[Any]:
        """Build the training clips.

        Args:
            config: Configuration of V-JEPA.
            root: Folder with a train folder that holds one subfolder of videos per class.

        Returns:
            The dataset with one randomly placed and cropped clip per video.
        """
        reader = ClipReader(config.num_frames, config.frame_stride, random_start=True)
        return video_folder(root / "train", reader, clip_train_transform(config.image_size))

    @override
    def build_collate(self, config: VJEPAConfig) -> Callable[[Sequence[Any]], Any]:
        """Build the collate function that samples both masks.

        Args:
            config: Configuration of V-JEPA.

        Returns:
            The collate function.
        """
        return VJEPACollator(
            TubeMaskSampler(config.grid_size, config.num_steps, config.short_range),
            TubeMaskSampler(config.grid_size, config.num_steps, config.long_range),
        )

    @override
    def build_eval_dataset(self, config: VJEPAConfig, root: Path, split: str) -> LabelledDataset:
        """Build the clips used for evaluation.

        Args:
            config: Configuration of V-JEPA.
            root: Folder that holds the split.
            split: Folder that holds one subfolder of videos per class.

        Returns:
            The labelled clips, center-cropped and from the middle of each video.
        """
        reader = ClipReader(config.num_frames, config.frame_stride, random_start=False)
        clips = video_folder(root / split, reader, clip_eval_transform(config.image_size))
        return LabelledDataset(samples=clips, targets=clips.targets, classes=clips.classes)

    @override
    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add the architecture, clip, masking, and target encoder flags.

        Args:
            parser: Parser to extend in place.
        """
        group = parser.add_argument_group("V-JEPA")
        group.add_argument("--img_size", default=224, type=int, help="Frame size in pixels")
        group.add_argument("--patch_size", default=16, type=int, help="Patch size in pixels")
        group.add_argument("--num_frames", default=16, type=int, help="Frames per clip")
        group.add_argument(
            "--frame_stride", default=4, type=int, help="Take every n-th frame of the video"
        )
        group.add_argument("--tubelet_size", default=2, type=int, help="Frames per token")
        group.add_argument("--encoder_embed_dim", default=768, type=int)
        group.add_argument("--encoder_depth", default=12, type=int)
        group.add_argument("--encoder_num_heads", default=12, type=int)
        group.add_argument("--predictor_embed_dim", default=384, type=int)
        group.add_argument("--predictor_depth", default=12, type=int)
        group.add_argument("--predictor_num_heads", type=int, help="Same as the encoder by default")
        group.add_argument("--short_range_blocks", default=8, type=int)
        group.add_argument("--short_range_scale", default=0.15, type=float)
        group.add_argument("--long_range_blocks", default=2, type=int)
        group.add_argument("--long_range_scale", default=0.7, type=float)
        group.add_argument("--ema_momentum_start", default=0.998, type=float)
        group.add_argument("--ema_momentum_end", default=1.0, type=float)

    @override
    def config_from_args(self, args: Namespace) -> VJEPAConfig:
        """Build the V-JEPA configuration from parsed flags.

        Args:
            args: Parsed flags.

        Returns:
            The configuration of V-JEPA.
        """
        return VJEPAConfig(
            image_size=args.img_size,
            patch_size=args.patch_size,
            num_frames=args.num_frames,
            frame_stride=args.frame_stride,
            tubelet_size=args.tubelet_size,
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
            short_range=MaskConfig(
                num_blocks=args.short_range_blocks, scale=args.short_range_scale
            ),
            long_range=MaskConfig(num_blocks=args.long_range_blocks, scale=args.long_range_scale),
        )

    @override
    def search_space(self) -> SearchSpace:
        """Describe the hyperparameters worth sweeping.

        Returns:
            Range for the peak learning rate.
        """
        return {"training": {"learning_rate": SearchRange(low=1e-4, high=1e-3, log=True)}}
