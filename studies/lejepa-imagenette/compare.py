# /// script
# requires-python = ">=3.14"
# dependencies = ["jepalib", "scipy", "timm==1.0.32"]
#
# [tool.uv.sources]
# jepalib = { path = "../..", editable = true }
# ///
"""Compare our LeJEPA with the authors' recipe and with stable-pretraining.

Clone both repositories at the commits below and download the 320 px Imagenette. Then:

    uv run studies/lejepa-imagenette/compare.py --lejepa ../lejepa \
        --stable_pretraining ../stable-pretraining --images ../imagenette2-320

The authors describe views, optimizer, and schedule in their README, publish SIGReg as a package,
and use the Vision Transformer of timm. The reference puts these together. Both models start from
the same weights and see the same batches. They run in double precision: some gradients are zero in
exact arithmetic, such as those of biases before a BatchNorm, and AdamW turns their rounding errors
into full steps. The code of the others is run from their repositories, none of it is copied here.
Add --save to write match.json, or --rows FILE to write the numbers for
`jepalib study form ... match_review --rerun FILE`.
"""

import json
import math
import subprocess
import sys
from argparse import ArgumentParser
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import timm
import torch
from PIL import Image
from timm.models import vision_transformer
from torch import Tensor, nn
from torch.nn import functional
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision.ops import MLP
from torchvision.transforms import v2

from jepalib.cli import build_parser, config_from_args
from jepalib.registry import get_recipe
from jepalib.study import Study, write_match
from jepalib.study.gate import relative_gap
from jepalib.training import TrainingConfig
from jepalib.training.schedules import learning_rate_at
from jepalib.variants.lejepa.views import LeJEPABatch, MultiCrop

LEJEPA_COMMIT = "c293d291ca87cd4fddee9d3fffe4e914c7272052"
STABLE_PRETRAINING_COMMIT = "eed06e8b5d1a4e834439112b39cfa7a92e1ff3c5"
STEPS = 4
BATCH_SIZE = 8
CROP_IMAGES = 400
CROPS_PER_IMAGE = 6
DIFFERENCES = [
    "Scores come from frozen features after training, the authors train a probe alongside",
    "The authors use 224 and 98 px crops, the arm 128 and 48 px, with 8 small crops instead of 6",
    "The arm has patches of 8 px, the authors use larger ones with their larger crops",
    "The README names neither gradient clipping nor beta2. The arm has 1.0 and 0.95 from before, "
    "and the reference takes both from the arm",
    "The README does not give the start or the length of the warmup, both come from the arm",
    "The SIGReg weight of the arm is 0.05, as in section 6.1 of the paper. The README gives none",
    "MINIMAL.md, the authors' example for a ViT-S/8 on Imagenette at 128 px, is another recipe: "
    "SIGReg weight 0.02, learning rate 2e-3 after 1 epoch of warmup, 4 crops of the same size with "
    "the center over all of them, a class token, output size 16, stronger color jitter, "
    "256 directions, crops of 8% to 100%, stochastic depth 0.1, 160 px images, a last learning "
    "rate of 1e-3, no clipping and 800 epochs",
    "launch_inet10.py, the authors' script for Imagenette, uses 224 px, batches of 512, "
    "400 epochs, 8 equal views, output size 512, no stochastic depth, SIGReg weights from 0.01 to "
    "0.1, learning rates of 3e-3 and 1e-4 and weight decays of 3e-2 and 1e-5",
    "The authors' ablation scripts use stochastic depth 0.1. The arm starts from 0 and the sweep "
    "searches it",
    "We blur with PIL, the reference with a kernel of 7 px",
    "The authors probe the last two layers, we probe the last one",
    "SIGReg integrates over 17 points from -5 to 5, as in Algorithm 1 of the paper. The authors' "
    "package defaults to 17 points from 0 to 3, and the reference gets the paper's range",
    "The paper's optional average of the encoder weights is left out, and so are the masking of "
    "patches and the 512 wide layer of the authors' launch scripts",
    "The sweep changes the learning rate, warmup, SIGReg weight and stochastic depth on purpose",
    "Our encoder has fixed sine and cosine positions, the ones of timm are learned. The reference "
    "takes ours",
    "Our positions are resized for small crops without antialiasing, timm uses it. That alone "
    "moves the loss of random images by up to 0.3%, so the reference switches it off",
    "Our starting weights are smaller in the last layer of every attention and MLP, down to a "
    "fifth of timm's, as in I-JEPA",
    "Our patch embedding starts with weights of standard deviation 0.02 and no bias, timm's with "
    "0.042 and random biases, so our patches start at half the size",
    "Our positions have a size of 0.71, timm's start at 0.02. Together with the smaller patches, "
    "the patches start at half the size of the positions, in timm at about 35 times their size",
    "None of these differences at the start shows in the numbers, because the comparison copies "
    "timm's weights into our model and our positions into timm's. Their effect on the scores is "
    "not known",
    "timm normalizes the averaged patches by default, the arm averages the normalized ones",
    "stable-pretraining adds SIGReg to the prediction loss instead of weighting both, and pools "
    "all views into one batch for it, so its terms are compared one by one",
]
NOT_CHECKED = [
    "The loss and gradients of real photos. Their rows use batches of 8 images of random noise",
    "bfloat16 on a GPU, and single precision. Everything runs in double precision here",
    "The training loop in trainer.py. The comparison takes its optimizer steps itself, with the "
    "same optimizer settings and clipping",
    "Stochastic depth, which is switched off here because its random draws differ",
    "More than 4 optimizer steps",
    "The relative gap of gradients below a millionth of the total, which are rounding noise",
]


class Reference(nn.Module):
    """The authors' model: a Vision Transformer of timm without a class token, and a projector.

    Attributes:
        backbone: Vision Transformer that returns the mean of its patches.
        proj: Projector.
    """

    def __init__(self, config: Any) -> None:
        """Initialize the model.

        Args:
            config: Configuration of our model, for the sizes.
        """
        super().__init__()
        encoder, projector = config.encoder, config.projector
        self.backbone: Any = timm.models.VisionTransformer(
            img_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=encoder.embed_dim,
            depth=encoder.depth,
            num_heads=encoder.num_heads,
            num_classes=0,
            class_token=False,
            global_pool="avg",
            fc_norm=False,
            dynamic_img_size=True,
        )
        hidden = [projector.hidden_dim] * (projector.num_layers - 1)
        self.proj = MLP(encoder.embed_dim, [*hidden, projector.output_dim], nn.BatchNorm1d)

    def forward(self, crops: list[Tensor]) -> Tensor:
        """Embed crops of several sizes.

        Args:
            crops: One tensor per size with shape (B, V, C, H, W).

        Returns:
            Embeddings with shape (V, B, K).
        """
        features = [self.backbone(views.transpose(0, 1).flatten(0, 1)) for views in crops]
        embeddings: Tensor = self.proj(torch.cat(features))
        return embeddings.unflatten(0, (-1, len(crops[0])))


def load_authors_sigreg(root: Path, settings: Any) -> nn.Module:
    """Build SIGReg with the package of the authors.

    Args:
        root: Clone of the LeJEPA repository.
        settings: Our SIGReg, for the number of directions and the integration grid.

    Returns:
        The penalty. Its directions depend on a step counter that starts at zero.
    """
    sys.path.insert(0, str(root))
    test = import_module("lejepa.univariate.epps_pulley").EppsPulley(
        t_max=settings.limit, n_points=settings.num_points // 2 + 1
    )
    slicing = import_module("lejepa.multivariate.slicing").SlicingUnivariateTest
    penalty: nn.Module = slicing(test, num_slices=settings.num_directions).double()
    return penalty


def load_independent_code(root: Path) -> tuple[Any, Any]:
    """Load the loss of stable-pretraining without the rest of the library.

    Args:
        root: Clone of the stable-pretraining repository.

    Returns:
        The SlicedEppsPulley class and the function that combines the terms of the loss.
    """
    helpers: Any = ModuleType("distributed")
    helpers.all_reduce = lambda value, op: value
    helpers.get_world_size = lambda: 1
    helpers.is_dist_avail_and_initialized = lambda: False
    package = "stable_pretraining.methods.lejepa"
    folder = root / "stable_pretraining" / "methods" / "lejepa"
    for name, contents in (
        ("stable_pretraining", {}),
        ("stable_pretraining.utils", {"distributed": helpers}),
        ("stable_pretraining.methods", {}),
        ("stable_pretraining.methods._common", {"_get_views_by_prefix": None}),
        (package, {"__path__": [str(folder)]}),
    ):
        module = ModuleType(name)
        vars(module).update(contents)
        sys.modules[name] = module
    return (
        import_module(f"{package}.modules").SlicedEppsPulley,
        import_module(f"{package}.forward")._lejepa_loss,
    )


def pair_parameters(theirs: Any, ours: Any) -> Iterator[tuple[Tensor, Tensor]]:
    """Match the parameters of both models.

    Args:
        theirs: Reference model.
        ours: Our model.

    Yields:
        Pairs of parameters.
    """
    backbone, encoder = theirs.backbone, ours.encoder
    for left, right in (
        (backbone.patch_embed.proj, encoder.patch_embed.proj),
        (backbone.norm, encoder.norm),
        (theirs.proj, ours.projector),
        *(
            (left.get_submodule(name), right.get_submodule(name))
            for left, right in zip(backbone.blocks, encoder.blocks, strict=True)
            for name in ("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.fc1", "mlp.fc2")
        ),
    ):
        yield from zip(left.parameters(), right.parameters(), strict=True)


def configure(arm: Any) -> tuple[Any, TrainingConfig]:
    """Build the configurations of an arm.

    Args:
        arm: Arm of the study.

    Returns:
        The configuration of the model and of the training.
    """
    folders = ["--experiment_name", "x", "--path_to_data", "x", "--working_directory", "x"]
    args = build_parser().parse_args(["train", arm.variant, *arm.flags, *folders])
    config = get_recipe(arm.variant).config_from_args(args)
    return config, config_from_args(TrainingConfig, args)


def compare_training(
    arm: Any, epochs: int, root: Path, combine: Callable[..., Any]
) -> list[dict[str, Any]]:
    """Take the same optimizer steps with both implementations.

    Args:
        arm: Arm of the study, whose flags configure our model.
        epochs: Length of the schedule.
        root: Clone of the LeJEPA repository.
        combine: Function of stable-pretraining that combines the terms of the loss.

    Returns:
        Rows for the loss, the gradients, the schedule, and the initial weights.
    """
    config, training = configure(arm)
    config = replace(config, encoder=replace(config.encoder, drop_path=0.0))
    torch.manual_seed(0)
    theirs = Reference(config)
    ours: Any = get_recipe(arm.variant).build_model(config)
    pairs = list(pair_parameters(theirs, ours))
    counts = [
        sum(param.numel() for param in params)
        for params in (ours.parameters(), theirs.parameters())
    ]
    rows = [_row("inputs", "number of parameters", *counts)]
    with torch.no_grad():
        for left, right in pairs:
            right.copy_(left)
        theirs.backbone.pos_embed.copy_(ours.encoder.pos_embed)
    theirs.backbone.pos_embed.requires_grad_(False)
    vision_transformer.resample_abs_pos_embed = partial(
        vision_transformer.resample_abs_pos_embed, antialias=False
    )

    steps_per_epoch = 9469 // training.per_gpu_batch_size
    warmup, total = steps_per_epoch * training.warmup_epochs, steps_per_epoch * epochs
    peak, betas = 5e-4, (0.9, training.adam_beta2)
    their_optimizer = torch.optim.AdamW(
        theirs.parameters(), lr=peak, betas=betas, weight_decay=5e-2
    )
    our_optimizer = torch.optim.AdamW(
        ours.trainable_parameters(),
        lr=training.start_lr,
        betas=betas,
        weight_decay=training.start_weight_decay,
    )
    scheduler = SequentialLR(
        their_optimizer,
        [
            LinearLR(their_optimizer, training.start_lr / peak, total_iters=warmup),
            CosineAnnealingLR(their_optimizer, T_max=total - warmup, eta_min=peak / 1000),
        ],
        milestones=[warmup],
    )
    sigreg = load_authors_sigreg(root, config.sigreg)
    weight, views = config.sigreg_weight, config.views
    limit = math.inf if training.max_grad_norm is None else training.max_grad_norm
    independent = []
    for step in range(total):
        rate = learning_rate_at(
            step,
            warmup_steps=warmup,
            total_steps=total,
            start_lr=training.start_lr,
            peak_lr=training.learning_rate,
            final_lr=training.final_lr,
        )
        if step < STEPS or step % (total // 20) == 0 or step in (warmup, total - 1):
            their_rate = their_optimizer.param_groups[0]["lr"]
            rows.append(_row("schedule", f"LR at step {step}", rate, their_rate))
        their_optimizer.zero_grad()
        if step < STEPS:
            large = torch.randn(BATCH_SIZE, views.num_large, 3, *[config.image_size] * 2)
            small = torch.randn(BATCH_SIZE, views.num_small, 3, *[views.small_size] * 2)
            embeddings = theirs([large, small])
            penalty = sigreg(embeddings)
            center = embeddings[: views.num_large].mean(0)
            distance = (center - embeddings).square().mean()
            their_loss = (1 - weight) * distance + weight * penalty
            our_loss = ours(LeJEPABatch(large, small))
            their_loss.backward()
            our_optimizer.zero_grad()
            our_loss.backward()
            rows.append(_row("loss", f"loss at step {step}", our_loss.item(), their_loss.item()))
            rows += _compare_gradients(pairs, step)

            value = penalty.item()
            other = combine(embeddings.detach(), views.num_large, lambda _, value=value: value, 0.5)
            terms = ours._metrics
            both = terms["prediction_loss"] + 0.5 * terms["sigreg"]
            independent.append(
                _row("loss", f"sum of both terms at step {step}", both.item(), other[0].item())
            )

            for group in our_optimizer.param_groups:
                group["lr"] = rate
            nn.utils.clip_grad_norm_(theirs.parameters(), limit)
            nn.utils.clip_grad_norm_(ours.trainable_parameters(), limit)
            our_optimizer.step()
            ours.on_step_end(step, total)
        their_optimizer.step()
        scheduler.step()
    rows.append(_row("schedule", "first weight decay", training.start_weight_decay, 5e-2))
    rows.append(_row("schedule", "last weight decay", training.final_weight_decay, 5e-2))
    return [{**row, "arm": arm.name, "against": "official_code"} for row in rows] + [
        {**row, "arm": arm.name, "against": "independent_code"} for row in independent
    ]


def compare_crops(arm: Any, images: Path) -> list[dict[str, Any]]:
    """Compare the statistics of random crops with those that the authors' README describes.

    Args:
        arm: Arm of the study, whose flags configure our crops.
        images: The 320 px Imagenette.

    Returns:
        One row per statistic and crop size.
    """
    config, _ = configure(arm)
    crops = MultiCrop(config.image_size, config.views)
    files = sorted((images / "train").glob("*/*"))
    pictures = [
        Image.open(path).convert("RGB") for path in files[:: max(1, len(files) // CROP_IMAGES)]
    ]
    rows = []
    for name, ours, size, scale in (
        ("large", crops.large, config.image_size, (0.3, 1.0)),
        ("small", crops.small, config.views.small_size, (0.05, 0.3)),
    ):
        theirs = v2.Compose(
            [
                v2.RandomResizedCrop(size, scale),
                v2.RandomHorizontalFlip(),
                v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                v2.RandomGrayscale(0.2),
                v2.RandomApply([v2.GaussianBlur(7, (0.1, 2.0))], p=0.5),
                v2.RandomSolarize(128, 0.2),
                v2.ToImage(),
                v2.ToDtype(torch.get_default_dtype(), scale=True),
                v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        measured = []
        for transform in (ours, theirs):
            torch.manual_seed(0)
            batch = torch.stack(
                [transform(item) for item in pictures for _ in range(CROPS_PER_IMAGE)]
            )
            measured.append(
                {
                    "contrast": batch.std((2, 3)).mean().item(),
                    "detail": (batch[..., 1:] - batch[..., :-1]).abs().mean().item(),
                    "spread of brightness": batch.mean((1, 2, 3)).std().item(),
                    "second moment": batch.square().mean().item(),
                }
            )
        rows += [
            _row("inputs", f"{name} crops: {key}", value, measured[1][key])
            for key, value in measured[0].items()
        ]
    return [{**row, "arm": arm.name, "against": "official_code"} for row in rows]


def compare_sigreg(arm: Any, independent: Any) -> list[dict[str, Any]]:
    """Compare SIGReg with a second implementation, on the same directions.

    Args:
        arm: Arm of the study, whose flags configure our SIGReg.
        independent: The SlicedEppsPulley class of stable-pretraining.

    Returns:
        A row for the value and one for the size of its gradient.
    """
    config, _ = configure(arm)
    settings = config.sigreg
    second = independent(
        num_slices=settings.num_directions,
        t_max=settings.limit,
        n_points=settings.num_points // 2 + 1,
    )
    torch.manual_seed(0)
    left = (2 * torch.randn(256, config.projector.output_dim) + 0.5).requires_grad_()
    right = left.detach().clone().requires_grad_()
    ours, theirs = settings(left, seed=0), second(right)
    ours.backward()
    theirs.backward()
    assert left.grad is not None and right.grad is not None
    rows = [
        _row("loss", "SIGReg of random embeddings", ours.item(), theirs.item()),
        _row("gradients", "SIGReg gradient", left.grad.norm().item(), right.grad.norm().item()),
    ]
    return [{**row, "arm": arm.name, "against": "independent_code"} for row in rows]


def _compare_gradients(pairs: list[tuple[Tensor, Tensor]], step: int) -> list[dict[str, Any]]:
    """Compare the size and the direction of all gradients.

    Args:
        pairs: Parameters of the authors' model and ours.
        step: Index of the optimizer step.

    Returns:
        Rows for the norm, the cosine, and the parameter that differs most.
    """
    theirs = [left.grad for left, _ in pairs if left.grad is not None]
    ours = [right.grad for _, right in pairs if right.grad is not None]
    assert len(theirs) == len(ours) == len(pairs)
    flat_theirs = torch.cat([grad.flatten() for grad in theirs]).double()
    flat_ours = torch.cat([grad.flatten() for grad in ours]).double()
    cosine = functional.cosine_similarity(flat_ours, flat_theirs, dim=0).item()
    floor = 1e-6 * flat_theirs.norm()
    worst = max(
        ((left - right).norm() / left.norm().clamp(min=floor)).item()
        for left, right in zip(theirs, ours, strict=True)
    )
    norms = flat_ours.norm().item(), flat_theirs.norm().item()
    return [
        _row("gradients", f"gradient norm at step {step}", *norms),
        _row("gradients", f"gradient cosine at step {step}", cosine, 1.0),
        _row("gradients", f"1 + largest gap of a parameter at step {step}", 1.0 + worst, 1.0),
    ]


def _row(part: str, name: str, ours: float, reference: float) -> dict[str, Any]:
    """Build one line of the comparison.

    Args:
        part: Part that it belongs to.
        name: What was measured.
        ours: Our number.
        reference: Number of the other implementation.

    Returns:
        The line, still without arm and source.
    """
    return {"part": part, "name": name, "ours": ours, "reference": reference}


def _check_commit(root: Path, commit: str) -> None:
    """Check that a clone is at the commit that this comparison was written for.

    Args:
        root: Clone to check.
        commit: Expected commit.

    Raises:
        SystemExit: If it is another one.
    """
    found = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root).strip()
    if found != commit:
        raise SystemExit(f"{root} is at {found}, expected {commit}")


def main() -> None:
    """Run every comparison and print it."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lejepa", required=True, type=Path)
    parser.add_argument("--stable_pretraining", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--save", action="store_true", help="Write match.json")
    parser.add_argument("--rows", type=Path, help="Write the numbers to this file")
    args = parser.parse_args()
    _check_commit(args.lejepa, LEJEPA_COMMIT)
    _check_commit(args.stable_pretraining, STABLE_PRETRAINING_COMMIT)

    torch.set_default_dtype(torch.float64)
    torch.Tensor.float = torch.Tensor.double
    study = Study(Path(__file__).parent)
    second_sigreg, combine = load_independent_code(args.stable_pretraining)
    rows: list[dict[str, Any]] = []
    for arm in study.plan.tuned_arms:
        rows += compare_training(arm, study.plan.confirm_epochs, args.lejepa, combine)
        rows += compare_crops(arm, args.images)
        rows += compare_sigreg(arm, second_sigreg)
    for row in rows:
        gap = relative_gap(row["ours"], row["reference"])
        mark = "ok" if gap <= study.plan.tolerances[row["part"]] else "OFF"
        print(
            f"{mark:<4}{row['part']:<10}{row['name']:<48}{row['ours']:<14.7g}"
            f"{row['reference']:<14.7g}{gap:.1e}"
        )
    if args.rows:
        args.rows.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.save:
        write_match(
            study,
            rows,
            command="uv run studies/lejepa-imagenette/compare.py --lejepa LEJEPA "
            "--stable_pretraining STABLE_PRETRAINING --images IMAGENETTE_320",
            reference=f"https://github.com/rbalestr-lab/lejepa at {LEJEPA_COMMIT}",
            differences=DIFFERENCES,
            not_checked=NOT_CHECKED,
        )


if __name__ == "__main__":
    main()
