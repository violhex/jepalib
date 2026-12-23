# /// script
# requires-python = ">=3.14"
# dependencies = ["jepalib", "timm==1.0.32"]
#
# [tool.uv.sources]
# jepalib = { path = "../..", editable = true }
# ///
"""Compare our LeJEPA with the authors' Imagenette example and with stable-pretraining.

Clone both repositories at the commits below and download the 160 px Imagenette. Then:

    uv run studies/lejepa-imagenette/compare.py --lejepa ../lejepa \
        --stable_pretraining ../stable-pretraining --images ../imagenette2-160

Both models start from the same weights and see the same batches and SIGReg directions. They run in
double precision: some gradients are zero in exact arithmetic, such as those of biases before a
BatchNorm, and AdamW turns their rounding errors into full steps. The authors'
code is run from their repository, none of it is copied here. Add --save to write match.json, or
--rows FILE to write the numbers for `jepalib study form ... match_review --rerun FILE`.
"""

import json
import re
import subprocess
import sys
from argparse import ArgumentParser
from collections.abc import Iterator
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

import timm
import torch
from PIL import Image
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
    "The authors train for 800 epochs, the plan has fewer",
    "The sweep changes the learning rate, warmup, SIGReg weight and stochastic depth on purpose",
    "The authors read the 160 px images from Hugging Face, we read the archive of fast.ai",
    "stable-pretraining adds SIGReg to the prediction loss instead of weighting both, and pools "
    "all views into one batch for it, so only the statistic itself is compared",
]
NOT_CHECKED = [
    "bfloat16 on a GPU, where the authors also use a gradient scaler",
    "Stochastic depth, which is switched off here because its random draws differ",
    "More than 4 optimizer steps",
    "The relative gap of gradients below a millionth of the total, which are rounding noise",
]


def load_authors_code(root: Path) -> dict[str, Any]:
    """Load the classes of the authors' example without its training script.

    Args:
        root: Clone of the LeJEPA repository.

    Returns:
        The SIGReg and ViTEncoder classes, and the augmentation.
    """
    text = (root / "MINIMAL.md").read_text(encoding="utf-8")
    code = "\n".join(re.findall(r"```python\n(.*?)```", text, re.DOTALL))
    names: dict[str, Any] = {
        "torch": torch,
        "nn": nn,
        "F": functional,
        "timm": timm,
        "MLP": MLP,
        "v2": v2,
    }
    for name in ("SIGReg", "ViTEncoder"):
        found = re.search(rf"^class {name}.*?(?=^class |^@hydra)", code, re.DOTALL | re.MULTILINE)
        assert found is not None
        exec(found[0].replace('"cuda"', '"cpu"'), names)
    found = re.search(r"self\.aug = (v2\.Compose\(.*?\n        \))", code, re.DOTALL)
    assert found is not None
    names["aug"] = eval(found[1], names)
    return names


def load_independent_sigreg(root: Path) -> Any:
    """Load the SIGReg of stable-pretraining without the rest of the library.

    Args:
        root: Clone of the stable-pretraining repository.

    Returns:
        The SlicedEppsPulley class.
    """
    single = ModuleType("stable_pretraining.utils")
    helpers: Any = ModuleType("distributed")
    helpers.all_reduce = lambda value, op: value
    helpers.get_world_size = lambda: 1
    helpers.is_dist_avail_and_initialized = lambda: False
    single.distributed = helpers  # ty: ignore[unresolved-attribute]
    sys.modules["stable_pretraining"] = ModuleType("stable_pretraining")
    sys.modules["stable_pretraining.utils"] = single
    path = root / "stable_pretraining" / "methods" / "lejepa" / "modules.py"
    spec = spec_from_file_location("independent_sigreg", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SlicedEppsPulley


def pair_parameters(theirs: Any, ours: Any) -> Iterator[tuple[Tensor, Tensor]]:
    """Match the parameters of both models.

    Args:
        theirs: Model of the authors.
        ours: Our model with a class token.

    Yields:
        Pairs of parameters, all but the position embeddings.
    """
    backbone, encoder = theirs.backbone, ours.encoder
    yield backbone.cls_token, encoder.class_token
    for left, right in (
        (backbone.patch_embed.proj, encoder.patch_embed.proj),
        (backbone.norm, encoder.norm),
        (backbone.head, ours.class_head),
        (theirs.proj, ours.projector),
        *(
            (left.get_submodule(name), right.get_submodule(name))
            for left, right in zip(backbone.blocks, encoder.blocks, strict=True)
            for name in ("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.fc1", "mlp.fc2")
        ),
    ):
        yield from zip(left.parameters(), right.parameters(), strict=True)


def compare_training(arm: Any, authors: dict[str, Any]) -> list[dict[str, Any]]:
    """Take the same optimizer steps with both implementations.

    Args:
        arm: Arm of the study, whose flags configure our model.
        authors: Loaded code of the authors.

    Returns:
        Rows for the loss, the gradients, the schedule, and the initial weights.
    """
    folders = ["--experiment_name", "x", "--path_to_data", "x", "--working_directory", "x"]
    args = build_parser().parse_args(["train", arm.variant, *arm.flags, *folders])
    recipe = get_recipe(arm.variant)
    config: Any = recipe.config_from_args(args)
    training = config_from_args(TrainingConfig, args)
    if training.max_grad_norm is not None:
        raise SystemExit(f"arm {arm.name} clips gradients, which this comparison does not do")

    torch.manual_seed(0)
    theirs = authors["ViTEncoder"](proj_dim=config.projector.output_dim)
    ours: Any = recipe.build_model(config)
    pairs = list(pair_parameters(theirs, ours))
    counts = [
        sum(param.numel() for param in params)
        for params in (ours.trainable_parameters(), theirs.parameters())
    ]
    rows = [_row("inputs", "number of parameters", *counts)]
    spreads = [
        (right.std() / left.std()).item()
        for left, right in pairs
        if left.numel() > 1000 and left.std() > 0
    ]
    rows += [
        _row("inputs", "narrowest initial weights, relative to theirs", min(spreads), 1.0),
        _row("inputs", "widest initial weights, relative to theirs", max(spreads), 1.0),
    ]
    with torch.no_grad():
        for left, right in pairs:
            right.copy_(left)
        ours.encoder.class_position.copy_(theirs.backbone.pos_embed[:, :1])
        ours.encoder.pos_embed.copy_(theirs.backbone.pos_embed[:, 1:])
    for module in (*theirs.modules(), *ours.modules()):
        if type(module).__name__ == "DropPath":
            for name in ("drop_prob", "p"):
                if hasattr(module, name):
                    setattr(module, name, 0.0)

    steps_per_epoch = 9469 // training.per_gpu_batch_size
    warmup, total = steps_per_epoch * training.warmup_epochs, steps_per_epoch * training.epochs
    their_optimizer = torch.optim.AdamW(theirs.parameters(), lr=2e-3, weight_decay=5e-2)
    our_optimizer = torch.optim.AdamW(
        ours.trainable_parameters(),
        lr=training.start_lr,
        betas=(0.9, training.adam_beta2),
        weight_decay=training.start_weight_decay,
    )
    scheduler = SequentialLR(
        their_optimizer,
        [
            LinearLR(their_optimizer, start_factor=0.01, total_iters=steps_per_epoch),
            CosineAnnealingLR(their_optimizer, T_max=total - steps_per_epoch, eta_min=1e-3),
        ],
        milestones=[steps_per_epoch],
    )
    sigreg = authors["SIGReg"]().double()
    draw, views = torch.randn, config.views.num_large
    for step in range(STEPS):
        batch = torch.randn(BATCH_SIZE, views, 3, config.image_size, config.image_size)
        _, projected = theirs(batch)
        directions = config.sigreg._directions(projected, step)
        torch.randn = lambda *shape, **options: directions.clone()  # noqa: B023
        penalty = sigreg(projected)
        torch.randn = draw
        distance = (projected.mean(0) - projected).square().mean()
        their_loss = penalty * 0.02 + distance * 0.98
        our_loss = ours(LeJEPABatch(batch, None))
        for optimizer, loss in ((their_optimizer, their_loss), (our_optimizer, our_loss)):
            optimizer.zero_grad()
            loss.backward()
        rows.append(_row("loss", f"loss at step {step}", our_loss.item(), their_loss.item()))
        rows += _compare_gradients(pairs, step)

        rate = learning_rate_at(
            step,
            warmup_steps=warmup,
            total_steps=total,
            start_lr=training.start_lr,
            peak_lr=training.learning_rate,
            final_lr=training.final_lr,
        )
        for group in our_optimizer.param_groups:
            group["lr"] = rate
        their_optimizer.step()
        our_optimizer.step()
        ours.on_step_end(step, total)
        rows.append(
            _row("schedule", f"LR at step {step}", rate, their_optimizer.param_groups[0]["lr"])
        )
        scheduler.step()
    for step in range(STEPS, total):
        if step % (total // 20) == 0 or step in (steps_per_epoch, total - 1):
            rate = learning_rate_at(
                step,
                warmup_steps=warmup,
                total_steps=total,
                start_lr=training.start_lr,
                peak_lr=training.learning_rate,
                final_lr=training.final_lr,
            )
            rows.append(
                _row("schedule", f"LR at step {step}", rate, their_optimizer.param_groups[0]["lr"])
            )
        their_optimizer.zero_grad()
        their_optimizer.step()
        scheduler.step()
    decay = their_optimizer.param_groups[0]["weight_decay"]
    rows.append(_row("schedule", "first weight decay", training.start_weight_decay, decay))
    rows.append(_row("schedule", "last weight decay", training.final_weight_decay, decay))
    return [{**row, "arm": arm.name, "against": "official_code"} for row in rows]


def compare_crops(arm: Any, authors: dict[str, Any], images: Path) -> list[dict[str, Any]]:
    """Compare the statistics of random crops.

    Args:
        arm: Arm of the study, whose flags configure our crops.
        authors: Loaded code of the authors.
        images: The 160 px Imagenette.

    Returns:
        One row per statistic.
    """
    folders = ["--experiment_name", "x", "--path_to_data", "x", "--working_directory", "x"]
    args = build_parser().parse_args(["train", arm.variant, *arm.flags, *folders])
    config: Any = get_recipe(arm.variant).config_from_args(args)
    files = sorted((images / "train").glob("*/*"))
    pictures = [
        Image.open(path).convert("RGB") for path in files[:: max(1, len(files) // CROP_IMAGES)]
    ]
    measured = []
    for transform in (MultiCrop(config.image_size, config.views).large, authors["aug"]):
        torch.manual_seed(0)
        crops = torch.stack([transform(item) for item in pictures for _ in range(CROPS_PER_IMAGE)])
        edges = (crops[..., 1:] - crops[..., :-1]).abs().mean()
        measured.append(
            {
                "crop contrast": crops.std((2, 3)).mean().item(),
                "crop detail": edges.item(),
                "spread of crop brightness": crops.mean((1, 2, 3)).std().item(),
                "crop second moment": crops.square().mean().item(),
            }
        )
    ours, theirs = measured
    return [
        {**_row("inputs", name, ours[name], theirs[name])}
        | {"arm": arm.name, "against": "official_code"}
        for name in ours
    ]


def compare_sigreg(arm: Any, independent: Any) -> list[dict[str, Any]]:
    """Compare SIGReg with a second implementation, on the same directions.

    Args:
        arm: Arm of the study, whose flags configure our SIGReg.
        independent: The SlicedEppsPulley class of stable-pretraining.

    Returns:
        A row for the value and one for the size of its gradient.
    """
    folders = ["--experiment_name", "x", "--path_to_data", "x", "--working_directory", "x"]
    args = build_parser().parse_args(["train", arm.variant, *arm.flags, *folders])
    config: Any = get_recipe(arm.variant).config_from_args(args)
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
    authors = load_authors_code(args.lejepa)
    independent = load_independent_sigreg(args.stable_pretraining)
    rows: list[dict[str, Any]] = []
    for arm in study.plan.tuned_arms:
        rows += compare_training(arm, authors)
        rows += compare_crops(arm, authors, args.images)
        rows += compare_sigreg(arm, independent)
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
            "--stable_pretraining STABLE_PRETRAINING --images IMAGENETTE_160",
            reference=f"https://github.com/rbalestr-lab/lejepa at {LEJEPA_COMMIT}, MINIMAL.md",
            differences=DIFFERENCES,
            not_checked=NOT_CHECKED,
        )


if __name__ == "__main__":
    main()
