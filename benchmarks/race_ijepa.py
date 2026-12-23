"""Train I-JEPA with Meta's own code and with this package, each on its own, and compare the scores.

`match_ijepa.py` feeds both the same batches, so it cannot notice a difference in how they load,
shuffle and mask images over a long run. Here each one trains from its own random start on its own
random batches, several times, in mixed precision. Both get the same settings, and the same probes
score all models. Two equal implementations should differ by no more than their seeds do.

    git clone https://github.com/facebookresearch/ijepa
    bash scripts/fetch_imagenette.sh 320
    uv run python benchmarks/race_ijepa.py ijepa data/imagenette2-320 work_dir/race

Finished runs are kept, so the same command continues after a stop. A folder holds runs of one
setup: the script stops if the settings, the images, either code or the kind of device changed. The
scores say nothing about the paper's: those need ImageNet-1K. Meta's code is licensed for
non-commercial use (CC BY-NC 4.0).
"""

import hashlib
import json
import logging
import os
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, cast

import torch
from accelerate.utils import set_seed
from match_ijepa import import_official, official_arguments, single_process_group

from jepalib.benchmark.runner import digest_code
from jepalib.evaluation import FeatureConfig, KNNConfig, evaluate_knn, evaluate_linear
from jepalib.logs import configure_logging
from jepalib.nn import TransformerConfig
from jepalib.training import TrainingConfig, train
from jepalib.variants.ijepa import IJEPA, IJEPAConfig, IJEPARecipe, load_official_checkpoint

logger = logging.getLogger("jepalib.race_ijepa")

CODES = ("meta", "jepalib")


def train_official(source: Path, config: TrainingConfig, model: str) -> IJEPA:
    """Train with Meta's code.

    Args:
        source: Clone of Meta's repository.
        config: Configuration of the run.
        model: Meta's name of the encoder.

    Returns:
        The trained model, in this package's format.
    """
    official = import_official(source, "src.train")
    set_seed(cast(int, config.seed))
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.run_dir / "rendezvous").unlink(missing_ok=True)
    arguments = official_arguments(
        config, model, config.run_dir, bfloat16=torch.cuda.is_available()
    )
    with single_process_group(config.run_dir):
        official.main(arguments)
    return load_official_checkpoint(config.run_dir / "jepa-latest.pth.tar")


def digest_images(data: Path) -> str:
    """Hash the names and sizes of the images that a run trains on and is scored with.

    Args:
        data: Folder with a train and a val folder of images by class.

    Returns:
        A short hash.
    """
    digest = hashlib.sha256()
    for split in ("train", "val"):
        for path in sorted((data / split).rglob("*")):
            if path.is_file():
                name = path.relative_to(data).as_posix()
                digest.update(f"{name}\0{path.stat().st_size}\0".encode())
    return digest.hexdigest()[:12]


def score(model: IJEPA, data: Path, workers: int, samples: dict[str, int]) -> dict[str, float]:
    """Score frozen features on the validation images, then free the GPU for the next run.

    Args:
        model: Model to score.
        data: Folder with a train and a val folder of images by class.
        workers: Number of data loading processes.
        samples: Images per class of both splits.

    Returns:
        The accuracy of each probe.
    """
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    recipe = IJEPARecipe()
    options: Any = {"num_workers": workers}
    knn = evaluate_knn(model, recipe, model.config, data, KNNConfig(**samples), **options)
    linear = evaluate_linear(
        model, recipe, model.config, data, feature_config=FeatureConfig(**samples), **options
    )
    model.cpu()
    return {"knn": knn.top1, "linear": linear.top1}


def main(argv: Sequence[str] | None = None) -> None:
    """Run the comparison.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Clone of github.com/facebookresearch/ijepa")
    parser.add_argument("data", type=Path, help="Folder with train and val folders")
    parser.add_argument("output", type=Path, help="Folder for the runs and scores")
    parser.add_argument("--model", default="vit_small", help="Meta's name of the encoder")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--train_images", type=int, default=2000, help="Per class, for the probes")
    parser.add_argument("--val_images", type=int, default=1000, help="Per class, for the probes")
    args = parser.parse_args(argv)
    configure_logging()
    if len(set(args.seeds)) < len(args.seeds):
        parser.error("--seeds must all be different")
    if torch.cuda.is_available():
        os.environ["ACCELERATE_MIXED_PRECISION"] = "bf16"

    samples = {
        "train_images_per_class": args.train_images,
        "val_images_per_class": args.val_images,
    }
    claim_folder(
        args.output,
        {
            **{name: getattr(args, name) for name in ("model", "epochs", "batch_size")},
            **samples,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "images": digest_images(args.data),
            "meta_code": digest_code(args.source / "src"),
            "jepalib_code": digest_code(),
            "scripts": digest_code(Path(__file__).parent),
        },
    )

    scores: dict[str, list[dict[str, float]]] = {code: [] for code in CODES}
    untrained = score(
        build_untrained(args.source, args.model), args.data, args.num_workers, samples
    )
    logger.info("untrained: %s", untrained)
    for seed, code in product(args.seeds, CODES):
        path = args.output / f"{code}_seed{seed}.json"
        if path.exists():
            scores[code].append(json.loads(path.read_text()))
            continue

        config = TrainingConfig(
            experiment_name=path.stem,
            path_to_data=args.data,
            working_directory=args.output,
            epochs=args.epochs,
            per_gpu_batch_size=args.batch_size,
            num_workers=args.num_workers,
            save_checkpoint_interval=args.epochs,
            seed=seed,
        )
        if code == "meta":
            model = train_official(args.source, config, args.model)
        else:
            model_config = load_config(args.output / f"meta_seed{seed}")
            model = cast(IJEPA, train(IJEPARecipe(), model_config, config))
        result = score(model, args.data, args.num_workers, samples)
        logger.info("%s, seed %d: %s", code, seed, result)
        unfinished = path.with_suffix(".part")
        unfinished.write_text(json.dumps(result, indent=2))
        unfinished.replace(path)
        scores[code].append(result)

    for probe in ("knn", "linear"):
        columns = {code: [100 * run[probe] for run in scores[code]] for code in CODES}
        for code, values in columns.items():
            spread = stdev(values) if len(values) > 1 else float("nan")
            logger.info("%s, %s: %.1f%% (seeds vary by %.1f)", probe, code, fmean(values), spread)
        gap = fmean(columns["jepalib"]) - fmean(columns["meta"])
        logger.info("%s: jepalib is %+.1f points from Meta's code", probe, gap)


def claim_folder(folder: Path, setup: dict[str, Any]) -> None:
    """Reserve a folder for runs of one setup, before anything is trained.

    Args:
        folder: Folder for the runs and scores.
        setup: Everything that has to be the same for all runs in the folder.

    Raises:
        ValueError: If the folder holds runs of another setup.
    """
    path = folder / "setup.json"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(setup, indent=2))
        return
    saved = json.loads(path.read_text())
    changed = [name for name in setup if saved.get(name) != setup[name]]
    if changed:
        raise ValueError(f"{folder} holds runs with another {', '.join(changed)}, use a new folder")


def build_untrained(source: Path, model: str) -> IJEPA:
    """Build a model with random weights, to score before anything is trained.

    Its scores are the floor that training has to beat, and scoring it first shows that the probes
    work on this data before hours of training depend on them.

    Args:
        source: Clone of Meta's repository.
        model: Meta's name of the encoder.

    Returns:
        The model.
    """
    encoder = import_official(source, "src.models.vision_transformer").__dict__[model]()
    config = IJEPAConfig(
        encoder=TransformerConfig(
            embed_dim=encoder.embed_dim,
            depth=len(encoder.blocks),
            num_heads=encoder.num_heads,
            mlp_ratio=encoder.blocks[0].mlp.fc1.out_features / encoder.embed_dim,
        )
    )
    set_seed(0)
    return IJEPA(config)


def load_config(folder: Path) -> Any:
    """Read the architecture that Meta's code trained.

    Args:
        folder: Folder of a finished run of Meta's code.

    Returns:
        The configuration of the same model in this package.
    """
    return load_official_checkpoint(folder / "jepa-latest.pth.tar").config


if __name__ == "__main__":
    main()
