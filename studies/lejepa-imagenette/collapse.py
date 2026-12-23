"""Measures what the short test shows for an encoder that collapses, to set its limits.

The first short test missed a limit on the effective rank that was a guess: no collapsed encoder
had ever been measured this way. This trains the settings of the tuned arm without SIGReg, the part
of LeJEPA that prevents collapse, with the function, images, and epochs of the short test.

The rule was fixed before the first run: each limit of the plan becomes 1.5 times the highest value
that any untrained or collapsed encoder reaches here. If the healthy encoder of the short test does
not get above that, three epochs are too few to tell, and the short test needs more of them.
"""

import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from jepalib import get_recipe
from jepalib.cli import build_parser, config_from_args
from jepalib.data import preload_workers
from jepalib.evaluation import KNNConfig
from jepalib.study.gate import read_plan
from jepalib.study.runner import describe_data, train_and_score
from jepalib.training import TrainingConfig

LIMITS = {"min_embedding_std": "embedding_std", "min_effective_rank": "effective_rank"}
FACTOR = 1.5


def main() -> None:
    """Train without SIGReg, and write the scores and the limits that follow from them."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--path_to_data", type=Path, required=True)
    parser.add_argument("--working_directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    plan = read_plan(Path(__file__).with_name("plan.json"))
    arm = plan.tuned_arms[0]
    recipe = get_recipe(arm.variant)
    flags = [*arm.flags, "--sigreg_weight", "0", "--num_workers", str(args.num_workers)]
    flags += ["--path_to_data", str(args.path_to_data), "--experiment_name", "collapse"]
    flags += ["--working_directory", str(args.working_directory)]
    parsed = build_parser().parse_args(["train", arm.variant, *flags])
    model_config = recipe.config_from_args(parsed)
    config = replace(config_from_args(TrainingConfig, parsed), epochs=plan.short_epochs)
    count = plan.scored_per_class
    knn_config = KNNConfig(
        val_split="dev",
        train_images_per_class=count["train"],
        val_images_per_class=count["dev"],
    )

    preload_workers()
    runs = []
    for seed in args.seeds:
        seeded = replace(config, seed=seed, experiment_name=f"collapse/seed_{seed}")
        runs.append(train_and_score(recipe, model_config, seeded, knn_config))
    limits = {
        limit: FACTOR * max(run[state][name] for run in runs for state in ("untrained", "trained"))
        for limit, name in LIMITS.items()
    }
    record = {"data": describe_data(args.path_to_data), "flags": flags, "runs": runs} | limits
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(limits))


if __name__ == "__main__":
    main()
