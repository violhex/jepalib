#!/usr/bin/env bash
# Train LeJEPA on Imagenette and score it before and after.
#
# Usage: scripts/imagenette.sh EPOCHS SEED...
# Finished files appear in $RESULTS_DIR (default: results).
set -euo pipefail

epochs=$1
shift
results=${RESULTS_DIR:-results}
data=data/imagenette2-160
mkdir -p data work_dir "$results"

if [[ ! -d $data ]]; then
    curl -fsSL --retry 5 https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz | tar -xz -C data
fi

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
    >"$results/gpu.csv" &
trap 'kill $!' EXIT

for seed in "$@"; do
    name=lejepa_seed$seed
    uv run --no-sync python - "$name" "$seed" <<'PYTHON'
import sys
from argparse import ArgumentParser
from pathlib import Path

from accelerate.utils import set_seed

import jepalib
from jepalib.training import save_model

name, seed = sys.argv[1:]
recipe = jepalib.get_recipe("lejepa")
parser = ArgumentParser()
recipe.add_arguments(parser)
flags = "--img_size 128 --patch_size 8 --small_crop_size 48 --encoder_embed_dim 384"
config = recipe.config_from_args(parser.parse_args([*flags.split(), "--encoder_num_heads", "6"]))
set_seed(int(seed), device_specific=True)
save_model(recipe.build_model(config), "lejepa", config, Path("work_dir", f"{name}_untrained"), "initial")
PYTHON
    uv run --no-sync jepalib evaluate "work_dir/${name}_untrained/initial" \
        --path_to_data "$data" --num_workers "$workers" 2>&1 | tee "$results/${name}_untrained.log"

    uv run --no-sync accelerate launch --num_processes 1 --num_machines 1 --dynamo_backend no \
        --mixed_precision bf16 -m jepalib train lejepa \
        --experiment_name "$name" \
        --path_to_data "$data" \
        --working_directory work_dir \
        --img_size 128 --patch_size 8 --small_crop_size 48 \
        --encoder_embed_dim 384 --encoder_num_heads 6 \
        --checkpoint_activations \
        --per_gpu_batch_size 256 \
        --epochs "$epochs" \
        --save_checkpoint_interval "$epochs" \
        --num_workers "$workers" \
        --seed "$seed" 2>&1 | tr '\r' '\n' | tee "$results/$name.log"

    checkpoint=checkpoint_$((epochs - 1))
    uv run --no-sync jepalib evaluate "work_dir/$name/$checkpoint" \
        --path_to_data "$data" --num_workers "$workers" 2>&1 | tee "$results/${name}_eval.log"

    mkdir -p "work_dir/keep/$checkpoint"
    cp "work_dir/$name/config.json" work_dir/keep/
    cp "work_dir/$name/$checkpoint/model.safetensors" "work_dir/keep/$checkpoint/"
    mv work_dir/keep "$results/$name"
done
