#!/usr/bin/env bash
# Train LeJEPA on Imagenette and score it before and after.
#
# Usage: scripts/imagenette.sh EPOCHS SEED... [-- JEPALIB_FLAG...]
# Trains on the images of $TRAIN_SIZE pixels (default: 320) and always scores on 320.
# Finished files appear in $RESULTS_DIR (default: results).
set -euo pipefail

epochs=$1
shift
seeds=()
while (($#)) && [[ $1 != -- ]]; do
    seeds+=("$1")
    shift
done
if (($#)); then shift; fi
results=${RESULTS_DIR:-results}
data=data/imagenette2-320
train_data=data/imagenette2-${TRAIN_SIZE:-320}
model=(--img_size 128 --patch_size 8 --small_crop_size 48 --encoder_embed_dim 384 --encoder_num_heads 6)
mkdir -p data work_dir "$results"

for folder in "$data" "$train_data"; do
    if [[ ! -d $folder ]]; then
        url=https://s3.amazonaws.com/fast-ai-imageclas/$(basename "$folder").tgz
        curl -fsSL --retry 5 "$url" | tar -xz -C data
    fi
done
uv run --no-sync python scripts/describe_images.py "$train_data" | tee "$results/dataset.json"

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

# Score a checkpoint on 100 + 50 images per class, then on all images.
score() {
    uv run --no-sync jepalib evaluate "$1" --path_to_data "$data" --num_workers "$workers" \
        2>&1 | tee "$results/$2.log"
    uv run --no-sync jepalib evaluate "$1" --path_to_data "$data" --num_workers "$workers" \
        --train_images_per_class 2000 --val_images_per_class 1000 2>&1 | tee "$results/$2_all.log"
}

df -h /dev/shm
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
    >"$results/gpu.csv" &
trap 'kill $!' EXIT

for seed in "${seeds[@]}"; do
    name=lejepa_seed$seed
    uv run --no-sync python - "$name" "$seed" "${model[@]}" "$@" <<'PYTHON'
import sys
from pathlib import Path

from accelerate.utils import set_seed

import jepalib
from jepalib.cli import build_parser
from jepalib.training import save_model

name, seed, *flags = sys.argv[1:]
required = ["--experiment_name", name, "--path_to_data", "data", "--working_directory", "work_dir"]
recipe = jepalib.get_recipe("lejepa")
config = recipe.config_from_args(build_parser().parse_args(["train", "lejepa", *required, *flags]))
set_seed(int(seed))
save_model(recipe.build_model(config), "lejepa", config, Path("work_dir", f"{name}_untrained"), "initial")
PYTHON
    score "work_dir/${name}_untrained/initial" "${name}_untrained"

    uv run --no-sync accelerate launch --num_processes 1 --num_machines 1 --dynamo_backend no \
        --mixed_precision bf16 -m jepalib train lejepa \
        --experiment_name "$name" \
        --path_to_data "$train_data" \
        --working_directory work_dir \
        "${model[@]}" \
        --checkpoint_activations \
        --per_gpu_batch_size 256 \
        --epochs "$epochs" \
        --save_checkpoint_interval "$epochs" \
        --num_workers "$workers" \
        --seed "$seed" "$@" 2>&1 | tr '\r' '\n' | tee "$results/$name.log"

    checkpoint=checkpoint_$((epochs - 1))
    score "work_dir/$name/$checkpoint" "${name}_eval"

    mkdir -p "work_dir/keep/$checkpoint"
    cp "work_dir/$name/config.json" work_dir/keep/
    cp "work_dir/$name/$checkpoint/model.safetensors" "work_dir/keep/$checkpoint/"
    mv work_dir/keep "$results/$name"
done
