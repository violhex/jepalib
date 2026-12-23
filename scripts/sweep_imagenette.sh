#!/usr/bin/env bash
# Search for good LeJEPA settings on Imagenette, ranked on training images set aside for that.
#
# Usage: scripts/sweep_imagenette.sh TRIALS EPOCHS [JEPALIB_FLAG...]
# Finished files appear in $RESULTS_DIR (default: results).
set -euo pipefail

trials=$1
epochs=$2
shift 2
results=${RESULTS_DIR:-results}
source=data/imagenette2-320
data=data/imagenette_dev
name=lejepa_sweep
mkdir -p data work_dir "$results"

uv sync --frozen --no-dev --extra tune --no-progress
bash "$(dirname "$0")/fetch_imagenette.sh" 320
if [[ ! -f $data/dataset.json ]]; then
    rm -rf "$data" "$data.part"
    uv run --no-sync jepalib prepare "$source" --output "$data.part" --dev_images_per_class 150
    mv "$data.part" "$data"
fi
uv run --no-sync python scripts/describe_images.py "$data" | tee "$results/dataset.json"

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

# The script relies on these values, so extra flags must not change them.
fixed=(--experiment_name "$name" --path_to_data "$data" --working_directory work_dir
    --epochs "$epochs" --num_trials "$trials" --val_split dev)
flags=("${fixed[@]}" --img_size 128 --patch_size 8 --small_crop_size 48
    --encoder_embed_dim 384 --encoder_num_heads 6 --checkpoint_activations
    --per_gpu_batch_size 256 --save_checkpoint_interval "$epochs"
    --num_workers "$workers" --cpus_per_trial "$workers" --seed 0 --seeds 1
    --train_images_per_class 2000 --val_images_per_class 150 "$@")
uv run --no-sync python scripts/check_flags.py $((${#fixed[@]} / 2)) sweep lejepa "${flags[@]}"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
    >"$results/gpu.csv" &
gpu_log=$!

# Collect the trials that finished since this sweep started.
started=work_dir/$name.started
touch "$started"
collect() {
    find "work_dir/$name/ray" -name result.json -size +0 -newer "$started" -exec cat {} + \
        >"$results/finished_trials.jsonl" 2>/dev/null || true
}
while sleep 60; do collect; done &
collector=$!
finish() {
    kill "$gpu_log" "$collector" || true
    wait "$collector" 2>/dev/null || true
    collect
}
trap finish EXIT

ACCELERATE_MIXED_PRECISION=${PRECISION:-bf16} uv run --no-sync jepalib sweep lejepa "${flags[@]}" \
    2>&1 | tr '\r' '\n' | tee "$results/$name.log"

cp "work_dir/$name/sweep.json" "$results/"
if [[ -f work_dir/$name/sweep_trials.json ]]; then
    cp "work_dir/$name/sweep_trials.json" "$results/"
fi
