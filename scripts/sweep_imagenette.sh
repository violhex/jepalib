#!/usr/bin/env bash
# Search for good LeJEPA settings on Imagenette, ranked on training images set aside for that.
#
# Usage: scripts/sweep_imagenette.sh TRIALS EPOCHS [JEPALIB_FLAG...]
# Trains in $PRECISION (default: bf16). Finished files appear in $RESULTS_DIR (default: results).
set -euo pipefail

trials=$1
epochs=$2
shift 2
results=${RESULTS_DIR:-results}
source=data/imagenette2-320
data=data/imagenette_dev
name=lejepa_sweep
mkdir -p data work_dir "$results"

# Two sweeps here would mix their trials, and an earlier export would pass for a new one.
exec 9>"work_dir/$name.lock"
if ! flock --nonblock 9; then
    echo "another sweep is running in $PWD" >&2
    exit 1
fi
exec 8<"$results"
if ! flock --nonblock 8; then
    echo "another sweep is writing to $results" >&2
    exit 1
fi

uv sync --frozen --no-dev --extra tune --no-progress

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

# From here on this sweep replaces the earlier one.
rm -f "$results"/{sweep.json,sweep_dataset.json,finished_trials.jsonl,"$name.log",gpu.csv}

bash "$(dirname "$0")/fetch_imagenette.sh" 320
if [[ ! -f $data/dataset.json ]]; then
    rm -rf "$data" "$data.part"
    uv run --no-sync jepalib prepare "$source" --output "$data.part" --dev_images_per_class 150
    mv "$data.part" "$data"
fi
uv run --no-sync python scripts/describe_images.py "$data" | tee "$results/sweep_dataset.json"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
    >"$results/gpu.csv" 8<&- 9>&- &
gpu_log=$!
trap 'kill "$gpu_log" || true' EXIT

# The sweep writes down every trial as it finishes. The link puts that straight into the results,
# so nothing is lost if this script is killed.
mkdir -p "work_dir/$name"
if [[ ! $results -ef work_dir/$name ]]; then
    ln -sfn "$(realpath "$results")/finished_trials.jsonl" "work_dir/$name/finished_trials.jsonl"
fi

ACCELERATE_MIXED_PRECISION=${PRECISION:-bf16} uv run --no-sync jepalib sweep lejepa "${flags[@]}" \
    2>&1 | tr '\r' '\n' | tee "$results/$name.log"

if ! { cp "work_dir/$name/sweep.json" "$results/sweep.json.part" &&
    mv "$results/sweep.json.part" "$results/sweep.json"; }; then
    echo "could not write $results/sweep.json, its content is:" >&2
    cat "work_dir/$name/sweep.json" >&2
    exit 1
fi
