#!/usr/bin/env bash
# Run the shared benchmark for one variant, one seed after another.
#
# Usage: scripts/benchmark.sh VARIANT SEED...
# Reads a folder written by `jepalib prepare` from $DATA_DIR (default: $DATASET_DIR/imagenet100).
# PROTOCOL=smoke tries the script on Imagenette without a GPU.
# Finished files appear in $RESULTS_DIR (default: results).
set -euo pipefail

variant=$1
shift
data=${DATA_DIR:-${DATASET_DIR:-data}/imagenet100}
results=${RESULTS_DIR:-results}
protocol=${PROTOCOL:-imagenet100}
run=work_dir/$variant
mkdir -p "$results/$variant"

if [[ ! -f $data/dataset.json ]]; then
    echo "$data is not a prepared dataset" >&2
    exit 1
fi

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

df -h /dev/shm .
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
        >"$results/gpu.csv" &
    trap 'kill $!' EXIT
fi

for seed in "$@"; do
    uv run --no-sync accelerate launch --num_processes 1 --num_machines 1 --dynamo_backend no \
        --mixed_precision bf16 -m jepalib benchmark "$protocol" "$variant" \
        --experiment_name "$variant" \
        --path_to_data "$data" \
        --working_directory work_dir \
        --save_checkpoint_interval 20 \
        --num_workers "$workers" \
        --seeds "$seed" 2>&1 | stdbuf -oL tr '\r' '\n' | tee "$results/${variant}_seed$seed.log"

    last=$(find "$run/seed_$seed" -maxdepth 1 -name 'checkpoint_*' | sort -V | tail -n 1)
    keep=$results/$variant/seed_$seed
    mkdir -p "$keep/$(basename "$last")"
    cp "$run/seed_$seed/config.json" "$run/seed_$seed/result.json" "$keep/"
    cp "$last/model.safetensors" "$keep/$(basename "$last")/"
    cp "$run/plan.json" "$results/$variant/"
done

uv run --no-sync jepalib compare "$results/$variant" | tee "$results/$variant.md"
