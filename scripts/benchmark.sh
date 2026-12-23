#!/usr/bin/env bash
# Run the shared benchmark for one variant, one seed after another.
#
# Usage: scripts/benchmark.sh VARIANT SEED...
# Reads a folder written by `jepalib prepare` from $DATA_DIR (default: $DATASET_DIR/imagenet100).
# The images of a batch depend on the number of loading processes, so it is always 24, whatever the
# machine, unless $WORKERS says otherwise.
# Continues an earlier run if $UPLOAD_DIR holds its plan.json and seed folders. $RESULTS_DIR must not
# hold a run of this variant then, so that two runs never mix. The files are linked, not copied, if
# both folders are on one disk. A failed step that was saved there stays behind.
# Only one run of a variant can use $RESULTS_DIR at a time.
# SAVE_FAILED_STEP=1 keeps the weights and training images of a step whose loss or gradient is not
# finite in the seed's folder. That is off by default, because datasets can forbid copies.
# PROTOCOL=smoke tries the script on Imagenette without a GPU.
# Everything goes to $RESULTS_DIR (default: results), so that checkpoints are copied away during the
# run. A seed that fails continues once from its last checkpoint. That repeats the same batches, so
# a second failure at the same step is a bug, and none points to the machine.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: scripts/benchmark.sh VARIANT SEED..." >&2
    exit 2
fi

variant=$1
shift
data=${DATA_DIR:-${DATASET_DIR:-data}/imagenet100}
results=${RESULTS_DIR:-results}
protocol=${PROTOCOL:-imagenet100}
run=$results/$variant
options=()
if [[ ${SAVE_FAILED_STEP:-} == 1 ]]; then
    options+=(--save_failed_step)
fi

if [[ ! -f $data/dataset.json ]]; then
    echo "$data is not a prepared dataset" >&2
    exit 1
fi

mkdir -p "$results"
exec 9>"$results/.$variant.lock"
if ! flock --nonblock 9; then
    echo "another benchmark of $variant is running in $results" >&2
    exit 1
fi

if [[ -n ${UPLOAD_DIR:-} ]]; then
    if [[ -e $run ]]; then
        echo "$run already exists, so the run in $UPLOAD_DIR cannot be continued there" >&2
        exit 1
    fi
    if [[ ! -f $UPLOAD_DIR/plan.json ]]; then
        echo "$UPLOAD_DIR holds no plan.json, so its settings are not known" >&2
        exit 1
    fi
    unfinished=$(mktemp -d "$(dirname "$results")/.import.XXXXXX")
    trap 'rm -rf "$unfinished"' EXIT
    mkdir "$unfinished/run"
    cp -rl "$UPLOAD_DIR"/* "$unfinished/run" 2>/dev/null || {
        rm -rf "$unfinished/run"
        mkdir "$unfinished/run"
        cp -r "$UPLOAD_DIR"/* "$unfinished/run"
    }
    find "$unfinished/run" -name "non_finite.*" -delete
    mv -T "$unfinished/run" "$run"
    rmdir "$unfinished"
    trap - EXIT
fi
mkdir -p "$run"

df -h /dev/shm .
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
        >"$results/gpu.csv" 9>&- &
    trap 'kill $!' EXIT
fi

train() {
    uv run --no-sync accelerate launch --num_processes 1 --num_machines 1 --dynamo_backend no \
        --mixed_precision bf16 -m jepalib benchmark "$protocol" "$variant" \
        --experiment_name "$variant" \
        --path_to_data "$data" \
        --working_directory "$results" \
        --save_checkpoint_interval 20 \
        "${options[@]}" \
        --num_workers "${WORKERS:-24}" \
        --seeds "$1" 2>&1 | stdbuf -oL tr '\r' '\n' | tee -a "$results/${variant}_seed$1.log"
}

for seed in "$@"; do
    train "$seed" || train "$seed"
done

uv run --no-sync jepalib compare "$run" | tee "$results/$variant.md"
