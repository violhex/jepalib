#!/usr/bin/env bash
# Run the authors' own LeJEPA on Imagenette for its full 800 epochs, unchanged.
#
# Usage: scripts/original_lejepa.sh
# Needs a GPU with 80 GB or more. Everything appears in $RESULTS_DIR (default: results).
# To continue an interrupted run, put its results into $UPLOAD_DIR.
set -euo pipefail

results=${RESULTS_DIR:-results}
mkdir -p "$results"
if [[ -n ${UPLOAD_DIR:-} && -d $UPLOAD_DIR ]]; then
    cp -r "$UPLOAD_DIR/." "$results/"
fi

df -h /dev/shm
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
    >>"$results/gpu.csv" &
trap 'kill $!' EXIT

HF_DATASETS_TRUST_REMOTE_CODE=1 uv run --no-project originals/lejepa_imagenette/authors.py \
    --output "$results" 2>&1 | tr '\r' '\n' | grep --line-buffered -v '%|' | tee -a "$results/original.log"
