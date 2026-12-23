#!/usr/bin/env bash
# Time the paper's I-JEPA ViT-B/16 run on this machine, on the original Imagenette photos.
#
# Usage: scripts/time_ijepa.sh [ARGUMENT...]
# The arguments go to benchmarks/time_ijepa.py. Results appear in $RESULTS_DIR (default: results).
# It needs an NVIDIA GPU and stops without one, before it downloads anything. To try the timing on a
# CPU, run benchmarks/time_ijepa.py with a small --batch_size and --steps.
set -euo pipefail

results=${RESULTS_DIR:-results}
mkdir -p "$results"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$results/machine.csv"
bash "$(dirname "$0")/fetch_imagenette.sh" full
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm --format=csv --loop=5 \
    >"$results/gpu.csv" &
trap 'kill $!' EXIT

uv run --no-sync python benchmarks/time_ijepa.py data/imagenette2 "$results/timing.json" "$@" \
    2>&1 | tee "$results/timing.log"
