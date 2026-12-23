#!/usr/bin/env bash
# Measure an encoder that collapses, to set the limits of a study's short test on Imagenette.
#
# Usage: scripts/collapse_imagenette.sh STUDY
# Runs STUDY/collapse.py on the images of the short test. The scores appear in
# $RESULTS_DIR/collapse.json (default: results).
set -euo pipefail

study=$1
results=${RESULTS_DIR:-results}
tuning=data/imagenette_dev
mkdir -p data work_dir "$results"

uv sync --frozen --no-dev --no-progress
bash "$(dirname "$0")/fetch_imagenette.sh" 320
if [[ ! -f $tuning/dataset.json ]]; then
    rm -rf "$tuning"
    uv run --no-sync jepalib prepare data/imagenette2-320 --output "$tuning" \
        --dev_images_per_class 150
fi

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

ACCELERATE_MIXED_PRECISION=${PRECISION:-bf16} uv run --no-sync python "$study/collapse.py" \
    --path_to_data "$tuning" --working_directory work_dir --output "$results/collapse.json" \
    --num_workers "$workers" 2>&1 | tr '\r' '\n' | tee "$results/collapse.log"
