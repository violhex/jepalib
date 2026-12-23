#!/usr/bin/env bash
# Run one step of a study on Imagenette, with the settings of its plan.
#
# Usage: scripts/study_imagenette.sh STUDY STEP
# The short test and the sweep use a dev split taken out of the training images. The confirmation
# trains on all of them. The rescoring loads the models in $UPLOAD_DIR and needs both.
# The evidence appears in $RESULTS_DIR (default: results).
set -euo pipefail

study=$1
step=$2
results=${RESULTS_DIR:-results}
source=data/imagenette2-320
mkdir -p data work_dir "$results"

uv sync --frozen --no-dev --extra tune --no-progress
uv run --no-sync jepalib study check "$study" "$step"

if [[ ! -d $source ]]; then
    curl -fsSL --retry 5 https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz | tar -xz -C data
fi
tuning=data/imagenette_dev
if [[ $step != confirm && ! -d $tuning ]]; then
    uv run --no-sync jepalib prepare "$source" --output "$tuning" --dev_images_per_class 150
fi
case $step in
    confirm) inputs=(--path_to_data "$source") ;;
    rescore) inputs=(--path_to_data "$source" --tuning_data "$tuning" --models "$UPLOAD_DIR") ;;
    *) inputs=(--path_to_data "$tuning") ;;
esac

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv --loop=10 \
        >"$results/gpu.csv" &
fi
if [[ $step == sweep ]]; then
    while sleep 60; do
        find work_dir -name result.json -size +0 -exec cat {} + \
            >"$results/finished_trials.jsonl" 2>/dev/null || true
    done &
fi

ACCELERATE_MIXED_PRECISION=${PRECISION:-bf16} uv run --no-sync jepalib study run "$study" "$step" \
    "${inputs[@]}" --working_directory work_dir --output "$results" \
    --num_workers "$workers" 2>&1 | tr '\r' '\n' | tee "$results/$step.log"
