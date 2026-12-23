#!/usr/bin/env bash
# Score trained models on Imagenette, with the default 100 + 50 images per class and with all.
#
# Usage: scripts/score.sh
# Every run folder in $UPLOAD_DIR needs its config.json and checkpoint folders.
# Logs land in $RESULTS_DIR/runs/<run>/<checkpoint>/.
set -euo pipefail

results=${RESULTS_DIR:-results}
data=data/imagenette2-320
mkdir -p data "$results"

if [[ ! -d $data ]]; then
    curl -fsSL --retry 5 https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz | tar -xz -C data
fi
uv run --no-sync python scripts/describe_images.py "$data" | tee "$results/dataset.json"

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

for weights in "$UPLOAD_DIR"/*/*/model.safetensors; do
    checkpoint=$(dirname "$weights")
    logs="$results/runs/$(basename "$(dirname "$checkpoint")")/$(basename "$checkpoint")"
    mkdir -p "$logs"
    uv run --no-sync jepalib evaluate "$checkpoint" --path_to_data "$data" \
        --num_workers "$workers" 2>&1 | tee "$logs/default.log"
    uv run --no-sync jepalib evaluate "$checkpoint" --path_to_data "$data" \
        --num_workers "$workers" --train_images_per_class 2000 --val_images_per_class 1000 \
        2>&1 | tee "$logs/all.log"
done
