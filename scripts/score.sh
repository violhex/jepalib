#!/usr/bin/env bash
# Score trained models on Imagenette, with the default 100 + 50 images per class and with all.
#
# Usage: scripts/score.sh
# Every run folder in $UPLOAD_DIR needs its config.json and checkpoint folders. The scores of a
# checkpoint appear in $RESULTS_DIR/scores/RUN/CHECKPOINT (default: results/scores/...).
set -euo pipefail

results=${RESULTS_DIR:-results}
data=data/imagenette2-320
mkdir -p data "$results"

bash "$(dirname "$0")/fetch_imagenette.sh" 320
uv run --no-sync python scripts/describe_images.py "$data" | tee "$results/dataset.json"

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

shallow=$(find "$UPLOAD_DIR" -maxdepth 2 -name model.safetensors 2>/dev/null || true)
deep=$(find "$UPLOAD_DIR" -mindepth 4 -name model.safetensors 2>/dev/null || true)
if [[ -n $shallow$deep ]]; then
    printf 'not in RUN/CHECKPOINT, so it would not be scored:\n%s\n' "$shallow$deep" >&2
    exit 1
fi
for weights in "$UPLOAD_DIR"/*/*/model.safetensors; do
    if [[ ! -e $weights ]]; then
        echo "no checkpoints in $UPLOAD_DIR" >&2
        exit 1
    fi
    name=${weights#"$UPLOAD_DIR"/}
    if [[ $name == *[!A-Za-z0-9._/=+-]* ]]; then
        echo "rename $name: the scores use letters, digits and ._=+- only" >&2
        exit 1
    fi
done

for weights in "$UPLOAD_DIR"/*/*/model.safetensors; do
    checkpoint=$(dirname "$weights")
    scores=$results/scores/$(basename "$(dirname "$checkpoint")")/$(basename "$checkpoint")
    mkdir -p "$scores"
    uv run --no-sync jepalib evaluate "$checkpoint" --path_to_data "$data" \
        --num_workers "$workers" 2>&1 | tee "$scores/default.log"
    uv run --no-sync jepalib evaluate "$checkpoint" --path_to_data "$data" \
        --num_workers "$workers" --train_images_per_class 2000 --val_images_per_class 1000 \
        2>&1 | tee "$scores/all.log"
done
