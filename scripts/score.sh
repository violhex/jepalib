#!/usr/bin/env bash
# Score trained models on Imagenette, with the default 100 + 50 images per class and with all.
#
# Usage: scripts/score.sh
# Every run folder in $UPLOAD_DIR needs its config.json and checkpoint folders, which may be links.
# Links deeper inside them are not followed. The scores of a checkpoint appear in
# $RESULTS_DIR/scores/RUN/CHECKPOINT (default: results/scores/...).
set -euo pipefail

results=${RESULTS_DIR:-results}
data=data/imagenette2-320
mkdir -p data "$results"

bash "$(dirname "$0")/fetch_imagenette.sh" 320
uv run --no-sync python scripts/describe_images.py "$data" | tee "$results/dataset.json"

workers=$(nproc)
if ((workers > 24)); then workers=24; fi

shopt -s extglob
uploaded=${UPLOAD_DIR%%+(/)}
listing=$(mktemp)
trap 'rm -f "$listing"' EXIT
if ! {
    find -L "$uploaded" -mindepth 3 -maxdepth 3 -name model.safetensors -print0 &&
        find -H "$uploaded" -name model.safetensors -print0
} | sort -zu >"$listing"; then
    echo "could not list every checkpoint in $uploaded" >&2
    exit 1
fi
mapfile -d '' -t models <"$listing"
if ((${#models[@]} == 0)); then
    echo "no checkpoints in $uploaded" >&2
    exit 1
fi
refused=0
for weights in "${models[@]}"; do
    name=${weights#"$uploaded"/}
    if [[ ! $name =~ ^[^/]+/[^/]+/[^/]+$ ]]; then
        echo "not in RUN/CHECKPOINT, so it would not be scored: $name" >&2
        refused=1
    elif [[ $name == *[!A-Za-z0-9._/=+-]* ]]; then
        echo "rename $name: the scores use letters, digits and ._=+- only" >&2
        refused=1
    fi
done
if ((refused)); then exit 1; fi

for weights in "${models[@]}"; do
    checkpoint=$(dirname "$weights")
    scores=$results/scores/$(basename "$(dirname "$checkpoint")")/$(basename "$checkpoint")
    mkdir -p "$scores"
    uv run --no-sync jepalib evaluate "$checkpoint" --path_to_data "$data" \
        --num_workers "$workers" 2>&1 | tee "$scores/default.log"
    uv run --no-sync jepalib evaluate "$checkpoint" --path_to_data "$data" \
        --num_workers "$workers" --train_images_per_class 2000 --val_images_per_class 1000 \
        2>&1 | tee "$scores/all.log"
done
