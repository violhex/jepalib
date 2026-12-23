#!/usr/bin/env bash
# Download Imagenette into data/, unless it is there already.
#
# Usage: scripts/fetch_imagenette.sh PIXELS
# PIXELS is 160, 320, or full for the original photos.
# The folder only gets its final name once everything is unpacked.
set -euo pipefail

name=imagenette2-$1
if [[ $1 == full ]]; then name=imagenette2; fi
if [[ -d data/$name ]]; then exit 0; fi

part=data/$name.part
rm -rf "$part"
mkdir -p "$part"
curl -fsSL --retry 5 "https://s3.amazonaws.com/fast-ai-imageclas/$name.tgz" | tar -xz -C "$part"
mv "$part/$name" data/
rmdir "$part"
