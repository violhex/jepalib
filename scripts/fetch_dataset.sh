#!/usr/bin/env bash
# Download a tar archive from a secret link and unpack it on the way.
#
# Usage: scripts/fetch_dataset.sh LINK_FILE SHA256 TARGET
# Waits for LINK_FILE, a curl config with the link, and deletes it when done.
# The archive itself is never written to disk. TARGET only exists if the hash is right.
set -euo pipefail

link_file=$1
expected=$2
target=$3

for ((i = 0; i < ${LINK_TIMEOUT:-900}; i++)); do
    [[ -s $link_file ]] && break
    sleep 1
done
if [[ ! -s $link_file ]]; then
    echo "no dataset link arrived" >&2
    exit 1
fi
trap 'rm -rf "$link_file" "$target.part" "$target.fifo" "$target.sha256"' EXIT

for try in 1 2 3; do
    rm -rf "$target.part" "$target.fifo"
    mkdir -p "$target.part"
    mkfifo "$target.fifo"
    sha256sum <"$target.fifo" >"$target.sha256" &
    hasher=$!
    status=0
    curl -fsS --config "$link_file" | tee "$target.fifo" |
        { tar -x -C "$target.part" && cat >/dev/null; } || status=$?
    wait "$hasher"
    read -r actual _ <"$target.sha256"
    if ((status == 0)) && [[ $actual == "$expected" ]]; then
        mv "$target.part" "$target"
        echo "dataset is ready, SHA-256 $actual"
        exit 0
    fi
    echo "try $try failed: exit code $status, SHA-256 $actual" >&2
    sleep "${RETRY_WAIT:-20}"
done
exit 1
