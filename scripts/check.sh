#!/usr/bin/env bash
# Run every check of the project. CI runs this file too.
#
#   bash scripts/check.sh [BASE]
#
# BASE is what the current commit is compared with, origin/main by default.
set -euxo pipefail

run="uv run --locked --extra parquet --extra tune --extra video"
small="uv run --locked --isolated --extra video"

$run ruff check .
$run ruff format --check .
$run mypy src
$small mypy src
$run pytest
$small pytest
uv build
uv run --no-project scripts/paper.py papers/first-results
uv run --no-project scripts/paper.py papers/first-results --template jmlr
$run python -u scripts/break_changes.py "${1:-origin/main}"
