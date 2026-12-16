#!/usr/bin/env bash
# CPU-only observer. It never launches an engine or writes training inputs.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=${1:-"$HOME/katago-runs/mix256-rsnh-a01"}
snapshot=$(cat "$base/snapshot.path")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$base/elo-deps:$snapshot"
exec "${KATAGO_PYTHON:-python3}" -u "$repo/python/selfplay/global_elo.py" "$base" "$repo/external_models" --watch
