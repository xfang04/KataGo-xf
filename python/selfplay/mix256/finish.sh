#!/usr/bin/env bash
# After record.py, use CPU only. Keep a durable copy of each evaluation plan.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
LOG=$(cat "$D/current")
test -f "$D/a02.json"
test "$(tail -1 "$D/cycles.csv" | cut -d, -f1)" = "$(basename "$LOG")"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$D/evaluation:$D/elo-deps:$(cat "$D/snapshot.path"):$PYTHONPATH"
python3 -m selfplay.global_elo "$D" "$(cat "$D/external.path")"
cp "$D/global_elo/planned.json" "$LOG/elo-plan.json"
python3 -m selfplay.mix256.curriculum "$D"
touch "$LOG/assessed"
