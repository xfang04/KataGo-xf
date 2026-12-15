#!/bin/bash -eu
set -o pipefail

# Replay a frozen NPZ snapshot into an isolated transformer training base.
# The source selfplay tree is read-only; this loop never runs selfplay or gating.

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 SOURCE_SELFPLAY SHADOW_BASE MODELKIND [BATCHSIZE]"
  exit 1
fi

SOURCE_SELFPLAY="$(realpath "$1")"
SHADOW_BASE="$(realpath -m "$2")"
MODELKIND="$3"
BATCHSIZE="${4:-128}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="${KATAGO_VENV_PY:-/home/xfang/KataGo/python/.venv/bin/python}"
STATE="$SHADOW_BASE/input_manifest.json"
FEED_DIR="$SHADOW_BASE/selfplay/frozen"
LOG_DIR="$SHADOW_BASE/logs"
TRAINING_NAME="${MODELKIND}_run"

if [[ "$SHADOW_BASE" == "$SOURCE_SELFPLAY" || "$SHADOW_BASE" == /home/xfang/KataGo-xf/training* ]]; then
  echo "Refusing unsafe shadow base: $SHADOW_BASE" >&2
  exit 2
fi

mkdir -p "$SHADOW_BASE" "$FEED_DIR" "$LOG_DIR" "$SHADOW_BASE/shufflescratch"

if [[ ! -f "$STATE" ]]; then
  "$VENV_PY" "$SCRIPT_DIR/shadow_data_feed.py" init \
    --source "$SOURCE_SELFPLAY" --state "$STATE" \
    | tee -a "$LOG_DIR/shadow_loop.log"
fi

cd "$PYTHON_DIR"
while true; do
  DELIVERY=$("$VENV_PY" "$SCRIPT_DIR/shadow_data_feed.py" deliver \
    --state "$STATE" --feed-dir "$FEED_DIR" --initial-rows 100000 --batch-rows 60000)
  echo "$DELIVERY" | tee -a "$LOG_DIR/shadow_loop.log"
  ADDED=$($VENV_PY -c 'import json,sys; print(json.load(sys.stdin)["added_files"])' <<<"$DELIVERY")
  if [[ "$ADDED" -eq 0 ]]; then
    echo "Frozen dataset fully replayed" | tee -a "$LOG_DIR/shadow_loop.log"
    break
  fi

  SKIP_VALIDATE=1 KATAGO_VENV_PY="$VENV_PY" "$SCRIPT_DIR/shuffle.sh" \
    "$SHADOW_BASE" "$SHADOW_BASE/shufflescratch" 8 \
    -min-rows 100000 -keep-target-rows 600000 -taper-window-scale 50000 \
    2>&1 | tee -a "$LOG_DIR/outshuffle.txt"

  CYCLE_TAG=$(date "+%Y%m%d-%H%M%S")
  CYCLE_TRAIN_LOG="$LOG_DIR/outtrain-$CYCLE_TAG.txt"
  KATAGO_VENV_PY="$VENV_PY" "$SCRIPT_DIR/train.sh" \
    "$SHADOW_BASE" "$TRAINING_NAME" "$MODELKIND" "$BATCHSIZE" extra \
    -samples-per-epoch 100000 \
    -swa-period-samples 80000 \
    -epochs-per-export 8 \
    -quit-if-no-data \
    -stop-when-train-bucket-limited \
    -no-repeat-files \
    -max-train-bucket-per-new-data 8 \
    -max-train-bucket-size 500000 \
    -lr-scale-auto2 1.0 \
    -no-compile \
    2>&1 | tee -a "$LOG_DIR/outtrain.txt" "$CYCLE_TRAIN_LOG"

  if grep -Eq "GNORM WATCHER:.*Halting|Uncaught exception|Traceback \(most recent call last\)" "$CYCLE_TRAIN_LOG"; then
    echo "Training safety failure detected; stopping shadow loop" | tee -a "$LOG_DIR/shadow_loop.log"
    exit 3
  fi

  KATAGO_VENV_PY="$VENV_PY" "$SCRIPT_DIR/export_model_for_selfplay.sh" \
    xf-shadow "$SHADOW_BASE" 0 \
    2>&1 | tee -a "$LOG_DIR/outexport.txt"
done

"$VENV_PY" "$SCRIPT_DIR/shadow_data_feed.py" status --state "$STATE" \
  | tee -a "$LOG_DIR/shadow_loop.log"
echo "Shadow transformer replay complete" | tee -a "$LOG_DIR/shadow_loop.log"
