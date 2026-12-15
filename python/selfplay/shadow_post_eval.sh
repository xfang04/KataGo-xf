#!/bin/bash -eu
set -o pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 SHADOW_BASE PREVIOUS_MODEL TRAINING_SESSION"
  exit 1
fi

SHADOW_BASE="$(realpath "$1")"
PREVIOUS_MODEL="$(realpath "$2")"
TRAINING_SESSION="$3"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$SHADOW_BASE/evaluation"
mkdir -p "$LOG_DIR"

while tmux has-session -t "$TRAINING_SESSION" 2>/dev/null; do
  sleep 60
done

if ! grep -q "Shadow transformer replay complete" "$SHADOW_BASE/loop.log"; then
  echo "Training session ended without successful completion; evaluation skipped" | tee "$LOG_DIR/status.txt"
  exit 2
fi

CANDIDATE=$(find "$SHADOW_BASE/models_extra" -mindepth 2 -maxdepth 2 -type f -name model.bin.gz -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
if [[ -z "$CANDIDATE" || ! -f "$CANDIDATE" ]]; then
  echo "No exported shadow model found; evaluation skipped" | tee "$LOG_DIR/status.txt"
  exit 3
fi

echo "candidate=$CANDIDATE" | tee "$LOG_DIR/status.txt"
echo "previous=$PREVIOUS_MODEL" | tee -a "$LOG_DIR/status.txt"

# This script itself runs inside tmux. match_models creates the required dedicated
# tmux child session, then we wait for it to finish before starting calibration.
bash "$SCRIPT_DIR/match_models.sh" "$CANDIDATE" "$PREVIOUS_MODEL" 24 transformer_shadow_match \
  | tee "$LOG_DIR/match_start.log"
while tmux has-session -t transformer_shadow_match 2>/dev/null; do
  sleep 60
done

MATCH_SGF=/tmp/opencode/match_transformer_shadow_match_sgfs
if compgen -G "$MATCH_SGF/*.sgfs" >/dev/null; then
  grep -ho 'RE\[[BW][^]]*\]' "$MATCH_SGF"/*.sgfs | sort | uniq -c \
    | tee "$LOG_DIR/match_result.txt"
fi

export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
"/home/xfang/KataGo/python/.venv/bin/python" "$SCRIPT_DIR/elo_calibration.py" \
  --our-model "$CANDIDATE" \
  --games 24 --game-threads 24 --max-visits 200 \
  --rules japanese --boards 19 \
  --outdir "$LOG_DIR/elo" --no-update-md \
  2>&1 | tee "$LOG_DIR/elo.log"

echo "Shadow evaluation complete" | tee -a "$LOG_DIR/status.txt"
