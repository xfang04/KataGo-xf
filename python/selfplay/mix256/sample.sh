#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec 7>"$D/sample.lock"
flock -n 7 || exit 1
while true; do
  if test -f "$D/current"; then
    LOG=$(cat "$D/current")
    if test -s "$LOG/stages" && ! tail -1 "$LOG/stages" | grep -q 'exit-'; then
      echo "$(date +%s),$(nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits)" >> "$LOG/gpu.csv"
    fi
  fi
  sleep 5
done
