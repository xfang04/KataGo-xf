#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec 8>"$D/supervisor.lock"
flock -n 8 || exit 1
exec >> "$D/loop.log" 2>&1
while ! test -e "$D/STOP"; do
    S=$(cat "$D/snapshot.path")
    bash "$S/cycle.sh"
    LOG=$(cat "$D/current")
    python3 "$D/tools/record.py" "$LOG"
    if [[ ${1:-once} != continuous ]] && ! grep -q ' cold$' "$LOG/stages"; then break; fi
done
