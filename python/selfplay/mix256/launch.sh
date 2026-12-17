#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec 8>"$D/supervisor.lock"
flock -n 8 || exit 1
exec >> "$D/loop.log" 2>&1
if [[ -f "$D/a02.json" ]]; then
    test -n "${TMUX:-}" || { echo "Run A02 in tmux"; exit 1; }
    if [[ -f "$D/current" && ! -e "$(cat "$D/current")/assessed" ]]; then
        echo "Review the last cycle and finish its assessment before continuing"
        exit 1
    fi
fi
while ! test -e "$D/STOP"; do
    S=$(cat "$D/snapshot.path")
    bash "$S/cycle.sh"
    LOG=$(cat "$D/current")
    python3 "$D/tools/record.py" "$LOG"
    if [[ -f "$D/a02.json" ]]; then bash "$D/finish.sh"; fi
    if [[ ${1:-once} != continuous ]] && ! grep -q ' cold$' "$LOG/stages"; then break; fi
done
