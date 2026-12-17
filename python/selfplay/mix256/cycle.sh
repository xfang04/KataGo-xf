#!/usr/bin/env bash
set -euo pipefail
D="$KATAGO_BASEDIR"
cd "$(cat "$D/snapshot.path")"
KIND=b2b3c256h4nbttflrs-fson-silu-rsnh
RUN="$KIND"_run
exec 9>"$D/loop.lock"
flock -n 9 || { echo "Another cycle is running"; exit 1; }
LOG=$D/logs/$(date +%Y%m%d-%H%M%S)
mkdir "$LOG"
echo "$LOG" > "$D/current"
exec > >(tee -a "$LOG/cycle.log") 2>&1
stage() {
    echo "$(date +%s) $1" | tee -a "$LOG/stages"
}
trap 'stage "exit-$?"' EXIT
stage start
run_gate() {
  if compgen -G "$D/modelstobetested/*/model.bin.gz" >/dev/null; then
    stage Gatekeeper
    time ./bin/katago gatekeeper -config gatekeeper.cfg \
      -rejected-models-dir "$D/rejectedmodels" -accepted-models-dir "$D/models" \
      -sgf-output-dir "$D/gatekeepersgf" -test-models-dir "$D/modelstobetested" \
      -required-candidate-win-prop 0.55 -quit-if-no-nets-to-test \
      | tee -a "$D/gatekeepersgf/stdout.txt"
    if compgen -G "$D/modelstobetested/*/model.bin.gz" >/dev/null; then
      echo "Unresolved candidate, check gatekeeper logs" >&2
      exit 1
    fi
  fi
}
date '+%Y-%m-%d %H:%M:%S%z'
if compgen -G "$D/torchmodels_toexport/*/model.ckpt" >/dev/null ||
   compgen -G "$D/torchmodels_toexport/*.exported" >/dev/null; then
  echo "Interrupted export, inspect torchmodels_toexport before resuming" >&2
  exit 1
fi
run_gate
shuffle_rows=8192
if [[ -f "$D/a02.json" ]]; then
  shuffle_rows=70000
  basename "$PWD" | sed 's/^stage-//' > "$LOG/stage_index"
  find "$D/selfplay" -name '*.sgfs' -type f | sort > "$LOG/sgfs.before"
fi
stage Selfplay
time ./bin/katago selfplay -config selfplay.cfg -max-games-total 500 \
  -output-dir "$D/selfplay" -models-dir "$D/models" | tee -a "$D/selfplay/stdout.txt"
if [[ -f "$D/a02.json" ]]; then
  find "$D/selfplay" -name '*.sgfs' -type f | sort | comm -13 "$LOG/sgfs.before" - > "$LOG/selfplay.sgf.path"
  test "$(wc -l < "$LOG/selfplay.sgf.path")" -eq 1
fi
stage Shuffle
if ! (
time SKIP_VALIDATE=1 ./shuffle.sh "$D" "$D/shufflescratch" 8 \
  -min-rows 100000 -keep-target-rows 600000 -taper-window-scale 50000 \
  -approx-rows-per-out-file "$shuffle_rows" | tee -a "$D/logs/outshuffle.txt" "$LOG/shuffle.log" ); then
  if grep -Eq '^Not enough rows, only [0-9]+ \(fewer than 100000\)' "$LOG/shuffle.log" && ! test -d "$D/train"; then
    stage cold
    exit 0
  fi
  exit 1
fi
if [[ -f "$D/a02.json" ]]; then
  cp "$D/train_budget.sh" "$LOG/train_budget.sh"
  source "$LOG/train_budget.sh"
else
  # Preserve the original A01 schedule.
  train_budget=(-samples-per-epoch 24576 -epochs-per-export 4 -max-epochs-this-instance 4
    -lr-cycle-up-epochs 2 -lr-cycle-down-epochs 2
    -swa-period-samples 12288 -swa-scale 2 -initial-train-bucket-level 98304
    -max-train-bucket-per-new-data 4 -max-train-bucket-size 98304)
fi
stage Train
time ./train.sh "$D" "$RUN" "$KIND" 128 main \
  -use-bf16 -use-aurora -wd-floor-frac 0.05 \
  -lr-cycle-low 2 -lr-cycle-high 8 \
  "${train_budget[@]}" -stop-when-train-bucket-limited \
  -quit-if-no-data -no-repeat-files -sub-epochs 1 -allow-partial-final-epoch
prefix=xf-mix256-a01
if [[ -f "$D/a02.json" ]]; then prefix=xf-mix256-a02; fi
# Up to five epochs can cross three export boundaries. Gate oldest first.
mkdir -p "$D/torchmodels_toexport"
pending=$(python3 ./list_by_mtime.py "$D/torchmodels_toexport")
while IFS= read -r path; do
  [[ -n "$path" && -f "$path/model.ckpt" && "$path" != *.tmp ]] || continue
  stage Export
  time KATAGO_EXPORT_ONLY="$path" ./export_model_for_selfplay.sh "$prefix" "$D" 1 | tee -a "$D/logs/outexport.txt"
  test -f "$D/modelstobetested/${path##*/}/model.bin.gz"
  run_gate
done <<< "$pending"
date '+%Y-%m-%d %H:%M:%S%z'
