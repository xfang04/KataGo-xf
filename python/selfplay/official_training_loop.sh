#!/bin/bash
# Continue the existing convnet using official kata1 targets, without selfplay.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BASE=${1:-$ROOT/training}
RUN=b8c192nbt-fson-mish-rvgl-bnh_run
MODEL=b8c192nbt-fson-mish-rvgl-bnh
PYTHON=${KATAGO_VENV_PY:-/home/xfang/KataGo/python/.venv/bin/python}
KATAGO=${KATAGO_TRT_BIN:-/home/xfang/katago/usr/bin/katago}
export LD_LIBRARY_PATH="$(find /home/xfang/tensorrt/nvidia-libs/nvidia -type d -name lib | paste -sd:):/home/xfang/tensorrt/TensorRT-10.16.1.11/lib:/home/xfang/katago/usr/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
[[ -n ${TMUX:-} ]] || { echo 'Run this loop inside tmux'; exit 1; }
[[ -f $BASE/train/$RUN/checkpoint.ckpt ]] || { echo 'Existing checkpoint required'; exit 1; }
exec 9>"$BASE/.official_training.lock"
flock -n 9 || { echo 'Official loop already running'; exit 1; }
if tmux has-session -t katago_train 2>/dev/null; then
    echo 'Original katago_train session exists; refusing concurrent checkpoint writers'
    exit 1
fi

DAYS=${OFFICIAL_DAYS:-3}
LR=${OFFICIAL_LR_SCALE_AUTO2:-0.3}
EPOCHS=${OFFICIAL_EPOCHS_PER_CYCLE:-10}
SNAP="$BASE/scripts/dated/official-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$SNAP/bin" "$BASE/logs" "$BASE/officialdata" "$BASE/officialshuffled"
cp "$ROOT"/python/*.py "$ROOT"/python/selfplay/*.py "$ROOT"/python/selfplay/*.sh "$SNAP/"
cp -r "$ROOT/python/katago" "$ROOT/python/muon" "$SNAP/"
cp "$KATAGO" "$SNAP/bin/katago"
cp "$ROOT/cpp/configs/training/gatekeeper1.cfg" "$SNAP/gatekeeper.cfg"
cd "$ROOT"
git diff HEAD > "$SNAP/diff.txt"
cd "$SNAP"
printf 'days=%s\nlr_scale_auto2=%s\nepochs_per_cycle=%s\n' "$DAYS" "$LR" "$EPOCHS" > official_settings.txt

gate() {
    local candidates=("$BASE"/modelstobetested/*/model.bin.gz)
    if [[ -f ${candidates[0]} ]]; then
        ./bin/katago gatekeeper -rejected-models-dir "$BASE/rejectedmodels" \
            -accepted-models-dir "$BASE/models" -sgf-output-dir "$BASE/gatekeepersgf" \
            -test-models-dir "$BASE/modelstobetested" -config "$SNAP/gatekeeper.cfg" \
            -required-candidate-win-prop 0.55 -quit-if-no-nets-to-test \
            2>&1 | tee -a "$BASE/gatekeepersgf/stdout.txt"
    fi
}
stop_requested() {
    if [[ -f $BASE/STOP ]]; then
        rm "$BASE/STOP"
        echo 'STOP detected; official training loop finished cleanly'
        exit 0
    fi
}

stop_requested
gate
# A verified seed day may already have been prepared during installation.
if ! compgen -G "$BASE/officialdata/raw/*/manifest.json" >/dev/null; then
    "$PYTHON" ./official_data_feed.py --root "$BASE/officialdata" --days "$DAYS"
fi
while true; do
    echo "Official data cycle started: $(date -Is)"
    DATA="$BASE/officialshuffled/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$DATA.tmp"
    # Stable file-hash split keeps validation files out of training across cycles.
    # Include the complete cached window; sample up to 1.5M rows for this cycle.
    for SPLIT in val train; do
        if [[ $SPLIT == val ]]; then LOW=0.95; HIGH=1.0; else LOW=0.0; HIGH=0.95; fi
        "$PYTHON" ./shuffle.py "$BASE/officialdata/raw" \
            -out-dir "$DATA.tmp/$SPLIT" -out-tmp-dir "$BASE/officialscratch/$SPLIT" \
            -num-processes 4 -approx-rows-per-out-file 20000 \
            -min-rows 100000 -expand-window-per-row 1.0 -taper-window-exponent 1.0 \
            -keep-target-rows 1500000 -exclude-qvalues \
            -only-include-md5-path-prop-lbound "$LOW" -only-include-md5-path-prop-ubound "$HIGH" \
            > "$DATA.tmp/shuffle_$SPLIT.log" 2>&1
    done
    [[ -f $DATA.tmp/train.json && -f $DATA.tmp/val.json ]]
    mv "$DATA.tmp" "$DATA"
    # Fixed sample budgets replace the selfplay new-row bucket, which cannot
    # correctly count rows when changing from local data to an official window.
    "$PYTHON" ./train.py -traindir "$BASE/train/$RUN" -datadir "$DATA" \
        -exportdir "$BASE/torchmodels_toexport" -exportprefix "$RUN" \
        -pos-len 19 -batch-size 128 -model-kind "$MODEL" \
        -samples-per-epoch 100000 -swa-period-samples 80000 \
        -epochs-per-export "$EPOCHS" -max-epochs-this-instance "$EPOCHS" \
        -max-val-samples 20000 -randomize-val -quit-if-no-data \
        -lr-scale-auto2 "$LR" 2>&1 | tee -a "$BASE/train/$RUN/stdout.txt"
    bash ./export_model_for_selfplay.sh xf-random-init "$BASE" 1
    gate
    # Publish only the highest-step accepted model to the Windows weight path.
    LATEST=$("$PYTHON" - "$BASE" <<'PY'
import pathlib, re, sys
models = pathlib.Path(sys.argv[1], 'models').glob('*/model.bin.gz')
print(max(models, key=lambda p: int(re.search(r'-s(\d+)-', p.parent.name)[1])))
PY
    )
    if [[ -d /mnt/d/weiqi/weight ]]; then
        cp "$LATEST" /mnt/d/weiqi/weight/model.bin.gz
    fi
    bash "$BASE/scripts/elo_history.sh"
    "$PYTHON" "$BASE/scripts/loss_curves.py" --run "$RUN" || echo 'Loss chart failed'
    # This directory is owned only by this loop. Retain the current shuffle.
    "$PYTHON" - "$BASE/officialshuffled" "$DATA" <<'PY'
import pathlib, shutil, sys
root, keep = map(pathlib.Path, sys.argv[1:])
for path in root.iterdir():
    if path != keep and path.is_dir() and (path / 'train.json').is_file():
        shutil.rmtree(path)
PY
    stop_requested
    "$PYTHON" ./official_data_feed.py --root "$BASE/officialdata" --days "$DAYS"
done
