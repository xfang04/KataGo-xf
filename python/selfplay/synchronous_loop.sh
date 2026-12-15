#!/bin/bash -eu
set -o pipefail
{
# TensorRT 版 katago（官方 v1.17.1 trt10.16.1 构建，支持 Blackwell sm_120）
# 二进制: ~/katago/usr/bin/katago；依赖: pip cudnn9/cublas12 (~/tensorrt/nvidia-libs) + TRT lib + libprotobuf
KATAGO_TRT_BIN="${KATAGO_TRT_BIN:-/home/xfang/katago/usr/bin/katago}"
KATAGO_TRT_LIBS="$(find /home/xfang/tensorrt/nvidia-libs/nvidia -type d -name lib | paste -sd:):/home/xfang/tensorrt/TensorRT-10.16.1.11/lib:/home/xfang/katago/usr/lib"
export LD_LIBRARY_PATH="$KATAGO_TRT_LIBS:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
cd "$(dirname "$0")/../.."  # 确保在 git repo 根目录

# Runs the entire self-play process synchronously in a loop, training a single size of neural net appropriately.
# Assumes you have the cpp directory compiled and the katago executable is there.

# If using multiple machines, or even possibly many GPUs on one machine in some cases, then this is NOT the
# recommended method, instead it is better to run all steps simultaneously and asynchronously. See SelfplayTraining.md in
# the root of the KataGo repo for more details.

if [[ $# -lt 5 ]]
then
    echo "Usage: $0 NAMEPREFIX BASEDIR TRAININGNAME MODELKIND USEGATING"
    echo "Assumes katago is already built in the 'cpp' directory of the KataGo repo and the executable is present at cpp/katago."
    echo "NAMEPREFIX string prefix for this training run, try to pick something globally unique. Will be displayed to users when KataGo loads the model."
    echo "BASEDIR containing selfplay data and models and related directories"
    echo "TRANINGNAME name to prefix models with, specific to this training daemon"
    echo "MODELKIND what size model to train, like 'b10c128', see ../modelconfigs.py"
    echo "USEGATING = 1 to use gatekeeper, 0 to not use gatekeeper"
    exit 0
fi
NAMEPREFIX="$1"
shift
BASEDIRRAW="$1"
shift
TRAININGNAME="$1"
shift
MODELKIND="$1"
shift
USEGATING="$1"
shift

BASEDIR="$(realpath "$BASEDIRRAW")"
GITROOTDIR="$(git rev-parse --show-toplevel)"
LOGSDIR="$BASEDIR"/logs
SCRATCHDIR="$BASEDIR"/shufflescratch

# Create all the directories we need
mkdir -p "$BASEDIR"
mkdir -p "$LOGSDIR"
mkdir -p "$SCRATCHDIR"
mkdir -p "$BASEDIR"/selfplay
mkdir -p "$BASEDIR"/gatekeepersgf

# Parameters for the training run
# NOTE: You may want to adjust the below numbers.
# NOTE: You probably want to edit settings in cpp/configs/training/selfplay1.cfg
# NOTE: You probably want to edit settings in cpp/configs/training/gatekeeper1.cfg
# Such as what board sizes and rules, you want to learn, number of visits to use, etc.

# Also, the parameters below are relatively small, and probably
# good for less powerful hardware and tighter turnaround during very early training, but if
# you have strong hardware or are later into a run you may want to reduce the overhead by scaling
# these numbers up and doing more games and training per cycle, exporting models less frequently, etc.

NUM_GAMES_PER_CYCLE=1000 # Every cycle, play this many games
NUM_THREADS_FOR_SHUFFLING=8
NUM_TRAIN_SAMPLES_PER_EPOCH=100000  # Training will proceed in chunks of this many rows, subject to MAX_TRAIN_PER_DATA.
MAX_TRAIN_PER_DATA=8 # On average, train only this many times on each data row. Larger numbers may cause overfitting.
NUM_TRAIN_SAMPLES_PER_SWA=80000  # Stochastic weight averaging frequency.
BATCHSIZE=128 # For lower-end GPUs 64 or smaller may be needed to avoid running out of GPU memory.
SHUFFLE_MINROWS=100000 # Require this many rows at the very start before beginning training.
MAX_TRAIN_SAMPLES_PER_CYCLE=500000  # Each cycle will do at most this many training samples.
TAPER_WINDOW_SCALE=50000 # Parameter setting the scale at which the shuffler will make the training window grow sublinearly.
SHUFFLE_KEEPROWS=600000 # Must exceed MAX_TRAIN_SAMPLES_PER_CYCLE so each cycle has enough shuffled rows.

# Paths to the selfplay and gatekeeper configs that contain board sizes, rules, search parameters, etc.
# See cpp/configs/training/README.md for some notes on other selfplay configs.
SELFPLAY_CONFIG="$GITROOTDIR"/cpp/configs/training/selfplay1.cfg
GATING_CONFIG="$GITROOTDIR"/cpp/configs/training/gatekeeper1.cfg

# Copy all the relevant scripts and configs and the katago executable to a dated directory.
# For archival and logging purposes - you can look back and see exactly the python code on a particular date
DATE_FOR_FILENAME=$(date "+%Y%m%d-%H%M%S")
DATED_ARCHIVE="$BASEDIR"/scripts/dated/"$DATE_FOR_FILENAME"
mkdir -p "$DATED_ARCHIVE"/bin
cp "$GITROOTDIR"/python/*.py "$GITROOTDIR"/python/selfplay/*.py "$GITROOTDIR"/python/selfplay/*.sh "$DATED_ARCHIVE"
cp -r "$GITROOTDIR"/python/katago "$DATED_ARCHIVE"
cp -r "$GITROOTDIR"/python/muon "$DATED_ARCHIVE"
cp "$KATAGO_TRT_BIN" "$DATED_ARCHIVE"/bin
cp "$SELFPLAY_CONFIG" "$DATED_ARCHIVE"/selfplay.cfg
cp "$GATING_CONFIG" "$DATED_ARCHIVE"/gatekeeper.cfg
chmod +x "$DATED_ARCHIVE"/*.sh
git show --no-patch --no-color > "$DATED_ARCHIVE"/version.txt
git diff --no-color > "$DATED_ARCHIVE"/diff.txt
git diff --staged --no-color > "$DATED_ARCHIVE"/diffstaged.txt

# Also run the code out of the archive, so that we don't unexpectedly crash or change behavior if the local repo changes.
cd "$DATED_ARCHIVE"

# STOP 标志: touch $BASEDIR/STOP 后，跑完整个 cycle 再优雅退出（不损失进度）
stop_requested() {
    if [ -f "$BASEDIR"/STOP ]; then
        echo "STOP flag detected at $BASEDIR/STOP, current cycle finished, exiting gracefully"
        rm -f "$BASEDIR"/STOP
        exit 0
    fi
}

while true; do

# Run one cycle: [Gatekeeper(if has model)] -> Selfplay -> Shuffle -> Train -> Export -> Gatekeeper -> Copy
set -x

# 如果 modelstobetested 里已有待测模型，先测试（处理上一轮的遗留模型）
if ls "$BASEDIR"/modelstobetested/*/model.bin.gz >/dev/null 2>&1; then
    echo "Gatekeeper (initial: found model to test)"
    time ./bin/katago gatekeeper -rejected-models-dir "$BASEDIR"/rejectedmodels -accepted-models-dir "$BASEDIR"/models/ -sgf-output-dir "$BASEDIR"/gatekeepersgf/ -test-models-dir "$BASEDIR"/modelstobetested/ -config "$DATED_ARCHIVE"/gatekeeper.cfg -required-candidate-win-prop 0.55 -quit-if-no-nets-to-test | tee -a "$BASEDIR"/gatekeepersgf/stdout.txt
else
    echo "Gatekeeper (initial: no model to test, skipping)"
fi

echo "Selfplay"
time ./bin/katago selfplay -max-games-total "$NUM_GAMES_PER_CYCLE" -output-dir "$BASEDIR"/selfplay -models-dir "$BASEDIR"/models -config "$DATED_ARCHIVE"/selfplay.cfg | tee -a "$BASEDIR"/selfplay/stdout.txt

echo "Shuffle"
(
    # Skip validate since peeling off 5% of data is actually a bit too chunky and discrete when running at a small scale, and validation data
    # doesn't actually add much to debugging a fast-changing RL training.
    time SKIP_VALIDATE=1 ./shuffle.sh "$BASEDIR" "$SCRATCHDIR" "$NUM_THREADS_FOR_SHUFFLING" -min-rows "$SHUFFLE_MINROWS" -keep-target-rows "$SHUFFLE_KEEPROWS" -taper-window-scale "$TAPER_WINDOW_SCALE" | tee -a "$BASEDIR"/logs/outshuffle.txt
)

echo "Train"
# auto2 supplies the global-sample LR schedule. Export every four epochs to keep gatekeeper load near one candidate per cycle.
time ./train.sh "$BASEDIR" "$TRAININGNAME" "$MODELKIND" "$BATCHSIZE" main -samples-per-epoch "$NUM_TRAIN_SAMPLES_PER_EPOCH" -swa-period-samples "$NUM_TRAIN_SAMPLES_PER_SWA" -epochs-per-export 8 -quit-if-no-data -stop-when-train-bucket-limited -no-repeat-files -max-train-bucket-per-new-data "$MAX_TRAIN_PER_DATA" -max-train-bucket-size "$MAX_TRAIN_SAMPLES_PER_CYCLE" -lr-scale-auto2 1.0

echo "Export"
(
    time ./export_model_for_selfplay.sh "$NAMEPREFIX" "$BASEDIR" "$USEGATING" | tee -a "$BASEDIR"/logs/outexport.txt
)

# Export 之后立即测试新模型
if ls "$BASEDIR"/modelstobetested/*/model.bin.gz >/dev/null 2>&1; then
    echo "Gatekeeper (testing newly exported model)"
    time ./bin/katago gatekeeper -rejected-models-dir "$BASEDIR"/rejectedmodels -accepted-models-dir "$BASEDIR"/models/ -sgf-output-dir "$BASEDIR"/gatekeepersgf/ -test-models-dir "$BASEDIR"/modelstobetested/ -config "$DATED_ARCHIVE"/gatekeeper.cfg -required-candidate-win-prop 0.55 -quit-if-no-nets-to-test | tee -a "$BASEDIR"/gatekeepersgf/stdout.txt
else
    echo "Gatekeeper (no model exported, skipping)"
fi

echo "Copy latest model to Windows"
LATEST_MODEL=$(ls -t "$BASEDIR"/models/*/model.bin.gz "$BASEDIR"/rejectedmodels/*/model.bin.gz 2>/dev/null | head -1)
if [ -n "$LATEST_MODEL" ] && [ -d "/mnt/d/weiqi/weight" ]; then
    cp "$LATEST_MODEL" /mnt/d/weiqi/weight/model.bin.gz
    echo "Copied $LATEST_MODEL to /mnt/d/weiqi/weight/model.bin.gz"
else
    echo "No model found or /mnt/d/weiqi/weight not available"
fi

echo "Refresh ELO tracker"
bash "$BASEDIR"/scripts/elo_history.sh >/dev/null 2>&1

echo "Refresh loss curves chart"
python3 "$BASEDIR"/scripts/loss_curves.py --run "$TRAININGNAME" >/dev/null 2>&1 || echo "loss_curves 生成失败(不影响训练)"

set +x
stop_requested
done
}
