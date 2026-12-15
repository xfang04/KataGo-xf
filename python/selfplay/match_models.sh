#!/bin/bash
# match_models.sh - 任意两个模型对战，完整复刻 gatekeeper 对局条件（模板: cpp/configs/match_gatekeeper.cfg）
# 用法: bash match_models.sh <模型A.bin.gz> <模型B.bin.gz> [局数=200] [session名=match2]
# 自动: 生成临时 config(/tmp/opencode/) -> tmux 启动 katago match（红线: match 必须走 tmux）
# 注意: 默认训练已停止场景；若训练在跑会给出警告（可并行，GPU 共享，可 pkill -STOP -x katago 暂停训练）

set -u

if [ $# -lt 2 ]; then
  echo "Usage: bash $0 <modelA.bin.gz> <modelB.bin.gz> [numGames=200] [sessionName=match2]"
  echo "Example: bash $0 /home/xfang/KataGo-xf/training/models/b5c192h3nbttflrs-s1000000.bin.gz /home/xfang/KataGo-xf/training/models/b5c192h3nbttflrs-s2000000.bin.gz 200 mymatch"
  exit 1
fi

MODEL_A="$1"
MODEL_B="$2"
NUM_GAMES="${3:-200}"
SESSION_NAME="${4:-match2}"

GITROOTDIR="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
TEMPLATE="$GITROOTDIR/cpp/configs/match_gatekeeper.cfg"
KATAGO_TRT_BIN="${KATAGO_TRT_BIN:-/home/xfang/katago/usr/bin/katago}"

if [ ! -f "$TEMPLATE" ]; then
  echo "Error: template config not found: $TEMPLATE"
  exit 1
fi
for f in "$MODEL_A" "$MODEL_B"; do
  if [ ! -f "$f" ]; then
    echo "Error: model file not found: $f"
    exit 1
  fi
done
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "Error: tmux session $SESSION_NAME already exists"
  exit 1
fi
if tmux has-session -t katago_train 2>/dev/null; then
  echo "Warning: training session katago_train is still running - GPU will be shared."
  echo "  (可选暂停训练释放 GPU: pkill -STOP -x katago   恢复: pkill -CONT -x katago)"
fi

BOT_A="$(basename "$MODEL_A" .bin.gz)"
BOT_B="$(basename "$MODEL_B" .bin.gz)"

mkdir -p /tmp/opencode
TMPCFG="/tmp/opencode/match_${SESSION_NAME}.cfg"
TMPLOG="/tmp/opencode/match_${SESSION_NAME}.log"
TMPSGF="/tmp/opencode/match_${SESSION_NAME}_sgfs"

sed -e "s|MODEL_A_NAME|$BOT_A|g" \
    -e "s|MODEL_B_NAME|$BOT_B|g" \
    -e "s|MODEL_A_FILE|$MODEL_A|g" \
    -e "s|MODEL_B_FILE|$MODEL_B|g" \
    -e "s|^numGamesTotal = .*|numGamesTotal = $NUM_GAMES|" \
    "$TEMPLATE" > "$TMPCFG"

export LD_LIBRARY_PATH="$(find /home/xfang/tensorrt/nvidia-libs/nvidia -type d -name lib 2>/dev/null | paste -sd:):/home/xfang/tensorrt/TensorRT-10.16.1.11/lib:/home/xfang/katago/usr/lib:/usr/lib/wsl/lib"

tmux new-session -d -s "$SESSION_NAME" bash -c "$KATAGO_TRT_BIN match -config-file $TMPCFG -log-file $TMPLOG -sgf-output-dir $TMPSGF 2>&1 | tee $TMPLOG"

echo "Match started: $BOT_A vs $BOT_B, ${NUM_GAMES} games (黑白各半, 9-19路随机, komiAuto, maxVisits=150)"
echo "tmux session: $SESSION_NAME"
echo "Log: $TMPLOG"
echo "SGFs: $TMPSGF"
echo "查看进度: tmux attach -t $SESSION_NAME  (detach: Ctrl+B, D)"
echo "结果统计（对局结束后）: grep -o 'RE\[[BW][^]]*\]' $TMPSGF/*.sgfs | sort | uniq -c"
