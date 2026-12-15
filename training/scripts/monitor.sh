#!/bin/bash
# KataGo 训练监控脚本

BASEDIR="${KATAGO_BASEDIR:-/home/xfang/KataGo-xf/training}"
PYTHON="${KATAGO_PYTHON:-/home/xfang/KataGo/python/.venv/bin/python}"
LOOP_LOG="$BASEDIR/loop.log"
TRAIN_LOG="$(ls -t "$BASEDIR"/train/*/stdout.txt 2>/dev/null | head -1)"  # 最新 run 的训练日志（run 名会变，勿硬编码）
CACHE_FILE="${KATAGO_MONITOR_CACHE:-/tmp/katago_monitor_npz_rows}"
ELO_BUCKET="${KATAGO_ELO_BUCKET:-100}"

SHUFFLE_MINROWS=100000

POLL_INTERVAL=2
MAX_REFRESH=60
REF_FILE="/tmp/katago_monitor_ref"

cleanup() { echo ""; exit 0; }
trap cleanup INT TERM

config_value() {
  local key="$1" file="$2"
  sed -nE "s/^[[:space:]]*${key}[[:space:]]*=[[:space:]]*([^#[:space:]]+).*/\1/p" "$file" 2>/dev/null | tail -1
}

render() {
  [ "${KATAGO_MONITOR_ONCE:-0}" = 1 ] || clear
  echo "========== KataGo 训练监控 $(date '+%H:%M:%S') =========="

  # Prefer the immutable config snapshot used by the running loop. Fall back to
  # source configs for a freshly initialized training directory.
  ACTIVE_ARCHIVE=$(ls -dt "$BASEDIR"/scripts/dated/* 2>/dev/null | head -1)
  OFFICIAL=0
  LOOP_LOG="$BASEDIR/loop.log"
  if [ -f "$BASEDIR/logs/official_loop.log" ] && { [ ! -f "$LOOP_LOG" ] || [ "$BASEDIR/logs/official_loop.log" -nt "$LOOP_LOG" ]; }; then
    OFFICIAL=1
    LOOP_LOG="$BASEDIR/logs/official_loop.log"
  fi
  REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
  SELFPLAY_CFG="${KATAGO_SELFPLAY_CFG:-${ACTIVE_ARCHIVE:+$ACTIVE_ARCHIVE/selfplay.cfg}}"
  GATEKEEPER_CFG="${KATAGO_GATEKEEPER_CFG:-${ACTIVE_ARCHIVE:+$ACTIVE_ARCHIVE/gatekeeper.cfg}}"
  LOOP_SCRIPT="${ACTIVE_ARCHIVE:+$ACTIVE_ARCHIVE/synchronous_loop.sh}"
  [ -f "$SELFPLAY_CFG" ] || SELFPLAY_CFG="$REPO_ROOT/cpp/configs/training/selfplay1.cfg"
  [ -f "$GATEKEEPER_CFG" ] || GATEKEEPER_CFG="$REPO_ROOT/cpp/configs/training/gatekeeper1.cfg"
  [ -f "$LOOP_SCRIPT" ] || LOOP_SCRIPT="$REPO_ROOT/python/selfplay/synchronous_loop.sh"

  SELFPLAY_VISITS=$(config_value maxVisits "$SELFPLAY_CFG")
  GATEKEEPER_VISITS=$(config_value maxVisits "$GATEKEEPER_CFG")
  GATEKEEPER_GAMES=$(config_value numGamesPerGating "$GATEKEEPER_CFG")
  NUM_GAMES=$(sed -nE 's/^[[:space:]]*NUM_GAMES_PER_CYCLE=([0-9]+).*/\1/p' "$LOOP_SCRIPT" 2>/dev/null | tail -1)
  SELFPLAY_VISITS=${SELFPLAY_VISITS:-?}
  GATEKEEPER_VISITS=${GATEKEEPER_VISITS:-?}
  GATEKEEPER_GAMES=${GATEKEEPER_GAMES:-?}
  NUM_GAMES=${NUM_GAMES:-?}

  # --- 进程 ---
  SP_PID=$(pgrep -d, -f "[k]atago selfplay" 2>/dev/null)
  GK_PID=$(pgrep -d, -f "[k]atago gatekeeper" 2>/dev/null)
  TR_PID=$(pgrep -d, -f "[p]ython.*train.py" 2>/dev/null)
  [ -n "$SP_PID" ] && echo "进程: selfplay (PID $SP_PID)"
  [ -n "$GK_PID" ] && echo "进程: gatekeeper (PID $GK_PID)"
  [ -n "$TR_PID" ] && echo "进程: training (PID $TR_PID)"

  # --- 模型 ---
  MODEL_COUNT=$(ls -d "$BASEDIR"/models/*/model.bin.gz 2>/dev/null | wc -l)

  # 自对弈模型名
  LATEST_SP_LOG=$(ls -t "$BASEDIR"/selfplay/log*.log 2>/dev/null | head -1)
  SP_MODEL="?"
  if [ -n "$LATEST_SP_LOG" ]; then
    SP_MODEL=$(grep "neural net:" "$LATEST_SP_LOG" | tail -1 | grep -oP 'neural net: \K\S+' || echo "?")
  fi

  # --- 链顶 ELO + 累计误差（最近一条 PASS 才是已接受链顶） ---
  TOP_ELO=""; TOP_ERR=""
  TOP_LINE=$(grep -P '^\| \d{4}-\d{2}-\d{2} \d{2}:\d{2}.*\| PASS \|' "$BASEDIR/ELO_TRACKER.md" 2>/dev/null | head -1)
  if [ -n "$TOP_LINE" ]; then
    TOP_ELO=$(echo "$TOP_LINE" | grep -oP '\*\*\K[-\d.]+' | head -1)
    TOP_ERR=$(echo "$TOP_LINE" | grep -oP ' \|\s*\K±\d+' | tail -1)
  fi
  if [ -n "$TOP_ELO" ]; then
    echo "模型: ${MODEL_COUNT} 个 | 链顶 ELO: ${TOP_ELO} ${TOP_ERR:+(${TOP_ERR})}"
  else
    echo "模型: ${MODEL_COUNT} 个 | 链顶 ELO: ?"
  fi
  if [ "$OFFICIAL" = 1 ]; then
    echo "模式: 官方 kata1 数据续训（selfplay 已关闭）"
  else
    echo "当前自对弈: ${SP_MODEL:-?}"
  fi

  # --- 阶段检测 ---
  PHASE=""
  if [ -f "$LOOP_LOG" ]; then
    PHASE=$(grep -oP '^(Gatekeeper|Selfplay|Shuffle|Train|Export)' "$LOOP_LOG" 2>/dev/null | tail -1)
  fi

  if [ "$OFFICIAL" = 1 ]; then
    SHUFFLE_LOG=$(ls -t "$BASEDIR"/officialshuffled/*/shuffle_*.log 2>/dev/null | head -1)
    # Use live processes: the official loop does not emit legacy phase headings.
    if [ -n "$GK_PID" ]; then PHASE=Gatekeeper
    elif [ -n "$TR_PID" ]; then PHASE=Train
    elif pgrep -f '[p]ython.*shuffle.py' >/dev/null; then PHASE=Shuffle
    elif pgrep -f '[p]ython.*official_data_feed.py' >/dev/null; then PHASE=Download
    elif pgrep -f '[b]ash .*official_training_loop.sh' >/dev/null; then PHASE=Export
    else PHASE=Stopped
    fi
    "$PYTHON" "$REPO_ROOT/training/scripts/official_monitor.py" "$BASEDIR" "$TRAIN_LOG"
  else
  # --- 训练窗口（只取最后一次 shuffle 运行，避免旧日志污染） ---
  SHUFFLE_LOG="$BASEDIR/logs/outshuffle.txt"
  WSTART=""; WEND=""; WSW=0
  LAST_RUN_START=$(grep -n "Beginning shuffle at" "$SHUFFLE_LOG" 2>/dev/null | tail -1 | cut -d: -f1)
  if [ -n "$LAST_RUN_START" ]; then
    RUN=$(sed -n "${LAST_RUN_START},\$p" "$SHUFFLE_LOG")
    SHUFFLE_WINDOW=$(echo "$RUN" | grep -oP 'Finally, using: \(\K\d+-\d+' | tail -1)
    if [ -n "$SHUFFLE_WINDOW" ]; then
      WSTART=$(echo "$SHUFFLE_WINDOW" | cut -d'-' -f1)
      WEND=$(echo "$SHUFFLE_WINDOW" | cut -d'-' -f2)
      WSW=$((WEND - WSTART))
    fi
  fi

  # --- npz 数据统计：训练窗口内数据按来源模型的 ELO 区间分桶
  # 缓存 key = 阶段 + shuffle 窗口：只在 阶段切换/新 cycle(shuffle 窗口变) 时重算；
  # 不随 npz 文件列表/ELO 表变化重算，避免 selfplay 期间每轮都 mmap 全部 npz 导致卡顿 ---
  NPZ_LIST=$(find "$BASEDIR"/selfplay -path "*/tdata/*.npz" 2>/dev/null | sort)
  NPZ_COUNT=$(echo "$NPZ_LIST" | grep -c ".npz" 2>/dev/null || echo 0)

  CACHE_KEY="${PHASE:-?}|${WSTART:-?}-${WEND:-?}|${ELO_BUCKET}"
  CACHED_KEY=""; SERIES_STATS=""
  if [ -f "$CACHE_FILE" ]; then
    CACHED_KEY=$(sed -n '1p' "$CACHE_FILE" 2>/dev/null)
    SERIES_STATS=$(tail -n +2 "$CACHE_FILE" 2>/dev/null)
  fi

  if [ "$CACHE_KEY" != "$CACHED_KEY" ] || [ -z "$CACHED_KEY" ]; then
    if [ -n "$NPZ_LIST" ]; then
      SERIES_STATS=$(echo "$NPZ_LIST" | $PYTHON -c "
import numpy as np, sys, os, re
from collections import defaultdict
wstart = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else -1
wend = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else -1
elomd = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else ''
bw = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else 800
elo = {}
if elomd and os.path.exists(elomd):
    for line in open(elomd, encoding='utf-8', errors='ignore'):
        m = re.match(r'^\| \d{4}-\d{2}-\d{2}.*?\| (\S+) \|.*?\*\*([\d.]+)\*\*', line)
        if m: elo[m.group(1)] = float(m.group(2))
tierstats = defaultdict(int)
files = []
for f in sys.stdin.read().strip().split('\n'):
    if not f: continue
    try:
        files.append((os.path.getmtime(f), f))
    except OSError:
        continue
window_rows = (wend - wstart) if (wstart > 0 and wend > wstart) else -1
if window_rows > 0 and files:
    files.sort(reverse=True)
    cum = 0
    for _, f in files:
        if cum >= window_rows: break
        series = f.split('/selfplay/')[1].split('/')[0]
        try:
            rows = len(np.load(f, mmap_mode='r')['binaryInputNCHWPacked'])
        except:
            continue
        if rows <= 0: continue
        ov = min(rows, window_rows - cum)
        e = elo.get(series)
        if e is None: tierstats['NA'] += ov
        else: tierstats[int(e)//bw*bw] += ov
        cum += rows
for t in sorted((k for k in tierstats if k != 'NA'), reverse=True):
    if tierstats[t] > 0: print('T %d %d' % (t, tierstats[t]))
if tierstats.get('NA', 0) > 0: print('T NA %d' % tierstats['NA'])
" "$WSTART" "$WEND" "$BASEDIR/ELO_TRACKER.md" "$ELO_BUCKET")
    fi
    { echo "$CACHE_KEY"; echo "$SERIES_STATS"; } > "$CACHE_FILE"
  fi

  if [ -n "$WSTART" ]; then
    echo "数据: ${NPZ_COUNT} npz | 训练窗口: [${WSTART}-${WEND}] ${WSW}行"
    if echo "$SERIES_STATS" | grep -q '^T '; then
      echo "$SERIES_STATS" | awk -v w="$WSW" -v b="$ELO_BUCKET" '$1=="T"{pct = (w>0) ? sprintf(" (%5.1f%%)", 100*$3/w) : ""; if ($2=="NA") printf "  无ELO记录: %10d 行%s\n", $3, pct; else printf "  ELO %d-%d: %10d 行%s\n", $2, $2+b-1, $3, pct}'
    else
      echo "  训练窗口内暂无数据"
    fi
  fi

  fi

  # --- 阶段详情 ---
  echo ""
  if [ "$PHASE" = "Selfplay" ] || [ -n "$SP_PID" ]; then
    # "Started N games" 是累计开局计数（每 10 局记一次）；game thread 行只在换模型时出现，不能用来计数
    SP_STARTED=$(grep "Started" "$LATEST_SP_LOG" 2>/dev/null | tail -1 | grep -oP '\d+(?= games)')
    SP_STARTED=${SP_STARTED:-0}
    # 已完成局数：统计本次 selfplay 会话（最新日志开始后）写入的 sgfs，避免混入旧数据
    SGF_DIR="$BASEDIR/selfplay/${SP_MODEL}/sgfs"
    SP_DONE=0
    if [ -d "$SGF_DIR" ]; then
      SESSION_START=$(head -1 "$LATEST_SP_LOG" 2>/dev/null | grep -oP '^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}' | head -1)
      if [ -n "$SESSION_START" ]; then
        SP_DONE=$(find "$SGF_DIR" -name "*.sgfs" -newermt "$SESSION_START" 2>/dev/null | xargs -r grep -o '(;' 2>/dev/null | wc -l)
      fi
    fi
    echo "阶段: Selfplay | 已启动: ${SP_STARTED}/${NUM_GAMES} | 已完成: ${SP_DONE}"
    echo "  棋盘: 7-19路 ($(basename "$SELFPLAY_CFG")) | maxVisits=$SELFPLAY_VISITS"

  elif [ "$PHASE" = "Gatekeeper" ] || [ -n "$GK_PID" ]; then
    NEW_MODEL=$(ls "$BASEDIR"/modelstobetested/ 2>/dev/null | head -1)
    GK_LOG=$(ls -t "$BASEDIR"/gatekeepersgf/log*.log 2>/dev/null | head -1)
    if [ -n "$NEW_MODEL" ] && [ -n "$GK_LOG" ]; then
      GK_SNAP=$(cat "$GK_LOG")
      PAIR=$(echo "$GK_SNAP" | grep "Data write loop starting for neural net:" | tail -1)
      BASELINE=$(echo "$PAIR" | grep -oP 'neural net: \K\S+')
      CANDIDATE=$(echo "$PAIR" | grep -oP 'vs \K\S+')
      [ -n "$CANDIDATE" ] && NEW_MODEL="$CANDIDATE"
      # 一个 gatekeeper log 可能含多个候选（同一 cycle 依次测试）：只统计当前候选段
      # （最后一次 "Found new candidate" 之后），避免把上一场已结束的胜局混入
      GK_SEG=$(awk '/Found new candidate neural net/{last=NR} {lines[NR]=$0} END{for(i=last+1;i<=NR;i++) print lines[i]}' "$GK_LOG")
      [ -z "$GK_SEG" ] && GK_SEG="$GK_SNAP"
      WINS_NEW=$(echo "$GK_SEG" | grep -c "winner.*$NEW_MODEL" 2>/dev/null)
      WINS_OLD=$(echo "$GK_SEG" | grep -c "winner.*$BASELINE" 2>/dev/null)
      DRAWS=$(echo "$GK_SEG" | grep -cP "Game \d+: (draw|noresult)" 2>/dev/null)
      WINS_NEW=${WINS_NEW:-0}
      WINS_OLD=${WINS_OLD:-0}
      DRAWS=${DRAWS:-0}
      TOTAL_GK=$((WINS_NEW + WINS_OLD + DRAWS))
      echo "阶段: Gatekeeper | 进度: ${TOTAL_GK}/${GATEKEEPER_GAMES} 局"
      echo "  候选: ${NEW_MODEL:-?} : ${WINS_NEW} 胜"
      echo "  基线: ${BASELINE:-?} : ${WINS_OLD} 胜"
      [ "$DRAWS" -gt 0 ] 2>/dev/null && echo "  和棋: $DRAWS"
      if [ "$TOTAL_GK" -gt 0 ] 2>/dev/null; then
        RATE=$(awk "BEGIN {printf \"%.1f\", ($WINS_NEW + $DRAWS/2) / $TOTAL_GK * 100}" 2>/dev/null)
        PTS=$(awk "BEGIN {printf \"%.1f\", $WINS_NEW + $DRAWS / 2}" 2>/dev/null)
        echo "  候选得分率: ${RATE}% (${PTS}/${TOTAL_GK})"
      fi
      # 19路得分率：log 行不含棋盘大小，从当前 gatekeeper 段的 sgfs（含 SZ[19]）统计
      GK19=""
      if [ -n "$NEW_MODEL" ] && [ -n "$GK_LOG" ]; then
        GK_SGFS_START=$(head -1 "$GK_LOG" 2>/dev/null | grep -oP '^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}' | head -1)
        GK_SGFS=""
        [ -n "$GK_SGFS_START" ] && GK_SGFS=$(find "$BASEDIR"/gatekeepersgf -name "*.sgfs" -newermt "$GK_SGFS_START" 2>/dev/null | head -1)
        if [ -n "$GK_SGFS" ]; then
          GK19=$($PYTHON -c "
import re, sys
data = open(sys.argv[1], encoding='latin1').read()
cand = sys.argv[2]
games = re.findall(r'\(;FF\[4\]GM\[1\]SZ\[(\d+)\]PB\[([^\]]*)\]PW\[([^\]]*)\].*?RE\[([^\]]*)\]', data)
tot = wins = 0
for sz, pb, pw, re_ in games:
    if sz == '19':
        tot += 1
        if re_[:1] == 'B' and pb == cand: wins += 1
        elif re_[:1] == 'W' and pw == cand: wins += 1
        elif re_[:1] not in 'BW': wins += 0.5
print('%g/%d' % (wins, tot) if tot else '')
" "$GK_SGFS" "$NEW_MODEL")
        fi
      fi
      if [ -n "$GK19" ]; then
        W=$(echo "$GK19" | cut -d/ -f1); T=$(echo "$GK19" | cut -d/ -f2)
        R19=$(awk "BEGIN {printf \"%.1f\", 100*$W/$T}" 2>/dev/null)
        echo "  19路得分率: ${R19}% (${GK19})"
      fi
    else
      echo "阶段: Gatekeeper | 无待测试模型"
    fi
    echo "  棋盘: 9-19路 ($(basename "$GATEKEEPER_CFG")) | maxVisits=$GATEKEEPER_VISITS | ${GATEKEEPER_GAMES}局/轮"

  elif [ "$PHASE" = "Train" ]; then
    STEP=$(grep -oP 'Global step: \K\d+' "$TRAIN_LOG" 2>/dev/null | tail -1)
    echo "阶段: Train | epoch 起始步数: ${STEP:-?} | batch=128 | epoch≈100K"

  elif [ "$PHASE" = "Shuffle" ]; then
    echo "阶段: Shuffle | min=${SHUFFLE_MINROWS}行"

  elif [ "$PHASE" = "Download" ]; then
    echo "阶段: 官方数据下载 / 解压校验"

  elif [ "$PHASE" = "Stopped" ]; then
    echo "阶段: 已停止（显示最近运行的数据）"

  elif [ "$PHASE" = "Export" ]; then
    echo "阶段: Export / 周期收尾"

  else
    if [ -n "$SP_PID" ]; then
      echo "阶段: Selfplay (初始随机数据) | PID=$SP_PID"
    else
      echo "阶段: 等待中..."
    fi
  fi

  # --- GPU ---
  GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null)
  echo ""
  echo "GPU: $GPU"

  # --- 训练指标：最新导出模型 vs 上一个导出模型 ---
  echo ""
  if [ "$OFFICIAL" != 1 ] && [ -f "$TRAIN_LOG" ] && grep -q "SAVING MODEL FOR EXPORT" "$TRAIN_LOG" 2>/dev/null; then
    # 每个导出模型：取 "SAVING MODEL FOR EXPORT" 前最近一条 p0loss 行（导出时刻的指标）
    METRICS=$($PYTHON - "$TRAIN_LOG" <<'PYEOF'
import sys, re
path = sys.argv[1]
models = []  # (s编号, {指标})
cur = None
last_metric = None
for ln in open(path, errors='ignore'):
    m = re.search(r'SAVING MODEL FOR EXPORT TO: .*?_run-s(\d+)-d\d+', ln)
    if m:
        models.append((int(m.group(1)), last_metric))
        last_metric = None
        continue
    if re.search(r'p0loss', ln):
        last_metric = ln
def pick(m, key):
    if m is None: return None
    r = re.search(key + r' = ([\d.]+)', m)
    return r.group(1) if r else None
if len(models) >= 2:
    a, b = models[-1], models[-2]
    keys = [('p0loss', 'p0loss'), ('vloss', ', vloss'), ('sloss', ', sloss'), ('pacc1', ', pacc1'), ('ptentr', ', ptentr')]
    out = [f"MODEL_A {a[0]}", f"MODEL_B {b[0]}"]
    for k, pat in keys:
        va, vb = pick(a[1], pat), pick(b[1], pat)
        if va is not None and vb is not None:
            out.append(f"{k} {va} {vb}")
    print('\n'.join(out))
PYEOF
)
    if [ -n "$METRICS" ]; then
      MODEL_A=$(echo "$METRICS" | grep '^MODEL_A' | awk '{print $2}')
      MODEL_B=$(echo "$METRICS" | grep '^MODEL_B' | awk '{print $2}')
      P0LOSS=$(echo "$METRICS" | grep '^p0loss' | awk '{print $2}')
      P0LOSS_B=$(echo "$METRICS" | grep '^p0loss' | awk '{print $3}')
      VLOSS=$(echo "$METRICS" | grep '^vloss' | awk '{print $2}')
      VLOSS_B=$(echo "$METRICS" | grep '^vloss' | awk '{print $3}')
      SLOSS=$(echo "$METRICS" | grep '^sloss' | awk '{print $2}')
      SLOSS_B=$(echo "$METRICS" | grep '^sloss' | awk '{print $3}')
      PACC=$(echo "$METRICS" | grep '^pacc1' | awk '{print $2}')
      PACC_B=$(echo "$METRICS" | grep '^pacc1' | awk '{print $3}')
      PTENTR=$(echo "$METRICS" | grep '^ptentr' | awk '{print $2}')
      PTENTR_B=$(echo "$METRICS" | grep '^ptentr' | awk '{print $3}')
      STEP="$MODEL_A"
      DP0=$(awk -v a="$P0LOSS" -v b="$P0LOSS_B" 'BEGIN{if (a!="" && b!="") printf "%+.4f", a-b}')
      DVLOSS=$(awk -v a="$VLOSS" -v b="$VLOSS_B" 'BEGIN{if (a!="" && b!="") printf "%+.4f", a-b}')
      DSLOSS=$(awk -v a="$SLOSS" -v b="$SLOSS_B" 'BEGIN{if (a!="" && b!="") printf "%+.4f", a-b}')
      DPACC=$(awk -v a="$PACC" -v b="$PACC_B" 'BEGIN{if (a!="" && b!="") printf "%+.5f", a-b}')
      DPTENTR=$(awk -v a="$PTENTR" -v b="$PTENTR_B" 'BEGIN{if (a!="" && b!="") printf "%+.4f", a-b}')
      echo "训练指标 (模型对比: s${MODEL_A} vs s${MODEL_B}):"
      echo "  策略头 p0loss: ${P0LOSS:-?}${DP0:+ (Δ$DP0)}  价值头 vloss: ${VLOSS:-?}${DVLOSS:+ (Δ$DVLOSS)}  评分头 sloss: ${SLOSS:-?}${DSLOSS:+ (Δ$DSLOSS)}"
      echo "  策略准确率 pacc: ${PACC:-?}${DPACC:+ (Δ$DPACC)}  策略熵 ptentr: ${PTENTR:-?}${DPTENTR:+ (Δ$DPTENTR)}"
    else
      echo "训练指标: 数据不足"
    fi
  else
    [ "$OFFICIAL" = 1 ] || echo "训练指标: 尚未开始训练"
  fi

  # ELO_TRACKER.md 由 loop 在 cycle 结束时更新（elo_history.sh），monitor 只读不写
  ELO_MD="$BASEDIR/ELO_TRACKER.md"

  # --- 模型历史 ---
  echo ""
  # 距上次接受模型: ELO_TRACKER.md 顶部行的训练小时 − 最近一条 PASS 行的训练小时。
  # 只用 tracker 已记录的 gatekeeper 时刻，不含当前 cycle 进行中的时间。
  # 行格式: | 日期 | 模型 | 基线 | 结果 | 得分 | ΔELO | ±2σ | 推算ELO | 累计±2σ | 训练小时 |（新结果在最上面）
  SINCE_ACCEPT=$(grep -P '^\| \d{4}-\d{2}-\d{2}' "$ELO_MD" 2>/dev/null | awk -F'|' '
    {
      res = $5; h = $(NF-1)  # $NF 是行尾 "|" 后的空字段, 小时列是倒数第二
      gsub(/ /, "", h); gsub(/ /, "", res)
      if (top == "") top = h
      if (res == "PASS" && lastpass == "") lastpass = h
    }
    END {
      if (top != "" && lastpass != "" && top + 0 >= lastpass + 0)
        printf "%.1f", top - lastpass
    }')
  echo "--- 模型历史 ---"
  echo "最近模型 (距上次接受模型: ${SINCE_ACCEPT:-?} h):"
  # 最近 10 个 cycle：每个 cycle 一个代表模型（有 PASS 取该 cycle 最后一条 PASS 的模型，
  # 全 FAIL 取 sample 最多 = step 最大的模型），与 AVG10/ELO 图口径一致。
  # 日期列来自 gatekeeper log 文件名 → 同一 cycle 内所有测试共享同一日期，按日期分组。
  {
    grep -P '^\| \d{4}-\d{2}-\d{2}' "$ELO_MD" 2>/dev/null | awk -F'|' '
    {
      key = $2
      model = $3; res = $5; delta = $7; elo = $9
      gsub(/ /, "", model); gsub(/ /, "", res); gsub(/ /, "", delta)
      gsub(/\*/, "", elo); gsub(/ /, "", elo)
      if (key != curkey) {
        if (curkey != "") emit(curkey)
        curkey = key; fpass = ""; maxstep = -1; bestfail = ""
      }
      if (res == "PASS" && fpass == "") fpass = model "|" res "|" delta "|" elo
      if (match(model, /-s[0-9]+-/)) {
        step = substr(model, RSTART + 2, RLENGTH - 3) + 0
        if (res != "PASS" && step > maxstep) {
          maxstep = step
          bestfail = model "|" res "|" delta "|" elo
        }
      }
    }
    function emit(k, r) {
      r = (fpass != "" ? fpass : bestfail)
      n++
      if (n <= 10) print k "|" r
    }
    END { if (curkey != "") emit(curkey) }'
  } | while IFS='|' read -r date model res delta elo; do
    if [ "$res" = "PASS" ]; then STATUS="[接受]"; else STATUS="[拒绝]"; fi
    DELTA_STR=""
    [ -n "$delta" ] && DELTA_STR=" (Δ$delta)"
    echo "  $STATUS $date  $model  ELO=$elo$DELTA_STR"
  done
}

compute_sig() {
  stat -c '%Y' "$LOOP_LOG" "$TRAIN_LOG" "$SHUFFLE_LOG" 2>/dev/null
  md5sum "$ELO_MD" 2>/dev/null | cut -d' ' -f1
  ls -t "$BASEDIR"/selfplay/log*.log "$BASEDIR"/gatekeepersgf/log*.log 2>/dev/null | head -2 | xargs -r stat -c '%Y' 2>/dev/null
  ls "$BASEDIR"/models "$BASEDIR"/rejectedmodels "$BASEDIR"/modelstobetested "$BASEDIR"/torchmodels_toexport 2>/dev/null | wc -l
  if [ "$OFFICIAL" = 1 ]; then
    stat -c '%Y %s' "$BASEDIR"/officialshuffled/*/shuffle_*.log "$BASEDIR"/officialdata/raw/*/manifest.json 2>/dev/null
  else
    find "$BASEDIR"/selfplay -newer "$REF_FILE" -type f 2>/dev/null | wc -l
  fi
}

# 首次立即渲染
render
[ "${KATAGO_MONITOR_ONCE:-0}" = 1 ] && exit 0
touch "$REF_FILE" 2>/dev/null
PREV_SIG="$(compute_sig)"
LAST_RENDER=$(date +%s)

while true; do
  SIG="$(compute_sig)"
  NOW=$(date +%s)
  if [ "$SIG" != "$PREV_SIG" ] || [ $((NOW - LAST_RENDER)) -ge "$MAX_REFRESH" ]; then
    render
    touch "$REF_FILE" 2>/dev/null
    LAST_RENDER="$NOW"
    PREV_SIG="$(compute_sig)"
  fi
  sleep "$POLL_INTERVAL"
done
