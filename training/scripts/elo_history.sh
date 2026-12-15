#!/bin/bash
# 扫描所有 gatekeeper log，按时间顺序推算 ELO 链（瘦 wrapper，逻辑在 train_events.py）
# 基准: random init = 0 ELO
# 每个 gatekeeper 周期计算 candidate vs baseline 的 ΔELO，通过则 baseline 更新
# --light: 跳过 elo_chart.png 生成 (monitor 自动调用时用)

BASEDIR="${KATAGO_BASEDIR:-/home/xfang/KataGo-xf/training}"
TRACKER_FILE="$BASEDIR/ELO_TRACKER.md"

ARGS="--basedir $BASEDIR --tracker $TRACKER_FILE"
[ "$1" = "--light" ] && ARGS="$ARGS --light"

# 额外参数透传（默认 data；也可用 --x-mode step|hours）
exec python3 "$BASEDIR/scripts/train_events.py" $ARGS "$@"
