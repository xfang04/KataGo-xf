# RTX 5070 Ti 单卡 · mix256 初期自对弈指南

2026-12-16 · 已核对官方 master `3bb29ccc` · WSL / Bash · 19×19

**先从零跑一条线，验收首个完整闭环，再观察 12、24、72 GPU 小时。** 保留从 random 开始的全部原始自对弈数据。初期不加载旧 checkpoint，不引入旧 NPZ、官方 NPZ、教师标注或混池。旧 NBT 只作日后固定对手。已有环境可直接跳到[执行步骤](#在-5070-ti-上执行)，原始[测速及历史记录](SmallModelTraining.zh-CN.md#5070-ti-性能实测)另存。

## 首轮配置

| 项目 | 本次选定 | 如何核对 |
|---|---|---|
| 架构 | `b2b3c256h4nbttflrs-fson-silu-rsnh`，2,899,137 个可训练参数 | 2 个卷积 NBT2 + 3 个 TF NBT2，256/128 通道，4×32，FFN 384，6 层注意力，可学习 RoPE |
| 自对弈 | 每轮 500 局，CUDA + cuDNN，19 路正方形，保留上游规则与贴目变化 | 600/100 visits，廉价搜索概率 0.75，游戏并发 / 最大 batch / 每模型推理线程为 64/64/1，每局 1 搜索线程 |
| 训练 | 单卡 BF16，batch 128，Aurora + 辅助 Adam，`-wd-floor-frac 0.05` | 保留默认 Lookahead 6/0.5、默认预热、NS 5 步和输出组 LR 因子 0.5 |
| 学习率 | 每次导出跨 4 个 epoch，低 2、高 8、上升 2、下降 2 | 日志应依次显示 `4.5 → 8 → 4.5 → 2`，它们是倍率 |
| 样本 | 每 epoch 目标 24,576 行，每轮最多 4 个 epoch，满轮目标 **98,304 行** | 满额约 768 个 batch。按实际 `global_step_samples` 增量记账 |
| 训练额度 | 首次可用 98,304，之后每新增一行补 4，额度上限 98,304 | 额度不足就继续产数。每 4 个已完成 epoch 导出一次，至多一个新候选/轮 |
| SWA | 每 12,288 样本尝试更新，`-swa-scale 2` | 满轮名义 8 次，取决于 Lookahead 同步。导出使用 SWA |
| 门测 | 19 路，最多 200 局，双方 150 visits，**55%**，允许原生提前结束 | 每次调用都传 `-required-candidate-win-prop 0.55`，日志确认。首个候选也对 random 过门 |
| 归档 | 独立持久目录，单个训练进程 | 原始 NPZ、SGF、训练状态、候选、配置快照、日志均留在本轮目录 |

### 为什么加 -rsnh，为什么选 Aurora

[官方架构表](NetworkArchitectures.md#L384)中，TF2 b10c384 与 TF3 b10c512 用 `-fson-silu-rsnh`，TF3 b11c768 用 `-fson-silu`。本次参考同为 NBT2 的 TF2。`-rsnh` 把主干末端、策略和价值头之前的 BatchNorm 换成[空间 RMSNorm](../python/katago/train/model_pytorch.py#L265)，每个局面按所有通道和有效交叉点计算一个 RMS，消除这一层对同批其他局面及运行均值的依赖。注意力头仍是 4 个。先不加 `-bnh`、`-rvgl` 或 `-rvglr`。

本机 CPU 已验证两个版本参数量相同，加后缀的版本可随机初始化并导出 v17。原测速的 60,211 行/小时来自**无后缀版** 64/64/1，95,709 来自 128/64/2 的 48 手短局。原训练步测速用 SGD。新组合的速度和棋力仍需实测，先不要套用旧的 `KATAGO_PERF_CONFIG`。

[上游调优示例](../python/tune_training_perf.py#L33)使用 Aurora 和 0.05 权重衰减下限比例。[训练器](../python/train.py#L386)将 Aurora 作为 Muon 变体，适用的主干矩阵走 Aurora，其他组走辅助 Adam。0.05 用于按初始化尺度保护很小的通道，不是把 weight decay 设成 0.05。本次采用这两项，其他调优示例参数不一并搬入。**上游提供实现和示例，未给出本混合架构的最优配方。**

### 学习率和每轮手数

旧脚本的 `-lr-scale-auto2 1.0` 会从 12 倍开始，按累计训练样本衰减。上游还支持显式分段 `-lr-schedule` 和[按导出周期变化的 LR](../python/train.py#L623)。首轮选后者，期望较大的更新在周期中间发生，导出前降低学习率。三者互斥。周期倍率不会自动随总样本量衰减，先在 2M 样本结束预热时和 24、72 小时复核，不预设整月沿用。

- 2 和 8 是本次试验值。按平方根插值，第一步已上升一半，最后一步回到低点。周期位置由 checkpoint 的 `export_cycle_counter % 4` 决定，重启或未过门均不重置。
- [训练器计算](../python/train.py#L1224)还叠加预热和参数组缩放。单卡 batch 128，首个 epoch 的 `normal` 组初始日志 LR 约为 `1.33 × 0.00003 × 4.5 × (1/20) × 2 × √(128/256) ÷ 0.5 = 2.54e-5`。预热结束后该组峰值约 `9.03e-4`。这些值用于核对日志，不能直接填成 `-lr-scale`，也不等于每个矩阵的实际更新量。
- 500 局 × 280 手 × 25% 约为 35,000 次非廉价搜索。实际写入行数还受减访、分支和权重采样影响。旧档首几轮数据增量约 4 万行，初期目标约 10 万训练样本，接近旧记录的量级。新增 35,000 行时补充额度 140,000，封顶 98,304。新增 15,000 行且无余额时，60,000 额度通常只够 2 个 epoch。
- [训练器](../python/train.py#L1474)按完整文件随机取整。将 shuffle 输出文件从约 70,000 行缩至约 8,192 行，以免单个文件远超一个 epoch。实际样本可高于或低于目标。`-no-repeat-files` 阻止同一 shuffle 重读文件，后续重新 shuffle 仍可抽到历史局面。`-allow-partial-final-epoch` 允许最后不足一整份时使用余量，也会推进导出计数。没有候选时，下一轮继续用当前已接受模型。
- [SWA](../python/train.py#L1920)只在 Lookahead 同步时更新。缩短周期、取较短平均，目的是让早期权重跟上快速变化的棋力。检查日志中 `Accumulating SWA` 的次数和首次导出前是否已有更新。

### 原生 random 冷启动与 55% 门测

让 `models/` 保持空目录。[引擎](../cpp/dataio/loadmodel.cpp#L77)自动使用 `random` 产数，首次训练才由 PyTorch 初始化 mix256。不要把测速导出的随机权重放进 `models/`。也不要用第一次训练出的网络直接覆盖基准。

`maxRowsPerTrainFile = 10000` 是[单个训练文件上限](../cpp/configs/training/selfplay1.cfg)，`SHUFFLE_MINROWS=100000` 是[累计启动门槛](../python/selfplay/synchronous_loop.sh#L63)。旧归档首个候选 `s116992-d201581` 对 random 得 110/116，`d` 是累计数据位置。两项原值都保留，不额外造数据或专门写冷启动循环。如果首批确实不足，保留已写数据，正常再跑一批。[shuffle.py](../python/shuffle.py#L1090) 此时会提前返回，包装脚本在缺 `train.json` 时会报错，不能把其他损坏或磁盘错误也当成行数不足。

[门测](../cpp/command/gatekeeper.cpp#L272)默认 0.5，55% 由命令行设置。200 局对应 110 分，和棋按设置折分。提前结束时保留实际分数、局数和原生判定。以独立、无和棋、真实胜率 50% 的简化假设计算，200 局得至少 110 胜的概率仍约 8.95%。因此 55% 用于选择产数模型，链式 Elo 仅看趋势。每 5 轮留一个快照，选棋力接近的固定对手做 24 对开局换色筛查，保留输局和未通过者。初期以 b6c96 为参照，随后加旧 NBT `s135522816`，单独记 19 路完整对局成绩。

## 迁移清单

旧分支 `origin/archive/xf-training-20260916`，记录点 `00f2e981`。只读提取工具即可。旧训练目录、Windows 自动覆盖路径和旧环境全部隔离，**没有旧分支也能开跑**。

| 优先级 | 来源 | 处理方式 |
|---|---|---|
| 开跑必需 | 当前 `python/selfplay/{synchronous_loop,shuffle,train,export_model_for_selfplay}.sh`、同目录 Python 辅助文件、`python/*.py`、`python/katago`、`python/muon` | 沿用当前主流程及三个阶段脚本。下文把无限循环拆为单轮执行，保留原生 shuffle 发布检查、训练恢复和 SWA 导出。旧版主循环仅参考门测参数与日志 |
| 开跑必需 | 当前 `cpp/configs/training/{selfplay1,gatekeeper1}.cfg`、CUDA 可执行文件 | 复制到本次运行快照并设置 19 路。拒绝旧 1600/100、多棋盘、硬编码 TRT 路径或将 rejected 权重同步到 Windows 的逻辑 |
| 首轮后可用 | 旧 `training/scripts/{train_events.py,loss_curves.py,data_stats.py}` | 先恢复这三份。指定本次目录，Elo 起点设为 random。loss 图从 0 样本开始，禁用旧参考线。data_stats 旧架构名单没有 mix256，可按候选查看，后续再补前缀 |
| 首轮后调整 | 旧 `training/scripts/monitor.sh` | 保留阶段、用时和 GPU 展示。指定新目录、解释器和快照 cfg，检查进程按本轮目录过滤。移除旧官方数据分支依赖，核对对局数、阈值和日志解析再使用 |
| 外部评测前 | 旧 `python/selfplay/{match_models.sh,elo_calibration.py}` | 两者引用的 `cpp/configs/match_gatekeeper.cfg` 在当前分支缺失。以 [match_example.cfg](../cpp/configs/match_example.cfg) 重建 19 路固定规则、贴目、200 visits、换色开局配置，使用同一 CUDA 引擎。先核验模型哈希和黑白计分 |
| 按需迁移 | 旧 `opening_health_check.py`、`opening_edge_check.py`、`elo_history.sh` | 清理旧路径及 TRT 依赖，避免与 selfplay 抢卡。开局检查仅作诊断 |
| 本阶段跳过 | `official_*`、`shadow_*`、`teacher_*`、旧模型配置全集 | 不启动其他产数、补训或评测进程，不把旧的 ELO_TRACKER.md 写入新目录 |

## 在 5070 Ti 上执行

以下 Bash 块按顺序执行。进入专用 tmux 会话，在本分支仓库根目录激活训练用的 Python 3 环境，确认没有其他作业占卡。使用 [已编译的 CUDA 引擎](SmallModelTraining.zh-CN.md#5070-ti-上的引擎选择与编译)，若路径不同，先设置 `KATAGO_BIN`。输出放在 WSL 文件系统的持久目录。首段只运行一次。恢复时直接进入“启动和恢复”。

### 1. 准备独立快照与配置

```bash
set -euo pipefail
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
unset KATAGO_PERF_CONFIG
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
ENGINE=${KATAGO_BIN:-"$ROOT/build/cuda/katago"}
export KATAGO_BASEDIR="$HOME/katago-runs/mix256-rsnh-a01"
D="$KATAGO_BASEDIR"
S="$D/scripts/dated/$(date +%Y%m%d-%H%M%S)"
test -x "$ENGINE"
"$ENGINE" version
python3 -c 'import torch, numpy; print(torch.__version__); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
mkdir -p "$(dirname "$D")"
mkdir "$D"
mkdir -p "$S/bin" "$D"/{models,modelstobetested,rejectedmodels,gatekeepersgf,selfplay,logs,shufflescratch,preflight}
cp python/*.py python/selfplay/*.py python/selfplay/*.sh "$S/"
cp -R python/katago python/muon "$S/"
cp "$ENGINE" "$S/bin/katago"
cp cpp/configs/training/selfplay1.cfg "$S/selfplay.cfg"
cp cpp/configs/training/gatekeeper1.cfg "$S/gatekeeper.cfg"
git rev-parse HEAD > "$S/revision.txt"
git diff HEAD -- python cpp/configs/training > "$S/source.diff"
"$S/bin/katago" version 2>&1 | tee "$S/engine.txt"
grep -i 'CUDA backend' "$S/engine.txt"
printf '%s\n' "$S" > "$D/snapshot.path"
cd "$S"
python3 - <<'PY'
from pathlib import Path
import re
p = Path("katago/train/modelconfigs.py")
s = p.read_text()
marker = "base_config_of_name = {"
assert s.count(marker) == 1 and '"b2b3c256h4nbttflrs":' not in s
p.write_text(s.replace(marker, marker + '''
    "b2b3c256h4nbttflrs": {**b4c256h4nbttflrs, "block_kind": [
        ["block1", "bottlenest2"],
        ["block2", "bottlenest2"],
        ["block3", "bottlenest2transformerropesg"],
        ["block4", "bottlenest2transformerropesg"],
        ["block5", "bottlenest2transformerropesg"],
    ]},
'''))
for file, settings in [
    ("selfplay.cfg", dict(numGameThreads=64, nnMaxBatchSize=64, maxVisits=600,
                          cheapSearchVisits=100, cheapSearchProb=0.75)),
    ("gatekeeper.cfg", dict(numGameThreads=64, nnMaxBatchSize=64,
                            maxVisits=150, numGamesPerGating=200)),
]:
    p = Path(file)
    s = p.read_text()
    settings.update(bSizes=19, bSizeRelProbs=1, allowRectangleProb=0,
                    numSearchThreads=1, numNNServerThreadsPerModel=1)
    for key, value in settings.items():
        s, n = re.subn(r"^" + key + r"[ \t]*=.*$", f"{key} = {value}", s, flags=re.M)
        assert n == 1, (file, key, n)
    p.write_text(s)
PY
```

这一步只在运行快照中注册基础架构，后缀由当前 [modelconfigs.py](../python/katago/train/modelconfigs.py#L1993) 自动生成。源仓库保持不变。后续训练必须使用同一份快照。若已正式注册该基础名，先核对结构，再跳过插入部分。

### 2. 做一次隔离的加载检查

```bash
cd "$S"
KIND=b2b3c256h4nbttflrs-fson-silu-rsnh
python3 export_model_pytorch.py -export-random-initialized-model "$KIND" \
  -export-dir "$D/preflight" -model-name mix256-check -filename-prefix model
./bin/katago benchmark -model "$D/preflight/model.bin" \
  -config "$ROOT/cpp/configs/gtp_example.cfg" -boardsize 19 \
  -threads 8 -visits 100 -numpositions 2 -no-server-thread-test -no-half-batch-size-test
```

确认 CUDA 加载了预检文件、没有 OOM。`preflight/` 与 `models/` 平级，预检结果不参与训练。若有多个引擎，核对 `engine.txt` 中的 revision 和 backend。

### 3. 保存单轮入口

下面使用当前 [同步脚本](../python/selfplay/synchronous_loop.sh) 的阶段顺序。每轮开始先测遗留候选，导出后立即门测，避免最后一个候选滞留。未过门保留最新训练状态，继续由已接受的模型产数。

```bash
cat > "$S/cycle.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
D="$KATAGO_BASEDIR"
cd "$(cat "$D/snapshot.path")"
KIND=b2b3c256h4nbttflrs-fson-silu-rsnh
RUN="$KIND"_run
exec 9>"$D/loop.lock"
flock -n 9 || { echo "Another cycle is running"; exit 1; }
run_gate() {
  if compgen -G "$D/modelstobetested/*/model.bin.gz" >/dev/null; then
    echo Gatekeeper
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
echo Selfplay
time ./bin/katago selfplay -config selfplay.cfg -max-games-total 500 \
  -output-dir "$D/selfplay" -models-dir "$D/models" | tee -a "$D/selfplay/stdout.txt"
echo Shuffle
time SKIP_VALIDATE=1 ./shuffle.sh "$D" "$D/shufflescratch" 8 \
  -min-rows 100000 -keep-target-rows 600000 -taper-window-scale 50000 \
  -approx-rows-per-out-file 8192 | tee -a "$D/logs/outshuffle.txt"
echo Train
time ./train.sh "$D" "$RUN" "$KIND" 128 main \
  -use-bf16 -use-aurora -wd-floor-frac 0.05 \
  -lr-cycle-low 2 -lr-cycle-high 8 -lr-cycle-up-epochs 2 -lr-cycle-down-epochs 2 \
  -samples-per-epoch 24576 -epochs-per-export 4 -max-epochs-this-instance 4 \
  -swa-period-samples 12288 -swa-scale 2 \
  -initial-train-bucket-level 98304 -max-train-bucket-per-new-data 4 \
  -max-train-bucket-size 98304 -stop-when-train-bucket-limited \
  -quit-if-no-data -no-repeat-files -sub-epochs 1 -allow-partial-final-epoch
echo Export
time ./export_model_for_selfplay.sh xf-mix256-a01 "$D" 1 | tee -a "$D/logs/outexport.txt"
run_gate
date '+%Y-%m-%d %H:%M:%S%z'
BASH
bash -n "$S/cycle.sh"
```

### 4. 启动和恢复

每次进入新终端，先激活同一 Python 环境。初次仅执行一轮，之后在确认日志正常时再连续执行。WSL 的 `flock` 来自 util-linux。

```bash
set -euo pipefail
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
unset KATAGO_PERF_CONFIG
export KATAGO_BASEDIR="$HOME/katago-runs/mix256-rsnh-a01"
D="$KATAGO_BASEDIR"
S=$(cat "$D/snapshot.path")
bash "$S/cycle.sh" 2>&1 | tee -a "$D/loop.log"
```

首轮通过以下检查再放行后续批次。

1. 空目录实际使用 `random`，产出 `selfplay/random/{tdata,sgfs}`。`shuffleddata/<时间>/train.json` 存在，记录 `range[1]`，确认没有读入旧数据。
2. `train/<run>/stdout.txt` 显示 Aurora、周期倍率表、正常的 LR 和 SWA 更新。检查样本计数递增，loss、梯度和参数均有限。只有一个训练进程，不沿用 SGD 调优结果。
3. 满 4 个 epoch 应有一次导出，日志确认 `Required candidate win prop: 0.55`。检查 `models/` 或 `rejectedmodels/` 的真实去向。下一轮 selfplay 日志应加载最近接受者。若首个候选未通过，基准仍为 random。
4. 若没有导出，检查 epoch 计数、可用文件及 bucket；若连续没有训练增量、出现非有限数或读错权重，先停查，不自动降低门槛。检查每轮自对弈、shuffle、训练、导出和门测的分项时间。

```bash
# 例如再执行 4 轮，到第 5 轮查看检查点和外部对手成绩
for i in 1 2 3 4; do
  bash "$S/cycle.sh" 2>&1 | tee -a "$D/loop.log"
done
```

**保留和恢复。** 使用原 `D`、原 `snapshot.path` 和同一 RUN 重启。按轮恢复，中断后可能多跑一批自对弈。若中断在导出期间，先检查 `torchmodels_toexport/`、`*.exported` 和门测队列，有未完成导出时先在快照目录重跑原导出命令并核对产物。遇到半成品先保留排查。门测未过仍从 `train/<run>/checkpoint.ckpt` 接着训练。每个观察点在轮间备份这份完整 checkpoint、对应已接受模型、运行快照及日志。导出的精简 checkpoint 不含完整优化器状态。保留全部 `selfplay/*/{tdata,sgfs}`，含早期 random，连同配置和版本定期备份，监控剩余空间。shuffle 的临时副本不能代替原始数据。

### 5. 恢复旧监控工具（可选）

在仓库根目录执行。首次提取到独立目录，重复使用时跳过创建和提取。若本机没有归档引用，先单独 fetch 该分支。图表功能需要 matplotlib。旧脚本取出后先对照真实日志检查生成结果，尤其是全胜、全败、提前结束和未通过记录。

```bash
cd "$ROOT"  # 新终端先在仓库根目录设置 ROOT=$(git rev-parse --show-toplevel)
ARCHIVE=origin/archive/xf-training-20260916
git rev-parse --verify "$ARCHIVE"
mkdir "$D/legacy"
git archive "$ARCHIVE" training/scripts/{train_events.py,loss_curves.py,data_stats.py,monitor.sh} \
  | tar -x -C "$D/legacy"
T="$D/legacy/training/scripts"
export KATAGO_ELO_ANCHOR=random
export KATAGO_PYTHON="$(command -v python3)"
export KATAGO_SELFPLAY_CFG="$S/selfplay.cfg" KATAGO_GATEKEEPER_CFG="$S/gatekeeper.cfg"
python3 "$T/data_stats.py" "$D"
python3 "$T/train_events.py" --basedir "$D" --tracker "$D/ELO_TRACKER.md"
python3 "$T/loss_curves.py" --stdout "$D/train/b2b3c256h4nbttflrs-fson-silu-rsnh_run/stdout.txt" \
  --no-ref --min-nsamp 0 --out "$D/loss_curves.png"
```

下一次汇报给出累计 GPU 小时、每轮实际局数和搜索手数、新增 NPZ 行、实际训练样本、导出次数、门测对手和得分、固定对手成绩、全流程耗时与磁盘增长量。成长后固定一份权重，在独立目录分别复测 64/64/1 和 128/64/2 各 500 局，再决定是否切换并发。复测数据不进入正式训练。
