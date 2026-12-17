# RTX 5070 Ti 单卡 · mix256 初期自对弈指南

2026-12-16 · 已核对官方 master `3bb29ccc` · WSL / Bash · 19×19

**A01 已在第 15 轮结束后停止。** [实训复盘与下一轮设计](Mix256A01.zh-CN.md)记录过早 Pass、混合棋盘历史对照及 128 线程结果。下文的 19 路与 64 线程用于复现起始配置。新实验另取目录，保留 A01 的 STOP。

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

`maxRowsPerTrainFile = 10000` 是[单个训练文件上限](../cpp/configs/training/selfplay1.cfg)，`SHUFFLE_MINROWS=100000` 是[累计启动门槛](../python/selfplay/synchronous_loop.sh#L63)。旧归档首个候选 `s116992-d201581` 对 random 得 110/116，`d` 是累计数据位置。两项原值都保留，冷启动期间继续使用同一套自对弈流程。如果首批确实不足，保留已写数据，正常再跑一批。[shuffle.py](../python/shuffle.py#L1090) 此时会提前返回，包装脚本在缺 `train.json` 时会报错，不能把其他损坏或磁盘错误也当成行数不足。

[门测](../cpp/command/gatekeeper.cpp#L272)默认 0.5，55% 由命令行设置。200 局对应 110 分，和棋按设置折分。提前结束时保留实际分数、局数和原生判定。以独立、无和棋、真实胜率 50% 的简化假设计算，200 局得至少 110 胜的概率仍约 8.95%。因此 55% 用于选择产数模型，链式 Elo 仅看趋势。记录器在首个候选及以后每 5 次门测备份一次训练断点。另可选棋力接近的固定对手做 24 对开局换色筛查，保留输局和未通过者。初期以 b6c96 为参照，随后加旧 NBT `s135522816`，单独记 19 路完整对局成绩。

## 迁移清单

旧分支 `origin/archive/xf-training-20260916`，记录点 `00f2e981`。只读提取工具即可。旧训练目录、Windows 自动覆盖路径和旧环境全部隔离，**没有旧分支也能开跑**。

| 优先级 | 来源 | 处理方式 |
|---|---|---|
| 开跑必需 | 当前 `python/selfplay/{synchronous_loop,shuffle,train,export_model_for_selfplay}.sh`、同目录 Python 辅助文件、`python/*.py`、`python/katago`、`python/muon` | 沿用当前主流程及三个阶段脚本。下文把无限循环拆为单轮执行，保留原生 shuffle 发布检查、训练恢复和 SWA 导出。旧版主循环仅参考门测参数与日志 |
| 开跑必需 | 当前 `cpp/configs/training/{selfplay1,gatekeeper1}.cfg`、CUDA 可执行文件 | 复制到本次运行快照并设置 19 路。拒绝旧 1600/100、多棋盘、硬编码 TRT 路径或将 rejected 权重同步到 Windows 的逻辑 |
| 首轮后可用 | [已迁移的工具](../python/selfplay/mix256/) | 先恢复这三份。指定本次目录，Elo 起点设为 random。loss 图从 0 样本开始，禁用旧参考线。data_stats 已识别 mix256 |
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
export KATAGO_BASEDIR="${KATAGO_BASEDIR:-$HOME/katago-runs/mix256-rsnh-a01}"
D="$KATAGO_BASEDIR"
S="$D/scripts/dated/$(date +%Y%m%d-%H%M%S)"
test -x "$ENGINE"
"$ENGINE" version
python3 -c 'import torch, numpy, psutil; print(torch.__version__); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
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

本分支已将 A01 实际使用的基础架构注册到 [modelconfigs.py](../python/katago/train/modelconfigs.py)，无需再向快照插入代码。每轮开始读取一次 `snapshot.path`，该轮的训练和门测使用同一份快照。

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

使用 [A01 训练脚本](../python/selfplay/mix256/)。在刚创建的新目录安装一次，先激活训练环境。采样器依赖 nvidia-smi，记录器依赖 NumPy 和 matplotlib。若绘图包只装在系统 Python，提前设置 `KATAGO_CHART_PYTHON=/usr/bin/python3`。CUDA 和 cuDNN 的库路径按本机设置。

```bash
T="$ROOT/python/selfplay/mix256"
mkdir "$D/tools"
cp "$T"/{record,train_events,loss_curves,data_stats,selfplay_stats}.py "$D/tools/"
cp "$T"/{env,launch,sample}.sh "$D/"
cp "$T/cycle.sh" "$S/"
bash -n "$S/cycle.sh"
```

### 4. 启动和恢复

在已经激活相同环境的专用 tmux 中运行。恢复时直接设置 `D` 为已有目录，确认没有其他训练实例，检查停止标志和导出队列。采样器每个 run 只需启动一次。新开 tmux 时确认 PATH、库路径和绘图解释器也已传入。

```bash
tmux new-session -d -s mix_gpu bash "$D/sample.sh"
bash "$D/launch.sh" once
```

`once` 在空目录中会继续生产数据，直到第一轮有足够样本完成训练。初次 shuffle 只有明确报告不足 10 万行且没有训练目录时才归为冷启动。其他异常会中止循环，见 `loop.log`。检查 `cycles.csv`、`logs/<轮次>/stages` 和模型目录。

1. 首批来自 `selfplay/random/`。核对 shuffle 的 `range[1]` 和累计自产行数。
2. 核对 Aurora、BF16、周期倍率、SWA、样本增量和 checkpoint。训练额度不足时，未导出也可以正常结束一轮。
3. 累计每 4 个 epoch 导出一次，按本轮实际导出的模型名核对 55% 门测。未通过仍保留训练状态，Selfplay 只加载最近接受者。
4. 验收后在同一 tmux 中执行 `bash "$D/launch.sh" continuous`。执行 `touch "$D/STOP"` 后会在轮末退出，标志保留。确认有意恢复后再清除。仅运行 `cycle.sh` 会跳过轮末记账。

**保留和恢复。** 使用原 `D`、原 `snapshot.path` 和同一 RUN 重启。按轮恢复，中断后可能多跑一批自对弈。若中断在导出期间，先检查 `torchmodels_toexport/`、`*.exported` 和门测队列，有未完成导出时先在快照目录重跑原导出命令并核对产物。遇到半成品先保留排查。门测未过仍从 `train/<run>/checkpoint.ckpt` 接着训练。每个观察点在轮间备份这份完整 checkpoint、对应已接受模型、运行快照及日志。导出的精简 checkpoint 不含完整优化器状态。保留全部 `selfplay/*/{tdata,sgfs}`，含早期 random，连同配置和版本定期备份，监控剩余空间。shuffle 的临时副本不能代替原始数据。

### 5. 查看进度

在仓库根目录运行 `KATAGO_BASEDIR="$D" python3 dashboard/server.py`，访问 [localhost:8765](http://localhost:8765)。页面只读，每 5 秒刷新，显示最近 100 轮。实时门测得分率按胜局加半数和局及无结果局计算，绿色表示当前达到 55%，最终以原生判定为准。监控默认按每轮 500 局、门测上限 200 局、4 epoch 和 55% 显示。链式 Elo 与独立 [BT 评分器](GlobalElo.zh-CN.md) 分开查看。

```bash
python3 "$D/tools/data_stats.py" "$D"
python3 "$D/tools/train_events.py" --basedir "$D" --light
```
