# A02 相对官方同步示例的配置审计

2026-12-17。对照本次实验所基于的 [KataGo 3bb29ccc](https://github.com/lightvector/KataGo/tree/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9)，范围为单机同步示例、A02 四档运行快照、启动参数和影响训练的外层逻辑。官方分布式训练服务的生产配方不在此范围。旧 NBT 和 A01 均未改动。

[完整 163 项 CSV](Mix256A02Config.csv) 包含原值、四档值和变化标志，忽略注释和空白。Selfplay 101 项中改变 5 项，Gatekeeper 62 项中改变 4 项，没有增删键。逐项核对前 6 轮 Selfplay 和第 2–5 轮 Gatekeeper 启动日志，全部与第 0 档一致。以下另列配置文件之外的覆盖项，CSV 不含命令行。

## 训练和 Shuffle

基准为 [同步脚本](../python/selfplay/synchronous_loop.sh)、[Shuffle](../python/selfplay/shuffle.sh) 和 [训练器默认值](../python/train.py)。第 1 轮仅产数。第 6 轮启动后才部署新版，第 7 轮起读取 [共享预算](../python/selfplay/mix256/train_budget.sh)。表中“自选”表示具体值由助手选定，未得到本机棋力对照验证。

第 7 轮起的动态预算初版为 `fa8576c5`。第 11 轮配置 `d97d4955` 改为两步导出和 Cyclic LR 8 → 2。后续方案 B 保留两步导出，改用 Auto2 0.75。下表末列补充了后续决定，实际切换轮次以训练机日志为准。参见 [早期门测对照和同步清单](Mix256A02.zh-CN.md)。

| 参数 | 官方同步示例 | A02 前 6 轮 | 动态预算初版 | 来源和后续决定 |
|---|---|---|---|---|
| samples-per-epoch | 100000 | 24576 | 100000 | 自选小 epoch 以便初期频繁导出，已恢复 |
| max-train-bucket-per-new-data | 8 | 4 | 8 | 自选保守复用率以降低过拟合风险，已恢复 |
| max-train-bucket-size | 500000 | 98304 | 500000 | 自选限制单轮训练时间，已恢复 |
| initial-train-bucket-level | 无状态时一个 epoch | 98304 | 不传，读 checkpoint | 自选首训即凑满 4 个 epoch，已取消，不补发历史截断额度 |
| max-epochs-this-instance | 不限 | 4 | 不限 | 自选每轮至多一个候选，已取消 |
| swa-period-samples | 80000 | 12288 | 80000 | 自选加快早期平均权重更新，已恢复间隔 |
| swa-scale | 8 | 2 | 2 | **恢复 8**。已有 SWA 每次吸收当前权重的比例从 1/2 降到 1/8 |
| approx-rows-per-out-file | 70000 | 8192 | 8192 | **恢复 70000**。原值配合小 epoch，改回后文件更少，整文件取整波动增大 |
| allow-partial-final-epoch | 关 | 开 | 开 | **保留开启**。尾段仍推进一个 LR 格、扣一个目标 epoch 额度，实际进度看样本增量 |
| sub-epochs | 默认 1 | 显式 1 | 显式 1 | 配合尾部处理，行为相同 |
| use-bf16 | 不启用 AMP | 开 | 开 | 自选利用 5070 Ti 混合精度，浮点精度改变 |
| use-aurora | 默认 SGD | 开 | 开 | 用户指定 Aurora，矩阵以外参数走辅助 Adam |
| wd-floor-frac | 未启用 | 0.05 | 0.05 | 自选借用 [上游测速示例](../python/tune_training_perf.py)，保护极小通道。改变权重衰减行为，非 Aurora 必选项 |
| lr-cycle-low/high | 未启用，基础倍率 1 | 2/8 | 2/8 | 方案 B 移除上下限 |
| lr-cycle-up/down-epochs | 未启用 | 2/2 | 2/2 | 第 11 轮配置改为 1/1，方案 B 移除升降参数 |
| lr-scale-auto2 | 未启用 | 未启用 | 未启用 | 方案 B 采用 0.75，按累计训练样本分段衰减，保留预热 |
| epochs-per-export | 1 | 4 | 4 | 第 11 轮起为 2，方案 B 保持不变 |

**计数口径**　每次导出的名义样本数从 98,304 增至 400,000，第 11 轮起为 200,000。开启 partial 的末段也会算一个 epoch，实际样本数可能更少。方案 B 按实际样本数计算 LR，不再在导出前自动降到低点。详见 [计数、文件取整和保存逻辑](../python/train.py#L1474)。

一致项包括每轮 500 局、batch 128、19 路训练张量、Shuffle 8 进程、起步 100000、保留目标 600000、窗口尺度 50000、增长 0.4、指数 0.65、跳过验证集、无数据退出、额度不足退出、同一次 Shuffle 不重读文件和 SWA 导出。当前没有独立验证集 loss，无法据此判断过拟合。未额外修改损失系数、预热、Lookahead 或 Aurora 内部迭代参数。

## 自对弈与门测

| 项目 | 官方 | A02 | 选择依据 |
|---|---|---|---|
| Selfplay bSizes / bSizeRelProbs | 混合 7–19 | 下表四档 | 用户希望小棋盘过渡到 19 路，权重和阈值自选 |
| Selfplay allowRectangleProb | 0.10 | 0 | 自选只训练正方形，减少与目标无关的局面，也减少多样性 |
| Selfplay nnMaxBatchSize | 128 | 64 | 沿用 A01 单卡吞吐调优，降低等批延迟，未单独验证 64 优于 128 |
| Selfplay numNNServerThreadsPerModel | 1 | 2 | 沿用 A01 并行供给推理，增加资源占用，未隔离单项收益 |
| Gatekeeper bSizes / bSizeRelProbs | 混合 9–19 | 19 / 1 | 按用户以 19 路为目标的偏好选定，完全不计小棋盘成绩 |
| Gatekeeper allowRectangleProb | 0.10 | 0 | 配合固定 19 路，只有一种边长时无实质差别 |
| Gatekeeper nnMaxBatchSize | 128 | 64 | 沿用 A01，两模型分流时缩小最大批次，未验证最优 |
| required-candidate-win-prop | 0.50 | 0.55 | 用户明确指定，来自 [C++ 命令行](../cpp/command/gatekeeper.cpp)，可能提高拒绝率 |

边长权重按 7 至 19 路排序，0 表示不抽。官方允许两边独立抽样，边长权重不等于正方形局数比例。

| 来源 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 Selfplay |1|1|4|2|3|4|10|6|7|8|9|10|35|
| 官方 Gatekeeper |0|0|2|2|3|4|10|6|7|8|9|10|35|
| A02 起步 |2|3|5|2|3|4|6|4|5|5|6|5|50|
| A02 ≥3M |1|1|3|1|2|3|4|1|2|3|4|5|70|
| A02 ≥10M |0|0|0|1|1|1|2|1|1|1|2|0|90|
| A02 ≥20M 及所有门测 |0|0|0|0|0|0|0|0|0|0|0|0|100|

官方没有这套 [升档逻辑](../python/selfplay/mix256/curriculum.py)。自选样本阈值之外，还要求本档至少 3 轮和 3 次门测。最近 3 轮各自 19 路 ≤50 手占比低于 5%，最近 3 次门测各自短局低于 10%、候选执黑首手 Pass 低于 5%。同锚点评分率下降至少 25 个百分点暂缓，无探测则不拦。每轮至多升一档，无自动回退。目的是避免短局异常时过早增加大棋盘，代价是可能长期卡在混合阶段。Elo 绝对值不触发升档。

未改官方搜索预算。双方均为 128 游戏线程，Selfplay 为 600/100 visits、75% cheap，Gatekeeper 为 150 visits、200 局上限、每模型 1 推理线程。规则、贴目、搜索温度、开局随机化、减访、认输、Pass 行为及训练目标权重均未覆盖。

## 模型、运行方式与评估

- 用户指定 CUDA、Mix256-RSNH、至少四头和原生自产。官方脚本要求传模型名，没有统一默认网络。[注册项](../python/katago/train/modelconfigs.py) 复用 b4c256h4nbttflrs 的宽度、4 头和 RoPE，把 4 个 Transformer 块改为 2 个卷积 NBT2 加 3 个 Transformer NBT2。组合名为 `b2b3c256h4nbttflrs-fson-silu-rsnh`。复用官方固定缩放单 BN、SiLU、输出头前空间 RMSNorm 后缀。没有向训练加入外部棋谱、教师或旧模型。
- 四档各 37 个 Python 和 Shell 文件逐字节对照，34 个相同。差异仅为模型注册、自定义 cycle.sh、选择单个候选的导出脚本。train.py、shuffle.py、train.sh、shuffle.sh、优化器代码一致。引擎报告 CUDA v1.18.2、修订 b4fd5529，该提交的 cpp 目录与基准相同，未重新构建验证二进制。
- [外层循环](../python/selfplay/mix256/launch.sh) 使用独立目录、tmux、互斥锁、STOP、4 份 dated 和 snapshot.path，按轮切换快照，避免重启和并发写入。起步行数不足继续产数。未完成导出、上轮评估未归档、异常数值、断点或门测校验失败、剩余空间不超过 20 GiB 等情况可能阻止续跑。这些自选检查会影响可用性。
- 官方下一轮开头门测。A02 在轮首处理遗留候选，导出后立即门测。动态预算满额可训练 5 个 epoch，两步导出时最多产生 3 个候选，按时间顺序逐个门测。无候选跳过门测。CSV 单行仅展示最后一次，逐场见 gates.json 和引擎日志。初版全局 Elo 漏掉前面的候选，可能中断收尾。自 `fb61a445` 起按全部候选分别记分和检查跨代计划。
- 环境使用 WSL CUDA 库、独立依赖、OMP_NUM_THREADS 默认 4、OPENBLAS_NUM_THREADS=1，清除 KATAGO_PERF_CONFIG，目的为减少 CPU 争用、避免旧测速覆盖。收尾评估禁用 GPU。约 5 秒采样整卡使用率，网页 8766 只读。首个及门测记录数达到 5 的倍数时备份 checkpoint，另有引擎自己的存档。
- 用户要求补充 Elo。自选保留链式分并另算 BT，random 归零，计入拒绝候选，全胜全败加半分平滑，区间用近似标准误。按 PASS 数 5/10/20 计划跨 2/5/10 代打 64/64/100 局。从第 20 个有训练增量的轮次起每 5 轮计划 48 局官方锚点探测。只写计划，未自动启动外部对局。选拔仍只看 55% 门测。详见 [评价说明](Mix256A02.zh-CN.md)。
