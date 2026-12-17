# 单卡 19 路小模型训练实验计划

2026-12-15 · KataGo 基线 `3bb29ccc` · RTX 5070 Ti 单卡

**2026-12-16 更新**　[首轮实训复盘与棋谱核查](Mix256A01.zh-CN.md)覆盖 15 轮和 12 次门测。[A02 混合棋盘实验](Mix256A02.zh-CN.md) 已于 2026-12-17 启动，按 19 路单独验收。另见 [旧 NBT 与 Mix256 的实测推理吞吐](SelfplayThroughput.zh-CN.md)。

**首次开跑请看 [mix256 初期自对弈指南](Mix256Selfplay.zh-CN.md)。** 单卡先跑一条 19 路自对弈线，使用 CUDA、mix256 加 `-rsnh`、Aurora 和周期学习率，门测固定 55%。本页保留原始测速、备选架构和后续实验设计。首轮不需要旧备份、官方 NPZ 或教师模型。

## 5070 Ti 性能实测

2026-12-15 启动，源码 b4fd5529，RTX 5070 Ti，CUDA 12.0 + cuDNN 9.19 / TensorRT 10.16.1。固定 19 路，随机权重（种子 19），同一模型两端复用同一文件。

**固定局面。** 10 个局面，每个 800 visits，反转后端顺序测两轮。表中为 32 搜索线程平均 visits/s，不是 32 局并发。

| 模型 | CUDA | TensorRT |
|---|---:|---:|
| ref | 21452 | 14359 |
| nbt | 11094 | 9507 |
| tf4 | 14727 | 9321 |
| tf5 | 12930 | 8037 |
| tf6 | 11582 | 6409 |
| tf10 | 8286 | 4778 |
| plainmix | 12747 | 8064 |
| mix192 | 10452 | 7887 |
| mix256 | 13068 | 9214 |

九个模型在这一档均为 CUDA 较快。两个 4 头候选 mix256 和 tf5 的 CUDA 均值只差约 1%，不足以决定选型。

**完整对局。** 单搜索线程、单推理线程、600/100 visits，批量上限等于并发，局数为并发的两倍。逐份 NPZ 核对日志行数，权重取 globalTargetsNC 第 25 列（从 0 编号）。

| 模型 / 后端 / 并发 | 完成局 | 搜索手/局 | 命中率 | 平均批量 | 行/小时 | 权重和/小时 | 500 局分钟 | 按 280 手折算分钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mix256 / cuda / 32 | 64 | 507 | 4.7% | 14.3 | 54144 | 54144 | 77.7 | 42.9 |
| mix256 / cuda / 64 | 128 | 531 | 4.9% | 27.4 | 60211 | 60211 | 73.1 | 38.5 |
| mix256 / trt / 32 | 64 | 510 | 4.2% | 13.2 | 28578 | 28578 | 146.7 | 80.6 |
| nbt / cuda / 32 | 64 | 403 | 2.6% | 12.3 | 42430 | 42430 | 78.0 | 54.2 |
| nbt / cuda / 64 | 128 | 455 | 2.5% | 26.7 | 52103 | 52103 | 73.1 | 45.0 |
| nbt / trt / 32 | 64 | 435 | 2.7% | 14.4 | 30541 | 30541 | 118.5 | 76.2 |
| ref / cuda / 32 | 64 | 366 | 6.6% | 14.0 | 97785 | 97785 | 31.4 | 24.0 |
| ref / cuda / 64 | 128 | 346 | 6.3% | 22.1 | 106119 | 106119 | 26.9 | 21.7 |
| ref / trt / 32 | 64 | 391 | 6.8% | 12.7 | 51780 | 51780 | 61.6 | 44.1 |
| tf5 / cuda / 32 | 64 | 691 | 3.5% | 14.5 | 50145 | 50145 | 114.8 | 46.5 |
| tf5 / cuda / 64 | 128 | 682 | 3.3% | 28.1 | 58842 | 58842 | 95.9 | 39.4 |
| tf5 / trt / 32 | 64 | 711 | 3.0% | 16.7 | 25492 | 25492 | 228.3 | 89.9 |

两列时间均为外推，不是实跑 500 局。前者保留随机模型局长，后者假设每局搜索 280 手且手速不变。未消除短批次收尾、缓存命中和局面分布差异。完整 cycle 还要加 shuffle、训练、导出和门测。

tf5 已测完整对局中权重和/小时最高的是 tf5-cuda-64（58842）。仅作为复测起点。

mix256 已测完整对局中权重和/小时最高的是 mix256-cuda-64（60211）。仅作为复测起点。

**CUDA 并发诊断。** benchmarknn 不含搜索；短局测试每组 256 局、每局最多 48 手，不能代替完整对局。以每小时写出行数筛选，不追求 GPU 占用率本身。

- tf5 纯推理最高 23810 次/秒（每线程批量 32，2 个推理线程）。
- tf5 短局最高 88425 行/小时，相对 32/32/1 为 +47.5%。建议复测并发/批量/推理线程 128/64/2，不要直接改正式配置。

- mix256 纯推理最高 24427 次/秒（每线程批量 32，2 个推理线程）。
- mix256 短局最高 95709 行/小时，相对 32/32/1 为 +60.2%。建议复测并发/批量/推理线程 128/64/2，不要直接改正式配置。

**训练阶段。** benchmark_fresh_model.py 的 trainloop 模式，SGD、BF16、batch 128，用本轮 NPZ；tune_training_perf.py 使用 quick 档。训练步测速不含数据流水线和门测，不能用来推算自对弈吞吐。

- tf5：基线 3679 样本/秒，假设训练 30 万样本约 1.4 分钟。未确认有可保留的调优收益。

- mix256：基线 3062 样本/秒，假设训练 30 万样本约 1.6 分钟。调优末次对照增益 +2.1%（标准误 1.0%）。

**下一步。** 先验证加 `-rsnh` 的 mix256 能导出并在 CUDA 下对局。用成长后的同一检查点在候选并发和原配置各跑完整 500 局，比较权重和/小时及整轮墙钟时间。TF5 留作对照。上表 mix256 没有加 `-rsnh`，训练测速用的是 SGD。

## 目标与已有证据

- 主目标为 19×19、完整对局、相同 visits 下超过固定版本的 b15c192。先挑战 b6c96，再依次挑战 b10c128 和 b15c192，另加旧 NBT s135522816 作跨代对照。另测固定每步时间的棋力。
- 期望约 3M 参数、推理成本接近 b6c96、一个多小时完成 500 局的一轮。分别记录纯 selfplay 时间和含训练、导出、评测的整轮时间。若目标冲突，保留速度和棋力各自占优的候选。
- 旧 NBT 已找到，作为固定对手加入评测。它是 `b8c192nbt-fson-mish-rvgl-bnh`，与候选表中用 SiLU 的 `nbt` 不同。旧 TF 有 `b5c192h3nbttflrs` 的 s34610688 导出；历史扩头实验为 192/3 头 → 256/4 头。另有 `b8c192h6tflrs-fson-silu-rsnh` 的 shadow 训练日志，不能把它们合并视为本次 tf4 的结果。
- 早期完全靠强网 NPZ 从随机权重启动，前约 50 手尚可，随后频繁出现坏棋和死活误判。缺少当年的典型 SGF，无法量化归因。后来的混池和 Teacher 重标注也没有明显突破。曾复制 attention head 从 3 扩至 4，副本未明显分化。

### 5070 Ti 旧实验复盘（2026-12-15 核对）

| 阶段 | 本机记录 | 对新实验的影响 |
|---|---|---|
| 8 月 15 日起，从零自对弈 | 9 月 7 日 s97025280 通过，此后连续 21 个候选未通过，直到 9 月 15 日切换数据。最后一次失败的是 s114545664，训练 checkpoint 已到 s114679040。 | 区分最新训练权重与最新已接受权重。记录未通过的候选，不只画 PASS 曲线。 |
| 9 月 15–16 日，官方 kata1 NPZ 续训 | 从 s114679040 保留优化器、SWA 和步数，仅用官方数据，auto2 乘子从 1.0 改为 0.3。首个候选 s115539840 对 s97025280 得 220/261；共 6 次通过，最后 s135522816 对 s131539840 得 220/400。 | 数据、学习率和训练预算同时改变，不能把收益全归因于数据。S1 对照须匹配学习率与更新次数。 |
| 9 月 16 日，切回自对弈 | 日志确认 s135522816 开始产数，未据此确认恢复后又有模型通过。 | 不把短程补训收益视为已持续；另测回到自身数据后的表现。 |

**两把 Elo 尺子。** 本机 `training/ELO_TRACKER.md` 以随机模型为零，混合棋盘门测累计至 s135522816 为 10342.4（累计 ±2σ 约 596）。`training/ELO_CALIBRATION.md` 则按日本规则、19 路、贴 6.5，每个对手 24 局，在官方 b6c96 + b10c128 混合链上二分。s112147200、s126531968、s135522816 确认能赢的最高探测点分别为 9747、10837、10626（18、19、19 胜）。这是各次探测通过的对手分数，不是自身精确 Elo。末两点不能证明退步，也不能据此宣称超过整个 b10 系列。用同一组固定对手复测。

**吞吐基线。** 早期记录为 500 局自对弈 / 200 局门测，800/100 与 200 visits。9 月本机 `training/loop.log` 为自对弈 1000 局、7–19 路、1600/100 visits；门测最多 400 局、9–19 路、300 visits、55% 通过，可提前结束。两者均为 128 游戏线程、最大 batch 128。旧实验 256 线程比 128 慢约 20%，只作并发选点依据，不直接换算新协议的 500 局耗时。

**固定对手。** 已核对 `D:\weiqi\weight\model.bin.gz` 文件头为 `xf-random-init-b8c192nbt-fson-mish-rvgl-bnh_run-s135522816-d27277842`，压缩文件 SHA256 为 `833c2e291dcbcd86426f59778060276913cfbdb3ce7ef9824870c1c5ef9350b7`。这是自动覆盖路径，开赛前按哈希核验并另存固定副本。它是最后接受的模型，不是外部探测点最高的模型。旧记录来源还包括本机 `docs/official_training.md` 和 `training/HISTORICAL_DECISIONS.md`，这些文件不随计划分支分发。

## VibeGo 对启动模型和蒸馏的启发

参考 [研究报告](https://github.com/sanderland/vibego/blob/main/experiments/WRITEUP.md)、[实验登记表](https://github.com/sanderland/vibego/blob/main/experiments/registry.jsonl) 和 [模型定义](https://github.com/sanderland/vibego/blob/main/vibego/net/model.py)。以下是项目作者报告的结果，未在本仓库复现。

VibeGo 使用公开局面，统一由 kata1-b18c384nbt 标注，无自身 RL 循环。主要评测用 19 路、贴 7.5、双方 48 visits、同开局换色、b18 以 256 visits 估目。**对局截到第 200 手**，长收官覆盖不足。表中的目差为裁判估计，不能换算成完整对局胜率。

| 实验 | 项目观察 | 对本项目的决策 |
|---|---|---|
| s4，b7c106nbt-pat，1.38M | 对 b6c96 约 +124 Elo，区间 [40, 227] | NBT 值得保留为低成本基准 |
| s9 → s10，约 2.6M | 扩大数据池并从 240k 增至 320k steps，对 b10c128 约 −8.6 → −9.5 目，验证损失更好 | 若外部对局已停滞，先查有效局面覆盖和容量，再追加数据 |
| s11，b12c152nbt-pat，4.21M | 同一大数据池，260k steps。192 局合并估目 +7.7 [3.0, 12.5]，登记表 Elo +40 [−10, 95] | 估目有优势，胜负证据仍不确定。深度、宽度和训练步数都变了，无法单独归因给宽度 |
| s12 | 再续训 100k steps，验证损失下降，实战未明显进步 | 为补训设置预算和回退点 |
| 不同训练规模 | 小预算时 1.38M 胜 2.57M，扩大数据和步数后顺序反转 | 短跑只筛兼容性、速度和明显失稳，保留两档训练预算再选型 |
| 近期 vs 跨年代局面 | 同一 b18 标注，约 30% 旧局面的组比近期组改善约 13 目。成熟 2.6M 模型补训也有收益，较小网络未复现同等收益 | 优先利用自身中后期不同风格的局面。30% 是该实验的条件，不能照搬为本项目混池比例 |

**对架构的约束。** VibeGo 的 NBT 在每第三个位置用全宽 GPool 块替换 NBT，部分模型另有 3×3 棋形嵌入。KataGo 的 `bottlenest2gpool` 把 GPool 放在瓶颈内部。两者同名尺寸不能直接对标。VibeGo 没有证明小型 Transformer 会输给 NBT，也没有证明 3M 是上限。其 CPU 延迟不能代替 5070 Ti 的并发实测。

**对蒸馏的约束。** 他们在相同局面上把教师从 1 visit 提到 32 visits。缺历史、只换搜索后的价值类目标时约 −38.7 目。恢复真实历史并同时使用搜索策略和价值后约 +2.8 ± 5.6 目，收益不明确。因此先验证低成本软标签，暂不大批量跑深搜。其续训实验从近期教师标签切到跨年代的同教师标签，并未验证“自身 selfplay 后切到最强网原始 NPZ”这条路线。

另见 [Moka](https://github.com/millionco/moka) 的学生对不同对手取样方法。它的 9 路成绩使用学生搜索对教师裸网络，不用于推断 19 路目标。[KataGo #1196](https://github.com/lightvector/KataGo/issues/1196) 也报告了前半盘强、后半盘死活差的现象，尚不足以确定病因。

## 从哪些权重开始

1. **测速**用未训练的同一份 `model.bin` 依次跑 CUDA + cuDNN 和 TensorRT。它能测速度和加载兼容性，不能测棋力。随机网络的落子分布、平均局长和缓存命中也会影响吞吐量。
2. **训练**优先全新随机初始化，不载入旧 checkpoint。用户过去多次从零 selfplay，约半天至一天能到自评业余一段。把 12 和 24 GPU 小时设为首轮观察点，不把段位当作自动通过标准。[上游冷启动](../SelfplayTraining.md)在空 models 目录用随机数生成首批数据，此时没有运行待测网络。两组可共用首批数据，再各自进入闭环。测速模型和测速产生的 NPZ 不进入训练目录。
3. **旧模型**仅作对手，不需要恢复整份备份。若要测历史 NPZ 能省多少时间，用胜出架构、相同初始权重，独立比较从零 selfplay 与历史中后期 NPZ 启动。

### 候选池与本地预检

2026-12-15，在 Apple Silicon 上用本仓库 PyTorch 模型逐个实例化，统计 `requires_grad` 参数，9 项均已通过随机初始化及 .bin 导出。计数涵盖训练头，与官方历史网络导出参数口径不同。除 ref 外都采用 FSON + SiLU。自定义项只在本地预检进程中构造，当时未注册到 train.py。下文给出另一台机器可独立复现的配置和测试条件。

| ID | 架构 | 可训练参数 | 比较目的 |
|---|---|---:|---|
| ref | 现行 b6c96 | 1,004,333 | 速度基准，不能代替已训练的 g170 权重打棋力赛 |
| nbt | b8c192nbt | 3,001,985 | 纯卷积 NBT 对照 |
| tf4 | b4c256h4nbttflrs | 2,077,889 | 轻量速度参照，未指定为起点 |
| tf5 | 自定义 5 个 TF NBT2，256/128，4 头 | 2,570,945 | 与 mix192 参数接近 |
| tf6 | 自定义 6 个 TF NBT2，256/128，4 头 | 3,064,001 | 与 nbt、mix256 同档 |
| tf10 | 自定义 10 个 TF NBT2，192/96，3 头 | 2,673,261 | 深窄路线，与 mix192 同宽 |
| plainmix | b2b10c96h3tfrs | 1,490,829 | 普通卷积 + 非瓶颈 Transformer 的轻量参照 |
| mix192 | 自定义 4 个卷积 NBT2 + 4 个 TF NBT2，192/96，3 头 | 2,597,997 | 与 nbt 同宽、同外层深度 |
| mix256 | 自定义 2 个卷积 NBT2 + 3 个 TF NBT2，256/128，4 头 | 2,899,137 | 与 tf5 同宽、同外层深度 |

**选型规则。** 首先看同后端相对 ref 的速度和 500 局总耗时，再看跨后端最佳实测。优先在 tf5 / mix256 和 tf10 / mix192 中各找一组可行的对照。若只能训练两份，选能满足时间预算的纯 TF 和同宽混合各一；若 TF 跑不动，改为 nbt 对混合。记录同样本数与同 GPU 时间两种结果。12/24 小时若排名不稳，再扩大预算验证。VibeGo 的短跑排名反转值得警惕。

### mix256 和上游混合架构的关系

`mix256` 是本实验的简称。按上游命名习惯可写成 `b2b3c256h4nbttflrs-fson-silu`，本分支现已注册，A01 使用额外后缀 `-rsnh`。最接近的是 [b2b5c384h6nbttflrs](../python/katago/train/modelconfigs.py#L1967)，同样在前面放两个卷积 NBT2，之后全部使用 Transformer NBT2。后者有 5 个 TF 外层块、内部宽 192、6 头、FFN 512。另一个近亲是 [b4b4c384h6nbttflrs](../python/katago/train/modelconfigs.py#L1976)。加上 FSON + SiLU 后，两个上游配置本地实例化分别有 8,277,653 和 10,197,653 个可训练参数，明显超过约 3M 的目标。

三种模型可以共用同一个输入层和输出头。NBT 指外部的嵌套瓶颈结构，内部可以放卷积或 Transformer。以下 C、T 都指**外层块**，全程保留 19×19 分辨率。

- [C 卷积 NBT2](../python/katago/train/model_pytorch.py#L935) 用 1×1 投影把 256 通道降至 128，串联两个各含两次 3×3 卷积的残差块，再投影回 256，与外层输入相加。这里使用普通 `bottlenest2`，无 GPool。
- [T Transformer NBT2](../python/katago/train/model_pytorch.py#L2022) 使用相同的外层投影和残差路径。内部串联两组自注意力和 SwiGLU FFN，使用可学习 2D RoPE，4 个头各 32 维，FFN 中间宽度 384。每个交叉点可直接和全部 361 个点交互。

| 同宽同深对照 | 外层顺序 | 内部 3×3 卷积次数 | 自注意力层数 | 本地可训练参数 |
|---|---|---:|---:|---:|
| conv5 | C C C C C | 20 | 0 | 3,391,425 |
| mix256 | C C T T T | 8 | 6 | 2,899,137 |
| tf5 | T T T T T | 0 | 10 | 2,570,945 |

conv5 为新增归因对照，只验证了实例化和参数量，未做导出。它不等同于旧机器上记忆中的 b5c256nbt，也不同于上表的 b8c192nbt。三者只改变主干外层类型和顺序，参数量随之改变。要判断是否值得保留卷积前端，优先测这一组。

**减少 40% 注意力层不表示耗时减少 40%。** 只计主干卷积、线性投影和稠密注意力矩阵乘法，令 N=361。每个 C 每点约 655,360 次乘加，每个 T 每点约 491,520 + 4×N×128 = 676,352 次。mix256 合计比 tf5 少约 1.2%。该估算不含 softmax、激活、归一化、访存或 kernel 开销。实际快慢取决于后端和合批。更好的局部棋形学习也是待验证假设。

[配置表](../python/katago/train/modelconfigs.py) 中明确混合卷积与 Transformer 的五个基础配置如下，后缀变体不重复统计。

| 已有配置 | 卷积部分 | Transformer 部分 |
|---|---|---|
| `b2b10c96h3tfrs` | 2 个普通残差块 | 10 层，宽 96，3 头 |
| `b2b13c192h6tfrs` | 2 个普通残差块 | 13 层，宽 192，6 头 |
| `b2b3c256h4nbttflrs`（本分支） | 2 个 NBT2 | 3 个 NBT2，每块 2 层 |
| `b2b5c384h6nbttflrs` | 2 个 NBT2 | 5 个 NBT2，每块 2 层 |
| `b4b4c384h6nbttflrs` | 4 个 NBT2 | 4 个 NBT2，每块 2 层 |

### 5070 Ti 上的引擎选择与编译

之前用过的两个推理后端已确认为 CUDA + cuDNN 和 TensorRT。**先保留原有 Release 供回归对照，正式选型用同一份源码分别构建两个后端。** 本机自用只需生成可执行文件并配置运行库，无需制作发行包。

截至 2026-12-15，[官方 v1.18.2](https://github.com/lightvector/KataGo/releases/tag/v1.18.2) 对应 `fd0723fd`。本计划的上游代码基线 `3bb29ccc` 在此之后有 147 个提交（`git rev-list --count fd0723fd..3bb29ccc`，不含 fork 文档提交）。两者都可能显示 v1.18.2，核对时以 Git revision 为准。只更新 Python 或拉取源码不会更新此前下载的引擎。

| 工作 | 是否需要重新编译 |
|---|---|
| PyTorch 训练、训练调优、用已有算子组合新架构并导出权重 | 不需要编译 C++。使用对应版本的 Python 源码和依赖，先验证目标引擎能加载导出格式 |
| 用旧 Release 快速跑通流程 | 可直接使用现有引擎，结果单列，记录实际版本 |
| 测当前代码的 benchmark、selfplay、match、gatekeeper | 两个后端各构建一次。同一后端的多个子命令共用一个可执行文件，切换兼容模型无需重编 |

Release 之后值得实测的改动包括 CUDA Graphs 和 FP16 Attention（`dae514b1`）、大 batch 预热（`932fd6f6`）、NN 缓存（`0dc9b4d8`）及 selfplay 切回旧模型时的崩溃修复（`d9b74f23`）。不要用旧版 TensorRT 对新版 CUDA 的结果判断后端优劣。

**构建前**，按 [Compiling.md](../Compiling.md) 核对编译器、CMake、zlib、libzip、NVIDIA 驱动和兼容的 CUDA Toolkit。CUDA 构建需要 cuDNN，Transformer 优先用 9.8 或更新版本。TensorRT 构建需要 TensorRT 10 或更新版本。两者都需要相应的开发头文件和库。Windows 使用 Visual Studio 的 C++ 工具链。

在仓库根目录运行以下命令。两个目录分别保存各自的 CMake 缓存。若依赖未被自动发现，按 [CMake 配置](../cpp/CMakeLists.txt) 在对应配置命令中补充 `-DCUDNN_ROOT_DIR=<安装目录>` 或 `-DTENSORRT_ROOT_DIR=<安装目录>`。

```sh
git rev-parse HEAD
git status --short
cmake -S cpp -B build/cuda -DUSE_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --config Release --target katago --parallel
cmake -S cpp -B build/tensorrt -DUSE_BACKEND=TENSORRT -DCMAKE_BUILD_TYPE=Release
cmake --build build/tensorrt --config Release --target katago --parallel
```

**核验**时用实际构建路径，避免误用 PATH 里的旧引擎。Linux 单配置构建通常运行 `./build/cuda/katago version` 和 `./build/tensorrt/katago version`。Windows Visual Studio 多配置构建通常运行 `.\build\cuda\Release\katago.exe version` 和 `.\build\tensorrt\Release\katago.exe version`。

保存两份输出，检查 Git revision 一致且对应实际检出的提交，后端分别为 `Using CUDA backend` 和 `Using TensorRT backend`。文档分支的 HEAD 可以比上游基线更新。先用同一份 TF 或混合模型在两端各跑一次短 benchmark，确认 GPU 初始化和模型加载成功，再跑全量矩阵。本次两种后端均已构建并通过模型加载测试。

### 交给 5070 Ti 机器上 Codex 的复现步骤

**本机隔离要求：** 以下命令以 `origin/codex/small-go-training-plan` 的干净源码及示例配置为准，不在旧训练工作区直接执行。旧工作区的 `selfplay1.cfg` 是 1600/100，不是本轮的 600/100；旧版 Python 也缺少部分调优工具。WSL 下独立构建、日志和测试输出放在 `/tmp/opencode/`，不改 `training/` 或覆盖 `../KataGo/` 的引擎。所有独立 `katago` 命令（含版本检查）在 tmux 内运行，设置 `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`，不暂停已有训练。

不依赖备份、测试包或额外脚本。从仓库根目录开始，记录 Git SHA、GPU、驱动与两个引擎的 `katago version`，确认分别显示 CUDA 和 TensorRT。优先选同一源码版本。先做速度测试，不启动正式训练。

1. **生成配置。** 在临时进程中读取 `python/katago/train/modelconfigs.py` 的 `config_of_name`。ref、nbt、tf4、plainmix 直接按候选表的基础名和后缀选取。其余 256 宽候选深复制 `b4c256h4nbttflrs-fson-silu`，192 宽候选深复制 `b5c192h3nbttfrs-fson-silu`。都设 `learnable_rope=True`，只按表替换 `block_kind`。从 1 编号，每个元素是 `["block1","bottlenest2"]` 这样的二元组，C 对应 `bottlenest2`，T 对应 `bottlenest2transformerropesg`。不要额外插入 GPool。先核对参数量。
2. **导出一次供两后端共用。** 将临时配置放入同一 Python 进程的 `config_of_name`，固定随机种子，用 `runpy.run_path` 设置 `run_name="__main__"` 调用 [export_model_pytorch.py](../python/export_model_pytorch.py)。传入 `-export-random-initialized-model <配置名> -export-dir <独立目录> -model-name <ID> -filename-prefix model`。保存配置、权重 SHA256。CPU 导出缺 Triton 时可设 `KATAGO_FUSED_SWIGLU_KERNEL=0`，该设置不沿用至 GPU 训练。
3. **固定局面测速。** 每种架构用同一份 model.bin 分别运行两后端。使用 `katago benchmark -config cpp/configs/gtp_example.cfg -model <model.bin> -boardsize 19 -threads 8,16,32 -visits 800 -numpositions 10 -no-server-thread-test -no-half-batch-size-test`。第二遍反转后端顺序。记录冷启动、总耗时和各线程档的 visits/s、NN eval/s、平均 batch。接近的结果追加重复。
4. **并发 selfplay。** 每个模型目录仅保留一个权重，输出目录按模型、后端和重复次数隔离。用 `katago selfplay -config cpp/configs/training/selfplay1.cfg -models-dir <单模型目录> -output-dir <新目录> -max-games-total 64 -override-config bSizes=19,bSizeRelProbs=1,allowRectangleProb=0,numGameThreads=32,nnMaxBatchSize=32`。确认日志实际加载了指定模型。再试 64 并发并增加局数，减少收尾空闲。其余沿用示例的单搜索线程和 600/100 visits。比较每秒手数、每小时数据行数与局数，防止短局虚高。
5. **保留结果。** 输出汇总表及命令、原始日志。按相同后端、相同并发相对 ref 归一化，再比较每个模型的最佳后端。用入选模型训练后的权重复测完整 500 局，另算训练和评估耗时。仅需同步文档和小型结果文件。下文训练预算仍需用成长后的权重复测。

第一轮不迁移 head。以后如试复制，固定每头维度，打破输出投影对称性，检查迁移前后输出、更新后的梯度及注意力图差异。

## 训练与后续补训：按阶段隔离数据

1. **从零 selfplay。** 首批随机数据后用各自的新网络闭环，固定 19 路搜索预算和评测开局，按 500 局记一轮。保留 12/24 小时 checkpoint，记录到达同一对手胜率所需的时间、样本和完整对局曲线。
2. **可选的历史 NPZ 对照。** 排除约 5000 Elo 以下的近随机阶段，不花算力给它们重标。优先使用约 5000–10000 Elo 中后期、能正常终局的 19 路原始数据。去掉重复的历次 shuffle 副本。按来源模型、棋局哈希分出固定验证集，整局隔离。无论哪条路线，进入稳定 selfplay 后选一个固定点 S1。
3. **强网短程补训。** 从 S1 分出下表的独立实验。先跑 A/B，再根据结果跑 C/D。固定优化器起点、学习率曲线、实际更新步数、batch 和评测开局。首轮可在等量样本进度的 25%、50%、100% 评估，避免错过早期峰值。所有分支都保留 S1。
4. **检查持续性。** 将有希望的补训分支与对照分别恢复一轮各自的 selfplay，比较完整对局和后半盘指标。只有补训后和回到自身数据后都能保留收益，才考虑周期性补训。

| S1 分支 | 局面 | 监督目标 | 可回答的问题 |
|---|---|---|---|
| A | S1 固定的一批自身局面 | 自身原始 NPZ | 继续原训练会怎样 |
| B | 固定版本的官方强网局面 | 官方原始 NPZ | 用户提出的整套末期补训是否有用，局面与标签一起改变 |
| C | 与 A 完全相同的局面 | 统一教师的 1 visit 软标签 | 在自身局面上换监督方案是否有效 |
| D | 与 B 完全相同的局面 | 与 C 相同的教师和损失 | C/D 比较局面来源，B/D 比较监督方案 |

A/B 使用原训练器。C/D 需要独立蒸馏实现，先固定同一教师，例如 VibeGo 使用的 b18 系列，之后单独比较更强教师。若 B 短期提升随后下降，先看峰值位置、回到 selfplay 后的保持度和分阶段误差。若 C 优于 D，优先扩大学生实际遇到的局面覆盖。若效果接近，优先省下标注费用。计入数据处理、标注和评测总耗时。

### 为什么先分阶段

- [shuffle.sh](../python/selfplay/shuffle.sh) 默认按文件路径哈希拆训练和验证。[shuffle.py](../python/shuffle.py) 根据修改时间从新到旧取动态窗口。重拷贝文件会改变入窗顺序。一个 epoch 由训练样本数定义，不保证扫过全量文件或每个来源。
- 每个阶段用独立的原始目录、shuffle 输出和训练目录。固定输入清单、来源、行数、内容指纹、实际读取行数及有效权重。若未来试混合，先将来源分别 shuffle，显式控制采样并逐批记账。
- [train.py](../python/train.py) 载入 checkpoint 时优先采用所存 config，还可能继承训练状态。切阶段检查优化器、学习率、已读文件、train bucket 及累计行数，确认模型真的更新。离线阶段避免沿用等待新 selfplay 的限额。
- 同一个 epoch 中 loss 波动不能证明梯度冲突。先分来源看 policy、value、ownership 的均值和有效权重，核对先后手、规则、贴目和历史。必要时再在同一权重上测两组 batch 的共享主干梯度余弦，重复取样。

## Teacher 重标注的最小验证

[VibeGo 标注脚本](https://github.com/sanderland/vibego/blob/main/scripts/relabel.py) 从 NPZ 棋子平面构造初始局面，行棋方映为黑，采用中国规则、近似还原贴目，原始特征留给学生。这样会丢失部分劫、历史和规则信息。[它的训练损失](https://github.com/sanderland/vibego/blob/main/vibego/net/losses.py)只消费策略、胜负、目差和归属四类目标。

**不能把它输出的 NPZ 直接交给 KataGo 原训练器。** 该脚本写单通道浮点策略和归属，缺少 `scoreDistrN`，全局第 25、26 通道也未按 KataGo 的行权重、策略权重填充。即使补齐 shape，权重和含义仍可能不对。参见[训练数据定义](../cpp/dataio/trainingwrite.h)、[读取器](../python/katago/train/data_processing_pytorch.py)和[损失实现](../python/katago/train/metrics_pytorch.py)。

1. 用新生成的小批完整对局做校验，无需找回早期失败 SGF。选黑白行棋、劫、提子、pass、明显死活及不同贴目的例子。有历史时按实际规则逐手回放。只有旧 NPZ 时，优先评估用兼容教师直接前向原输入特征的可行性。若只能从棋子重建，标记近似样本，先与有历史版本对照。
2. 用 [Analysis API](Analysis_Engine.md) 时固定教师文件哈希、引擎版本、规则、贴目和 `reportAnalysisWinratesAs`。以 `maxVisits=1`、`includePolicy=true`、`includeOwnership=true` 起步。将 winrate、scoreLead、ownership 转成行棋方视角。策略过滤非法点并保留 pass，检查概率和。搜索前的 `policy` 与 `moveInfos` 访问分布分开保存。
3. 单独存储浮点软标签，以源文件哈希和行号绑定输入，在 shuffle 前建立稳定对应。同步旋转、翻转策略与归属，pass 不变。检查训练加载器的随机历史截断。原始终局归属、TD、后续落子和计分目标保持原样，Teacher 的 scoreLead 不能当作实际终局目差。
4. 先在小批数据验证黑白视角、坐标、权重和损失下降。C/D 采用相同的四项蒸馏目标，策略及胜负交叉熵、目差 Huber、逐点归属交叉熵。另记录辅助头如何保留或冻结，以及恢复原训练器后的变化。若试保留原损失并叠加某个教师头，独立编号，避免混淆结论。

## GPU 预算与实战评测

CUDA + cuDNN 与 TensorRT 的比较针对 C++ 推理。PyTorch 训练吞吐单独测量。

- 先用同一模型、19 路、相同 visits 与并发对比 CUDA + cuDNN 和 TensorRT，再分别调整并发与 batch。分开计首次建引擎、切换模型和稳态时间。记录实际平均 batch、NN eval/s、CPU 占用、显存、局/小时、有效训练行/小时。再跑完整 500 局验证。
- 训练先用 [benchmark_fresh_model.py](../python/benchmark_fresh_model.py) 的 `-mode trainloop` 测算力，再测真实 NPZ 的 samples/s、等待解压与 bucket 的时间。选定架构后用 [tune_training_perf.py](../python/tune_training_perf.py) 按实际 batch、精度和优化器调优。
- [Gatekeeper](../cpp/configs/training/gatekeeper1.cfg) 只承担更新 selfplay 模型的筛查。用 [katago match](../cpp/configs/match_example.cfg) 单独跑 19 路固定对手。保存网络哈希、开局、贴目、规则、搜索参数和 SGF。首轮可每 5 个 cycle 选一个候选，用 24 对随机开局换色筛查，只有接近里程碑时扩大独立对局样本，按开局对计算区间。小样本不宣称超越。
- 分别看第 50、100、150、200 手及终局。跟踪同一方的目差变化、优势转败、死活误判和提前 pass。提前结束棋局单列，避免只看长局。完整对局胜负为主，固定裁判的阶段目差用于定位问题。无需批量恢复旧 SGF。
- 数据检查可用 `globalTargetsNC[:,41:47]` 分组棋局，结合第 51、53、56 通道审计手数和起点，按第 25、27 通道检查归属有效权重。终局归属只能作为后验参考，复杂死活需单独复核。

### 恢复旧机器资料与记录结果

若使用过 [train.sh](../python/selfplay/train.sh)，优先检查 `$BASEDIR/scripts/train/dated/` 的配置、源码及 diff，另找 `train/<name>/stdout.txt`、checkpoint、最佳导出模型和 selfplay / gatekeeper 配置。先确认旧 NBT 能否复现，不要求先搬完整数据集。

| Run | 配置 / 起点 | 数据来源 / 有效行 | 教师 / 标签 | GPU 小时 / 500 局耗时 | 19 路对手 / visits / 胜负区间 | 50 手至终局变化 | 决策 |
|---|---|---|---|---|---|---|---|
| 待测 | | | | | | | |
