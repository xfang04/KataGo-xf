# KataGo-xf Training Status

> **当前训练：b8c192nbt-fson-mish-rvgl-bnh**（官方 v15 NBT convnet，8 block / 192ch / 3.32M params，2026-08-15 从零起步）。
> 运行环境（Python venv、`katago` 二进制）**直接复用 `../KataGo/`**，不维护独立 build。
> **256 threads 劣化 ~20%，selfplay 维持 128 线程**（selfplay 是 CPU 瓶颈）。
> 训练数据只来自当前 run 的循环产出（起始用 `selfplay/random/` 初始随机数据），不喂旧数据。

### 模型规格（2026-08-15 起：b8c192nbt-fson-mish-rvgl-bnh）
```
b8c192nbt-fson-mish-rvgl-bnh (官方 NBT convnet, 8 block / 192ch, gpool 第3/6块, 2026-08-15 从零起步, 3.32M params)  ← 当前
```
- 官方推荐组合后缀 `-fson-mish-rvgl-bnh`（fixscale+单层BN / Mish / RepVGG-Linear / BN输出头，
  见 modelconfigs.py 顶部注释），v15 / 192-96 瓶颈 / p1=32 g1=32 v1=32 sbv2=64
- **模型规格固定：不扩容、不切换规格**；后续调整只涉及 LR/数据配比
- 注意：循环从 dated archive 跑，配置/脚本更新后需重启循环生成新 archive 才生效

### 训练循环（`synchronous_loop.sh`）
每个 cycle 依次执行：
1. **Gatekeeper** — 新模型 vs 当前最优模型（cycle 起点若 `modelstobetested/` 有遗留模型也先测）
2. **Selfplay** — 自对弈生成训练数据（500 局/cycle；棋盘 7-19 路）
3. **Shuffle** — 打乱全部数据供训练使用
4. **Train** — 用 PyTorch 训练当前成长阶段的模型
5. **Export** — checkpoint 导出到 `modelstobetested/`，再过一轮 gatekeeper
6. **Copy** — 复制最新模型到 Windows（`/mnt/d/weiqi/weight/model.bin.gz`），刷新 ELO 追踪

### 学习率（LR）
- **当前：`-lr-scale-auto2 1.0`**（`synchronous_loop.sh` 的 train.sh 调用处传参）
- auto2 是阶梯衰减 schedule（按全局样本数，段内恒定）：<20M 12x / 20-40M 9x / 40-70M 6x / 70-100M 4x /
  100-140M 3x / 140-180M 2x / 180-220M 1.5x / 220-260M 1.0x / 260-300M 0.7x / ... / >600M 0.05x
- 改动后需**重启循环**（生成新 dated archive 才生效，见下方"停止训练"）
- 切换后 loss 可能出现短期跳升（模型重新适应大步长），属正常
- 若想再调强度：把 `-lr-scale-auto2 1.0` 的乘子改小（如 0.7~0.8）即可，不用动其他参数

### 初始阶段
- 如果 `models/` 为空，selfplay 会用 random-initialized 模型生成初始训练数据
- 数据累积到 10 万行后 shuffle 才能运行，之后开始训练循环


## GPU 使用（NVIDIA GeForce RTX 5070 Ti, 16GB）
- Selfplay / Train / Gatekeeper 三阶段 GPU 利用率分别约 40-90% / ~7% / ~93%（随模型容量上升）
- 总显存使用：~4GB / 16GB，gatekeeper 期间 ~12.8GB
- 128 线程（256 线程劣化 ~20%），selfplay 是 CPU 瓶颈

## 配置文件
- Selfplay: `selfplay1.cfg`（棋盘 7-19 路 19路75，maxVisits=800，cheapSearchVisits=100，policyInitAreaProp=0.08）
- Gatekeeper: `gatekeeper1.cfg`（棋盘 9-19 路，maxVisits=200，200 局/轮）

## 自动复制模型到 Windows
每个 cycle 的 copy 阶段结束后，会自动把最新模型复制到：
```
/mnt/d/weiqi/weight/model.bin.gz  (即 D:\weiqi\weight\model.bin.gz)
```

## ELO 校准（对照官方 b6c96+b10c128 混合链，`elo_calibration.py`）

估算我方模型在官方 kata1 小网络混合链上的 ELO：b6c96 63 个模型 + b10c128 22 个模型（同一 kata1 官方 ELO 标尺，合并后按 ELO 排序）。权重分别在 `external_models/b6c96/`、`external_models/b10c128/`，`.txt.gz` 已 gitignore，映射各自在 `models_elo.json`。

- **判据**：每轮 24 局（默认），2σ Wilson 区间下界 >50% 才算"确认能赢"，24 局下需观察 **≥17/24 胜（70.8%）**；观察 60% 只能确认 >43%，不够。
- **搜索**：在 b6c96+b10c128 合并链上二分找最高 ELO 的"确认能赢"模型（按官方 ELO 排序；我方不保证单调，但判据只看单点胜率）。不做 200 局终测。
- **协议（缺省）**：**日本规则 + 固定贴目 6.5 + 固定 19 路**（ko=SIMPLE/TERRITORY/tax=SEKI/禁自杀）——与第三方工具测试协议一致。
- **我方模型**：自动取 `training/models/` 里 step 最新的**已接受**模型（不在 modelstobetested/ 找——待测模型不算最强）。

用法（tmux 红线）：
```bash
tmux new-session -d -s elo_cal bash -c 'cd /home/xfang/KataGo-xf && python3 python/selfplay/elo_calibration.py 2>&1 | tee /tmp/opencode/elo_cal.log'
```
- 常用参数：`--rules japanese|gatekeeper`（缺省 japanese=日本规则+贴目6.5+19路）、`--boards 19|mixed`（仅 gatekeeper 模式生效）、`--games N`（每轮局数）、`--our-model PATH`（指定模型）、`--model-index-json PATH`（可重复指定；缺省混合 b6+b10）、`--game-threads`/`--max-visits`（缺省 24 线程/200 visits）、`--dry-run`
- 结果：`--outdir`（缺省 `/tmp/opencode/elo_cal_<时间戳>/`）下 `result.json`（probes + 确认能胜的最强模型 + 区间）
- 与 `match_models.sh`（任意两模型对战）互补：校准是对官方链定刻度，match 是内部互比
- **校准记录**：按模型记录在 `training/ELO_CALIBRATION.md`（每模型一般只测一次；脚本跑完自动更新该表格，有行则替换、无行则追加）

## 开局健康检查（一路/1-1 检测，`training/scripts/`）

两个独立脚本，都用 tmux 跑（内部会起 katago 子进程，遵守"独立 katago 必须 tmux"红线）：

### `opening_edge_check.py` — 一路(边线)病态检测（主脚本，三通道单图）
- **通道 A（policy 探针）**：每模型（**已接受 + 被拒**）一次 GTP 会话、4 次 kata-raw-nn 前向（空盘/2手后/4手后/6手后），
  提取**一路边线**（第1/最后行+第1/最后列，19路共72点）与 1-1 四角的 policy 概率质量；rules=japanese；
  被拒模型图上空心标记，控制台标 (rejected)
- **通道 B（selfplay SGF）**：前十手出现一路/1-1 的对局比例（黑白同模型）
- **通道 C（gatekeeper SGF）**：PB/PW 提取黑白模型名并各自关联 step，**每局同时计入双方模型**（不区分颜色），
  按模型聚合画一条趋势线
- 默认只看 step>=10M（早期 s5-7M 空盘 1-1 先验 peak 是另一种病态，非关注点）
- 病态参考线：edge 1.0% / p11 0.5% / SGF 1.0%；缓存增量（`.opening_edge_cache.json`），只算新模型
- 输出：`training/opening_edge_check.png`（三面板：探针/selfplay/gatekeeper）

用法（tmux 红线）：
```bash
tmux new-session -d -s opening_edge bash -c 'cd /home/xfang/KataGo-xf && /home/xfang/KataGo/python/.venv/bin/python training/scripts/opening_edge_check.py 2>&1 | tee /tmp/opencode/opening_edge.log'
```
- 常用参数：`--all`（看全部 step）、`--min-step 15e6`、`--model <path>`（只测指定模型）、`--no-chart`
- 训练中的模型出现新已接受模型后重跑即增量（探针缓存命中，秒级；新模型才起 katago）

### `opening_health_check.py` — 空盘开局价值健康检查（gap/贴目/中心质量，四面板图）
- 指标：天元-星位价值差 gap（健康 +9 左右）、dww 星位/天元（带符号首手胜率变化）、komi 单调性、
  policy 中心质量、p11 1-1 探针（空盘/2手/4手/6手）
- 教师基准（b10c384h6nbttflrs）：gap=+9.04，dww_c=-0.67，dww_t=+8.37
- 默认只测最新 1 个模型；`--all --accepted-only` 全量已接受模型（每模型 ~25s，66 个约 25 分钟）
- 输出：`training/opening_health_check.png`；缓存增量（`.opening_health_cache.json`）

用法（tmux 红线）：
```bash
# 只测最新模型（快）
tmux new-session -d -s opening_health bash -c 'cd /home/xfang/KataGo-xf && /home/xfang/KataGo/python/.venv/bin/python training/scripts/opening_health_check.py 2>&1 | tee /tmp/opencode/opening_health.log'
# 全量已接受模型（~25 分钟）
tmux new-session -d -s opening_health bash -c 'cd /home/xfang/KataGo-xf && /home/xfang/KataGo/python/.venv/bin/python training/scripts/opening_health_check.py --all --accepted-only 2>&1 | tee /tmp/opencode/opening_health.log'
```

### `teacher_progress.py` — 教师(b10c384h6nbttflrs)一致性分析
- 用教师模型前向分析各轮 selfplay npz，衡量我们搜索与强棋力的相似度：
  agreement%（策略 argmax 一致率）/ top3% / cover3%（教师 top1 是否在我们 top3 内）/
  p0loss（教师策略 vs 我们搜索目标的交叉熵，越低越接近）/ ptentr
- **教师 ckpt 在 `/mnt/d/weiqi/weight/b10c384h6nbttflrs.ckpt`**（旧 run 教师，需 D 盘挂载）；
  旧 run 已归档，教师模型仍保留用于对照
- 默认只算最新 1 轮；`--all` 全部未缓存轮次；`--min-step` 限定起始（默认 0 = 全部轮次，含随机期）
- 缓存增量（`.teacher_progress_cache.json`，key=轮次目录+全部 npz 签名+参数），重跑只算新轮次
- GPU 负载较高（教师前向），与训练并发没问题（每 batch 归还显存），但别和 gatekeeper 抢高峰期
- 输出：`training/teacher_progress.png`（一致率/p0loss 双面板）+ 控制台表格

用法（tmux 红线）：
```bash
# 增量（只算新轮次，推荐）
tmux new-session -d -s teacher_prog bash -c 'cd /home/xfang/KataGo-xf && /home/xfang/KataGo/python/.venv/bin/python training/scripts/teacher_progress.py --all --device cuda 2>&1 | tee /tmp/opencode/teacher_prog.log'
# 只算最新一轮（快）
tmux new-session -d -s teacher_prog bash -c 'cd /home/xfang/KataGo-xf && /home/xfang/KataGo/python/.venv/bin/python training/scripts/teacher_progress.py --device cuda 2>&1 | tee /tmp/opencode/teacher_prog.log'
```
- 2026-08-15 起已从训练循环移除（初期不用），需要时手动跑
- 当前 run 实测（2026-08-26）：agreement ~28→31%，cover3 50→60%，p0loss 4.3→3.8，
  整体缓慢接近教师；最新 s26M 一致率 27.8%（样本少，1430 局面）

### `teacher_gatekeeper_blunder.py` — 最新 gatekeeper 轮次教师相对恶手分析（单轮，2026-08-28 修订）

只分析最新一轮（step 最大的轮次目录，`--dir` 可指定）gatekeeper 对局：全部 19 路对局前 50 手，
教师（缺省 **b10c384h6nbttflrs**，可用 `--teacher` 换 b11c768h12nbt3tflrs-fson-silu 复核；b11 慢 ~3 倍）
50 visits next-root 评估，按黑白两模型分别输出恶手比例
（实际落子得分比教师最优着差 >2/3/5 点，regret=best+after 正值=恶手；nextroot 口径有再搜索偏差，
fair 口径为同一轮分析内比较）、±95%CI（按对局间方差）、黑/白分项、mean regret，
最后给一句候选 vs 对手差异结论；轮次进行中会标注"结果非最终"。
- sqlite 缓存位于脚本同目录 `training/scripts/.teacher_blunder_cache.sqlite`（已 gitignore，
  首次运行自动从旧 /tmp 路径迁移），轮次未跑完就重跑只增量补算；
  `--visits/--max-turn/--teacher` 改参数会换协议重新算；cfg 缺失时自动重建（同目录 teacher_analysis_50v.cfg）
- 输出：控制台表格 + `/tmp/opencode/teacher_gatekeeper_blunder.json`（summary+每手明细 raw）

用法（tmux 红线）：
```bash
tmux new-session -d -s teacher_blunder bash -c 'cd /home/xfang/KataGo-xf && python3 training/scripts/teacher_gatekeeper_blunder.py 2>&1 | tee /tmp/opencode/teacher_gatekeeper_blunder.log'
```

## 关键路径
```
training/
├── selfplay/
│   ├── random/tdata/     ← 初始随机数据（models/为空时生成）
│   └── <model>/tdata/    ← 各模型产出的自对弈数据（.npz）
├── shuffleddata/        ← 打乱后的数据（每次 shuffle 重建）
├── train/b8c192nbt-fson-mish-rvgl-bnh_run/ ← 训练 checkpoint（.ckpt）
├── torchmodels_toexport/ ← 待导出的 checkpoint
├── modelstobetested/    ← 待 gatekeeper 测试的模型
├── rejectedmodels/      ← gatekeeper 拒绝的模型
├── models/              ← 最终可用模型（.bin.gz）
├── gatekeepersgf/       ← gatekeeper 对局记录
├── ELO_TRACKER.md       ← ELO 链表格 + elo_chart.png（每 cycle 由 elo_history.sh 重新生成）
└── scripts/dated/       ← 每个 cycle 的脚本/配置存档
```

## 训练启停

### 启动训练（新建 tmux 会话）
```bash
tmux new-session -d -s katago_train bash -c 'bash /home/xfang/KataGo-xf/python/selfplay/synchronous_loop.sh xf-random-init /home/xfang/KataGo-xf/training b8c192nbt-fson-mish-rvgl-bnh_run b8c192nbt-fson-mish-rvgl-bnh 1 2>&1 | tee /home/xfang/KataGo-xf/training/loop.log'
```
- `bash -c '...'` — 把 pipeline 放在 tmux 会话内部执行，确保 `| tee loop.log` 能抓到日志
- `2>&1` — 把 `set -x` 的 stderr 输出也写入 loop.log
- **不要**把命令包在双引号里（`"..."`），否则 pipe 在 tmux 外层执行，loop.log 会是空的
- **不要**忘掉 `bash -c`，否则 pipe 抓不到 tmux 内部输出
- `synchronous_loop.sh` 现在是 `while true` 持续循环，**一个会话跑完一轮会自动开始下一轮**，无需手动重启

参数说明：
| 参数 | 值 | 含义 |
|---|---|---|
| NAMEPREFIX | `xf-random-init` | 模型名前缀，对弈时显示（ELO 链锚点，**迁移时保持不变**） |
| BASEDIR | `/home/xfang/KataGo-xf/training` | 训练数据/模型存放根目录 |
| TRAININGNAME | `b8c192nbt-fson-mish-rvgl-bnh_run` | 训练子目录名 |
| MODELKIND | `b8c192nbt-fson-mish-rvgl-bnh` | 模型规格（官方 NBT convnet，8 block / 192ch，四件套后缀；2026-08-15 起步） |
| USEGATING | `1` | 启用 Gatekeeper |

**注意：如果已有同名 tmux 会话在运行，需先停掉旧的再启动新的。**

### 停止训练（优雅，推荐：STOP 标志）
```bash
touch /home/xfang/KataGo-xf/training/STOP
```
loop 在每个 **cycle 完整结束后**检查该文件，存在则当前 cycle 的所有产出（数据、模型、ELO 记录）都落盘后自动退出，不损失进度。STOP 文件会被 loop 自动删除。
- 若想立即停止：`tmux kill-session -t katago_train`（**该命令被 opencode 权限规则拦截，AI 无法执行，只能由用户手动操作**；且会中断当前 cycle 内未完成的任务）
- 停止后确认会话已结束：`tmux ls`（无 katago_train 即已退出）

停止训练后：
- 当前 cycle 未完成的步骤（如训练到一半的 epoch）会被中断
- 已保存的 checkpoint、已下载的数据、已产出的模型不会丢失
- 下次启动训练会从当前进度继续（shuffle 会保留之前的数据）

### 关闭电脑前
1. 先停掉训练会话：`touch /home/xfang/KataGo-xf/training/STOP`，等当前 cycle 结束、`tmux ls` 确认会话退出
2. 确认 `nvidia-smi` 没有残留 GPU 进程
3. 如果有残留 katago 进程，用 `pkill katago` 清理（**仅限训练已经完全停止后**）

### 暂停/恢复训练（不杀掉进程，释放 GPU）
当有其他工作需要 GPU 但不想完全停掉训练时使用。
**对整个 tmux 会话发 pause 信号后 GPU 立刻释放，可以正常使用 GPU 跑其他任务。**

**暂停（释放 GPU，进程冻结）：**
```bash
pkill -STOP -x katago
```

此时 `nvidia-smi` 会看到 GPU 使用降至 0，但进程仍驻留在内存中。训练进度完全保留。

**恢复：**
```bash
pkill -CONT -x katago
```
进程从断点继续运行，GPU 重新被占用。

**注意：**
- 暂停期间 tmux 的 pipe（`| tee loop.log`）可能会因为 stdout buffer 满而卡住，但不影响 KataGo 进程本身
- 如果暂停数小时后恢复时发现 loop.log 不再更新，`tmux attach -t katago_train` 进入后 detach 即可恢复

## AI 操作红线（high priority）

### 绝对不干扰训练
- 只要 tmux 里有 katago 进程在跑，就视为**训练运行中**。此时**不允许暂停或停止训练**来抢 GPU，但可以并行跑 match 对战等额外 katago 进程
- **禁止 `pkill katago`**（仅用户确认训练已停止后才允许）
- **禁止触碰 `training/` 下的子目录**（models/, modelstobetested/, rejectedmodels/, gatekeepersgf/, selfplay/ 等）。所有 ad-hoc 文件只放 `/tmp/opencode/`
- **禁止编辑 AGENTS.md 或其他配置文件**，除非用户明确要求
- 如果训练启动后 match 等额外 katago 进程卡住，原因是并发进程太多导致首个棋谱生成慢，**不是 GPU 抢占问题**（WSL 支持多进程共享 GPU）

### 独立 katago 运行规则
- 任何 `katago gatekeeper` / `match` / `gtp` 等单独运行，**必须用 tmux session**：`tmux new-session -d -s <name> bash -c '...'`，禁止 `nohup &` 或裸后台 `&`
- 模型对战只用 `match` 命令，**不可用 gatekeeper**——gatekeeper 有排序逻辑（比较 s 编号），只在训练循环内部使用

### WSL CUDA
- CUDA 报错 `no CUDA-capable device is detected` **一定是 `LD_LIBRARY_PATH` 没设好**，不是 GPU 被占。WSL 支持多进程共享 GPU
- 如果新增 katago 进程启动后卡住没出棋谱，是并发进程太多导致初始化序贯慢，**等几分钟就好，不是 GPU 冲突**
- 命令前缀：`LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`
- 持久化：`export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`
- Python 脚本开 subprocess 时，必须手动把 `LD_LIBRARY_PATH` 传入 `env`

### 失败处理
- 同一操作失败 **2 次后**，停止尝试新方案，回头看 AGENTS.md，向用户汇报后再继续
- 任何 `kill`/`pkill` 类命令，必须先向用户确认，不可直接执行
| 操作 | 命令 |
|---|---|
| 查看实时日志 | `tmux attach -t katago_train` |
| 从 tmux 中 detach | `Ctrl+B, D` |
| **暂停训练（释放 GPU）** | `pkill -STOP -x katago` |
| **恢复训练** | `pkill -CONT -x katago` |
| **强制中断训练** | **见上方"停止训练"，由用户手动操作** |
| 查看训练监控 | `bash ~/KataGo-xf/training/scripts/monitor.sh` |
| 查看步数进度 | `grep "Global step" ~/KataGo-xf/training/train/b8c192nbt-fson-mish-rvgl-bnh_run/stdout.txt \| tail -3` |
| 查看 gatekeeper 日志 | `tail -30 ~/KataGo-xf/training/gatekeepersgf/stdout.txt` |
| 查看 tmux 会话 | `tmux ls` |
| 确认无残留 GPU 进程 | `nvidia-smi` |
