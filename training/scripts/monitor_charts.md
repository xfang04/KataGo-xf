# 训练图表解读指南

> 本文只说明现行脚本的输出。图中绝对值会随模型和数据分布变化，主要看趋势和多指标是否同步。

## teacher_progress.png：与强教师的一致性（2 面板）

`teacher_progress.py` 用固定 b10 教师前向分析我们的 selfplay NPZ。它是手动运行的诊断工具，
不在每个 training cycle 中自动执行。

- 左图 `agreement` / `top3 agreement`：教师策略与我们搜索目标的 top-1 或 top-3 重合度，越高越接近。
- 右图 `teacher p0loss`：教师策略相对我们搜索目标的交叉熵，越低越接近。
- 控制台还报告 `cover3`（教师 top-1 是否在我们 top-3 内）和 `ptentr`（我们搜索目标的熵）。
- `--show-vloss` 可额外显示教师价值 loss，默认不画。

这些指标衡量“与固定教师的相似度”，不是棋力 ELO，也不是训练目标。单轮样本少时可有明显波动。

## loss_curves.png：对自己训练目标的拟合（4 面板）

`loss_curves.py` 读取 train stdout，画出当前 run 的训练指标。

- `p0loss`：策略输出相对 MCTS 访问分布的交叉熵。
- `pacc1`：网络 top-1 与搜索目标 top-1 的命中率。
- `p0softloss`：相对软化策略目标的 loss；后期接近目标熵后自然趋平。
- `ptentr`：搜索目标的熵，是数据侧指标，不是模型输出熵。

完整 loss 定义见 `training/scripts/loss_metrics.md`。

## 联合判读

1. 先看 ELO/gatekeeper 是否有实战进展。
2. 再看 `p0loss` 与 `pacc1` 判断模型是否跟上自己的搜索目标。
3. 用 teacher agreement/p0loss 判断搜索棋路是否更接近固定强模型。
4. 开局问题单独看 `opening_edge_check.py` 和 `opening_health_check.py`，不从 loss 图推断。

只有多类指标在多个 cycle 上同步停滞或恶化，才适合下“训练瓶颈”结论。
