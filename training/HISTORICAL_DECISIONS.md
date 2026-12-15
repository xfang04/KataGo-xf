# 历史实验与决策摘要

> 本文只保留对当前 `b8c192nbt-fson-mish-rvgl-bnh` 训练仍有价值的结论。
> 实验数据、临时路径和已完成操作可从 Git 历史查看，不再作为现行操作手册。

## 1. Transformer 扩宽/加头实验

旧 run 曾尝试 `b5c192h3nbttflrs → b5c256h4nbttflrs`：

- 复制旧 attention head 能保持迁移初始功能，但新 head 长期高度冗余，分化速率受 LR 限制。
- 强行 Gram–Schmidt 正交化虽然去掉冗余，但会破坏已学好的函数，实战强度大幅回落。
- “参数无损迁移”不等于“新容量会自然被利用”。成熟模型中复制对称结构，梯度未必足以驱动有效分工。

当前决策：NBT 模型规格固定，不再进行加头、扩宽或迁移式成长。

## 2. 纯教师目标/官方数据蒸馏方案

旧方案拟用学生自对弈产生局面，再由强教师重分析，并以官方强模型 NPZ 作为主要训练目标。
实践后不继续，原因是整体数据闭环不适合当前目标：

- 教师数据与学生当前状态、规则/棋盘分布和搜索口径不完全一致，容易引入分布偏移。
- 强数据的低 loss 不等于当前自对弈闭环的实战提升，可能只是模仿目标更容易。
- 外部 NPZ 的版本、特征语义、目标头和 trainbucket 记账都增加了运维与验证风险。
- 最难保证的是“自己会到达的局面”的覆盖；过度使用官方 19 路数据还会稀释小棋盘与混合规则。

当前决策：训练数据只来自当前 run 的循环产出；教师模型仅用于诊断性分析，不作为训练数据源。

## 3. 旧 run 失效与重开

- 旧 Transformer run 在高 step 长期无法通过 gatekeeper，且其后期 selfplay 数据带有已知开局分布问题。
- 重开时只保留 `selfplay/random/` 作为冷启动数据，不复用旧模型自对弈数据和旧 shuffled buckets。
- “模型已经过顶点”时，将它的数据继续当教师会把当时的偏差继续注入新 run。

当前 run 已从零启动 b8c192 NBT，不再需要旧 B5/B8 选型和备份操作清单。

## 4. 19 路开局 OOD 病理

旧模型曾出现高 visits 搜索偏向天元附近的现象。最有用的长期结论是：

- 根节点的单次网络评估正常，不代表 MCTS 子树正常。
- 如果模型不会惩罚某个 OOD 开局，自我对弈的子树可能对它系统性乐观；visits 增加反而会放大错误。
- 检查必须同时看 policy 质量、实际 SGF 行为和价值响应，不能仅看空盘单点。
- 增加 19 路比例与高温 policy-init 多样性，能为异常开局补充“如何被惩罚”的数据。

现行监控以 `opening_edge_check.py` 和 `opening_health_check.py` 为准，旧 run 的具体阈值不应套用到当前模型。

## 5. Selfplay 性能实验

- 当前硬件上 selfplay 主要受 CPU/MCTS 搜索节奏限制，不是显存容量限制。
- 增大 NN batch 或单纯堆叠并发线程不一定提升吞吐；查询到达率不足时，大 batch 只会等待。
- 256 game threads 实测比 128 线程劣化约 20%，因此当前 selfplay 维持 128 线程。
- visits 是数据质量参数，不应为了让 GPU 看起来更忙而随意降低。

## 6. 批量 ELO 校准不再使用

曾实现按模型强弱单调假设行走的 staircase 批量校准。这种方法能节省 probe，
但它隐含了相邻模型可平滑比较的假设。不同 run 和不同架构的棋风差异可以破坏这个假设，
批量结果看似在同一尺度上，实际上可能不适合横向解读。

当前决策：仅使用 `elo_calibration.py` 对需要评估的单个已接受模型做独立二分校准，
结果记录到 `training/ELO_CALIBRATION.md`。

## 7. 仍在使用的分析工具

| 目的 | 现行工具 |
|---|---|
| 开局一路/1-1 病态 | `training/scripts/opening_edge_check.py` |
| 空盘价值、贴目、中心质量 | `training/scripts/opening_health_check.py` |
| 与强教师的策略一致性 | `training/scripts/teacher_progress.py` |
| gatekeeper 相对恶手 | `training/scripts/teacher_gatekeeper_blunder.py` |
| 自己的训练 loss | `training/scripts/loss_curves.py` |
