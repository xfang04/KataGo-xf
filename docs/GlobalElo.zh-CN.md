# Mix256 全局 Elo 与外部评测

评分器独立读取本次 run 的 `cycles.csv`、门测日志及 `global_elo/*/result.json`。CPU 观察器每 30 秒检查一次变化，只写入 `global_elo/`。它不修改门测、训练数据或已接受模型。机器重启后如需恢复观察器，先检查 tmux 是否已有 `mix_bt_cpu`。

```bash
cd ~/KataGo-xf
export KATAGO_PYTHON="$HOME/KataGo/python/.venv/bin/python"
tmux new-session -d -s mix_bt_cpu env KATAGO_PYTHON="$KATAGO_PYTHON" bash "$PWD/python/selfplay/watch_global_elo.sh"
cat ~/katago-runs/mix256-rsnh-a01/global_elo/ratings.json
cat ~/katago-runs/mix256-rsnh-a01/global_elo/planned.json
```

本次 run 已把 SciPy 单独装到 `$D/elo-deps`。从仓库根目录运行，先激活包含 NumPy、SciPy 的训练环境，或通过 KATAGO_PYTHON 指定解释器。仓库仅附两套 JSON 索引，缺失对应本地权重时跳过该锚点。评分器复用 dated 快照的 `katago.utils.elo`。测试使用以下命令。

```bash
D=$HOME/katago-runs/mix256-rsnh-a01
PYTHONPATH="$D/elo-deps:$(cat "$D/snapshot.path"):$PWD/python" ~/KataGo/python/.venv/bin/python -m unittest discover -s python/tests -p test_global_elo.py
```

## 读数

动态预算下，`cycles.csv` 只展示每轮最后一个候选。若 `exports > 1`，评分器按 `logs/<cycle>/gates.json` 还原该轮所有候选，核对导出数量、末位候选和引擎日志顺序。缺少明细时停止评分。旧的单候选轮次无需补文件。未归档轮次的日志不入分。

例如本轮第一场是第 5 次 PASS，第二场 FAIL，两个候选都计入 BT，第一场胜者保留为现任并触发跨两代评测计划。若第二场也 PASS，第一场的跨代计划仍保留，现任更新为第二场胜者。官方探测按有训练增量的轮次计数，每轮至多一次。

- `ratings.json` 的 `ratings` 包含 PASS 和 FAIL。按实际结算局数及得分拟合 Bradley–Terry，和棋算半分。仅全胜或全败时给双方各加半分。random 固定为相对零点，`margin95` 是以差值协方差计算的近似 95% 区间半宽。此区间没有校正晋级选择偏差、对局相关性或模型失配。
- `chain` 保留原有门测链分数。没有跨代闭环时，树上拟合与链式结果一致。跨代结果只能减轻漂移，不能保证消除。
- `probes` 单列官方参照。取对手的 kata1 分数加本场得分率换算的 Elo 差。区间按独立误差近似合并索引 uncertainty 和本场抽样误差。全胜或全败只显示战绩。评测使用本次门测规则，不能当作平台认证分数，也不能和旧日本规则校准直接拼接。
- `planned.json` 只展示最近归档轮的计划，每次更新覆盖。CPU 观察器不会自动启动对局。每 5、10、20 个 PASS 分别建议对前 2、5、10 代进行 64、64、100 局，周期重合时叠加。从第 20 个有训练样本增量的轮次起，每 5 轮建议一场 48 局官方探测。首次选择本地最低分，后续根据上场表现和本地 BT 增量选择最接近的锚点。同一权重组合不重复。
- 只有显式选择 `--play` 的独立 tmux 任务才调用 `katago match`。使用当前快照门测配置，黑白各半，未采用配对开局。保留配置、双方 SHA256、SGF、耗时和结果。局数不完整或颜色不平衡时拒绝入表，已存在目录不自动重跑。额外对局时间记录在 `matches`，不包含在训练轮次 CSV 内。
