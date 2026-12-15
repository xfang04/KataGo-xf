# 使用官方 kata1 数据续训

2026-09-15 从本地最新 checkpoint（114,679,040 样本）继续训练原来的
`b8c192nbt-fson-mish-rvgl-bnh`。保留 optimizer、SWA 和全局步数。
模型名称和训练目录不变。97,025,280 样本的已接受模型仍是切换时的对战基准。

切换前备份：`D:\weiqi\backup\training_20260915_081228`。

## 数据与循环

- 来源：https://katagoarchive.org/kata1/trainingdata/index.html
- 这是官方自对弈的搜索目标和价值标签；NPZ 不是训练好的模型权重。
- `official_data_feed.py` 每轮补一份最近缺少的日包，最新日期优先，最多缓存最近 3 天。
  索引每 6 小时刷新。包解压并通过 ZIP CRC 检查后原子发布，再删除压缩包。
- 输入只用 `training/officialdata/raw/`，不混入旧 selfplay。
- 原始文件按固定路径哈希留出 5% 验证集；其余训练。每轮重新打乱、
  抽取最多约 150 万行（分离前），每 epoch 训练约 10 万样本，验证最多约 2 万样本。
- 每轮 10 epoch，约 100 万训练样本。取消依赖本地产数的 train bucket，
  使用固定训练预算；缓存窗口内允许跨轮重复，需同时观察验证损失与对战结果。
- `-lr-scale-auto2 0.3`，切换时约为原学习率的 30%，其后继续按全局样本数衰减。
- 导出、gatekeeper（沿用当前配置，接受阈值 55%）、ELO 和 loss 图仍运行。
  Windows `weight/model.bin.gz` 更新为步数最高的已接受模型。
- 数据与 shuffle 输出有独立目录；旧 selfplay 和旧 shuffleddata 保留。
- 新 loop 仍从 dated snapshot 运行，更新代码或环境参数需正常结束后重启。

## 启动与停止

原 `katago_train` 会话必须已退出，避免两个进程同时写 checkpoint。

```bash
tmux new-session -d -s katago_official bash -c 'cd /home/xfang/KataGo-xf && bash python/selfplay/official_training_loop.sh 2>&1 | tee -a training/logs/official_loop.log'
```

可通过启动时环境变量修改 `OFFICIAL_DAYS`（默认 3，范围 1–7）、
`OFFICIAL_LR_SCALE_AUTO2`（默认 0.3）、`OFFICIAL_EPOCHS_PER_CYCLE`（默认 10）。

```bash
touch /home/xfang/KataGo-xf/training/STOP
```

当前完整周期结束后退出并清除 STOP；不要同时启动旧 selfplay 循环。
下载、解压、shuffle 或训练发生错误时停止，检查日志后再续跑。
下载仅重试一次；断点下载使用 `.part` 文件。

## 观察

原监控命令 `bash training/scripts/monitor.sh` 可自动识别官方数据循环，
显示数据日期、训练/验证样本数、最新指标、阶段和 GPU。已打开的旧监控需退出后重开。
只显示一次可用 `KATAGO_MONITOR_ONCE=1 bash training/scripts/monitor.sh`。

```bash
tail -40 training/logs/official_loop.log
tail -20 training/train/b8c192nbt-fson-mish-rvgl-bnh_run/metrics_val.json
tail -30 training/gatekeepersgf/stdout.txt
```

验证 loss 下降表示对官方标签拟合改善，不等于棋力提高；以相同协议下的对战为准。
只改数据来源不能预先确定该网络能达到的棋力上限。
