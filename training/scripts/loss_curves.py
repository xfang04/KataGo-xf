#!/usr/bin/env python3
"""KataGo 训练损失曲线图（loss curves）。

从 train/<run>/stdout.txt 解析 p0loss 等指标，绘制随训练步数（nsamp）变化的曲线。
- 横轴：训练样本数（nsamp，即 Global step）
- 纵轴：log 缩放（loss 早期下降幅度大，log 便于观察尾部收敛细节）
- 各输出头损失分两个子图：主损失（log 轴）+ 辅助指标（线性轴）
- 策略损失子图可叠加分解线：p0loss = H(target) + KL(model||target)
  （H(target) 来自 selfplay npz 的搜索目标熵，KL = p0loss − H(target)；
  默认关闭，用 --decompose 开启，会额外扫描 npz 约 1-2 分钟）

CLI: loss_curves.py [--stdout <stdout.txt>] [--out <png>] [--ref <stdout.txt>]...
  默认主曲线固定为当前 run（b8c192nbt-fson-mish-rvgl-bnh_run，2026-08-16 起写死）——
  不传 --stdout/--run 时不再扫描归并全部 run（旧 run 的 nsamp 更大，会抢占主曲线）；
  该 run 不存在/无数据时回退旧逻辑（扫描 *_run 按 nsamp 归并成长链）。
  默认不叠加旧模型参考线；需要时可重复传 --ref 添加（逗号分隔也行）。
  --no-decompose: 跳过 p0loss 分解线（省去 npz 扫描时间）
"""

import argparse
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_stdout(path, min_nsamp=None):
    """解析 train stdout.txt，返回 {指标名: [(nsamp, value), ...]}。
    min_nsamp: 过滤掉训练量低于此值的早期数据（如 s816256 之前的随机起步期）。"""
    fields = {
        "nsamp": None, "p0loss": None, "p0softloss": None, "p1loss": None,
        "vloss": None, "tdvloss1": None, "tdvloss2": None, "tdvloss3": None, "oloss": None,
        "sloss": None, "pacc1": None, "ptentr": None, "ptsoftentr": None,
    }
    series = {k: [] for k in fields}
    for ln in open(path, errors="ignore"):
        if "p0loss" not in ln:
            continue
        vals = {}
        for k in fields:
            m = re.search(r"\b" + k + r" = ([\d.]+)", ln)
            if m:
                vals[k] = float(m.group(1))
        if "nsamp" in vals:
            if min_nsamp is not None and vals["nsamp"] < min_nsamp:
                continue
            for k in fields:
                if k in vals:
                    series[k].append((vals["nsamp"], vals[k]))
    return series


def merge_series(series_list):
    """合并多条同链（无损迁移）stdout 曲线为一条，按 nsamp 排序去重。"""
    fields = list(series_list[0].keys())
    merged = {}
    for k in fields:
        pts = {}
        for s in series_list:
            for ns, v in s[k]:
                pts[ns] = v
        merged[k] = sorted(pts.items())
    return merged


def difference_series(series, minuend, subtrahend):
    """按相同 nsamp 计算两条序列之差。"""
    rhs = dict(series.get(subtrahend, []))
    return [(ns, value - rhs[ns]) for ns, value in series.get(minuend, []) if ns in rhs]


def scan_target_entropy(selfplay_dir, max_npz=4, min_nsamp=None):
    """从 selfplay/<model>/tdata/*.npz 扫描搜索目标熵 H(target)。

    返回 [(nsamp, H)]，nsamp 取模型名里的 s<step>，H = policyTargetsNCMove[:,0]
    归一化后的平均熵（nats）。"""
    import glob as _glob

    def step_of(name):
        m = re.search(r"s(\d+)", name)
        return int(m.group(1)) if m else None

    pts = []
    for d in sorted(_glob.glob(str(selfplay_dir) + "/*/")):
        step = step_of(Path(d).name)
        if step is None:
            continue
        if min_nsamp is not None and step < min_nsamp:
            continue
        files = sorted(_glob.glob(d + "tdata/*.npz"))
        if not files:
            continue
        hs = []
        for f in files[:max_npz]:
            try:
                arr = np.load(f)
                p = arr["policyTargetsNCMove"][:, 0, :].astype(np.float64)
                s = p.sum(axis=1, keepdims=True)
                s[s <= 0] = 1.0
                p = p / s
                logp = np.zeros_like(p)
                m = p > 0
                logp[m] = np.log(p[m])
                hs.append(float(-(p * logp).sum(axis=1).mean()))
            except Exception:
                continue
        if hs:
            pts.append((step, sum(hs) / len(hs)))
    return sorted(pts)


def plot(series, out_file, ref_series_list=None, decompose=None):
    fig, axes = plt.subplots(2, 3, figsize=(19, 9))
    fig.suptitle("Training Loss Curves (x = samples)", fontsize=14)

    def plot_refs(ax, key, color, base_label):
        if not ref_series_list:
            return
        for label, ref in ref_series_list:
            pts = ref.get(key)
            if pts:
                rxs = [p[0] for p in pts]
                rys = [p[1] for p in pts]
                ax.plot(rxs, rys, label=f"{base_label} ({label})", color=color,
                        linestyle="--", linewidth=1.2, alpha=0.7)

    # 子图1: policy loss（数值大，单独显示）
    ax = axes[0][0]
    pts = series["p0loss"]
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label="policy p0loss", color="tab:blue", linewidth=1.5)
    plot_refs(ax, "p0loss", "tab:blue", "p0loss")
    if decompose:
        hpts, klpts = decompose
        if hpts:
            ax.plot([a for a, _ in hpts], [b for _, b in hpts], label="H(target)",
                    color="tab:orange", linestyle="--", linewidth=1.4)
        if klpts:
            ax.plot([a for a, _ in klpts], [b for _, b in klpts], label="KL = p0loss - H(target)",
                    color="tab:purple", linestyle="--", linewidth=1.4)
    ax.set_xlabel("samples")
    ax.set_ylabel("loss")
    ax.set_title("Policy loss (p0loss = H(target) + KL)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 子图2: value loss（价值头主目标——空盘价值病理的直接训练信号）
    ax = axes[0][1]
    pts = series["vloss"]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                label="vloss", color="tab:red", linewidth=1.5)
    plot_refs(ax, "vloss", "tab:red", "vloss")
    ax.set_xlabel("samples")
    ax.set_ylabel("loss")
    ax.set_title("Value loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 子图4: 三个时间跨度的 TD value loss，比已平台化的 soft policy loss 更适合监控。
    ax = axes[1][0]
    td_specs = [
        ("tdvloss1", "tab:purple"),
        ("tdvloss2", "tab:brown"),
        ("tdvloss3", "tab:pink"),
    ]
    for key, color in td_specs:
        pts = series[key]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    label=key, color=color, linewidth=1.4)
        plot_refs(ax, key, color, key)
    ax.set_xlabel("samples")
    ax.set_ylabel("loss")
    ax.set_title("TD value losses (short / medium / long horizon)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 子图5: 终局领地与逐点计分（尺度接近，适合同轴观察）。
    ax = axes[1][1]
    pts = series["sloss"]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                label="sloss", color="tab:orange", linewidth=1.4)
    pts = series["oloss"]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                label="oloss", color="tab:red", linewidth=1.4)
    plot_refs(ax, "sloss", "tab:orange", "sloss")
    plot_refs(ax, "oloss", "tab:red", "oloss")
    ax.set_xlabel("samples")
    ax.set_ylabel("loss")
    ax.set_title("Ownership and scoring loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 子图3: 策略准确率 (线性)
    ax = axes[0][2]
    pts = series["pacc1"]
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label="pacc1", color="tab:blue", linewidth=1.5)
    plot_refs(ax, "pacc1", "tab:blue", "pacc1")
    ax.set_xlabel("samples")
    ax.set_ylabel("pacc1")
    ax.set_title("Policy accuracy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 子图6: 策略熵 (线性)
    ax = axes[1][2]
    pts = series["ptentr"]
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label="ptentr", color="tab:green", linewidth=1.5)
    plot_refs(ax, "ptentr", "tab:green", "ptentr")
    ax.set_xlabel("samples")
    ax.set_ylabel("ptentr")
    ax.set_title("Policy entropy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_file, dpi=120)
    plt.close()
    print(f"Chart saved: {out_file}")



def main():
    basedir = os.environ.get("KATAGO_BASEDIR", "/home/xfang/KataGo-xf/training")
    parser = argparse.ArgumentParser(description="KataGo loss curves")
    parser.add_argument("--stdout", default=None,
                        help="train stdout.txt 路径（默认取 training/train/b5c*run/stdout.txt 最新）")
    parser.add_argument("--run", default=None,
                        help="只画指定 run 的 stdout（如 b5c192h3nbttflrs_run），跳过成长链归并")
    parser.add_argument("--out", default=None, help="输出 png（默认 training/loss_curves.png）")
    parser.add_argument("--ref", action="append", default=None,
                        help="参考 stdout.txt（可重复传，逗号分隔也行；默认不显示参考线）")
    parser.add_argument("--no-ref", action="store_true", help="不画参考线")
    parser.add_argument("--min-nsamp", type=float, default=804608,
                        help="过滤训练量低于此值的早期数据（默认 804608 = s816256 导出时，即负 ELO 时代）")
    parser.add_argument("--selfplay-dir", default=None, help="selfplay npz 目录（默认 basedir/selfplay）")
    parser.add_argument("--max-npz", type=int, default=4, help="每个模型目录采样 npz 数（分解线用）")
    parser.add_argument("--decompose", action="store_true",
                        help="在策略损失子图叠加 p0loss 分解线 H(target)/KL（默认关闭，需扫描 npz）")
    args = parser.parse_args()

    if args.stdout is None:
        import glob
        if args.run is not None:
            cands = [os.path.join(basedir, "train", args.run, "stdout.txt")]
            cands = [p for p in cands if os.path.exists(p)]
        else:
            # 默认主链写死为当前 run（B8 convnet）：旧 run nsamp 更大且起点相近，
            # 扫描归并会把它当成主链/与主链合并（2026-08-16）
            cands = []
            default_main = os.path.join(basedir, "train", "b8c192nbt-fson-mish-rvgl-bnh_run", "stdout.txt")
            if os.path.exists(default_main):
                raw = parse_stdout(default_main)
                if raw["p0loss"]:
                    cands = [default_main]
            if not cands:
                cands = sorted(glob.glob(os.path.join(basedir, "train", "*_run", "stdout.txt")))
        if not cands:
            print("No train stdout.txt found")
            return
        # 成长链归并（2026-08-11）: 无损迁移后同一链的多个 run（如 b5c192h3nbttflrs_run
        # → b5c256h4nbttflrs_run）nsamp 首尾衔接（h3 终点 35.74M ≈ h4 起点 35.76M），
        # 按连续性归为一链画整条曲线，否则迁移后主曲线从 35.7M 截断重起、早期历史丢失
        GAP_TOL = 200000  # 容忍迁移时 nsamp 小间断（< 2 epoch）
        parsed = []
        for p in cands:
            raw = parse_stdout(p)  # 不滤 min_nsamp，用于衔接判断
            if raw["p0loss"]:
                parsed.append((p, raw))
        if not parsed:
            print("No loss data found")
            return
        parsed.sort(key=lambda ps: ps[1]["nsamp"][0][0])
        chains = []
        for p, raw in parsed:
            first = raw["nsamp"][0][0]
            if chains and first <= chains[-1][-1][1]["nsamp"][-1][0] + GAP_TOL:
                chains[-1].append((p, raw))
            else:
                chains.append([(p, raw)])
        # 取当前链（最新样本数所在链）
        chain = max(chains, key=lambda c: c[-1][1]["nsamp"][-1][0])
        if len(chain) > 1:
            parts = [parse_stdout(p, args.min_nsamp) for p, _ in chain]
            parts = [pt for pt in parts if pt["p0loss"]]
            series = merge_series(parts)
            label = " → ".join(os.path.basename(os.path.dirname(p)) for p, _ in chain)
            print(f"Same-chain merged: {label}")
        else:
            args.stdout = chain[0][0]
    if args.out is None:
        args.out = os.path.join(basedir, "loss_curves.png")

    ref_paths = []
    for r in (args.ref or []):
        for group in r.split(","):
            group = group.strip()
            if group:
                ref_paths.append([p.strip() for p in group.split("+") if p.strip()])
    if args.no_ref:
        ref_paths = []

    ref_list = []
    for group in ref_paths:
        parts = [parse_stdout(rp, args.min_nsamp) for rp in group]
        parts = [p for p in parts if p["p0loss"]]
        if not parts:
            print(f"skip refs (no data): {group}")
            continue
        label = "→".join(os.path.basename(os.path.dirname(rp)) for rp in group)
        if len(parts) == 1:
            ref_list.append((label, parts[0]))
        else:
            ref_list.append((label, merge_series(parts)))

    if args.stdout is not None:
        series = parse_stdout(args.stdout, args.min_nsamp)
    if not series["p0loss"]:
        print("No loss data found")
        return

    decompose = None
    if args.decompose:
        sp_dir = Path(args.selfplay_dir) if args.selfplay_dir else Path(basedir) / "selfplay"
        if sp_dir.is_dir():
            hpts = scan_target_entropy(sp_dir, args.max_npz, args.min_nsamp)
            p0idx = {ns: v for ns, v in series["p0loss"]}
            klpts = []
            for ns, h in hpts:
                best = None
                for k, v in p0idx.items():
                    if k <= ns:
                        best = v
                    else:
                        break
                if best is not None:
                    klpts.append((ns, best - h))
            decompose = (hpts, klpts)
            if hpts:
                print(f"Decompose: {len(hpts)} H(target) points, latest H={hpts[-1][1]:.3f}, KL={klpts[-1][1]:.3f}")
        else:
            print(f"selfplay dir not found: {sp_dir}")

    plot(series, args.out, ref_list, decompose)


if __name__ == "__main__":
    main()
