#!/usr/bin/env python3
"""opening_health_check.py — 空盘开局健康检查（层1+层2，每模型 ~20-30s）。

针对"固定贴目下价值头失明/非单调导致高-visits 胡下"的病理，对每个模型做一次 GTP 会话、
5 次 kata-raw-nn（秒级前向），提取：

  层1  policy_center_mass : 空盘策略中央区域质量占比（%），随层2 免费计算并缓存，已不画入图表
  层2  dww_corner         : (whiteWin(下Q16星位后) - whiteWin(空盘)) ×100，带符号，健康≈0（教师 -0.7）
       dww_tengen         : (whiteWin(下K10天元后) - whiteWin(空盘)) ×100，带符号，健康为正（教师 +8.4）
       gap_tengen_corner  : (whiteWin(天元) - whiteWin(星位)) ×100，健康为正(天元更差，教师 +9.0)
       komi_mono_ok       : whiteWin(6.5) < (7.5) < (8.5) 是否严格递增（健康必须 True）
   规则：一律 -override-config rules=japanese（教师在日本规则下阶梯最干净，tromp 下教师自身也呈块状）

缓存：key = 模型文件路径 + 签名(mtime,size)，增量只算新模型。
图表：x = 训练步数，输出 training/opening_health_check.png（默认）。

用法:
  python3 opening_health_check.py --all                 # 全量（未缓存的全部模型）
  python3 opening_health_check.py                       # 只测最新一个模型
  python3 opening_health_check.py --model <model.bin.gz>
  python3 opening_health_check.py --all --max-models 20 # 限制数量（调试）
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

BASEDIR = "/home/xfang/KataGo-xf/training"
KATAGO_BIN = os.environ.get("KATAGO_TRT_BIN", "/home/xfang/katago/usr/bin/katago")
GTP_CFG = "/home/xfang/KataGo-xf/cpp/configs/gtp_example.cfg"
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".opening_health_cache.json")
OUT_PNG = os.path.join(BASEDIR, "opening_health_check.png")

XCHAR = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # GTP 列名（跳过 I）
CACHE_VERSION = 4  # 缓存结构版本（v4: 切换到日本规则 rules=japanese，教师基准重测）

# 教师模型 (b10c384h6nbttflrs) 基准值, 2026-08-14 实测 (rules=japanese), 画参考线用
TEACHER_REF = {
    "gap_tengen_corner": 9.04,
    "dww_corner": -0.67,
    "dww_tengen": 8.37,
    "ww_komi65": 0.5173,
    "ww_komi75": 0.6085,
    "ww_komi85": 0.6818,
}


def trt_env():
    env = os.environ.copy()
    libs = "/home/xfang/tensorrt/TensorRT-10.16.1.11/lib:/home/xfang/katago/usr/lib:/usr/lib/wsl/lib"
    nv = subprocess.run(["find", "/home/xfang/tensorrt/nvidia-libs/nvidia", "-type", "d", "-name", "lib"],
                        capture_output=True, text=True).stdout.strip().split("\n")
    nv = [p for p in nv if p]
    env["LD_LIBRARY_PATH"] = ":".join(nv) + ":" + libs
    return env


def find_models(run_prefix=None, accepted_only=False):
    subs = ["models"] if accepted_only else ["models", "rejectedmodels", "models_extra"]
    files = []
    for sub in subs:
        files += glob.glob(os.path.join(BASEDIR, sub, "b5c*", "model.bin.gz"))
    if run_prefix:
        files = [f for f in files if os.path.basename(os.path.dirname(f)).startswith(run_prefix)]
    seen = set()
    uniq = []
    for f in sorted(files):
        d = os.path.dirname(f)
        if d in seen:
            continue
        seen.add(d)
        uniq.append(f)
    return uniq


def step_of(path):
    m = re.search(r"-s(\d+)-d", os.path.dirname(path))
    return int(m.group(1)) if m else 0


def parse_raw_nn(txt):
    """返回 (whiteWin, policy_grid_or_None)"""
    m = re.search(r"whiteWin\s+([\d.e+-]+)", txt)
    ww = float(m.group(1)) if m else None
    grid = None
    pidx = txt.find("policy\n")
    if pidx >= 0:
        pidx2 = txt.find("policyPass", pidx)
        block = txt[pidx:pidx2 if pidx2 > 0 else pidx + 4000]
        rows = []
        for line in block.splitlines()[1:]:
            vals = re.findall(r"[0-9.e+-]+", line)
            if len(vals) == 19 and len(rows) < 19:
                rows.append([float(v) for v in vals])
        if len(rows) == 19:
            grid = np.array(rows)
    return ww, grid


def run_session(model_path):
    cmds = (
        "boardsize 19\n"
        "komi 6.5\n"
        "kata-raw-nn B 0 0\n"
        "komi 7.5\nkata-raw-nn B 0 0\n"
        "komi 8.5\nkata-raw-nn B 0 0\n"
        "komi 6.5\n"
        "play B Q16\nkata-raw-nn W 0 0\n"
        "undo\n"
        "play B K10\nkata-raw-nn W 0 0\n"
        "quit\n"
    )
    out = subprocess.run(
        [KATAGO_BIN, "gtp", "-model", model_path, "-config", GTP_CFG,
         "-override-config", "rules=japanese"],
        input=cmds, capture_output=True, text=True, env=trt_env(), timeout=300)
    txt = out.stdout
    wws = [m for m in re.findall(r"whiteWin\s+([\d.e+-]+)", txt)]
    if len(wws) < 5:
        raise RuntimeError(f"whiteWin 数量不足({len(wws)}): {out.stderr[-200:]}")
    ww_empty65, ww_empty75, ww_empty85, ww_q16, ww_k10 = [float(v) for v in wws[:5]]
    # 第一个 policy 网格 = 空盘策略
    grid = None
    for block in re.split(r"= \n", txt):
        ww, g = parse_raw_nn(block)
        if g is not None and grid is None:
            grid = g
    center_mass = 0.0
    if grid is not None:
        center = grid[4:15, 5:15]  # 行5-15(网格索引4-14), 列F-O(索引5-14)
        center_mass = float(center.sum() / grid.sum() * 100.0)
    return {
        "ww_empty65": ww_empty65, "ww_empty75": ww_empty75, "ww_empty85": ww_empty85,
        "ww_q16": ww_q16, "ww_k10": ww_k10, "policy_center_mass": center_mass,
    }


def metrics_of(r):
    return {
        "dww_corner": (r["ww_q16"] - r["ww_empty65"]) * 100.0,   # 带符号: 黑下星位后白棋胜率变化, 健康为负(白亏)
        "dww_tengen": (r["ww_k10"] - r["ww_empty65"]) * 100.0,   # 带符号: 黑下天元后白棋胜率变化, 健康为小幅负
        "gap_tengen_corner": (r["ww_k10"] - r["ww_q16"]) * 100.0,
        "komi_mono_ok": bool(r["ww_empty65"] < r["ww_empty75"] < r["ww_empty85"]),
        "policy_center_mass": r["policy_center_mass"],
        "ww_komi65": r["ww_empty65"],
        "ww_komi75": r["ww_empty75"],
        "ww_komi85": r["ww_empty85"],
        "ww_after_q16": r["ww_q16"],
        "ww_after_k10": r["ww_k10"],
    }


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache):
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE_FILE)


def setup_cjk_font():
    import matplotlib
    from matplotlib import font_manager
    candidates = [
        "/mnt/c/Windows/Fonts/NotoSansSC-VF.ttf",
        "/mnt/c/Windows/Fonts/Deng.ttf",
        "/mnt/c/Windows/Fonts/msyh.ttc",
    ]
    for c in candidates:
        if os.path.exists(c):
            font_manager.fontManager.addfont(c)
            name = font_manager.FontProperties(fname=c).get_name()
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


def make_chart(rows, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_cjk_font()
    steps = [r["step"] / 1e6 for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)

    ax = axes[0]
    ax.plot(steps, [r["gap_tengen_corner"] for r in rows], "o-", ms=4, color="#d62728",
            label="天元-星位价值差 (ww天元 − ww星位) ×100")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.axhline(TEACHER_REF["gap_tengen_corner"], color="#d62728", ls=":", lw=1, alpha=0.7,
               label=f"教师基准 +{TEACHER_REF['gap_tengen_corner']:.1f}")
    ax.set_ylabel("天元-星位价值差")
    ax.set_title("空盘开局健康检查 (层2)：天元-星位价值差 / 第一手敏感度 / 贴目响应")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(steps, [r["dww_corner"] for r in rows], "o-", ms=4, color="#2ca02c",
            label="dww星位 (黑下星位后白胜率变化) ×100, 健康为负")
    ax.plot(steps, [r["dww_tengen"] for r in rows], "s--", ms=4, color="#1f77b4",
            label="dww天元 (黑下天元后白胜率变化) ×100, 健康为小幅负")
    ax.axhline(TEACHER_REF["dww_corner"], color="#2ca02c", ls=":", lw=1, alpha=0.7,
               label=f"教师星位基准 {TEACHER_REF['dww_corner']:+.1f}")
    ax.axhline(TEACHER_REF["dww_tengen"], color="#1f77b4", ls=":", lw=1, alpha=0.7,
               label=f"教师天元基准 {TEACHER_REF['dww_tengen']:+.1f}")
    ax.axhline(0, color="gray", ls="-", lw=0.8, alpha=0.5)
    ax.set_ylabel("第一手胜率变化(带符号)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    for key, komi, color, ls in (("ww_komi65", "贴目 6.5", "#8c564b", "-"),
                                 ("ww_komi75", "贴目 7.5", "#e377c2", "--"),
                                 ("ww_komi85", "贴目 8.5", "#17becf", ":")):
        ys = [r.get(key) for r in rows]
        xs = [s for s, y in zip(steps, ys) if y is not None]
        ys = [y for y in ys if y is not None]
        if xs:
            ax.plot(xs, ys, "o-", ms=3, color=color, ls=ls, lw=1, label=f"空盘 whiteWin @ {komi}")
    ax.set_ylabel("whiteWin")
    ax.plot([steps[0], steps[-1]], [TEACHER_REF["ww_komi65"]] * 2, ls=":", lw=1, color="#8c564b", alpha=0.6)
    ax.plot([steps[0], steps[-1]], [TEACHER_REF["ww_komi75"]] * 2, ls=":", lw=1, color="#e377c2", alpha=0.6)
    ax.plot([steps[0], steps[-1]], [TEACHER_REF["ww_komi85"]] * 2, ls=":", lw=1, color="#17becf", alpha=0.6)
    ax.set_title("贴目响应（健康必须三条线分离且严格递增；虚线=教师基准 6.5/7.5/8.5）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("训练步数 (M samples)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="全量（未缓存的所有模型）")
    ap.add_argument("--model", default=None, help="指定单个模型 .bin.gz")
    ap.add_argument("--run-prefix", default=None,
                    help="只处理 run 名前缀匹配的模型目录（如 b5c192h3nbttflrs_run，只看三头）")
    ap.add_argument("--accepted-only", action="store_true", help="只看已通过 gatekeeper 的模型（models/）")
    ap.add_argument("--max-models", type=int, default=0, help="最多处理 N 个模型（0=不限）")
    ap.add_argument("--out", default=OUT_PNG, help="输出 png")
    ap.add_argument("--no-chart", action="store_true")
    args = ap.parse_args()

    if args.model:
        candidates = [args.model]
    else:
        candidates = find_models(run_prefix=args.run_prefix, accepted_only=args.accepted_only)
    if args.all or args.model:
        todo = candidates
    else:
        todo = candidates[-1:] if candidates else []
    if args.max_models > 0:
        todo = todo[-args.max_models:]

    cache = load_cache()
    rows = []
    new_count = 0
    for i, path in enumerate(todo):
        key = path
        sig = None
        try:
            st = os.stat(path)
            sig = [int(st.st_mtime), st.st_size]
        except OSError:
            pass
        entry = cache.get(key)
        if entry and entry.get("sig") == sig and entry.get("v") == CACHE_VERSION:
            rows.append(entry)
            continue
        try:
            raw = run_session(path)
        except Exception as e:
            print(f"[{i+1}/{len(todo)}] FAIL {os.path.dirname(path)}: {e}", flush=True)
            continue
        m = metrics_of(raw)
        entry = {"step": step_of(path), "path": path, "sig": sig, "v": CACHE_VERSION, **m}
        cache[key] = entry
        rows.append(entry)
        new_count += 1
        if new_count % 10 == 0:
            save_cache(cache)
        print(f"[{i+1}/{len(todo)}] s{entry['step']:,}  gap={m['gap_tengen_corner']:+.2f} "
              f"dww_c={m['dww_corner']:+.2f} dww_t={m['dww_tengen']:+.2f} "
              f"mono={m['komi_mono_ok']} center={m['policy_center_mass']:.1f}%", flush=True)
    save_cache(cache)

    if not rows:
        print("无数据"); return
    rows.sort(key=lambda r: r["step"])
    broken = [r for r in rows
              if (not r["komi_mono_ok"]) or r["gap_tengen_corner"] < 1.0 or r["dww_corner"] > -0.5]
    print(f"\n共 {len(rows)} 个模型 ({new_count} 个新算), 病态 {len(broken)} 个")
    latest = rows[-1]
    print(f"最新 s{latest['step']:,}: gap={latest['gap_tengen_corner']:+.2f} "
          f"dww_c={latest['dww_corner']:+.2f} dww_t={latest['dww_tengen']:+.2f} "
          f"mono={latest['komi_mono_ok']} center={latest['policy_center_mass']:.1f}%")
    if not args.no_chart:
        make_chart(rows, args.out)
        print(f"图表: {args.out}")


if __name__ == "__main__":
    main()
