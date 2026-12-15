#!/usr/bin/env python3
"""opening_edge_check.py — 一路(边线)病态检测（独立脚本，三通道单图）。

把原 opening_11_check.py 的 1-1 角点检测扩展为"一路所有点"（棋盘第一行/最后一行/第一列/最后一列），
并新增 gatekeeper 棋谱通道（黑白双方模型不同，按模型分别统计）。

通道 A（模型 policy 探针）: 每模型（已接受 + 被拒）一次 GTP 会话、4 次 kata-raw-nn 前向
  （空盘 / 2手后 / 4手后 / 6手后），提取一路边线 (edge) 与 1-1 四角 (p11) 的 policy 概率质量。
  规则固定 rules=japanese。缓存增量，只算新模型；被拒模型图上用空心标记。

通道 B（selfplay SGF 行为）: selfplay/*/sgfs/ 对局（黑白同模型），前十手内出现
  一路点/1-1 点的对局比例。

通道 C（gatekeeper SGF 行为）: gatekeepersgf/*/sgfs/ 对局（黑白不同模型），从 PB/PW 提取
  双方模型名并各自关联到 step，每局同时计入黑白双方模型，按模型聚合前十手一路/1-1 比例，画一条趋势线。

默认只看 step >= 10M（早期空盘 1-1 先验 peak 是另一种病态，非当前关注点）。

用法:
  python3 opening_edge_check.py              # 默认: step>=10M
  python3 opening_edge_check.py --all
  python3 opening_edge_check.py --min-step 15e6
  python3 opening_edge_check.py --no-chart
  python3 opening_edge_check.py --model <model.bin.gz>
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
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".opening_edge_cache.json")
OUT_PNG = os.path.join(BASEDIR, "opening_edge_check.png")
CACHE_VERSION = 2

P11_REF = 0.5   # 1-1 四角 policy 质量参考线
EDGE_REF = 1.0  # 一路边线 policy 质量参考线
SGF_REF = 1.0   # 前十手一路/1-1 对局比例参考线 (%)


def trt_env():
    env = os.environ.copy()
    libs = "/home/xfang/tensorrt/TensorRT-10.16.1.11/lib:/home/xfang/katago/usr/lib:/usr/lib/wsl/lib"
    nv = subprocess.run(["find", "/home/xfang/tensorrt/nvidia-libs/nvidia", "-type", "d", "-name", "lib"],
                        capture_output=True, text=True).stdout.strip().split("\n")
    nv = [p for p in nv if p]
    env["LD_LIBRARY_PATH"] = ":".join(nv) + ":" + libs
    return env


def step_of(path):
    m = re.search(r"-s(\d+)-d", path)
    return int(m.group(1)) if m else 0


def parse_policy_grid(txt):
    """kata-raw-nn 输出块 -> 19x19 policy 网格（NAN=被占点, 当 0）"""
    pidx = txt.find("policy\n")
    if pidx < 0:
        return None
    pidx2 = txt.find("policyPass", pidx)
    seg = txt[pidx:pidx2 if pidx2 > 0 else pidx + 4000]
    rows = []
    for line in seg.splitlines()[1:]:
        vals = re.findall(r"[0-9.eE+-]+|nan|NAN", line)
        if len(vals) == 19 and len(rows) < 19:
            rows.append([0.0 if v.upper() == "NAN" else float(v) for v in vals])
    if len(rows) == 19:
        return np.array(rows)
    return None


def edge_mass(grid):
    """一路边线（第一行/最后一行/第一列/最后一列，共 72 点）policy 质量 (%)"""
    s = 0.0
    for c in range(19):
        s += grid[0][c] + grid[18][c]
        s += grid[c][0] + grid[c][18]
    return float(s / grid.sum() * 100.0)


def corner11_mass(grid):
    """四个 1-1 角点 policy 质量 (%)"""
    return float((grid[0][0] + grid[0][18] + grid[18][0] + grid[18][18]) / grid.sum() * 100.0)


def probe_model(model_path):
    cmds = (
        "boardsize 19\n"
        "komi 6.5\n"
        "kata-raw-nn B 0 0\n"
        "play B Q16\nplay W Q4\nkata-raw-nn B 0 0\n"
        "play B C16\nplay W C4\nkata-raw-nn B 0 0\n"
        "play B D16\nplay W D4\nkata-raw-nn B 0 0\n"
        "quit\n"
    )
    out = subprocess.run(
        [KATAGO_BIN, "gtp", "-model", model_path, "-config", GTP_CFG,
         "-override-config", "rules=japanese"],
        input=cmds, capture_output=True, text=True, env=trt_env(), timeout=300)
    grids = []
    for block in re.split(r"(?m)^= ", out.stdout):
        g = parse_policy_grid(block)
        if g is not None:
            grids.append(g)
    if len(grids) < 4:
        raise RuntimeError(f"policy 网格不足({len(grids)}): {out.stderr[-200:]}")
    keys = ("empty", "p2", "p4", "p6")
    res = {}
    for k, g in zip(keys, grids):
        res[f"edge_{k}"] = edge_mass(g)
        res[f"p11_{k}"] = corner11_mass(g)
    return res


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


def board_last_letter(sz):
    # SGF coordinates do not skip i (unlike GTP): 9x9 ends at i, 19x19 at s.
    return chr(ord("a") + sz - 1)


def move_is_on_board(sz, mv):
    last = board_last_letter(sz)
    return len(mv) == 2 and all("a" <= c <= last for c in mv)


def move_is_edge(sz, mv):
    last = board_last_letter(sz)
    return move_is_on_board(sz, mv) and (mv[0] in ("a", last) or mv[1] in ("a", last))


def move_is_corner11(sz, mv):
    last = board_last_letter(sz)
    return move_is_on_board(sz, mv) and mv in {"aa", "a" + last, last + "a", last + last}


def parse_games(path):
    """-> list of (pb_name, pw_name, sz, moves)"""
    out = []
    txt = open(path, errors="ignore").read()
    for gm in re.finditer(r"\(;FF\[4\]GM\[1\]SZ\[(\d+)\].*?\)", txt, re.S):
        body = gm.group(0)
        sz = int(gm.group(1))
        mpb = re.search(r"PB\[([^\]]+)\]", body)
        mpw = re.search(r"PW\[([^\]]+)\]", body)
        if not mpb or not mpw:
            continue
        # Preserve passes so "first ten moves" does not include turn eleven.
        # Require a move node to avoid matching player names (PB/PW).
        moves = re.findall(r";[BW]\[([a-z]{0,2})\]", body)
        if moves:
            out.append((mpb.group(1), mpw.group(1), sz, moves))
    return out


def sgf_stats():
    """扫描 selfplay + gatekeeper 棋谱。

    返回 {step: {'sp': [games, n11, nedge], 'gk': [games, n11, nedge]}}。
    SGF 统计每次重算；CACHE_VERSION 仅用于未受坐标修复影响的 policy 探针。
    """
    per = {}
    for root in (os.path.join(BASEDIR, "selfplay", "*", "sgfs", "*.sgfs"),
                 os.path.join(BASEDIR, "gatekeepersgf", "*", "*.sgfs")):
        for f in sorted(glob.glob(root)):
            for pb, pw, sz, moves in parse_games(f):
                first = moves[:10]
                n11 = 1 if any(move_is_corner11(sz, m) for m in first) else 0
                ne = 1 if any(move_is_edge(sz, m) for m in first) else 0
                if pb == pw:
                    s = step_of(pb)
                    if s > 0:
                        e = per.setdefault(s, {})
                        e.setdefault("sp", [0, 0, 0])
                        e["sp"][0] += 1; e["sp"][1] += n11; e["sp"][2] += ne
                else:
                    # gatekeeper: 黑白是不同模型, 一局棋分别计入双方模型（不区分颜色）
                    sb, sw = step_of(pb), step_of(pw)
                    for s in (sb, sw):
                        if s > 0:
                            e = per.setdefault(s, {})
                            e.setdefault("gk", [0, 0, 0])
                            e["gk"][0] += 1; e["gk"][1] += n11; e["gk"][2] += ne
    return per


def setup_cjk_font():
    try:
        import matplotlib
        from matplotlib import font_manager
        for cand in ("/mnt/c/Windows/Fonts/NotoSansSC-VF.ttf", "/mnt/c/Windows/Fonts/Deng.ttf",
                     "/mnt/c/Windows/Fonts/msyh.ttc"):
            if os.path.exists(cand):
                font_manager.fontManager.addfont(cand)
                name = font_manager.FontProperties(fname=cand).get_name()
                matplotlib.rcParams["font.family"] = name
                matplotlib.rcParams["axes.unicode_minus"] = False
                return True
    except Exception:
        pass
    return False


def make_chart(prows, sgf, min_step, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_cjk_font()
    fig, axes = plt.subplots(3, 1, figsize=(11, 11.5), sharex=True)

    ax = axes[0]
    for key, label, color, ls in (("edge_empty", "空盘", "#1f77b4", "-"),
                                  ("edge_p2", "2手后", "#ff7f0e", "--"),
                                  ("edge_p4", "4手后", "#2ca02c", "-."),
                                  ("edge_p6", "6手后", "#9467bd", ":")):
        acc = [r for r in prows if r.get("accepted")]
        rej = [r for r in prows if not r.get("accepted")]
        if acc:
            ax.plot([r["step"] / 1e6 for r in acc], [r.get(key) for r in acc], "o-", ms=4,
                   color=color, ls=ls, lw=1.2, label=f"一路边线 policy 质量 {label}（已接受）")
        if rej:
            ax.plot([r["step"] / 1e6 for r in rej], [r.get(key) for r in rej], "o", ms=4,
                   mfc="none", mec=color, lw=0, label=f"一路边线 {label}（被拒）")
    ax.axhline(EDGE_REF, color="gray", ls="--", lw=1, label=f"参考线 {EDGE_REF}%")
    ax.set_ylabel("policy 概率质量 (%)")
    ax.set_title("一路边线检测 · policy 探针（空盘/2手/4手/6手后）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    xs, ys11, yse = [], [], []
    for s in sorted(sgf):
        if s < min_step:
            continue
        e = sgf[s].get("sp")
        if not e or e[0] < 30:
            continue
        xs.append(s / 1e6)
        ys11.append(100.0 * e[1] / e[0])
        yse.append(100.0 * e[2] / e[0])
    ax.plot(xs, yse, "o-", ms=4, color="#d62728", lw=1.2, label="前十手内出现一路点的对局比例")
    ax.plot(xs, ys11, "s--", ms=3, color="#8c564b", lw=1.0, label="其中 1-1 角点")
    ax.axhline(SGF_REF, color="gray", ls="--", lw=1, label=f"参考线 {SGF_REF}%")
    ax.set_ylabel("对局比例 (%)")
    ax.set_title("selfplay SGF 行为统计（前十手，黑白同模型）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    xs, yse = [], []
    for s in sorted(sgf):
        if s < min_step:
            continue
        e = sgf[s].get("gk")
        if not e or e[0] < 20:
            continue
        xs.append(s / 1e6)
        yse.append(100.0 * e[2] / e[0])
    if xs:
        ax.plot(xs, yse, "o-", ms=5, lw=1.2, color="#1f77b4",
               label="gatekeeper 一路点对局比例（黑白合并按模型）")
    ax.axhline(SGF_REF, color="gray", ls="--", lw=1, label=f"参考线 {SGF_REF}%")
    ax.set_ylabel("对局比例 (%)")
    ax.set_title("gatekeeper SGF 行为统计（前十手，每局计入黑白双方模型，按模型 step 连线）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("训练步数 (M samples)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"图表: {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="看全部模型（默认 step>=10M）")
    ap.add_argument("--min-step", type=float, default=10e6)
    ap.add_argument("--model", default=None, help="只测指定模型 .bin.gz")
    ap.add_argument("--min-games", type=int, default=30, help="selfplay SGF 每模型最少对局数")
    ap.add_argument("--no-chart", action="store_true")
    ap.add_argument("--out", default=OUT_PNG)
    args = ap.parse_args()

    min_step = 0 if args.all else int(args.min_step)

    if args.model:
        candidates = [args.model]
    else:
        seen = set()
        uniq = []
        for sub in ("models", "rejectedmodels"):
            for f in sorted(glob.glob(os.path.join(BASEDIR, sub, "*", "model.bin.gz"))):
                d = os.path.dirname(f)
                if d in seen:
                    continue
                seen.add(d)
                uniq.append(f)
        candidates = [f for f in uniq if step_of(f) >= min_step]
        candidates.sort(key=step_of)

    cache = load_cache()
    prows = []
    for i, path in enumerate(candidates):
        sig = None
        try:
            st = os.stat(path)
            sig = [int(st.st_mtime), st.st_size]
        except OSError:
            pass
        entry = cache.get(path)
        if entry and entry.get("sig") == sig and entry.get("v") == CACHE_VERSION:
            entry["accepted"] = "/models/" in path
            prows.append(entry)
            continue
        try:
            raw = probe_model(path)
        except Exception as e:
            print(f"[{i+1}/{len(candidates)}] FAIL {os.path.dirname(path)}: {e}", flush=True)
            continue
        entry = {"sig": sig, "v": CACHE_VERSION, "step": step_of(path),
                 "accepted": "/models/" in path, **raw}
        cache[path] = entry
        prows.append(entry)
        tag = "" if entry["accepted"] else " (rejected)"
        print(f"[{i+1}/{len(candidates)}] s{entry['step']:,}{tag}  edge={raw['edge_empty']:.2f}/"
              f"{raw['edge_p2']:.2f}/{raw['edge_p4']:.2f}/{raw['edge_p6']:.2f}%  "
              f"p11={raw['p11_empty']:.2f}/{raw['p11_p2']:.2f}/{raw['p11_p4']:.2f}/{raw['p11_p6']:.2f}%",
              flush=True)
    save_cache(cache)

    sgf = sgf_stats()
    prows.sort(key=lambda r: r["step"])

    sp_steps = sorted(s for s in sgf if s >= min_step and sgf[s].get("sp") and sgf[s]["sp"][0] >= args.min_games)
    n_acc = sum(1 for r in prows if r.get("accepted"))
    print(f"\n模型探针 {len(prows)} 个 (已接受 {n_acc} + 被拒 {len(prows)-n_acc}) | "
          f"selfplay SGF 统计 {len(sp_steps)} 个 | min_step={min_step/1e6:.0f}M")
    if prows:
        acc_last = [r for r in prows if r.get("accepted")][-1]
        rej_last = [r for r in prows if not r.get("accepted")]
        print(f"最新(已接受) s{acc_last['step']:,}: edge = {acc_last['edge_empty']:.2f}% / "
              f"{acc_last['edge_p2']:.2f}% / {acc_last['edge_p4']:.2f}% / {acc_last['edge_p6']:.2f}%  "
              f"(空盘/2手/4手/6手, 参考线 {EDGE_REF}%)")
        if rej_last:
            r = rej_last[-1]
            print(f"最新(被拒)   s{r['step']:,}: edge = {r['edge_empty']:.2f}% / "
                  f"{r['edge_p2']:.2f}% / {r['edge_p4']:.2f}% / {r['edge_p6']:.2f}%")
        print("近 5 个模型探针趋势 (edge p2/p4/p6, p11 p2/p4/p6):")
        for r in prows[-5:]:
            tag = "" if r.get("accepted") else " (rejected)"
            print(f"  s{r['step']:,}{tag}:  e={r['edge_p2']:.2f}/{r['edge_p4']:.2f}/{r['edge_p6']:.2f}  "
                  f"p11={r['p11_p2']:.2f}/{r['p11_p4']:.2f}/{r['p11_p6']:.2f}")
    for s in sp_steps[-5:]:
        e = sgf[s]["sp"]
        print(f"  selfplay s{s:,}:  {e[0]} 局, 一路 {100.0*e[2]/e[0]:.2f}%, 1-1 {100.0*e[1]/e[0]:.2f}%")
    gk_steps = sorted(s for s in sgf if s >= min_step and sgf[s].get("gk") and sgf[s]["gk"][0] >= 20)
    if gk_steps:
        print(f"gatekeeper 涉及 {len(gk_steps)} 个模型, 近 5 个 (黑白合并):")
        for s in gk_steps[-5:]:
            e = sgf[s]["gk"]
            print(f"  s{s:,}:  {e[0]} 局, 一路 {100.0*e[2]/e[0]:.2f}%, 1-1 {100.0*e[1]/e[0]:.2f}%")

    if not args.no_chart and prows:
        make_chart(prows, sgf, min_step, args.out)


if __name__ == "__main__":
    main()
