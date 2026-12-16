#!/usr/bin/env python3
"""KataGo 训练事件解析：ELO 链推算 + 累计训练小时。

elo_history.sh 调用本脚本（单一数据源）。
逻辑：
  - 基准: random init (NAMEPREFIX) = 0 ELO（NAMEPREFIX 由 synchronous_loop.sh 传入）
  - 每个 gatekeeper 周期计算 candidate vs baseline 的 ΔELO，通过则 baseline 更新
  - Δ = -400 × log10(1/s - 1)，s = gatekeeper 得分率
  - 累计训练小时：sp_start → sp_end → gk_start → gk_end 配对累加

CLI: train_events.py --basedir <dir> [--tracker <md>] [--light]
  --light: 跳过 elo_chart.png 生成
"""

import argparse
import math
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

RE_TS = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\+\d{4}")

# 2026-08-07~08: 曾对 step < 8M 的模型 ΔELO ×0.5（旧 transformer run 早期虚高的经验拟合，
# 历史详见 git 记录）。
# 2026-08-16: 移除 ×0.5 恢复全量刻度——外部校准（elo_calibration.py, 日本规则/19路）显示
# 新 convnet run 无此虚高（s3243392 内部不缩放 ~3900 vs 外部实测 ~4276-4614, 缩放后 1950
# 明显偏低），旧 run 的虚高系 transformer 特有。相关阈值（monitor.sh STALL 的 ΔELO<10）
# 已等效调整为 20。
ELO_SCALE = 1.0
ELO_UNSCALE_UP_TO = 8e6   # 保留字段兼容；ELO_SCALE=1.0 后分段无实际作用


def elo_scale_for_candidate(candidate):
    """按候选模型 step 决定 ΔELO 缩放: 拐点前 ×0.5, 拐点后全量。"""
    m = re.search(r"-s(\d+)-", candidate)
    step = int(m.group(1)) if m else 0
    return ELO_SCALE if step < ELO_UNSCALE_UP_TO else 1.0


def parse_ts(s):
    parts = re.split(r"[- :]", s)
    return datetime(int(parts[0]), int(parts[1]), int(parts[2]),
                    int(parts[3]), int(parts[4]), int(parts[5]))


def scan_elo_records(gkdir):
    """扫描所有 gatekeeper log，按时间顺序推算 ELO 链。

    返回 (records, elo_map)：
      records: [{log, candidate, baseline, won, score, total,
                 elo_diff, baseline_elo, candidate_elo}]
      elo_map: {model_name -> elo}
    """
    gkdir = Path(gkdir)
    records = []
    # ELO 链锚点：random init (NAMEPREFIX) = 0 ELO。
    # 若用其他 NAMEPREFIX 启动，可经环境变量 KATAGO_ELO_ANCHOR 覆盖。
    elo_map = {os.environ.get("KATAGO_ELO_ANCHOR", "random"): 0.0}

    def calc_elo_diff(score, total):
        s = score / total
        if s <= 0 or s >= 1:
            s = (score + 0.5) / (total + 1)
        return -400 * math.log10(1 / s - 1)

    for logpath in sorted(gkdir.glob("log*.log"), key=lambda p: p.name):
        content = logpath.read_text()

        found_iter = list(re.finditer(r"Found new candidate neural net (\S+)", content))
        for i, found_m in enumerate(found_iter):
            seg_end = found_iter[i + 1].start() if i + 1 < len(found_iter) else len(content)
            segment = content[found_m.start():seg_end]

            candidate = found_m.group(1)
            m = re.search(r"Data write loop starting for neural net: (\S+) vs (\S+)", segment)
            if not m:
                continue
            baseline = m.group(1)

            m = re.search(r"Candidate (won|lost) match, score ([\d.]+) to ([\d.]+) in (\d+) games", segment)
            if not m:
                continue
            won = m.group(1) == "won"
            score = float(m.group(2))
            total = int(m.group(4))

            elo_diff = calc_elo_diff(score, total)
            if elo_diff is None:
                continue

            elo_diff = elo_scale_for_candidate(candidate) * elo_diff
            baseline_elo = elo_map.get(baseline, 0.0)
            candidate_elo = baseline_elo + elo_diff

            records.append({
                "log": logpath.name,
                "candidate": candidate,
                "baseline": baseline,
                "won": won,
                "score": score,
                "total": total,
                "elo_diff": elo_diff,
                "baseline_elo": baseline_elo,
                "candidate_elo": candidate_elo,
            })

            if won:
                elo_map[candidate] = candidate_elo

    return records, elo_map


def keep_latest_per_cycle(records):
    """同一 cycle（同一个 gatekeeper 日志）内测了多个模型时，画图取该 cycle 的代表点：
    - 有 PASS：取测试顺序中最后一条 PASS（该 cycle 的最终链顶；同一 cycle 里 step
      更大的 FAIL 不画，避免 PASS 被挤掉；多个 PASS 链式叠加时取最后一个）
    - 无 PASS：取 step 最大的 FAIL（画失败点）
    records 顺序即 gatekeeper 测试顺序（scan_elo_records 按日志出现顺序 append）。
    """
    best_by_log = {}
    for r in records:
        m = re.search(r"-s(\d+)-", r["candidate"])
        step = int(m.group(1)) if m else -1
        log = r["log"]
        if log not in best_by_log:
            best_by_log[log] = (step, r)
            continue
        cur_step, cur = best_by_log[log]
        if r["won"] and not cur["won"]:
            best_by_log[log] = (step, r)  # PASS 优先于 FAIL
        elif r["won"] == cur["won"]:
            if r["won"]:
                best_by_log[log] = (step, r)  # 多个 PASS：取最后一条（最终链顶）
            elif step > cur_step:
                best_by_log[log] = (step, r)  # 都是 FAIL：取 step 最大
    return [v[1] for v in best_by_log.values()]


def compute_hours(basedir, records):
    """累计训练小时（sp/gk 事件配对）。

    返回 (pass_hours, pass_elos, fail_hours, fail_elos, model_sp_hours)：
      pass/fail_*  — 各 gatekeeper 结束时刻的累计小时与 ELO（画 ELO vs 小时用）
      model_sp_hours — {model: 该模型 selfplay 结束时刻的累计小时}（dashboard X 轴用）
    """
    basedir = Path(basedir)
    # 记录 → (log, candidate) → elo 映射（0 胜率被拒无记录，仅计时不画点）
    rec_by_key = {(r["log"], r["candidate"]): r for r in records}

    # 1) selfplay 段
    sp_segs = []  # (sp_start, sp_end, model)
    for sp_log in sorted(basedir.glob("selfplay/log*.log")):
        content = sp_log.read_text()
        m_start = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\+\d{4}: Self Play Engine starting", content)
        m_end = RE_TS.findall(content)
        m_model = re.search(r"Data write loop starting for neural net: (\S+)", content)
        if m_start and m_end:
            sp_segs.append((parse_ts(m_start.group(1)), parse_ts(m_end[-1]),
                            m_model.group(1) if m_model else None))

    # 2) gatekeeper 段：直接扫全部日志（含 0 胜率被拒的周期，它们没有记录但占用训练时间）
    gk_segs = []  # (gk_start, [(result_time, won, candidate)], logname)
    for gk_log in sorted(basedir.glob("gatekeepersgf/log*.log")):
        content = gk_log.read_text()
        m_start = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\+\d{4}: Gatekeeper Engine starting", content)
        if not m_start:
            continue
        results = list(re.finditer(
            r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\+\d{4}: Candidate (won|lost) match, score [\d.]+ to [\d.]+ in \d+ games, (?:accepting|rejecting) candidate (\S+)",
            content))
        if results:
            gk_segs.append((parse_ts(m_start.group(1)),
                            [(parse_ts(m.group(1)), m.group(2) == "won", m.group(3)) for m in results],
                            gk_log.name))

    # 3) 组装周期区间：每个 gk 段配最近的 sp 起点，终点 = 最后一个结果时刻
    intervals = []  # (start, end, sp_end, model, results, logname)
    for (gk_start, results, logname) in gk_segs:
        best = None
        for i, (sp_start, sp_end, model) in enumerate(sp_segs):
            if sp_start <= gk_start:
                best = i
            else:
                break
        if best is None:
            continue
        sp_start, sp_end, model = sp_segs[best]
        intervals.append((sp_start, results[-1][0], sp_end, model, results, logname))
    used_sp = {iv[0] for iv in intervals}
    for (sp_start, sp_end, model) in sp_segs:
        if sp_start not in used_sp:
            intervals.append((sp_start, sp_end, sp_end, model, [], None))
    intervals.sort(key=lambda iv: iv[0])

    # 4) 合并重叠区间（同一周期多次 gatekeeper 等场景），避免重复计时
    merged = []  # (start, end)
    for (s, e, _, _, _, _) in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # 锚点：第一个 selfplay 段起点（含 random 初始阶段）作为累计小时零点。
    # random 阶段可能有多个 selfplay 会话，取最早的起点，使全部训练时间计入横坐标。
    anchor = intervals[0][0] if intervals else datetime.now()

    def hours_before(t):
        """t 时刻之前的累计训练小时（锚点起，按合并后的活跃区间）。"""
        if t < anchor:
            return 0.0
        h = 0.0
        for s, e in merged:
            cs = max(s, anchor)
            if e <= t:
                if e > cs:
                    h += (e - cs).total_seconds() / 3600.0
            elif cs < t:
                h += (t - cs).total_seconds() / 3600.0
            else:
                break
        return h

    pass_hours, pass_elos, pass_cands = [], [], []
    fail_hours, fail_elos, fail_cands = [], [], []
    model_sp_hours = {}
    for (sp_start, span_end, sp_end, model, results, logname) in intervals:
        if model:
            model_sp_hours[model] = hours_before(sp_end)
        for (rt, won, cand) in results:
            elo = None
            if logname:
                rec = rec_by_key.get((logname, cand))
                if rec:
                    elo = rec["candidate_elo"]
            if elo is None:
                continue  # 0 胜率/无法估计评分：只计时，不画点
            h = hours_before(rt)
            if won:
                pass_hours.append(h)
                pass_elos.append(elo)
                pass_cands.append(cand)
            else:
                fail_hours.append(h)
                fail_elos.append(elo)
                fail_cands.append(cand)

    return pass_hours, pass_elos, pass_cands, fail_hours, fail_elos, fail_cands, model_sp_hours


def elo_error_sigma(score, total, nsig=2):
    """nσ ELO 误差，delta method：
    ELO = 400·log10(p/(1-p))，dELO/dp = 400/(ln10·p(1-p))
    nσ = n·|dELO/dp|·SE = n·400/ln10 / sqrt(n·p(1-p))
    随 ELO_SCALE 线性缩放：σ' = ELO_SCALE · σ。
    全胜/全败时 ELO 无界，返回 None。"""
    if score <= 0 or score >= total:
        return None
    s = score / total
    return ELO_SCALE * nsig * 400 / math.log(10) / math.sqrt(total * s * (1 - s))


def build_markdown(records, hours_by_candidate=None):
    lines = []
    lines.append("# KataGo 训练 ELO 追踪")
    lines.append("")
    lines.append("![ELO Chart](elo_chart.png)")
    lines.append("")
    anchor = os.environ.get("KATAGO_ELO_ANCHOR", "random")
    lines.append(f"基准：random init ({anchor}) = 0 ELO，逐轮 gatekeeper 对战后链式推算。")
    lines.append("ELO 差值公式：Δ = -400 × log₁₀(1/s - 1)，s = gatekeeper 得分率（2026-08-16 起全量刻度，不再 ×0.5 缩放）。")
    lines.append("±2σ 列：该轮测试得分率对应的 ELO 误差（delta method；200 局 50% 时 2σ≈±49 ELO，≈95% 置信）。")
    lines.append("累计±2σ：链式误差累积 √(Σσᵢ²)（仅 PASS 计入，FAIL 不推进链），代表链顶 ELO 的随机不确定性。")
    lines.append("训练小时：自第一个 selfplay（random 初始数据）起的累计训练时长。")
    lines.append("")
    lines.append("| 日期 | 模型 | vs Baseline | 结果 | 得分 | ΔELO | ±2σ | 推算 ELO | 累计±2σ | 训练小时 |")
    lines.append("|------|------|------------|------|------|------|------|---------|---------|----------|")

    lines.insert(2, "全胜/全败仅为显示有限 Elo，使用 (得分 + 0.5)/(局数 + 1)；门测按原始得分，链式 Elo 只看趋势。")
    cum_map = cumulative_sigma_map(records)
    for r in reversed(records):  # 新结果在最上面
        date_str = r["log"][3:21]
        date_fmt = f'{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} {date_str[9:11]}:{date_str[11:13]}'
        status = "PASS" if r["won"] else "FAIL"
        slope = elo_scale_for_candidate(r["candidate"])
        elo_str = f'{r["candidate_elo"]:.1f}'
        err2 = elo_error_sigma(r["score"], r["total"], 2)
        err2 = err2 * slope if err2 is not None else None
        err2_str = f'±{err2:.0f}' if err2 is not None else '—'
        cum_val = cum_map.get(r["candidate"])
        cum_str = f'±{cum_val * slope:.0f}' if cum_val else '—'
        hours_str = f'{hours_by_candidate.get(r["candidate"], 0):.1f}' if hours_by_candidate else '—'
        lines.append(
            f"| {date_fmt} | {r['candidate']} | {r['baseline']} ({r['baseline_elo']:.0f}) | {status} | {r['score']:g} / {r['total']} | {r['elo_diff']:+.1f} | {err2_str} | **{elo_str}** | {cum_str} | {hours_str} |"
        )
    return "\n".join(lines) + "\n"


def family_of(candidate):
    """从候选模型名提取架构族（如 b3c48h1nbttflrs / b5c64h2nbttflrs / b5c96h2nbttflrs）。"""
    return candidate.split("_run-")[0]


def cumulative_sigma_map(records):
    """按时间序累积链式 2σ 误差（仅 PASS 计入），返回 {candidate: cum_2σ}。
    与 build_markdown 的 累计±2σ 列逻辑一致。"""
    cum_map = {}
    cum_sq = 0.0
    for r in records:
        err2 = elo_error_sigma(r["score"], r["total"], 2)
        if r["won"] and err2 is not None:
            cum_sq += (err2 * elo_scale_for_candidate(r["candidate"])) ** 2
        if cum_sq > 0:
            cum_map[r["candidate"]] = math.sqrt(cum_sq)
    return cum_map


def draw_seg(ax, seg, color, cum_map, label=None, lw=2, ms=7):
    """画一段 PASS 连线 + 累计 1σ 误差带。seg: [(x, e, candidate)]"""
    xs = [p[0] for p in seg]
    es = [p[1] for p in seg]
    ax.plot(xs, es, "-o", color=color, linewidth=lw, markersize=ms, zorder=4, label=label)
    if cum_map:
        valid = [(h, e, cum_map.get(c)) for h, e, c in seg]
        valid = [(h, e, err) for h, e, err in valid if err is not None]
        if len(valid) >= 2:
            xs = [p[0] for p in valid] + [p[0] for p in reversed(valid)]
            ys = [p[1] - p[2] for p in valid] + [p[1] + p[2] for p in reversed(valid)]
            ax.fill(xs, ys, color=color, alpha=0.12, linewidth=0, zorder=2)


def step_of(candidate):
    """从模型名提取 step（M samples）。"""
    m = re.search(r"-s(\d+)-", candidate)
    return int(m.group(1)) / 1e6 if m else None


def data_of(candidate):
    """从模型名提取 data rows（M）。注意 -d 编号在名字末尾、后无连字符。"""
    m = re.search(r"-d(\d+)$", candidate)
    return int(m.group(1)) / 1e6 if m else None


def keep_highest_elo_per_x(points):
    """相同横坐标只保留 ELO 最高的点，并按横坐标排序。"""
    best = {}
    for point in points:
        x, elo = point[:2]
        if x not in best or elo > best[x][1]:
            best[x] = point
    return [best[x] for x in sorted(best)]


def load_official_chains(basedir, kind="s"):
    """官方 kata1 小网络参考链。kind="s" 取训练步数，"d" 取数据行数。"""
    chains = []
    for architecture in ("b6c96", "b10c128"):
        path = os.path.join(basedir, "..", "external_models", architecture, "models_elo.json")
        if not os.path.exists(path):
            continue
        try:
            import json
            with open(path) as f:
                data = json.load(f)
            pts = []
            for model in data.get("models", []):
                match = (re.search(r"-s(\d+)-", model["name"]) if kind == "s"
                         else re.search(r"-d(\d+)$", model["name"]))
                if match:
                    pts.append((int(match.group(1)) / 1e6, model["elo"]))
            if pts:
                chains.append((architecture, keep_highest_elo_per_x(pts)))
        except Exception as e:
            print(f"读取官方 {architecture} 参考线失败(忽略): {e}")
    return chains


def setup_cjk_font():
    """为图表加载可用的中文字体，找不到则保持默认。"""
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


def make_elo_chart(basedir, records, chart_file, cum_map=None, x_mode="data"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_cjk_font()

    pass_hours, pass_elos, pass_cands, fail_hours, fail_elos, fail_cands, _ = compute_hours(basedir, records)

    # X 轴模式: data(默认, log) / step(log) / hours(线性, 旧行为)。
    # PASS/FAIL 点同样按所选轴定位；rejected cycle 不推进链，PASS 连线跨过它们。
    if x_mode == "hours":
        pass_pts = [(h, e, c) for h, e, c in zip(pass_hours, pass_elos, pass_cands)]
        fail_pts = [(h, e) for h, e in zip(fail_hours, fail_elos)]
        xlabel = "Cumulative Training Hours"
        title_key = "by Hours"
        logx = False
        official_chains = []
    else:
        kind = "d" if x_mode == "data" else "s"
        pass_pts = [(step_of(c) if kind == "s" else data_of(c), e, c) for e, c in zip(pass_elos, pass_cands)]
        pass_pts = [p for p in pass_pts if p[0]]
        # step/data 模式不画 rejected 点：FAIL 密集贴着 PASS 线，徒增视觉噪声
        fail_pts = []
        xlabel = "训练步数 step (M, log 刻度)" if kind == "s" else "训练数据量 data rows (M, log 刻度)"
        title_key = "by Step" if kind == "s" else "by Data Rows"
        logx = True
        official_chains = load_official_chains(basedir, kind)

    fig, ax = plt.subplots(figsize=(14, 6))

    if fail_pts:
        ax.scatter([p[0] for p in fail_pts], [p[1] for p in fail_pts], c="red", marker="x",
                   s=50, zorder=5, label="FAIL (rejected)")

    # 按架构族分组，每族一种颜色；族内全部 PASS 点连成一条线。
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:purple",
               "tab:cyan", "tab:brown", "tab:pink", "tab:olive", "tab:gray"]
    families = {}
    for x, e, c in pass_pts:
        families.setdefault(family_of(c), []).append((x, e, c))
    for i, (fam, pts) in enumerate(families.items()):
        pts = keep_highest_elo_per_x(pts)
        color = palette[i % len(palette)]
        simple = x_mode != "hours"  # step/data 模式仿官方 b6c96 线: 小点细线 + 稀疏标注
        draw_seg(ax, pts, color, cum_map, label=f"PASS {fam}", lw=1.6 if simple else 2, ms=3.5 if simple else 7)
        if simple:
            last_lx = None
            for j, (x, e, _) in enumerate(pts):
                lx = math.log10(x)
                if j == 0 or j == len(pts) - 1 or lx - last_lx >= 0.15:
                    ax.annotate(f"{e:.0f}", (x, e), textcoords="offset points", xytext=(0, 8),
                                fontsize=7, ha="center", color=color)
                    last_lx = lx
        else:
            for (x, e, _) in pts:
                ax.annotate(f"{e:.0f}", (x, e), textcoords="offset points", xytext=(0, 8),
                            fontsize=7, ha="center", color=color)

    official_colors = {"b6c96": "#1f77b4", "b10c128": "#d62728"}
    for architecture, official in official_chains:
        ax.plot([p[0] for p in official], [p[1] for p in official], "-o",
                color=official_colors.get(architecture), markersize=2.5,
                linewidth=1.4, alpha=0.8, zorder=1,
                label=f"官方 kata1-{architecture} 链 ({len(official)} 模型, 参考线)")

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("ELO", fontsize=12)
    ax.set_title(f"KataGo-xf ELO Progress {title_key} (±2σ band = cumulative chain error)", fontsize=14)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(chart_file, dpi=120)
    plt.close()
    print(f"Chart saved: {chart_file}")


def main():
    parser = argparse.ArgumentParser(description="KataGo ELO 链 + 训练小时推算")
    parser.add_argument("--basedir", default=os.environ.get("KATAGO_BASEDIR", os.getcwd()))
    parser.add_argument("--tracker", default=None, help="ELO_TRACKER.md 输出路径")
    parser.add_argument("--light", action="store_true", help="跳过 elo_chart.png 生成")
    parser.add_argument("--x-mode", choices=["step", "hours", "data"], default="data",
                        help="elo_chart 横轴模式: data=数据行数(默认, log 刻度) / step=训练步数(log 刻度) / hours=累计训练小时(线性)")
    args = parser.parse_args()

    basedir = Path(args.basedir)
    gkdir = basedir / "gatekeepersgf"

    print("Scanning gatekeeper logs...")
    records_all, _ = scan_elo_records(gkdir)
    if not records_all:
        print("No gatekeeper logs found")
        sys.exit(1)

    # 画图用：同一 cycle 多个模型只取 step 最大的；表格保留全部
    records_chart = keep_latest_per_cycle(records_all)
    cum_map = cumulative_sigma_map(records_all)

    # 累计训练小时: {candidate -> hours}（pass/fail 均含）
    hours_by_candidate = {}
    pass_h, pass_e, pass_c, fail_h, fail_e, fail_c, _ = compute_hours(basedir, records_all)
    for h, c in zip(pass_h, pass_c):
        hours_by_candidate[c] = h
    for h, c in zip(fail_h, fail_c):
        hours_by_candidate[c] = h

    if not args.light:
        make_elo_chart(basedir, records_chart, basedir / "elo_chart.png", cum_map, x_mode=args.x_mode)

    if args.tracker:
        Path(args.tracker).write_text(build_markdown(records_all, hours_by_candidate))
        print(f"Written: {args.tracker}")

    print(f"Found {len(records_all)} gatekeeper matches ({len(records_chart)} for chart)")
    show = records_all[-10:] if len(records_all) > 10 else records_all
    if len(records_all) > 10:
        print(f"(showing last {len(show)})")
    for r in show:
        print(f"  {r['candidate'][:40]:40s}  {'PASS' if r['won'] else 'FAIL'}  ELO={r['candidate_elo']:.1f}  ({r['elo_diff']:+.1f} vs {r['baseline']})")


if __name__ == "__main__":
    main()
