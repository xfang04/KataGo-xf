#!/usr/bin/env python3
"""
ELO 校准: 我方当前最强模型 vs 官方 b6c96+b10c128 混合模型链, 估算我方 ELO。

策略(单阶段, 24 局/轮):
  - 每轮 24 局(默认), 不再有 200 局终测
  - 判据: 找第一个(从弱到强)我方"2σ 确认能赢"的模型边界:
    需观察胜场 >= k*, 使得 Wilson 区间(2σ)下界 > 50% (真实胜率 >50% 的可信下界)
    24 局下 k* = 17 (观察胜率 70.8%); 观察 60% 只能确认 >43%, 不够
  - 缺省协议: 日本规则(ko=SIMPLE, TERRITORY, tax=SEKI, 禁自杀, 固定贴目 6.5) + 固定 19 路
    (与第三方工具测试协议一致; 2026-08-10 实测: komiAuto+规则随机的旧协议会虚高 ~500-700 ELO)
  - 可选 --rules gatekeeper 复刻 gatekeeper 的 komiAuto + 9-19 混合随机规则
  - 二分搜索最高的确认能赢模型; 官方链单调, 我方胜率随 ELO 单调下降(统计意义)
  - **起始下界**: 缺省自动读 training/ELO_CALIBRATION.md 历史最高"确认 ELO"作为二分下界
    (跳过已知能赢的低段, 省 ~5-6 个 probe); 可用 --start-elo 覆盖; 若新模型连历史下界都赢不了
    会自动回退搜索链下端
  - 官方模型缺省日本规则+固定贴目 6.5+19 路; 旧 gatekeeper 协议(9-19 混合+komiAuto)用 --rules gatekeeper

用法(AGENTS.md 红线: 必须 tmux 里跑):
  tmux new-session -d -s elo_cal bash -c 'cd <repo> && python3 python/selfplay/elo_calibration.py 2>&1 | tee /tmp/opencode/elo_cal.log'

参数:
  --our-model PATH      我方模型(缺省: training/models/ 里 step 最新的已接受模型; 不在 modelstobetested 里找)
  --model-index-json P  官方模型清单；可重复指定(缺省同时加载 b6c96 和 b10c128)
  --games N             每轮局数(缺省 24)
  --z FLOAT             置信倍率(缺省 2.0, 即 2σ / 95% 单侧)
  --game-threads N      match 并行局数(缺省 24 = 一轮 24 局一局一线程)
  --max-visits N        搜索限制(缺省 200, 与 gatekeeper1.cfg 一致)
  --boards 19|mixed     棋盘协议(缺省 mixed)
  --katago PATH         katago 二进制(缺省 $KATAGO_TRT_BIN 或 TRT 路径)
  --outdir DIR          输出目录(缺省 /tmp/opencode/elo_cal_<时间戳>)
  --dry-run             只打印计划不跑
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

GITROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_DIR = os.path.join(GITROOT, "training")
TEMPLATE = os.path.join(GITROOT, "cpp/configs/match_gatekeeper.cfg")
JSON_DEFAULTS = [
    os.path.join(GITROOT, "external_models/b6c96/models_elo.json"),
    os.path.join(GITROOT, "external_models/b10c128/models_elo.json"),
]
KATAGO_DEFAULT = os.environ.get("KATAGO_TRT_BIN", "/home/xfang/katago/usr/bin/katago")


def trt_libpath():
    libs = glob.glob("/home/xfang/tensorrt/nvidia-libs/nvidia/*/lib")
    base = "/home/xfang/tensorrt/TensorRT-10.16.1.11/lib:/home/xfang/katago/usr/lib:/usr/lib/wsl/lib"
    return ":".join(libs + [base])


def step_of(path):
    m = re.search(r"s(\d+)", path)
    return int(m.group(1)) if m else -1


def previous_confirmed_elo():
    """读 ELO_CALIBRATION.md, 返回历史最高"确认能赢"的官方 ELO (找不到返回 None)。"""
    path = os.path.join(TRAIN_DIR, "ELO_CALIBRATION.md")
    if not os.path.isfile(path):
        return None
    best = None
    for line in open(path, errors="ignore"):
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 6 or not re.match(r"^\d{4}-\d{2}-\d{2}$", cols[1]):
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", cols[3])
        if m:
            v = float(m.group(1))
            if best is None or v > best:
                best = v
    return best


def newest_accepted_model():
    best, best_step = None, -1
    for f in glob.glob(os.path.join(TRAIN_DIR, "models/*/model.bin.gz")):
        s = step_of(f)
        if s > best_step:
            best_step, best = s, f
    return best


def load_model_indexes(paths):
    """合并多个官方模型索引，并把每个权重路径解析到其所属 JSON 目录。"""
    models = []
    seen = set()
    for index_path in paths:
        with open(index_path) as f:
            data = json.load(f)
        for raw in data.get("models", []):
            model = dict(raw)
            name = model["name"]
            if name in seen:
                continue
            seen.add(name)
            model["_file_path"] = os.path.join(os.path.dirname(index_path), model["file"])
            model["_index_path"] = index_path
            models.append(model)
    return sorted(models, key=lambda m: m["elo"])


def botname_of(path):
    b = os.path.basename(path)
    if b in ("model.bin.gz", "model.txt.gz", "model.bin", "model.txt"):
        b = os.path.basename(os.path.dirname(path))
    return re.sub(r"\.(bin|txt)\.gz$", "", b)


def wilson_lower(n, k, z):
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return center - half


def minimal_confirmed_wins(n, z, target=0.5):
    for k in range(1, n + 1):
        if wilson_lower(n, k, z) > target:
            return k
    return n + 1


def mle_elo(probes, z=2.0):
    """综合多个 probe 的 MLE ELO 估计 (Bradley-Terry/logistic 模型)。

    probes: [(对手ELO, 胜场, 局数)]。每 probe 视为二项分布, 胜率 p_i = 1/(1+10^((e_i-mu)/400)),
    最大化对数似然 Σ [w_i ln p_i + (g_i-w_i) ln(1-p_i)], 一维二分求根;
    置信区间用 Fisher 信息量 (正态近似): CI = mu ± z/sqrt(I)。
    全胜/全败的对局不提供强度分辨率, 直接忽略; 若过滤后无可用 probe 返回 (None, None)。
    """
    probes = [p for p in probes if 0 < p[1] < p[2]]
    tot_w = sum(w for _, w, _ in probes)
    tot_g = sum(g for _, _, g in probes)
    if not probes or tot_w == 0 or tot_w == tot_g:
        return None, None
    ln10 = math.log(10.0)

    def f(mu):
        s = 0.0
        for e, _, g in probes:
            x = (e - mu) / 400.0
            p = 0.0 if x > 30 else (1.0 if x < -30 else 1.0 / (1.0 + 10.0 ** x))
            s += g * p
        return s - tot_w

    lo, hi = -10000.0, 10000.0
    while f(lo) >= 0:
        lo -= 1000
    while f(hi) <= 0:
        hi += 1000
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    mu = (lo + hi) / 2
    I = (ln10 / 400.0) ** 2 * sum(
        g * p * (1 - p)
        for e, _, g in probes
        for x in [(e - mu) / 400.0]
        for p in [0.0 if x > 30 else (1.0 if x < -30 else 1.0 / (1.0 + 10.0 ** x))])
    ci = z / math.sqrt(I) if I > 0 else float("inf")
    return mu, ci


def render_config(our_name, our_file, off_name, off_file, num_games, threads, visits, boards, rules):
    txt = open(TEMPLATE).read()
    txt = txt.replace("MODEL_A_NAME", our_name).replace("MODEL_A_FILE", our_file)
    txt = txt.replace("MODEL_B_NAME", off_name).replace("MODEL_B_FILE", off_file)
    txt = re.sub(r"^numGamesTotal = .*$", "numGamesTotal = %d" % num_games, txt, flags=re.M)
    txt = re.sub(r"^numGameThreads = .*$", "numGameThreads = %d" % threads, txt, flags=re.M)
    txt = re.sub(r"^maxVisits = .*$", "maxVisits = %d" % visits, txt, flags=re.M)
    if rules == "japanese":
        txt = re.sub(r"^koRules = .*$", "koRules = SIMPLE", txt, flags=re.M)
        txt = re.sub(r"^scoringRules = .*$", "scoringRules = TERRITORY", txt, flags=re.M)
        txt = re.sub(r"^taxRules = .*$", "taxRules = SEKI", txt, flags=re.M)
        txt = re.sub(r"^multiStoneSuicideLegals = .*$", "multiStoneSuicideLegals = false", txt, flags=re.M)
        txt = re.sub(r"^hasButtons = .*$", "hasButtons = false", txt, flags=re.M)
        txt = re.sub(r"^komiAuto = .*$", "komiAuto = False\nkomiMean = 6.5", txt, flags=re.M)
        txt = re.sub(r"^bSizes = .*$", "bSizes = 19", txt, flags=re.M)
        txt = re.sub(r"^bSizeRelProbs = .*$", "bSizeRelProbs = 1", txt, flags=re.M)
        txt = re.sub(r"^allowRectangleProb = .*$", "allowRectangleProb = 0.0", txt, flags=re.M)
    elif boards == "19":
        txt = re.sub(r"^bSizes = .*$", "bSizes = 19", txt, flags=re.M)
        txt = re.sub(r"^bSizeRelProbs = .*$", "bSizeRelProbs = 1", txt, flags=re.M)
        txt = re.sub(r"^allowRectangleProb = .*$", "allowRectangleProb = 0.0", txt, flags=re.M)
    return txt


def parse_sgfs(sgf_dir, our_name):
    wins = games = 0
    pat = re.compile(r"PB\[([^\]]*)\].*?PW\[([^\]]*)\].*?RE\[([^\]]*)\]")
    for fn in glob.glob(os.path.join(sgf_dir, "*.sgfs")):
        with open(fn, errors="replace") as f:
            for line in f:
                for m in pat.finditer(line):
                    pb, pw, res = m.groups()
                    if not res or res[0] not in "BW":
                        continue
                    if our_name not in (pb, pw):
                        continue
                    games += 1
                    if (res[0] == "B") == (our_name == pb):
                        wins += 1
    return wins, games


class Calibrator:
    def __init__(self, args):
        self.args = args
        self.our_file = args.our_model or newest_accepted_model()
        if not self.our_file or not os.path.isfile(self.our_file):
            sys.exit("Error: our model not found: %s" % self.our_file)
        self.our_name = botname_of(self.our_file)
        self.our_step = step_of(self.our_file)
        self.index_paths = args.model_index_json or JSON_DEFAULTS
        self.models = load_model_indexes(self.index_paths)
        if not self.models:
            sys.exit("Error: empty model indexes: %s" % ", ".join(self.index_paths))
        self.k_thresh = minimal_confirmed_wins(args.games, args.z)
        if self.k_thresh > args.games:
            sys.exit("Error: %d 局下连全胜都无法 2σ 确认 >50%% (需要 Wilson 下界>50%%)" % args.games)
        self.thresh = self.k_thresh / args.games
        self.log_lines = []
        self.results = {}
        self.outdir = args.outdir
        os.makedirs(self.outdir, exist_ok=True)
        self.extracted = os.path.join(self.outdir, "our_model.bin.gz")
        if not os.path.abspath(self.extracted) == os.path.abspath(self.our_file):
            shutil.copy2(self.our_file, self.extracted)
            self.our_file = self.extracted
        self.katago = args.katago
        self.env = os.environ.copy()
        self.env["LD_LIBRARY_PATH"] = trt_libpath() + ":" + self.env.get("LD_LIBRARY_PATH", "")
        self.visits = args.max_visits if args.max_visits is not None else 200
        self.threads = args.game_threads if args.game_threads is not None else 24

    def log(self, s):
        line = "%s: %s" % (datetime.now().strftime("%H:%M:%S"), s)
        print(line, flush=True)
        self.log_lines.append(line)

    def probe(self, idx, tag):
        m = self.models[idx]
        name, elo = m["name"], m["elo"]
        n = self.args.games
        self.log("[%s] idx=%d ELO=%.0f games=%d vs %s" % (tag, idx, elo, n, name))
        cfg = os.path.join(self.outdir, "cfg_%s_%03d.cfg" % (tag, idx))
        sgf_dir = os.path.join(self.outdir, "sgfs_%s_%03d" % (tag, idx))
        log_path = os.path.join(self.outdir, "log_%s_%03d.txt" % (tag, idx))
        open(cfg, "w").write(render_config(
            self.our_name, self.our_file, name,
            m["_file_path"],
            n, self.threads, self.visits, self.args.boards, self.args.rules))
        cmd = [self.katago, "match", "-config", cfg, "-log-file", log_path, "-sgf-output-dir", sgf_dir]
        t0 = time.time()
        for attempt in (1, 2):
            try:
                subprocess.run(cmd, env=self.env, timeout=3600,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                self.log("  match attempt %d failed: %s" % (attempt, e))
                if attempt == 2:
                    sys.exit("Error: match failed twice vs %s, stopping (log: %s)" % (name, log_path))
        wins, games = parse_sgfs(sgf_dir, self.our_name)
        wr = wins / games if games else float("nan")
        dt = time.time() - t0
        mark = "确认能赢" if wins >= self.k_thresh else "无法确认"
        self.log("  -> won %d/%d (%.1f%%) in %.1f min [%s, 2σ下界>50%%需>=%d胜]" %
                 (wins, games, 100 * wr, dt / 60, mark, self.k_thresh))
        self.results[idx] = {"idx": idx, "name": name, "elo": elo, "wins": wins, "games": games,
                             "wr": wr, "tag": tag}
        return wins, games, wr

    def run(self):
        a = self.args
        self.log("=" * 70)
        self.log("ELO 校准开始  our=%s (step s%d)" % (self.our_name, self.our_step))
        self.log("official chain: %s models, ELO %.0f - %.0f" %
                 (len(self.models), self.models[0]["elo"], self.models[-1]["elo"]))
        self.log("official indexes: %s" % ", ".join(self.index_paths))
        boards_eff = "19" if a.rules == "japanese" else a.boards
        self.log("protocol: rules=%s boards=%s visits=%d threads=%d games/轮=%d" %
                 (a.rules, boards_eff, self.visits, self.threads, a.games))
        if a.rules == "japanese":
            self.log("  日本规则: ko=SIMPLE, TERRITORY计地, tax=SEKI, 禁自杀, 固定贴目 6.5, 19 路")
        self.log("判据: 2σ(%s) Wilson 下界>50%%, 需观察 >= %d/%d 胜 (%.1f%%)" %
                 (a.z, self.k_thresh, a.games, 100 * self.thresh))
        if a.dry_run:
            self.log("DRY RUN: 只打印计划, 不实际运行。")
        start_elo = a.start_elo
        if start_elo is None:
            start_elo = previous_confirmed_elo()
        lo, hi = 0, len(self.models) - 1
        if start_elo is not None:
            eligible = [i for i, m in enumerate(self.models) if m["elo"] <= start_elo]
            idx = max(eligible) if eligible else 0
            lo = max(0, idx - 2)
            self.log("起始下界: 历史确认最高 ELO %.0f -> idx %d, 回退2个模型 -> idx %d (%s), 二分范围 [%d, %d]" %
                     (start_elo, idx, lo, self.models[lo]["name"], lo, hi))
        if a.dry_run:
            return

        def search(lo, hi):
            best = -1
            while lo <= hi:
                mid = (lo + hi) // 2
                wins, _, _ = self.probe(mid, "p")
                if wins >= self.k_thresh:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best

        if lo > 0:
            # 第一探: 历史下界本身 (上轮确认的链顶), 然后按正常二分继续
            wins, _, _ = self.probe(lo, "p")
            if wins >= self.k_thresh:
                self.log("历史下界仍成立, 从 idx %d 继续向上二分" % lo)
                best = lo
                b2 = search(lo + 1, hi)
                if b2 > best:
                    best = b2
            else:
                self.log("!! 历史下界 (ELO %.0f) 不再成立, 向下搜索链下端 [0, %d)" %
                         (self.models[lo]["elo"], lo))
                best = search(0, lo - 1)
        else:
            best = search(lo, hi)
        self.finish(best)

    def finish(self, best):
        a = self.args
        if best < 0:
            self.log("!! 我方对最弱官方模型(ELO %.0f)都未达 %d/%d 胜, 确认实力低于链路下端" %
                     (self.models[0]["elo"], self.k_thresh, a.games))
            lower, upper, m = None, self.models[0]["elo"], self.models[0]
        elif best >= len(self.models) - 1:
            self.log("!! 我方对最强官方模型(ELO %.0f)都达 %d/%d 胜, 确认实力高于链路上端" %
                     (self.models[-1]["elo"], self.k_thresh, a.games))
            lower, upper, m = self.models[-1]["elo"], None, self.models[-1]
        else:
            m = self.models[best]
            upper_m = self.models[best + 1]
            lower, upper = m["elo"], upper_m["elo"]
        r = self.results.get(best, {})
        wins, games, wr = r.get("wins", 0), r.get("games", 0), r.get("wr", 0.0)
        if best >= 0:
            lb = wilson_lower(games, wins, a.z) if games else 0.0
            wr_c = max(0.01, min(0.99, wr))
            diff = 400 * math.log10(wr_c / (1 - wr_c))
            est = m["elo"] + diff
        else:
            lb = diff = est = None
        self.log("=" * 70)
        self.log("ELO 校准结果")
        self.log("  我方模型: %s (step s%d)" % (self.our_name, self.our_step))
        self.log("  判据: %d/%d 胜 = %.1f%% (2σ Wilson 下界 >50%%)" % (self.k_thresh, a.games, 100 * self.thresh))
        probes = [r for r in self.results.values() if r["games"] > 0]
        mu, ci = mle_elo([(r["elo"], r["wins"], r["games"]) for r in probes], a.z) if probes else (None, None)
        if mu is not None:
            self.log("  综合估计 (全部 %d 个 probe 的 MLE, 正态近似): ELO ~%.0f ± %.0f (2σ)" %
                     (len(probes), mu, ci))
        if best >= 0:
            self.log("  确认能胜的最强官方模型: %s (ELO %.0f ± %.1f)" % (m["name"], m["elo"], m["uncertainty"]))
            self.log("  观察结果: %d/%d = %.1f%%  2σ 下界: %.1f%%" % (wins, games, 100 * wr, 100 * lb))
            self.log("  胜率点估计 ELO: ~%.0f (ELO %.0f %+d)" % (est, m["elo"], diff))
            self.log("  保守区间: [%.0f, %s]" %
                     (lower, ("%.0f" % upper) if upper else ">链顶(%.0f+)" % self.models[-1]["elo"]))
        result = {
            "our_model": self.our_name,
            "our_file": self.our_file,
            "model_indexes": self.index_paths,
            "protocol": {"boards": a.boards, "rules": a.rules,
                         "max_visits": self.visits, "game_threads": self.threads,
                         "games_per_round": a.games, "z": a.z},
            "criterion": {"confirmed_wins_needed": self.k_thresh, "confirmed_wr": self.thresh},
            "probes": sorted(self.results.values(), key=lambda r: r["idx"]),
            "confirmed_best": {"name": m["name"], "elo": m["elo"], "uncertainty": m["uncertainty"],
                               "wins": wins, "games": games, "wr": wr} if best >= 0 else None,
            "elo_estimate_point": est,
            "elo_estimate_combined": {"elo": mu, "ci95_half": ci} if mu is not None else None,
            "bracket": {"lower": lower, "upper": upper},
            "log": self.log_lines,
        }
        out = os.path.join(self.outdir, "result.json")
        json.dump(result, open(out, "w"), indent=2, ensure_ascii=False)
        self.log("  结果已写入: %s" % out)
        if not self.args.no_update_md:
            self.update_calibration_md(m, wins, games, lb, est, lower, upper, best, mu)

    def update_calibration_md(self, m, wins, games, lb, est, lower, upper, best, mu):
        path = os.path.join(TRAIN_DIR, "ELO_CALIBRATION.md")
        if not os.path.isfile(path):
            self.log("  Note: %s 不存在, 跳过自动记录" % path)
            return
        step = self.our_step
        model_id = "s%d (%.1fM step)" % (step, step / 1e6)
        if best < 0:
            strongest = "无（低于链底 ELO %.0f）" % self.models[0]["elo"]
        elif best >= len(self.models) - 1:
            strongest = "链顶外（>%.0f）" % self.models[-1]["elo"]
        else:
            strongest = "%.0f (%d/%d, 2σ下界%.0f%%)" % (m["elo"], wins, games, 100 * lb)
        est_use = mu if mu is not None else est
        est_s = "~%.0f" % est_use if est_use is not None else "-"
        lo_s = "<链底" if lower is None else "%.0f" % lower
        hi_s = ">链顶" if upper is None else "%.0f" % upper
        new_row = "| %s | %s | %s | %s | [%s, %s] |" % (
            datetime.now().strftime("%Y-%m-%d"), model_id, strongest, est_s, lo_s, hi_s)
        lines = open(path).read().splitlines()
        replaced = False
        for i, line in enumerate(lines):
            if line.startswith("|") and re.search(r"\bs%d\b" % step, line):
                lines[i] = new_row
                replaced = True
                break
        if not replaced:
            last = 0
            for i, line in enumerate(lines):
                if re.match(r"^\|\s*\d{4}-\d{2}-\d{2}\s*\|", line):
                    last = i
            lines.insert(last + 1, new_row)
        open(path, "w").write("\n".join(lines) + "\n")
        self.log("  校准记录已更新: %s" % path)


def main():
    ap = argparse.ArgumentParser(description="ELO 校准: 我方模型 vs 官方 b6c96+b10c128 混合链 (24局/轮, 2σ确认能赢判据)")
    ap.add_argument("--our-model", default=None)
    ap.add_argument("--model-index-json", action="append", default=None,
                    help="官方模型 JSON；可重复指定。缺省加载 b6c96 和 b10c128")
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--z", type=float, default=2.0)
    ap.add_argument("--game-threads", type=int, default=None,
                    help="并发局数(缺省 64; 训练在跑时别太大)")
    ap.add_argument("--max-visits", type=int, default=None,
                    help="搜索限制(缺省 200, 与 gatekeeper 一致)")
    ap.add_argument("--boards", choices=["19", "mixed"], default="mixed")
    ap.add_argument("--rules", choices=["japanese", "gatekeeper"], default="japanese",
                    help="japanese=日本规则+固定贴目6.5+19路(缺省, 与第三方工具协议一致); gatekeeper=komiAuto+9-19混合规则随机")
    ap.add_argument("--katago", default=KATAGO_DEFAULT)
    ap.add_argument("--outdir", default="/tmp/opencode/elo_cal_%s" % datetime.now().strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--start-elo", type=float, default=None,
                    help="二分起始下界 ELO (缺省: 自动读 ELO_CALIBRATION.md 历史最高确认值)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-update-md", action="store_true",
                    help="不更新 training/ELO_CALIBRATION.md，仅写 --outdir/result.json")
    args = ap.parse_args()
    Calibrator(args).run()


if __name__ == "__main__":
    main()
