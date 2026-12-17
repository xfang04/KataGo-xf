"""Fit Mix256 gate and cross-generation scores. Only --play can launch matches."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from katago.utils import elo


def anchors(root):
    result = []
    for index in root.glob("*/models_elo.json"):
        for entry in json.loads(index.read_text())["models"]:
            path = index.parent / entry["file"]
            if path.is_file():
                result.append(dict(name=entry["name"], file=str(path.resolve()),
                                   elo=float(entry["elo"]), sigma=float(entry["uncertainty"])))
    return sorted(result, key=lambda a: a["elo"])


def fit(gates, extra):
    # A single origin fixes translation. Smooth only saturated edges.
    data = elo.make_single_player_prior("random", 100, 0)
    players = {"random"}
    for r in gates + extra:
        a, b = r["candidate"], r["baseline"]
        n, s = int(r["total"]), float(r["score"])
        if not 0 <= s <= n or n <= 0 or b not in players or a == b:
            raise ValueError(f"Invalid or disconnected result: {r}")
        players.add(a)
        if s in (0, n):
            n, s = n + 1, s + 0.5
        data.extend(elo.likelihood_of_games(a, b, n, s/n, False))
    info = elo.compute_elos(data)
    return {p: dict(bt=round(float(info.get_elo_difference(p, "random")), 2),
                    margin95=round(1.96 * info.get_approx_elo_difference_stderr(p, "random"), 2))
            for p in sorted(players)}


def plan(gates, rounds, pool, previous, ratings, new_gates=1):
    passed = []
    for i, gate in enumerate(gates):
        if not gate["won"]:
            continue
        passed.append(gate["candidate"])
        if i < len(gates) - new_gates:
            continue
        for period, lag, games in [(5, 2, 64), (10, 5, 64), (20, 10, 100)]:
            if len(passed) % period == 0:
                yield dict(candidate=passed[-1], baseline=passed[-lag-1], total=games)
    if not passed:
        return
    current = passed[-1]
    if rounds < 20 or rounds % 5 or not pool:
        return
    # First probe at the bottom of kata1. Advance toward comparable opponents.
    target = pool[0]["elo"]
    if previous:
        last = previous[-1]
        target = last["anchor"]["elo"] + 400 * math.log10(
            (last["score"] + .5) / (last["total"] - last["score"] + .5))
        target += ratings[current]["bt"] - ratings[last["candidate"]]["bt"]
    anchor = min(pool, key=lambda a: abs(a["elo"] - target))
    if not any(r["candidate"] == current and r["baseline"] == anchor["name"] for r in previous):
        yield dict(candidate=current, baseline=anchor["name"], total=48, anchor=anchor)


def score_sgfs(folder, a, b, expected):
    score = count = black = 0
    for path in folder.glob("*.sgfs"):
        with path.open() as stream:
            for line in stream:
                root = line.split(";", 2)[1]
                tags = dict(re.findall(r"(PB|PW|RE)\[([^]]*)\]", root))
                if {tags["PB"], tags["PW"]} != {a, b}:
                    raise ValueError("Unexpected players")
                count += 1
                black += tags["PB"] == a
                result = tags["RE"]
                if result in ("0", "Void", "Draw"):
                    score += .5
                elif result.startswith(("B+", "W+")):
                    score += tags["P" + result[0]] == a
                else:
                    raise ValueError(result)
    if count != expected or black * 2 != count:
        raise ValueError(f"Incomplete or unbalanced match: {black}/{count} black, expected {expected}")
    return score


def config(template, a, b, games):
    text, count = re.subn(r"(?m)^numGamesPerGating\s*=.*$", f"numGamesTotal = {games}", template)
    text, threads = re.subn(r"(?m)^numGameThreads\s*=.*$", f"numGameThreads = {games}", text)
    if count != 1 or threads != 1:
        raise ValueError("Unrecognized gatekeeper config")
    return (f"numBots = 2\nbotName0 = Local\nbotName1 = Opponent\n"
            f"nnModelFile0 = {a}\nnnModelFile1 = {b}\n" + text)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def play(base, snapshot, folder, job):
    a = base / "models" / job["candidate"] / "model.bin.gz"
    b = (Path(job["anchor"]["file"]) if "anchor" in job else
         base / "models" / job["baseline"] / "model.bin.gz")
    folder.mkdir()
    cfg = folder / "match.cfg"
    cfg.write_text(config((snapshot/"gatekeeper.cfg").read_text(), a, b, job["total"]))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)]
    write(folder/"request.json", dict(job, sha256=hashes))
    start = time.monotonic()
    env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib/wsl/lib:" + os.getenv("LD_LIBRARY_PATH", ""))
    with (folder/"match.log").open("w") as log:
        subprocess.run([snapshot/"bin/katago", "match", "-config", cfg,
                        "-sgf-output-dir", folder/"sgfs"], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    score = score_sgfs(folder/"sgfs", "Local", "Opponent", job["total"])
    result = dict(job, score=score, seconds=round(time.monotonic()-start, 1), sha256=hashes)
    write(folder/"result.json", result)
    return result


def report(out, gates, results, rounds, pool):
    cross = [r for r in results if "anchor" not in r]
    ratings = fit(gates, cross)
    accepted = "random"
    for r in gates:
        if r["won"]:
            accepted = r["candidate"]
        ratings[r["candidate"]].update(chain=round(r["candidate_elo"], 2),
                                       result="PASS" if r["won"] else "FAIL")
    # Keep platform estimates separate. A sweep gives direction only.
    probes = []
    for r in results:
        if "anchor" not in r:
            continue
        s, n, anchor = r["score"], r["total"], r["anchor"]
        entry = dict(r)
        if 0 < s < n:
            entry["estimate"] = round(anchor["elo"] + 400*math.log10(s/(n-s)), 1)
            se = elo.ELO_PER_STRENGTH * math.sqrt(1/s + 1/(n-s))
            entry["margin95"] = round(1.96 * math.hypot(se, anchor["sigma"]), 1)
        probes.append(entry)
    write(out/"ratings.json", dict(rounds=rounds, accepted=accepted, ratings=ratings,
                                   passes=sum(r["won"] for r in gates), cross=len(cross),
                                   anchors=len(pool), probes=probes, matches=results))
    print(f"BT {accepted} {ratings[accepted]} cross={len(cross)} anchors={len(pool)} probes={len(probes)}")
    return ratings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("external", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", action="store_true")
    mode.add_argument("--watch", action="store_true", help="CPU-only, never launches matches")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    out = args.out or base/"global_elo"
    out.mkdir(exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent/"mix256"))
    from train_events import scan_elo_records
    if not args.watch:
        update(base, out, args, scan_elo_records)
        return
    signature = None
    while True:
        try:
            current = ((base/"cycles.csv").stat().st_mtime_ns,
                       sorted(out.glob("*/result.json")))
            if current != signature:
                update(base, out, args, scan_elo_records)
                signature = current
        except Exception as exc:
            print("Rating refresh deferred", repr(exc), flush=True)
        time.sleep(30)


def update(base, out, args, scan_elo_records):
    with (out/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        refresh(base, out, args, scan_elo_records)


def archived_gates(base, rows, gates):
    # CSV stores only the final candidate. Earlier single-export runs have no gates.json.
    names = []
    candidates = []
    for row in rows:
        last = row["candidate"]
        count = int(row.get("exports") or 0)
        candidates = [last] if last else []
        if count > 1:
            path = base/"logs"/row["cycle"]/"gates.json"
            candidates = [g["candidate"] for g in json.loads(path.read_text())]
            if len(candidates) != count or candidates[-1] != last:
                raise ValueError(f"Export count or last candidate disagrees with {path}")
        elif count and not last:
            raise ValueError(f"Missing candidate in cycle {row['cycle']}")
        names.extend(candidates)
    # An observer may see a new gate in the logs before its cycle is archived.
    archived = set(names)
    records = [g for g in gates if g["candidate"] in archived]
    if len(archived) != len(names) or [g["candidate"] for g in records] != names:
        raise ValueError("Gate logs and archived candidates disagree")
    return records, len(candidates)


def refresh(base, out, args, scan_elo_records):
    gates, _ = scan_elo_records(base/"gatekeepersgf")
    with (base/"cycles.csv").open() as f:
        rows = list(csv.DictReader(f))
    rounds = sum(int(r["delta_samples"]) > 0 for r in rows)
    if not rows or rows[-1].get("delta_elo") is None:
        raise ValueError("Incomplete cycle row")
    gates, new_gates = archived_gates(base, rows, gates)
    results = [json.loads(p.read_text()) for p in sorted(out.glob("*/result.json"))]
    pool = anchors(args.external)
    ratings = report(out, gates, results, rounds, pool)
    if not gates or int(rows[-1]["delta_samples"]) <= 0:
        write(out/"planned.json", [])
        return
    probes = [r for r in results if "anchor" in r]
    jobs = list(plan(gates, rounds, pool, probes, ratings, new_gates))
    write(out/"planned.json", [job for job in jobs if not
          (out/(rows[-1]["cycle"] + "_" + job["baseline"])).exists()])
    for job in jobs:
        folder = out / (rows[-1]["cycle"] + "_" + job["baseline"])
        if folder.exists() or (base/"STOP").exists():
            continue
        if not args.play:
            print("Planned", job)
            continue
        if not os.getenv("TMUX") or args.out:
            raise RuntimeError("Matches require tmux and the run's own output directory")
        snapshot = Path((base/"snapshot.path").read_text().strip())
        print("Starting evaluation", job, flush=True)
        results.append(play(base, snapshot, folder, job))
        report(out, gates, results, rounds, pool)
    if args.play and not (base/"STOP").exists():
        write(out/"planned.json", [])


if __name__ == "__main__":
    main()
