"""A02: evaluate completed 19x19 games and select the next dated config."""
import csv
import json
from pathlib import Path
import sys

from selfplay.pass_audit import parse, summarize
from selfplay.global_elo import write

# Relative game weights, in ascending order from 7 through 19. Zeroes are omitted.
STAGES = [
    (0,          [2, 3, 5, 2, 3, 4, 6, 4, 5, 5, 6, 5, 50]),
    (3_000_000,  [1, 1, 3, 1, 2, 3, 4, 1, 2, 3, 4, 5, 70]),
    (10_000_000, [0, 0, 0, 1, 1, 1, 2, 1, 1, 1, 2, 0, 90]),
    (20_000_000, [0]*12 + [100]),
]


def metrics(files, expected, candidate=None):
    games = []
    for file in files:
        with file.open() as stream:
            games.extend(parse(line, candidate) for line in stream if line.strip())
    if len(games) != expected or len({g["uid"] for g in games}) != expected:
        raise ValueError("Unexpected or duplicate SGF count")
    full = [g for g in games if g["size"] == "19"]
    if not full or (candidate and len(full) != expected):
        raise ValueError("Missing 19x19 data or mixed gate")
    stats = summarize(full)
    stats["by_rule"] = {}
    for rule in ("AREA", "TERRITORY"):
        group = [g for g in full if g["rule"] == rule]
        if group:
            stats["by_rule"][rule] = summarize(group)
    if candidate:
        stats["open_pass"] = stats["opening_black_pass"]["first"].get("candidate", 0)
    return stats


def decide(stage, history, probes):
    if stage == len(STAGES)-1:
        return stage, ["final"]
    reasons = []
    if history[-1]["samples"] < STAGES[stage+1][0]:
        reasons.append("samples")
    recent = [h for h in history if h["stage"] == stage]
    gates = [g for h in recent for g in h.get("gates", [h["gate"]]) if g]
    if len(recent) < 3 or len(gates) < 3:
        reasons.append("window")
    if any(h["sp"]["le50"] * 20 >= h["sp"]["games"] for h in recent[-3:]):
        reasons.append("short_selfplay")
    if any(g["le50"] * 10 >= g["games"] for g in gates[-3:]):
        reasons.append("short_gate")
    if any(g["open_pass"] * 20 >= g["candidate_black"] for g in gates[-3:]):
        reasons.append("black_opening_pass")
    # Do not compare scores against different opponents. Missing probes are advisory.
    if probes:
        new = probes[-1]
        prior = next((p for p in reversed(probes[:-1]) if p["baseline"] == new["baseline"]), None)
        if prior and 4 * (prior["score"] * new["total"] - new["score"] * prior["total"]) >= prior["total"] * new["total"]:
            reasons.append("anchor_drop")
    return (stage if reasons else stage+1), reasons


def update(base):
    with (base/"cycles.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    row = rows[-1]
    log = base/"logs"/row["cycle"]
    stage = int((log/"stage_index").read_text())
    state = base/"curriculum.json"
    history = json.loads(state.read_text()) if state.exists() else []
    if history and history[-1]["cycle"] == row["cycle"]:
        history.pop()
    if len(history) != len(rows)-1:
        raise ValueError("Incomplete stage history")
    sp = metrics([Path((log/"selfplay.sgf.path").read_text().strip())], int(row["games"]))
    details = log/"gates.json"
    tests = json.loads(details.read_text()) if details.exists() else []
    if not tests and row["candidate"]:
        tests = [dict(candidate=row["candidate"], total=row["gate_games"], score=row["score"])]
    gates = []
    for test in tests:
        candidate = test["candidate"]
        gate = metrics((base/"gatekeepersgf"/candidate).glob("*.sgfs"), int(test["total"]), candidate)
        if gate["all"]["points"] != float(test["score"]):
            raise ValueError("SGF and log disagree")
        gates.append(gate)
    gate = gates[-1] if gates else None
    ratings = json.loads((base/"global_elo/ratings.json").read_text())
    if ratings["accepted"] != row["accepted"]:
        raise ValueError("Stale ratings")
    entry = dict(cycle=row["cycle"], stage=stage, samples=int(row["samples"]), sp=sp,
                 gate=gate, accepted=row["accepted"], rating=ratings["ratings"][row["accepted"]],
                 probes=len(ratings["probes"]))
    if len(gates) > 1:
        entry["gates"] = gates
    history.append(entry)
    target, reasons = decide(stage, history, ratings["probes"])
    entry.update(next_stage=target, hold=reasons)
    snapshot = base/"scripts/dated"/f"stage-{target}"
    if not (snapshot/"selfplay.cfg").is_file():
        raise FileNotFoundError(snapshot)
    write(state, history)
    tmp = base/"snapshot.next"
    tmp.write_text(str(snapshot)+"\n")
    tmp.replace(base/"snapshot.path")
    print("19x19", sp["le50"], "/", sp["games"], "short; next", target, reasons)


if __name__ == "__main__":
    update(Path(sys.argv[1]).resolve())
