"""Audit KataGo's single-line SGFS, one completed pairing or selfplay batch per invocation."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median


def parse(line, candidate):
    # Only KataGo flat output, not arbitrary SGF trees. Ignore comment text.
    root = line.split(";", 2)[1]
    tags = dict(re.findall(r"(PB|PW|RE|RU|KM|SZ)\[([^]]*)\]", root))
    moves = re.findall(r";([BW])\[([a-z]*)\]", re.sub(r"C\[(?:\\.|[^\\\]])*\]", "", line))
    if not moves or not line.rstrip().endswith(")"):
        raise ValueError("Incomplete game")
    first = next(((i, color) for i, (color, loc) in enumerate(moves, 1) if not loc), None)
    rule = re.search(r"score(AREA|TERRITORY)", tags["RU"])[1]
    game = dict(uid=re.search(r"gameHash=([0-9A-Fa-f]+)", root)[1], size=tags["SZ"],
                rule=rule, length=len(moves), empty=not any(loc for _, loc in moves) and not re.search(r"A[BW]\[", root),
                double=len(moves)>=2 and not moves[-1][1] and not moves[-2][1],
                first=first[0] if first else None, komi=float(tags["KM"]))
    if candidate:
        if [tags["PB"], tags["PW"]].count(candidate) != 1:
            raise ValueError("Expected candidate on exactly one side")
        side = "B" if tags["PB"] == candidate else "W"
        result = tags["RE"]
        if result in ("0", "Draw", "Void"):
            score = 0.5
        elif result.startswith(("B+", "W+")):
            score = int(result[0] == side)
        else:
            raise ValueError(result)
        game.update(side=side, score=score,
                    initiator=("candidate" if first[1] == side else "baseline") if first else "none")
    return game


def summarize(games):
    short = [g for g in games if g["length"] <= 50]
    result = dict(games=len(games), median=median(g["length"] for g in games),
                  le10=sum(g["length"] <= 10 for g in games), le50=len(short),
                  short_double_pass=sum(g["double"] for g in short),
                  empty=sum(g["empty"] for g in games),
                  first_pass_le10=sum(g["first"] is not None and g["first"] <= 10 for g in games))
    if "score" in games[0]:
        def tally(group):
            return dict(n=len(group), points=sum(g["score"] for g in group),
                        wins=sum(g["score"] == 1 for g in group),
                        draws=sum(g["score"] == .5 for g in group),
                        first=Counter(g["initiator"] for g in group))
        result.update(all=tally(games), short=tally(short),
                      long=tally([g for g in games if g["length"] > 50]),
                      opening_black_pass=tally([g for g in games if g["first"] == 1]),
                      candidate_black=sum(g["side"] == "B" for g in games))
    return result


def audit(files, candidate=None):
    games = []
    for file in files:
        with file.open() as stream:
            games.extend(parse(line, candidate) for line in stream if line.strip())
    if not games or len({g["uid"] for g in games}) != len(games):
        raise ValueError("Empty input or duplicate game hashes")
    groups = {"all": games}
    for field in ("size", "rule", "side"):
        if field in games[0]:
            for value in sorted({g[field] for g in games}):
                groups[f"{field}_{value}"] = [g for g in games if g[field] == value]
    return {k: summarize(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--candidate", help="Exact PB or PW for a gatekeeper pairing")
    args = parser.parse_args()
    print(json.dumps(audit(args.files, args.candidate), indent=2))
