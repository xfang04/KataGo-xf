import csv
import fcntl
import json
import math
import os
import re
import shutil
import time
from urllib.parse import parse_qs

if __package__:
    from .replay import sample
else:
    from replay import sample
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(os.environ.get("KATAGO_BASEDIR", Path.home() / "katago-runs/mix256-rsnh-a01"))
WEB = Path(__file__).resolve().parent
PORT = int(os.environ.get("KATAGO_DASHBOARD_PORT", "8765"))


def tail(path, size=262144):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        if stream.tell():
            stream.readline()
        return stream.read().decode(errors="replace")


def running():
    with (BASE / "supervisor.lock").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


@lru_cache(maxsize=8)
def completed(path, size):
    with path.open("rb") as stream:
        return stream.read(size).count(b"\n")


def snapshot():
    now = int(time.time())
    folder = Path((BASE / "current").read_text().strip())
    stages = [line.split() for line in tail(folder / "stages").splitlines() if len(line.split()) == 2]
    stamp, phase = stages[-1]
    log = tail(folder / "cycle.log", 1048576)
    history = list(csv.DictReader((BASE / "cycles.csv").read_text().splitlines())) if (BASE / "cycles.csv").exists() else []
    history = [row for row in history if row.get("delta_elo") is not None]
    gpu = []
    for line in tail(folder / "gpu.csv").splitlines()[-180:]:
        try:
            values = list(map(float, line.split(",")))
            if len(values) == 4:
                gpu.append(values)
        except ValueError:
            continue
    metrics = []
    metrics_file = next(BASE.glob("train/*_run/metrics_train.json"), None)
    for line in (tail(metrics_file, 1500000).splitlines() if metrics_file else []):
        try:
            entry = json.loads(line)
            metrics.append({key: entry[key] for key in ("nsamp","p0loss","vloss","sloss","pacc1","gnorm_batch","ptentr") if key in entry and math.isfinite(entry[key])})
        except (ValueError, TypeError):
            continue

    def last(pattern, default=""):
        matches = re.findall(pattern, log)
        return matches[-1] if matches else default

    source = last(r"Loaded latest neural net (\S+) from:")
    games = int(last(r"Final games finished: (\d+)", "0"))
    if phase == "Selfplay" and source and not games:
        files = (BASE / "selfplay" / Path(source).name / "sgfs").glob("*.sgfs")
        current = max(files, key=lambda path: path.stat().st_mtime, default=None)
        if current and current.stat().st_mtime >= int(stamp):
            games = completed(current, current.stat().st_size)
    gate = log.rsplit("Found new candidate neural net ", 1)
    results = re.findall(r"Game \d+: (?:winner \w+ (\S+)|draw|noresult)",gate[-1]) if len(gate)==2 else []
    candidate = gate[-1].split()[0] if len(gate)==2 else ""
    points = results.count(candidate) + 0.5 * results.count("")
    schedule = None
    if (BASE/"a02.json").is_file():
        stages_cfg = json.loads((BASE/"a02.json").read_text())["stages"]
        stage = int(tail(folder/"stage_index") or "0")
        schedule = dict(percent=stages_cfg[stage][1][-1])
        if (BASE/"curriculum.json").is_file():
            entry = json.loads((BASE/"curriculum.json").read_text())[-1]
            schedule.update(next_percent=stages_cfg[entry["next_stage"]][1][-1],
                            short=entry["sp"]["le50"], games=entry["sp"]["games"],
                            rating=entry["rating"], accepted=entry["accepted"],
                            probes=entry["probes"], hold=entry["hold"])
    live = running()
    return dict(schedule=schedule, now=now, live=live, stop=(BASE/"STOP").exists(), phase=phase, stages=stages,
                cycle=folder.name, source=source, games=games, candidate=candidate,
                gateGames=len(results), points=points, epochs=log.count("Finished training subepoch!"),
                lr=last(r"Param group normal lr (\S+)"), swa=log.count("Accumulating SWA"),
                gpu=gpu, metrics=metrics, history=history[-100:], count=len(history),
                free=shutil.disk_usage(BASE).free//2**30,
                log=tail(BASE/"loop.log", 65536).splitlines()[-70:])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in (f"localhost:{PORT}", f"127.0.0.1:{PORT}"):
            return self.send_error(403)
        path = self.path.split("?")[0]
        files = {"/": (WEB/"index.html","text/html"), "/cycles.csv": (BASE/"cycles.csv","text/csv"),
                 "/loss.png": (BASE/"loss_curves.png","image/png"), "/elo.png": (BASE/"elo_chart.png","image/png")}
        try:
            if path == "/status":
                body = json.dumps(snapshot(), allow_nan=False).encode()
                mime = "application/json"
            elif path == "/selfplay-game":
                query = parse_qs(self.path.partition("?")[2])
                game = sample(BASE, query.get("size") != ["all"], query.get("prev", [""])[0])
                body = json.dumps(game).encode()
                mime = "application/json"
            elif path in files:
                file, mime = files[path]
                body = file.read_bytes()
            else:
                return self.send_error(404)
        except (OSError, ValueError, IndexError, StopIteration):
            return self.send_error(503)
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8" if mime.startswith("text") else mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
