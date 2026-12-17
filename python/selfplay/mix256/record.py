import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from train_events import scan_elo_records
from selfplay_stats import save_cycles

base = Path(os.environ["KATAGO_BASEDIR"])
snapshot = Path((base/"snapshot.path").read_text().strip())
tools = Path(__file__).resolve().parent
log = Path(sys.argv[1])
if not __debug__:
    raise RuntimeError("record.py requires Python assertions")
if log.resolve() != Path((base/"current").read_text().strip()).resolve():
    raise ValueError("Only the current cycle can be checked against the live checkpoint")
text = (log/"cycle.log").read_text()
stages = [(int(stamp),name) for stamp,name in (line.split() for line in (log/"stages").read_text().splitlines())]
assert stages[-1][1]=="exit-0" or (log/"verified-cold").exists()
summary = base/"cycles.csv"
previous = list(csv.DictReader(summary.open())) if summary.exists() else []
if any(r["cycle"] == log.name for r in previous):
    sys.exit(0)
last = previous[-1] if previous else {}
old_step = int(last.get("samples",0))
records,elo = scan_elo_records(base/"gatekeepersgf")
loaded = re.search(r"Loaded latest neural net (\S+) from:",text)[1]
games = int(re.search(r"Final games finished: (\d+)",text)[1])
assert games==500 and "Total games: 500" in text
assert loaded==last.get("accepted","random") or "Loaded accepted neural net" in text.split(" Selfplay\n")[0]
gpu = [(int(row[0]),float(row[1])) for row in csv.reader((log/"gpu.csv").open()) if len(row)==4]
assert gpu
row = dict(cycle=log.name,model=loaded,games=games,moves=int(re.search(r"Final moves played: (\d+)",text)[1]),
           new_rows=int(re.search(r"Final data rows: (\d+)",text)[1]),seconds=stages[-1][0]-stages[0][0],
           gpu_pct=round(statistics.mean(load for stamp,load in gpu),1),disk_free_gib=shutil.disk_usage(base).free//2**30)
for phase in ["Selfplay","Shuffle","Train","Export","Gatekeeper"]:
    intervals = [(start,end) for (start,name),(end,_) in zip(stages,stages[1:]) if name==phase]
    loads = [load for stamp,load in gpu if any(start<=stamp<end for start,end in intervals)]
    row[phase+"_s"] = sum(end-start for start,end in intervals)
    row[phase+"_gpu"] = round(statistics.mean(loads),1) if loads else ""
row["rows_hour"]=round(row["new_rows"]*3600/max(1,row["Selfplay_s"]))
cold = any(name=="cold" for stamp,name in stages) or (log/"verified-cold").exists()
step = old_step
data_end = 0
epochs = 0
exports = text.count("SAVING MODEL FOR EXPORT TO:")
if not cold:
    import torch
    sys.path.insert(0,str(snapshot))
    from katago.train.load_model import load_checkpoint
    trainer = next((base/"train").glob("*_run"))
    checkpoint = trainer/"checkpoint.ckpt"
    ckpt = load_checkpoint(checkpoint)
    def finite(item):
        if torch.is_tensor(item):
            return bool(torch.isfinite(item).all())
        if isinstance(item,dict):
            return all(finite(value) for value in item.values())
        if isinstance(item,(list,tuple)):
            return all(finite(value) for value in item)
        return not isinstance(item,float) or math.isfinite(item)
    assert all(finite(ckpt[key]) for key in ["model","swa_model","optimizer","running_metrics"])
    state = ckpt["train_state"]
    assert state["optimizer_name"]=="Aurora" and ckpt["optimizer"] and ckpt["config"]["trunk_rmsnorm_spatial"]
    period = state["epochs_per_export"]
    assert period in (2, 4) and "dropping old optimizer state" not in text
    step = state["global_step_samples"]
    # train.py rebases its counter on a period change. Keep lifetime epochs separately.
    counter = state["export_cycle_counter"]
    completed = text.count("Finished training subepoch!")  # sub-epochs = 1
    epochs = int(last.get("epochs", 0)) + completed
    start = counter - completed
    old_period = int(last.get("epochs_per_export") or 4)
    previous_counter = int(last.get("export_counter") or last.get("epochs") or 0)
    if old_period != period:
        previous_counter = min(previous_counter % old_period, period - 1)
    assert start == previous_counter
    data_end = json.loads(sorted((base/"shuffleddata").glob("*/train.json"))[-1].read_text())["range"][1]
    # Check the archived budget for this cycle, even if the live scripts have changed.
    budget = log/"train_budget.sh"
    if budget.exists() and "-lr-scale-auto2" in budget.read_text():
        # train.py logs sys.argv at startup. Auto2 has no cyclic LR banner.
        assert period == 2 and "'-lr-scale-auto2', '0.75'" in text
        assert "'-lr-scale-auto'" not in text and "'-no-lr-warmup'" not in text
        assert "Using cyclic LR scale" not in text
        row["lr_schedule"] = "auto2-0.75"
    else:
        # A01 and any A02 cycle already started with cyclic LR.
        schedule = {2: "epoch0: 8.0000, epoch1: 2.0000",
                    4: "epoch0: 4.5000, epoch1: 8.0000, epoch2: 4.5000, epoch3: 2.0000"}
        assert f"cycle {period} epochs: {schedule[period]}" in text
        row["lr_schedule"] = "cyclic"
    assert "Optimizer: Aurora" in text and "Training in BF16 AMP" in text
    assert not re.search(r"GNORM WATCHER|(?:loss|gnorm)\w* = (?:nan|inf)|dropping old optimizer",text,re.I)
    assert step > old_step or (step == old_step and "Exceeding train bucket" in text)
    row.update(bucket_remaining=state["train_bucket_level"], epoch_in_cycle=counter % period,
               epochs_per_export=period, export_counter=counter)
    assert exports == counter//period - start//period
    if exports:
        assert "Writing SWA model" in text and "Required candidate win prop: 0.55" in text
        # Export can occur before the final epoch of this cycle.
        paths = re.findall(r"^SAVING MODEL FOR EXPORT TO: (\S+)", text, re.M)
        assert len(paths) == exports
        tested = records[-exports:]
        assert [r["candidate"] for r in tested] == [Path(path).name for path in paths]
        (log/"gates.json").write_text(json.dumps(tested, indent=2)+"\n")
        exported = Path(paths[-1]).name
        suffix = re.search(r"-s(\d+)-d(\d+)$", exported)
        assert suffix and old_step < int(suffix[1]) <= step and int(suffix[2]) == data_end
    env = dict(os.environ,MPLCONFIGDIR=str(base/"plot_cache"))
    def chart(script,*args):
        subprocess.run([os.getenv("KATAGO_CHART_PYTHON",sys.executable),tools/script,*args],env=env,check=True)
    chart("loss_curves.py","--stdout",trainer/"stdout.txt","--no-ref","--min-nsamp","0","--out",base/"loss_curves.png")
    if records:
        chart("train_events.py","--basedir",base,"--tracker",base/"ELO_TRACKER.md")
    if exports and (len(records)==1 or len(records)%5==0):
        backup = base/"backups"/str(step)
        backup.mkdir(parents=True,exist_ok=True)
        shutil.copy2(checkpoint,backup/"checkpoint.ckpt")
current = records[-1] if records and "Candidate " in text and "Required candidate win prop:" in text else {}
for event in records[-1:]:
    folder = "models" if event["won"] else "rejectedmodels"
    assert (base/folder/event["candidate"]/"model.bin.gz").stat().st_size>0
accepted = next((entry["candidate"] for entry in reversed(records) if entry["won"]),"random")
row.update(data_end=data_end,samples=step,delta_samples=step-old_step,epochs=epochs,swa=text.count("Accumulating SWA"),exports=exports,
           baseline=current.get("baseline",""),candidate=current.get("candidate",""),score=current.get("score",""),gate_games=current.get("total",""),
           result=("PASS" if current["won"] else "FAIL") if current else "-",accepted=accepted,
           elo=round(elo[accepted],2),delta_elo=round(elo[accepted]-float(last.get("elo",0)),2))
save_cycles(summary, previous + [row])
print(json.dumps(row),flush=True)
assert row["disk_free_gib"]>20
