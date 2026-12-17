"""Prepare a new A02 directory from the final A01 CUDA snapshot. No engine calls."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

from selfplay.mix256.curriculum import STAGES
from selfplay.global_elo import anchors

TOOLS = Path(__file__).resolve().parent


def configure(text, weights):
    active = [(n,w) for n,w in enumerate(weights,7) if w]
    if len(weights) != 13 or sum(weights) != 100:
        raise ValueError("Expected percentages for boards 7..19")
    for key, vals in zip(("bSizes","bSizeRelProbs"), zip(*active)):
        text, count = re.subn(r"(?m)^"+key+r"\s*=.*$", key+" = "+",".join(map(str,vals)), text)
        if count != 1:
            raise ValueError(key)
    return text


def prepare(old, base, external):
    src = Path((old/"snapshot.path").read_text().strip())
    template = (src/"selfplay.cfg").read_text()
    gate = (src/"gatekeeper.cfg").read_text()
    for text, required in [(template,dict(numNNServerThreadsPerModel=2, maxVisits=600,
                                          cheapSearchVisits=100, cheapSearchProb=0.75, dataBoardLen=19)),
                           (gate,dict(numNNServerThreadsPerModel=1, maxVisits=150,
                                      numGamesPerGating=200, bSizes=19))]:
        cfg = dict(re.findall(r"(?m)^(\w+)\s*=\s*([^#\s]+)",text))
        for k,v in dict(required,numGameThreads=128,nnMaxBatchSize=64,allowRectangleProb=0,
                        scoringRules="AREA,TERRITORY",komiAuto=True).items():
            if cfg[k] != str(v):
                raise ValueError(k)
    pool = anchors(external)
    if not pool:
        raise ValueError("No local anchors")
    base.mkdir()
    for folder in ("logs","models","modelstobetested","rejectedmodels","gatekeepersgf",
                   "selfplay","shufflescratch","global_elo","tools","scripts/dated"):
        (base/folder).mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".lock")
    for folder in ("deps","elo-deps"):
        shutil.copytree(old/folder,base/folder,ignore=ignore)
    for name in ("sample.sh","launch.sh","env.sh","train_budget.sh"):
        shutil.copy2(TOOLS/name,base/name)
    for name in ("record","selfplay_stats","train_events","loss_curves","data_stats"):
        shutil.copy2(TOOLS/(name+".py"),base/"tools")
    evaluation = base/"evaluation/selfplay"
    evaluation.mkdir(parents=True)
    for name in ("pass_audit.py", "global_elo.py"):
        shutil.copy2(TOOLS.parent/name, evaluation)
    shutil.copytree(TOOLS, evaluation/"mix256", ignore=ignore)
    shutil.copy2(TOOLS/"finish.sh", base)
    shutil.copytree(TOOLS.parents[2]/"dashboard",base/"dashboard",ignore=ignore)
    shutil.copy2(TOOLS.parents[2]/"docs/Mix256A02.zh-CN.md",base/"README.md")
    (base/"external.path").write_text(str(external)+"\n")
    with (base/"env.sh").open("a") as env:
        env.write(f'''
source "{Path(sys.executable).parent}/activate"
NV="$VIRTUAL_ENV/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/nvidia"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$NV/cudnn/lib:$NV/cublas/lib:$NV/cuda_runtime/lib:$NV/cuda_nvrtc/lib:$LD_LIBRARY_PATH"
export KATAGO_CHART_PYTHON=/usr/bin/python3
export OPENBLAS_NUM_THREADS=1
''')
    for i,(threshold,weights) in enumerate(STAGES):
        snap = base/"scripts/dated"/f"stage-{i}"
        snap.mkdir()
        for name in ("katago","muon","bin"):
            shutil.copytree(src/name,snap/name,ignore=ignore)
        for name in ("train.py","shuffle.py","export_model_pytorch.py","train.sh","shuffle.sh",
                     "list_by_mtime.py","clean_checkpoint.py","cleanup_old_dirs.py","engine.txt","revision.txt","gatekeeper.cfg"):
            shutil.copy2(src/name,snap/name)
        (snap/"selfplay.cfg").write_text(configure(template,weights))
        shutil.copy2(TOOLS.parent/"export_model_for_selfplay.sh",snap)
        shutil.copy2(TOOLS/"cycle.sh",snap)
    (base/"snapshot.path").write_text(str(base/"scripts/dated/stage-0")+"\n")
    (base/"a02.json").write_text(json.dumps(dict(stages=STAGES,anchor_count=len(pool)),indent=2)+"\n")
    print(base, len(pool), "anchors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old","base","external"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    prepare(args.old.resolve(),args.base.resolve(),args.external.resolve())
