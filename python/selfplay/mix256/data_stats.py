#!/usr/bin/env python3
"""data_stats.py — 统计 selfplay/ 下各架构系列的训练数据量（npz 数 / 行数 / 磁盘占用）。

用法: python3 data_stats.py [BASEDIR]
默认 BASEDIR = $KATAGO_BASEDIR 或当前目录
系列按模型目录名前缀识别（random / b5c32nbt / b5c64h2tfrs / b5c96h2nbttflrs ...）
"""
import numpy as np
import glob
import os
import sys
from collections import defaultdict


def main():
    basedir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KATAGO_BASEDIR", os.getcwd())
    files = sorted(glob.glob(os.path.join(basedir, "selfplay", "*", "tdata", "*.npz")))

    stats = defaultdict(lambda: [0, 0, 0.0])
    for f in files:
        rel = f.split("/selfplay/")[1]
        series = rel.split("/")[0]
        fam = series
        if series.startswith("b2b3c256h4nbttflrs"):
            fam = "mix256-rsnh"
        elif "random" in series:
            fam = "random"
        else:
            for prefix in ("b6c96", "b5c32nbt", "b5c48nbt", "b5c64h2tfrs", "b5c96h2nbttflrs", "b5c128h3nbttflrs", "b5c160h3nbttflrs", "b5c192h3nbttflrs", "b7c192h3nbttflrs", "b8c192nbt"):
                if series.startswith(prefix):
                    fam = prefix
                    break
        stats[fam][0] += 1
        stats[fam][2] += os.path.getsize(f) / 1e6
        with np.load(f, mmap_mode="r") as z:
            stats[fam][1] += z["binaryInputNCHWPacked"].shape[0]

    total_npz = sum(v[0] for v in stats.values())
    total_rows = sum(v[1] for v in stats.values())
    print(f'{"series":18s} {"npz":>5s} {"rows":>10s} {"MB":>8s} {"pct_rows":>8s}')
    for fam in sorted(stats, key=lambda k: -stats[k][1]):
        n, r, mb = stats[fam]
        print(f"{fam:18s} {n:5d} {r:10,d} {mb:8.0f} {100 * r / total_rows:7.1f}%")
    print(f'{"TOTAL":18s} {total_npz:5d} {total_rows:10,d}')


if __name__ == "__main__":
    main()
