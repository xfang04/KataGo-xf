#!/usr/bin/env python3
"""Read official-run manifests and metrics without scanning raw NPZ files."""
import json
from pathlib import Path
import sys


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def last_metric(path):
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            lines = f.read().splitlines()
        for line in reversed(lines):
            try:
                return json.loads(line)
            except ValueError:
                pass  # A writer may not have finished the last line yet.
    except OSError:
        pass
    return {}


def main(base, train_log):
    manifests = [read_json(p) for p in sorted((base / "officialdata/raw").glob("*/manifest.json"))]
    dates = [m.get("date", "?") for m in manifests]
    count = sum(m.get("npz_files", 0) for m in manifests)
    print(f"官方数据: {', '.join(dates) or '准备中'} | {count:,} 个 NPZ")
    dirs = list((base / "officialshuffled").glob("*"))
    if dirs:
        latest = max(dirs, key=lambda p: p.name.removesuffix(".tmp"))
        info = read_json(latest / "train.json") or read_json(latest / "val.json")
        if "range" in info:
            start, end = info["range"]
            print(f"原始数据窗口: [{start}-{end}] {end-start:,} 行")
        for split, label in [("train", "训练"), ("val", "验证")]:
            rows = sum(read_json(p).get("num_rows", 0) for p in (latest / split).glob("*.json"))
            if rows:
                print(f"本轮{label}集: {rows:,} 行")
        print(f"Shuffle: {latest.name}")
    for name, label in [("metrics_train.json", "最新训练指标"), ("metrics_val.json", "最新验证指标")]:
        metric = last_metric(train_log.parent / name)
        if metric:
            step = metric.get("nsamp_train", metric.get("nsamp", 0))
            print(f"{label} (s{step:,.0f}): " + " | ".join(
                f"{key}={metric[key]:.4f}" for key in ("loss", "p0loss", "vloss", "pacc1") if key in metric))
    print("验证集按原始文件固定留出 5%；棋力看 gatekeeper 对战结果。")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
