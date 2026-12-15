#!/usr/bin/env python3
"""Freeze and incrementally expose a read-only KataGo NPZ snapshot.

The source tree is never modified. Delivered files are represented by symlinks in
the shadow training base so that its shuffler sees monotonically increasing data.
"""

import argparse
import json
import os
import struct
import time
import zipfile
from pathlib import Path


def npy_shape_from_npz(path: Path):
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        member = next(
            (name for name in ("binaryInputNCHWPacked", "binaryInputNCHWPacked.npy") if name in names),
            None,
        )
        if member is None:
            raise ValueError(f"{path}: missing binaryInputNCHWPacked array")
        f = zf.open(member)
        with f:
            magic = f.read(6)
            if magic != b"\x93NUMPY":
                raise ValueError(f"{path}: invalid NPY magic for {member}")
            major, minor = f.read(2)
            if major == 1:
                header_len = struct.unpack("<H", f.read(2))[0]
            elif major in (2, 3):
                header_len = struct.unpack("<I", f.read(4))[0]
            else:
                raise ValueError(f"{path}: unsupported NPY version {major}.{minor}")
            header = f.read(header_len).decode("latin1")
            # NPY headers are trusted local files and contain a Python literal dict.
            import ast
            return tuple(ast.literal_eval(header)["shape"])


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def initialize(args):
    state_path = Path(args.state)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(json.dumps({"status": "already_initialized", **summary(state)}))
        return

    source = Path(args.source).resolve()
    files = []
    now = time.time()
    for path in source.rglob("*.npz"):
        stat = path.stat()
        if now - stat.st_mtime < args.stable_seconds:
            continue
        rows = int(npy_shape_from_npz(path)[0])
        files.append({
            "path": str(path.resolve()),
            "relative": str(path.relative_to(source)),
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "rows": rows,
        })
    files.sort(key=lambda x: (x["mtime_ns"], x["relative"]))
    if not files:
        raise SystemExit("No stable NPZ files found")
    state = {
        "version": 1,
        "source": str(source),
        "created_at": time.time(),
        "next_index": 0,
        "delivered_rows": 0,
        "files": files,
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(state_path, state)
    print(json.dumps({"status": "initialized", **summary(state)}))


def summary(state):
    delivered = state["next_index"]
    return {
        "total_files": len(state["files"]),
        "total_rows": sum(x["rows"] for x in state["files"]),
        "delivered_files": delivered,
        "delivered_rows": state["delivered_rows"],
        "remaining_files": len(state["files"]) - delivered,
        "remaining_rows": sum(x["rows"] for x in state["files"][delivered:]),
    }


def deliver(args):
    state_path = Path(args.state)
    state = json.loads(state_path.read_text())
    feed_dir = Path(args.feed_dir)
    feed_dir.mkdir(parents=True, exist_ok=True)
    start = state["next_index"]
    if start >= len(state["files"]):
        print(json.dumps({"status": "complete", "added_files": 0, "added_rows": 0, **summary(state)}))
        return

    target = args.initial_rows if start == 0 else args.batch_rows
    added_rows = 0
    end = start
    while end < len(state["files"]) and (added_rows < target or end == start):
        item = state["files"][end]
        source = Path(item["path"])
        stat = source.stat()
        if stat.st_size != item["size"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise SystemExit(f"Frozen source file changed: {source}")
        link = feed_dir / f"{end:06d}-{source.name}"
        if os.path.lexists(link):
            if not link.is_symlink() or link.resolve() != source:
                raise SystemExit(f"Unexpected existing feed path: {link}")
        else:
            link.symlink_to(source)
        added_rows += item["rows"]
        end += 1

    state["next_index"] = end
    state["delivered_rows"] += added_rows
    atomic_json(state_path, state)
    print(json.dumps({"status": "delivered", "added_files": end-start, "added_rows": added_rows, **summary(state)}))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--source", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--stable-seconds", type=int, default=60)
    p.set_defaults(func=initialize)
    p = sub.add_parser("deliver")
    p.add_argument("--state", required=True)
    p.add_argument("--feed-dir", required=True)
    p.add_argument("--initial-rows", type=int, default=100000)
    p.add_argument("--batch-rows", type=int, default=60000)
    p.set_defaults(func=deliver)
    p = sub.add_parser("status")
    p.add_argument("--state", required=True)
    p.set_defaults(func=lambda a: print(json.dumps(summary(json.loads(Path(a.state).read_text())), indent=2)))
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
