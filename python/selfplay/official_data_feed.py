#!/usr/bin/env python3
"""Download one missing recent kata1 day per call and publish verified NPZ files."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import time
import zipfile

INDEX = "https://katagoarchive.org/kata1/trainingdata/"


def unpack(archive, destination):
    """Extract regular NPZ files only; never follow archive paths or links."""
    count = 0
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                raise ValueError(f"Unsafe archive member: {member.name}")
            if not member.isfile() or not member.name.endswith(".npz"):
                continue
            target = destination.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            with zipfile.ZipFile(target) as npz:
                if npz.testzip() is not None:
                    raise ValueError(f"Corrupt NPZ: {target}")
                names = {name.removesuffix(".npy") for name in npz.namelist()}
                required = {"binaryInputNCHWPacked", "globalInputNC", "policyTargetsNCMove",
                            "globalTargetsNC", "scoreDistrN", "valueTargetsNCHW"}
                if not required <= names:
                    raise ValueError(f"Missing training arrays: {target}")
            count += 1
    if count == 0:
        raise ValueError("Archive contained no training files")
    return count


def sync(root, days):
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    index = root / "index.html"
    if not index.exists() or time.time() - index.stat().st_mtime > 21600:
        tmp = root / "index.html.part"
        subprocess.run(["curl", "-fL", "--retry", "1", "--connect-timeout", "30",
                        "--max-time", "120", INDEX + "index.html", "-o", str(tmp)], check=True)
        os.replace(tmp, index)
    dates = sorted(set(re.findall(r'(\d{4}-\d{2}-\d{2})npzs\.tgz', index.read_text())))
    if not dates:
        raise ValueError("No dated archives in official index")
    wanted = dates[-days:]
    missing = [d for d in reversed(wanted) if not (raw / d / "manifest.json").exists()]
    if missing:
        day = missing[0]
        # Bound storage; only delete completed caches owned by this downloader.
        for old in raw.iterdir():
            if old.name not in wanted and (old / "manifest.json").is_file():
                shutil.rmtree(old)
        archive = root / f"{day}npzs.tgz"
        if not archive.exists():
            if shutil.disk_usage(root).free < 20 * 1024**3:
                raise RuntimeError("Need at least 20 GiB free to fetch and unpack a day")
            part = archive.with_suffix(".tgz.part")
            subprocess.run(["curl", "-fL", "--retry", "1", "--connect-timeout", "30",
                            "--speed-limit", "1024", "--speed-time", "120", "-C", "-",
                            INDEX + archive.name, "-o", str(part)], check=True)
            os.replace(part, archive)
        staging = root / (day + ".extracting")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        count = unpack(archive, staging)
        (staging / "manifest.json").write_text(json.dumps({
            "source": INDEX + archive.name, "date": day, "npz_files": count,
            "downloaded_at": time.time()}, indent=2) + "\n")
        os.replace(staging, raw / day)
        archive.unlink()
        print(f"Published {day}: {count} verified NPZ files", flush=True)
    print(json.dumps({"wanted": wanted, "available": sorted(p.name for p in raw.iterdir()
          if (p / "manifest.json").exists())}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--days", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.days <= 7:
        parser.error("--days must be between 1 and 7")
    sync(args.root, args.days)
