"""
Freeze v1 - lock every result and every script used so far, before the machine-learning phase.

  1. sha256 of every file under results\\ (phase0, phase1, phase2, phase2b, phase2c, step1, step3) and of
     every .py file in the project folder and its data/ features/ models/ eval/ subfolders
  2. writes results\\FREEZE_v1.json (list of files, sizes, hashes, time) and appends its own sha256
     to results\\FREEZE_registry.txt
  3. marks the frozen result files read-only, so no later script can overwrite them by accident
     (new results go to results\\phase4\\ and later folders)
To check the freeze later:   python freeze_v1.py --verify

Usage (from D:\\hiwa\\IOT02):   python freeze_v1.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\hiwa\IOT02")
RESULT_DIRS = ["phase0", "phase1", "phase2", "phase2b", "phase2c", "step1", "step3"]
CODE_DIRS = [".", "data", "features", "models", "eval"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect(root: Path):
    files = []
    for d in RESULT_DIRS:
        base = root / "results" / d
        if base.exists():
            files += [p for p in sorted(base.rglob("*")) if p.is_file()]
    for d in CODE_DIRS:
        base = root / d
        if base.exists():
            files += [p for p in sorted(base.glob("*.py")) if p.is_file()]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--verify", action="store_true", help="check every frozen file against FREEZE_v1.json")
    a = ap.parse_args()
    root = Path(a.root)
    fz = root / "results" / "FREEZE_v1.json"

    if a.verify:
        rec = json.loads(fz.read_text(encoding="utf-8"))
        bad = [e["path"] for e in rec["files"] if not (root / e["path"]).exists() or sha256(root / e["path"]) != e["sha256"]]
        print(f"{len(rec['files'])} frozen files checked; changed or missing: {len(bad)}")
        for b in bad[:50]:
            print("   ", b)
        sys.exit(1 if bad else 0)

    if fz.exists():
        sys.exit("FREEZE_v1.json already exists. Use --verify to check it.")
    files = collect(root)
    entries = []
    for p in files:
        entries.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    rec = {"freeze": "v1", "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "n_files": len(entries),
           "note": "all results and code up to and including step 3 (final registered test, fairness, mechanism)",
           "files": entries}
    fz.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    h = sha256(fz)
    with open(root / "results" / "FREEZE_registry.txt", "a", encoding="utf-8") as f:
        f.write(f"FREEZE v1 {rec['time']}  files {len(entries)}  FREEZE_v1.json sha256 {h}\n")
    ro = 0
    for p in files:
        if "results" in p.parts:
            os.chmod(p, stat.S_IREAD)
            ro += 1
    os.chmod(fz, stat.S_IREAD)
    print(f"frozen {len(entries)} files ({ro} result files now read-only); FREEZE_v1.json sha256 {h}")


if __name__ == "__main__":
    main()
