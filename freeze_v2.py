"""
Freeze v2 - lock the phase-4 (machine learning) and H4d results and all scripts, before writing the paper.
Freeze v1 (results up to step 3) stays as it is and is checked first.

  1. sha256 of every file under results\\ (phase4, step4) and of
     every .py file in the project folder and its data/ features/ models/ eval/ subfolders
  2. writes results\\FREEZE_v2.json (list of files, sizes, hashes, time) and appends its own sha256
     to results\\FREEZE_registry.txt
  3. marks the frozen result files read-only, so no later script can overwrite them by accident
     (figures and tables for the paper go to results\\paper\\)
To check both freezes later:   python freeze_v2.py --verify

Usage (from D:\\hiwa\\IOT02):   python freeze_v2.py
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
RESULT_DIRS = ["phase4", "step4"]
CODE_DIRS = [".", "data", "features", "models", "eval"]
SKIP = {"4d_windows_philadelphia.npz", "4d_windows_atlanta.npz", "4d_windows_memphis.npz"}   # caches, if any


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
            files += [p for p in sorted(base.rglob("*")) if p.is_file() and p.name not in SKIP]
    for d in CODE_DIRS:
        base = root / d
        if base.exists():
            files += [p for p in sorted(base.glob("*.py")) if p.is_file()]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--verify", action="store_true", help="check every frozen file against FREEZE_v1.json and FREEZE_v2.json")
    a = ap.parse_args()
    root = Path(a.root)
    fz1 = root / "results" / "FREEZE_v1.json"
    fz = root / "results" / "FREEZE_v2.json"

    def check(f):
        rec = json.loads(f.read_text(encoding="utf-8"))
        bad = [e["path"] for e in rec["files"] if not (root / e["path"]).exists() or sha256(root / e["path"]) != e["sha256"]]
        print(f"{f.name}: {len(rec['files'])} frozen files checked; changed or missing: {len(bad)}")
        for b in bad[:50]:
            print("   ", b)
        return not bad

    if a.verify:
        ok1 = check(fz1)
        ok2 = check(fz) if fz.exists() else True
        sys.exit(0 if ok1 and ok2 else 1)

    if fz.exists():
        sys.exit("FREEZE_v2.json already exists. Use --verify to check it.")
    # code files may legitimately have been added since v1; v1 RESULTS must be unchanged
    rec1 = json.loads(fz1.read_text(encoding="utf-8"))
    bad1 = [e["path"] for e in rec1["files"] if e["path"].startswith("results")
            and (not (root / e["path"]).exists() or sha256(root / e["path"]) != e["sha256"])]
    if bad1:
        sys.exit(f"STOP: {len(bad1)} result files frozen in v1 have changed, e.g. {bad1[:3]}")
    print(f"Freeze v1 results verified unchanged ({sum(e['path'].startswith('results') for e in rec1['files'])} files)")
    files = collect(root)
    entries = []
    for p in files:
        entries.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    rec = {"freeze": "v2", "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "n_files": len(entries),
           "freeze_v1_sha256": sha256(fz1),
           "note": "phase 4 (4a LightGBM, 4b GNN prior, 4b-2 intervals, 4c interaction v1-v3, exploratory crash CV) and H4d; all code",
           "files": entries}
    fz.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    h = sha256(fz)
    with open(root / "results" / "FREEZE_registry.txt", "a", encoding="utf-8") as f:
        f.write(f"FREEZE v2 {rec['time']}  files {len(entries)}  FREEZE_v2.json sha256 {h}\n")
    ro = 0
    for p in files:
        if "results" in p.parts:
            os.chmod(p, stat.S_IREAD)
            ro += 1
    os.chmod(fz, stat.S_IREAD)
    print(f"frozen {len(entries)} files ({ro} result files now read-only); FREEZE_v2.json sha256 {h}")


if __name__ == "__main__":
    main()
