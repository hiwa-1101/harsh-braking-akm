"""Crash data split in time: development years usable now, test years written to a locked folder.

The locked files are counts per segment for the held-out years, with a sha256 in lock.json.
Nothing in steps 1-2 reads them; the final test (step 3) opens them once, after the analysis
plan is registered.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from phase1_panel import crash_points  # root folder

DEV_YEARS = (2016, 2019)
TEST_YEARS = (2020, 2022)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_locked(df: pd.DataFrame, root: Path, name: str, note: str) -> dict:
    d = root / "results" / "step1" / "locked_test"
    d.mkdir(parents=True, exist_ok=True)
    f = d / name
    df.to_csv(f, index=False)
    lock = d / "lock.json"
    reg = json.loads(lock.read_text()) if lock.exists() else {}
    reg[name] = {"sha256": sha256(f), "rows": int(len(df)), "written": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note}
    lock.write_text(json.dumps(reg, indent=2))
    return reg[name]


__all__ = ["crash_points", "write_locked", "DEV_YEARS", "TEST_YEARS"]
