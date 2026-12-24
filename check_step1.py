"""
Step 1, check 1 - facts the step-1 design depends on (read-only, writes nothing but a text report).

  1. CityTrek: date range of the trips (overall, per city, per year) and the timestamp format
     -> is the 2020-2022 crash test period after the driving? can we read local hour of day?
  2. Philadelphia crashes: unique crashes per year (CRN de-duplicated), dev 2016-2019 vs test 2020-2022
     -> descriptive counts only; no link to any model output
  3. STRIDE: which files and columns it has -> IMU only, or also GPS speed?

Usage (from D:\\hiwa\\IOT02):   python check_step1.py
Report: results\\step1\\check_step1.txt
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

from phase1_panel import crash_points  # same folder

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\hiwa\IOT02")
lines: list[str] = []


def out(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


# 1 -------------------------------------------------------------------- CityTrek dates
ct = ROOT / "raw" / "citytrek14k"
summ = pd.read_csv(ct / "summary_to_publish.csv")
summ["date"] = pd.to_datetime(summ["date"], errors="coerce")
out("== 1. CityTrek trip dates ==")
out(f"all trips: {summ['date'].min():%Y-%m-%d} .. {summ['date'].max():%Y-%m-%d}  ({summ['date'].isna().sum()} without a date)")
for c, g in summ.groupby("city"):
    out(f"  {c}: {g['date'].min():%Y-%m-%d} .. {g['date'].max():%Y-%m-%d}, {len(g)} trips, {g['driver_id'].nunique()} drivers")
out("trips per year: " + ", ".join(f"{int(y)}={n}" for y, n in summ['date'].dt.year.value_counts().sort_index().items()))
traj = ct / "trajectories_to_publish.csv" / "trajectories_to_publish.csv"
if not traj.exists():
    traj = ct / "trajectories_to_publish.csv"
head = pd.read_csv(traj, nrows=3, usecols=["trip_id", "timestamp"])
out("timestamp examples: " + " | ".join(head["timestamp"].astype(str)))

# 2 -------------------------------------------------------------------- Philadelphia crash years
out()
out("== 2. Philadelphia crashes per year (unique CRN) ==")
c = crash_points(sorted((ROOT / "raw" / "crashes" / "philadelphia").glob("*.csv")))
yr = c["year"].value_counts(dropna=False).sort_index()
out("per year: " + ", ".join(f"{'missing' if pd.isna(y) else int(y)}={n:,}" for y, n in yr.items()))
dev = c["year"].between(2016, 2019).sum()
test = c["year"].between(2020, 2022).sum()
out(f"dev 2016-2019: {dev:,}   test 2020-2022: {test:,}   other/missing: {len(c) - dev - test:,}")

# 3 -------------------------------------------------------------------- STRIDE contents
out()
out("== 3. STRIDE files and columns ==")
sdir = ROOT / "raw" / "smartphone_road_safety"
files = [p for p in sdir.rglob("*") if p.is_file()] if sdir.exists() else []
out(f"{len(files)} files under {sdir}")
ext = pd.Series([p.suffix.lower() for p in files]).value_counts()
out("by type: " + ", ".join(f"{e or '(none)'}={n}" for e, n in ext.items()))
shown = 0
for p in sorted(files, key=lambda q: q.stat().st_size, reverse=True):
    if shown >= 4:
        break
    try:
        if p.suffix.lower() in (".csv", ".txt"):
            h = pd.read_csv(p, nrows=2)
            out(f"  {p.relative_to(sdir)} ({p.stat().st_size / 1e6:.1f} MB): columns {list(h.columns)[:25]}")
            shown += 1
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".csv")]
                out(f"  {p.relative_to(sdir)}: {len(z.namelist())} entries, {len(names)} csv")
                if names:
                    with z.open(names[0]) as fh:
                        h = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), nrows=2)
                    out(f"    first csv {names[0]}: columns {list(h.columns)[:25]}")
            shown += 1
    except Exception as e:  # noqa: BLE001
        out(f"  {p.name}: could not read ({type(e).__name__})")

rep = ROOT / "results" / "step1"
rep.mkdir(parents=True, exist_ok=True)
(rep / "check_step1.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nreport: {rep / 'check_step1.txt'}")
