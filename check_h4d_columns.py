"""
Blind check for H4d: prints ONLY column names and the list of years present - no counts, no rates, no crash numbers.
  1. locked test files (results/step1/locked_test/*.csv): header only (nrows=0)
  2. raw Philadelphia crash files (raw/crashes/philadelphia/*.csv): header, which column holds the collision type,
     and which crash years exist (sorted list of distinct years; not how many crashes per year)
  3. FARS test files: header only (FARS codes the manner of collision in other tables, so it is usually absent here)
Usage (from D:\\hiwa\\IOT02):   python check_h4d_columns.py
"""
from pathlib import Path

import pandas as pd

root = Path(r"D:\hiwa\IOT02")

print("1. LOCKED TEST FILES (header only)")
for f in sorted((root / "results" / "step1" / "locked_test").glob("*.csv")):
    print(f"   {f.name}: {list(pd.read_csv(f, nrows=0).columns)}")

print("\n2. RAW PHILADELPHIA CRASH FILES")
for f in sorted((root / "raw" / "crashes" / "philadelphia").glob("*.csv")):
    cols = list(pd.read_csv(f, nrows=0, encoding="latin-1").columns)
    low = {c.lower(): c for c in cols}
    ct = next((low[c] for c in low if c.startswith("collision_"[:10])), None)
    yr = next((low[c] for c in low if c.startswith("crash_year"[:10])), None)
    years = "n/a"
    if yr:
        y = pd.read_csv(f, usecols=[yr], encoding="latin-1")[yr]
        years = sorted(pd.to_numeric(y, errors="coerce").dropna().astype(int).unique().tolist())
    print(f"   {f.name}: {len(cols)} columns; collision-type column: {ct}; year column: {yr}; years present: {years}")

print("\n3. FARS TEST FILES (header only)")
for f in sorted((root / "raw" / "crashes" / "fars_test").glob("*.csv")):
    cols = list(pd.read_csv(f, nrows=0, encoding="latin-1").columns)
    hit = [c for c in cols if any(k in c.lower() for k in ("man_coll", "collision", "harm_ev"))]
    print(f"   {f.name}: {len(cols)} columns; collision-related columns: {hit}")
