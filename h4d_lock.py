"""
H4d step 1 - build the LOCKED conflict / other crash counts for 2020-2022 (Philadelphia, PennDOT raw files) WITHOUT
printing any count, rate or share, plus the development counts 2016-2019 by the same rule.

  conflict = PennDOT COLLISION_TYPE 1 (rear-end), 4 (angle), 5 (sideswipe, same direction)   [as in step 3e]
  other    = every other code, unknown included
  crashes deduplicated by CRN across the two raw files (2018-2020 overlap); snapped to the drive network <= 20 m
Writes (new folder; frozen folders are not touched):
  results/step4/locked_test/philadelphia_conflict_test.csv   segment, conflict_test, other_test   (+ sha256 in lock.json)
  results/step4/philadelphia_conflict_dev.csv                segment, conflict_dev, other_dev
Prints only file names, hashes and an integrity flag. Refuses to overwrite an existing locked file.
Usage (from D:\\hiwa\\IOT02):   python h4d_lock.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.network import load_projected, snap

ROOT = Path(r"D:\hiwa\IOT02")
CONFLICT = {1, 4, 5}
LAT = ["dec_lat", "latitude", "lat"]
LON = ["dec_long", "dec_lon", "longitude", "lon"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_raw(root):
    frames = []
    for f in sorted((root / "raw" / "crashes" / "philadelphia").glob("*.csv")):
        d = pd.read_csv(f, low_memory=False, encoding="latin-1")
        low = {c.lower(): c for c in d.columns}
        lat = next((low[n] for n in LAT if n in low), None)
        lon = next((low[n] for n in LON if n in low), None)
        pref = lambda n: next((low[c] for c in low if c.startswith(n[:10])), None)  # noqa: E731
        ct, yr = pref("collision_type"), pref("crash_year")
        if not (lat and lon and ct and yr and "crn" in low):
            sys.exit(f"{f.name}: needed columns missing (crn / lat / lon / collision_type / crash_year)")
        frames.append(pd.DataFrame({"crn": d[low["crn"]].astype(str), "year": pd.to_numeric(d[yr], errors="coerce"),
                                    "lat": pd.to_numeric(d[lat], errors="coerce"), "lon": pd.to_numeric(d[lon], errors="coerce"),
                                    "ctype": pd.to_numeric(d[ct], errors="coerce")}))
        print(f"read {f.name}: columns lat={lat}, lon={lon}, collision type={ct}, year={yr}", flush=True)
    c = pd.concat(frames, ignore_index=True).drop_duplicates("crn")
    return c[c["lat"].notna() & c["lon"].notna()]


def counts(c, Gp, tr, label):
    seg, _ = snap(Gp, tr, c["lon"], c["lat"], 20.0)
    c = c.assign(segment=seg).dropna(subset=["segment"])
    k = c["ctype"].isin(CONFLICT)
    return pd.concat([c[k].groupby("segment").size().rename(f"conflict_{label}"),
                      c[~k].groupby("segment").size().rename(f"other_{label}")], axis=1).fillna(0).astype(int)


def main():
    root = ROOT
    out = root / "results" / "step4"
    lockdir = out / "locked_test"
    lockdir.mkdir(parents=True, exist_ok=True)
    ftest = lockdir / "philadelphia_conflict_test.csv"
    if ftest.exists():
        sys.exit("locked file already exists; it is written once (delete nothing: report this message instead)")
    c = read_raw(root)
    Gp, tr = load_projected(root, "philadelphia")
    dev = counts(c[c["year"].between(2016, 2019)], Gp, tr, "dev")
    test = counts(c[c["year"].between(2020, 2022)], Gp, tr, "test")
    dev.rename_axis("segment").reset_index().to_csv(out / "philadelphia_conflict_dev.csv", index=False)
    test.rename_axis("segment").reset_index().to_csv(ftest, index=False)
    lock_f = lockdir / "lock.json"
    reg = json.loads(lock_f.read_text()) if lock_f.exists() else {}
    reg[ftest.name] = {"sha256": sha256(ftest), "written": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                       "note": "PHL PennDOT 2020-2022, conflict (codes 1,4,5) and other crashes per segment, <= 20 m, CRN-deduplicated"}
    lock_f.write_text(json.dumps(reg, indent=2))
    # integrity flag only (no numbers): every test crash is either conflict or other, and years 2020-2022 were found
    ok = set(test.columns) == {"conflict_test", "other_test"} and len(test) > 0
    print(f"dev counts written: {out / 'philadelphia_conflict_dev.csv'}")
    print(f"LOCKED: {ftest.name}  sha256 {reg[ftest.name]['sha256']}")
    print(f"integrity: {'OK' if ok else 'CHECK FAILED'} (no counts are printed by design)")


if __name__ == "__main__":
    main()
