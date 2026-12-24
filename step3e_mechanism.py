"""
Step 3e - mechanism test (EXPLORATORY, development crashes only: Philadelphia 2016-2019).

Question: why did braking add nothing beyond the infrastructure model for ALL crashes (H4b)?
Prediction if harsh braking is a surrogate of traffic CONFLICTS: beyond infrastructure, psi_2c should
carry information for conflict-type crashes (rear-end, angle, same-direction sideswipe) and less or none
for other types (pedestrian, fixed object, head-on, non-collision...). Also tested: daytime crashes
(06-21 h, when most CityTrek driving happened) vs night crashes.
Same crash model and controls as steps 3a-3c; in-sample LR of psi_2c over C1 (= OSM infrastructure model)
and 5-fold spatial cross-validation of (C1 + psi_2c) vs C1, 5 fold splits.

Usage (from D:\\hiwa\\IOT02):   python step3e_mechanism.py
Output: results\\step3\\mechanism_report.txt
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from step3a_dev_select import segment_scores, controls, micro_controls, z
from step3b_spatial_cv import nb_ll, standardize
from eval.crashmodel import nb_fit
from data.network import load_projected, snap

ROOT = Path(r"D:\hiwa\IOT02")
SEED = 2026
# PennDOT COLLISION_TYPE codes
CONFLICT = {1, 4, 5}          # rear-end, angle, sideswipe same direction
LAT = ["dec_lat", "latitude", "lat"]
LON = ["dec_long", "dec_lon", "longitude", "lon"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_crashes(root):
    frames = []
    for f in sorted((root / "raw" / "crashes" / "philadelphia").glob("*.csv")):
        d = pd.read_csv(f, low_memory=False, encoding="latin-1")
        low = {c.lower(): c for c in d.columns}
        lat = next((low[n] for n in LAT if n in low), None)
        lon = next((low[n] for n in LON if n in low), None)
        def pref(*names):  # shapefile exports cut column names to 10 letters (COLLISION_, HOUR_OF_DA)
            for n in names:
                hit = next((low[c] for c in low if c.startswith(n[:10])), None)
                if hit:
                    return hit
            return None
        ct = pref("collision_type")
        hr = pref("hour_of_day")
        tod = pref("time_of_day") if hr is None else None
        yr = pref("crash_year")
        if not (lat and lon and ct and yr):
            log(f"{f.name}: needed columns missing (lat/lon/collision_type/year); columns: {list(d.columns)[:50]}")
            continue
        if hr:
            h = pd.to_numeric(d[hr], errors="coerce")
        elif tod:
            h = pd.to_numeric(d[tod], errors="coerce") // 100
        else:
            h = pd.Series(np.nan, index=d.index)
        h = h.where(h.between(0, 23))  # 99 = unknown
        log(f"{f.name}: coordinates {lat}/{lon}, collision type {ct}, hour {hr or tod}, year {yr}")
        frames.append(pd.DataFrame({"crn": d[low["crn"]].astype(str) if "crn" in low else f.stem + d.index.astype(str),
                                    "year": pd.to_numeric(d[yr], errors="coerce"),
                                    "lat": pd.to_numeric(d[lat], errors="coerce"), "lon": pd.to_numeric(d[lon], errors="coerce"),
                                    "ctype": pd.to_numeric(d[ct], errors="coerce"), "hour": h}))
    c = pd.concat(frames, ignore_index=True).drop_duplicates("crn")
    c = c[c["year"].between(2016, 2019) & c["lat"].notna() & c["lon"].notna()]
    return c


def evaluate(df, ycol, rng, splits=5, k=5):
    y = df[ycol].to_numpy(float)
    C1 = np.column_stack([controls(df), micro_controls(df)])
    X5 = np.column_stack([C1, z(df["psi_2c"])])
    b, m = nb_fit(y, C1), nb_fit(y, X5)
    lr, irr = 2 * (m["loglik"] - b["loglik"]), float(np.exp(m["coef"][-1]))
    tiles = (np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str)).to_numpy()
    ut = np.unique(tiles)
    gains, wins = [], []
    for r in range(splits):
        fold_of = dict(zip(ut, np.random.default_rng(SEED + r).permutation(len(ut)) % k))
        fold = np.array([fold_of[t] for t in tiles])
        l1 = l5 = 0.0
        w = []
        for f in range(k):
            tr, te = fold != f, fold == f
            a, bte = standardize(C1[tr], C1[te])
            f1 = nb_fit(y[tr], a)
            v1 = nb_ll(y[te], bte, f1["coef"], f1["alpha"])
            a5, b5 = standardize(X5[tr], X5[te])
            f5 = nb_fit(y[tr], a5)
            v5 = nb_ll(y[te], b5, f5["coef"], f5["alpha"])
            l1, l5 = l1 + v1, l5 + v5
            w.append(v5 > v1)
        gains.append(l5 - l1)
        wins.append(np.mean(w))
    return lr, irr, float(np.mean(gains)), float(np.std(gains)), float(np.mean(wins))


def main():
    root = ROOT
    rng = np.random.default_rng(SEED)
    c = read_crashes(root)
    log(f"development crashes 2016-2019 with type: {len(c):,}; conflict types {c.ctype.isin(CONFLICT).mean():.0%}")
    Gp, tr = load_projected(root, "philadelphia")
    seg_id, _ = snap(Gp, tr, c["lon"], c["lat"], 20.0)
    c["segment"] = seg_id
    c = c[c["segment"].notna()]
    groups = {"conflict types (rear-end, angle, same-dir sideswipe)": c.ctype.isin(CONFLICT),
              "other types": ~c.ctype.isin(CONFLICT),
              "daytime 06-21 h": c.hour.between(6, 20),
              "night 21-06 h": c.hour.notna() & ~c.hour.between(6, 20)}
    seg = pd.read_csv(root / "results" / "phase1" / "philadelphia_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    keep = ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"]
    micro = pd.read_csv(root / "results" / "phase2c" / "philadelphia_segment_features.csv", dtype={"segment": "string"})
    lines = []
    for ev in ("brake_A", "brake_B"):
        sc, _ = segment_scores(root, "philadelphia", ev)
        base = sc.merge(seg[keep], on="segment", how="left").merge(micro, on="segment", how="left")
        base = base[(base.in_phl_city == 1) & base["length"].notna()].reset_index(drop=True)
        for g, mask in groups.items():
            cnt = c[mask].groupby("segment").size().rename("y")
            df = base.merge(cnt, left_on="segment", right_index=True, how="left")
            df["y"] = df["y"].fillna(0)
            lr, irr, gain, gsd, win = evaluate(df, "y", rng)
            lines.append(f"{ev} | {g}: {int(df.y.sum()):,} crashes on {len(df):,} segments | beyond OSM infrastructure: in-sample LR {lr:6.1f}, "
                         f"IRR/sd {irr:.3f} | spatial CV gain {gain:+.1f} (sd {gsd:.1f}), folds won {win:.0%}")
            print(lines[-1], flush=True)
    out = root / "results" / "step3" / "mechanism_report.txt"
    out.write_text("EXPLORATORY (development crashes 2016-2019 only)\n" + "\n".join(lines), encoding="utf-8")
    log(f"done. report: {out}")


if __name__ == "__main__":
    main()
