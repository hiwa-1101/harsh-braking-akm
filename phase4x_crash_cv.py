"""
Phase 4 exploratory check (secondary; development crashes only; nothing locked is read; frozen results only read):
does the better braking model of 4b (GNN prior) also give a better crash-risk map than 2c?

Like-for-like: psi_2c_torch and psi_gnn both come from results/phase4/4b_<city>_<event>_segments.csv.gz, i.e. both
fitted on the SAME 80% training cells (so neither has an exposure advantage). Same design as step 3b:
segments in 0.02-degree tiles, 5 spatial folds, negative-binomial crash models, out-of-sample log-likelihood,
5 different fold assignments.
  M0   basic controls C0 (log AADT + missing flag, log length, road class)
  P2c  C0 + psi_2c          PG   C0 + psi_gnn
  O2c  C1 + psi_2c          OG   C1 + psi_gnn        (C1 = C0 + OSM micro features: "beyond infrastructure")
Reported: gain over M0, the GNN - 2c difference, and the share of folds where GNN beats 2c.
Label: EXPLORATORY. No registered criterion; it cannot change any registered result.

Usage (from D:\\hiwa\\IOT02):   python phase4x_crash_cv.py
Output: results\\phase4\\4x_crash_cv.csv, phase4x_crash_cv_report.txt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from step3a_dev_select import controls, micro_controls, z
from step3b_spatial_cv import nb_ll, standardize
from eval.crashmodel import nb_fit

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def cv(df, crash_col, rng, k=5):
    y = df[crash_col].to_numpy(float)
    C0 = controls(df)
    C1 = np.column_stack([C0, micro_controls(df)])
    a, g = z(df["psi_2c_torch"]), z(df["psi_gnn"])
    designs = {"M0": C0, "P2c": np.column_stack([C0, a]), "PG": np.column_stack([C0, g]),
               "O2c": np.column_stack([C1, a]), "OG": np.column_stack([C1, g])}
    tiles = (np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_"
             + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str)).to_numpy()
    ut = np.unique(tiles)
    fold_of = dict(zip(ut, rng.permutation(len(ut)) % k))
    fold = np.array([fold_of[t] for t in tiles])
    ll = {m: np.zeros(k) for m in designs}
    for f in range(k):
        tr, te = fold != f, fold == f
        for m, X in designs.items():
            Xtr, Xte = standardize(X[tr], X[te])
            fm = nb_fit(y[tr], Xtr)
            ll[m][f] = nb_ll(y[te], Xte, fm["coef"], fm["alpha"])
    return ll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--events", nargs="+", default=["brake_A", "brake_B"])
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    lines = ["EXPLORATORY (development crashes only; not registered; cannot change any registered result)",
             "psi_2c and psi_gnn both from the 4b fits on the same 80% training cells", ""]
    for city in a.cities:
        seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
        dev = pd.read_csv(root / "results" / "step1" / f"{city}_segment_crashes_dev.csv", dtype={"segment": "string"})
        micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
        keep = [c for c in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city", "in_fars_box"] if c in seg]
        for ev in a.events:
            t0 = time.time()
            sc = pd.read_csv(root / "results" / "phase4" / f"4b_{city}_{ev}_segments.csv.gz", dtype={"segment": "string"})
            df = sc.merge(seg[keep], on="segment", how="left").merge(dev, on="segment", how="left").merge(micro, on="segment", how="left")
            for crash_col, flag, label in (("crashes_dev_all", "in_phl_city", "all crashes 2016-19"),
                                           ("fars_dev", "in_fars_box", "fatal FARS 2017-19")):
                if crash_col not in df or flag not in df:
                    continue
                sub = df[(df[flag] == 1) & df["length"].notna() & df["mid_lon"].notna()].reset_index(drop=True)
                sub[crash_col] = sub[crash_col].fillna(0)
                if sub[crash_col].sum() < 20:
                    continue
                L = [cv(sub, crash_col, np.random.default_rng(SEED + r)) for r in range(a.repeats)]
                tot = {m: np.array([l[m].sum() for l in L]) for m in L[0]}
                gain = {m: float((tot[m] - tot["M0"]).mean()) for m in tot if m != "M0"}
                d_c0 = tot["PG"] - tot["P2c"]
                d_c1 = tot["OG"] - tot["O2c"]
                w_c0 = float(np.mean(np.concatenate([l["PG"] > l["P2c"] for l in L])))
                w_c1 = float(np.mean(np.concatenate([l["OG"] > l["O2c"] for l in L])))
                rows.append(dict(city=city, event=ev, crashes=label, n=len(sub), n_crashes=int(sub[crash_col].sum()),
                                 **{f"gain_{m}": v for m, v in gain.items()},
                                 diff_basic=d_c0.mean(), diff_basic_sd=d_c0.std(), win_basic=w_c0,
                                 diff_osm=d_c1.mean(), diff_osm_sd=d_c1.std(), win_osm=w_c1))
                lines += [f"{city.upper()} {ev} | {label}: n={len(sub):,}, {int(sub[crash_col].sum()):,} crashes "
                          f"(out-of-sample log-lik gain over basic controls, mean of {a.repeats} fold splits)",
                          f"    basic controls: psi_2c {gain['P2c']:+8.1f} | psi_gnn {gain['PG']:+8.1f} | GNN - 2c {d_c0.mean():+6.1f} "
                          f"(sd {d_c0.std():.1f}); folds GNN > 2c {w_c0:.0%}",
                          f"    + OSM features: psi_2c {gain['O2c']:+8.1f} | psi_gnn {gain['OG']:+8.1f} | GNN - 2c {d_c1.mean():+6.1f} "
                          f"(sd {d_c1.std():.1f}); folds GNN > 2c {w_c1:.0%}"]
                print("\n".join(lines[-3:]), flush=True)
            log(f"{city} {ev} done in {(time.time() - t0) / 60:.1f} min")
    out = root / "results" / "phase4"
    pd.DataFrame(rows).to_csv(out / "4x_crash_cv.csv", index=False)
    (out / "phase4x_crash_cv_report.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"done. report: {out / 'phase4x_crash_cv_report.txt'}")


if __name__ == "__main__":
    main()
