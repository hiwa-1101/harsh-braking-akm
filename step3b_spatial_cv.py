"""
Step 3b - out-of-sample check of hypothesis 4 on DEVELOPMENT crashes (spatial cross-validation).

In-sample LR favours models that fit many weights on the same crashes. The final test is out of sample
(2020-2022), so here the same comparison is made out of sample in space: segments are grouped in
0.02-degree tiles, tiles are split into 5 folds, each crash model is fitted on 4 folds of development
crashes and scored (negative-binomial log likelihood) on the 5th. Road scores come from braking only,
so they carry no crash information.

Crash models compared (all with an intercept):
  M0  basic controls C0 (log AADT + missing flag, log length, road class)
  M1  C0 + OSM features fitted on crashes            ("infrastructure model learned from crash history")
  M2  C0 + psi_2c                                     (braking-derived road effect, driver-adjusted)
  M3  C0 + road_only                                  (same prior, no driver adjustment)
  M4  C0 + raw braking rate
  M5  C1 + psi_2c                                     (does braking add beyond the infrastructure model?)
Reported: out-of-sample log-likelihood gain over M0 (higher = better), per city, definition, crash data;
the share of folds where M2 beats M3, M2 beats M1, M5 beats M1.

Nothing locked is read. Usage (from D:\\hiwa\\IOT02):   python step3b_spatial_cv.py
Output: results\\step3\\spatial_cv.csv, spatial_cv_report.txt
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from step3a_dev_select import segment_scores, controls, micro_controls, z
from eval.crashmodel import nb_fit

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
MODELS = ["M1", "M2", "M3", "M4", "M5"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def nb_ll(y, X, coef, alpha):
    r = 1.0 / alpha
    mu = np.exp(np.clip(X @ coef, -30, 30))
    return float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def standardize(train, test):
    m, s = train.mean(axis=0), train.std(axis=0)
    s[s == 0] = 1.0
    m[0], s[0] = 0.0, 1.0  # intercept
    return (train - m) / s, (test - m) / s


def cv(df, crash_col, rng, k=5):
    y = df[crash_col].to_numpy(float)
    C0 = controls(df)
    C1 = np.column_stack([C0, micro_controls(df)])
    sc = {n: z(df[n]) for n in ("psi_2c", "road_only", "raw")}
    designs = {"M0": C0, "M1": C1, "M2": np.column_stack([C0, sc["psi_2c"]]), "M3": np.column_stack([C0, sc["road_only"]]),
               "M4": np.column_stack([C0, sc["raw"]]), "M5": np.column_stack([C1, sc["psi_2c"]])}
    tiles = (np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str)).to_numpy()
    ut = np.unique(tiles)
    fold_of = dict(zip(ut, rng.permutation(len(ut)) % k))
    fold = np.array([fold_of[t] for t in tiles])
    ll = {m: np.zeros(k) for m in designs}
    for f in range(k):
        tr, te = fold != f, fold == f
        for m, X in designs.items():
            Xtr, Xte = standardize(X[tr], X[te])
            fitm = nb_fit(y[tr], Xtr)
            ll[m][f] = nb_ll(y[te], Xte, fitm["coef"], fitm["alpha"])
    gain = {m: float(ll[m].sum() - ll["M0"].sum()) for m in designs if m != "M0"}
    wins = {"M2>M3": float(np.mean(ll["M2"] > ll["M3"])), "M2>M1": float(np.mean(ll["M2"] > ll["M1"])),
            "M5>M1": float(np.mean(ll["M5"] > ll["M1"])), "M2>M4": float(np.mean(ll["M2"] > ll["M4"]))}
    return gain, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--events", nargs="+", default=["brake_A", "brake_B"])
    ap.add_argument("--repeats", type=int, default=5, help="different random fold assignments")
    a = ap.parse_args()
    root = Path(a.root)
    rows, lines = [], []
    for city in a.cities:
        seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
        dev = pd.read_csv(root / "results" / "step1" / f"{city}_segment_crashes_dev.csv", dtype={"segment": "string"})
        micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
        keep = [c for c in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city", "in_fars_box"] if c in seg]
        for ev in a.events:
            t0 = time.time()
            sc, _ = segment_scores(root, city, ev)
            df = sc.merge(seg[keep], on="segment", how="left").merge(dev, on="segment", how="left").merge(micro, on="segment", how="left")
            for crash_col, flag, label in (("crashes_dev_all", "in_phl_city", "all crashes 2016-19"),
                                           ("fars_dev", "in_fars_box", "fatal FARS 2017-19")):
                if crash_col not in df or flag not in df:
                    continue
                sub = df[(df[flag] == 1) & df["length"].notna()].reset_index(drop=True)
                sub[crash_col] = sub[crash_col].fillna(0)
                G, W = [], []
                for r in range(a.repeats):
                    g, w = cv(sub, crash_col, np.random.default_rng(SEED + r))
                    G.append(g)
                    W.append(w)
                G, W = pd.DataFrame(G), pd.DataFrame(W)
                row = {"city": city, "event": ev, "crashes": label, "n": len(sub), "n_crashes": int(sub[crash_col].sum())}
                row.update({f"gain_{m}": G[m].mean() for m in MODELS})
                row.update({f"gain_{m}_sd": G[m].std() for m in MODELS})
                row.update({f"win_{k}": W[k].mean() for k in W.columns})
                rows.append(row)
                lines.append(f"{city.upper()} {ev} | {label}: n={len(sub):,}, {row['n_crashes']:,} crashes | out-of-sample log-lik gain over basic controls "
                             f"(mean of {a.repeats} fold splits):")
                names = {"M1": "OSM features fitted on crashes", "M2": "psi_2c (braking, driver-adjusted)",
                         "M3": "road_only (no driver adjustment)", "M4": "raw braking rate", "M5": "OSM features + psi_2c"}
                for m in MODELS:
                    lines.append(f"    {m} {names[m]:<34} {row[f'gain_{m}']:+9.1f}  (sd {row[f'gain_{m}_sd']:.1f})")
                lines.append(f"    folds won: psi_2c > road_only {row['win_M2>M3']:.0%}, psi_2c > raw {row['win_M2>M4']:.0%}, "
                             f"psi_2c > OSM-crash model {row['win_M2>M1']:.0%}, OSM + psi_2c > OSM {row['win_M5>M1']:.0%}")
                print("\n".join(lines[-8:]), flush=True)
            log(f"{city} {ev} done in {(time.time() - t0) / 60:.1f} min")
    out = root / "results" / "step3"
    pd.DataFrame(rows).to_csv(out / "spatial_cv.csv", index=False)
    (out / "spatial_cv_report.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"done. report: {out / 'spatial_cv_report.txt'}")


if __name__ == "__main__":
    main()
