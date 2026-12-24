"""
Step 3a - choose the version of the road effect for hypothesis 4 on DEVELOPMENT crashes only.

Nothing in results\\step1\\locked_test is read. Development crashes: Philadelphia 2016-2019 (all police-
reported, city only) and FARS 2017-2019 (fatal, study boxes). For each city and braking definition
(A primary, B sensitivity) it fits, on the same cells and with the phase-2c penalties:
  raw        log((events + 0.5) / km) per segment                        (no model)
  road_only  same prior and shrinkage as 2c, driver effects forced to 0   (the fair competitor)
  psi_2c     phase-2c road effect (features + network prior)
  psi_np     NPMLE posterior mean (feature location)
  psi_ens    mean of standardized psi_2c and psi_np
and scores each against development crashes per segment with a negative-binomial model:
  crashes ~ controls [log AADT + missing flag, log length, road class] + score (standardized)
Two control sets: C0 = log AADT + missing flag, log length, road class; C1 = C0 + the OSM features
(signals, stop, give-way, crossings, rail, junction size, sinuosity, max speed, lanes), so a score must
add information beyond the infrastructure itself. psi_2c is also split into prior_2c (what the features
predict about braking) and resid_2c (what the braking data add beyond them).
Metrics: LR chi2 of the score over the controls; IRR per SD; share of crashes captured by the top 1% and
5% of segments ranked by the fitted crash rate (controls + score vs controls only); precision@100;
paired spatial block bootstrap (0.02 deg tiles) of LR(psi_2c) - LR(road_only) under C1.

Selection rule (written here before any test data is opened): the primary score for the final test is
the driver-adjusted version (psi_2c, psi_np, psi_ens) with the largest mean LR chi2 under the full controls
C1 over Philadelphia all-crash development data for definitions A and B. Ties within 1 LR point -> psi_2c (simplest).

Usage (from D:\\hiwa\\IOT02):   python step3a_dev_select.py
Outputs: results\\step3\\dev_selection.csv, dev_selection_report.txt
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from step2_phase2b import build_cells
from step2c_phase2c import np_shares
from features.segments import feature_matrix, laplacian, road_class
from features.micro import feature_matrix_micro
from models.akm import fit
from eval.crashmodel import nb_fit, precision_at_k, spearman

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
SCORES = ["raw", "road_only", "psi_2c", "prior_2c", "resid_2c", "psi_np", "psi_ens"]
KS = (50, 100, 200)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-12)


def hp_from_2c(root, city):
    g = pd.read_csv(root / "results" / "phase2c" / f"{city}_brake_A_penalty_grid.csv")
    g = g[g.fam == "2c"].sort_values("dev").iloc[0]
    return float(g.tau0), float(g.taug)


def segment_scores(root, city, event):
    c, seg_tab = build_cells(root, city, event, 20.0)
    d, drivers = pd.factorize(c["driver_id"])
    s, segs = pd.factorize(c["segment"])
    d, s = d.astype(np.int64), s.astype(np.int64)
    nD, nS = len(drivers), len(segs)
    km = c["metres"].to_numpy() / 1000
    y = c["y"].to_numpy().astype(float)
    Z = c[["peak"]].to_numpy().astype(float)
    _, _, info = feature_matrix(pd.Index(segs), seg_tab)
    L = laplacian(pd.Index(segs), info)
    X, _, _, _, _ = feature_matrix_micro(pd.Index(segs), seg_tab, root / "results" / "phase2c" / f"{city}_segment_features.csv")
    tau0, taug = hp_from_2c(root, city)
    F = fit(d, s, km, y, nD, nS, Z=Z, X=X, L=L, tau0=tau0, taug=taug)
    R = fit(d, s, km, y, nD, nS, Z=Z, X=X, L=L, tau0=tau0, taug=taug, lam_a=1e8)  # driver effects held at 0
    npr = np_shares(F, d, s, km, y, Z, X, nD, nS)
    yj, kj = np.bincount(s, y, nS), np.bincount(s, km, nS)
    ndrv = c.groupby(s)["driver_id"].nunique().reindex(range(nS)).to_numpy()
    out = pd.DataFrame({"segment": segs, "km_driven": kj, "drivers": ndrv,
                        "raw": np.log((yj + 0.5) / kj), "road_only": R.psi, "psi_2c": F.psi, "psi_np": npr["psi_np"]})
    out["psi_ens"] = 0.5 * (z(out.psi_2c) + z(out.psi_np))
    out["prior_2c"] = X @ F.gamma            # what the road's features predict about braking
    out["resid_2c"] = out["psi_2c"] - out["prior_2c"]  # what the braking data add beyond the features
    return out, (tau0, taug)


def micro_controls(df):
    m = pd.DataFrame(index=df.index)
    for c, src in (("signal_any", "n_signals"), ("stop_any", "n_stop"), ("giveway_any", "n_give_way"),
                   ("crossing_any", "n_crossing"), ("rail_any", "n_rail")):
        m[c] = (df[src].fillna(0) > 0).astype(float)
    m["log_signals"] = np.log1p(df["n_signals"].fillna(0))
    m["log_crossings"] = np.log1p(df["n_crossing"].fillna(0))
    m["deg_max"] = df["deg_max"].fillna(2).clip(1, 6)
    m["log_sinuosity"] = np.log(df["sinuosity"].fillna(1).clip(1, 5))
    ms, ln = df["maxspeed_kmh"], df["lanes_n"]
    m["maxspeed_missing"], m["maxspeed"] = ms.isna().astype(float), ms.fillna(ms.median() if ms.notna().any() else 50)
    m["lanes_missing"], m["lanes"] = ln.isna().astype(float), ln.fillna(ln.median() if ln.notna().any() else 1).clip(1, 8)
    m = m.loc[:, m.std() > 0]
    return m.to_numpy(float)


def capture(pred_rate, crashes, frac):
    """Share of all crashes that fall in the top `frac` of segments ranked by predicted crash rate."""
    k = max(1, int(round(frac * len(pred_rate))))
    top = np.argsort(-pred_rate, kind="stable")[:k]
    return float(crashes[top].sum() / max(crashes.sum(), 1))


def controls(seg):
    cls = seg["highway"].map(road_class).fillna("other")
    D = pd.get_dummies(cls, prefix="c").astype(float)
    D = D.loc[:, D.sum() >= 30]
    D = D.iloc[:, 1:] if D.shape[1] > 1 else D.iloc[:, :0]
    aadt = seg["aadt"].astype(float)
    la = np.log1p(aadt)
    C = pd.concat([pd.Series(1.0, index=seg.index, name="const"),
                   np.log(seg["length"].astype(float).clip(lower=5)).rename("log_len"),
                   la.fillna(la.median()).rename("log_aadt"), aadt.isna().astype(float).rename("aadt_missing"), D], axis=1)
    return C.to_numpy(float)


def evaluate(df, crash_col, rng, nboot):
    y = df[crash_col].to_numpy(float)
    length_km = (df["length"].to_numpy(float) / 1000).clip(min=0.05)
    rate = y / length_km
    sets = {"C0": controls(df), "C1": np.column_stack([controls(df), micro_controls(df)])}
    rows = {}
    for cname, C in sets.items():
        base = nb_fit(y, C)
        for sc in SCORES:
            x = z(df[sc])
            m = nb_fit(y, np.column_stack([C, x]))
            r = rows.setdefault(sc, {})
            r[f"LR_{cname}"] = 2 * (m["loglik"] - base["loglik"])
            r[f"IRR_{cname}"] = float(np.exp(m["coef"][-1]))
            for f in (0.01, 0.05):
                r[f"cap{int(f * 100)}_{cname}"] = capture(m["mu"] / length_km, y, f)
                r[f"cap{int(f * 100)}_{cname}_controls"] = capture(base["mu"] / length_km, y, f)
            if cname == "C1":
                r["P@100_C1"] = precision_at_k(m["mu"] / length_km, rate, 100)
                r["P@100_C1_controls"] = precision_at_k(base["mu"] / length_km, rate, 100)
    # paired spatial block bootstrap: LR(psi_2c) - LR(road_only) under the full controls C1
    if nboot > 0:
        tiles = (np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_"
                 + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str)).to_numpy()
        ut = np.unique(tiles)
        by = {t: np.where(tiles == t)[0] for t in ut}
        C = sets["C1"]
        xa, xb = z(df["psi_2c"]), z(df["road_only"])
        dl = []
        for _ in range(nboot):
            idx = np.concatenate([by[t] for t in rng.choice(ut, len(ut), replace=True)])
            Cb, yb = C[idx], y[idx]
            keep = Cb.std(axis=0) > 0
            keep[0] = True
            Cb = Cb[:, keep]
            la = nb_fit(yb, np.column_stack([Cb, xa[idx]]))["loglik"]
            lb = nb_fit(yb, np.column_stack([Cb, xb[idx]]))["loglik"]
            dl.append(2 * (la - lb))
        dl = np.array(dl)
        rows["psi_2c"]["dLR_vs_road_only_C1"] = float(np.mean(dl))
        rows["psi_2c"]["dLR_CI"] = f"[{np.percentile(dl, 2.5):+.1f}, {np.percentile(dl, 97.5):+.1f}]"
        rows["psi_2c"]["dLR_share_positive"] = float(np.mean(dl > 0))
    return rows, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--events", nargs="+", default=["brake_A", "brake_B"])
    ap.add_argument("--boot", type=int, default=100)
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(SEED)
    out = root / "results" / "step3"
    out.mkdir(parents=True, exist_ok=True)
    allrows, lines = [], []
    for city in a.cities:
        seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
        dev = pd.read_csv(root / "results" / "step1" / f"{city}_segment_crashes_dev.csv", dtype={"segment": "string"})
        for ev in a.events:
            t0 = time.time()
            sc, hp = segment_scores(root, city, ev)
            keep = [c for c in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city", "in_fars_box"] if c in seg]
            micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
            df = (sc.merge(seg[keep], on="segment", how="left").merge(dev, on="segment", how="left")
                  .merge(micro, on="segment", how="left"))
            for crash_col, flag, label in (("crashes_dev_all", "in_phl_city", "all crashes 2016-19, city"),
                                           ("fars_dev", "in_fars_box", "fatal FARS 2017-19, box")):
                if crash_col not in df or flag not in df:
                    continue
                for stratum, cond in (("all driven", df[flag] == 1), (">=5 drivers", (df[flag] == 1) & (df.drivers >= 5))):
                    sub = df[cond & df["length"].notna()].reset_index(drop=True)
                    sub[crash_col] = sub[crash_col].fillna(0)
                    if len(sub) < 300 or sub[crash_col].sum() < 30:
                        continue
                    nb = a.boot if (crash_col == "crashes_dev_all" or stratum != "all driven") else 0  # 85k-segment FARS sets: no bootstrap
                    rows, _ = evaluate(sub, crash_col, rng, nb)
                    lines.append(f"{city.upper()} {ev} | {label} | {stratum}: n={len(sub):,} segments, {int(sub[crash_col].sum()):,} crashes")
                    for k, r in rows.items():
                        allrows.append({"city": city, "event": ev, "crashes": label, "stratum": stratum, "score": k, **r})
                        extra = (f" | psi_2c - road_only (C1): dLR {r['dLR_vs_road_only_C1']:+.1f} {r['dLR_CI']}, "
                                 f"positive in {r['dLR_share_positive']:.0%} of resamples") if "dLR_CI" in r else ""
                        lines.append(f"    {k:<10} basic controls: LR {r['LR_C0']:7.1f} IRR {r['IRR_C0']:.2f} | + OSM features: "
                                     f"LR {r['LR_C1']:7.1f} IRR {r['IRR_C1']:.2f} | top-5% capture {r['cap5_C1']:.1%} "
                                     f"(controls {r['cap5_C1_controls']:.1%}), top-1% {r['cap1_C1']:.1%} ({r['cap1_C1_controls']:.1%})"
                                     f" | P@100 {r['P@100_C1']:.2f} ({r['P@100_C1_controls']:.2f}){extra}")
                    print("\n".join(lines[-(len(rows) + 1):]), flush=True)
            log(f"{city} {ev} done in {(time.time() - t0) / 60:.1f} min (penalties tau0={hp[0]:g}, tau_g={hp[1]:g})")
    R = pd.DataFrame(allrows)
    R.to_csv(out / "dev_selection.csv", index=False)
    sel = R[(R.city == "philadelphia") & (R.crashes.str.startswith("all")) & (R.stratum == "all driven")
            & R.score.isin(["psi_2c", "psi_np", "psi_ens"])].groupby("score")["LR_C1"].mean().sort_values(ascending=False)
    if len(sel):
        best = sel.index[0]
        if best != "psi_2c" and "psi_2c" in sel and sel[best] - sel["psi_2c"] < 1.0:
            best = "psi_2c"
        lines.append("")
        lines.append("SELECTION (mean LR with full controls, Philadelphia all-crash dev, A and B): " + ", ".join(f"{k} {v:.1f}" for k, v in sel.items()))
        lines.append(f"PRIMARY SCORE FOR THE FINAL TEST: {best}")
    (out / "dev_selection_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-3:]))
    log(f"done. report: {out / 'dev_selection_report.txt'}")


if __name__ == "__main__":
    main()
