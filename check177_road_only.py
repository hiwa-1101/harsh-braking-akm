"""
Command 177 - did the road-only competitor of H4a converge? (EXPLORATORY, development data only)

Reads braking cells and Philadelphia development crashes (2016-2019). It never opens a locked_test
folder and changes no existing file. Writes one new file: results\\check177\\check177_report.txt

Road-only was fitted in step3a with lam_a = 1e8. This script compares, for definitions A and B:
  psi_paper    two-way model, exactly as in the paper
  road_paper   road-only, exactly as in the paper (lam_a = 1e8)
  psi_tight    two-way model, stricter stopping rule
  road_tight   road-only with the driver effects REMOVED from the model, stricter stopping rule
  prior_*      X gamma only (what the road features predict about braking)

Usage (from D:\\hiwa\\IOT02):   python check177_road_only.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

import models.akm as M
from eval.crashmodel import nb_fit
from features.micro import feature_matrix_micro
from features.segments import feature_matrix, laplacian
from step2_phase2b import build_cells
from step3a_dev_select import controls, hp_from_2c, micro_controls, z

CITY = "philadelphia"
INFO = {}
TIGHT = {"on": False}
_minimize = M.minimize


def recording_minimize(fun, x0, **kw):
    if TIGHT["on"]:
        kw["options"] = {"maxiter": 40000, "maxfun": 80000, "ftol": 1e-12, "gtol": 1e-4, "maxcor": 20}
    r = _minimize(fun, x0, **kw)
    INFO.update(iterations=int(r.nit), objective=float(r.fun), max_gradient=float(np.abs(r.jac).max()),
                success=bool(r.success), message=str(r.message))
    return r


M.minimize = recording_minimize


def scaled(X):
    X = np.asarray(X, float)
    m, s = X.mean(axis=0), X.std(axis=0)
    s[s == 0] = 1.0
    m[0], s[0] = 0.0, 1.0
    return (X - m) / s


def nb_ll(y, mu, a):
    r = 1.0 / a
    return float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def cv_ll(y, X, fold):
    out = 0.0
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        f = nb_fit(y[tr], X[tr])
        out += nb_ll(y[te], np.exp(np.clip(X[te] @ f["coef"], -30, 30)), f["alpha"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    root = Path(ap.parse_args().root)
    out = root / "results" / "check177"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["CHECK 177 - road-only convergence (exploratory, development data only)"]

    def say(t):
        print(t, flush=True)
        lines.append(t)

    seg = pd.read_csv(root / "results" / "phase1" / f"{CITY}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    dev = pd.read_csv(root / "results" / "step1" / f"{CITY}_segment_crashes_dev.csv", dtype={"segment": "string"})
    micro_f = root / "results" / "phase2c" / f"{CITY}_segment_features.csv"
    micro = pd.read_csv(micro_f, dtype={"segment": "string"})
    keep = [c for c in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"] if c in seg]

    for ev in ("brake_A", "brake_B"):
        say(f"\n===== {CITY} {ev} =====")
        c, seg_tab = build_cells(root, CITY, ev, 20.0)
        d, drivers = pd.factorize(c["driver_id"])
        s, segs = pd.factorize(c["segment"])
        d, s = d.astype(np.int64), s.astype(np.int64)
        nD, nS = len(drivers), len(segs)
        km, y = c["metres"].to_numpy() / 1000, c["y"].to_numpy().astype(float)
        _, _, info = feature_matrix(pd.Index(segs), seg_tab)
        L = laplacian(pd.Index(segs), info)
        X = feature_matrix_micro(pd.Index(segs), seg_tab, micro_f)[0]
        tau0, taug = hp_from_2c(root, CITY)
        kw = dict(Z=c[["peak"]].to_numpy().astype(float), X=X, L=L, tau0=tau0, taug=taug)
        none = np.zeros(len(y), np.int64)
        jobs = {"psi_paper": (False, d, nD, 1.0), "road_paper": (False, d, nD, 1e8),
                "psi_tight": (True, d, nD, 1.0), "road_tight": (True, none, 1, 1.0)}
        sc = pd.DataFrame({"segment": segs})
        yj, kj = np.bincount(s, y, nS), np.bincount(s, km, nS)
        sc["km_driven"], sc["raw"] = kj, np.log((yj + 0.5) / kj)
        say("1) FITS")
        for name, (tight, dd, n, lam) in jobs.items():
            t0 = time.time()
            TIGHT["on"] = tight
            F = M.fit(dd, s, km, y, n, nS, lam_a=lam, **kw)
            sc[name], sc["prior_" + name] = F.psi, X @ F.gamma
            say(f"   {name:<11} objective {INFO['objective']:12.2f} | max gradient {INFO['max_gradient']:9.3g} | iterations {INFO['iterations']:6d} | "
                f"success {INFO['success']} | sd {F.psi.std():.3f} | {(time.time() - t0) / 60:.1f} min | {INFO['message']}")
        say(f"   correlation road_paper vs road_tight {np.corrcoef(sc.road_paper, sc.road_tight)[0, 1]:.4f}; "
            f"psi_paper vs psi_tight {np.corrcoef(sc.psi_paper, sc.psi_tight)[0, 1]:.4f}; "
            f"psi_tight vs road_tight {np.corrcoef(sc.psi_tight, sc.road_tight)[0, 1]:.4f}")

        say("2) TOP DECILE (segments with at least 0.5 km)")
        t = sc[sc.km_driven >= 0.5]
        top = {k: t[k].rank(pct=True) > 0.9 for k in ("raw", "psi_tight", "road_tight", "psi_paper")}
        for a, b in (("raw", "psi_paper"), ("raw", "psi_tight"), ("raw", "road_tight"), ("road_tight", "psi_tight")):
            say(f"   {a} -> {b}: {100 * (1 - (top[a] & top[b]).sum() / top[a].sum()):.1f}% leave the top decile; "
                f"Spearman {t[a].corr(t[b], method='spearman'):.3f}")

        df = (sc.merge(seg[keep], on="segment", how="left").merge(dev, on="segment", how="left").merge(micro, on="segment", how="left"))
        df = df[(df["in_phl_city"] == 1) & df["length"].notna()].reset_index(drop=True)
        yc = df["crashes_dev_all"].fillna(0).to_numpy(float)
        C0 = controls(df)
        C1 = np.column_stack([C0, micro_controls(df)])
        tiles = pd.factorize(np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_"
                             + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str))[0]
        folds = [np.random.default_rng(2026 + r).integers(0, 5, tiles.max() + 1)[tiles] for r in range(5)]
        names = ["raw", "road_paper", "road_tight", "psi_paper", "psi_tight", "prior_psi_tight", "prior_road_tight"]
        say(f"3) DEVELOPMENT CRASHES 2016-2019: {len(df):,} segments, {int(yc.sum()):,} crashes")
        say("   out-of-sample log-likelihood gain in spatial cross-validation (mean of 5 fold splits, sd)")
        for cname, C in (("C0", C0), ("C1", C1)):
            base = np.array([cv_ll(yc, scaled(C), f) for f in folds])
            if cname == "C0":
                m1 = np.array([cv_ll(yc, scaled(C1), f) for f in folds]) - base
                say(f"   over C0 | {'OSM model (M1)':<17} {m1.mean():+8.1f} (sd {m1.std():.1f})")
            G = {}
            for k in names:
                G[k] = np.array([cv_ll(yc, scaled(np.column_stack([C, z(df[k])])), f) for f in folds]) - base
                say(f"   over {cname} | {k:<17} {G[k].mean():+8.1f} (sd {G[k].std():.1f})")
            for a, b in (("psi_paper", "road_paper"), ("psi_tight", "road_tight"), ("psi_tight", "prior_psi_tight")):
                x = G[a] - G[b]
                say(f"   over {cname} | {a} minus {b}: {x.mean():+.1f} (sd {x.std():.1f})")
        (out / "check177_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nreport: {out / 'check177_report.txt'}")


if __name__ == "__main__":
    main()
