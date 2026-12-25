"""
Command 178 - can harsh braking TEACH a crash model? (EXPLORATORY, development data only)

Braking data give weights gamma for road features. Each set of weights turns the road features of a
Philadelphia segment into one score, and the score is judged on development crashes (2016-2019).
It never opens a locked_test folder and changes no existing file.
Writes: results\\check178\\check178_report.txt and check178_weights.csv

Teachers   two-way PHL, road-only PHL, simple Poisson GLM PHL (is the big model needed?),
           Atlanta, Memphis, Atlanta+Memphis (no Philadelphia braking at all)
Controls   random weights, weights learned from driving volume, signals only, junction size only
Baselines  M1 (paper's infrastructure model) and M1full (every feature the teachers see)

GO RULE, written before running; it must hold for definitions A and B with the road-only
Atlanta+Memphis teacher:
  1. at least 50% of the M1full gain in spatial cross-validation
  2. better than the 95th percentile of random weights
  3. with no crash data at all, top 10% of road length holds more crashes than ranking by AADT alone

Usage (from D:\\hiwa\\IOT02):   python check178_teacher.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

import models.akm as M
from eval.crashmodel import nb_fit
from features.segments import ROAD_CLASSES, feature_matrix, laplacian, road_class
from step2_phase2b import build_cells
from step3a_dev_select import controls, hp_from_2c, micro_controls, z

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
CITIES = ["philadelphia", "atlanta", "memphis"]
CODE = {"philadelphia": "PHL", "atlanta": "ATL", "memphis": "MEM"}
N_RANDOM = 100
_minimize = M.minimize
OK = {}


def tight_minimize(fun, x0, **kw):
    kw["options"] = {"maxiter": 40000, "maxfun": 80000, "ftol": 1e-12, "gtol": 1e-4, "maxcor": 20}
    r = _minimize(fun, x0, **kw)
    OK.update(success=bool(r.success), grad=float(np.abs(r.jac).max()))
    return r


M.minimize = tight_minimize


def raw_features(t):
    """The phase-2c prior features in raw units; reference road class = motorway in every city."""
    cls = t["highway"].map(road_class).fillna("other")
    f = pd.DataFrame(index=t.index)
    for c in ROAD_CLASSES[1:] + ["other"]:
        f[c] = (cls == c).astype(float)
    f["log_length"] = np.log(t["length"].astype(float).clip(lower=5).fillna(50))
    aadt = t["aadt"].astype(float)
    la = np.log1p(aadt)
    f["aadt_missing"], f["log_aadt"] = aadt.isna().astype(float), la.fillna(la.median())
    f["major_road"] = cls.isin(["motorway", "trunk", "primary"]).astype(float)
    for c, src in (("signal_any", "n_signals"), ("stop_any", "n_stop"), ("giveway_any", "n_give_way"),
                   ("crossing_any", "n_crossing"), ("rail_any", "n_rail")):
        f[c] = (t[src].fillna(0) > 0).astype(float)
    f["log_signals"], f["log_crossings"] = np.log1p(t["n_signals"].fillna(0)), np.log1p(t["n_crossing"].fillna(0))
    f["deg_max"] = t["deg_max"].fillna(2).clip(1, 6)
    f["deg_sum"] = (t["deg_u"].fillna(2) + t["deg_v"].fillna(2)).clip(2, 12)
    f["log_sinuosity"] = np.log(t["sinuosity"].fillna(1.0).clip(1, 5))
    ms, ln = t["maxspeed_kmh"], t["lanes_n"]
    f["maxspeed_missing"], f["maxspeed"] = ms.isna().astype(float), ms.fillna(ms.median() if ms.notna().any() else 50.0)
    f["lanes_missing"], f["lanes"] = ln.isna().astype(float), ln.fillna(ln.median() if ln.notna().any() else 1.0).clip(1, 8)
    return f.astype(float)


def standardize(f):
    sd = f.std(ddof=0)
    sd = sd.where(sd > 0, np.inf)          # a constant feature gets value 0 and weight 0
    return ((f - f.mean()) / sd).to_numpy(), sd.to_numpy()


def poisson_glm(y, km, X, ridge=1.0):
    A = np.column_stack([np.ones(len(y)), X])
    P = np.diag(np.r_[0.0, np.full(X.shape[1], ridge)])
    b = np.zeros(A.shape[1])
    b[0] = np.log(y.sum() / km.sum())

    def obj(v):
        e = np.clip(A @ v, -30, 30)
        return float(np.sum(km * np.exp(e) - y * e) + 0.5 * v @ P @ v)
    cur = obj(b)
    for _ in range(200):
        mu = km * np.exp(np.clip(A @ b, -30, 30))
        step = np.linalg.solve(A.T @ (A * mu[:, None]) + P + 1e-9 * np.eye(len(b)), A.T @ (y - mu) - P @ b)
        h = 1.0
        while obj(b + h * step) > cur + 1e-9 and h > 1e-6:
            h /= 2
        b = b + h * step
        new = obj(b)
        if abs(cur - new) < 1e-8:
            break
        cur = new
    return b[1:]


def scaled(X):
    X = np.asarray(X, float)
    m, s = X.mean(axis=0), X.std(axis=0)
    s[s == 0] = 1.0
    m[0], s[0] = 0.0, 1.0
    return (X - m) / s


def nb_ll(y, mu, a):
    r = 1.0 / a
    return float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def cv(y, X, fold):
    """Out-of-fold log-likelihood and out-of-fold predicted counts."""
    X = scaled(X)
    ll, pred = 0.0, np.zeros(len(y))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        f = nb_fit(y[tr], X[tr])
        pred[te] = np.exp(np.clip(X[te] @ f["coef"], -30, 30))
        ll += nb_ll(y[te], pred[te], f["alpha"])
    return ll, pred


def capture(density, y, length, share):
    """Share of crashes on the riskiest `share` of road length, ranked by predicted crashes per km."""
    o = np.argsort(-density, kind="stable")
    cum = np.cumsum(length[o]) / length.sum()
    return float(y[o][cum <= share].sum() / y.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    root = Path(ap.parse_args().root)
    out = root / "results" / "check178"
    out.mkdir(parents=True, exist_ok=True)
    lines, weights, go = [], [], {}

    def say(t):
        print(t, flush=True)
        lines.append(t)
        (out / "check178_report.txt").write_text("\n".join(lines), encoding="utf-8")  # kept even if a later step fails

    say("CHECK 178 - braking as a teacher for a crash model (exploratory, development data only)")
    seg, micro = {}, {}
    for c in CITIES:
        g = pd.read_csv(root / "results" / "phase1" / f"{c}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
        seg[c] = g[[k for k in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"] if k in g]]
        micro[c] = pd.read_csv(root / "results" / "phase2c" / f"{c}_segment_features.csv", dtype={"segment": "string"})
    dev = pd.read_csv(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv", dtype={"segment": "string"})

    for ev in ("brake_A", "brake_B"):
        say(f"\n===== {ev} =====\n1) TEACHERS (braking data only)")
        T, driven = {}, None
        for city in CITIES:
            c, seg_tab = build_cells(root, city, ev, 20.0)
            d, drivers = pd.factorize(c["driver_id"])
            s, segs = pd.factorize(c["segment"])
            d, s, nS = d.astype(np.int64), s.astype(np.int64), len(segs)
            km, y = c["metres"].to_numpy() / 1000, c["y"].to_numpy().astype(float)
            t = pd.DataFrame({"segment": pd.array(segs, dtype="string")}).merge(seg[city], on="segment", how="left").merge(micro[city], on="segment", how="left")
            f = raw_features(t)
            X, sd = standardize(f)
            _, _, info = feature_matrix(pd.Index(segs), seg_tab)
            tau0, taug = hp_from_2c(root, city)
            kw = dict(Z=c[["peak"]].to_numpy().astype(float), X=X, L=laplacian(pd.Index(segs), info), tau0=tau0, taug=taug)
            yj, kj = np.bincount(s, y, nS), np.bincount(s, km, nS)
            t0 = time.time()
            jobs = {"road-only": (np.zeros(len(y), np.int64), 1)}
            if city == "philadelphia":
                jobs["two-way"] = (d, len(drivers))
                driven = (kj, X, sd, segs)
            for nm, (dd, n) in jobs.items():
                F = M.fit(dd, s, km, y, n, nS, lam_a=1.0, **kw)
                T[f"{nm} {CODE[city]}"] = F.gamma / sd
                say(f"   {nm:<10} {city:<13} converged {OK['success']} | max gradient {OK['grad']:.3g} | {(time.time() - t0) / 60:.1f} min")
            T[f"GLM {CODE[city]}"] = poisson_glm(yj, kj, X) / sd
        for nm in ("road-only", "GLM"):
            T[f"{nm} ATL+MEM"] = (T[f"{nm} ATL"] + T[f"{nm} MEM"]) / 2
        kj, X, sd, segs = driven
        T["control: driving volume"] = np.linalg.lstsq(np.column_stack([np.ones(len(kj)), X]), np.log(kj), rcond=None)[0][1:] / sd

        # Philadelphia development crashes, the same segments as in the paper
        df = (pd.DataFrame({"segment": pd.array(segs, dtype="string")}).merge(seg["philadelphia"], on="segment", how="left")
              .merge(dev, on="segment", how="left").merge(micro["philadelphia"], on="segment", how="left"))
        df = df[(df["in_phl_city"] == 1) & df["length"].notna()].reset_index(drop=True)
        yc = df["crashes_dev_all"].fillna(0).to_numpy(float)
        R = raw_features(df)
        sdt = R.std(ddof=0).to_numpy()
        names = list(R.columns)
        for k in ("signal_any", "deg_sum"):
            T[f"control: {k} only"] = np.array([1.0 if n == k else 0.0 for n in names])
        for k, g in T.items():
            weights += [dict(event=ev, teacher=k, feature=n, weight_raw=w, weight_per_sd=w * q) for n, w, q in zip(names, g, sdt)]
        S = {k: R.to_numpy() @ g for k, g in T.items()}

        C0 = controls(df)
        C1 = np.column_stack([C0, micro_controls(df)])
        keep = [n for n in names if n != "major_road" and (R[n] != R[n].mode()[0]).sum() >= 30]
        C1f = np.column_stack([np.ones(len(df)), R[keep].to_numpy()])
        tiles = pd.factorize(np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_"
                             + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str))[0]
        folds = [np.random.default_rng(2026 + r).integers(0, 5, tiles.max() + 1)[tiles] for r in range(5)]

        say(f"2) SPATIAL CROSS-VALIDATION: {len(df):,} segments, {int(yc.sum()):,} crashes; gain over C0 (mean of 5 splits, sd)")
        base = np.array([cv(yc, C0, f)[0] for f in folds])
        m1 = np.array([cv(yc, C1, f)[0] for f in folds]) - base
        full = [cv(yc, C1f, f) for f in folds]
        mf = np.array([r[0] for r in full]) - base
        say(f"   {'M1 (paper)':<28} {m1.mean():+8.1f} (sd {m1.std():.1f})")
        say(f"   {'M1full (all features)':<28} {mf.mean():+8.1f} (sd {mf.std():.1f})   = 100%")
        gain, first = {}, {}
        for k, v in S.items():
            G = np.array([cv(yc, np.column_stack([C0, z(v)]), f)[0] for f in folds]) - base
            gain[k], first[k] = G.mean(), G[0]
            say(f"   {k:<28} {G.mean():+8.1f} (sd {G.std():.1f})   = {100 * G.mean() / mf.mean():.0f}%")
        say("   2b) gain over C0 + traffic signal (added AFTER seeing the first definition-A output; not part of the GO rule)")
        Cs = np.column_stack([C0, R["signal_any"].to_numpy()])
        bs = np.array([cv(yc, Cs, f)[0] for f in folds])
        x = mf + base - bs
        say(f"   {'M1full (all features)':<28} {x.mean():+8.1f} (sd {x.std():.1f})")
        for k, v in S.items():
            if k != "control: signal_any only":
                x = np.array([cv(yc, np.column_stack([Cs, z(v)]), f)[0] for f in folds]) - bs
                say(f"   {k:<28} {x.mean():+8.1f} (sd {x.std():.1f})")
        rng = np.random.default_rng(2026)
        ref =T["road-only PHL"] * sdt
        Zr = ((R - R.mean()) / R.std(ddof=0).replace(0, 1)).to_numpy()
        rnd = []
        for _ in range(N_RANDOM):
            g = rng.permutation(np.abs(ref)) * rng.choice([-1.0, 1.0], len(ref))
            rnd.append(cv(yc, np.column_stack([C0, z(Zr @ g)]), folds[0])[0] - base[0])
        q95 = float(np.percentile(rnd, 95))
        say(f"   random weights ({N_RANDOM} draws, split 1): median {np.median(rnd):+.1f}, 95th percentile {q95:+.1f}, max {max(rnd):+.1f}")
        say(f"   for comparison on split 1: road-only ATL+MEM {first['road-only ATL+MEM']:+.1f}, road-only PHL {first['road-only PHL']:+.1f}")

        say("3) NO CRASH DATA AT ALL: share of crashes on the top 5 / 10 / 20% of road length; Spearman with crash counts")
        L = df["length"].to_numpy(float)
        la = R["log_aadt"].to_numpy()

        def ranks(name, logdens):
            cap = [capture(logdens, yc, L, q) for q in (0.05, 0.10, 0.20)]
            rho = pd.Series(logdens + np.log(np.maximum(L, 1.0))).corr(pd.Series(yc), method="spearman")
            say(f"   {name:<28} {100 * cap[0]:5.1f} / {100 * cap[1]:5.1f} / {100 * cap[2]:5.1f}   rho {rho:.3f}")
            return cap[1]
        c_aadt = ranks("AADT only", la)
        caps = {k: ranks(f"AADT x {k}", la + v) for k, v in S.items() if not k.startswith("control")}
        ranks("control: AADT x drv. volume", la + S["control: driving volume"])
        ranks("M1full (uses crashes, CV)", np.log(np.maximum(full[0][1], 1e-12) / np.maximum(L, 1.0)))

        key = "road-only ATL+MEM"
        r1, r2, r3 = gain[key] >= 0.5 * mf.mean(), first[key] > q95, caps[key] > c_aadt
        go[ev] = bool(r1 and r2 and r3)
        say(f"4) GO RULE {ev}: >= 50% of M1full {'YES' if r1 else 'NO'} | above random 95% {'YES' if r2 else 'NO'} | beats AADT without crashes {'YES' if r3 else 'NO'}")

        W = pd.DataFrame({k: T[k] * sdt for k in ("two-way PHL", "road-only PHL", "GLM PHL", "road-only ATL", "road-only MEM")}, index=names)
        say("5) WEIGHTS per Philadelphia sd\n" + W.round(3).to_string())
        say("   correlation of the weights between teachers\n" + W.corr().round(2).to_string())
        pd.DataFrame(weights).to_csv(out / "check178_weights.csv", index=False)
        (out / "check178_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say(f"\nDECISION: {'GO' if all(go.values()) else 'NO GO'} (A {go['brake_A']}, B {go['brake_B']})")
    (out / "check178_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'check178_report.txt'}")


if __name__ == "__main__":
    main()
