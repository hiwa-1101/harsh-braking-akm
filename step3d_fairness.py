"""
Step 3d - fairness of driver risk rankings: how many "riskiest drivers" by the raw braking rate are
only there because of the roads they drive? (No crash data is used.)

For each city and braking definition (A primary, B sensitivity):
  raw rate   events per 100 km of each driver (what a telematics insurer would use)
  alpha      driver effect from the phase-2c model (road effect and peak hours removed)
Uncertainty: trips are resampled with replacement WITHIN each driver (same number of trips), the
cells are rebuilt and the full phase-2c model is refitted (fixed penalties), --boot times.
For the top 5% and top 10% (K drivers per city):
  - overlap of the raw top-K and the alpha top-K (point estimates)
  - "confidently reclassified": in the raw top-K, but the alpha rank is outside the top K with 95%
    confidence, Bonferroni over the K drivers (the 5/K-th percentile of the bootstrap rank > K);
    also given without the Bonferroni correction
  - the road effect their kilometres carry: exposure-weighted mean psi of drivers who leave vs stay
Pooled over the three cities as well (ranks are within city).

Usage (from D:\\hiwa\\IOT02):   python step3d_fairness.py            (A and B, 200 bootstraps)
Output: results\\step3\\fairness_drivers.csv, fairness_report.txt
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from step3a_dev_select import hp_from_2c
from features.segments import feature_matrix, laplacian
from features.micro import feature_matrix_micro
from models.akm import fit

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
FRACS = (0.05, 0.10)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def aggregate(dv, sv, pk, mt, yv, nS, min_m=20.0):
    key = (dv.astype(np.int64) * nS + sv) * 2 + pk
    u, inv = np.unique(key, return_inverse=True)
    m = np.bincount(inv, mt)
    y = np.bincount(inv, yv)
    ok = m >= min_m
    u, m, y = u[ok], m[ok], y[ok]
    return (u // 2) // nS, (u // 2) % nS, (u % 2).astype(float), m / 1000.0, y


_G: dict = {}


def _init(p):
    _G.update(p)


def _boot(seed):
    g = _G
    rng = np.random.default_rng(seed)
    rows = np.concatenate([np.concatenate([g["rows_of_trip"][t] for t in rng.choice(trips, len(trips), replace=True)])
                           for trips in g["trips_of_driver"]])
    d, s, pk, km, y = aggregate(g["dv"][rows], g["sv"][rows], g["pk"][rows], g["mt"][rows], g["yv"][rows], g["nS"])
    F = fit(d, s, km, y, g["nD"], g["nS"], Z=pk[:, None], X=g["X"], L=g["L"], tau0=g["hp"][0], taug=g["hp"][1])
    raw = np.bincount(d, y, g["nD"]) / np.maximum(np.bincount(d, km, g["nD"]), 1e-9) * 100
    return F.alpha, raw


def ranks(v):
    """1 = highest value."""
    return (-v).argsort(kind="stable").argsort(kind="stable") + 1


def run_city(root, city, ev, nboot, workers):
    t0 = time.time()
    p = pd.read_csv(root / "results" / "step1" / f"{city}_trip_segment.csv.gz",
                    dtype={"driver_id": "string", "trip_id": "string", "segment": "string"})
    dv, drivers = pd.factorize(p["driver_id"])
    sv, segs = pd.factorize(p["segment"])
    tv, trips = pd.factorize(p["trip_id"])
    nD, nS = len(drivers), len(segs)
    pk, mt, yv = p["peak"].to_numpy(np.int64), p["metres"].to_numpy(float), p[ev].to_numpy(float)
    seg_tab = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    _, _, info = feature_matrix(pd.Index(segs), seg_tab)
    L = laplacian(pd.Index(segs), info)
    X, _, _, _, _ = feature_matrix_micro(pd.Index(segs), seg_tab, root / "results" / "phase2c" / f"{city}_segment_features.csv")
    hp = hp_from_2c(root, city)
    rows_of_trip = pd.Series(np.arange(len(p))).groupby(tv).apply(lambda x: x.to_numpy()).to_list()
    trip_driver = pd.Series(dv).groupby(tv).first().to_numpy()
    trips_of_driver = [np.where(trip_driver == i)[0] for i in range(nD)]

    d, s, pkc, km, y = aggregate(dv, sv, pk, mt, yv, nS)
    F = fit(d, s, km, y, nD, nS, Z=pkc[:, None], X=X, L=L, tau0=hp[0], taug=hp[1])
    alpha = F.alpha
    raw = np.bincount(d, y, nD) / np.bincount(d, km, nD) * 100
    road_mix = np.bincount(d, km * F.psi[s], nD) / np.bincount(d, km, nD)  # exposure-weighted road effect per driver
    log(f"{city} {ev}: {nD} drivers, {len(y):,} cells; bootstrap {nboot} x full refit")

    payload = dict(dv=dv, sv=sv, pk=pk, mt=mt, yv=yv, nD=nD, nS=nS, X=X, L=L, hp=hp,
                   rows_of_trip=rows_of_trip, trips_of_driver=trips_of_driver)
    seeds = [SEED + 10_000 * CITIES.index(city) + b for b in range(nboot)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(payload,)) as ex:
            res = list(ex.map(_boot, seeds))
    else:
        _init(payload)
        res = [_boot(sd) for sd in seeds]
    RA = np.array([ranks(r[0]) for r in res])   # bootstrap x drivers, alpha ranks
    RR = np.array([ranks(r[1]) for r in res])   # raw ranks

    ra, rr = ranks(alpha), ranks(raw)
    df = pd.DataFrame({"city": city, "event": ev, "driver_id": drivers, "raw_per_100km": raw.round(3), "alpha": alpha.round(4),
                       "road_mix_psi": road_mix.round(4), "rank_raw": rr, "rank_alpha": ra})
    out_lines = [f"{city.upper()} {ev}: {nD} drivers | Spearman(raw, alpha) {spearmanr(raw, alpha).statistic:.3f} | "
                 f"median |rank change| {np.median(np.abs(rr - ra)):.0f} | road mix of drivers: corr(raw rank, road effect) "
                 f"{spearmanr(raw, road_mix).statistic:+.2f}"]
    for frac in FRACS:
        K = max(1, int(round(frac * nD)))
        top_raw = rr <= K
        top_a = ra <= K
        best_bonf = np.percentile(RA, 100 * 0.05 / K, axis=0)     # one-sided, Bonferroni over K
        best_plain = np.percentile(RA, 5, axis=0)
        leave_bonf = top_raw & (best_bonf > K)
        leave_plain = top_raw & (best_plain > K)
        raw_conf = top_raw & (np.percentile(RR, 100 * (1 - 0.05 / K), axis=0) <= K)
        df[f"top{int(frac * 100)}_raw"] = top_raw
        df[f"top{int(frac * 100)}_alpha"] = top_a
        df[f"top{int(frac * 100)}_leaves_conf"] = leave_bonf
        df[f"top{int(frac * 100)}_leaves_plain"] = leave_plain
        stay = top_raw & ~leave_plain
        mix_l = road_mix[leave_plain].mean() if leave_plain.any() else np.nan
        mix_s = road_mix[stay].mean() if stay.any() else np.nan
        out_lines.append(
            f"    top {int(frac * 100)}% (K={K}): raw top-K kept by alpha {int((top_raw & top_a).sum())}/{K}; "
            f"raw top-K with raw rank itself certain (Bonferroni) {int(raw_conf.sum())}/{K}; "
            f"leave the top-K after road adjustment with 95% confidence: {int(leave_bonf.sum())} (Bonferroni), "
            f"{int(leave_plain.sum())} (unadjusted); road effect of their km: leavers {mix_l:+.2f}, stayers {mix_s:+.2f}, "
            f"all drivers {road_mix.mean():+.2f}")
    out_lines.append(f"    done in {(time.time() - t0) / 60:.1f} min")
    return df, out_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--events", nargs="+", default=["brake_A", "brake_B"])
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "step3"
    out.mkdir(parents=True, exist_ok=True)
    frames, lines = [], []
    for ev in a.events:
        for city in a.cities:
            df, ln = run_city(root, city, ev, a.boot, a.workers)
            frames.append(df)
            lines += ln
            print("\n".join(ln), flush=True)
        D = pd.concat([f for f in frames if (f.event == ev).all()])
        lines.append(f"POOLED {ev}: {len(D)} drivers")
        for frac in FRACS:
            c = f"top{int(frac * 100)}"
            n = int(D[f"{c}_raw"].sum())
            lines.append(f"    top {int(frac * 100)}%: {n} drivers flagged by raw rate; kept by alpha {int((D[f'{c}_raw'] & D[f'{c}_alpha']).sum())}; "
                         f"leave with 95% confidence {int(D[f'{c}_leaves_conf'].sum())} (Bonferroni) / "
                         f"{int(D[f'{c}_leaves_plain'].sum())} (unadjusted) = {D[f'{c}_leaves_plain'].sum() / max(n, 1):.0%} of flagged")
        print("\n".join(lines[-3:]), flush=True)
    pd.concat(frames).to_csv(out / "fairness_drivers.csv", index=False)
    (out / "fairness_report.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"done. report: {out / 'fairness_report.txt'}")


if __name__ == "__main__":
    main()
