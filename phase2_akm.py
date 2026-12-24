"""
Phase 2a - first fit of the two-way (AKM) model: driver effect + road-segment effect.

Model, per city, for driver i on segment j:
    brake_ij ~ Poisson( km_ij * exp(mu + alpha_i + psi_j) )
with ridge penalties lam_a/2 * sum(alpha^2) + lam_s/2 * sum(psi^2) (a simple shrinkage prior;
the graph-regularized empirical-Bayes prior of the proposal comes in phase 2b).

The penalties are picked by held-out Poisson deviance (random 20% of driver-segment rows).
No crash data is used here: phase 2a only checks that the decomposition is stable and recoverable.

Reports, per city:
  - variance decomposition of the log event rate: var(alpha), var(psi), 2cov  (exposure-weighted)
  - split-half stability of driver effects: segments randomly split in two halves, the model fit
    on each half, alpha_A vs alpha_B correlated across drivers (raw driver rates for comparison)
  - how much driver rankings move after removing the road effect (raw rate vs alpha)
  - simulation: data simulated from known alpha/psi on the REAL exposure structure,
    then refit -> how well the estimator recovers them (limited-mobility check)

Usage (from D:\\hiwa\\IOT02):
    python phase2_akm.py
    python phase2_akm.py --cities memphis --event brake_mild

Outputs in D:\\hiwa\\IOT02\\results\\phase2\\ :
    <city>_driver_effects.csv, <city>_segment_effects.csv.gz, phase2_report.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize
    from scipy.stats import spearmanr, pearsonr
except ImportError as e:
    sys.exit(f"Missing package ({e}). Run: python -m pip install pandas scipy")

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
LAM_A = [1.0, 10.0]
LAM_S = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- model
def fit(d, s, km, y, nD, nS, lam_a, lam_s, init=None):
    """Penalized Poisson two-way model. Returns (mu, alpha, psi)."""
    off = np.log(km)

    def f(th):
        mu, a, p = th[0], th[1:1 + nD], th[1 + nD:]
        eta = mu + a[d] + p[s] + off
        m = np.exp(eta)
        r = m - y
        loss = np.sum(m - y * eta) + 0.5 * lam_a * a @ a + 0.5 * lam_s * p @ p
        g = np.empty_like(th)
        g[0] = r.sum()
        g[1:1 + nD] = np.bincount(d, r, nD) + lam_a * a
        g[1 + nD:] = np.bincount(s, r, nS) + lam_s * p
        return loss, g

    th0 = np.zeros(1 + nD + nS) if init is None else init.copy()
    if init is None:
        th0[0] = np.log(y.sum() / km.sum())
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "gtol": 1e-6})
    th = res.x
    return th[0], th[1:1 + nD], th[1 + nD:]


def deviance(y, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / m), 0.0)
    return 2 * np.sum(t - (y - m))


def wvar(x, w):
    mx = np.average(x, weights=w)
    return np.average((x - mx) ** 2, weights=w)


def wcov(x, z, w):
    return np.average((x - np.average(x, weights=w)) * (z - np.average(z, weights=w)), weights=w)


def decompose(a, p, d, s, w):
    A, P = a[d], p[s]
    va, vp, c = wvar(A, w), wvar(P, w), wcov(A, P, w)
    tot = va + vp + 2 * c
    return {"var_alpha": va, "var_psi": vp, "2cov": 2 * c, "share_driver": va / tot, "share_road": vp / tot,
            "corr_alpha_psi": c / np.sqrt(va * vp) if va > 0 and vp > 0 else np.nan}


def pick_lambdas(d, s, km, y, nD, nS, rng):
    hold = rng.random(len(y)) < 0.2
    best = None
    for la in LAM_A:
        for ls in LAM_S:
            mu, a, p = fit(d[~hold], s[~hold], km[~hold], y[~hold], nD, nS, la, ls)
            m = km[hold] * np.exp(mu + a[d[hold]] + p[s[hold]])
            dev = deviance(y[hold], m)
            log(f"  lam_alpha={la:g} lam_psi={ls:g}: held-out deviance {dev:,.1f}")
            if best is None or dev < best[0]:
                best = (dev, la, ls)
    return best[1], best[2]


# ----------------------------------------------------------------------------- per city
def run_city(root: Path, city: str, event: str, min_m: float, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    pin = root / "results" / "phase1" / f"{city}_panel.csv.gz"
    df = pd.read_csv(pin, dtype={"driver_id": "string", "segment": "string"})
    df = df[df["metres"] >= min_m].reset_index(drop=True)
    d_codes, drivers = pd.factorize(df["driver_id"])
    s_codes, segs = pd.factorize(df["segment"])
    d, s = d_codes.astype(np.int64), s_codes.astype(np.int64)
    nD, nS = len(drivers), len(segs)
    km = df["metres"].to_numpy() / 1000.0
    y = df[event].to_numpy().astype(float)
    log(f"{city}: {len(df):,} rows, {nD} drivers, {nS:,} segments, {y.sum():,.0f} {event} events, {km.sum():,.0f} km")

    log("choosing penalties by held-out deviance")
    la, ls = pick_lambdas(d, s, km, y, nD, nS, rng)
    mu, a, p = fit(d, s, km, y, nD, nS, la, ls)
    dec = decompose(a, p, d, s, km)

    # raw rates
    drv_raw = np.bincount(d, y, nD) / np.bincount(d, km, nD)
    drv_km = np.bincount(d, km, nD)
    seg_km = np.bincount(s, km, nS)
    seg_ndrv = np.bincount(s, minlength=nS)  # rows per segment = distinct drivers
    seg_raw = np.bincount(s, y, nS) / seg_km

    # ranking change: raw driver rate vs road-adjusted alpha
    rho_rank = spearmanr(drv_raw, a).statistic
    k = max(1, nD // 10)
    top_raw, top_a = set(np.argsort(-drv_raw)[:k]), set(np.argsort(-a)[:k])
    top_overlap = len(top_raw & top_a) / k

    # split-half stability: segments split in two random halves
    half = rng.random(nS) < 0.5
    rA, rB = half[s], ~half[s]
    fits = []
    for r in (rA, rB):
        muh, ah, _ = fit(d[r], s[r], km[r], y[r], nD, nS, la, ls)
        raw = np.bincount(d[r], y[r], nD) / np.maximum(np.bincount(d[r], km[r], nD), 1e-9)
        fits.append((ah, raw))
    sh_alpha = pearsonr(fits[0][0], fits[1][0]).statistic
    sh_raw = pearsonr(fits[0][1], fits[1][1]).statistic

    # simulation on the real exposure structure
    sd_a, sd_p = np.sqrt(max(dec["var_alpha"], 0.01)), np.sqrt(max(dec["var_psi"], 0.01))
    a_true = rng.normal(0, sd_a, nD)
    p_true = rng.normal(0, sd_p, nS)
    y_sim = rng.poisson(km * np.exp(mu + a_true[d] + p_true[s])).astype(float)
    _, a_hat, p_hat = fit(d, s, km, y_sim, nD, nS, la, ls)
    sim_a = pearsonr(a_hat, a_true).statistic
    sim_p_all = pearsonr(p_hat, p_true).statistic
    many = seg_ndrv >= 5
    sim_p_many = pearsonr(p_hat[many], p_true[many]).statistic if many.sum() > 10 else np.nan
    one = seg_ndrv == 1
    sim_p_one = pearsonr(p_hat[one], p_true[one]).statistic if one.sum() > 10 else np.nan
    dec_sim = decompose(a_hat, p_hat, d, s, km)
    true_share = sd_a**2 / (sd_a**2 + sd_p**2)

    out = root / "results" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"driver_id": drivers, "alpha": a.round(5), "raw_rate_per_100km": (drv_raw * 100).round(3),
                  "km": drv_km.round(2), "alpha_half_A": fits[0][0].round(5), "alpha_half_B": fits[1][0].round(5)}
                 ).to_csv(out / f"{city}_driver_effects.csv", index=False)
    pd.DataFrame({"segment": segs, "psi": p.round(5), "raw_rate_per_100km": (seg_raw * 100).round(3),
                  "km": seg_km.round(3), "drivers": seg_ndrv}
                 ).to_csv(out / f"{city}_segment_effects.csv.gz", index=False)

    return [
        f"{city.upper()}  (event: {event}, penalties lam_alpha={la:g}, lam_psi={ls:g})",
        f"  data: {len(df):,} driver-segment rows, {nD} drivers, {nS:,} segments, {y.sum():,.0f} events",
        f"  variance of log rate: driver {dec['var_alpha']:.3f}, road {dec['var_psi']:.3f}, 2cov {dec['2cov']:+.3f}"
        f"  -> driver share {dec['share_driver']:.0%}, road share {dec['share_road']:.0%}, corr(alpha,psi) {dec['corr_alpha_psi']:+.2f}",
        f"  split-half driver stability (segments split in two): alpha r={sh_alpha:.2f}, raw rate r={sh_raw:.2f}",
        f"  raw rate vs alpha ranking: Spearman {rho_rank:.2f}; top-10% drivers kept after road adjustment {top_overlap:.0%}",
        f"  simulation recovery: corr(alpha_hat, alpha) {sim_a:.2f}; corr(psi_hat, psi) all {sim_p_all:.2f}, "
        f"segments with >=5 drivers {sim_p_many:.2f}, with 1 driver {sim_p_one:.2f}",
        f"  simulation driver share: true {true_share:.0%}, estimated {dec_sim['share_driver']:.0%} "
        f"(gap = shrinkage / limited-mobility bias, to be corrected in phase 2b)",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake", choices=["brake", "brake_mild", "brake_severe", "accel"])
    ap.add_argument("--min-metres", type=float, default=20.0, help="drop driver-segment rows with less exposure")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    root = Path(args.root)
    report = []
    for city in args.cities:
        t0 = time.time()
        lines = run_city(root, city, args.event, args.min_metres, args.seed)
        lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
        print("\n".join(lines), flush=True)
        report += lines + [""]
    out = root / "results" / "phase2" / f"phase2_report_{args.event}.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    log(f"done. report: {out}")


if __name__ == "__main__":
    main()
