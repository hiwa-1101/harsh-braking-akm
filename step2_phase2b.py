"""
Step 2 / phase 2b - graph empirical-Bayes prior on the road effect, bias-corrected variance shares,
DGP-matched simulation (4 truths) against phase 2a, additivity test, traffic sensitivity.

Data: results\\step1\\<city>_trip_segment.csv.gz (development data only; nothing locked is read)
      results\\phase1\\<city>_segments.csv.gz (road class, length, AADT, street name)
Cells: driver x segment x period (peak / off-peak), outcome = braking events (definition A by default).

Estimators compared (same cells, same peak control):
  2a        ridge on psi                       (phase 2a, plus the peak control)
  features  psi ~ N(X gamma, 1/tau0)           (road class, log length, log AADT + missing flag)
  2b        psi ~ N(X gamma, (tau_g L + tau0 I)^-1), L = weighted street-network Laplacian
Penalties: held-out Poisson deviance on 20% of cells (seed fixed).

Variance shares: plug-in shares of shrunken estimates are biased, so shares are ALSO estimated by
indirect inference: simulate on the real cells with a known road-effect variance, refit with 2b,
find the true variance whose plug-in matches the observed plug-in (two truth shapes: iid, smooth).

Usage (from D:\\hiwa\\IOT02):
    python step2_phase2b.py                      # A, three cities, 10 simulation repeats per truth
    python step2_phase2b.py --event brake_B      # sensitivity definition
    python step2_phase2b.py --cities memphis --reps 5
Outputs: results\\phase2b\\  (phase 2a results are not touched)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per process: the simulations run in parallel
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from features.segments import feature_matrix, laplacian
from models.akm import fit as fit_cpu, predict, deviance, shares, wvar

FIT = fit_cpu  # replaced by the GPU fit in main() when --device cuda


def fit(*args, **kwargs):
    return FIT(*args, **kwargs)
from eval.simulate import draw_psi, recovery

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
TAU0 = [0.03, 0.1, 0.3, 1.0]  # memphis chose 0.3 at the old lower edge -> extended down
TAUG = [0.0, 1.0, 3.0, 10.0]
DGPS = ["iid", "smooth", "covariate", "semisynthetic"]
II_SHAPES = ("iid", "smooth", "heavy")  # truth shapes for the variance correction; results reported as a range


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_cells(root: Path, city: str, event: str, min_m: float):
    p = pd.read_csv(root / "results" / "step1" / f"{city}_trip_segment.csv.gz",
                    dtype={"driver_id": "string", "trip_id": "string", "segment": "string"})
    # free-flow speed per segment: 85th percentile of pass speeds (>= 5 passes), else road-class median
    seg_tab = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"})
    ff = p.groupby("segment")["speed_kmh"].agg(lambda v: np.percentile(v, 85) if len(v) >= 5 else np.nan)
    cls = seg_tab.set_index("segment")["highway"].astype(str).reindex(ff.index)
    ff = ff.fillna(ff.groupby(cls).transform("median")).fillna(ff.median())
    p["ratio"] = (p["speed_kmh"] / p["segment"].map(ff)).clip(0.05, 1.5)
    p["wr"] = p["ratio"] * p["metres"]
    c = p.groupby(["driver_id", "segment", "peak"], sort=False).agg(
        metres=("metres", "sum"), y=(event, "sum"), wr=("wr", "sum")).reset_index()
    c = c[c["metres"] >= min_m].reset_index(drop=True)
    c["log_ratio"] = np.log((c["wr"] / c["metres"]).clip(0.05, 1.5))
    return c, seg_tab


def holdout_grid(d, s, km, y, nD, nS, Z, X, L, hold, fams):
    rows, best = [], {}
    tr = ~hold
    for fam, grid in fams.items():
        for tau0, taug in grid:
            F = fit(d[tr], s[tr], km[tr], y[tr], nD, nS, Z=Z[tr], X=X if fam != "2a" else None,
                    L=L, tau0=tau0, taug=taug)
            dev = deviance(y[hold], predict(F, d[hold], s[hold], km[hold], Z[hold]))
            rows.append((fam, tau0, taug, dev))
            if fam not in best or dev < best[fam][2]:
                best[fam] = (tau0, taug, dev)
    return pd.DataFrame(rows, columns=["family", "tau0", "tau_g", "heldout_deviance"]), best


def additivity_stat(F, d, s, km, y, Z, phi):
    """Card-Heining-Kline style: observed/expected events in 10 x 10 deciles of alpha_hat x psi_hat."""
    m = predict(F, d, s, km, Z)
    qa = pd.qcut(pd.Series(F.alpha).rank(method="first"), 10, labels=False).to_numpy()[d]
    qp = pd.qcut(pd.Series(F.psi[s]).rank(method="first"), 10, labels=False).to_numpy()
    t = pd.DataFrame({"qa": qa, "qp": qp, "O": y, "E": m}).groupby(["qa", "qp"])[["O", "E"]].sum()
    stat = float((((t["O"] - t["E"]) ** 2) / t["E"]).sum() / phi)
    t["rel"] = t["O"] / t["E"] - 1
    return stat, t


_G: dict = {}


def _init(payload: dict) -> None:
    _G.update(payload)


def _task(args):
    """One simulated data set on the real cells: draw truth, simulate, refit each estimator."""
    kind, sd_a, sd_p, seed, ests, tag = args
    g = _G
    rng = np.random.default_rng(seed)
    d, s, km, Z, X, L, nD, nS = g["d"], g["s"], g["km"], g["Z"], g["X"], g["L"], g["nD"], g["nS"]
    a_t = rng.normal(0, sd_a, nD)
    p_t = draw_psi(kind, sd_p, X, g["gamma"], g["psi_2a"], L, rng)
    eta = np.clip(g["base"] + Z @ g["beta"] + a_t[d] + p_t[s], -30, 15)  # guards exp() for extreme draws
    ys = rng.poisson(km * np.exp(eta)).astype(float)
    tv = shares(a_t, p_t, d, s, km)
    out = []
    for est in ests:
        tau0, taug = g["hp"][est]
        F = fit(d, s, km, ys, nD, nS, Z=Z, X=None if est == "2a" else X, L=L, tau0=tau0, taug=taug)
        sh = shares(F.alpha, F.psi, d, s, km)
        rec = recovery(F.alpha, a_t, F.psi, p_t, g["ndrv"])
        rec.update(tag=tag, dgp=kind, est=est, sd_psi_true=sd_p, true_share=tv["share_driver"],
                   est_share=sh["share_driver"], plug_var_psi=sh["var_psi"], plug_var_alpha=sh["var_alpha"],
                   true_var_psi=tv["var_psi"], true_var_alpha=tv["var_alpha"])
        if est == "2b" and tag == "sim":
            m = predict(F, d, s, km, Z)
            phi = float(np.sum((ys - m) ** 2 / m) / max(len(ys) - nD - nS, 1))
            rec["add_stat"] = additivity_stat(F, d, s, km, ys, Z, phi)[0]
        out.append(rec)
    return out


def run_tasks(tasks, payload, workers):
    if workers <= 1:
        _init(payload)
        return [r for t in tasks for r in _task(t)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(payload,)) as ex:
        return [r for res in ex.map(_task, tasks) for r in res]


def run_city(root: Path, city: str, event: str, reps: int, min_m: float, workers: int) -> list[str]:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    c, seg_tab = build_cells(root, city, event, min_m)
    d_codes, drivers = pd.factorize(c["driver_id"])
    s_codes, segs = pd.factorize(c["segment"])
    d, s = d_codes.astype(np.int64), s_codes.astype(np.int64)
    nD, nS = len(drivers), len(segs)
    km = c["metres"].to_numpy() / 1000
    y = c["y"].to_numpy().astype(float)
    Z = c[["peak"]].to_numpy().astype(float)
    ndrv = c.groupby(s_codes)["driver_id"].nunique().reindex(range(nS)).to_numpy()
    X, xnames, info = feature_matrix(pd.Index(segs), seg_tab)
    L = laplacian(pd.Index(segs), info)
    log(f"{city}: {len(c):,} cells, {nD} drivers, {nS:,} segments, {int(y.sum()):,} {event}; "
        f"{len(xnames)} segment features; {int(L.nnz / 2 - nS / 2):,} adjacency links approx")

    hold = rng.random(len(y)) < 0.2
    fams = {"2a": [(t, 0.0) for t in TAU0], "2b": [(t, g) for t in TAU0 for g in TAUG]}
    grid, best = holdout_grid(d, s, km, y, nD, nS, Z, X, L, hold, fams)
    feat_rows = grid[(grid.family == "2b") & (grid.tau_g == 0)]
    fb = feat_rows.loc[feat_rows.heldout_deviance.idxmin()]
    hp = {"2a": (best["2a"][0], 0.0), "features": (fb.tau0, 0.0), "2b": (best["2b"][0], best["2b"][1])}
    log("held-out deviance: " + ", ".join(f"{k} tau0={v[0]:g} tau_g={v[1]:g}" for k, v in hp.items()))

    fits = {}
    for k, (tau0, taug) in hp.items():
        fits[k] = fit(d, s, km, y, nD, nS, Z=Z, X=None if k == "2a" else X, L=L, tau0=tau0, taug=taug)
    plug = {k: shares(F.alpha, F.psi, d, s, km) for k, F in fits.items()}
    F2b = fits["2b"]
    m2b = predict(F2b, d, s, km, Z)
    phi = float(np.sum((y - m2b) ** 2 / m2b) / max(len(y) - nD - nS, 1))
    stat_obs, add_tab = additivity_stat(F2b, d, s, km, y, Z, phi)

    payload = {"d": d, "s": s, "km": km, "Z": Z, "X": X, "L": L, "nD": nD, "nS": nS, "gamma": F2b.gamma,
               "psi_2a": fits["2a"].psi, "base": F2b.mu, "beta": F2b.beta, "hp": hp, "ndrv": ndrv}

    # ---------------- 1) indirect inference for the variance shares (2b estimator), two truth shapes
    obs_vp, obs_va = plug["2b"]["var_psi"], plug["2b"]["var_alpha"]
    facts = (0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
    tasks = [(kind, np.sqrt(obs_va), f * np.sqrt(obs_vp), SEED + 1000 * k + i, ["2b"], "ii")
             for k, kind in enumerate(II_SHAPES) for i, f in enumerate(facts)]
    res = pd.DataFrame(run_tasks(tasks, payload, workers))
    ii = {}
    for kind, g in res.groupby("dgp"):
        g = g.sort_values("plug_var_psi")
        vp_true = float(np.interp(obs_vp, g["plug_var_psi"], g["true_var_psi"], left=np.nan, right=np.nan))
        va_true = obs_va * float((g["true_var_alpha"] / g["plug_var_alpha"]).mean())
        cov2 = plug["2b"]["2cov"]
        tot = va_true + vp_true + cov2
        ii[kind] = {"var_psi": vp_true, "var_alpha": va_true, "share_driver": va_true / tot, "share_road": vp_true / tot}
    log("  indirect inference: driver share " + ", ".join(f"{k} {v['share_driver']:.0%}" for k, v in ii.items()))

    # ---------------- 2) simulation at the corrected variances: 4 truths x reps, 2a vs 2b
    vps = [v["var_psi"] for v in ii.values() if np.isfinite(v["var_psi"])]
    sd_p = float(np.sqrt(np.mean(vps))) if vps else float(np.sqrt(plug["2a"]["var_psi"]))
    sd_a = float(np.sqrt(np.mean([v["var_alpha"] for v in ii.values()])))
    tasks = [(kind, sd_a, sd_p, SEED + 10_000 + 100 * k + r, ["2a", "2b"], "sim")
             for k, kind in enumerate(DGPS) for r in range(reps)]
    sim = pd.DataFrame(run_tasks(tasks, payload, workers))
    ref = sim["add_stat"].dropna().to_numpy()
    p_add = float((np.sum(ref >= stat_obs) + 1) / (len(ref) + 1))
    log(f"  simulation: {len(tasks)} data sets x 2 estimators done")

    # ---------------- traffic sensitivity: add log(speed / free-flow speed)
    Z2 = c[["peak", "log_ratio"]].to_numpy().astype(float)
    Fr = fit(d, s, km, y, nD, nS, Z=Z2, X=X, L=L, tau0=hp["2b"][0], taug=hp["2b"][1])
    sh_r = shares(Fr.alpha, Fr.psi, d, s, km)
    r_a = np.corrcoef(Fr.alpha, F2b.alpha)[0, 1]
    r_p = np.corrcoef(Fr.psi, F2b.psi)[0, 1]

    # ---------------- outputs
    out = root / "results" / "phase2b"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{city}_{event}"
    grid.to_csv(out / f"{tag}_penalty_grid.csv", index=False)
    sim.to_csv(out / f"{tag}_simulation.csv", index=False)
    add_tab.reset_index().to_csv(out / f"{tag}_additivity_10x10.csv", index=False)
    pd.DataFrame({"driver_id": drivers, "alpha_2a": fits["2a"].alpha, "alpha_2b": F2b.alpha,
                  "alpha_speed_ratio": Fr.alpha}).to_csv(out / f"{tag}_drivers.csv", index=False)
    pd.DataFrame({"segment": segs, "drivers": ndrv, "psi_2a": fits["2a"].psi, "psi_features": fits["features"].psi,
                  "psi_2b": F2b.psi, "prior_mean_Xgamma": X @ F2b.gamma}).to_csv(out / f"{tag}_segments.csv.gz", index=False)

    def devof(k):
        v = hp[k]
        fam = "2a" if k == "2a" else "2b"
        return grid.loc[(grid.family == fam) & (grid.tau0 == v[0]) & (grid.tau_g == v[1]), "heldout_deviance"].iloc[0]

    def dev_pct(a, b):
        return 100 * (devof(a) - devof(b)) / devof(b)

    S = sim.groupby(["dgp", "est"])[["r_alpha", "r_psi_all", "r_psi_5plus", "r_psi_1", "rmse_psi", "true_share", "est_share"]].mean()
    lines = [f"{city.upper()}  (event {event}; {len(c):,} cells, {nD} drivers, {nS:,} segments; reps {reps})",
             "  held-out deviance: " + ", ".join(f"{k} {grid.loc[(grid.family == ('2a' if k == '2a' else '2b')) & (grid.tau0 == v[0]) & (grid.tau_g == v[1]), 'heldout_deviance'].iloc[0]:,.1f} (tau0={v[0]:g}, tau_g={v[1]:g})" for k, v in hp.items()),
             f"  held-out deviance change: features vs 2a {dev_pct('features', '2a'):+.1f}%, 2b vs 2a {dev_pct('2b', '2a'):+.1f}%, "
             f"2b vs features {dev_pct('2b', 'features'):+.1f}%",
             "  plug-in driver share: " + ", ".join(f"{k} {plug[k]['share_driver']:.0%}" for k in plug),
             "  bias-corrected (indirect inference, 2b) driver share by truth shape: "
             + ", ".join(f"{k} {v['share_driver']:.0%}" for k, v in ii.items())
             + f"  -> range {min(v['share_driver'] for v in ii.values()):.0%}-{max(v['share_driver'] for v in ii.values()):.0%}"
             + "; implied sd(psi): " + ", ".join(f"{k} {np.sqrt(v['var_psi']):.2f}" for k, v in ii.items()),
             f"  peak effect on braking rate: x{np.exp(F2b.beta[0]):.2f};  overdispersion phi {phi:.2f}",
             f"  additivity 10x10: max |O/E-1| {add_tab['rel'].abs().max():.2f}, stat {stat_obs:.1f}, "
             f"p = {p_add:.2f} against {len(ref)} additive simulations (same shrinkage)",
             f"  simulation truth: sd(alpha) {sd_a:.2f}, sd(psi) {sd_p:.2f} (from indirect inference)",
             f"  speed-ratio control: corr(alpha) {r_a:.3f}, corr(psi) {r_p:.3f}, driver share {sh_r['share_driver']:.0%} (vs {plug['2b']['share_driver']:.0%})",
             "  simulation (mean of repeats)       r_alpha  r_psi all  >=5 drv  1 drv   rmse_psi  true share  est share"]
    for (kind, est), r in S.iterrows():
        lines.append(f"    {kind:<13} {est:<3}                 {r.r_alpha:6.2f}   {r.r_psi_all:6.2f}   {r.r_psi_5plus:6.2f}  {r.r_psi_1:6.2f}   "
                     f"{r.rmse_psi:6.3f}     {r.true_share:6.0%}     {r.est_share:6.0%}")
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B", "brake_C", "accel_A"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--min-metres", type=float, default=20.0)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="cuda = PyTorch on the graphics card (simulations run one after another); "
                         "cpu = scipy with parallel processes")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)),
                    help="parallel processes for the simulations")
    args = ap.parse_args()
    root = Path(args.root)
    global FIT
    if args.device == "cuda":
        import functools
        from models.akm_torch import fit_torch, gpu_available
        if not gpu_available():
            raise SystemExit("PyTorch does not see a CUDA GPU; run with --device cpu")
        FIT = functools.partial(fit_torch, device="cuda")
        args.workers = 1
        import torch
        log(f"device: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    else:
        log(f"device: CPU, {args.workers} parallel processes")
    rep = []
    for city in args.cities:
        lines = run_city(root, city, args.event, args.reps, args.min_metres, args.workers)
        print("\n".join(lines), flush=True)
        rep += lines + [""]
    f = root / "results" / "phase2b" / f"phase2b_report_{args.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
