"""
Phase 2c - optimized prior and shape-free variance shares (development data only; nothing locked is read).

Changes against phase 2b:
  1. NPMLE (nonparametric empirical Bayes): the distribution of the road effect and of the driver effect
     is estimated from the data on a grid, with no assumed shape. Variance shares come from these
     distributions (exposure-weighted), and posterior means give a second set of psi estimates.
  2. Prior features: + traffic signals, stop, give-way, pedestrian and rail crossings, junction street
     counts, sinuosity, max speed and lanes (results/phase2c/<city>_segment_features.csv).
  3. Traffic: centred peak indicator + peak x (signal, stop, crossing, junction size, AADT, major road),
     ridge-penalized (lam_z chosen on held-out deviance); psi = road effect at the average time mix.
Stability: the shares are re-estimated on 20 driver bootstrap samples (different seeds), and checked
in simulations whose truth has four different shapes (iid, smooth, heavy-tailed, covariate-driven).

Usage (from D:\\hiwa\\IOT02):
    python step2c_phase2c.py                       # definition A, three cities
    python step2c_phase2c.py --event brake_B --boot 10 --reps 3
Outputs: results\\phase2c\\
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

from step2_phase2b import build_cells, additivity_stat
from features.segments import feature_matrix, laplacian
from features.micro import feature_matrix_micro
from models.akm import fit, predict, deviance, shares, wvar
from models.npmle import npmle_poisson
from eval.simulate import draw_psi, recovery

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
SHAPES = ["iid", "smooth", "heavy", "covariate"]
GRID_SEG = np.linspace(-8, 6, 141)
GRID_DRV = np.linspace(-5, 5, 201)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def neighbour_operator(L):
    """Row-normalized neighbour average (self excluded), from the weighted Laplacian."""
    import scipy.sparse as sp
    W = (sp.diags(L.diagonal()) - L).tocsr()
    rs = np.asarray(W.sum(axis=1)).ravel()
    return sp.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ W


def np_shares(F, d, s, km, y, Z, X, nD, nS, S=None):
    """Shape-free shares by NPMLE. The road effect is psi_j = m_j + u_j with u_j ~ G (any shape):
    m_j = X gamma (location 'feat'), or X gamma + neighbour average of the fitted residuals
    (location 'graph', S given; the segment's own data are not in its location)."""
    base = F.mu + (Z @ F.beta if Z.shape[1] else 0.0)
    xg = X @ F.gamma
    loc = xg if S is None else xg + S @ (F.psi - xg)
    Ec = km * np.exp(base + F.alpha[d] + loc[s])
    yj, Ej, wj = np.bincount(s, y, nS), np.bincount(s, Ec, nS), np.bincount(s, km, nS)
    keep = wj > 0
    R = npmle_poisson(yj[keep], Ej[keep], wj[keep], GRID_SEG, iters=400, tol=1e-8)
    u = np.zeros(nS)
    u[keep] = R["post_mean"]
    psi_np = loc + u
    vp = wvar(loc[keep], wj[keep]) + R["var"]
    Ed = km * np.exp(base + psi_np[s])
    yi, Ei, wi = np.bincount(d, y, nD), np.bincount(d, Ed, nD), np.bincount(d, km, nD)
    ok = wi > 0
    Rd = npmle_poisson(yi[ok], Ei[ok], wi[ok], GRID_DRV, iters=2000, tol=1e-10)
    va = Rd["var"]
    a_np = np.zeros(nD)
    a_np[ok] = Rd["post_mean"]
    A, P = a_np[d], psi_np[s]
    c2 = 2 * float(np.average((A - np.average(A, weights=km)) * (P - np.average(P, weights=km)), weights=km))
    tot = va + vp + c2
    return {"share_driver": va / tot, "share_road": vp / tot, "var_alpha": va, "var_psi": vp, "2cov": c2,
            "psi_np": psi_np, "alpha_np": a_np}


_G: dict = {}


def _init(p):
    _G.update(p)


def _work(t):
    g = _G
    d, s, km, y, nD, nS, L = g["d"], g["s"], g["km"], g["y"], g["nD"], g["nS"], g["L"]
    if t["type"] == "grid":
        tr, ho = ~g["hold"], g["hold"]
        Z = g[t["Z"]]
        X = g[t["X"]] if t["X"] else None
        F = fit(d[tr], s[tr], km[tr], y[tr], nD, nS, Z=Z[tr], X=X, L=L, tau0=t["tau0"], taug=t["taug"], lam_z=t["lam_z"])
        return {**t, "dev": deviance(y[ho], predict(F, d[ho], s[ho], km[ho], Z[ho]))}
    rng = np.random.default_rng(t["seed"])
    hp = g["hp2c"]
    Sg = g["S"]
    if t["type"] == "pboot":  # parametric bootstrap: data drawn from the fitted model, everything re-estimated
        ys = rng.poisson(km * np.exp(np.clip(g["eta_hat"], -30, 15))).astype(float)
        F = fit(d, s, km, ys, nD, nS, Z=g["Z2c"], X=g["X2c"], L=L, tau0=hp[0], taug=hp[1], lam_z=hp[2])
        a = np_shares(F, d, s, km, ys, g["Z2c"], g["X2c"], nD, nS)
        b = np_shares(F, d, s, km, ys, g["Z2c"], g["X2c"], nD, nS, S=Sg)
        return {"type": "pboot", "seed": t["seed"], "share_feat": a["share_driver"], "share_graph": b["share_driver"]}
    if t["type"] == "sub":  # 80% of drivers, without replacement
        pick = np.sort(rng.choice(nD, int(round(0.8 * nD)), replace=False))
        idx = np.concatenate([g["cells_of"][k] for k in pick])
        dn = np.concatenate([np.full(len(g["cells_of"][k]), j) for j, k in enumerate(pick)])
        n2 = len(pick)
        sb, kb, yb, Zb = s[idx], km[idx], y[idx], g["Z2c"][idx]
        F = fit(dn, sb, kb, yb, n2, nS, Z=Zb, X=g["X2c"], L=L, tau0=hp[0], taug=hp[1], lam_z=hp[2])
        a = np_shares(F, dn, sb, kb, yb, Zb, g["X2c"], n2, nS)
        b = np_shares(F, dn, sb, kb, yb, Zb, g["X2c"], n2, nS, S=Sg)
        return {"type": "sub", "seed": t["seed"], "share_feat": a["share_driver"], "share_graph": b["share_driver"]}
    # simulation
    a_t = rng.normal(0, g["sd_a"], nD)
    p_t = draw_psi(t["shape"], g["sd_p"], g["X2c"], g["gamma2c"], g["psi2b"], L, rng)
    eta = np.clip(g["base2c"] + a_t[d] + p_t[s], -30, 15)
    ys = rng.poisson(km * np.exp(eta)).astype(float)
    tv = shares(a_t, p_t, d, s, km)
    hb = g["hp2b"]
    Fb = fit(d, s, km, ys, nD, nS, Z=g["Z2b"], X=g["X2b"], L=L, tau0=hb[0], taug=hb[1])
    Fc = fit(d, s, km, ys, nD, nS, Z=g["Z2c"], X=g["X2c"], L=L, tau0=hp[0], taug=hp[1], lam_z=hp[2])
    sh = np_shares(Fc, d, s, km, ys, g["Z2c"], g["X2c"], nD, nS)
    shg = np_shares(Fc, d, s, km, ys, g["Z2c"], g["X2c"], nD, nS, S=Sg)
    nd = g["ndrv"]
    out = {"type": "sim", "shape": t["shape"], "seed": t["seed"], "true_share": tv["share_driver"],
           "np_share": sh["share_driver"], "npg_share": shg["share_driver"], "plug2c_share": shares(Fc.alpha, Fc.psi, d, s, km)["share_driver"],
           "plug2b_share": shares(Fb.alpha, Fb.psi, d, s, km)["share_driver"]}
    for name, p_hat in (("2b", Fb.psi), ("2c", Fc.psi), ("2cNP", sh["psi_np"]), ("2cNPg", shg["psi_np"])):
        r = recovery(Fc.alpha, a_t, p_hat, p_t, nd)
        out[f"r1_{name}"], out[f"rall_{name}"] = r["r_psi_1"], r["r_psi_all"]
    m = predict(Fc, d, s, km, g["Z2c"])
    phi = float(np.sum((ys - m) ** 2 / m) / max(len(ys) - nD - nS, 1))
    out["add_stat"] = additivity_stat(Fc, d, s, km, ys, g["Z2c"], phi)[0]
    return out


def run(tasks, payload, workers):
    if workers <= 1:
        _init(payload)
        return [_work(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(payload,)) as ex:
        return list(ex.map(_work, tasks))


def run_city(root, city, event, reps, boot, workers):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    c, seg_tab = build_cells(root, city, event, 20.0)
    d_codes, drivers = pd.factorize(c["driver_id"])
    s_codes, segs = pd.factorize(c["segment"])
    d, s = d_codes.astype(np.int64), s_codes.astype(np.int64)
    nD, nS = len(drivers), len(segs)
    km = c["metres"].to_numpy() / 1000
    y = c["y"].to_numpy().astype(float)
    peak = c["peak"].to_numpy().astype(float)
    ndrv = c.groupby(s_codes)["driver_id"].nunique().reindex(range(nS)).to_numpy()
    X2b, _, info = feature_matrix(pd.Index(segs), seg_tab)
    L = laplacian(pd.Index(segs), info)
    X2c, names, _, Xint, int_names = feature_matrix_micro(pd.Index(segs), seg_tab,
                                                          root / "results" / "phase2c" / f"{city}_segment_features.csv")
    pc = peak - peak.mean()
    Z2b = peak[:, None]
    Z2c = np.column_stack([pc, pc[:, None] * Xint[s]])
    hold = rng.random(len(y)) < 0.2
    cells_of = [np.where(d == k)[0] for k in range(nD)]
    payload = dict(d=d, s=s, km=km, y=y, nD=nD, nS=nS, L=L, hold=hold, Z2b=Z2b, Z2c=Z2c, X2b=X2b, X2c=X2c,
                   ndrv=ndrv, cells_of=cells_of)
    log(f"{city}: {len(y):,} cells, {nD} drivers, {nS:,} segments, {int(y.sum()):,} {event}; "
        f"{X2c.shape[1]} prior features (2b had {X2b.shape[1]}), {Z2c.shape[1] - 1} peak interactions")

    # ---- penalties on held-out deviance (same split for 2b and 2c)
    g1 = [dict(type="grid", fam="2b", Z="Z2b", X="X2b", tau0=t0_, taug=1.0, lam_z=0.0) for t0_ in (0.03, 0.1, 0.3)]
    g1 += [dict(type="grid", fam="2c", Z="Z2c", X="X2c", tau0=t0_, taug=tg, lam_z=100.0)
           for t0_ in (0.03, 0.1, 0.3, 1.0, 3.0) for tg in (0.0, 1.0, 3.0)]
    r1 = pd.DataFrame(run(g1, payload, workers))
    b2b = r1[r1.fam == "2b"].sort_values("dev").iloc[0]
    b2c = r1[r1.fam == "2c"].sort_values("dev").iloc[0]
    b2c_ng = r1[(r1.fam == "2c") & (r1.taug == 0)].sort_values("dev").iloc[0]
    g2 = [dict(type="grid", fam="2c", Z="Z2c", X="X2c", tau0=b2c.tau0, taug=b2c.taug, lam_z=lz) for lz in (10.0, 1000.0)]
    r2 = pd.DataFrame(run(g2, payload, workers))
    allc = pd.concat([r1[r1.fam == "2c"], r2]).sort_values("dev")
    best = allc.iloc[0]
    hp2b, hp2c = (b2b.tau0, 1.0), (best.tau0, best.taug, best.lam_z)
    grid = pd.concat([r1, r2])
    log(f"  penalties: 2b tau0={hp2b[0]:g}; 2c tau0={hp2c[0]:g} tau_g={hp2c[1]:g} lam_z={hp2c[2]:g}")

    # ---- full fits and shape-free shares
    Fb = fit(d, s, km, y, nD, nS, Z=Z2b, X=X2b, L=L, tau0=hp2b[0], taug=hp2b[1])
    Fc = fit(d, s, km, y, nD, nS, Z=Z2c, X=X2c, L=L, tau0=hp2c[0], taug=hp2c[1], lam_z=hp2c[2])
    plug_b, plug_c = shares(Fb.alpha, Fb.psi, d, s, km), shares(Fc.alpha, Fc.psi, d, s, km)
    S_op = neighbour_operator(L)
    npr = np_shares(Fc, d, s, km, y, Z2c, X2c, nD, nS)
    npg = np_shares(Fc, d, s, km, y, Z2c, X2c, nD, nS, S=S_op)
    m = predict(Fc, d, s, km, Z2c)
    phi = float(np.sum((y - m) ** 2 / m) / max(len(y) - nD - nS, 1))
    stat_obs, _ = additivity_stat(Fc, d, s, km, y, Z2c, phi)
    log(f"  NPMLE driver share (real data): feature location {npr['share_driver']:.1%}, graph location {npg['share_driver']:.1%}")

    payload.update(hp2b=hp2b, hp2c=hp2c, gamma2c=Fc.gamma, psi2b=Fb.psi, base2c=Fc.mu + Z2c @ Fc.beta,
                   sd_a=float(np.sqrt(npg["var_alpha"])), sd_p=float(np.sqrt(npg["var_psi"])), S=S_op,
                   eta_hat=Fc.mu + Z2c @ Fc.beta + npg["alpha_np"][d] + npg["psi_np"][s])
    # ---- stability over seeds: parametric bootstrap and 80% driver subsamples
    nb = max(1, boot // 2)
    B = pd.DataFrame(run([dict(type="pboot", seed=SEED + 50_000 + b) for b in range(nb)]
                         + [dict(type="sub", seed=SEED + 70_000 + b) for b in range(nb)], payload, workers))
    log(f"  stability: {len(B)} re-estimations done")
    # ---- simulations with four truth shapes
    S = pd.DataFrame(run([dict(type="sim", shape=sh, seed=SEED + 60_000 + 100 * k + r)
                          for k, sh in enumerate(SHAPES) for r in range(reps)], payload, workers))
    p_add = float((np.sum(S["add_stat"] >= stat_obs) + 1) / (len(S) + 1))
    log(f"  simulations: {len(S)} data sets done")

    out = root / "results" / "phase2c"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{city}_{event}"
    grid.to_csv(out / f"{tag}_penalty_grid.csv", index=False)
    B.to_csv(out / f"{tag}_bootstrap.csv", index=False)
    S.to_csv(out / f"{tag}_simulation.csv", index=False)
    pd.DataFrame({"driver_id": drivers, "alpha_2b": Fb.alpha, "alpha_2c": Fc.alpha, "alpha_np": npr["alpha_np"],
                  "alpha_npg": npg["alpha_np"]}
                 ).to_csv(out / f"{tag}_drivers.csv", index=False)
    pd.DataFrame({"segment": segs, "drivers": ndrv, "psi_2b": Fb.psi, "psi_2c": Fc.psi, "psi_np": npr["psi_np"], "psi_npg": npg["psi_np"],
                  "prior_mean": X2c @ Fc.gamma}).to_csv(out / f"{tag}_segments.csv.gz", index=False)
    pd.DataFrame({"feature": names, "gamma": Fc.gamma}).to_csv(out / f"{tag}_prior_coefficients.csv", index=False)

    dv = lambda r: float(r.dev)  # noqa: E731
    pct = lambda a, b: 100 * (a - b) / b  # noqa: E731
    St = S.groupby("shape").agg(true=("true_share", "mean"), np_mean=("np_share", "mean"), np_sd=("np_share", "std"),
                                npg_mean=("npg_share", "mean"), npg_sd=("npg_share", "std"),
                                plug2c=("plug2c_share", "mean"), plug2b=("plug2b_share", "mean"),
                                r1_2b=("r1_2b", "mean"), r1_2c=("r1_2c", "mean"), r1_np=("r1_2cNP", "mean"), r1_npg=("r1_2cNPg", "mean"),
                                ra_2b=("rall_2b", "mean"), ra_2c=("rall_2c", "mean"), ra_np=("rall_2cNP", "mean"), ra_npg=("rall_2cNPg", "mean"))
    inter = ", ".join(f"{n} {np.exp(b):.2f}" for n, b in zip(["peak"] + int_names, Fc.beta))
    lines = [
        f"{city.upper()}  (event {event}; {len(y):,} cells, {nD} drivers, {nS:,} segments; boot {boot}, reps {reps})",
        f"  held-out deviance: 2b {dv(b2b):,.1f} | 2c without graph {dv(b2c_ng):,.1f} | 2c {dv(best):,.1f}  "
        f"-> 2c vs 2b {pct(dv(best), dv(b2b)):+.1f}%, graph inside 2c {pct(dv(best), dv(b2c_ng)):+.1f}%",
        f"  penalties: 2b tau0={hp2b[0]:g}; 2c tau0={hp2c[0]:g}, tau_g={hp2c[1]:g}, lam_z={hp2c[2]:g}",
        f"  peak multipliers (per sd of feature): {inter}",
        f"  driver share: plug-in 2b {plug_b['share_driver']:.1%}, plug-in 2c {plug_c['share_driver']:.1%}, "
        f"NPMLE feature-located {npr['share_driver']:.1%}, NPMLE graph-located {npg['share_driver']:.1%}",
    ]
    for kind, lab in (("pboot", "parametric bootstrap"), ("sub", "80% driver subsamples")):
        b = B[B.type == kind]
        lines.append(f"  {lab} ({len(b)} seeds): feature-located mean {b.share_feat.mean():.1%} sd {b.share_feat.std():.1%} "
                     f"[{b.share_feat.min():.1%}-{b.share_feat.max():.1%}]; graph-located mean {b.share_graph.mean():.1%} "
                     f"sd {b.share_graph.std():.1%} [{b.share_graph.min():.1%}-{b.share_graph.max():.1%}]")
    lines += [
        f"  additivity (2c): stat {stat_obs:.1f}, p = {p_add:.2f} against {len(S)} simulations",
        f"  overdispersion phi {phi:.2f}",
        "  simulation by truth shape   true    NP-feat (sd)    NP-graph (sd)   plug-in 2c  plug-in 2b | psi 1-driver 2b / 2c / NP-feat / NP-graph | psi all 2b / 2c / NP-feat / NP-graph",
    ]
    for sh, r in St.iterrows():
        lines.append(f"    {sh:<12}           {r.true:5.1%}   {r.np_mean:5.1%} ({r.np_sd:4.1%})   {r.npg_mean:5.1%} ({r.npg_sd:4.1%})   "
                     f"{r.plug2c:5.1%}      {r.plug2b:5.1%}   |  {r.r1_2b:.2f} / {r.r1_2c:.2f} / {r.r1_np:.2f} / {r.r1_npg:.2f}"
                     f"   |  {r.ra_2b:.2f} / {r.ra_2c:.2f} / {r.ra_np:.2f} / {r.ra_npg:.2f}")
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B", "brake_C", "accel_A"])
    ap.add_argument("--reps", type=int, default=5, help="simulated data sets per truth shape")
    ap.add_argument("--boot", type=int, default=20, help="re-estimations for share stability (half parametric bootstrap, half 80% driver subsamples)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    root = Path(a.root)
    log(f"device: CPU, {a.workers} parallel processes")
    rep = []
    for city in a.cities:
        lines = run_city(root, city, a.event, a.reps, a.boot, a.workers)
        print("\n".join(lines), flush=True)
        rep += lines + [""]
    f = root / "results" / "phase2c" / f"phase2c_report_{a.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
