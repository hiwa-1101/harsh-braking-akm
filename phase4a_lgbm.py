"""
Phase 4a - machine-learning benchmark: LightGBM Poisson against the phase-2c AKM model
(development data only; locked test files are not read; frozen results are only read).

Same cells and the SAME 20% held-out split as phase 2c (seed 2026, first draw after build_cells),
so held-out deviances are directly comparable with results/phase2c/<city>_<event>_penalty_grid.csv.

Models (all with log(km) offset, Poisson loss):
  2c        the AKM model of phase 2c, refitted on the training cells with its chosen penalties
            (its deviance must equal the frozen grid value: a check that the split is identical)
  L-road    LightGBM on road features + peak only (no driver information)
  L-TE      + out-of-fold target encodings: driver rate, segment rate, neighbour-segment rate,
            and their training exposures (5-fold within training, so no row sees its own outcome)
  L-hybrid  LightGBM boosted from the 2c prediction (init_score): finds what the additive model
            misses (driver x road interactions, nonlinearity). 2c offsets for training rows are
            out-of-fold (5 refits), so the booster cannot learn 2c's in-sample overfit.
Tuning: a small grid (same protocol as 2c: chosen by held-out deviance); number of trees by early
stopping on 10% of the TRAINING cells, never on the held-out cells.

Usage (from D:\\hiwa\\IOT02):
    pip install lightgbm
    python phase4a_lgbm.py                    # definition A
    python phase4a_lgbm.py --event brake_B
Outputs: results\\phase4\\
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
import scipy.sparse as sp

from step2_phase2b import build_cells
from features.segments import laplacian, feature_matrix
from features.micro import feature_matrix_micro
from models.akm import fit, deviance

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
NCPU = os.cpu_count() or 4
GRID = [dict(num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
        for nl in (15, 63) for md in (50, 300) for l2 in (1.0, 10.0)]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def neighbour_operator(L):
    W = (sp.diags(L.diagonal()) - L).tocsr()
    rs = np.asarray(W.sum(axis=1)).ravel()
    return sp.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ W


def encode(src, dst, d, s, km, y, nD, nS, S, r0):
    """Rates from rows `src`, written for rows `dst` (log of shrunk rate / global rate)."""
    yd, kd = np.bincount(d[src], y[src], nD), np.bincount(d[src], km[src], nD)
    ys, ks = np.bincount(s[src], y[src], nS), np.bincount(s[src], km[src], nS)
    te_d = np.log((yd + 20 * r0) / (kd + 20) / r0)
    te_s = np.log((ys + 2 * r0) / (ks + 2) / r0)
    te_n = S @ te_s
    return np.column_stack([te_d[d[dst]], np.log1p(kd)[d[dst]], te_s[s[dst]], np.log1p(ks)[s[dst]],
                            te_n[s[dst]], (S @ np.log1p(ks))[s[dst]]])


_G: dict = {}


def _init(p):
    _G.update(p)


def _fold_fit(idx):
    g = _G
    tr = idx
    F = fit(g["d"][tr], g["s"][tr], g["km"][tr], g["y"][tr], g["nD"], g["nS"], Z=g["Z"][tr], X=g["X"], L=g["L"],
            tau0=g["hp"][0], taug=g["hp"][1], lam_z=g["hp"][2])
    return F


def eta_of(F, d, s, Z):
    return F.mu + (Z @ F.beta if Z.shape[1] else 0.0) + F.alpha[d] + F.psi[s]


def lgb_fit(Xtr, ytr, off_tr, Xho, off_ho, prm, seed):
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    es = rng.random(len(ytr)) < 0.10
    p = dict(objective="poisson", learning_rate=0.03, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             verbose=-1, num_threads=NCPU, seed=seed, deterministic=True, force_row_wise=True, **prm)
    dt = lgb.Dataset(Xtr[~es], ytr[~es], init_score=off_tr[~es], free_raw_data=False)
    dv = lgb.Dataset(Xtr[es], ytr[es], init_score=off_tr[es], reference=dt)
    b = lgb.train(p, dt, num_boost_round=4000, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    m = np.exp(b.predict(Xho, raw_score=True, num_iteration=b.best_iteration) + off_ho)
    return b, m


def run_city(root, city, event, workers):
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
    _, _, info = feature_matrix(pd.Index(segs), seg_tab)
    L = laplacian(pd.Index(segs), info)
    S = neighbour_operator(L)
    X2c, names, _, Xint, _ = feature_matrix_micro(pd.Index(segs), seg_tab,
                                                  root / "results" / "phase2c" / f"{city}_segment_features.csv")
    pc = peak - peak.mean()
    Z = np.column_stack([pc, pc[:, None] * Xint[s]])
    hold = rng.random(len(y)) < 0.2          # identical to phase 2c
    tr_idx, ho_idx = np.where(~hold)[0], np.where(hold)[0]
    off = np.log(km)

    grid = pd.read_csv(root / "results" / "phase2c" / f"{city}_brake_A_penalty_grid.csv")  # B uses A penalties (as in steps 3a-3e)
    g2c = grid[grid["fam"] == "2c"].sort_values("dev").iloc[0]
    frz = f"{float(g2c.dev):,.1f}" if event == "brake_A" else "none for B: penalties taken from A"
    hp = (float(g2c.tau0), float(g2c.taug), float(g2c.lam_z))
    log(f"{city}: {len(y):,} cells ({hold.sum():,} held out), {nD} drivers, {nS:,} segments; "
        f"2c penalties tau0={hp[0]:g} tau_g={hp[1]:g} lam_z={hp[2]:g}")

    # ---- 2c on all training cells (check) + out-of-fold 2c for training rows
    folds = np.random.default_rng(SEED + 4).integers(0, 5, len(tr_idx))
    payload = dict(d=d, s=s, km=km, y=y, nD=nD, nS=nS, Z=Z, X=X2c, L=L, hp=hp)
    jobs = [tr_idx] + [tr_idx[folds != k] for k in range(5)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, 6), initializer=_init, initargs=(payload,)) as ex:
            Fs = list(ex.map(_fold_fit, jobs))
    else:
        _init(payload)
        Fs = [_fold_fit(j) for j in jobs]
    F = Fs[0]
    eta_ho = eta_of(F, d[ho_idx], s[ho_idx], Z[ho_idx])
    dev_2c = deviance(y[ho_idx], km[ho_idx] * np.exp(eta_ho))
    eta_oof = np.empty(len(tr_idx))
    for k in range(5):
        r = tr_idx[folds == k]
        eta_oof[folds == k] = eta_of(Fs[k + 1], d[r], s[r], Z[r])
    log(f"  2c refit: held-out deviance {dev_2c:,.1f} (frozen grid value {frz})")

    # ---- features
    Xroad = np.column_stack([X2c[s], peak])
    r0 = y[tr_idx].sum() / km[tr_idx].sum()
    TE_tr = np.empty((len(tr_idx), 6))
    for k in range(5):
        m = folds == k
        TE_tr[m] = encode(tr_idx[~m], tr_idx[m], d, s, km, y, nD, nS, S, r0)
    TE_ho = encode(tr_idx, ho_idx, d, s, km, y, nD, nS, S, r0)
    te_names = ["te_driver", "log_km_driver", "te_segment", "log_km_segment", "te_neighbours", "log_km_neighbours"]
    Xte_tr, Xte_ho = np.column_stack([Xroad[tr_idx], TE_tr]), np.column_stack([Xroad[ho_idx], TE_ho])
    Xh_tr = np.column_stack([Xte_tr, eta_oof])
    Xh_ho = np.column_stack([Xte_ho, eta_ho])

    variants = {
        "L-road": (Xroad[tr_idx], off[tr_idx], Xroad[ho_idx], off[ho_idx]),
        "L-TE": (Xte_tr, off[tr_idx], Xte_ho, off[ho_idx]),
        "L-hybrid": (Xh_tr, off[tr_idx] + eta_oof, Xh_ho, off[ho_idx] + eta_ho),
    }
    rows, best = [], {}
    null_m = km[ho_idx] * r0
    dev_null = deviance(y[ho_idx], null_m)
    for v, (A, oa, B, ob) in variants.items():
        for j, prm in enumerate(GRID):
            b, m = lgb_fit(A, y[tr_idx], oa, B, ob, prm, SEED + j)
            dv = deviance(y[ho_idx], m)
            rows.append(dict(city=city, event=event, variant=v, **prm, trees=b.best_iteration, dev=dv))
            if v not in best or dv < best[v][0]:
                best[v] = (dv, b)
        log(f"  {v}: best held-out deviance {best[v][0]:,.1f}")
    feat_names = names + ["peak"] + te_names + ["eta_2c"]
    imp = pd.DataFrame({"feature": feat_names[:len(best["L-hybrid"][1].feature_importance())],
                        "gain_L-TE": np.r_[best["L-TE"][1].feature_importance("gain"), 0.0],
                        "gain_L-hybrid": best["L-hybrid"][1].feature_importance("gain")})

    out = root / "results" / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"4a_{city}_{event}_grid.csv", index=False)
    imp.sort_values("gain_L-TE", ascending=False).to_csv(out / f"4a_{city}_{event}_importance.csv", index=False)

    pct = lambda a: 100 * (a - dev_2c) / dev_2c  # noqa: E731
    lines = [f"{city.upper()}  (event {event}; {len(y):,} cells, {hold.sum():,} held out)",
             f"  held-out deviance: null {dev_null:,.1f} | 2c (AKM) {dev_2c:,.1f}  [frozen {frz}]"]
    for v in variants:
        lines.append(f"  {v:<9} {best[v][0]:,.1f}   vs 2c {pct(best[v][0]):+.2f}%")
    top = imp.sort_values("gain_L-TE", ascending=False).head(5)
    lines.append("  L-TE top features (gain share): " + ", ".join(
        f"{r.feature} {r['gain_L-TE'] / imp['gain_L-TE'].sum():.0%}" for _, r in top.iterrows()))
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B"])
    ap.add_argument("--workers", type=int, default=max(1, min(6, NCPU - 1)))
    a = ap.parse_args()
    import lightgbm
    log(f"lightgbm {lightgbm.__version__}, {NCPU} CPU threads")
    root = Path(a.root)
    rep = []
    for city in a.cities:
        lines = run_city(root, city, a.event, a.workers)
        print("\n".join(lines), flush=True)
        rep += lines + [""]
    f = root / "results" / "phase4" / f"phase4a_report_{a.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
