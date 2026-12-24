"""
Phase 4a-2 - where does the LightGBM gain over 2c come from, and is it larger than chance?
(development data only; same cells and held-out split as phase 2c and 4a; reuses the 4a code).

Models (best grid setting of 4a reused for 2c / L-TE / L-hybrid; new variants get the same 8-setting grid):
  L-hybrid        boosted from 2c, sees road features + target encodings (TE) + eta_2c   (as in 4a)
  L-hybrid-noTE   boosted from 2c, sees road features + peak only
                  -> gain = nonlinearity / driver-x-road interaction on observed road features
  L-hybrid-TEonly boosted from 2c, sees TE + eta_2c only
                  -> gain = 2c shrinking alpha/psi too hard (a penalty issue, not new structure)
Uncertainty: 95% intervals of the deviance change against 2c from a bootstrap over DRIVERS
(2,000 draws; all held-out cells of a driver move together), which is conservative.

Usage (from D:\\hiwa\\IOT02):
    python phase4a2_ablation.py                  # definition A
    python phase4a2_ablation.py --event brake_B  # after phase4a_lgbm.py --event brake_B
Outputs: results\\phase4\\4a2_*
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from phase4a_lgbm import (ROOT, CITIES, SEED, GRID, NCPU, log, neighbour_operator, encode, _init, _fold_fit,
                          eta_of, lgb_fit)
from step2_phase2b import build_cells
from features.segments import laplacian, feature_matrix
from features.micro import feature_matrix_micro
from models.akm import deviance

B_DRAWS = 2000


def unit_dev(y, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / m), 0.0)
    return 2 * (t - (y - m))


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
    X2c, _, _, Xint, _ = feature_matrix_micro(pd.Index(segs), seg_tab,
                                              root / "results" / "phase2c" / f"{city}_segment_features.csv")
    pc = peak - peak.mean()
    Z = np.column_stack([pc, pc[:, None] * Xint[s]])
    hold = rng.random(len(y)) < 0.2
    tr_idx, ho_idx = np.where(~hold)[0], np.where(hold)[0]
    off = np.log(km)
    grid = pd.read_csv(root / "results" / "phase2c" / f"{city}_brake_A_penalty_grid.csv")  # B uses A penalties (as in steps 3a-3e)
    g2c = grid[grid["fam"] == "2c"].sort_values("dev").iloc[0]
    frz = f"{float(g2c.dev):,.1f}" if event == "brake_A" else "none for B: penalties taken from A"
    hp = (float(g2c.tau0), float(g2c.taug), float(g2c.lam_z))

    folds = np.random.default_rng(SEED + 4).integers(0, 5, len(tr_idx))
    payload = dict(d=d, s=s, km=km, y=y, nD=nD, nS=nS, Z=Z, X=X2c, L=L, hp=hp)
    jobs = [tr_idx] + [tr_idx[folds != k] for k in range(5)]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, 6)), initializer=_init, initargs=(payload,)) as ex:
        Fs = list(ex.map(_fold_fit, jobs))
    eta_ho = eta_of(Fs[0], d[ho_idx], s[ho_idx], Z[ho_idx])
    eta_oof = np.empty(len(tr_idx))
    for k in range(5):
        r = tr_idx[folds == k]
        eta_oof[folds == k] = eta_of(Fs[k + 1], d[r], s[r], Z[r])
    m2c = km[ho_idx] * np.exp(eta_ho)
    dev_2c = deviance(y[ho_idx], m2c)
    log(f"{city}: 2c held-out deviance {dev_2c:,.1f} (frozen {frz})")

    Xroad = np.column_stack([X2c[s], peak])
    r0 = y[tr_idx].sum() / km[tr_idx].sum()
    TE_tr = np.empty((len(tr_idx), 6))
    for k in range(5):
        m = folds == k
        TE_tr[m] = encode(tr_idx[~m], tr_idx[m], d, s, km, y, nD, nS, S, r0)
    TE_ho = encode(tr_idx, ho_idx, d, s, km, y, nD, nS, S, r0)
    oa, ob = off[tr_idx] + eta_oof, off[ho_idx] + eta_ho
    V = {
        "L-TE": (np.column_stack([Xroad[tr_idx], TE_tr]), off[tr_idx], np.column_stack([Xroad[ho_idx], TE_ho]), off[ho_idx]),
        "L-hybrid": (np.column_stack([Xroad[tr_idx], TE_tr, eta_oof]), oa,
                     np.column_stack([Xroad[ho_idx], TE_ho, eta_ho]), ob),
        "L-hybrid-noTE": (Xroad[tr_idx], oa, Xroad[ho_idx], ob),
        "L-hybrid-TEonly": (np.column_stack([TE_tr, eta_oof]), oa, np.column_stack([TE_ho, eta_ho]), ob),
    }
    g4 = pd.read_csv(root / "results" / "phase4" / f"4a_{city}_{event}_grid.csv")
    preds, rows = {"2c": m2c}, []
    for v, (A, a_off, Bm, b_off) in V.items():
        if v in ("L-TE", "L-hybrid"):   # reuse the 4a choice (same seed as in 4a)
            gv = g4[g4.variant == v].reset_index(drop=True)
            j = int(gv["dev"].idxmin())
            cand = [j]
        else:
            cand = range(len(GRID))
        best = None
        for j in cand:
            _, mh = lgb_fit(A, y[tr_idx], a_off, Bm, b_off, GRID[j], SEED + j)
            dv = deviance(y[ho_idx], mh)
            if v not in ("L-TE", "L-hybrid"):
                rows.append(dict(city=city, event=event, variant=v, **GRID[j], dev=dv))
            if best is None or dv < best[0]:
                best = (dv, mh)
        preds[v] = best[1]
        log(f"  {v}: held-out deviance {best[0]:,.1f}")

    # driver bootstrap of the % change against 2c
    dh = d[ho_idx]
    ud = {k: np.bincount(dh, unit_dev(y[ho_idx], m), nD) for k, m in preds.items()}
    W = np.random.default_rng(SEED + 9).multinomial(nD, np.full(nD, 1 / nD), size=B_DRAWS).astype(float)
    base = W @ ud["2c"]
    res = []
    for k in V:
        tot = ud[k].sum()
        bs = 100 * (W @ ud[k] - base) / base
        res.append(dict(city=city, event=event, variant=k, dev=tot, pct_vs_2c=100 * (tot - ud["2c"].sum()) / ud["2c"].sum(),
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_not_better=float(np.mean(bs >= 0))))
    R = pd.DataFrame(res)
    out = root / "results" / "phase4"
    pd.DataFrame(rows).to_csv(out / f"4a2_{city}_{event}_grid.csv", index=False)
    R.to_csv(out / f"4a2_{city}_{event}_summary.csv", index=False)
    pd.DataFrame({"y": y[ho_idx], "km": km[ho_idx], "driver": dh, "segment": s[ho_idx], **{f"m_{k}": m for k, m in preds.items()}}
                 ).to_csv(out / f"4a2_{city}_{event}_heldout_predictions.csv.gz", index=False)

    g = {r.variant: r for r in R.itertuples()}
    gain_h = dev_2c - g["L-hybrid"].dev
    lines = [f"{city.upper()}  (event {event}; 2c held-out deviance {dev_2c:,.1f}; 95% CI by driver bootstrap, {B_DRAWS} draws)"]
    for r in R.itertuples():
        lines.append(f"  {r.variant:<16} {r.dev:,.1f}  vs 2c {r.pct_vs_2c:+.2f}%  [{r.lo:+.2f}, {r.hi:+.2f}]  P(not better) {r.p_not_better:.3f}")
    if gain_h > 0:
        lines.append(f"  share of the L-hybrid gain reached by: road features alone (noTE) "
                     f"{(dev_2c - g['L-hybrid-noTE'].dev) / gain_h:.0%}, TE alone (TEonly) {(dev_2c - g['L-hybrid-TEonly'].dev) / gain_h:.0%}")
    lines.append("  note: all four variants searched the same 8 LightGBM settings (L-TE / L-hybrid choice reused from 4a,"
                 " same seed); settings and 2c penalties were chosen on the held-out cells, so every deviance is slightly"
                 " optimistic by the same procedure; the driver-bootstrap interval does not include this selection step")
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B"])
    ap.add_argument("--workers", type=int, default=max(1, min(6, NCPU - 1)))
    a = ap.parse_args()
    root = Path(a.root)
    rep = []
    for city in a.cities:
        lines = run_city(root, city, a.event, a.workers)
        print("\n".join(lines), flush=True)
        rep += lines + [""]
    f = root / "results" / "phase4" / f"phase4a2_report_{a.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
