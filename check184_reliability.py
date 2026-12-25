"""
Command 184 - is a segment's own braking a stable property of the road, and is R2 still safe?
(EXPLORATORY; braking data, and Philadelphia development crashes 2016-2019 for the final comparison)

The power check in 182 assumed that ALL extra spread in braking (gamma variance about 2) belongs to the
road. Part of it may be one driver or one trip braking several times. Here the 100 drivers are split into
two halves that share no driver. Only a real road property makes both halves brake more on the same
segment, so   persistent variance = sum (y1-E1)(y2-E2) / sum (E1*E2).
The power check is then repeated with only that persistent part linked to crashes.

RULE, written before running (A and B must agree):
  R2b holds if, at planted delta 0.5, power is >= 80% AND the upper limit of the real estimate is below
  the mean estimate that a planted 0.5 produces. If persistent variance is not above zero, the honest
  conclusion is "braking of single segments is not repeatable in these data", not "it is unrelated to crashes".

It never opens a locked_test folder and changes no existing file.
Writes results\\check184\\check184_report.txt
Usage (from D:\\hiwa\\IOT02):   python check184_reliability.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from check178_teacher import poisson_glm, raw_features, standardize
from check180_audit import seg_ll
from check182_ladder import FREEWAY, small_nb
from eval.crashmodel import nb_fit
from features.segments import road_class

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--sims", type=int, default=200)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "check184"
    out.mkdir(parents=True, exist_ok=True)
    lines, rule = [], []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "check184_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("CHECK 184 - repeatability of a segment's own braking (exploratory)")
    seg = pd.read_csv(root / "results" / "phase1" / "philadelphia_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    seg = seg[["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"]]
    dev = pd.read_csv(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv", dtype={"segment": "string"})
    micro = pd.read_csv(root / "results" / "phase2c" / "philadelphia_segment_features.csv", dtype={"segment": "string"})
    trips = pd.read_csv(root / "results" / "step1" / "philadelphia_trip_segment.csv.gz",
                        usecols=["driver_id", "segment", "peak", "metres", "brake_A", "brake_B"],
                        dtype={"driver_id": "string", "segment": "string"})

    for ev in ("brake_A", "brake_B"):
        cells = trips.groupby(["driver_id", "segment", "peak"], as_index=False).agg(metres=("metres", "sum"), y=(ev, "sum"))
        cells = cells[cells["metres"] >= 20]
        cells = cells.groupby(["driver_id", "segment"], as_index=False).agg(metres=("metres", "sum"), y=("y", "sum"))
        s = cells.groupby("segment", as_index=False).agg(metres=("metres", "sum"), events=("y", "sum"))
        s = s.merge(seg, on="segment", how="left").merge(micro, on="segment", how="left")
        X, _ = standardize(raw_features(s))
        km, ey = s["metres"].to_numpy() / 1000, s["events"].to_numpy(float)
        rate = np.exp(np.clip(X @ poisson_glm(ey, km, X), -30, 30))
        rate = rate * ey.sum() / np.sum(km * rate)
        E = km * rate
        k = float(np.exp(minimize_scalar(lambda t: -seg_ll(ey, E, np.exp(-t)).sum(), bounds=(-4, 5), method="bounded").x))
        s["expected"], s["own"] = E, np.log((ey + k) / (E + k))
        use = ((s["in_phl_city"] == 1) & s["length"].notna() & ~s["highway"].map(road_class).isin(FREEWAY)).to_numpy()

        # ------------------------------------------------- split drivers into two halves
        si = pd.Index(s["segment"]).get_indexer(cells["segment"])
        dr, names = pd.factorize(cells["driver_id"])
        yc, Ec, nS = cells["y"].to_numpy(float), cells["metres"].to_numpy() / 1000 * rate[si], len(s)
        rng = np.random.default_rng(2026)
        tile = pd.factorize(np.floor(s["mid_lon"].fillna(0) / 0.02).astype(int).astype(str) + "_" + np.floor(s["mid_lat"].fillna(0) / 0.02).astype(int).astype(str))[0]
        nt = tile.max() + 1
        # over all pairs of different drivers at once (the average over every possible split)
        r = yc - Ec
        num = (np.bincount(si, r, nS) ** 2 - np.bincount(si, r * r, nS)) / 2
        den = (np.bincount(si, Ec, nS) ** 2 - np.bincount(si, Ec * Ec, nS)) / 2
        pick = rng.integers(0, nt, (2000, nt))
        say(f"\n===== {ev} =====")
        say(f"1) SPREAD OF A SEGMENT'S OWN BRAKING; total gamma variance {1 / k:.2f} (this is what check 182 used)")
        vp = {}
        for label, m in (("all driven segments", np.ones(nS, bool)), ("city, no freeways", use)):
            v = num[m].sum() / den[m].sum()
            tn, td = np.bincount(tile[m], num[m], nt), np.bincount(tile[m], den[m], nt)
            lo, hi = np.percentile(tn[pick].sum(1) / np.maximum(td[pick].sum(1), 1e-12), [2.5, 97.5])
            vp[label] = (v, lo, hi)
            say(f"   persistent across different drivers | {label:<20} {v:6.2f} [{lo:+.2f}, {hi:+.2f}]")
        # intuitive version: do segments where half 1 braked more than expected also get more braking from half 2?
        ratio = {"half 1 braked": [], "half 1 did not brake": []}
        for _ in range(a.splits):
            h = (rng.permutation(len(names)) < len(names) // 2)[dr]
            y1 = np.bincount(si[h], yc[h], nS)
            y2, e1, e2 = np.bincount(si[~h], yc[~h], nS), np.bincount(si[h], Ec[h], nS), np.bincount(si[~h], Ec[~h], nS)
            both = (e1 > 0) & (e2 > 0)
            for n, m in (("half 1 braked", both & (y1 > 0)), ("half 1 did not brake", both & (y1 == 0))):
                ratio[n].append(y2[m].sum() / e2[m].sum())
        for n, v in ratio.items():
            say(f"   {n:<21}: half 2 observed / expected = {np.mean(v):.2f} (sd over {a.splits} splits {np.std(v):.2f})")

        # ------------------------------------------------- power with the persistent part only
        d = s[use].merge(dev[["segment", "crashes_dev_all"]], on="segment", how="left").reset_index(drop=True)
        y = d["crashes_dev_all"].fillna(0).to_numpy(float)
        R = raw_features(d)
        keep = [c for c in R.columns if c != "major_road" and (R[c] != R[c].mode()[0]).sum() >= 30]
        F = R[keep].to_numpy()
        full = nb_fit(y, np.column_stack([np.ones(len(d)), (F - F.mean(0)) / F.std(0)]))
        eta, alpha, own, Ed = np.log(full["mu"]), full["alpha"], d["own"].to_numpy(), d["expected"].to_numpy()
        est = small_nb(y, [eta, own])["coef"][2]
        t2 = pd.factorize(tile[use])[0]
        mem = [np.where(t2 == t)[0] for t in range(t2.max() + 1)]
        boot = []
        for _ in range(500):
            i = np.concatenate([mem[t] for t in rng.integers(0, len(mem), len(mem))])
            boot.append(small_nb(y[i], [eta[i], own[i]])["coef"][2])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        say(f"2) REAL ESTIMATE of delta {est:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(d):,} segments, {int(y.sum()):,} crashes)")
        ok = False
        for label, v in (("point estimate", vp["city, no freeways"][0]), ("lower limit", vp["city, no freeways"][1])):
            v = min(v, 1 / k)
            if v <= 0.02:
                say(f"   persistent variance, {label}: {v:.2f} -> nothing repeatable to link to crashes, power cannot be computed")
                continue
            noise = (1 + 1 / k) / (1 + v) - 1        # the rest of the spread: not a property of the road
            say(f"   persistent variance, {label}: {v:.2f}; not repeatable: {noise:.2f}")
            for delta in (0.0, 0.25, 0.5, 1.0):
                hit, co = 0, []
                for _ in range(a.sims):
                    th = rng.gamma(1 / v, v, len(d))
                    nz = rng.gamma(1 / noise, noise, len(d)) if noise > 1e-6 else 1.0
                    sb = rng.poisson(Ed * th * nz)
                    mu = full["mu"] * np.maximum(th, 1e-12) ** delta
                    sc = rng.poisson(rng.gamma(1 / alpha, alpha * mu * y.sum() / mu.sum())).astype(float)
                    f0, f1 = small_nb(sc, [eta]), small_nb(sc, [eta, np.log((sb + k) / (Ed + k))])
                    hit += 2 * (f1["loglik"] - f0["loglik"]) > 3.841 and f1["coef"][2] > 0
                    co.append(f1["coef"][2])
                say(f"      planted delta {delta:4.2f}: found in {100 * hit / a.sims:5.1f}%, mean estimate {np.mean(co):+.3f} (sd {np.std(co):.3f})")
                if label == "point estimate" and delta == 0.5:
                    ok = bool(hit / a.sims >= 0.8 and hi < np.mean(co))
        rule.append(ok)

    say(f"\nRULE R2b (definition A, definition B): {rule} -> {'HOLDS' if all(rule) else 'DOES NOT HOLD'}")
    print(f"report: {out / 'check184_report.txt'}")


if __name__ == "__main__":
    main()
