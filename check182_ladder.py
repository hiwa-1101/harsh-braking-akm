"""
Command 182 - what does harsh braking know that a list of traffic signals does not?
(EXPLORATORY, development data only: Philadelphia crashes 2016-2019)

Check 180 showed that the city crash file holds almost no freeway crashes, so freeways and ramps are
removed here (they were wrongly counted as crash-free roads).

Part 1  ranking with no crash data: braking rules against "signals per km", with intervals
Part 2  ladder: braking added on top of exposure, + signal, + junction size, + all road features
Part 3  the segment's OWN braking (observed against expected): effect size delta, and a positive
        control: with an effect planted at 0 / 0.25 / 0.5 / 1, how often would these data find it?

READING RULES, written before running (both definitions, A and B, must agree):
  R1 "signals beat braking maps": signals per km minus AADT x braking PHL, top 10%, interval above 0
  R2 own braking: "no meaningful effect" only if power at delta 0.5 is >= 80% and the interval of
     delta lies below 0.5; otherwise "these data are too sparse to say"
  R3 braking weights: PHL weights over signal + junction size, interval above 0

It never opens a locked_test folder and changes no existing file.
Writes results\\check182\\check182_report.txt
Usage (from D:\\hiwa\\IOT02):   python check182_ladder.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from check178_teacher import capture, poisson_glm, raw_features, standardize
from check180_audit import cv_ll, seg_ll
from eval.crashmodel import nb_fit
from features.segments import road_class
from step3a_dev_select import controls, z

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
FREEWAY = ["motorway", "link"]


def small_nb(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    return nb_fit(y, X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    ap.add_argument("--sims", type=int, default=200)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "check182"
    out.mkdir(parents=True, exist_ok=True)
    lines, rules = [], {}

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "check182_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("CHECK 182 - braking against traffic signals (exploratory, development data only)")
    seg = pd.read_csv(root / "results" / "phase1" / "philadelphia_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    seg = seg[["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"]]
    dev = pd.read_csv(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv", dtype={"segment": "string"})
    con = pd.read_csv(root / "results" / "step4" / "philadelphia_conflict_dev.csv", dtype={"segment": "string"})
    micro = pd.read_csv(root / "results" / "phase2c" / "philadelphia_segment_features.csv", dtype={"segment": "string"})
    W = pd.read_csv(root / "results" / "check178" / "check178_weights.csv")
    trips = pd.read_csv(root / "results" / "step1" / "philadelphia_trip_segment.csv.gz",
                        usecols=["driver_id", "segment", "peak", "metres", "brake_A", "brake_B"],
                        dtype={"driver_id": "string", "segment": "string"})

    for ev in ("brake_A", "brake_B"):
        cells = trips.groupby(["driver_id", "segment", "peak"], as_index=False).agg(metres=("metres", "sum"), y=(ev, "sum"))
        cells = cells[cells["metres"] >= 20]
        s = cells.groupby("segment", as_index=False).agg(metres=("metres", "sum"), events=("y", "sum"), drivers=("driver_id", "nunique"))
        s = s.merge(seg, on="segment", how="left").merge(micro, on="segment", how="left")
        # expected braking from road features only, fitted on every driven segment
        X, _ = standardize(raw_features(s))
        km, ey = s["metres"].to_numpy() / 1000, s["events"].to_numpy(float)
        rate = np.exp(np.clip(X @ poisson_glm(ey, km, X), -30, 30))
        s["expected"] = km * rate * ey.sum() / np.sum(km * rate)
        E = s["expected"].to_numpy()
        # spread of the segments' own braking around that expectation (gamma-Poisson)
        k = float(np.exp(minimize_scalar(lambda t: -seg_ll(ey, E, np.exp(-t)).sum(), bounds=(-4, 5), method="bounded").x))
        s["own"] = np.log((ey + k) / (E + k))

        d = s.merge(dev[["segment", "crashes_dev_all"]], on="segment", how="left").merge(con, on="segment", how="left")
        d = d[(d["in_phl_city"] == 1) & d["length"].notna()]
        n0 = len(d)
        d = d[~d["highway"].map(road_class).isin(FREEWAY)].reset_index(drop=True)
        for c in ("crashes_dev_all", "conflict_dev", "other_dev"):
            d[c] = d[c].fillna(0).astype(float)
        R = raw_features(d)
        w = W[W["event"] == ev]
        for n, c in (("road-only PHL", "t_phl"), ("road-only ATL", "t_atl"), ("road-only ATL+MEM", "t_pool")):
            d[c] = R.to_numpy() @ w[w["teacher"] == n].set_index("feature")["weight_raw"].reindex(R.columns).to_numpy()
        y, L = d["crashes_dev_all"].to_numpy(), d["length"].to_numpy(float)
        say(f"\n===== {ev}: {len(d):,} segments without freeways and ramps (of {n0:,}), {int(y.sum()):,} crashes =====")
        say(f"driving per segment: median {d['metres'].median() / 1000:.2f} km, {int(d['events'].sum()):,} harsh brakes, "
            f"{(d['events'] == 0).mean():.0%} of segments with none; spread of own braking: gamma variance {1 / k:.2f}")

        tiles = pd.factorize(np.floor(d["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(d["mid_lat"] / 0.02).astype(int).astype(str))[0]
        nt = tiles.max() + 1
        members = [np.where(tiles == t)[0] for t in range(nt)]
        rng = np.random.default_rng(2026)

        # ---------------------------------------------------------------- part 1
        lm, la = np.log(np.maximum(L, 5.0)), R["log_aadt"].to_numpy()
        rk = {"signals per km": np.log(np.expm1(R["log_signals"].to_numpy()) + 0.01) - lm, "junction size per km": np.log(R["deg_sum"].to_numpy()) - lm,
              "short segments first": -lm, "AADT": la, "harsh brakes per km of road": np.log(d["events"].to_numpy() + 0.01) - lm,
              "harsh-braking rate": np.log((d["events"].to_numpy() + 0.5) / (d["metres"].to_numpy() / 1000)),
              "AADT x braking PHL": la + d["t_phl"].to_numpy(), "AADT x braking ATL": la + d["t_atl"].to_numpy(),
              "AADT x braking ATL+MEM": la + d["t_pool"].to_numpy()}
        say("1) NO CRASH DATA: % of crashes on the top 5 / 10 / 20% of road length; last column: signals minus this rule at 10%")
        draws = [np.concatenate([members[t] for t in rng.integers(0, nt, nt)]) for _ in range(500)]
        ref = "signals per km"
        bref = np.array([capture(rk[ref][i], y[i], L[i], 0.10) for i in draws])
        for n, v in rk.items():
            c5 = [100 * capture(v, y, L, q) for q in (.05, .1, .2)]
            t = f"   {n:<28} {c5[0]:5.1f} / {c5[1]:5.1f} / {c5[2]:5.1f}"
            if n != ref:
                lo, hi = np.percentile(100 * (bref - np.array([capture(v[i], y[i], L[i], 0.10) for i in draws])), [2.5, 97.5])
                t += f"   {100 * capture(rk[ref], y, L, .1) - c5[1]:+5.1f} [{lo:+.1f}, {hi:+.1f}]"
                if n == "AADT x braking PHL":
                    rules.setdefault("R1 signals beat braking maps", []).append(bool(lo > 0))
            say(t)

        # ---------------------------------------------------------------- part 2
        folds = [np.random.default_rng(2026 + r).integers(0, 5, nt)[tiles] for r in range(5)]
        pick = np.random.default_rng(2026).integers(0, nt, (2000, nt))
        say("2) LADDER: spatial CV gain from adding braking [95% spatial block bootstrap]")

        def ladder(mask, target, label):
            q, yq = d[mask].reset_index(drop=True), d.loc[mask, target].to_numpy()
            Rq, tq, fq = R[mask], tiles[mask], [f[mask] for f in folds]
            C0 = controls(q)
            sig, jun = Rq[["signal_any"]].to_numpy(), Rq[["deg_sum", "deg_max"]].to_numpy()
            keep = [c for c in Rq.columns if c != "major_road" and (Rq[c] != Rq[c].mode()[0]).sum() >= 30]
            bases = {"exposure + class": C0, "+ signal": np.column_stack([C0, sig]), "+ signal + junction": np.column_stack([C0, sig, jun]),
                     "+ all features": np.column_stack([np.ones(len(q)), Rq[keep].to_numpy()])}
            adds = {"harsh-braking rate": np.log((q["events"] + 0.5) / (q["metres"] / 1000)), "harsh-brake count": np.log1p(q["events"]),
                    "own braking (obs/exp)": q["own"], "braking weights PHL": q["t_phl"], "braking weights ATL": q["t_atl"],
                    "braking weights ATL+MEM": q["t_pool"]}
            say(f"   --- {label}: {len(q):,} segments, {int(yq.sum()):,} crashes")
            prev = None
            for bn, B in bases.items():
                b0 = cv_ll(yq, B, fq)
                step = "" if prev is None else f"   (road features alone gained {b0.sum() - prev:+.1f} on the step before)"
                prev = b0.sum()
                say(f"   over {bn}{step}")
                for an, x in adds.items():
                    if bn == "+ all features" and an.startswith("braking weights"):
                        continue  # a sum of the same features cannot add anything
                    pt = np.bincount(tq, cv_ll(yq, np.column_stack([B, z(x)]), fq) - b0, nt)
                    lo, hi = np.percentile(pt[pick].sum(axis=1), [2.5, 97.5])
                    say(f"      {an:<26} {pt.sum():+7.1f} [{lo:+.1f}, {hi:+.1f}]")
                    if label == "all crashes" and bn == "+ signal + junction" and an == "braking weights PHL":
                        rules.setdefault("R3 braking weights add beyond signal + junction", []).append(bool(lo > 0))
        everyone = np.ones(len(d), bool)
        ladder(everyone, "crashes_dev_all", "all crashes")
        ladder(everyone, "conflict_dev", "conflict crashes (rear-end, angle, sideswipe)")
        ladder(R["signal_any"].to_numpy() == 0, "crashes_dev_all", "segments WITHOUT a signal")
        ladder(((d["metres"] >= 2000) & (d["drivers"] >= 3)).to_numpy(), "crashes_dev_all", "well-driven segments (2 km, 3 drivers)")

        # ---------------------------------------------------------------- part 3
        say("3) THE SEGMENT'S OWN BRAKING, all road features held fixed (delta = 1: twice the braking, twice the crashes)")
        keep = [c for c in R.columns if c != "major_road" and (R[c] != R[c].mode()[0]).sum() >= 30]
        F = R[keep].to_numpy()
        full = nb_fit(y, np.column_stack([np.ones(len(d)), (F - F.mean(0)) / F.std(0)]))
        eta, alpha, own, Ed = np.log(full["mu"]), full["alpha"], d["own"].to_numpy(), d["expected"].to_numpy()
        est = small_nb(y, [eta, own])["coef"][2]
        boot = [small_nb(y[i], [eta[i], own[i]])["coef"][2] for i in draws[:300]]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        say(f"   estimate delta {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        power = {}
        for delta in (0.0, 0.25, 0.5, 1.0):
            hit, co = 0, []
            for _ in range(a.sims):
                theta = rng.gamma(k, 1 / k, len(d))
                sb = rng.poisson(Ed * theta)
                mu = full["mu"] * theta ** delta
                sc = rng.poisson(rng.gamma(1 / alpha, alpha * mu * y.sum() / mu.sum())).astype(float)
                so = np.log((sb + k) / (Ed + k))
                f0, f1 = small_nb(sc, [eta]), small_nb(sc, [eta, so])
                hit += 2 * (f1["loglik"] - f0["loglik"]) > 3.841 and f1["coef"][2] > 0
                co.append(f1["coef"][2])
            power[delta] = hit / a.sims
            say(f"   planted delta {delta:4.2f}: found in {100 * power[delta]:5.1f}% of {a.sims} simulations, mean estimate {np.mean(co):+.3f} (sd {np.std(co):.3f})")
        rules.setdefault("R2 enough power AND own effect below 0.5", []).append(bool(power[0.5] >= 0.8 and hi < 0.5))

    say("\nREADING RULES (definition A, definition B)")
    for n, v in rules.items():
        say(f"   {n}: {v} -> {'HOLDS' if all(v) else 'DOES NOT HOLD'}")
    print(f"report: {out / 'check182_report.txt'}")


if __name__ == "__main__":
    main()
