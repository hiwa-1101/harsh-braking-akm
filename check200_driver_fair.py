"""
Command 200 - the hard version of check 199 (EXPLORATORY, no crash data).

Two weaknesses of check 199, both corrected here:
  1. It multiplied the RAW score by road-adjusted exposure. That counts the roads twice and is unfair to the raw score.
     Here the raw score is used the way an insurer would use it:   future brakes = raw rate x future km.
     The adjusted score:                                          future brakes = (observed/expected) x future expected brakes.
     Both predict the same number: the harsh brakes the driver really has later. Each gets one common scale factor.
  2. The two halves shared trips. One trip in heavy traffic could raise both halves. Here the halves share
     no road AND no trip.

New: where the expectation comes from (all features, road class only, another city) and how many trips are needed.

READING RULES, written before running; definitions A and B must agree:
  F1 "the score belongs to the driver": rank correlation of the adjusted score, no shared road or trip, >= 0.6 in all cities
  F2 "adjusting helps a fair user": adjusted beats raw rate x km in predicting future brakes; 95% driver-bootstrap interval
     above 0 over all 280 drivers, and positive in at least 2 of 3 cities
  F3 "the adjustment travels": the same as F2 when the expectation was learned in the other two cities

Writes only results\\check200\\.   Usage (from D:\\hiwa\\IOT02):   python check200_driver_fair.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from check178_teacher import poisson_glm, raw_features, standardize
from check199_drivers import CITIES, EVENTS, FOLDS, SEED, deviance, rho, shrink, stay
from features.segments import ROAD_CLASSES

warnings.filterwarnings("ignore")
MIN_KM = 10.0
CLASS_ONLY = ROAD_CLASSES[1:] + ["other"]


def load(root, city):
    t = pd.read_csv(root / "results" / "step1" / f"{city}_trip_segment.csv.gz",
                    dtype={"driver_id": "string", "trip_id": "string", "segment": "string"},
                    usecols=["driver_id", "trip_id", "segment", "metres"] + EVENTS)
    t = t.groupby(["driver_id", "trip_id", "segment"], as_index=False)[["metres"] + EVENTS].sum()
    seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
    known = set(seg.loc[seg["length"].notna(), "segment"])
    t = t[(t["metres"] > 0) & t["segment"].isin(known)].reset_index(drop=True)
    d, names = pd.factorize(t["driver_id"])
    s, segs = pd.factorize(t["segment"])
    p, trips = pd.factorize(t["trip_id"])
    a = pd.DataFrame({"segment": pd.array(segs, dtype="string")}).merge(seg[["segment", "length", "aadt", "highway", "mid_lon", "mid_lat"]], on="segment", how="left").merge(micro, on="segment", how="left")
    tile = pd.factorize(np.floor(a["mid_lon"].fillna(0) / 0.02).astype(int).astype(str) + "_" + np.floor(a["mid_lat"].fillna(0) / 0.02).astype(int).astype(str))[0]
    owner = np.zeros(len(trips), int)
    owner[p] = d
    return dict(d=d, s=s, p=p, nD=len(names), nP=len(trips), owner=owner, km=t["metres"].to_numpy() / 1000,
                y={e: t[e].to_numpy(float) for e in EVENTS}, F=raw_features(a), tile=tile[s], nT=tile.max() + 1)


def rate_model(D, ev, rows, cols):
    """Poisson rate of harsh brakes per km from road features; returns a function of any feature table."""
    n = len(D["F"])
    y, km = np.bincount(D["s"][rows], D["y"][ev][rows], n), np.bincount(D["s"][rows], D["km"][rows], n)
    use = km > 0
    F = D["F"].loc[use, cols]
    X, sd = standardize(F)
    m, b = F.mean().to_numpy(), poisson_glm(y[use], km[use], X)
    c = np.log(y.sum() / np.sum(km[use] * np.exp(np.clip(X @ b, -30, 30))))
    return lambda G: np.exp(np.clip((G[cols].to_numpy() - m) / sd @ b, -30, 30) + c)


def expected(D, ev, cols):
    """Expected brakes of every row; the rate was learned without that driver."""
    fold, E = np.random.default_rng(SEED).permutation(D["nD"]) % FOLDS, np.zeros(len(D["d"]))
    for f in range(FOLDS):
        te = fold[D["d"]] == f
        E[te] = D["km"][te] * rate_model(D, ev, ~te, cols)(D["F"])[D["s"][te]]
    return E


def one_split(D, rng, per_driver=None):
    """Two halves without a common road or trip; per_driver keeps that many trips of each driver in the scoring half."""
    order = np.lexsort((rng.random(D["nP"]), D["owner"]))
    first = np.r_[0, np.flatnonzero(np.diff(D["owner"][order])) + 1]
    rank = np.arange(D["nP"]) - np.repeat(first, np.diff(np.r_[first, D["nP"]]))
    pos = np.empty(D["nP"], int)
    pos[order] = rank
    road = rng.integers(0, 2, D["nT"])[D["tile"]]
    a = (pos[D["p"]] % 2 == 0) & (road == 0)
    if per_driver is not None:
        a &= pos[D["p"]] < 2 * per_driver
    return a, (pos[D["p"]] % 2 == 1) & (road == 1)


def evaluate(D, ev, Es, splits, per_driver=None, min_km=MIN_KM):
    d, y, km, n = D["d"], D["y"][ev], D["km"], D["nD"]
    rng = np.random.default_rng(SEED)
    names = ["none", "raw"] + list(Es)
    dev, times, info = {k: np.zeros(n) for k in names}, np.zeros(n), []
    for _ in range(splits):
        A, B = one_split(D, rng, per_driver)
        g = lambda m, v: np.bincount(d[m], v[m], n)  # noqa: E731
        ka, kb = g(A, km), g(B, km)
        ok = np.where((ka >= min_km) & (kb >= MIN_KM))[0]
        oa, ob, ka, kb = g(A, y)[ok], g(B, y)[ok], ka[ok], kb[ok]
        scale = lambda m: m * ob.sum() / m.sum()  # noqa: E731, B023
        pred = {"none": scale(kb), "raw": scale(kb * np.exp(shrink(oa, ka * oa.sum() / ka.sum())))}
        for k, E in Es.items():
            ea, eb = g(A, E)[ok], g(B, E)[ok]
            sc = shrink(oa, ea * oa.sum() / ea.sum())
            pred[k] = scale(eb * np.exp(sc))
            if k == "all features":
                raw = oa / ka
                info.append((rho(sc, ob / eb), rho(raw, ob / kb), stay(sc, ob / eb), stay(raw, ob / eb), len(ok), oa.mean()))
        for k in names:
            dev[k][ok] += deviance(ob, np.maximum(pred[k], 1e-9))
        times[ok] += 1
    use = times > 0
    return {k: v[use] / times[use] for k, v in dev.items()}, np.array(info).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    ap.add_argument("--splits", type=int, default=100)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "check200"
    out.mkdir(parents=True, exist_ok=True)
    lines, t0, rules = [], time.time(), {"F1": [], "F2": [], "F3": []}

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "check200_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("CHECK 200 - fair and hard test of the driver score (exploratory, no crash data; halves share no road and no trip)")
    data = {c: load(root, c) for c in CITIES}
    every = list(data["philadelphia"]["F"].columns)
    rng = np.random.default_rng(SEED)

    def gain(v, k):
        """Reduction of prediction error of k against the raw score, in % of the raw score's error."""
        g, b = v["raw"] - v[k], v["raw"]
        ci = np.percentile([100 * g[i].sum() / b[i].sum() for i in rng.integers(0, len(g), (2000, len(g)))], [2.5, 97.5])
        return 100 * g.sum() / b.sum(), ci[0], ci[1]

    for ev in EVENTS:
        say(f"\n===== definition {ev[-1]}: error in predicting each driver's future harsh brakes ({a.splits} random splits) =====")
        pool, f1, plus = [], [], {"all features": 0, "learned in the other cities": 0}
        keep = {}
        for c in CITIES:
            D = data[c]
            far = np.mean([rate_model(data[o], ev, np.ones(len(data[o]["d"]), bool), every)(D["F"]) for o in CITIES if o != c], axis=0)
            Es = {"all features": expected(D, ev, every), "road class only": expected(D, ev, CLASS_ONLY), "learned in the other cities": D["km"] * far[D["s"]]}
            keep[c] = Es
            v, m = evaluate(D, ev, Es, a.splits)
            pool.append(v)
            f1.append(m[0] >= 0.6)
            say(f"   {c.upper()}: {m[4]:.0f} drivers, {m[5]:.0f} harsh brakes each in the scoring half")
            say(f"      same driver, other roads and other trips: rank correlation adjusted {m[0]:.2f}, raw {m[1]:.2f} | of the top 10%, again in the adjusted top 10%: adjusted {m[2]:.0%}, raw {m[3]:.0%}")
            say(f"      error explained by the raw score against km alone: {100 * (1 - v['raw'].sum() / v['none'].sum()):.0f}%")
            for k in Es:
                g, lo, hi = gain(v, k)
                say(f"      adjusted, {k:<28} error against raw score: {-g:+.1f}% (gain {g:+.1f} [{lo:+.1f}, {hi:+.1f}])")
                if k in plus:
                    plus[k] += g > 0
        allv = {k: np.concatenate([v[k] for v in pool]) for k in pool[0]}
        say(f"   ALL THREE CITIES ({len(allv['raw'])} drivers)")
        for k in list(pool[0])[2:]:
            g, lo, hi = gain(allv, k)
            say(f"      adjusted, {k:<28} gain {g:+.1f}% [{lo:+.1f}, {hi:+.1f}]" + (f", positive in {plus[k]} of 3 cities" if k in plus else ""))
            if k in plus:
                rules["F2" if k == "all features" else "F3"].append(bool(lo > 0 and plus[k] >= 2))
        rules["F1"].append(bool(all(f1)))
        say("   HOW MANY TRIPS? scoring trips per driver (only their part on the scoring roads counts), at least 2 km")
        for n in (3, 5, 10, 15, 25):
            r = [evaluate(data[c], ev, {"all features": keep[c]["all features"]}, max(20, a.splits // 4), per_driver=n, min_km=2.0) for c in CITIES]
            v = {k: np.concatenate([x[0][k] for x in r]) for k in r[0][0]}
            g, lo, hi = gain(v, "all features")
            say(f"      {n:3d} trips: rank correlation {np.mean([x[1][0] for x in r]):.2f} (raw {np.mean([x[1][1] for x in r]):.2f}), {np.mean([x[1][5] for x in r]):.0f} brakes per driver, gain over raw {g:+.1f}% [{lo:+.1f}, {hi:+.1f}]")

    say("\nREADING RULES (definition A, definition B)")
    for k, t in (("F1", "the score belongs to the driver"), ("F2", "adjusting helps a fair user"), ("F3", "the adjustment travels between cities")):
        say(f"   {k} {t}: {rules[k]} -> {'HOLDS' if all(rules[k]) else 'DOES NOT HOLD'}")
    say(f"finished in {(time.time() - t0) / 60:.0f} min")
    print(f"report: {out / 'check200_report.txt'}")


if __name__ == "__main__":
    main()
