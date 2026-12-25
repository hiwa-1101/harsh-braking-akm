"""
Command 199 - does harsh braking describe the DRIVER better than the PLACE?   (EXPLORATORY, no crash data)

The same trips are split twice, in three cities (280 drivers):
  drivers   the map is cut into two sets of tiles that share no road. A driver's score from one set is compared
            with the same driver on the other, unseen roads.
  segments  the drivers are cut into two groups that share no driver. A segment's score from one group is compared
            with the same segment under the other group.

Scores    raw       harsh brakes per km (what an insurer or a map would use)
          adjusted  harsh brakes / brakes expected from the road features driven; expectation learned from OTHER drivers

READING RULES, written before running; definitions A and B must agree:
  D1 "a driver score travels to unseen roads": rank correlation of the adjusted score between the two road sets is
     at least 0.6 in all three cities
  D2 "adjusting for roads improves the driver score": braking on unseen roads is predicted better by the adjusted than by
     the raw score, 95% driver-bootstrap interval above 0 over all 280 drivers, and positive in at least 2 of 3 cities
  D3 "driver, not place": the driver correlation is higher than the segment correlation in all three cities

Writes only results\\check199\\.   Usage (from D:\\hiwa\\IOT02):   python check199_drivers.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from check178_teacher import poisson_glm, raw_features, standardize
from check180_audit import seg_ll

warnings.filterwarnings("ignore")
CITIES, EVENTS, SEED = ["philadelphia", "atlanta", "memphis"], ["brake_A", "brake_B"], 2026
MIN_KM_DRIVER, MIN_KM_SEGMENT, FOLDS = 20.0, 1.0, 10


def shrink(o, e):
    """log of the gamma-Poisson posterior mean of o/e; the amount of shrinkage is estimated from the units themselves."""
    k = float(np.exp(minimize_scalar(lambda t: -seg_ll(o, e, np.exp(-t)).sum(), bounds=(-4, 7), method="bounded").x))
    return np.log((o + k) / (e + k))


def deviance(o, mu):
    return 2 * (np.where(o > 0, o * np.log(np.maximum(o, 1e-12) / mu), 0.0) - (o - mu))


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def stay(a, b):
    """Share of the top 10% by a that is also in the top 10% by b (chance: about 10%)."""
    n = max(1, int(round(0.1 * len(a))))
    return len(set(np.argsort(-a, kind="stable")[:n]) & set(np.argsort(-b, kind="stable")[:n])) / n


def load(root, city):
    t = pd.read_csv(root / "results" / "step1" / f"{city}_trip_segment.csv.gz", dtype={"driver_id": "string", "segment": "string"},
                    usecols=["driver_id", "segment", "peak", "metres"] + EVENTS)
    t = t.groupby(["driver_id", "segment", "peak"], as_index=False)[["metres"] + EVENTS].sum()
    t = t[t["metres"] >= 20].groupby(["driver_id", "segment"], as_index=False)[["metres"] + EVENTS].sum()
    seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
    d, names = pd.factorize(t["driver_id"])
    s, segs = pd.factorize(t["segment"])
    a = pd.DataFrame({"segment": pd.array(segs, dtype="string")}).merge(seg[["segment", "length", "aadt", "highway", "mid_lon", "mid_lat"]], on="segment", how="left").merge(micro, on="segment", how="left")
    tile = pd.factorize(np.floor(a["mid_lon"].fillna(0) / 0.02).astype(int).astype(str) + "_" + np.floor(a["mid_lat"].fillna(0) / 0.02).astype(int).astype(str))[0]
    return dict(d=d, s=s, nD=len(names), nS=len(segs), km=t["metres"].to_numpy() / 1000, y={e: t[e].to_numpy(float) for e in EVENTS}, F=raw_features(a), tile=tile)


def expected(D, ev):
    """Harsh brakes expected in each driver x segment cell from road features, learned without that driver."""
    fold, E = np.random.default_rng(SEED).permutation(D["nD"]) % FOLDS, np.zeros(len(D["d"]))
    for f in range(FOLDS):
        tr = fold[D["d"]] != f
        y, km = np.bincount(D["s"][tr], D["y"][ev][tr], D["nS"]), np.bincount(D["s"][tr], D["km"][tr], D["nS"])
        use = km > 0
        _, sd = standardize(D["F"][use])
        mean = D["F"][use].mean().to_numpy()
        X = (D["F"].to_numpy() - mean) / sd
        r = np.exp(np.clip(X @ poisson_glm(y[use], km[use], X[use]), -30, 30))
        r *= y.sum() / np.sum(km * r)
        te = ~tr
        E[te] = D["km"][te] * r[D["s"][te]]
    return E


def drivers(D, ev, E, splits):
    d, y, km, n = D["d"], D["y"][ev], D["km"], D["nD"]
    rng, out = np.random.default_rng(SEED), []
    gain, base, times = np.zeros(n), np.zeros(n), np.zeros(n)
    for _ in range(splits):
        side = rng.integers(0, 2, D["tile"].max() + 1)[D["tile"]][D["s"]]
        S = [{k: np.bincount(d[side == j], v[side == j], n) for k, v in (("o", y), ("e", E), ("k", km))} for j in (0, 1)]
        ok = np.where((S[0]["k"] >= MIN_KM_DRIVER) & (S[1]["k"] >= MIN_KM_DRIVER))[0]
        P = [{k: v[ok] for k, v in x.items()} for x in S]
        for a, b in ((P[0], P[1]), (P[1], P[0])):
            raw, adj = shrink(a["o"], a["k"] * a["o"].sum() / a["k"].sum()), shrink(a["o"], a["e"])
            raw_b, adj_b = b["o"] / b["k"], b["o"] / b["e"]
            fit = lambda v: b["e"] * np.exp(v) * b["o"].sum() / np.sum(b["e"] * np.exp(v))  # noqa: E731, B023
            dr, da, d0 = deviance(b["o"], fit(raw)), deviance(b["o"], fit(adj)), deviance(b["o"], fit(np.zeros(len(ok))))
            gain[ok] += dr - da
            base[ok] += d0
            times[ok] += 1
            out.append((rho(adj, adj_b), rho(raw, raw_b), rho(raw, adj_b), stay(adj, adj_b), 1 - da.sum() / d0.sum(), 1 - dr.sum() / d0.sum(), len(ok)))
    use = times > 0
    return np.array(out).mean(0), gain[use] / times[use], base[use] / times[use]


def segments(D, ev, E, splits):
    d, s, y, km, n = D["d"], D["s"], D["y"][ev], D["km"], D["nS"]
    rng, out = np.random.default_rng(SEED), []
    for _ in range(splits):
        side = (rng.permutation(D["nD"]) % 2)[d]
        S = [{k: np.bincount(s[side == j], v[side == j], n) for k, v in (("o", y), ("e", E), ("k", km))} for j in (0, 1)]
        ok = np.where((S[0]["k"] >= MIN_KM_SEGMENT) & (S[1]["k"] >= MIN_KM_SEGMENT))[0]
        a, b = ({k: v[ok] for k, v in x.items()} for x in S)
        adj = [np.log((x["o"] + 0.5) / (x["e"] + 0.5)) for x in (a, b)]
        raw = [np.log((x["o"] + 0.5) / x["k"]) for x in (a, b)]
        out.append((rho(*adj), rho(*raw), stay(*adj), len(ok), a["o"].mean()))
    return np.array(out).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    ap.add_argument("--splits", type=int, default=100)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "check199"
    out.mkdir(parents=True, exist_ok=True)
    lines, t0, rule = [], time.time(), {"D1": [], "D2": [], "D3": []}

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "check199_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("CHECK 199 - does harsh braking describe the driver better than the place? (exploratory, no crash data)")
    data = {c: load(root, c) for c in CITIES}
    rng = np.random.default_rng(SEED)
    boot = lambda g, b: np.percentile([100 * g[i].sum() / b[i].sum() for i in rng.integers(0, len(g), (2000, len(g)))], [2.5, 97.5])  # noqa: E731
    for ev in EVENTS:
        say(f"\n===== definition {ev[-1]} ({a.splits} random splits; averages) =====")
        G, B, pos, r1, r3 = [], [], 0, [], []
        for c in CITIES:
            D = data[c]
            E = expected(D, ev)
            m, g, b = drivers(D, ev, E, a.splits)
            q = segments(D, ev, E, a.splits)
            G.append(g)
            B.append(b)
            lo, hi = boot(g, b)
            pos += g.sum() > 0
            r1.append(m[0] >= 0.6)
            r3.append(m[0] > q[0])
            say(f"   {c.upper()}: {D['nD']} drivers, {D['y'][ev].sum():,.0f} harsh brakes")
            say(f"      DRIVER on unseen roads     rank correlation: adjusted {m[0]:.2f}, raw {m[1]:.2f}, raw score against adjusted {m[2]:.2f} | top 10% again in top 10%: {m[3]:.0%} | {m[6]:.0f} drivers")
            say(f"      SEGMENT with other drivers rank correlation: adjusted {q[0]:.2f}, raw {q[1]:.2f} | top 10% again in top 10%: {q[2]:.0%} | {q[3]:,.0f} segments with 1 km in both groups, {q[4]:.2f} brakes each")
            say(f"      braking on unseen roads explained by the driver score: adjusted {m[4]:.1%}, raw {m[5]:.1%}; gain from adjusting {100 * g.sum() / b.sum():+.1f} points [{lo:+.1f}, {hi:+.1f}]")
        g, b = np.concatenate(G), np.concatenate(B)
        lo, hi = boot(g, b)
        say(f"   ALL THREE CITIES: gain from adjusting {100 * g.sum() / b.sum():+.1f} points [{lo:+.1f}, {hi:+.1f}], {len(g)} drivers, positive in {pos} of 3 cities")
        rule["D1"].append(bool(all(r1)))
        rule["D2"].append(bool(lo > 0 and pos >= 2))
        rule["D3"].append(bool(all(r3)))
    say("\nREADING RULES (definition A, definition B)")
    for k, t in (("D1", "a driver score travels to unseen roads"), ("D2", "adjusting for roads improves the driver score"), ("D3", "driver, not place")):
        say(f"   {k} {t}: {rule[k]} -> {'HOLDS' if all(rule[k]) else 'DOES NOT HOLD'}")
    say(f"finished in {(time.time() - t0) / 60:.0f} min")
    print(f"report: {out / 'check199_report.txt'}")


if __name__ == "__main__":
    main()
