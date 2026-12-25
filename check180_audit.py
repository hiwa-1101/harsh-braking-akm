"""
Command 180 - data audit and strong baselines (EXPLORATORY, development data only)

Why: in check 178 the 10% of road length with the highest AADT held only 0.5% of the crashes.
Part 1 looks for the reason (AADT matching, crash matching, or the crash file itself).
Part 2 repeats the no-crash ranking against stronger rules (signals, junctions).
Part 3 gives bootstrap intervals for what the braking teachers add beyond signals and junction size.

Uses the weights saved by check 178, so no braking model is refitted. It never opens a locked_test
folder. The raw PennDOT files hold all years; rows outside 2016-2019 are dropped right after reading.
Changes no existing file. Writes results\\check180\\check180_report.txt

Usage (from D:\\hiwa\\IOT02):   python check180_audit.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from check178_teacher import capture, raw_features, scaled
from data.crashes import crash_points
from data.network import load_projected, snap
from eval.crashmodel import nb_fit
from features.segments import road_class
from step3a_dev_select import controls, z

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)


def seg_ll(y, mu, a):
    r = 1.0 / a
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))


def cv_ll(y, X, folds):
    """Out-of-fold log-likelihood of every segment, averaged over the fold splits."""
    X, out = scaled(X), np.zeros(len(y))
    for fold in folds:
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            f = nb_fit(y[tr], X[tr])
            out[te] += seg_ll(y[te], np.exp(np.clip(X[te] @ f["coef"], -30, 30)), f["alpha"])
    return out / len(folds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    root = Path(ap.parse_args().root)
    out = root / "results" / "check180"
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "check180_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("CHECK 180 - data audit and strong baselines (exploratory, development data only)")
    seg = pd.read_csv(root / "results" / "phase1" / "philadelphia_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    dev = pd.read_csv(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv", dtype={"segment": "string"})
    micro = pd.read_csv(root / "results" / "phase2c" / "philadelphia_segment_features.csv", dtype={"segment": "string"})
    W = pd.read_csv(root / "results" / "check178" / "check178_weights.csv")
    seg["cls"] = seg["highway"].map(road_class)

    say("\n1a) DRIVEN CITY SEGMENTS BY ROAD CLASS (crashes 2016-2019 matched within 20 m)")
    extra = [c for c in ("aadt_dist_m", "f_system") if c in seg]
    g = seg[(seg["in_phl_city"] == 1) & seg["length"].notna()].merge(dev[["segment", "crashes_dev_all"]], on="segment", how="left")
    g = g.merge(micro[["segment", "n_signals"]], on="segment", how="left")
    g["y"], g["km"] = g["crashes_dev_all"].fillna(0), g["length"].astype(float) / 1000
    g["sig"] = (g["n_signals"].fillna(0) > 0).astype(float)
    t = g.groupby("cls").agg(segments=("y", "size"), km=("km", "sum"), aadt_known=("aadt", lambda v: v.notna().mean()),
                             aadt_median=("aadt", "median"), signal_share=("sig", "mean"), crashes=("y", "sum"))
    t["crashes_per_km"] = t["crashes"] / t["km"]
    say(t.round(2).to_string())

    if "f_system" in extra:
        say("\n1b) SMALL STREETS THAT RECEIVED FREEWAY TRAFFIC (HPMS functional system 1 or 2 on a non-freeway street)")
        fs = pd.to_numeric(g["f_system"], errors="coerce")
        bad = fs.isin([1, 2]) & ~g["cls"].isin(["motorway", "trunk", "link"])
        say(f"   {int(bad.sum()):,} segments, {g.loc[bad, 'km'].sum():.1f} km, median AADT {g.loc[bad, 'aadt'].median():,.0f}, crashes {int(g.loc[bad, 'y'].sum()):,}")
        say(f"   motorway segments with a freeway HPMS record: {(fs.isin([1, 2]) & (g['cls'] == 'motorway')).sum():,} of {(g['cls'] == 'motorway').sum():,}")

    say("\n1c) ROAD LENGTH SORTED BY AADT (known AADT only), ten equal parts")
    k = g[g["aadt"].notna()].sort_values("aadt", ascending=False)
    k["part"] = np.minimum((k["km"].cumsum() / k["km"].sum() * 10).astype(int), 9) + 1
    p = k.groupby("part").agg(aadt_min=("aadt", "min"), aadt_max=("aadt", "max"), segments=("y", "size"), km=("km", "sum"),
                              motorway_share=("cls", lambda v: (v == "motorway").mean()), crashes=("y", "sum"))
    p["crashes_per_km"] = p["crashes"] / p["km"]
    say(p.round(2).to_string())

    say("\n1d) RAW CRASH POINTS 2016-2019 AND THE FULL ROAD NETWORK")
    try:
        c = crash_points(sorted((root / "raw" / "crashes" / "philadelphia").glob("*.csv")))
        c = c[c["year"].between(2016, 2019)].reset_index(drop=True)
        Gp, tr = load_projected(root, "philadelphia")
        s, dist = snap(Gp, tr, c["lon"], c["lat"], 1e9)
        cls = {}
        for u, v, a in Gp.edges(data=True):
            h = a.get("highway")
            cls.setdefault(f"{min(u, v)}-{max(u, v)}", road_class(h[0] if isinstance(h, list) else h))
        q = pd.DataFrame({"cls": [cls.get(x, "?") for x in s], "dist": dist, "within20": dist <= 20,
                          "driven": pd.Series(s).isin(set(seg["segment"])).to_numpy()})
        say(f"   {len(q):,} crashes | distance to the nearest road, median {q.dist.median():.1f} m, 90th percentile {q.dist.quantile(.9):.1f} m")
        say(q.groupby("cls").agg(crashes=("dist", "size"), median_dist_m=("dist", "median"), within_20m=("within20", "mean"),
                                 on_driven_segment=("driven", "mean")).round(2).to_string())
    except Exception as e:  # noqa: BLE001
        say(f"   part 1d failed, the rest continues: {type(e).__name__}: {e}")

    df = seg[(seg["in_phl_city"] == 1) & seg["length"].notna()][["segment", "length", "aadt", "highway", "mid_lon", "mid_lat"]]
    for e in ("brake_A", "brake_B"):
        # same segments as in checks 177/178: those that enter the braking model
        w = W[W["event"] == e]
        d = df.merge(dev, on="segment", how="left").merge(micro, on="segment", how="left")
        cells = pd.read_csv(root / "results" / "step1" / "philadelphia_trip_segment.csv.gz", usecols=["driver_id", "segment", "peak", "metres"],
                            dtype={"driver_id": "string", "segment": "string"})
        m = cells.groupby(["driver_id", "segment", "peak"])["metres"].sum()
        d = d[d["segment"].isin(set(m[m >= 20].index.get_level_values("segment")))].reset_index(drop=True)
        y = d["crashes_dev_all"].fillna(0).to_numpy(float)
        R = raw_features(d)
        score = {n: R.to_numpy() @ x.set_index("feature")["weight_raw"].reindex(R.columns).to_numpy() for n, x in w.groupby("teacher")}
        L, la, lm = d["length"].to_numpy(float), R["log_aadt"].to_numpy(), np.log(np.maximum(d["length"].to_numpy(float), 5.0))
        sig, deg = R["signal_any"].to_numpy(), R["deg_sum"].to_numpy()
        fast = d["highway"].map(road_class).isin(["motorway", "trunk", "link"]).to_numpy()

        say(f"\n===== {e}: {len(d):,} segments, {int(y.sum()):,} crashes =====")
        say("2) NO CRASH DATA: share of crashes on the top 5 / 10 / 20% of road length")
        say("   (all segments | without motorway, trunk and ramps)")
        rules = {"AADT": la, "short segments first": -lm, "signals per km": np.log(R["log_signals"].pipe(np.expm1).to_numpy() + 0.01) - lm,
                 "signal, then AADT": 100 * sig + la, "junction size per km": np.log(deg) - lm}
        for n in ("road-only PHL", "road-only ATL", "road-only MEM", "road-only ATL+MEM"):
            rules[f"braking {n[10:]}"] = score[n]
            rules[f"AADT x braking {n[10:]}"] = la + score[n]
        for n, v in rules.items():
            a = [100 * capture(v, y, L, h) for h in (.05, .1, .2)]
            b = [100 * capture(v[~fast], y[~fast], L[~fast], h) for h in (.05, .1, .2)]
            say(f"   {n:<26} {a[0]:5.1f} / {a[1]:5.1f} / {a[2]:5.1f}   |  {b[0]:5.1f} / {b[1]:5.1f} / {b[2]:5.1f}")

        say("3) WHAT THE TEACHER ADDS BEYOND SIMPLE RULES (spatial CV gain, 95% spatial block bootstrap, 2,000 draws)")
        tiles = pd.factorize(np.floor(d["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(d["mid_lat"] / 0.02).astype(int).astype(str))[0]
        folds = [np.random.default_rng(2026 + r).integers(0, 5, tiles.max() + 1)[tiles] for r in range(5)]
        pick = np.random.default_rng(2026).integers(0, tiles.max() + 1, (2000, tiles.max() + 1))
        C0 = controls(d)
        bases = {"C0 + signal": np.column_stack([C0, sig]), "C0 + signal + junction size": np.column_stack([C0, sig, deg, R["deg_max"]])}
        for bn, B in bases.items():
            b0 = cv_ll(y, B, folds)
            for n in ("road-only PHL", "two-way PHL", "road-only ATL", "road-only MEM", "road-only ATL+MEM"):
                per_tile = np.bincount(tiles, cv_ll(y, np.column_stack([B, z(score[n])]), folds) - b0, tiles.max() + 1)
                lo, hi = np.percentile(per_tile[pick].sum(axis=1), [2.5, 97.5])
                say(f"   over {bn:<28} | {n:<18} {per_tile.sum():+7.1f} [{lo:+.1f}, {hi:+.1f}]")
    say("\nDONE")
    print(f"report: {out / 'check180_report.txt'}")


if __name__ == "__main__":
    main()
