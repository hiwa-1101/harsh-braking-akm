"""
Command 197 - work after the confirmatory test. It never changes or repeats that test.

Part 1  PROMISED IN THE PLAN  rows of the Atlanta file that are identical in every public column (counted, not removed)
Part 2  CORRECTION            H4a on the crashes where the wrong value was published (Philadelphia 2020-2022, opened
                              23 December 2026), with a road-only model that has converged
Part 3  EXPLORATORY           how many drivers are needed: harsh-braking map against braking as a teacher,
                              for 10, 25, 50, 75 and 100 drivers
Part 4  EXPLORATORY           (a) a teacher that never sees signals; (b) signals + braking weights together,
                              equal parts, nothing tuned

READING RULE for part 4b, written before running: only if signals + weights beat signals alone at 10% of road length,
interval above 0, in both cities and for both definitions, is the combination worth a NEW registered test in NEW cities.
It can never count as confirmed here, because the crash files are already open.

Reads the registered files and writes only to results\\post_confirm\\.
Usage (from D:\\hiwa\\IOT02):   python post_confirm_diagnostics.py            all parts
                                python post_confirm_diagnostics.py --parts 123
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import confirm_test as C                      # registered code, imported and not changed
import models.akm as M                        # check178_teacher (imported by confirm_test) sets the strict stopping rule
from check178_teacher import OK, capture, poisson_glm, raw_features, standardize
from features.micro import feature_matrix_micro
from features.segments import feature_matrix, laplacian, road_class
from step2_phase2b import build_cells
from step3a_dev_select import hp_from_2c, z
from step3c_final_test import run_set

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
REGISTERED = "6936f3a605e2f1b531610c037c4ab1cc4e628939112c04535a82f868554b4fc1"
SEED, DRIVERS, DRAWS, Q = 2026, (10, 25, 50, 75, 100), 20, 0.10
SIGNAL_COLUMNS = ["signal_any", "log_signals"]


def duplicates(root, say):
    say("\n===== PART 1: IDENTICAL ROWS IN THE ATLANTA FILE (counted, not removed) =====")
    f = sorted((root / "raw" / "confirm" / "atlanta").glob("*.csv"))
    d = pd.concat([pd.read_csv(x, low_memory=False) for x in f], ignore_index=True)
    cols = [c for c in d.columns if c.upper() != "OBJECTID"]
    size = d.groupby(cols, dropna=False, sort=False).size()
    extra = int((size - 1).sum())
    say(f"   {len(d):,} rows, compared on {len(cols)} columns (all except OBJECTID)")
    say(f"   rows that repeat an earlier row: {extra:,} ({100 * extra / len(d):.2f}%), in {int((size > 1).sum()):,} groups; largest group {int(size.max()):,}")
    say("   These may be repeated records or different crashes at one place in one year; the file has no crash date to tell.")


def h4a(root, say):
    say("\n===== PART 2: CORRECTION OF H4a, Philadelphia crashes 2020-2022 =====")
    lock = root / "results" / "step1" / "locked_test"
    name = "philadelphia_crashes_test_all.csv"
    if C.sha(lock / name) != json.loads((lock / "lock.json").read_text())[name]["sha256"]:
        sys.exit("The 2020-2022 file differs from the one used on 23 December 2026; stopped.")
    rd = lambda p: pd.read_csv(p, dtype={"segment": "string"}, low_memory=False)  # noqa: E731
    seg = rd(root / "results" / "phase1" / "philadelphia_segments.csv.gz")[["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"]]
    dev, test = rd(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv"), rd(lock / name)
    mf = root / "results" / "phase2c" / "philadelphia_segment_features.csv"
    published = {"brake_A": "+190.4 [+131.4, +255.0]", "brake_B": "+218.0 [+151.2, +288.7]"}
    for ev in C.EVENTS:
        c, tab = build_cells(root, "philadelphia", ev, 20.0)
        d, drivers = pd.factorize(c["driver_id"])
        s, segs = pd.factorize(c["segment"])
        d, s, nS = d.astype(np.int64), s.astype(np.int64), len(segs)
        km, y = c["metres"].to_numpy() / 1000, c["y"].to_numpy().astype(float)
        _, _, info = feature_matrix(pd.Index(segs), tab)
        X = feature_matrix_micro(pd.Index(segs), tab, mf)[0]
        tau0, taug = hp_from_2c(root, "philadelphia")
        kw = dict(Z=c[["peak"]].to_numpy().astype(float), X=X, L=laplacian(pd.Index(segs), info), tau0=tau0, taug=taug)
        sc = pd.DataFrame({"segment": segs, "raw": np.log((np.bincount(s, y, nS) + 0.5) / np.bincount(s, km, nS))})
        state = []
        for k, (dd, n) in {"psi_2c": (d, len(drivers)), "road_only": (np.zeros(len(y), np.int64), 1)}.items():
            sc[k] = M.fit(dd, s, km, y, n, nS, lam_a=1.0, **kw).psi
            state.append(f"{k} converged {OK['success']}")
        df = sc.merge(seg, on="segment", how="left").merge(dev, on="segment", how="left").merge(rd(mf), on="segment", how="left").merge(test, on="segment", how="left")
        df = df[(df["in_phl_city"] == 1) & df["length"].notna()].reset_index(drop=True)
        df[["crashes_dev_all", "crashes_test_all"]] = df[["crashes_dev_all", "crashes_test_all"]].fillna(0)
        say(f"   --- definition {ev[-1]} ({'; '.join(state)})")
        say(f"   published on 23 December 2026, road-only NOT converged: psi minus road-only {published[ev]}")
        for label, t in (("same segments as published", df), ("without freeways and ramps", df[~df["highway"].map(road_class).isin(C.FREEWAY)].reset_index(drop=True))):
            full, ci, _ = run_set(t, "crashes_dev_all", "crashes_test_all", np.random.default_rng(SEED), 1000)
            g = lambda k, p=1: f"{full[k]:+.{p}f} [{ci[k][0]:+.{p}f}, {ci[k][1]:+.{p}f}]"  # noqa: E731, B023
            say(f"   CORRECTED, {label} ({len(t):,} segments, {int(t['crashes_test_all'].sum()):,} crashes)")
            say(f"      H4a psi minus road-only {g('dLL_M2_M3')} | psi minus raw rate {g('dLL_M2_M4')}")
            say(f"      H4b braking on top of road features {g('dLL_M5_M1')} | H4c share of the crash-trained gain {g('ratio_H4c', 2)}")


def city_data(root, out, city, quiet):
    """Test segments and crashes exactly as in the registered run, plus the braking of every driver."""
    files = sorted((root / "raw" / "confirm" / city).glob("*.csv"))
    d, y = C.load_city_crashes(root, city, files, pd.read_csv(out / f"frozen_{city}.csv", dtype={"segment": "string"}, low_memory=False), quiet)
    t = pd.read_csv(root / "results" / "step1" / f"{city}_trip_segment.csv.gz", dtype={"driver_id": "string", "segment": "string"},
                    usecols=["driver_id", "segment", "peak", "metres"] + C.EVENTS)
    t = t.groupby(["driver_id", "segment", "peak"], as_index=False)[["metres"] + C.EVENTS].sum()
    t = t[t["metres"] >= 20]
    seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
    who, names = pd.factorize(t["driver_id"])
    s, segs = pd.factorize(t["segment"])
    a = pd.DataFrame({"segment": pd.array(segs, dtype="string")}).merge(seg[["segment", "length", "aadt", "highway"]], on="segment", how="left").merge(micro, on="segment", how="left")
    pos = pd.Index(segs).get_indexer(d["segment"])
    if (pos < 0).any():
        sys.exit(f"{city}: a test segment has no braking record; stopped.")
    return dict(d=d, y=y, L=d["length"].to_numpy(float), R=raw_features(d), F=raw_features(a), who=who, nD=len(names), s=s, pos=pos,
                km=t["metres"].to_numpy() / 1000, ev={e: t[e].to_numpy(float) for e in C.EVENTS})


def braking(D, ev, drivers):
    """Harsh brakes and kilometres per driven segment from the chosen drivers only."""
    m, n = np.isin(D["who"], drivers), len(D["F"])
    return np.bincount(D["s"][m], D["ev"][ev][m], n), np.bincount(D["s"][m], D["km"][m], n)


def teach(D, events, km, drop=()):
    """Simple Poisson teacher (as good as the network model in check 178); returns the score of each test segment."""
    use, cols = km > 0, [c for c in D["F"].columns if c not in drop]
    X, sd = standardize(D["F"].loc[use, cols])
    return D["R"][cols].to_numpy() @ (poisson_glm(events[use], km[use], X) / sd)


def learning_curve(D, city, say):
    say(f"\n   {city.upper()}: % of crashes on the top 10% of road length, mean (lowest to highest of {DRAWS} random groups of drivers)")
    lm, la = np.log(np.maximum(D["L"], 5.0)), D["R"]["log_aadt"].to_numpy()
    cap = lambda v: 100 * capture(v, D["y"], D["L"], Q)  # noqa: E731
    say(f"   signals per km (no drivers): {cap(np.log(D['d']['n_signals'].fillna(0).to_numpy(float) + 0.01) - lm):.1f}")
    rows = []
    for ev in C.EVENTS:
        say(f"   definition {ev[-1]}   drivers |      braking map       |  braking as teacher    | driven segments | harsh brakes")
        rng = np.random.default_rng(SEED)
        for n in DRIVERS:
            v = []
            for _ in range(1 if n >= D["nD"] else DRAWS):
                e, km = braking(D, ev, rng.permutation(D["nD"])[:n])
                v.append((cap(np.log(e[D["pos"]] + 0.01) - lm), cap(la + teach(D, e, km)), (km > 0).sum(), e.sum()))
            v = np.array(v)
            a, lo, hi = v.mean(0), v.min(0), v.max(0)
            say(f"                  {n:7d} | {a[0]:5.1f} ({lo[0]:4.1f} to {hi[0]:4.1f}) | {a[1]:5.1f} ({lo[1]:4.1f} to {hi[1]:4.1f}) | {a[2]:15,.0f} | {a[3]:12,.0f}")
            rows.append(dict(city=city, event=ev, drivers=n, map=a[0], map_lo=lo[0], map_hi=hi[0], teacher=a[1], teacher_lo=lo[1], teacher_hi=hi[1]))
    return rows


def extras(D, city, say):
    d, y, L = D["d"], D["y"], D["L"]
    lm, la = np.log(np.maximum(L, 5.0)), D["R"]["log_aadt"].to_numpy()
    sig = np.log(d["n_signals"].fillna(0).to_numpy(float) + 0.01) - lm
    tile = pd.factorize(np.floor(d["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(d["mid_lat"] / 0.02).astype(int).astype(str))[0]
    mem = [np.where(tile == t)[0] for t in range(tile.max() + 1)]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([mem[t] for t in rng.integers(0, len(mem), len(mem))]) for _ in range(1000)]
    base, bb = capture(sig, y, L, Q), np.array([capture(sig[i], y[i], L[i], Q) for i in draws])
    other = [c for c in C.CITIES if c != city][0]
    say(f"\n   {city.upper()}: % of crashes on the top 10% of road length; rule minus signals [95% interval]")
    say(f"   {'signals per km':<44} {100 * base:5.1f}")
    ok = []
    for ev in C.EVENTS:
        e, km = braking(D, ev, np.arange(D["nD"]))
        rules = {"teacher": la + teach(D, e, km), "teacher that never sees signals": la + teach(D, e, km, SIGNAL_COLUMNS),
                 "signals + weights, same city": z(sig) + z(la + d[f"w_{city}_{ev}"].to_numpy()),
                 "signals + weights, other city": z(sig) + z(la + d[f"w_{other}_{ev}"].to_numpy())}
        for n, v in rules.items():
            lo, hi = np.percentile(100 * (np.array([capture(v[i], y[i], L[i], Q) for i in draws]) - bb), [2.5, 97.5])
            a = 100 * capture(v, y, L, Q)
            say(f"   {ev[-1]}  {n:<41} {a:5.1f}   {a - 100 * base:+5.1f} [{lo:+.1f}, {hi:+.1f}]")
            if n == "signals + weights, same city":
                ok.append(bool(lo > 0))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    ap.add_argument("--parts", default="1234")
    a = ap.parse_args()
    root = Path(a.root)
    conf, out = root / "results" / "confirm", root / "results" / "post_confirm"
    out.mkdir(parents=True, exist_ok=True)
    official = C.sha(conf / "confirmatory_report.txt")
    if C.sha(Path(C.__file__)) != REGISTERED:
        sys.exit("confirm_test.py is not the registered version; nothing was run.")
    frozen = json.loads((conf / "freeze.json").read_text(encoding="utf-8"))["files"]
    changed = [Path(f).name for f, h in frozen.items() if not Path(f).exists() or C.sha(f) != h]
    if changed:
        sys.exit(f"Changed since the registration: {changed}; nothing was run.")
    lines, t0 = [], time.time()
    report = out / f"post_confirm_report_parts{a.parts}.txt"

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        report.write_text("\n".join(lines), encoding="utf-8")

    say(f"AFTER THE CONFIRMATORY TEST ({C.NOW()}). Nothing here changes the registered result.")
    say(f"confirmatory_report.txt sha256 {official}")
    if "1" in a.parts:
        duplicates(root, say)
    if "2" in a.parts:
        h4a(root, say)
    if "3" in a.parts or "4" in a.parts:
        D = {c: city_data(root, conf, c, lambda t="": None) for c in C.CITIES}
        for c in C.CITIES:
            say(f"\n   {c}: {len(D[c]['d']):,} test segments, {int(D[c]['y'].sum()):,} crashes, {D[c]['nD']} drivers (registered run: 9,834 / 6,837 and 77,651 / 481,540)")
    if "3" in a.parts:
        say("\n===== PART 3, EXPLORATORY: HOW MANY DRIVERS ARE NEEDED? =====")
        rows = [r for c in C.CITIES for r in learning_curve(D[c], c, say)]
        pd.DataFrame(rows).to_csv(out / "driver_curve.csv", index=False)
        say("   Groups of 75 overlap heavily, so their range looks narrower than it would for new drivers. Nothing is extrapolated beyond 100.")
    if "4" in a.parts:
        say("\n===== PART 4, EXPLORATORY: WHAT DOES BRAKING ADD TO SIGNALS? =====")
        ok = [x for c in C.CITIES for x in extras(D[c], c, say)]
        say(f"\n   READING RULE 4b (Philadelphia A, B, Atlanta A, B): {ok} -> {'worth a new registered test in new cities' if all(ok) else 'not worth a new test in this form'}")
    same = C.sha(conf / "confirmatory_report.txt") == official
    say(f"\nconfirmatory_report.txt unchanged: {same}\nfinished {C.NOW()} ({(time.time() - t0) / 60:.0f} min)")
    print(f"report: {report}")


if __name__ == "__main__":
    main()
