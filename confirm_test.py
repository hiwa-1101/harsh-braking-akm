"""
Confirmatory test: harsh-braking maps against traffic signals (see OSF plan).

  python confirm_test.py prepare    builds and hashes the frozen tables (no crash data is read)
  python confirm_test.py rehearse   runs everything on Philadelphia 2016-2019, already explored (code check)
  python confirm_test.py run        the one confirmatory run, only after the OSF registration

'run' refuses to start unless results\\confirm\\OSF_URL.txt holds the registration link, the script and
frozen tables still have the registered hashes, and no earlier confirmatory report exists.

Crash files go here, AFTER registration only:
  raw\\confirm\\philadelphia\\*.csv   PennDOT county CRASH tables for 2023, 2024 and 2025 (crash table only)
  raw\\confirm\\atlanta\\*.csv        ARC "Crashes 2020-2024"
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from check178_teacher import capture, raw_features
from check180_audit import cv_ll, seg_ll
from data.network import load_projected, snap
from eval.crashmodel import nb_fit
from features.segments import road_class
from step3a_dev_select import controls, z

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)
CITIES = ["philadelphia", "atlanta"]
CODE = {"philadelphia": "PHL", "atlanta": "ATL"}
YEARS = {"philadelphia": (2023, 2025), "atlanta": (2020, 2024)}
EVENTS = ["brake_A", "brake_B"]
FREEWAY = ["motorway", "link"]
SHARES, MAIN, SNAP_M, NBOOT, SEED = (0.05, 0.10, 0.20), 0.10, 20.0, 2000, 2026
COUNTY_MIN = 100      # crashes a county needs in every year to count as covered; fewer = stray records
COUNTIES = ["https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_500k.zip",
            "https://www2.census.gov/geo/tiger/TIGER2022/COUNTY/tl_2022_us_county.zip"]
ID, YEAR = ["crn"], ["crash_year", "crash year", "year"]
LAT = ["dec_latitude", "dec_lat", "latitude", "lat"]
LON = ["dec_longitude", "dec_long", "dec_lon", "longitude", "lon"]
COUNTY = ["area__county", "area: county"]
NOW = lambda: time.strftime("%Y-%m-%d %H:%M:%S %z")  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- prepare
def prepare(root, out):
    if (out / "freeze.json").exists() and (out / "OSF_URL.txt").exists():
        sys.exit("The tables are already registered. Preparing them again would break the registration.")
    W = pd.read_csv(root / "results" / "check178" / "check178_weights.csv")
    for city in CITIES:
        seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
        seg = seg[[c for c in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"] if c in seg]]
        micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
        t = pd.read_csv(root / "results" / "step1" / f"{city}_trip_segment.csv.gz", dtype={"driver_id": "string", "segment": "string"},
                        usecols=["driver_id", "segment", "peak", "metres"] + EVENTS)
        t = t.groupby(["driver_id", "segment", "peak"], as_index=False)[["metres"] + EVENTS].sum()
        s = t[t["metres"] >= 20].groupby("segment", as_index=False)[["metres"] + EVENTS].sum()
        d = s.merge(seg, on="segment", how="left").merge(micro, on="segment", how="left")
        d = d[d["length"].notna() & ~d["highway"].map(road_class).isin(FREEWAY)]
        if city == "philadelphia":
            d = d[d["in_phl_city"] == 1]
            d["county"] = "PHILADELPHIA"
        else:
            import geopandas as gpd
            for url in COUNTIES:
                try:
                    g = gpd.read_file(url)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"county file not reached ({type(e).__name__}), trying the next one")
            else:
                sys.exit("County boundaries could not be downloaded; nothing was frozen.")
            g = g[g["STATEFP"] == "13"][["NAME", "geometry"]].to_crs(4326)
            p = gpd.GeoDataFrame(d[["segment"]], geometry=gpd.points_from_xy(d["mid_lon"], d["mid_lat"]), crs=4326)
            j = gpd.sjoin(p, g, how="left", predicate="within").drop_duplicates("segment")
            d["county"] = d["segment"].map(j.set_index("segment")["NAME"]).str.upper()
        d = d.sort_values("segment").reset_index(drop=True)
        R = raw_features(d)
        for ev in EVENTS:
            for other in CITIES:
                w = W[(W["event"] == ev) & (W["teacher"] == f"road-only {CODE[other]}")].set_index("feature")["weight_raw"].reindex(R.columns)
                if w.isna().any():
                    sys.exit(f"weights missing for {other} {ev}; run check178 first")
                d[f"w_{other}_{ev}"] = R.to_numpy() @ w.to_numpy()
        d.to_csv(out / f"frozen_{city}.csv", index=False)
        print(f"{city}: {len(d):,} segments, {d['length'].sum() / 1000:,.0f} km, with a signal within 20 m {(d['n_signals'] > 0).mean():.1%}, county known {d['county'].notna().mean():.1%}")
        old = [f for f in (root / "raw" / "crashes" / city).glob("*") if f.is_file()] if (root / "raw" / "crashes" / city).exists() else []
        print(f"   crash files already on this computer for {city}: {[f.name for f in old] or 'none'}")
    here = Path(__file__).resolve().parent
    files = [out / f"frozen_{c}.csv" for c in CITIES] + [root / "results" / "check178" / "check178_weights.csv", root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv"]
    files += [here / f for f in ("confirm_test.py", "check178_teacher.py", "check180_audit.py", "step3a_dev_select.py", "eval/crashmodel.py", "data/network.py", "features/segments.py")]
    fr = {"time": NOW(), "files": {str(f): sha(f) for f in files}}
    (out / "freeze.json").write_text(json.dumps(fr, indent=2), encoding="utf-8")
    print("\nsha256 values for the OSF plan")
    for f, h in fr["files"].items():
        print(f"   {Path(f).name:<40} {h}")
    print(f"   {'freeze.json':<40} {sha(out / 'freeze.json')}")


# ------------------------------------------------------------------------------------------- crashes
def read_crashes(files, city, years, say):
    parts = []
    for f in files:
        d = pd.read_csv(f, low_memory=False, encoding="latin-1")
        low = {c.lower().replace("ï»¿", "").strip().lstrip("\ufeffï»¿"): c for c in d.columns}
        pick = lambda names: next((low[n] for n in names if n in low), None)  # noqa: E731
        la, lo, yr, i, co = pick(LAT), pick(LON), pick(YEAR), pick(ID), pick(COUNTY)
        if not (la and lo and yr) or (city == "philadelphia" and not i) or (city == "atlanta" and not co):
            sys.exit(f"{f.name}: a needed column is missing. Columns: {list(d.columns)[:60]}. No result was computed.")
        parts.append(pd.DataFrame({"id": d[i].astype(str) if i else [f"{f.name}_{k}" for k in range(len(d))], "year": pd.to_numeric(d[yr], errors="coerce"),
                                   "lat": pd.to_numeric(d[la], errors="coerce"), "lon": pd.to_numeric(d[lo], errors="coerce"),
                                   "county": d[co].astype(str).str.upper().str.replace(" COUNTY", "", regex=False).str.strip() if co else "PHILADELPHIA"}))
    c = pd.concat(parts, ignore_index=True)
    n = [len(c)]
    c = c[c["year"].between(*years)]
    n.append(len(c))
    c = c.drop_duplicates("id")
    n.append(len(c))
    c = c[c["lat"].between(24, 50) & c["lon"].between(-125, -66)].reset_index(drop=True)
    n.append(len(c))
    say(f"   rows {n[0]:,} | in {years[0]}-{years[1]} {n[1]:,} | after removing repeated identifiers {n[2]:,} | with coordinates {n[3]:,}")
    say(f"   crashes per year: {c['year'].astype(int).value_counts().sort_index().to_dict()}")
    return c


def attach(root, city, c, d, say):
    """Snap to ALL roads first; crashes on freeways and ramps then drop out with those roads."""
    Gp, tr = load_projected(root, city)
    s, _ = snap(Gp, tr, c["lon"], c["lat"], SNAP_M)
    y = pd.Series(s).dropna().value_counts()
    y = d["segment"].map(y).fillna(0).to_numpy(float)
    say(f"   within {SNAP_M:.0f} m of a road {pd.Series(s).notna().mean():.1%} | on the {len(d):,} test segments {int(y.sum()):,}")
    return y


def load_city_crashes(root, city, files, d, say, report=None):
    """Read, check and match one city. Stops, and frees the one run, if the file is not usable."""
    def stop(msg):
        if report is not None and report.exists():
            report.rename(report.with_name(f"stopped_before_results_{time.strftime('%Y%m%d_%H%M%S')}.txt"))
        sys.exit(f"{city}: {msg} No result was computed. Log this in the paper as a stop before results.")
    try:
        c = read_crashes(files, city, YEARS[city], say)
    except SystemExit as e:
        stop(str(e))
    want = set(range(YEARS[city][0], YEARS[city][1] + 1))
    have = set(c["year"].astype(int))
    if not have:
        stop("no crash with coordinates in the registered years.")
    if want - have:
        say(f"   WARNING: years missing from the file: {sorted(want - have)}")
    if city == "atlanta":                        # covered county = at least COUNTY_MIN crashes in every year of the file
        n = c.groupby(["county", "year"]).size().unstack(fill_value=0)
        ok = set(n.index[(n >= COUNTY_MIN).all(axis=1)])
        out_ = n.loc[[k for k in n.index if k not in ok]].sum(axis=1)
        say(f"   counties left out, with their crashes: {out_.to_dict() or 'none'}")
        d = d[d["county"].isin(ok)].reset_index(drop=True)
        say(f"   covered counties with driven segments: {sorted(set(d['county']))}")
        if d.empty:
            stop(f"county names do not match; the file has {sorted(set(c['county']))[:15]}.")
    y = attach(root, city, c, d, say)
    if y.sum() == 0:
        stop("no crash matched a test segment.")
    return d, y


# ------------------------------------------------------------------------------------------- analysis
def analyse(d, y, city, say, dev=None):
    R, L = raw_features(d), d["length"].to_numpy(float)
    lm, la = np.log(np.maximum(L, 5.0)), R["log_aadt"].to_numpy()
    sig = np.log(d["n_signals"].fillna(0).to_numpy(float) + 0.01) - lm
    tile = pd.factorize(np.floor(d["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(d["mid_lat"] / 0.02).astype(int).astype(str))[0]
    nt = tile.max() + 1
    mem = [np.where(tile == t)[0] for t in range(nt)]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([mem[t] for t in rng.integers(0, nt, nt)]) for _ in range(NBOOT)]
    pick = np.random.default_rng(SEED).integers(0, nt, (NBOOT, nt))
    other = [c for c in CITIES if c != city][0]
    res = {}
    sb = {q: np.array([capture(sig[i], y[i], L[i], q) for i in draws]) for q in SHARES}

    def compare(name, v):
        txt, main = f"   {name:<34}", None
        for q in SHARES:
            a, b = capture(sig, y, L, q), capture(v, y, L, q)
            lo, hi = np.percentile(100 * (sb[q] - np.array([capture(v[i], y[i], L[i], q) for i in draws])), [2.5, 97.5])
            txt += f" | {100 * b:5.1f}  {100 * (a - b):+5.1f} [{lo:+.1f}, {hi:+.1f}]"
            if q == MAIN:
                main = (100 * (a - b), lo, hi)
        say(txt)
        return main

    say(f"   segments {len(d):,}, road length {L.sum() / 1000:,.0f} km, tiles {nt}, crashes {int(y.sum()):,}")
    say("   share of crashes on the top 5, 10 and 20% of road length, then signals minus the rule [95% interval]")
    say(f"   {'signals per km':<34}" + "".join(f" | {100 * capture(sig, y, L, q):5.1f}" + " " * 22 for q in SHARES))
    for name, v in (("AADT", la), ("junction size per km", np.log(R["deg_sum"].to_numpy()) - lm), ("short segments first", -lm)):
        compare(name, v)
    C0 = controls(d)
    B = np.column_stack([C0, R[["signal_any", "deg_sum", "deg_max"]].to_numpy()])
    for ev in EVENTS:
        say(f"   --- definition {ev[-1]}")
        res["H1", ev] = compare("H1  AADT x weights, same city", la + d[f"w_{city}_{ev}"].to_numpy())
        res["H2", ev] = compare("H2  harsh brakes per km of road", np.log(d[ev].to_numpy(float) + 0.01) - lm)
        compare("    AADT x weights, other city", la + d[f"w_{other}_{ev}"].to_numpy())
        X = np.column_stack([B, z(d[f"w_{city}_{ev}"])])
        if dev is not None:                       # slopes from earlier crashes, only the intercept from the test
            ll = {}
            for k, M in (("base", B), ("plus", X)):
                m, sd = M.mean(0), M.std(0)
                sd[sd == 0], m[0], sd[0] = 1.0, 0.0, 1.0
                M = (M - m) / sd
                f = nb_fit(dev, M)
                e = np.clip(M[:, 1:] @ f["coef"][1:], -30, 30)
                c0 = minimize_scalar(lambda c: -seg_ll(y, np.exp(e + c), f["alpha"]).sum(), bounds=(-15, 15), method="bounded", options={"xatol": 1e-7}).x
                ll[k] = seg_ll(y, np.exp(e + c0), f["alpha"])
            g, how = ll["plus"] - ll["base"], "slopes from 2016-2019"
        else:
            folds = [np.random.default_rng(SEED + r).integers(0, 5, nt)[tile] for r in range(5)]
            g, how = cv_ll(y, X, folds) - cv_ll(y, B, folds), "spatial cross-validation, no pass mark"
        pt = np.bincount(tile, g, nt)
        lo, hi = np.percentile(pt[pick].sum(1), [2.5, 97.5])
        res["H3", ev] = (pt.sum(), lo, hi)
        say(f"   H3  weights beyond volume, length, class, signals, junctions: {pt.sum():+.1f} [{lo:+.1f}, {hi:+.1f}] log-likelihood ({how})")
    return res


def verdict(r):
    lo, hi = [x[1] for x in r], [x[2] for x in r]
    return "SUPPORTED" if min(lo) > 0 else "REVERSED" if max(hi) < 0 else "NO CLEAR DIFFERENCE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "rehearse", "run"])
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "confirm"
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "prepare":
        return prepare(root, out)
    if not (out / "freeze.json").exists():
        sys.exit("Run 'python confirm_test.py prepare' first.")
    report, lines = out / ("rehearsal_report.txt" if a.mode == "rehearse" else "confirmatory_report.txt"), []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        report.write_text("\n".join(lines), encoding="utf-8")

    changed = [Path(f).name for f, h in json.loads((out / "freeze.json").read_text(encoding="utf-8"))["files"].items() if not Path(f).exists() or sha(f) != h]
    if changed:
        sys.exit(f"Changed since 'prepare': {changed}. Before registration run 'prepare' again; after it, restore the registered files.")
    T = {c: pd.read_csv(out / f"frozen_{c}.csv", dtype={"segment": "string"}, low_memory=False) for c in CITIES}
    dev = pd.read_csv(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv", dtype={"segment": "string"}).set_index("segment")["crashes_dev_all"]
    ydev = T["philadelphia"]["segment"].map(dev).fillna(0).to_numpy(float)

    if a.mode == "rehearse":
        say(f"REHEARSAL on Philadelphia 2016-2019 ({NOW()}). Not evidence: these crashes were used to find the idea.")
        c = read_crashes(sorted((root / "raw" / "crashes" / "philadelphia").glob("*.csv")), "philadelphia", (2016, 2019), say)
        y = attach(root, "philadelphia", c, T["philadelphia"], say)
        say(f"   same counts as the development file: {bool(np.array_equal(y, ydev))} (difference {np.abs(y - ydev).sum():.0f} crashes)")
        analyse(T["philadelphia"], y, "philadelphia", say, dev=ydev)
        say("   EXPECTED from check 182 at 10%: signals 25.4; same-city weights 20.1 (A), 20.7 (B); harsh brakes 14.1 (A), 13.8 (B)")
        say("   H3 is fitted and tested on the same crashes here, so its value means nothing.")
        say("\nATLANTA CODE CHECK with INVENTED crashes (random points on random segments, no real data)")
        rng, A = np.random.default_rng(1), T["atlanta"]
        i = rng.integers(0, len(A), 60000)
        fake = pd.DataFrame({"OBJECTID": np.arange(len(i)), "Crash Year": rng.integers(2020, 2025, len(i)), "KABCO Severity": "INVENTED",
                             "Latitude": A["mid_lat"].to_numpy()[i], "Longitude": A["mid_lon"].to_numpy()[i], "Area: County": A["county"].to_numpy()[i]})
        for names in ({}, {"Crash Year": "Crash_Year", "Area: County": "Area__County"}):   # both header styles of the portal
            f = out / "invented_atlanta.csv"
            fake.rename(columns=names).to_csv(f, index=False, encoding="utf-8-sig")
            d2, y2 = load_city_crashes(root, "atlanta", [f], A, say)
            f.unlink()
        analyse(d2, y2, "atlanta", say)
        say("   These Atlanta numbers mean nothing. The check passes if this line is reached.")
        return None

    url_f = out / "OSF_URL.txt"
    if not url_f.exists() or "osf.io" not in url_f.read_text(encoding="utf-8"):
        sys.exit("Register the plan on OSF first and save the link in results\\confirm\\OSF_URL.txt. Nothing was read.")
    if report.exists():
        sys.exit("The confirmatory test has already been started once. It is not run again.")
    files = {c: sorted((root / "raw" / "confirm" / c).glob("*.csv")) for c in CITIES}
    if not all(files.values()):
        sys.exit(f"Crash files missing: { {c: len(v) for c, v in files.items()} }. Nothing was read.")
    say(f"CONFIRMATORY TEST, started {NOW()}")
    say(f"registration {url_f.read_text(encoding='utf-8').strip()} | freeze.json {sha(out / 'freeze.json')}")
    for c in CITIES:
        for f in files[c]:
            say(f"   {f.name} | written {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(f.stat().st_mtime))} | arrived on this computer {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(f.stat().st_ctime))} | sha256 {sha(f)}")
    R, ready = {}, {}
    # both files are read and checked before any result of either city is computed
    for city in CITIES:
        say(f"\n===== READING {city.upper()} {YEARS[city][0]}-{YEARS[city][1]} =====")
        ready[city] = load_city_crashes(root, city, files[city], T[city], say, report)
    for city in CITIES:
        say(f"\n===== RESULTS {city.upper()} {YEARS[city][0]}-{YEARS[city][1]} =====")
        d, y = ready[city]
        R[city] = analyse(d, y, city, say, dev=ydev if city == "philadelphia" else None)
    say("\n===== REGISTERED DECISIONS =====")
    for h in ("H1", "H2"):
        v = {c: verdict([R[c][h, e] for e in EVENTS]) for c in CITIES}
        both = set(v.values()) == {"SUPPORTED"}
        say(f"   {h}: Philadelphia {v['philadelphia']} | Atlanta {v['atlanta']} -> {'SUPPORTED in both cities' if both else 'NOT SUPPORTED in both cities; report each city as it is'}")
    say(f"   H3: Philadelphia {verdict([R['philadelphia']['H3', e] for e in EVENTS])}")
    say(f"finished {NOW()}")
    print(f"report: {report}")


if __name__ == "__main__":
    main()
