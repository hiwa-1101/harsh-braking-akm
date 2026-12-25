"""
Registered test of the driver part on new cars in a new city: VED, Ann Arbor (see the VED plan).

  python ved_test.py prepare    downloads the Ann Arbor road map, computes the expected braking rate of every road
                                from Philadelphia, Atlanta and Memphis only, freezes and hashes it (no VED data needed)
  python ved_test.py rehearse   runs the analysis on the three known cities and the VED reader on INVENTED trips
  python ved_test.py run        the one confirmatory run, only after the OSF registration

VED files go here, AFTER registration only:   raw\\ved\\   (the weekly VED_*_week.csv files, any subfolder)

What is tested (A and B must agree; limits are 98.33%, i.e. 95% shared by three claims):
  V1  a car's score comes back on other roads and other trips
  V2  score x roads, with a reference from other cities, predicts later braking better than brakes per km x km
  V3  the reference from other cities is nearly as good as one built from Ann Arbor cars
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

from check178_teacher import raw_features
from check199_drivers import CITIES, EVENTS, SEED, deviance, rho, shrink
from check200_driver_fair import expected, load, rate_model
from check201_source import halves
from data.network import load_projected, snap
from features.events import add_events

warnings.filterwarnings("ignore")
CITY, BOX = "annarbor", (-83.88, 42.18, -83.62, 42.36)      # west, south, east, north: wider than the city
SPLITS, NBOOT, TILE, MIN_KM, SNAP_M, MOVING = 100, 1000, 0.01, 10.0, 30.0, 5.0
LEVEL = [100 * 0.05 / 3 / 2, 100 - 100 * 0.05 / 3 / 2]       # 98.33% interval
V1_MIN, V1_LOW, V3_MAX = 0.60, 0.50, 10.0
MIN_CARS, MIN_MATCH, MIN_BRAKES = 100, 0.60, 2000            # below this the file is not usable: stop before results
CONTROL = {"traffic_signals": "n_signals", "stop": "n_stop", "give_way": "n_give_way", "crossing": "n_crossing"}
COLS = {"VehId": "veh", "Trip": "trip", "Timestamp(ms)": "ms", "Latitude[deg]": "lat", "Longitude[deg]": "lon", "Vehicle Speed[km/h]": "v"}
NOW = lambda: time.strftime("%Y-%m-%d %H:%M:%S %z")  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def osm_columns(F):
    """Traffic volume is left out: no file for Michigan, and a transferable reference should need only the free map."""
    return [c for c in F.columns if c not in ("log_aadt", "aadt_missing")]


# ------------------------------------------------------------------------------------------------ prepare
def road_table(root):
    """Ann Arbor roads with the same features, built with the same rules, as the three known cities."""
    import geopandas as gpd
    import osmnx as ox
    from osm_segment_features import num
    from shapely.geometry import Point

    gml = root / "raw" / "osm" / f"{CITY}_drive_trips.graphml"
    if not gml.exists():
        print("downloading the road network of Ann Arbor from OpenStreetMap")
        ox.save_graphml(ox.graph_from_bbox(BOX, network_type="drive", simplify=True, truncate_by_edge=True), gml)
    Gp, _ = load_projected(root, CITY)
    e = ox.graph_to_gdfs(Gp, nodes=False).reset_index()
    e["segment"] = [f"{min(u, v)}-{max(u, v)}" for u, v in zip(e["u"], e["v"])]
    deg = pd.DataFrame({"a": np.r_[e["u"], e["v"]], "b": np.r_[e["v"], e["u"]]}).drop_duplicates().groupby("a").size()
    e = e.drop_duplicates("segment").copy()
    e["deg_u"], e["deg_v"] = e["u"].map(deg).fillna(1).astype(int), e["v"].map(deg).fillna(1).astype(int)
    e["deg_max"] = e[["deg_u", "deg_v"]].max(axis=1)
    a = gpd.GeoSeries([Point(g.coords[0]) for g in e.geometry], index=e.index, crs=e.crs)
    b = gpd.GeoSeries([Point(g.coords[-1]) for g in e.geometry], index=e.index, crs=e.crs)
    e["sinuosity"] = (e.geometry.length / a.distance(b).clip(lower=1.0)).clip(upper=5.0)
    e["maxspeed_kmh"] = e["maxspeed"].map(num) if "maxspeed" in e else np.nan
    e["lanes_n"] = e["lanes"].map(lambda v: num(v, r"\d+")) if "lanes" in e else np.nan
    e["highway"] = e["highway"].map(lambda v: v[0] if isinstance(v, list) else v)
    mid = gpd.GeoSeries(e.geometry.interpolate(0.5, normalized=True), crs=e.crs).to_crs(4326)
    e["mid_lon"], e["mid_lat"], e["aadt"] = mid.x.round(6), mid.y.round(6), np.nan

    print("downloading signals, stop signs, crossings and rail crossings")
    p = ox.features_from_bbox(BOX, tags={"highway": list(CONTROL), "railway": "level_crossing"})
    p = p[p.geometry.geom_type == "Point"]
    kind = p["highway"].map(CONTROL) if "highway" in p else pd.Series(index=p.index, dtype=object)
    if "railway" in p:
        kind = kind.where(kind.notna(), p["railway"].map({"level_crossing": "n_rail"}))
    p = gpd.GeoDataFrame({"kind": kind.to_numpy()}, geometry=p.geometry.to_numpy(), crs=4326).dropna(subset=["kind"]).to_crs(e.crs)
    p["geometry"] = p.buffer(20.0)
    j = gpd.sjoin(e[["segment", "geometry"]], p, predicate="intersects", how="inner")
    cnt = j.groupby(["segment", "kind"]).size().unstack(fill_value=0)
    for c in list(CONTROL.values()) + ["n_rail"]:
        e[c] = e["segment"].map(cnt[c]).fillna(0).astype(int) if c in cnt else 0
    keep = ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "deg_u", "deg_v", "deg_max", "sinuosity", "maxspeed_kmh", "lanes_n"]
    return e[keep + list(CONTROL.values()) + ["n_rail"]].sort_values("segment").reset_index(drop=True), gml


def reference(known, F, ev):
    """Expected harsh brakes per km of each road: mean of the rates learned in the given cities."""
    cols = osm_columns(F)
    return np.mean([rate_model(D, ev, np.ones(len(D["d"]), bool), cols)(F) for D in known], axis=0)


def prepare(root, out):
    if (out / "freeze.json").exists() and (out / "OSF_URL.txt").exists():
        sys.exit("Already registered. Preparing again would break the registration.")
    t, gml = road_table(root)
    F, known = raw_features(t), [load(root, c) for c in CITIES]
    for ev in EVENTS:
        t[f"rate_{ev}"] = reference(known, F, ev)
    t.to_csv(out / "frozen_annarbor.csv", index=False)
    print(f"Ann Arbor: {len(t):,} road segments, {t['length'].sum() / 1000:,.0f} km, with a signal {(t['n_signals'] > 0).mean():.1%}, with a stop sign {(t['n_stop'] > 0).mean():.1%}")
    here = Path(__file__).resolve().parent
    files = [out / "frozen_annarbor.csv", gml] + [here / f for f in (
        "ved_test.py", "check178_teacher.py", "check180_audit.py", "check199_drivers.py", "check200_driver_fair.py", "check201_source.py",
        "data/network.py", "features/events.py", "features/segments.py", "osm_segment_features.py")]
    (out / "freeze.json").write_text(json.dumps({"time": NOW(), "files": {str(f): sha(f) for f in files}}, indent=2), encoding="utf-8")
    print("\nsha256 values for the OSF plan")
    for f in files + [out / "freeze.json"]:
        print(f"   {f.name:<34} {sha(f)}")


# ------------------------------------------------------------------------------------------------ reading VED
def read_week(f, Gp, tr, q):
    """One weekly file -> metres and harsh brakes per car, trip and road."""
    d = pd.read_csv(f, usecols=lambda c: c.strip() in COLS)
    d.columns = [COLS[c.strip()] for c in d.columns]
    if set(d.columns) != set(COLS.values()):
        raise ValueError(f"{f.name}: columns missing, found only {sorted(d.columns)}")
    d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["veh", "trip", "ms", "lat", "lon"])
    if d.empty:
        return None
    d = d.sort_values(["veh", "trip", "ms"], kind="stable").reset_index(drop=True)
    code = d.groupby(["veh", "trip"], sort=False).ngroup().to_numpy()
    sec = d["ms"].to_numpy(float) / 1000
    sec = sec - pd.Series(sec).groupby(code).transform("min").to_numpy()
    key = code * 1e7 + sec
    # one row per second of every trip
    last = pd.Series(sec).groupby(code).max().to_numpy()
    n = np.minimum(np.floor(last), 86399).astype(int) + 1      # a broken clock cannot create a trip longer than a day
    g_code = np.repeat(np.arange(len(n)), n)
    g_sec = np.arange(n.sum()) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    g_key = g_code * 1e7 + g_sec
    # speed: the newest reading, not older than 1.5 s
    ok = d["v"].notna().to_numpy()
    i = np.searchsorted(key[ok], g_key, side="right") - 1
    age = np.where(i >= 0, g_key - key[ok][np.maximum(i, 0)], np.inf)
    v = np.where(age <= 1.5, d["v"].to_numpy(float)[ok][np.maximum(i, 0)], np.nan)
    # position: GPS changes only every few seconds, so it is interpolated between its changes
    same = np.r_[False, code[1:] == code[:-1]]
    moved = ~same | np.r_[True, (np.diff(d["lat"]) != 0) | (np.diff(d["lon"]) != 0)] | np.r_[~same[1:], True]
    lat, lon = (np.interp(g_key, key[moved], d[c].to_numpy(float)[moved]) for c in ("lat", "lon"))
    veh, trip = (d[c].groupby(code).first().to_numpy() for c in ("veh", "trip"))
    s = pd.DataFrame({"trip_id": g_code, "t": g_sec, "velocity_kmh": v, "latitude": lat, "longitude": lon})
    s, _ = add_events(s)                                       # the project's own definitions, unchanged
    q["seconds"] += len(s)
    q["with_speed"] += int(s["velocity_kmh"].notna().sum())
    s = s[(s["velocity_kmh"] >= MOVING) | (s[EVENTS].sum(axis=1) > 0)]
    if s.empty:
        return None
    seg, _ = snap(Gp, tr, s["longitude"], s["latitude"], SNAP_M)
    s = s.assign(segment=seg, metres=np.where(s["velocity_kmh"] >= MOVING, s["velocity_kmh"] / 3.6, 0.0))
    q["moving"] += len(s)
    s = s[s["segment"].notna()]
    q["matched"] += len(s)
    s["driver_id"] = "car" + pd.Series(veh[s["trip_id"]], index=s.index).astype(int).astype(str)
    s["trip_id"] = s["driver_id"] + "_" + pd.Series(trip[s["trip_id"]], index=s.index).astype(int).astype(str)
    return s.groupby(["driver_id", "trip_id", "segment"], as_index=False)[["metres"] + EVENTS].sum()


def read_ved(root, files, table, say, strict=True):
    Gp, tr = load_projected(root, CITY)
    q, parts = dict(seconds=0, with_speed=0, moving=0, matched=0), []
    for k, f in enumerate(files, 1):
        parts.append(read_week(f, Gp, tr, q))
        if k % 5 == 0 or k == len(files):
            print(f"   file {k} of {len(files)}", flush=True)
    parts = [x for x in parts if x is not None]
    if not parts:
        raise ValueError("no usable row in the files")
    t = pd.concat(parts, ignore_index=True).groupby(["driver_id", "trip_id", "segment"], as_index=False)[["metres"] + EVENTS].sum()
    t = t[(t["metres"] > 0) & t["segment"].isin(set(table["segment"]))].reset_index(drop=True)
    say(f"   {len(files)} files, {q['seconds'] / 3600:,.0f} hours, speed known {q['with_speed'] / q['seconds']:.1%}, moving seconds within {SNAP_M:.0f} m of a road {q['matched'] / max(q['moving'], 1):.1%}")
    say(f"   {t['driver_id'].nunique()} cars, {t['trip_id'].nunique():,} trips, {t['metres'].sum() / 1000:,.0f} km, harsh brakes A {t['brake_A'].sum():,} and B {t['brake_B'].sum():,}")
    if strict and (t["driver_id"].nunique() < MIN_CARS or q["matched"] / q["moving"] < MIN_MATCH or t["brake_A"].sum() < MIN_BRAKES or t["brake_B"].sum() < MIN_BRAKES):
        raise ValueError(f"the file fails the usability limits ({MIN_CARS} cars, {MIN_MATCH:.0%} matched, {MIN_BRAKES} brakes)")
    return t


def as_data(t, table):
    """The structure used in checks 200 and 201."""
    d, names = pd.factorize(t["driver_id"])
    p, trips = pd.factorize(t["trip_id"])
    s, segs = pd.factorize(t["segment"])
    a = table.set_index("segment").loc[segs].reset_index()
    owner = np.zeros(len(trips), int)
    owner[p] = d
    D = dict(d=d, s=s, p=p, nD=len(names), nP=len(trips), owner=owner, km=t["metres"].to_numpy(float) / 1000,
             y={e: t[e].to_numpy(float) for e in EVENTS}, F=raw_features(table).set_axis(table["segment"]).loc[segs].reset_index(drop=True))
    return tiles(D, a), a


def tiles(D, a):
    k = pd.factorize(np.floor(a["mid_lon"] / TILE).astype(int).astype(str) + "_" + np.floor(a["mid_lat"] / TILE).astype(int).astype(str))[0]
    D["tile"], D["nT"] = k[D["s"]], k.max() + 1
    return D


# ------------------------------------------------------------------------------------------------ analysis
def compare(D, ev, Efar, Eloc, new_roads, splits):
    """Mean error per car of each prediction, and the two scores of every car in every split."""
    d, y, km, n = D["d"], D["y"][ev], D["km"], D["nD"]
    rng = np.random.default_rng(SEED)
    names = ["km", "raw", "score_far", "far", "local"]
    dev, times = {k: np.zeros(n) for k in names}, np.zeros(n)
    first, second, r_raw = np.full((splits, n), np.nan), np.full((splits, n), np.nan), []
    for i in range(splits):
        A, B = halves(D, rng, new_roads)
        g = lambda m, v: np.bincount(d[m], v[m], n)  # noqa: E731
        ok = np.where((g(A, km) >= MIN_KM) & (g(B, km) >= MIN_KM))[0]
        if len(ok) < 10:
            continue
        oa, ob, ka, kb, fa, fb, la, lb = (g(m, v)[ok] for v in (y, km, Efar, Eloc) for m in (A, B))
        sc = lambda e: shrink(oa, e * oa.sum() / e.sum())  # noqa: E731, B023
        far = sc(fa)
        P = {"km": kb, "raw": kb * np.exp(sc(ka)), "score_far": kb * np.exp(far), "far": fb * np.exp(far), "local": lb * np.exp(sc(la))}
        for k, m in P.items():
            dev[k][ok] += deviance(ob, np.maximum(m * ob.sum() / m.sum(), 1e-9))
        times[ok] += 1
        first[i, ok], second[i, ok] = far, ob / fb
        r_raw.append(rho(oa / ka, ob / kb))
    use = times > 0
    return {k: v[use] / times[use] for k, v in dev.items()}, first[:, use], second[:, use], float(np.mean(r_raw))


def mean_rho(a, b, idx=None):
    out = []
    for x, z in zip(a, b):
        if idx is not None:
            x, z = x[idx], z[idx]
        m = ~np.isnan(x)
        if m.sum() >= 10:
            out.append(rho(x[m], z[m]))
    return float(np.mean(out))


def segment_repeat(D, ev, E, share, splits=20):
    """The same road under two groups of cars, using a random share of the trips."""
    rng, out, n = np.random.default_rng(SEED), [], int(D["s"].max()) + 1
    for _ in range(splits):
        keep = rng.random(D["nP"])[D["p"]] < share
        side = (rng.permutation(D["nD"]) % 2)[D["d"]]
        o, e, k = ([np.bincount(D["s"][keep & (side == j)], v[keep & (side == j)], n) for j in (0, 1)] for v in (D["y"][ev], E, D["km"]))
        ok = (k[0] >= 1) & (k[1] >= 1)
        if ok.sum() >= 30:
            out.append((rho(*(np.log((o[j][ok] + .5) / (e[j][ok] + .5)) for j in (0, 1))), o[0][ok].mean(), ok.sum()))
    return np.mean(out, axis=0) if out else None


def analyse(D, rate, say, splits=SPLITS):
    cols, res = osm_columns(D["F"]), {"V1": [], "V2": [], "V3": []}
    rng = np.random.default_rng(SEED)
    for ev in EVENTS:
        Efar, Eloc = D["km"] * rate[ev][D["s"]], expected(D, ev, cols)
        say(f"   --- definition {ev[-1]}")
        dn, a, b, r_raw = compare(D, ev, Efar, Eloc, True, splits)
        r = mean_rho(a, b)
        boots = [mean_rho(a[:20], b[:20], rng.integers(0, a.shape[1], a.shape[1])) for _ in range(300)]
        lo, hi = np.percentile(boots, LEVEL)
        res["V1"].append(bool(r >= V1_MIN and lo > V1_LOW))
        say(f"   V1  score repeats on other roads and trips: {r:.2f} [{lo:.2f}, {hi:.2f}] ({a.shape[1]} cars); brakes per km repeats {r_raw:.2f}")
        dh, *_ = compare(D, ev, Efar, Eloc, False, splits)
        idx = [rng.integers(0, len(dh["raw"]), len(dh["raw"])) for _ in range(NBOOT)]
        pct = lambda v, k, ref: (100 * (1 - v[k].sum() / v[ref].sum()), *np.percentile([100 * (1 - v[k][i].sum() / v[ref][i].sum()) for i in idx], LEVEL))  # noqa: E731, B023
        g, lo, hi = pct(dh, "far", "raw")
        res["V2"].append(bool(lo > 0))
        say(f"   V2  usual roads: error of score x roads (reference from other cities) lower than brakes per km x km by {g:+.1f}% [{lo:+.1f}, {hi:+.1f}]")
        g, lo, hi = pct(dh, "far", "local")
        res["V3"].append(bool(-lo < V3_MAX))
        say(f"   V3  usual roads: error with the reference from other cities is {-g:+.1f}% [{-hi:+.1f}, {-lo:+.1f}] against a local reference")
        g = 100 * (1 - dh["score_far"].sum() / dh["raw"].sum())
        idx = [rng.integers(0, len(dn["raw"]), len(dn["raw"])) for _ in range(NBOOT)]
        h, hl, hh = pct(dn, "far", "raw")
        say(f"       no pass mark: score x km on usual roads {g:+.1f}%; score x roads on NEW roads {h:+.1f}% [{hl:+.1f}, {hh:+.1f}]")
        for share in (0.1, 0.3, 1.0):
            q = segment_repeat(D, ev, Efar, share)
            if q is not None:
                say(f"       no pass mark: the same ROAD under other cars, {share:.0%} of trips: repeats {q[0]:.2f} ({q[2]:,.0f} roads, {q[1]:.1f} brakes per road and half)")
    return res


# ------------------------------------------------------------------------------------------------ rehearsal data
def invented_trips(root, folder):
    """Fake cars on real Ann Arbor streets, written with the column names of the VED page."""
    import networkx as nx
    Gp, tr = load_projected(root, CITY)
    G = Gp.subgraph(max(nx.strongly_connected_components(Gp), key=len))
    nodes, rng, rows = list(G.nodes), np.random.default_rng(1), []
    for car in range(1, 41):
        habit = rng.gamma(4, 0.25)
        for trip in range(1, 25):
            u, w = rng.choice(len(nodes), 2, replace=False)
            path = nx.shortest_path(G, nodes[u], nodes[w], weight="length")
            x, y = (np.array([G.nodes[n][c] for n in path]) for c in ("x", "y"))
            along = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
            if along[-1] < 1500:
                continue
            v, z = [], 45.0
            for _ in range(int(along[-1] / 12)):
                z = z - rng.integers(10, 20) if z > 35 and rng.random() < 0.01 * habit else min(z + 3, 45)
                v.append(z)
            pos = np.minimum(np.cumsum(np.array(v) / 3.6), along[-1])
            lon, lat = tr.transform(np.interp(pos, along, x), np.interp(pos, along, y), direction="INVERSE")
            hold = np.arange(len(v)) // 3 * 3
            rows.append(pd.DataFrame({"DayNum": trip + 0.5, "VehId": car, "Trip": trip, "Timestamp(ms)": np.arange(len(v)) * 1000 + rng.integers(0, 150, len(v)),
                                      "Latitude[deg]": np.array(lat)[hold], "Longitude[deg]": np.array(lon)[hold], "Vehicle Speed[km/h]": np.round(v), "MAF[g/sec]": np.nan}))
    folder.mkdir(parents=True, exist_ok=True)
    d = pd.concat(rows, ignore_index=True)
    fs = [folder / "VED_000001_week.csv", folder / "VED_000002_week.csv"]
    d[d["Trip"] <= 12].to_csv(fs[0], index=False)
    d[d["Trip"] > 12].to_csv(fs[1], index=False)
    return fs


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "rehearse", "run"])
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "ved"
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "prepare":
        return prepare(root, out)
    if not (out / "freeze.json").exists():
        sys.exit("Run 'python ved_test.py prepare' first.")
    changed = [Path(f).name for f, h in json.loads((out / "freeze.json").read_text(encoding="utf-8"))["files"].items() if not Path(f).exists() or sha(f) != h]
    if changed:
        sys.exit(f"Changed since 'prepare': {changed}. Before registration run 'prepare' again; after it, restore the registered files.")
    report, lines = out / ("ved_rehearsal_report.txt" if a.mode == "rehearse" else "ved_confirmatory_report.txt"), []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        report.write_text("\n".join(lines), encoding="utf-8")

    table = pd.read_csv(out / "frozen_annarbor.csv", dtype={"segment": "string"})
    if a.mode == "rehearse":
        say(f"REHEARSAL ({NOW()}). Not evidence: the three cities were used to find the idea.")
        known = {c: load(root, c) for c in CITIES}       # tiles of 0.02 degrees here, as in check 200
        for c in CITIES:
            say(f"\n===== {c.upper()} as if it were new; reference from the other two cities, free map only =====")
            D = known[c]
            analyse(D, {ev: reference([known[o] for o in CITIES if o != c], D["F"], ev) for ev in EVENTS}, say, splits=30)
        say("\n===== VED READER with INVENTED cars on real Ann Arbor streets (no real data) =====")
        fs = invented_trips(root, out / "invented")
        t = read_ved(root, fs, table, say, strict=False)
        for f in fs:
            f.unlink()
        (out / "invented").rmdir()
        D, s = as_data(t, table)
        analyse(D, {ev: s[f"rate_{ev}"].to_numpy() for ev in EVENTS}, say, splits=10)
        say("   The invented numbers mean nothing. The rehearsal passes if this line is reached.")
        return None

    url = out / "OSF_URL.txt"
    if not url.exists() or "osf.io" not in url.read_text(encoding="utf-8", errors="replace"):
        sys.exit("Register the plan on OSF first and save the link in results\\ved\\OSF_URL.txt. Nothing was read.")
    if report.exists():
        sys.exit("The test has already been started once. It is not run again.")
    files = sorted((root / "raw" / "ved").rglob("VED_*week*.csv"))
    if not files:
        sys.exit("No VED_*_week.csv file in raw\\ved. Nothing was read.")
    say(f"CONFIRMATORY TEST ON VED, started {NOW()}")
    say(f"registration {url.read_text(encoding='utf-8', errors='replace').strip()} | freeze.json {sha(out / 'freeze.json')}")
    say(f"{len(files)} weekly files, first arrival on this computer {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(min(f.stat().st_ctime for f in files)))}")
    (out / "ved_file_hashes.txt").write_text("\n".join(f"{sha(f)}  {f.name}" for f in files), encoding="utf-8")
    say(f"hashes of the files: ved_file_hashes.txt, sha256 {sha(out / 'ved_file_hashes.txt')}")
    say("\n===== READING =====")
    try:
        t = read_ved(root, files, table, say)
    except Exception as e:  # noqa: BLE001
        report.rename(out / f"stopped_before_results_{time.strftime('%Y%m%d_%H%M%S')}.txt")
        sys.exit(f"Stopped before any result: {type(e).__name__}: {e}. Log this and send the text; change nothing.")
    t.to_csv(out / "ved_trip_segment.csv.gz", index=False)
    D, s = as_data(t, table)
    say("\n===== RESULTS, ANN ARBOR =====")
    r = analyse(D, {ev: s[f"rate_{ev}"].to_numpy() for ev in EVENTS}, say)
    say("\n===== REGISTERED DECISIONS (definition A, definition B) =====")
    for k, x in (("V1", "a car's score comes back on other roads and other trips"), ("V2", "score x roads beats brakes per km, with a reference from other cities"),
                 ("V3", "a reference from other cities is nearly as good as a local one")):
        say(f"   {k} {x}: {r[k]} -> {'SUPPORTED' if all(r[k]) else 'NOT SUPPORTED'}")
    say(f"finished {NOW()}")
    print(f"report: {report}")


if __name__ == "__main__":
    main()
