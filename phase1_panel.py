"""
Phase 1 - build the driver x road-segment panel for the AKM model.

Per city:
  1. reads all 1 Hz trajectory rows of the city, sorts each trip by time
  2. recomputes acceleration from speed (dt = 1 s only) and flags events:
       hard braking   a <= -2.75 m/s2  (10 km/h lost in one second, ~0.28 g)   <- main outcome
       mild braking   a <= -2.20 m/s2  (8 km/h/s)     severe braking a <= -3.30 m/s2 (12 km/h/s)
       hard accel     a >= +2.75 m/s2
     a run of consecutive flagged seconds counts as ONE event, placed at its first second
  3. snaps moving points (>= 5 km/h) and event points to the trip-area OSM network (<= 30 m)
  4. aggregates per (driver, segment): trips, seconds, metres, events, mean speed
  5. segment table: OSM attributes + HPMS 2018 AADT (nearest section <= 25 m)
                    + crashes snapped to segments (<= 20 m): PHL city crashes, FARS fatal

Usage (from D:\\hiwa\\IOT02):
    python phase1_panel.py                       # all three cities
    python phase1_panel.py --cities memphis      # one city

Outputs in D:\\hiwa\\IOT02\\results\\phase1\\ :
    <city>_panel.csv.gz       one row per (driver_id, segment)          -> the model's y_ij and e_ij
    <city>_segments.csv.gz    one row per driven segment, with AADT and crash counts
    phase1_report.txt         event rates, coverage of AADT and crashes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import osmnx as ox
    from pyproj import Transformer
except ImportError as e:
    sys.exit(f"Missing package ({e}). Run: python -m pip install pandas geopandas osmnx")

from phase0_overlap import city_key, log  # same folder
from download_datasets import study_box  # same folder

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
THRESH = {"brake": -2.75, "brake_mild": -2.20, "brake_severe": -3.30, "accel": 2.75}
MOVING_KMH = 5.0


# ----------------------------------------------------------------------------- trajectories
def load_city(traj: Path, trip_city: pd.Series, city: str, chunksize: int = 2_000_000) -> pd.DataFrame:
    trips = set(trip_city[trip_city == city].index)
    parts = []
    usecols = ["trip_id", "timestamp", "velocity_kmh", "latitude", "longitude"]
    dtypes = {"trip_id": "string", "velocity_kmh": "float32", "latitude": "float64", "longitude": "float64"}
    for ch in pd.read_csv(traj, usecols=usecols, dtype=dtypes, chunksize=chunksize):
        ch = ch[ch["trip_id"].isin(trips)]
        if len(ch):
            ts = pd.to_datetime(ch["timestamp"], errors="coerce")
            ch["t"] = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)  # unit-safe epoch seconds
            parts.append(ch.drop(columns="timestamp"))
    d = pd.concat(parts, ignore_index=True)
    d = d[d["latitude"].notna() & d["t"].notna()]
    d["t"] = d["t"].astype("int64")
    d = d.sort_values(["trip_id", "t"]).drop_duplicates(["trip_id", "t"]).reset_index(drop=True)
    return d


def add_events(d: pd.DataFrame) -> pd.DataFrame:
    same = d["trip_id"].eq(d["trip_id"].shift())
    dt = d["t"].diff().where(same)
    v = d["velocity_kmh"].astype("float64") / 3.6
    acc = (v.diff() / dt).where(dt == 1)
    d["acc"] = acc.astype("float32")
    for name, th in THRESH.items():
        flag = (acc >= th) if th > 0 else (acc <= th)
        prev = flag.shift(fill_value=False) & same
        d[name] = (flag & ~prev).astype("int8")
    return d


# ----------------------------------------------------------------------------- snapping
def project_graph(graphml: Path):
    log(f"loading {graphml.name}")
    G = ox.load_graphml(graphml)
    Gp = ox.project_graph(G)
    return Gp, Transformer.from_crs("EPSG:4326", Gp.graph["crs"], always_xy=True)


def snap_xy(Gp, tr, lon, lat, max_dist):
    x, y = tr.transform(np.asarray(lon), np.asarray(lat))
    edges, dist = ox.distance.nearest_edges(Gp, x, y, return_dist=True)
    seg = np.array([f"{min(u, v)}-{max(u, v)}" for u, v, _k in edges], dtype=object)
    dist = np.asarray(dist)
    return np.where(dist <= max_dist, seg, None), dist


# ----------------------------------------------------------------------------- segment table
def first(v):
    if isinstance(v, list):
        return v[0] if v else None
    return v


def segment_table(Gp, seg_ids: set) -> gpd.GeoDataFrame:
    e = ox.graph_to_gdfs(Gp, nodes=False).reset_index()
    e["segment"] = [f"{min(u, v)}-{max(u, v)}" for u, v in zip(e["u"], e["v"])]
    e = e[e["segment"].isin(seg_ids)].drop_duplicates("segment")
    cols = [c for c in ["highway", "name", "maxspeed", "lanes", "oneway", "bridge", "tunnel"] if c in e.columns]
    out = e[["segment", "length", "geometry"] + cols].copy()
    for c in cols:
        out[c] = out[c].map(first)
    out["geometry"] = out.geometry.interpolate(0.5, normalized=True)  # midpoint
    mid = out.to_crs(4326).geometry
    out["mid_lon"], out["mid_lat"] = mid.x.round(6), mid.y.round(6)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=Gp.graph["crs"])


def add_aadt(seg: gpd.GeoDataFrame, hpms_file: Path, max_dist: float = 25.0) -> gpd.GeoDataFrame:
    if not hpms_file.exists():
        log(f"  no AADT file ({hpms_file.name}), skipped")
        seg["aadt"] = np.nan
        return seg
    h = gpd.read_file(hpms_file)
    keep = [c for c in ["aadt", "speed_limit", "f_system", "through_lanes", "facility_type"] if c in h.columns]
    h = h[keep + ["geometry"]].to_crs(seg.crs)
    j = gpd.sjoin_nearest(seg[["segment", "geometry"]], h, how="left", max_distance=max_dist, distance_col="aadt_dist_m")
    j = j.sort_values("aadt_dist_m").drop_duplicates("segment")
    seg = seg.merge(j[["segment", "aadt_dist_m"] + keep].rename(columns={"speed_limit": "hpms_speed_limit"}),
                    on="segment", how="left")
    return seg


# ----------------------------------------------------------------------------- crashes
LAT_NAMES = ["dec_lat", "latitude", "lat", "crash_lat", "point_y"]
LON_NAMES = ["dec_long", "dec_lon", "longitud", "longitude", "lon", "lng", "crash_long", "point_x"]


def crash_points(files: list[Path]) -> pd.DataFrame:
    """Read crash CSVs, find their coordinate columns, drop duplicate crashes (CRN)."""
    frames = []
    for f in files:
        if not f.exists():
            continue
        d = pd.read_csv(f, low_memory=False, encoding="latin-1")
        low = {c.lower(): c for c in d.columns}
        lat = next((low[n] for n in LAT_NAMES if n in low), None)
        lon = next((low[n] for n in LON_NAMES if n in low), None)
        if lat and lon:
            la, lo = pd.to_numeric(d[lat], errors="coerce"), pd.to_numeric(d[lon], errors="coerce")
        elif "x" in low and "y" in low:  # web mercator (EPSG:3857)
            x, y = pd.to_numeric(d[low["x"]], errors="coerce"), pd.to_numeric(d[low["y"]], errors="coerce")
            lo, la = Transformer.from_crs(3857, 4326, always_xy=True).transform(x.to_numpy(), y.to_numpy())
            la, lo = pd.Series(la, index=d.index), pd.Series(lo, index=d.index)
        else:
            log(f"  {f.name}: no coordinate columns found; columns are: {list(d.columns)[:40]}")
            continue
        crn = low.get("crn")
        yr = next((low[n] for n in ["crash_year", "year"] if n in low), None)
        frames.append(pd.DataFrame({
            "crn": d[crn].astype(str) if crn else f.stem + "_" + d.index.astype(str),
            "year": pd.to_numeric(d[yr], errors="coerce") if yr else np.nan,
            "lat": la, "lon": lo}))
        log(f"  {f.name}: {len(d):,} crashes, coordinates from {lat or 'x/y'} / {lon or ''}")
    if not frames:
        return pd.DataFrame(columns=["crn", "year", "lat", "lon"])
    c = pd.concat(frames, ignore_index=True).dropna(subset=["lat", "lon"])
    c = c[(c["lat"].abs() > 1) & (c["lon"].abs() > 1)]
    return c.drop_duplicates("crn")


def count_crashes(Gp, tr, c: pd.DataFrame, label: str, max_dist: float = 20.0) -> pd.Series:
    if c.empty:
        return pd.Series(dtype="int64", name=label)
    seg, _ = snap_xy(Gp, tr, c["lon"], c["lat"], max_dist)
    s = pd.Series(seg).dropna()
    log(f"  {label}: {len(c):,} crashes, {len(s) / len(c):.1%} within {max_dist:.0f} m of a road in the network")
    return s.value_counts().rename(label)


def in_box_cols(seg: pd.DataFrame, box) -> pd.Series:
    return seg["mid_lon"].between(box[0], box[2]) & seg["mid_lat"].between(box[1], box[3])


def in_city(seg: pd.DataFrame, place: str) -> pd.Series:
    try:
        poly = ox.geocode_to_gdf(place).geometry.iloc[0]
    except Exception as e:  # noqa: BLE001
        log(f"  could not get the boundary of {place} ({type(e).__name__}); in_phl_city left empty")
        return pd.Series(np.nan, index=seg.index)
    from shapely import contains_xy
    return pd.Series(contains_xy(poly, seg["mid_lon"].to_numpy(), seg["mid_lat"].to_numpy()), index=seg.index)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--max-dist", type=float, default=30.0)
    args = ap.parse_args()

    root = Path(args.root)
    ct = root / "raw" / "citytrek14k"
    traj = ct / "trajectories_to_publish.csv" / "trajectories_to_publish.csv"
    if not traj.exists():
        traj = ct / "trajectories_to_publish.csv"
    summ = pd.read_csv(ct / "summary_to_publish.csv", dtype={"trip_id": "string", "driver_id": "string"})
    trip_city = summ.set_index("trip_id")["city"].map(city_key)
    trip_driver = summ.set_index("trip_id")["driver_id"]
    out = root / "results" / "phase1"
    out.mkdir(parents=True, exist_ok=True)
    report = []

    for city in args.cities:
        t0 = time.time()
        log(f"=== {city} ===")
        d = add_events(load_city(traj, trip_city, city))
        ev = list(THRESH)
        hours = d["t"].groupby(d["trip_id"]).agg(lambda s: s.max() - s.min()).sum() / 3600
        log(f"{len(d):,} rows, {d['trip_id'].nunique():,} trips, {hours:,.0f} h; "
            + ", ".join(f"{k}={int(d[k].sum()):,}" for k in ev))

        gml = root / "raw" / "osm" / f"{city}_drive_trips.graphml"
        if not gml.exists():
            gml = root / "raw" / "osm" / f"{city}_drive.graphml"
        Gp, tr = project_graph(gml)

        m = (d["velocity_kmh"] >= MOVING_KMH) | (d[ev].sum(axis=1) > 0)
        p = d.loc[m].copy()
        log(f"snapping {len(p):,} points")
        p["segment"], p["dist_m"] = snap_xy(Gp, tr, p["longitude"], p["latitude"], args.max_dist)
        snapped = p["segment"].notna().mean()
        p = p[p["segment"].notna()]
        p["driver_id"] = p["trip_id"].map(trip_driver)
        p["moving"] = (p["velocity_kmh"] >= MOVING_KMH).astype("int8")
        p["metres"] = p["velocity_kmh"].astype("float64") / 3.6 * p["moving"]

        g = p.groupby(["driver_id", "segment"], sort=False)
        panel = g.agg(trips=("trip_id", "nunique"), seconds=("moving", "sum"), metres=("metres", "sum"),
                      speed_kmh=("velocity_kmh", "mean"), **{k: (k, "sum") for k in ev}).reset_index()
        panel["metres"] = panel["metres"].round(1)
        panel["speed_kmh"] = panel["speed_kmh"].round(1)

        log("segment table")
        seg = segment_table(Gp, set(panel["segment"]))
        seg = add_aadt(seg, root / "raw" / "traffic_aadt" / f"hpms2018_{city}.geojson")
        per = panel.groupby("segment").agg(drivers=("driver_id", "nunique"), trips=("trips", "sum"),
                                           seconds=("seconds", "sum"), metres=("metres", "sum"),
                                           **{k: (k, "sum") for k in ev}).reset_index()
        seg = seg.merge(per, on="segment", how="left")

        log("crashes")
        cr = root / "raw" / "crashes"
        crash_cols = []
        if city == "philadelphia":
            c = crash_points(sorted((cr / "philadelphia").glob("*.csv")))
            seg = seg.merge(count_crashes(Gp, tr, c, "crashes_all"), left_on="segment", right_index=True, how="left")
            crash_cols.append("crashes_all")
        f = cr / "fars" / f"fars_{city}_2017_2019.csv"
        c = crash_points([f])
        seg = seg.merge(count_crashes(Gp, tr, c, "crashes_fatal"), left_on="segment", right_index=True, how="left")
        crash_cols.append("crashes_fatal")
        seg[crash_cols] = seg[crash_cols].fillna(0).astype("int64")
        # where each crash source has coverage: outside it a zero means "no data", not "no crash"
        seg["in_fars_box"] = in_box_cols(seg, study_box(root, city)).astype("int8")
        if city == "philadelphia":
            seg["in_phl_city"] = in_city(seg, "Philadelphia County, Pennsylvania, USA").astype("int8")

        panel.to_csv(out / f"{city}_panel.csv.gz", index=False)
        pd.DataFrame(seg.drop(columns="geometry")).to_csv(out / f"{city}_segments.csv.gz", index=False)

        km = panel["metres"].sum() / 1000
        lines = [
            f"{city.upper()}: {panel['driver_id'].nunique()} drivers, {len(seg):,} segments, "
            f"{len(panel):,} driver-segment rows",
            f"  {hours:,.0f} h of trips, {km:,.0f} km on matched roads, {snapped:.1%} of points matched (<= {args.max_dist:.0f} m)",
            "  events per 100 km: " + ", ".join(f"{k} {panel[k].sum() / km * 100:.2f}" for k in ev),
            f"  segments with AADT: {seg['aadt'].notna().mean():.1%}  (median AADT {seg['aadt'].median():,.0f})",
            "  driven segments with >= 1 crash: " + ", ".join(f"{k} {(seg[k] > 0).sum():,}" for k in crash_cols),
            f"  segments inside crash coverage: FARS box {seg['in_fars_box'].mean():.1%}"
            + (f", Philadelphia city {seg['in_phl_city'].mean():.1%}" if "in_phl_city" in seg else ""),
            f"  done in {(time.time() - t0) / 60:.1f} min",
        ]
        for ln in lines:
            print(ln, flush=True)
        report += lines + [""]
        del d, p, Gp

    (out / "phase1_report.txt").write_text("\n".join(report), encoding="utf-8")
    log(f"done. outputs in {out}")


if __name__ == "__main__":
    main()
