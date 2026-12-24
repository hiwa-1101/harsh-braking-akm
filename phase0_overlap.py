"""
Phase 0 - feasibility check for the driver x road-segment (AKM) model on CityTrek-14K.

Question: do drivers share enough road segments for driver effects and segment effects
to be separately identified? (AKM needs a connected driver-segment bipartite graph.)

What it does, per city:
  1. reads the 1.1 GB trajectory file in chunks, keeps one GPS point every --step seconds
     while the car is moving (speed > --min-speed km/h)
  2. snaps each point to the nearest OSM road segment (edge) in a projected metric CRS,
     dropping points farther than --max-dist metres from any road
  3. builds the bipartite graph driver -- segment and reports its connectivity

Usage (from D:\\hiwa\\IOT02):
    python phase0_overlap.py
    python phase0_overlap.py --step 2          # denser sampling, slower

Outputs in D:\\hiwa\\IOT02\\results\\phase0\\ :
    phase0_report.txt / phase0_summary.csv     the numbers and the GO / CAUTION / NO-GO verdict
    <city>_driver_segment.csv.gz               driver, segment, number of points (input for later phases)
    <city>_segment_stats.csv.gz                per segment: distinct drivers, trips, points
    study_areas.csv                            data-driven bounding boxes (1st-99th percentile)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import networkx as nx
    import osmnx as ox
    from pyproj import Transformer
except ImportError as e:
    sys.exit(f"Missing package ({e}). Run: python -m pip install pandas osmnx")

ROOT = Path(r"D:\hiwa\IOT02")
CITY_FILES = {  # summary 'city' value starts with -> graphml name
    "philadelphia": "philadelphia_drive.graphml",
    "atlanta": "atlanta_drive.graphml",
    "memphis": "memphis_drive.graphml",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def city_key(name: str) -> str | None:
    n = str(name).strip().lower()
    for k in CITY_FILES:
        if n.startswith(k):
            return k
    return None


def load_points(traj_csv: Path, trip_city: pd.Series, step: int, min_speed: float,
                chunksize: int = 2_000_000) -> pd.DataFrame:
    """Read the big trajectory file in chunks and keep a thinned sample of moving points."""
    keep = []
    usecols = ["trip_id", "timestamp", "velocity_kmh", "latitude", "longitude"]
    dtypes = {"trip_id": "string", "velocity_kmh": "float32",
              "latitude": "float64", "longitude": "float64"}
    n_read = 0
    for i, ch in enumerate(pd.read_csv(traj_csv, usecols=usecols, dtype=dtypes, chunksize=chunksize)):
        n_read += len(ch)
        ts = pd.to_datetime(ch["timestamp"], errors="coerce")
        sec = (ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second)
        m = (sec % step == 0) & (ch["velocity_kmh"] > min_speed) & ch["latitude"].notna()
        ch = ch.loc[m, ["trip_id", "latitude", "longitude"]]
        ch["city"] = ch["trip_id"].map(trip_city)
        keep.append(ch.dropna(subset=["city"]))
        log(f"chunk {i + 1}: read {n_read:,} rows, kept {sum(len(k) for k in keep):,} points")
    return pd.concat(keep, ignore_index=True)


def snap(points: pd.DataFrame, graphml: Path, max_dist: float) -> pd.DataFrame:
    log(f"loading {graphml.name}")
    G = ox.load_graphml(graphml)
    Gp = ox.project_graph(G)  # UTM zone chosen by osmnx -> distances in metres
    tr = Transformer.from_crs("EPSG:4326", Gp.graph["crs"], always_xy=True)
    x, y = tr.transform(points["longitude"].to_numpy(), points["latitude"].to_numpy())
    log(f"snapping {len(points):,} points to {len(Gp.edges):,} road segments")
    t0 = time.time()
    edges, dist = ox.distance.nearest_edges(Gp, x, y, return_dist=True)
    log(f"snapped in {time.time() - t0:.0f}s")
    out = points.copy()
    out["dist_m"] = np.asarray(dist)
    # undirected segment id: the same street walked in either direction is one segment
    out["segment"] = [f"{min(u, v)}-{max(u, v)}" for u, v, _k in edges]
    return out[out["dist_m"] <= max_dist]


def connectivity(ds: pd.DataFrame) -> dict:
    """ds: one row per (driver_id, segment). Returns identification diagnostics."""
    B = nx.Graph()
    B.add_edges_from(zip("D:" + ds["driver_id"].astype(str), "S:" + ds["segment"].astype(str)))
    comps = sorted(nx.connected_components(B), key=len, reverse=True)
    big = comps[0] if comps else set()
    n_drv = ds["driver_id"].nunique()
    n_seg = ds["segment"].nunique()
    drv_in_big = sum(1 for n in big if n.startswith("D:"))
    seg_in_big = sum(1 for n in big if n.startswith("S:"))
    per_seg = ds.groupby("segment")["driver_id"].nunique()
    per_drv = ds.groupby("driver_id")["segment"].nunique()
    shared = per_seg[per_seg >= 2].index
    drv_shared = ds[ds["segment"].isin(shared)].groupby("driver_id")["segment"].nunique()
    return {
        "drivers": n_drv,
        "segments_driven": n_seg,
        "components": len(comps),
        "largest_comp_driver_share": drv_in_big / n_drv if n_drv else 0.0,
        "largest_comp_segment_share": seg_in_big / n_seg if n_seg else 0.0,
        "segments_with_2plus_drivers_pct": float((per_seg >= 2).mean() * 100),
        "segments_with_5plus_drivers_pct": float((per_seg >= 5).mean() * 100),
        "median_drivers_per_segment": float(per_seg.median()),
        "median_segments_per_driver": float(per_drv.median()),
        "median_shared_segments_per_driver": float(drv_shared.reindex(per_drv.index).fillna(0).median()),
    }


def verdict(c: dict) -> str:
    if c["largest_comp_driver_share"] >= 0.9 and c["segments_with_5plus_drivers_pct"] >= 10:
        return "GO"
    if c["largest_comp_driver_share"] >= 0.5:
        return "CAUTION"
    return "NO-GO"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--step", type=int, default=5, help="keep one point every N seconds (default 5)")
    ap.add_argument("--min-speed", type=float, default=5.0, help="drop points below this speed, km/h")
    ap.add_argument("--max-dist", type=float, default=30.0, help="max metres from a road to keep a point")
    args = ap.parse_args()

    root = Path(args.root)
    ct = root / "raw" / "citytrek14k"
    traj = ct / "trajectories_to_publish.csv" / "trajectories_to_publish.csv"
    if not traj.exists():
        traj = ct / "trajectories_to_publish.csv"
    summ = pd.read_csv(ct / "summary_to_publish.csv", dtype={"trip_id": "string", "driver_id": "string"})
    summ["ckey"] = summ["city"].map(city_key)
    log(f"summary: {len(summ):,} trips, {summ['driver_id'].nunique()} drivers; "
        + ", ".join(f"{k}={v}" for k, v in summ["ckey"].value_counts().items()))
    trip_city = summ.set_index("trip_id")["ckey"]
    trip_driver = summ.set_index("trip_id")["driver_id"]

    out = root / "results" / "phase0"
    out.mkdir(parents=True, exist_ok=True)
    pts = load_points(traj, trip_city, args.step, args.min_speed)

    boxes, rows, lines = [], [], []
    for city, gml in CITY_FILES.items():
        p = pts[pts["city"] == city]
        if p.empty:
            log(f"{city}: no points, skipped")
            continue
        q = p[["longitude", "latitude"]].quantile([0.01, 0.99])
        boxes.append({"city": city, "lon_min": q.iloc[0, 0], "lat_min": q.iloc[0, 1],
                      "lon_max": q.iloc[1, 0], "lat_max": q.iloc[1, 1]})
        trips_gml = root / "raw" / "osm" / gml.replace("_drive.graphml", "_drive_trips.graphml")
        s = snap(p, trips_gml if trips_gml.exists() else root / "raw" / "osm" / gml, args.max_dist)
        kept = len(s) / len(p)
        s["driver_id"] = s["trip_id"].map(trip_driver)
        ds = s.groupby(["driver_id", "segment"]).size().rename("points").reset_index()
        ds.to_csv(out / f"{city}_driver_segment.csv.gz", index=False)
        seg = s.groupby("segment").agg(drivers=("driver_id", "nunique"), trips=("trip_id", "nunique"),
                                        points=("trip_id", "size"))
        seg.to_csv(out / f"{city}_segment_stats.csv.gz")
        c = connectivity(ds)
        c.update({"city": city, "points_snapped_pct": kept * 100, "verdict": verdict(c)})
        rows.append(c)
        lines.append(
            f"{city.upper()}: {c['drivers']} drivers, {c['segments_driven']:,} segments driven, "
            f"{c['points_snapped_pct']:.1f}% of points within {args.max_dist:.0f} m of a road\n"
            f"  largest connected component: {c['largest_comp_driver_share']:.1%} of drivers, "
            f"{c['largest_comp_segment_share']:.1%} of segments ({c['components']} components)\n"
            f"  segments driven by >=2 drivers: {c['segments_with_2plus_drivers_pct']:.1f}%   "
            f">=5 drivers: {c['segments_with_5plus_drivers_pct']:.1f}%\n"
            f"  median drivers per segment: {c['median_drivers_per_segment']:.0f}   "
            f"median segments per driver: {c['median_segments_per_driver']:.0f}   "
            f"median shared segments per driver: {c['median_shared_segments_per_driver']:.0f}\n"
            f"  VERDICT: {c['verdict']}\n")
        log(lines[-1])

    pd.DataFrame(boxes).to_csv(out / "study_areas.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "phase0_summary.csv", index=False)
    rule = ("Rule: GO = largest component holds >=90% of drivers and >=10% of segments have >=5 drivers; "
            "CAUTION = >=50% of drivers connected; NO-GO = otherwise.\n")
    (out / "phase0_report.txt").write_text(
        f"Phase 0 overlap check  (step={args.step}s, min_speed={args.min_speed} km/h, "
        f"max_dist={args.max_dist} m)\n\n" + "\n".join(lines) + "\n" + rule, encoding="utf-8")
    log(f"done. report: {out / 'phase0_report.txt'}")


if __name__ == "__main__":
    main()
