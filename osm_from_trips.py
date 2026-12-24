"""
Download the OSM drive network only where CityTrek-14K drivers actually drove.

Phase 0 showed that the trips reach far beyond the county networks (only 10-65% of GPS
points lay within 30 m of a county road). The data's bounding boxes are ~130-160 km wide,
so downloading whole boxes would be very slow. Instead this script:
  1. thins the trajectory file (one point every --step seconds while moving)
  2. marks grid tiles of --tile degrees (~2 km) that hold at least --min-points points
  3. optionally grows the marked area by --grow tiles, merges it into one polygon per city
  4. downloads the drive network inside that polygon with OSMnx

Output: raw\\osm\\<city>_drive_trips.graphml   (phase0_overlap.py uses it automatically)

Usage (from D:\\hiwa\\IOT02):
    python osm_from_trips.py --plan            # only print tiles and area, download nothing
    python osm_from_trips.py --plan --min-points 50   # smaller area, check the coverage
    python osm_from_trips.py                   # all three cities
    python osm_from_trips.py --cities philadelphia
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import osmnx as ox
    from shapely.geometry import box
    from shapely.ops import unary_union
except ImportError as e:
    sys.exit(f"Missing package ({e}). Run: python -m pip install pandas osmnx")

from phase0_overlap import city_key, load_points, log  # same folder

ROOT = Path(r"D:\hiwa\IOT02")


def area_km2(poly) -> float:
    import geopandas as gpd
    return float(gpd.GeoSeries([poly], crs="EPSG:4326").to_crs(gpd.GeoSeries([poly], crs="EPSG:4326")
                                                               .estimate_utm_crs()).area.iloc[0] / 1e6)


def trip_polygon(p: pd.DataFrame, tile: float, min_points: int, grow: int = 0):
    ix = np.floor(p["longitude"].to_numpy() / tile).astype(np.int64)
    iy = np.floor(p["latitude"].to_numpy() / tile).astype(np.int64)
    cells = pd.Series(1, index=pd.MultiIndex.from_arrays([ix, iy])).groupby(level=[0, 1]).size()
    core = cells[cells >= min_points].index
    rng = range(-grow, grow + 1)
    grown = {(i + di, j + dj) for i, j in core for di in rng for dj in rng}
    poly = unary_union([box(i * tile, j * tile, (i + 1) * tile, (j + 1) * tile) for i, j in grown])
    covered = cells[[c in grown for c in cells.index]].sum() / cells.sum()
    return poly, len(core), len(grown), float(covered)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=["philadelphia", "atlanta", "memphis"])
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--tile", type=float, default=0.02, help="tile size in degrees (0.02 ~ 2 km)")
    ap.add_argument("--min-points", type=int, default=20, help="points needed to mark a tile as driven")
    ap.add_argument("--grow", type=int, default=0, help="also take this many neighbour tiles around each driven tile")
    ap.add_argument("--plan", action="store_true", help="print the plan only, download nothing")
    ap.add_argument("--retries", type=int, default=30, help="restart the download this many times after a dropped connection")
    ap.add_argument("--wait", type=int, default=60, help="seconds to wait before each restart")
    args = ap.parse_args()

    root = Path(args.root)
    ct = root / "raw" / "citytrek14k"
    traj = ct / "trajectories_to_publish.csv" / "trajectories_to_publish.csv"
    if not traj.exists():
        traj = ct / "trajectories_to_publish.csv"
    summ = pd.read_csv(ct / "summary_to_publish.csv", dtype={"trip_id": "string"})
    trip_city = summ.set_index("trip_id")["city"].map(city_key)
    pts = load_points(traj, trip_city, args.step, min_speed=5.0)

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(root / "cache" / "osmnx")
    ox.settings.requests_timeout = 600
    out = root / "raw" / "osm"
    out.mkdir(parents=True, exist_ok=True)

    for city in args.cities:
        p = pts[pts["city"] == city]
        poly, n_core, n_tiles, covered = trip_polygon(p, args.tile, args.min_points, args.grow)
        a = area_km2(poly)
        log(f"{city}: {len(p):,} points, {n_core} driven tiles -> {n_tiles} tiles after growing, "
            f"area {a:,.0f} km2, covers {covered:.1%} of points")
        if args.plan:
            continue
        gml = out / f"{city}_drive_trips.graphml"
        if gml.exists():
            log(f"exists, skipped: {gml.name}")
            continue
        t0 = time.time()
        log(f"downloading {city} (this can take 10-40 minutes; progress is cached, a rerun resumes)")
        G = None
        for attempt in range(1, args.retries + 1):
            try:
                G = ox.graph_from_polygon(poly, network_type="drive", simplify=True, truncate_by_edge=True)
                break
            except KeyboardInterrupt:
                raise
            except Exception as e:  # dropped connection, timeout, 429/504 from Overpass
                log(f"attempt {attempt}/{args.retries} failed: {type(e).__name__}: {str(e)[:150]}")
                if attempt == args.retries:
                    sys.exit("giving up; run the same command again later, finished parts are cached")
                log(f"waiting {args.wait} s, then resuming (finished parts come from the cache)")
                time.sleep(args.wait)
        ox.save_graphml(G, gml)
        log(f"{city}: {len(G.nodes):,} nodes, {len(G.edges):,} edges, saved in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
