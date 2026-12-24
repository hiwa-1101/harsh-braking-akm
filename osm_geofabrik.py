"""
Build the drive network where CityTrek-14K drivers drove, from Geofabrik state extracts.

Much faster and steadier than the public Overpass server: each state is one .osm.pbf
file (100-400 MB), read locally with pyosmium. Only drivable roads that touch a tile
the drivers used are kept (same tiles as osm_from_trips.py: 0.02 deg, >= 20 points).

Output: raw\\osm\\<city>_drive_trips.graphml  (phase0_overlap.py picks it up automatically)

Install once:   python -m pip install --default-timeout=300 -i https://pypi.org/simple osmium
Usage (from D:\\hiwa\\IOT02):
    python osm_geofabrik.py --cities philadelphia
    python osm_geofabrik.py --cities atlanta
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import networkx as nx
    import osmnx as ox
    import requests
    import osmium
except ImportError as e:
    sys.exit(f"Missing package ({e}). Run: python -m pip install osmium osmnx pandas requests")

from phase0_overlap import city_key, load_points, log  # same folder

ROOT = Path(r"D:\hiwa\IOT02")
GEOFABRIK = "https://download.geofabrik.de/north-america/us/{state}-latest.osm.pbf"
# states touched by each city's driven area (from study_areas.csv)
STATES = {
    "philadelphia": ["pennsylvania", "new-jersey", "delaware", "maryland"],
    "atlanta": ["georgia"],
    "memphis": ["tennessee", "mississippi", "arkansas"],
}

# OSMnx "drive" filter, written out
EXCLUDED_HIGHWAY = {
    "abandoned", "bridleway", "bus_guideway", "construction", "corridor", "cycleway", "elevator",
    "escalator", "footway", "no", "path", "pedestrian", "planned", "platform", "proposed",
    "raceway", "razed", "rest_area", "services", "steps", "track", "busway", "via_ferrata", "emergency_bay",
}
EXCLUDED_SERVICE = {"alley", "driveway", "emergency_access", "parking", "parking_aisle", "private"}
KEEP_TAGS = ("highway", "oneway", "maxspeed", "lanes", "name", "ref", "junction", "bridge", "tunnel")


def is_drive(t) -> bool:
    hw = t.get("highway")
    if hw is None or hw in EXCLUDED_HIGHWAY:
        return False
    if t.get("area") == "yes" or t.get("access") == "private":
        return False
    if t.get("motor_vehicle") == "no" or t.get("motorcar") == "no":
        return False
    if t.get("service") in EXCLUDED_SERVICE:
        return False
    return True


def download(url: str, dest: Path, retries: int = 10) -> None:
    for attempt in range(1, retries + 1):
        try:
            have = dest.stat().st_size if dest.exists() else 0
            head = requests.head(url, timeout=60, allow_redirects=True)
            total = int(head.headers.get("Content-Length", 0))
            if total and have == total:
                log(f"already downloaded: {dest.name} ({total / 1e6:,.0f} MB)")
                return
            hdr = {"Range": f"bytes={have}-"} if have and total and have < total else {}
            mode = "ab" if hdr else "wb"
            done = have if hdr else 0
            log(f"downloading {dest.name} ({total / 1e6:,.0f} MB){' resuming' if hdr else ''}")
            with requests.get(url, headers=hdr, stream=True, timeout=120) as r:
                r.raise_for_status()
                if hdr and r.status_code != 206:  # server ignored Range: start over
                    mode, done = "wb", 0
                last = time.time()
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 15:
                            log(f"  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB")
                            last = time.time()
            if not total or dest.stat().st_size == total:
                log(f"saved {dest.name}")
                return
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log(f"attempt {attempt}/{retries} failed: {type(e).__name__}: {str(e)[:150]}")
        time.sleep(20)
    sys.exit(f"could not download {url}; run the same command again (it resumes)")


class WayCollector(osmium.SimpleHandler):
    def __init__(self, tiles: set, tile: float, seen: set):
        super().__init__()
        self.tiles, self.tile, self.seen = tiles, tile, seen
        self.ways = []
        self.n = 0

    def way(self, w):
        self.n += 1
        if self.n % 2_000_000 == 0:
            log(f"  scanned {self.n:,} ways, kept {len(self.ways):,}")
        if w.id in self.seen or not is_drive(w.tags):
            return
        try:
            pts = [(nd.ref, nd.lon, nd.lat) for nd in w.nodes]
        except osmium.InvalidLocationError:
            pts = [(nd.ref, nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()]
        if len(pts) < 2:
            return
        t = self.tile
        if not any((math.floor(x / t), math.floor(y / t)) in self.tiles for _, x, y in pts):
            return
        self.seen.add(w.id)
        self.ways.append((w.id, pts, {k: w.tags.get(k) for k in KEEP_TAGS if k in w.tags}))


def build_graph(ways) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph(crs="epsg:4326")
    for wid, pts, tags in ways:
        oneway = tags.get("oneway") in ("yes", "true", "1", "-1") or tags.get("junction") == "roundabout"
        if tags.get("oneway") == "-1":
            pts = pts[::-1]
        attrs = {k: v for k, v in tags.items() if k != "oneway"}
        for (u, x1, y1), (v, x2, y2) in zip(pts[:-1], pts[1:]):
            if u == v:
                continue
            G.add_node(u, x=x1, y=y1)
            G.add_node(v, x=x2, y=y2)
            L = float(ox.distance.great_circle(y1, x1, y2, x2))
            G.add_edge(u, v, osmid=wid, length=L, oneway=oneway, reversed=False, **attrs)
            if not oneway:
                G.add_edge(v, u, osmid=wid, length=L, oneway=False, reversed=True, **attrs)
    return G


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=["philadelphia", "atlanta"])
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--tile", type=float, default=0.02)
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--keep-pbf", action="store_true", help="keep the state .pbf files after use")
    args = ap.parse_args()

    root = Path(args.root)
    ct = root / "raw" / "citytrek14k"
    traj = ct / "trajectories_to_publish.csv" / "trajectories_to_publish.csv"
    if not traj.exists():
        traj = ct / "trajectories_to_publish.csv"
    summ = pd.read_csv(ct / "summary_to_publish.csv", dtype={"trip_id": "string"})
    pts = load_points(traj, summ.set_index("trip_id")["city"].map(city_key), args.step, min_speed=5.0)

    out = root / "raw" / "osm"
    pbf_dir = out / "pbf"
    pbf_dir.mkdir(parents=True, exist_ok=True)

    for city in args.cities:
        gml = out / f"{city}_drive_trips.graphml"
        if gml.exists():
            log(f"exists, skipped: {gml.name}")
            continue
        p = pts[pts["city"] == city]
        ix = np.floor(p["longitude"].to_numpy() / args.tile).astype(np.int64)
        iy = np.floor(p["latitude"].to_numpy() / args.tile).astype(np.int64)
        cnt = pd.Series(1, index=pd.MultiIndex.from_arrays([ix, iy])).groupby(level=[0, 1]).size()
        tiles = set(cnt[cnt >= args.min_points].index)
        log(f"{city}: {len(tiles)} driven tiles, states: {', '.join(STATES[city])}")

        t0 = time.time()
        seen, ways = set(), []
        for st in STATES[city]:
            pbf = pbf_dir / f"{st}-latest.osm.pbf"
            download(GEOFABRIK.format(state=st), pbf)
            log(f"reading {pbf.name} (a few minutes)")
            h = WayCollector(tiles, args.tile, seen)
            h.apply_file(str(pbf), locations=True, idx="flex_mem")
            log(f"  {st}: {len(h.ways):,} drivable ways in the driven tiles")
            ways += h.ways

        log(f"building graph from {len(ways):,} ways")
        G = build_graph(ways)
        log(f"  unsimplified: {len(G.nodes):,} nodes, {len(G.edges):,} edges; simplifying")
        G = ox.simplify_graph(G)
        ox.save_graphml(G, gml)
        log(f"{city}: {len(G.nodes):,} nodes, {len(G.edges):,} edges, saved in {(time.time() - t0) / 60:.1f} min")

        if not args.keep_pbf:
            for st in STATES[city]:
                if not any(st in STATES[c] for c in args.cities if c != city and not (out / f"{c}_drive_trips.graphml").exists()):
                    (pbf_dir / f"{st}-latest.osm.pbf").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
