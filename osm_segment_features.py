"""
Phase 2c, part 1 - richer road features for the prior on the road effect (development data only).

Braking happens mostly where traffic is controlled or streets meet, so the prior gets:
  n_signals, n_stop, n_give_way, n_crossing, n_rail     traffic controls within 20 m of the segment
  deg_u, deg_v, deg_max                               number of streets meeting at each end
  sinuosity                                           path length / straight-line length (curves)
  maxspeed_kmh, lanes_n                               parsed OSM tags
Traffic-control nodes come from the Geofabrik state extracts (downloaded again; ~1.3 GB, a few minutes;
deleted afterwards unless --keep-pbf). Segment geometry comes from raw\\osm\\<city>_drive_trips.graphml.

Usage (from D:\\hiwa\\IOT02):   python osm_segment_features.py            (all three cities)
Output: results\\phase2c\\<city>_segment_features.csv
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import osmium
from shapely.geometry import Point

from osm_geofabrik import GEOFABRIK, STATES, download  # same folder (phase-0 tools)

ROOT = Path(r"D:\hiwa\IOT02")
CONTROL = {"traffic_signals": "n_signals", "stop": "n_stop", "give_way": "n_give_way", "crossing": "n_crossing"}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class Controls(osmium.SimpleHandler):
    def __init__(self, box):
        super().__init__()
        self.box, self.rows = box, []

    def node(self, n):
        t = n.tags
        hw, rw = t.get("highway"), t.get("railway")
        kind = CONTROL.get(hw) if hw else None
        if kind is None and rw == "level_crossing":
            kind = "n_rail"
        if kind is None or not n.location.valid():
            return
        x, y = n.location.lon, n.location.lat
        b = self.box
        if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
            self.rows.append((kind, x, y))


def num(v, pat=r"[\d.]+"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, list):
        v = v[0]
    m = re.search(pat, str(v))
    if not m:
        return np.nan
    x = float(m.group())
    return x * 1.609 if "mph" in str(v) else x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=["philadelphia", "atlanta", "memphis"])
    ap.add_argument("--keep-pbf", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    areas = pd.read_csv(root / "results" / "phase0" / "study_areas.csv").set_index("city")
    out = root / "results" / "phase2c"
    out.mkdir(parents=True, exist_ok=True)
    pbf_dir = root / "raw" / "osm" / "pbf"
    pbf_dir.mkdir(parents=True, exist_ok=True)

    for city in args.cities:
        t0 = time.time()
        b = areas.loc[city]
        box = (b.lon_min - 0.05, b.lat_min - 0.05, b.lon_max + 0.05, b.lat_max + 0.05)
        rows = []
        for st in STATES[city]:
            pbf = pbf_dir / f"{st}-latest.osm.pbf"
            download(GEOFABRIK.format(state=st), pbf)
            h = Controls(box)
            h.apply_file(str(pbf))
            rows += h.rows
            log(f"{city}/{st}: {len(h.rows):,} traffic-control nodes in the study box")
        ctl = pd.DataFrame(rows, columns=["kind", "lon", "lat"])

        driven = set(pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz",
                                 usecols=["segment"], dtype={"segment": "string"})["segment"])
        log(f"{city}: loading network")
        G = ox.load_graphml(root / "raw" / "osm" / f"{city}_drive_trips.graphml")
        Gp = ox.project_graph(G)
        e = ox.graph_to_gdfs(Gp, nodes=False).reset_index()
        e["segment"] = [f"{min(u, v)}-{max(u, v)}" for u, v in zip(e["u"], e["v"])]
        # street count at each node: distinct neighbours over the whole network
        und = pd.DataFrame({"a": np.r_[e["u"], e["v"]], "b": np.r_[e["v"], e["u"]]}).drop_duplicates()
        deg = und.groupby("a").size()
        e = e[e["segment"].isin(driven)].drop_duplicates("segment").copy()
        e["deg_u"] = e["u"].map(deg).fillna(1).astype(int)
        e["deg_v"] = e["v"].map(deg).fillna(1).astype(int)
        e["deg_max"] = e[["deg_u", "deg_v"]].max(axis=1)
        start = e.geometry.apply(lambda g: Point(g.coords[0]))
        end = e.geometry.apply(lambda g: Point(g.coords[-1]))
        straight = gpd.GeoSeries(start, crs=e.crs).distance(gpd.GeoSeries(end, crs=e.crs))
        e["sinuosity"] = (e.geometry.length / straight.clip(lower=1.0)).clip(upper=5.0)
        e["maxspeed_kmh"] = e["maxspeed"].map(num) if "maxspeed" in e else np.nan
        e["lanes_n"] = e["lanes"].map(lambda v: num(v, r"\d+")) if "lanes" in e else np.nan

        feats = e[["segment", "deg_u", "deg_v", "deg_max", "sinuosity", "maxspeed_kmh", "lanes_n"]].copy()
        if len(ctl):
            pts = gpd.GeoDataFrame(ctl, geometry=gpd.points_from_xy(ctl.lon, ctl.lat), crs=4326).to_crs(e.crs)
            pts["geometry"] = pts.buffer(20.0)
            j = gpd.sjoin(e[["segment", "geometry"]], pts[["kind", "geometry"]], predicate="intersects", how="inner")
            cnt = j.groupby(["segment", "kind"]).size().unstack(fill_value=0)
            feats = feats.merge(cnt, left_on="segment", right_index=True, how="left")
        for c in list(CONTROL.values()) + ["n_rail"]:
            feats[c] = feats[c].fillna(0).astype(int) if c in feats else 0
        feats.to_csv(out / f"{city}_segment_features.csv", index=False)
        log(f"{city}: {len(feats):,} segments; with signal {(feats.n_signals > 0).mean():.1%}, stop {(feats.n_stop > 0).mean():.1%}, "
            f"crossing {(feats.n_crossing > 0).mean():.1%}; median street count {feats.deg_max.median():.0f}; "
            f"maxspeed known {feats.maxspeed_kmh.notna().mean():.0%}; {(time.time() - t0) / 60:.1f} min")
        if not args.keep_pbf:
            for st in STATES[city]:
                if not any(st in STATES[c] for c in args.cities if c != city):
                    (pbf_dir / f"{st}-latest.osm.pbf").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
