"""Trip-area OSM network: load, project, snap points to undirected segments."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import osmnx as ox
from pyproj import Transformer


def load_projected(root: Path, city: str):
    gml = root / "raw" / "osm" / f"{city}_drive_trips.graphml"
    if not gml.exists():
        gml = root / "raw" / "osm" / f"{city}_drive.graphml"
    Gp = ox.project_graph(ox.load_graphml(gml))
    return Gp, Transformer.from_crs("EPSG:4326", Gp.graph["crs"], always_xy=True)


def snap(Gp, tr, lon, lat, max_dist: float):
    x, y = tr.transform(np.asarray(lon), np.asarray(lat))
    edges, dist = ox.distance.nearest_edges(Gp, x, y, return_dist=True)
    seg = np.array([f"{min(u, v)}-{max(u, v)}" for u, v, _k in edges], dtype=object)
    dist = np.asarray(dist)
    return np.where(dist <= max_dist, seg, None), dist
