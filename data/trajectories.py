"""CityTrek-14K trajectories: load one city, sorted, with UTC -> local time."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# CityTrek timestamps are UTC (phase-1 check: trip starts peak 20-22 h and bottom out 6-8 h)
CITY_TZ = {"philadelphia": "America/New_York", "atlanta": "America/New_York", "memphis": "America/Chicago"}


def city_key(name: str) -> str | None:
    n = str(name).strip().lower()
    for k in CITY_TZ:
        if n.startswith(k):
            return k
    return None


def paths(root: Path) -> tuple[Path, Path]:
    ct = root / "raw" / "citytrek14k"
    traj = ct / "trajectories_to_publish.csv" / "trajectories_to_publish.csv"
    if not traj.exists():
        traj = ct / "trajectories_to_publish.csv"
    return traj, ct / "summary_to_publish.csv"


def load_summary(root: Path) -> pd.DataFrame:
    s = pd.read_csv(paths(root)[1], dtype={"trip_id": "string", "driver_id": "string"})
    s["city_key"] = s["city"].map(city_key)
    return s


def load_city(root: Path, trips: set, city: str, chunksize: int = 2_000_000) -> pd.DataFrame:
    """All 1 Hz rows of the given trips, sorted by trip and time, duplicates dropped.
    Adds t (epoch s, UTC), hour_local, weekday (0 = Monday)."""
    usecols = ["trip_id", "timestamp", "velocity_kmh", "latitude", "longitude"]
    dtypes = {"trip_id": "string", "velocity_kmh": "float32", "latitude": "float64", "longitude": "float64"}
    parts = []
    for ch in pd.read_csv(paths(root)[0], usecols=usecols, dtype=dtypes, chunksize=chunksize):
        ch = ch[ch["trip_id"].isin(trips)]
        if len(ch):
            parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    ts = pd.to_datetime(d["timestamp"], errors="coerce").dt.tz_localize("UTC")
    d["t"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    loc = ts.dt.tz_convert(CITY_TZ[city])
    d["hour_local"] = loc.dt.hour.astype("float32")
    d["weekday"] = loc.dt.weekday.astype("float32")
    d = d.drop(columns="timestamp")
    d = d[d["latitude"].notna() & d["t"].notna()]
    d["t"] = d["t"].astype("int64")
    return d.sort_values(["trip_id", "t"]).drop_duplicates(["trip_id", "t"]).reset_index(drop=True)
