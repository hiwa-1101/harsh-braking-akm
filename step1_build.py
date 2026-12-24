"""
Step 1 - lock the crash test data, three event definitions, trip x segment panel with local time.

Per city:
  1. loads the 1 Hz trajectories, converts UTC -> local time (DST-aware), flags GPS glitches
  2. three harsh-braking definitions (features/events.py): A 1-s drop, B 2-s window, C smoothed
  3. snaps moving and event points to the trip-area network (<= 30 m)
  4. writes a trip x segment panel with local hour, weekday, peak and night flags
  5. crashes: development years -> results/step1/<city>_segment_crashes_dev.csv
              test years 2020-2022 -> results/step1/locked_test/ (counts only, sha256 in lock.json)

Usage (from D:\\hiwa\\IOT02):
    python step1_build.py
    python step1_build.py --cities memphis

Outputs in results\\step1\\ :  <city>_trip_segment.csv.gz, <city>_segment_crashes_dev.csv,
                                locked_test\\*, step1_report.txt
Phase 0-2a outputs are not touched.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data.trajectories import load_summary, load_city
from data.network import load_projected, snap
from data.crashes import crash_points, write_locked, DEV_YEARS, TEST_YEARS
from features.events import add_events, EVENTS

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
MOVING = 5.0
SEED = 2026


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def crash_counts(Gp, tr, c: pd.DataFrame, segs: set, label: str, max_dist: float = 20.0) -> tuple[pd.Series, str]:
    if c.empty:
        return pd.Series(dtype="int64", name=label), f"{label}: no crashes"
    s, _ = snap(Gp, tr, c["lon"], c["lat"], max_dist)
    s = pd.Series(s).dropna()
    s = s[s.isin(segs)]
    msg = f"{label}: {len(c):,} crashes, {len(s):,} on driven segments"
    return s.value_counts().rename(label), msg


def run_city(root: Path, city: str, summ: pd.DataFrame, max_dist: float) -> list[str]:
    t0 = time.time()
    trips = set(summ.loc[summ["city_key"] == city, "trip_id"])
    driver = summ.set_index("trip_id")["driver_id"]
    log(f"=== {city}: loading {len(trips):,} trips")
    d = load_city(root, trips, city)
    d, info = add_events(d)
    log(f"{len(d):,} rows; missing speed {info['missing_speed']:,}; glitch seconds {info['glitch_seconds']:,}; C threshold {info['threshold_C']:.2f} m/s2; "
        + ", ".join(f"{k}={int(d[k].sum()):,}" for k in EVENTS))

    Gp, tr = load_projected(root, city)
    m = (d["velocity_kmh"] >= MOVING) | (d[EVENTS].sum(axis=1) > 0)
    p = d.loc[m].copy()
    log(f"snapping {len(p):,} points")
    p["segment"], _ = snap(Gp, tr, p["longitude"], p["latitude"], max_dist)
    matched = p["segment"].notna().mean()
    p = p[p["segment"].notna()]
    p["moving"] = (p["velocity_kmh"] >= MOVING).astype("int8")
    p["metres"] = p["velocity_kmh"].astype("float64") / 3.6 * p["moving"]

    g = p.groupby(["trip_id", "segment"], sort=False)
    panel = g.agg(hour_local=("hour_local", "first"), weekday=("weekday", "first"), seconds=("moving", "sum"),
                  metres=("metres", "sum"), speed_kmh=("velocity_kmh", "mean"), glitch=("glitch", "sum"),
                  **{k: (k, "sum") for k in EVENTS}).reset_index()
    panel["driver_id"] = panel["trip_id"].map(driver)
    h, wd = panel["hour_local"], panel["weekday"]
    panel["peak"] = ((wd < 5) & (((h >= 7) & (h < 10)) | ((h >= 16) & (h < 19)))).astype("int8")
    panel["night"] = ((h >= 22) | (h < 5)).astype("int8")
    panel["metres"] = panel["metres"].round(1)
    panel["speed_kmh"] = panel["speed_kmh"].round(1)
    cols = ["driver_id", "trip_id", "segment", "hour_local", "weekday", "peak", "night", "seconds", "metres",
            "speed_kmh", "glitch"] + EVENTS
    out = root / "results" / "step1"
    out.mkdir(parents=True, exist_ok=True)
    panel[cols].to_csv(out / f"{city}_trip_segment.csv.gz", index=False)

    # comparison of definitions
    km = panel["metres"].sum() / 1000
    rate = {k: panel[k].sum() / km * 100 for k in EVENTS}
    drv = panel.groupby("driver_id")[["metres"] + EVENTS].sum()
    drv_rate = drv[EVENTS].div(drv["metres"] / 1000, axis=0)
    seg = panel.groupby("segment")[["metres"] + EVENTS].sum()
    seg = seg[seg["metres"] >= 1000]
    seg_rate = seg[EVENTS].div(seg["metres"] / 1000, axis=0)
    rho = lambda df, a, b: spearmanr(df[a], df[b]).statistic  # noqa: E731
    peak_km = panel.loc[panel["peak"] == 1, "metres"].sum() / 1000 / km
    night_km = panel.loc[panel["night"] == 1, "metres"].sum() / 1000 / km

    # crashes
    segs = set(panel["segment"])
    cr = root / "raw" / "crashes"
    dev = pd.DataFrame(index=pd.Index(sorted(segs), name="segment"))
    msgs = []
    if city == "philadelphia":
        c = crash_points(sorted((cr / "philadelphia").glob("*.csv")))
        cd = c[c["year"].between(*DEV_YEARS)]
        ct = c[c["year"].between(*TEST_YEARS)]
        s_dev, msg = crash_counts(Gp, tr, cd, segs, "crashes_dev_all")
        dev = dev.join(s_dev)
        msgs.append(msg)
        s_test, msg = crash_counts(Gp, tr, ct, segs, "crashes_test_all")
        write_locked(s_test.rename_axis("segment").reset_index(), root, f"{city}_crashes_test_all.csv",
                     f"PHL crashes {TEST_YEARS[0]}-{TEST_YEARS[1]} per driven segment, <= 20 m")
        msgs.append(msg + "  [locked]")
    fdev = cr / "fars" / f"fars_{city}_2017_2019.csv"
    s_fd, msg = crash_counts(Gp, tr, crash_points([fdev]), segs, "fars_dev")
    dev = dev.join(s_fd)
    msgs.append(msg)
    ftest = cr / "fars_test" / f"fars_{city}_2020_2022.csv"
    if ftest.exists():
        s_ft, msg = crash_counts(Gp, tr, crash_points([ftest]), segs, "fars_test")
        write_locked(s_ft.rename_axis("segment").reset_index(), root, f"{city}_fars_test.csv",
                     "FARS 2020-2022 per driven segment, <= 20 m")
        msgs.append(msg + "  [locked]")
    else:
        msgs.append("fars_test: file not found (run: python download_datasets.py --only fars_test)")
    dev = dev.fillna(0).astype("int64").reset_index()
    dev.to_csv(out / f"{city}_segment_crashes_dev.csv", index=False)

    return [
        f"{city.upper()}: {panel['driver_id'].nunique()} drivers, {panel['trip_id'].nunique():,} trips, "
        f"{len(panel):,} trip-segment rows, {km:,.0f} km, {matched:.1%} of points matched",
        f"  GPS glitch seconds (|a| >= 7 m/s2): {info['glitch_seconds']:,}; rows without speed: {info['missing_speed']:,}",
        "  braking per 100 km: " + ", ".join(f"{k} {rate[k]:.2f}" for k in EVENTS)
        + f"   (C threshold {info['threshold_C']:.2f} m/s2)",
        f"  driver rates, Spearman: A-B {rho(drv_rate, 'brake_A', 'brake_B'):.2f}, A-C {rho(drv_rate, 'brake_A', 'brake_C'):.2f}, "
        f"B-C {rho(drv_rate, 'brake_B', 'brake_C'):.2f}",
        f"  segment rates (segments >= 1 km driven, n={len(seg):,}), Spearman: A-B {rho(seg_rate, 'brake_A', 'brake_B'):.2f}, "
        f"A-C {rho(seg_rate, 'brake_A', 'brake_C'):.2f}",
        f"  exposure: peak hours {peak_km:.1%} of km, night {night_km:.1%}",
        "  crashes: " + " | ".join(msgs),
        f"  done in {(time.time() - t0) / 60:.1f} min",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--max-dist", type=float, default=30.0)
    args = ap.parse_args()
    np.random.seed(SEED)
    root = Path(args.root)
    summ = load_summary(root)
    rep = []
    for city in args.cities:
        lines = run_city(root, city, summ, args.max_dist)
        print("\n".join(lines), flush=True)
        rep += lines + [""]
    f = root / "results" / "step1" / "step1_report.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
