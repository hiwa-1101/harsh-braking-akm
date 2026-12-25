"""
Command 202 - does the cleaned ved_test.py give the same numbers as draft 1?   (INVENTED numbers only, no real data)

Needs ved_test.py (new) and ved_test_draft1.py (old) in the same folder. Writes nothing into the project.
Usage (from D:\\hiwa\\IOT02):   python check_ved_refactor.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import ved_test as new
import ved_test_draft1 as old

rng = np.random.default_rng(7)


def fake_snap(Gp, tr, lon, lat, max_dist):
    """Stands in for the road map: a grid cell is a road, and a few cells have no road."""
    c = np.floor(np.asarray(lon) * 300).astype(int) * 100003 + np.floor(np.asarray(lat) * 300).astype(int)
    return np.where(c % 7 == 0, None, c.astype(str).astype(object)), np.zeros(len(c))


def fake_week(cars=6, trips=5):
    rows = []
    for car in range(1, cars + 1):
        for trip in range(1, trips + 1):
            n = int(rng.integers(300, 900))
            v = np.clip(np.cumsum(rng.normal(0, 3, n)) + 45 - 25 * (rng.random(n) < 0.03), 0, 120)
            ms = np.cumsum(rng.integers(600, 1500, n))
            hold = np.arange(n) // 3 * 3
            lat, lon = 42.25 + np.cumsum(rng.normal(3e-5, 1e-4, n))[hold], -83.75 + np.cumsum(rng.normal(3e-5, 1e-4, n))[hold]
            v = np.where(rng.random(n) < 0.05, np.nan, np.round(v))
            rows.append(pd.DataFrame({"DayNum": 1.5, "VehId": car, "Trip": trip, "Timestamp(ms)": ms, "Latitude[deg]": lat, "Longitude[deg]": lon, "Vehicle Speed[km/h]": v}))
    return pd.concat(rows, ignore_index=True)


def read(mod, f):
    q = dict(seconds=0, with_speed=0, reused=0, too_late=0, moving=0, matched=0)
    t = mod.read_week(f, None, None, q)
    if t is not None:
        t = t.astype({"driver_id": str, "trip_id": str, "segment": str}).sort_values(["driver_id", "trip_id", "segment"]).reset_index(drop=True)
    return t, q


def main():
    old.snap = new.snap = fake_snap
    with tempfile.TemporaryDirectory() as tmp:
        f, d = Path(tmp) / "week.csv", fake_week()
        d.to_csv(f, index=False)
        (a, qa), (b, qb) = read(old, f), read(new, f)
        pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-9)
        assert all(qa[k] == qb[k] for k in ("seconds", "with_speed", "moving", "matched")), (qa, qb)
        assert b["brake_A"].sum() > 0 and b["brake_B"].sum() > 0, "no harsh brakes in the invented trips"
        print(f"1  read_week: same table ({len(b):,} rows, {b['brake_A'].sum()} A brakes, {b['brake_B'].sum()} B brakes)")

        d.assign(**{"Vehicle Speed[km/h]": np.nan}).to_csv(f, index=False)
        assert read(new, f)[0] is None
        print("2  a file without any speed is skipped, no crash")

        e = d.copy()
        e.loc[e.index[-1], "Timestamp(ms)"] += 200_000_000
        e.to_csv(f, index=False)
        assert read(new, f)[1]["too_late"] == 1
        print("3  a broken clock drops only the broken row")

    nP, nD, nS, m = 1500, 60, 400, 60000
    owner = np.sort(rng.integers(0, nD, nP))
    p = np.sort(rng.integers(0, nP, m))
    D = dict(d=owner[p], p=p, s=rng.integers(0, nS, m), nD=nD, nP=nP, owner=owner, km=rng.gamma(2, 0.4, m), nT=80)
    D["tile"] = rng.integers(0, 80, nS)[D["s"]]
    far, loc = D["km"] * 0.2 * rng.gamma(5, 0.2, nS)[D["s"]], D["km"] * 0.2 * rng.gamma(5, 0.2, nS)[D["s"]]
    D["y"] = {"brake_A": rng.poisson(far * rng.gamma(4, 0.25, nD)[D["d"]]).astype(float)}
    for roads in (True, False):
        x, z = (mod.compare(D, "brake_A", far, loc, roads, 10) for mod in (old, new))
        for k in x[0]:
            np.testing.assert_array_equal(x[0][k], z[0][k])
        for i in (1, 2, 3):
            np.testing.assert_array_equal(x[i], z[i])
    print("4  compare: identical to the last digit, new roads and usual roads")

    t = pd.DataFrame({"driver_id": ["car1", "car2"], "trip_id": ["t1", "t1"], "segment": ["1-2", "1-2"], "metres": [5.0, 5.0], "brake_A": [0, 0], "brake_B": [0, 0]})
    row = dict(segment="1-2", length=100.0, aadt=np.nan, highway="primary", mid_lon=-83.7, mid_lat=42.2, deg_u=3, deg_v=3, deg_max=3, sinuosity=1.0,
               maxspeed_kmh=50.0, lanes_n=2.0, n_signals=0, n_stop=0, n_give_way=0, n_crossing=0, n_rail=0)
    try:
        new.as_data(t, pd.DataFrame([row]))
    except ValueError as err:
        print(f"5  a trip with two cars is refused: {err}")
    else:
        raise AssertionError("a trip with two cars was accepted")

    q = new.segment_repeat(D, "brake_A", far)
    assert q is not None and len({round(x[2], 6) for x in q}) == 1
    print("6  the road check uses the same roads for 10%, 30% and 100% of the trips")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
