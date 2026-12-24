"""Harsh-event definitions on 1 Hz integer-km/h speed.

A  1-s drop:      a = dv/dt over 1 s,  brake if a <= -2.75 m/s2 (10 km/h in 1 s)       [phase-1 definition]
B  2-s window:    brake if v(t-2) - v(t) >= 18 km/h with both steps 1 s (~ -2.5 m/s2 for 2 s)
C  smoothed:      Savitzky-Golay (window 5 s, order 2) derivative of speed; threshold set so that
                  C flags the same number of braking seconds as A in that city (quantile-matched),
                  i.e. C changes WHERE events fall, not how many there are
GPS glitch:       |a_A| >= 7 m/s2 (>= 25 km/h in 1 s): flagged, never counted as an event
                  (for C, the 5-s smoothing window around a glitch is masked too)
Each definition counts a run of consecutive flagged seconds as one event, at its first second.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

A_BRAKE, A_ACCEL, B_DROP_KMH, GLITCH = -2.75, 2.75, 18.0, 7.0
SG_WINDOW, SG_ORDER = 5, 2


def _onsets(flag: pd.Series, same: pd.Series) -> pd.Series:
    prev = flag.shift(fill_value=False) & same
    return (flag & ~prev).astype("int8")


def add_events(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    same = d["trip_id"].eq(d["trip_id"].shift())
    dt = d["t"].diff().where(same)
    v = d["velocity_kmh"].astype("float64")
    a = (v.diff() / 3.6 / dt).where(dt == 1)
    glitch = a.abs() >= GLITCH
    a_ok = a.mask(glitch)
    d["glitch"] = glitch.astype("int8")

    # A
    d["brake_A"] = _onsets(a_ok <= A_BRAKE, same)
    d["accel_A"] = _onsets(a_ok >= A_ACCEL, same)

    # B
    same2 = same & d["trip_id"].eq(d["trip_id"].shift(2))
    dt2 = d["t"].diff(2).where(same2)
    drop2 = (v.shift(2) - v).where(dt2 == 2)
    drop2 = drop2.mask(glitch | glitch.shift(1, fill_value=False))
    d["brake_B"] = _onsets(drop2 >= B_DROP_KMH, same)

    # C: Savitzky-Golay first derivative, window 5, order 2 = fixed kernel (-2,-1,0,1,2)/10 per second.
    # Computed with shifts (fast, no per-trip loop); valid only where all 5 seconds are in the same
    # trip, 1 s apart and have a speed (NaN speeds break the window).
    ok = same & (dt == 1) & v.notna()
    run = (~ok).cumsum()  # a new run starts at every break
    vs = {k: v.shift(-k) for k in (-2, -1, 1, 2)}
    rs = {k: run.shift(-k) for k in (-2, -1, 1, 2)}
    full = pd.concat([rs[k].eq(run) for k in rs], axis=1).all(axis=1) & ok.shift(-1, fill_value=False) \
        & ok.shift(-2, fill_value=False) & ok & ok.shift(1, fill_value=False) & v.notna()
    sm = ((-2 * vs[-2] - vs[-1] + vs[1] + 2 * vs[2]) / 10.0 / 3.6).where(full)
    near_glitch = glitch.astype("int8").rolling(SG_WINDOW, center=True, min_periods=1).max() > 0
    a_sm = sm.mask(near_glitch)  # smoothing spreads a glitch to its neighbours
    n_flag_a = int((a_ok <= A_BRAKE).sum())
    valid = a_sm.dropna().to_numpy()
    th_c = float(np.sort(valid)[n_flag_a - 1]) if 0 < n_flag_a <= len(valid) else float("nan")
    d["brake_C"] = _onsets(a_sm <= th_c, same)
    d["acc"] = a_ok.astype("float32")
    info = {"glitch_seconds": int(glitch.sum()), "threshold_C": th_c, "missing_speed": int(v.isna().sum())}
    return d, info


EVENTS = ["brake_A", "brake_B", "brake_C", "accel_A"]
