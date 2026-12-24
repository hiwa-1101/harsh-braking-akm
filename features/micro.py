"""Segment features for the phase-2c prior: phase-2b features + traffic controls, junctions, geometry."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features.segments import road_class, ROAD_CLASSES

PEAK_INTERACT = ["signal_any", "stop_any", "crossing_any", "deg_max", "log_aadt", "major_road"]


def feature_matrix_micro(seg_ids: pd.Index, seg_tab: pd.DataFrame, micro_csv: Path):
    t = seg_tab.set_index("segment").reindex(seg_ids)
    m = pd.read_csv(micro_csv, dtype={"segment": "string"}).set_index("segment").reindex(seg_ids)
    cls = t["highway"].map(road_class).fillna("other")
    D = pd.get_dummies(cls).reindex(columns=ROAD_CLASSES + ["other"], fill_value=0).astype(float)
    D = D.loc[:, D.sum() > 0].iloc[:, 1:]
    f = pd.DataFrame(index=seg_ids)
    f["log_length"] = np.log(t["length"].astype(float).clip(lower=5).fillna(50))
    aadt = t["aadt"].astype(float) if "aadt" in t else pd.Series(np.nan, index=seg_ids)
    f["aadt_missing"] = aadt.isna().astype(float)
    la = np.log1p(aadt)
    f["log_aadt"] = la.fillna(la.median() if la.notna().any() else 0.0)
    f["major_road"] = cls.isin(["motorway", "trunk", "primary"]).astype(float)
    for c, src in (("signal_any", "n_signals"), ("stop_any", "n_stop"), ("giveway_any", "n_give_way"),
                   ("crossing_any", "n_crossing"), ("rail_any", "n_rail")):
        f[c] = (m[src].fillna(0) > 0).astype(float)
    f["log_signals"] = np.log1p(m["n_signals"].fillna(0))
    f["log_crossings"] = np.log1p(m["n_crossing"].fillna(0))
    f["deg_max"] = m["deg_max"].fillna(2).clip(1, 6)
    f["deg_sum"] = (m["deg_u"].fillna(2) + m["deg_v"].fillna(2)).clip(2, 12)
    f["log_sinuosity"] = np.log(m["sinuosity"].fillna(1.0).clip(1, 5))
    ms = m["maxspeed_kmh"]
    f["maxspeed_missing"] = ms.isna().astype(float)
    f["maxspeed"] = ms.fillna(ms.median() if ms.notna().any() else 50.0)
    ln = m["lanes_n"]
    f["lanes_missing"] = ln.isna().astype(float)
    f["lanes"] = ln.fillna(ln.median() if ln.notna().any() else 1.0).clip(1, 8)
    X = pd.concat([D, f], axis=1)
    sd = X.std().replace(0, 1)
    Xs = ((X - X.mean()) / sd).fillna(0.0)
    info = pd.DataFrame({"road_class": cls.values, "name": t.get("name", pd.Series(index=t.index)).values}, index=seg_ids)
    raw = f[PEAK_INTERACT]
    raws = ((raw - raw.mean()) / raw.std().replace(0, 1)).fillna(0.0)
    return Xs.to_numpy(), list(Xs.columns), info, raws.to_numpy(), PEAK_INTERACT
