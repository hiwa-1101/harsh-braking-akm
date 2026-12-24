"""Segment features (X) and the weighted street-network Laplacian over driven segments."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROAD_CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "link"]


def road_class(h) -> str:
    h = str(h)
    if h.endswith("_link"):
        return "link"
    return h if h in ROAD_CLASSES else "other"


def feature_matrix(seg_ids: pd.Index, seg_tab: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Standardized X (no intercept): road class dummies, log length, log AADT + missing flag."""
    t = seg_tab.set_index("segment").reindex(seg_ids)
    cls = t["highway"].map(road_class).fillna("other")
    D = pd.get_dummies(cls).reindex(columns=ROAD_CLASSES + ["other"], fill_value=0).astype(float)
    D = D.loc[:, D.sum() > 0].iloc[:, 1:]  # drop one class as reference
    loglen = np.log(t["length"].astype(float).clip(lower=5).fillna(50))
    aadt = t["aadt"].astype(float) if "aadt" in t else pd.Series(np.nan, index=t.index)
    miss = aadt.isna().astype(float)
    logaadt = np.log1p(aadt).fillna(np.log1p(aadt).median() if aadt.notna().any() else 0.0)
    X = pd.concat([D, loglen.rename("log_length"), logaadt.rename("log_aadt"), miss.rename("aadt_missing")], axis=1)
    sd = X.std().replace(0, 1)
    Xs = ((X - X.mean()) / sd).fillna(0.0)
    info = pd.DataFrame({"road_class": cls.values, "name": t.get("name", pd.Series(index=t.index)).values,
                         "length": t["length"].values, "aadt": aadt.values}, index=seg_ids)
    return Xs.to_numpy(), list(Xs.columns), info


def laplacian(seg_ids: pd.Index, info: pd.DataFrame) -> sp.csr_matrix:
    """Segments are adjacent when they share an OSM node (ids are 'u-v').
    Weight 1.0 = same street name and class (a continuation), 0.5 = same class, 0.2 = otherwise."""
    uv = pd.Series(seg_ids).str.split("-", n=1, expand=True)
    node = pd.concat([pd.DataFrame({"node": uv[0], "k": np.arange(len(seg_ids))}),
                      pd.DataFrame({"node": uv[1], "k": np.arange(len(seg_ids))})])
    pairs = node.merge(node, on="node")
    pairs = pairs[pairs["k_x"] < pairs["k_y"]].drop_duplicates(["k_x", "k_y"])
    i, j = pairs["k_x"].to_numpy(), pairs["k_y"].to_numpy()
    cls = info["road_class"].to_numpy()
    nm = info["name"].astype(str).to_numpy()
    same_cls = cls[i] == cls[j]
    same_name = (nm[i] == nm[j]) & (nm[i] != "nan") & (nm[i] != "None")
    w = np.where(same_cls & same_name, 1.0, np.where(same_cls, 0.5, 0.2))
    n = len(seg_ids)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    return (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
