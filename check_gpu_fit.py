"""Check that the GPU fit gives the same answer as the CPU fit, on real cells of one city.

Usage (from D:\\hiwa\\IOT02):   python check_gpu_fit.py            (memphis, definition A)
Prints, for the 2a and 2b models with fixed penalties: time on each device, largest difference
in alpha and psi, correlation, and the training deviance on each device.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from step2_phase2b import build_cells
from features.segments import feature_matrix, laplacian
from models.akm import fit, predict, deviance
from models.akm_torch import fit_torch

root = Path(r"D:\hiwa\IOT02")
city = sys.argv[1] if len(sys.argv) > 1 else "memphis"
c, seg_tab = build_cells(root, city, "brake_A", 20.0)
d, drivers = pd.factorize(c["driver_id"])
s, segs = pd.factorize(c["segment"])
d, s = d.astype(np.int64), s.astype(np.int64)
nD, nS = len(drivers), len(segs)
km = c["metres"].to_numpy() / 1000
y = c["y"].to_numpy().astype(float)
Z = c[["peak"]].to_numpy().astype(float)
X, _, info = feature_matrix(pd.Index(segs), seg_tab)
L = laplacian(pd.Index(segs), info)
print(f"{city}: {len(y):,} cells, {nD} drivers, {nS:,} segments")
for name, kw in (("2a", dict(X=None, tau0=0.3, taug=0.0)), ("2b", dict(X=X, L=L, tau0=0.1, taug=1.0))):
    t = time.time(); Fc = fit(d, s, km, y, nD, nS, Z=Z, **kw); tc = time.time() - t
    t = time.time(); Fg = fit_torch(d, s, km, y, nD, nS, Z=Z, device="cuda", **kw); tg = time.time() - t
    dc, dg = deviance(y, predict(Fc, d, s, km, Z)), deviance(y, predict(Fg, d, s, km, Z))
    print(f"{name}: CPU {tc:5.1f} s, GPU {tg:5.1f} s | max|d alpha| {np.abs(Fc.alpha - Fg.alpha).max():.2e}, "
          f"max|d psi| {np.abs(Fc.psi - Fg.psi).max():.2e}, corr(psi) {np.corrcoef(Fc.psi, Fg.psi)[0, 1]:.6f} | "
          f"deviance CPU {dc:,.2f} GPU {dg:,.2f}")
