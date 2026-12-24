"""DGP-matched simulation: the real driver x segment x period cells and exposure, Poisson outcomes,
four ways of drawing the true road effect psi, and recovery metrics for any estimator."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import pearsonr


def _std(x):
    x = x - x.mean()
    return x / (x.std() + 1e-12)


def smooth_field(L: sp.csr_matrix, rng, steps: int = 8) -> np.ndarray:
    """Spatially smooth noise: iid noise averaged over neighbours several times (lazy random walk)."""
    deg = L.diagonal()
    W = sp.diags(deg) - L
    Dinv = sp.diags(1.0 / np.maximum(deg, 1e-9))
    u = rng.normal(size=L.shape[0])
    for _ in range(steps):
        u = 0.5 * u + 0.5 * (Dinv @ (W @ u))
    return _std(u)


def draw_psi(kind: str, sd: float, X, gamma_hat, psi_2a, L, rng) -> np.ndarray:
    n = L.shape[0]
    if kind == "iid":
        z = rng.normal(size=n)
    elif kind == "smooth":
        z = smooth_field(L, rng)
    elif kind == "covariate":
        xg = _std(X @ gamma_hat) if X.shape[1] and np.std(X @ gamma_hat) > 0 else np.zeros(n)
        z = np.sqrt(0.7) * xg + np.sqrt(0.3) * rng.normal(size=n)
    elif kind == "heavy":  # hot spots: Student-t with 3 degrees of freedom (heavy tails on the log scale)
        z = np.clip(rng.standard_t(3, size=n), -6, 6)  # t3 is unbounded: cap single draws at 6
    elif kind == "semisynthetic":  # the phase-2a (competitor) estimates, rescaled
        z = _std(psi_2a)
    else:
        raise ValueError(kind)
    return sd * _std(z)


def recovery(a_hat, a, p_hat, p, ndrv) -> dict:
    out = {"r_alpha": pearsonr(a_hat, a).statistic, "r_psi_all": pearsonr(p_hat, p).statistic}
    for name, m in (("r_psi_5plus", ndrv >= 5), ("r_psi_1", ndrv == 1)):
        out[name] = pearsonr(p_hat[m], p[m]).statistic if m.sum() > 10 else np.nan
    out["rmse_psi"] = float(np.sqrt(np.mean((p_hat - p_hat.mean() - (p - p.mean())) ** 2)))
    return out
