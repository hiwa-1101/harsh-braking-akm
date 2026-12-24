"""Nonparametric empirical Bayes (Kiefer-Wolfowitz NPMLE) for Poisson counts with known exposure.

Unit j has y_j ~ Poisson(E_j * exp(u_j)), u_j ~ G (any shape). G is estimated on a fixed grid by EM,
with unit weights w_j (exposure weights give the exposure-weighted distribution used for the shares).
Returns the grid probabilities, Var_G(u), and the posterior mean E[u_j | y_j] for every unit.
No shape (normal, heavy-tailed, ...) is assumed, and the estimate has no random component.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def npmle_poisson(y, E, w=None, grid=None, iters=600, tol=1e-9):
    y = np.asarray(y, float)
    E = np.maximum(np.asarray(E, float), 1e-300)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    w = w / w.sum()
    grid = np.linspace(-6, 6, 121) if grid is None else grid
    logL = y[:, None] * (np.log(E)[:, None] + grid[None, :]) - E[:, None] * np.exp(grid)[None, :] - gammaln(y + 1)[:, None]
    logL -= logL.max(axis=1, keepdims=True)
    Lk = np.exp(logL)
    del logL
    pi = np.full(len(grid), 1.0 / len(grid))
    for _ in range(iters):
        P = Lk * pi
        s = P.sum(axis=1, keepdims=True)
        new = (w[:, None] * (P / s)).sum(axis=0)
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    P = Lk * pi
    post = P / P.sum(axis=1, keepdims=True)
    pm = post @ grid
    mean = float(pi @ grid)
    var = float(pi @ (grid - mean) ** 2)
    return {"pi": pi, "grid": grid, "mean": mean, "var": var, "post_mean": pm}
