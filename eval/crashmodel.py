"""Negative-binomial (NB2) crash model per road segment, and ranking metrics. Pure numpy/scipy."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import spearmanr


def nb_fit(y, X):
    """NB2 with log link. X includes an intercept column. Returns coef, alpha, loglik, fitted mean."""
    y = np.asarray(y, float)

    def nll(th):
        b, la = th[:-1], th[-1]
        a = np.exp(la)
        r = 1.0 / a
        eta = np.clip(X @ b, -30, 30)
        mu = np.exp(eta)
        ll = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))
        # gradient
        dmu = (y - mu) / (1 + a * mu)
        gb = -(X.T @ dmu)
        from scipy.special import digamma
        dr = digamma(y + r) - digamma(r) + np.log(r / (r + mu)) + 1 - (r + y) / (r + mu)
        gla = -np.sum(dr * (-r))  # d r / d log a = -r
        return -ll.sum(), np.r_[gb, gla]

    th0 = np.zeros(X.shape[1] + 1)
    th0[0] = np.log(max(y.mean(), 1e-6))
    res = minimize(nll, th0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    b = res.x[:-1]
    return {"coef": b, "alpha": float(np.exp(res.x[-1])), "loglik": float(-res.fun),
            "mu": np.exp(np.clip(X @ b, -30, 30)), "ok": bool(res.success)}


def precision_at_k(score, truth, k):
    """Share of the top-k segments by score that are also top-k by truth (ties broken by order)."""
    if len(score) < k:
        return np.nan
    a = set(np.argsort(-score, kind="stable")[:k])
    b = set(np.argsort(-truth, kind="stable")[:k])
    return len(a & b) / k


def spearman(a, b):
    return float(spearmanr(a, b).statistic)
