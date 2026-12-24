"""Penalized Poisson two-way model with an optional graph empirical-Bayes prior on the road effect.

eta_c = mu + beta' z_c + alpha_d(c) + psi_s(c) + log km_c          (c = driver x segment x period cell)
penalty = lam_a/2 |alpha|^2 + 1/2 (psi - X gamma)' Q (psi - X gamma) + 1e-3/2 |gamma|^2
Q = tau_g * L + tau_0 * I      (L: weighted street-network Laplacian)

tau_g = 0 and X = None gives the phase-2a ridge model (Q = tau_0 I, lam_psi = tau_0).
tau_g = 0 with X gives the 'features only' prior (psi pulled to X gamma).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize


@dataclass
class Fit:
    mu: float
    beta: np.ndarray
    alpha: np.ndarray
    psi: np.ndarray
    gamma: np.ndarray
    converged: bool


def fit(d, s, km, y, nD, nS, Z=None, X=None, L=None, lam_a=1.0, tau0=1.0, taug=0.0, maxiter=4000, lam_z=0.0) -> Fit:
    """lam_z: ridge on Z coefficients after the first (the first, e.g. the peak main effect, stays free)."""
    off = np.log(km)
    Z = np.zeros((len(y), 0)) if Z is None else Z
    X = np.zeros((nS, 0)) if X is None else X
    k, p = Z.shape[1], X.shape[1]
    Q = tau0 * sp.identity(nS, format="csr")
    if taug > 0 and L is not None:
        Q = Q + taug * L
    i_b, i_a, i_g, i_s = 1, 1 + k, 1 + k + nD, 1 + k + nD + p

    def f(th):
        mu, b, a, g, ps = th[0], th[i_b:i_a], th[i_a:i_g], th[i_g:i_s], th[i_s:]
        eta = mu + Z @ b + a[d] + ps[s] + off
        m = np.exp(eta)
        r = m - y
        e = ps - X @ g
        Qe = Q @ e
        bz = b[1:]
        loss = np.sum(m - y * eta) + 0.5 * lam_a * a @ a + 0.5 * e @ Qe + 0.5e-3 * g @ g + 0.5 * lam_z * bz @ bz
        G = np.empty_like(th)
        G[0] = r.sum()
        G[i_b:i_a] = Z.T @ r
        G[i_b + 1:i_a] += lam_z * bz
        G[i_a:i_g] = np.bincount(d, r, nD) + lam_a * a
        G[i_g:i_s] = -(X.T @ Qe) + 1e-3 * g
        G[i_s:] = np.bincount(s, r, nS) + Qe
        return loss, G

    th0 = np.zeros(i_s + nS)
    th0[0] = np.log(y.sum() / km.sum())
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-6})
    th = res.x
    return Fit(th[0], th[i_b:i_a], th[i_a:i_g], th[i_s:], th[i_g:i_s], bool(res.success))


def predict(F: Fit, d, s, km, Z=None):
    z = 0.0 if Z is None or Z.shape[1] == 0 else Z @ F.beta
    return km * np.exp(F.mu + z + F.alpha[d] + F.psi[s])


def deviance(y, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / m), 0.0)
    return float(2 * np.sum(t - (y - m)))


def wvar(x, w):
    mx = np.average(x, weights=w)
    return float(np.average((x - mx) ** 2, weights=w))


def shares(a, p, d, s, w) -> dict:
    A, P = a[d], p[s]
    va, vp = wvar(A, w), wvar(P, w)
    c = float(np.average((A - np.average(A, weights=w)) * (P - np.average(P, weights=w)), weights=w))
    tot = va + vp + 2 * c
    return {"var_alpha": va, "var_psi": vp, "2cov": 2 * c, "share_driver": va / tot, "share_road": vp / tot}
