"""GPU (PyTorch) version of models/akm.py: the same penalized Poisson two-way model, same objective,
same penalties, solved with full-batch L-BFGS on the graphics card (float64 for equality with the CPU fit).

fit_torch(...) has the same arguments and returns the same Fit object as models.akm.fit.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from models.akm import Fit

_cache: dict = {}


def _sparse(L: sp.csr_matrix, dev) -> torch.Tensor:
    key = ("L", id(L), L.nnz, str(dev))
    if key not in _cache:
        c = L.tocoo()
        idx = torch.as_tensor(np.vstack([c.row, c.col]), dtype=torch.long, device=dev)
        _cache[key] = torch.sparse_coo_tensor(idx, torch.as_tensor(c.data, dtype=torch.float64, device=dev),
                                              c.shape).coalesce()
    return _cache[key]


def _t(a, dev, dtype=torch.float64):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=dev)


def fit_torch(d, s, km, y, nD, nS, Z=None, X=None, L=None, lam_a=1.0, tau0=1.0, taug=0.0,
              maxiter=4000, device="cuda") -> Fit:
    dev = torch.device(device)
    Z = np.zeros((len(y), 0)) if Z is None else Z
    X = np.zeros((nS, 0)) if X is None else X
    k, p = Z.shape[1], X.shape[1]
    dT, sT = _t(d, dev, torch.long), _t(s, dev, torch.long)
    off, yT = _t(np.log(km), dev), _t(y, dev)
    ZT, XT = _t(Z, dev), _t(X, dev)
    LT = _sparse(L, dev) if (taug > 0 and L is not None) else None
    i_b, i_a, i_g, i_s = 1, 1 + k, 1 + k + nD, 1 + k + nD + p

    th = torch.zeros(i_s + nS, dtype=torch.float64, device=dev)
    th[0] = float(np.log(y.sum() / km.sum()))
    th.requires_grad_(True)

    def objective():
        mu, b, a, g, ps = th[0], th[i_b:i_a], th[i_a:i_g], th[i_g:i_s], th[i_s:]
        eta = mu + ZT @ b + a[dT] + ps[sT] + off
        m = torch.exp(eta)
        e = ps - XT @ g
        Qe = tau0 * e
        if LT is not None:
            Qe = Qe + taug * torch.sparse.mm(LT, e.unsqueeze(1)).squeeze(1)
        return (m - yT * eta).sum() + 0.5 * lam_a * (a @ a) + 0.5 * (e @ Qe) + 0.5e-3 * (g @ g)

    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=maxiter, max_eval=int(maxiter * 1.25),
                            tolerance_grad=1e-6, tolerance_change=1e-12, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        gmax = float(th.grad.abs().max()) if th.grad is not None else float("nan")
        v = th.detach().cpu().numpy()
    state = opt.state[opt._params[0]]
    converged = gmax <= 1e-3 or state.get("n_iter", 0) < maxiter
    return Fit(float(v[0]), v[i_b:i_a], v[i_a:i_g], v[i_s:], v[i_g:i_s], bool(converged))


def gpu_available() -> bool:
    return torch.cuda.is_available()
