"""
Phase 4b - graph neural network prior for the road effect, trained jointly with the AKM model (GPU, PyTorch).
Development data only; locked test files are not read; frozen results are only read; outputs in results/phase4/.

Model (identical to 2c except the prior mean of psi):
    eta_c = mu + beta' z_c + alpha_d(c) + psi_s(c) + log km_c
    loss  = Poisson NLL + lam_a/2 |alpha|^2 + 1/2 (psi - g)' Q (psi - g) + lam_z/2 |beta_-1|^2 + 0.5e-3 |gamma|^2 + wd |W|^2
    2c:   g = X gamma                         Q = tau_g L + tau_0 I   (penalties: frozen 2c choice for A, used for A and B)
    4b:   g = X gamma + GraphSAGE(X, graph)   two mean-aggregation layers (32 units), last layer starts at zero,
                                              so training starts exactly at the 2c solution
Everything (alpha, psi, beta, gamma, network) is optimized jointly by full-batch L-BFGS in float64.

Registered protocol (criteria in the progress report, Freeze v1):
  * selection: 10% of the TRAINING cells are an internal validation set (never the held-out cells).
    Weight decay wd in {0.1, 1, 10} and the number of rounds (25 L-BFGS iterations each, at most 20)
    are chosen by the mean validation deviance over 3 seeds. Round 0 = 2c itself.
  * final: refit on all training cells with the chosen wd and rounds, 3 seeds; held-out deviance of each seed;
    the criterion uses the MEAN over seeds: >= 1% better than 2c in >= 2 of 3 cities with A, replicated with B.
  * check: the 2c fit in PyTorch must give the frozen held-out deviance (A).
  * --sim (A only): psi recovery on single-driver segments, GNN vs 2c, with the four truth shapes of phase 2c
    (criterion: GNN not more than 0.02 below 2c in each) and a fifth, nonlinear-in-features shape (reported only).
    The simulations reuse wd and rounds chosen on the real data.

Usage (from D:\\hiwa\\IOT02):
    python phase4b_gnn.py                        # definition A, three cities
    python phase4b_gnn.py --event brake_B
    python phase4b_gnn.py --sim --reps 3         # recovery simulations (definition A)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from step2_phase2b import build_cells
from features.segments import laplacian, feature_matrix
from features.micro import feature_matrix_micro
from models.akm import deviance
from eval.simulate import draw_psi, recovery

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
SEED = 2026
WD_GRID = (0.1, 1.0, 10.0)
SEEDS = (0, 1, 2)
R_MAX, IT_ROUND, HIDDEN = 20, 25, 32
F64 = torch.float64


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sp_torch(M, dev):
    c = sp.csr_matrix(M).tocoo()
    i = torch.as_tensor(np.vstack([c.row, c.col]), dtype=torch.long, device=dev)
    return torch.sparse_coo_tensor(i, torch.as_tensor(c.data, dtype=F64, device=dev), c.shape,
                                   check_invariants=False).coalesce()


def neighbour_operator(L):
    W = (sp.diags(L.diagonal()) - L).tocsr()
    rs = np.asarray(W.sum(axis=1)).ravel()
    return sp.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ W


class SAGE(torch.nn.Module):
    def __init__(self, p, h, S):
        super().__init__()
        self.S = S
        self.l1 = torch.nn.Linear(2 * p, h).to(F64)
        self.l2 = torch.nn.Linear(2 * h, h).to(F64)
        self.out = torch.nn.Linear(h, 1, bias=False).to(F64)
        torch.nn.init.zeros_(self.out.weight)

    def forward(self, X):
        h = torch.relu(self.l1(torch.cat([X, torch.sparse.mm(self.S, X)], 1)))
        h = torch.relu(self.l2(torch.cat([h, torch.sparse.mm(self.S, h)], 1)))
        return self.out(h).squeeze(1)

    def wsq(self):
        return sum((w ** 2).sum() for w in (self.l1.weight, self.l2.weight, self.out.weight))


class City:
    """All tensors of one city and event on the device."""

    def __init__(self, root, city, event, dev):
        rng = np.random.default_rng(SEED)
        c, seg_tab = build_cells(root, city, event, 20.0)
        d_codes, drivers = pd.factorize(c["driver_id"])
        s_codes, segs = pd.factorize(c["segment"])
        self.d, self.s = d_codes.astype(np.int64), s_codes.astype(np.int64)
        self.nD, self.nS = len(drivers), len(segs)
        self.km = c["metres"].to_numpy() / 1000
        self.y = c["y"].to_numpy().astype(float)
        peak = c["peak"].to_numpy().astype(float)
        _, _, info = feature_matrix(pd.Index(segs), seg_tab)
        L = laplacian(pd.Index(segs), info)
        X, self.names, _, Xint, _ = feature_matrix_micro(pd.Index(segs), seg_tab,
                                                         root / "results" / "phase2c" / f"{city}_segment_features.csv")
        pc = peak - peak.mean()
        self.Z = np.column_stack([pc, pc[:, None] * Xint[self.s]])
        self.hold = rng.random(len(self.y)) < 0.2            # identical to phase 2c and 4a
        tr = np.where(~self.hold)[0]
        self.tr, self.ho = tr, np.where(self.hold)[0]
        v = np.random.default_rng(SEED + 5).random(len(tr)) < 0.10
        self.fit_idx, self.val_idx = tr[~v], tr[v]
        self.ndrv = c.groupby(s_codes)["driver_id"].nunique().reindex(range(self.nS)).to_numpy()
        g = pd.read_csv(root / "results" / "phase2c" / f"{city}_brake_A_penalty_grid.csv")
        g = g[g["fam"] == "2c"].sort_values("dev").iloc[0]
        self.tau0, self.taug, self.lam_z, self.frozen = float(g.tau0), float(g.taug), float(g.lam_z), float(g.dev)
        self.segs, self.drivers, self.L = segs, drivers, L
        self.dev = dev
        self.XT = torch.as_tensor(X, dtype=F64, device=dev)
        self.LT = sp_torch(L, dev)
        self.ST = sp_torch(neighbour_operator(L), dev)

    def tensors(self, idx, y=None):
        t = lambda a, dt=F64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.dev)  # noqa: E731
        yy = self.y if y is None else y
        return dict(d=t(self.d[idx], torch.long), s=t(self.s[idx], torch.long), off=t(np.log(self.km[idx])),
                    y=t(yy[idx]), Z=t(self.Z[idx]))


class Joint:
    """Penalized Poisson AKM with prior mean X gamma (+ GraphSAGE)."""

    def __init__(self, C: City, gnn: bool, wd: float = 0.0, seed: int = 0, init: "Joint | None" = None):
        self.C, self.wd = C, wd
        dev, k, p = C.dev, C.Z.shape[1], C.XT.shape[1]
        if init is None:
            self.mu = torch.tensor(float(np.log(C.y.sum() / C.km.sum())), dtype=F64, device=dev)
            self.beta = torch.zeros(k, dtype=F64, device=dev)
            self.alpha = torch.zeros(C.nD, dtype=F64, device=dev)
            self.psi = torch.zeros(C.nS, dtype=F64, device=dev)
            self.gamma = torch.zeros(p, dtype=F64, device=dev)
        else:
            for n in ("mu", "beta", "alpha", "psi", "gamma"):
                setattr(self, n, getattr(init, n).detach().clone())
        self.params = [self.mu, self.beta, self.alpha, self.psi, self.gamma]
        for q in self.params:
            q.requires_grad_(True)
        self.net = None
        if gnn:
            torch.manual_seed(SEED + 1000 * seed)
            self.net = SAGE(p, HIDDEN, C.ST).to(dev)
            self.params += list(self.net.parameters())
        self.opt = None

    def prior(self):
        g = self.C.XT @ self.gamma
        return g + self.net(self.C.XT) if self.net is not None else g

    def eta(self, T):
        return self.mu + T["Z"] @ self.beta + self.alpha[T["d"]] + self.psi[T["s"]] + T["off"]

    def loss(self, T):
        C = self.C
        eta = self.eta(T)
        e = self.psi - self.prior()
        Qe = C.tau0 * e + C.taug * torch.sparse.mm(C.LT, e.unsqueeze(1)).squeeze(1)
        out = (torch.exp(eta) - T["y"] * eta).sum() + 0.5 * (self.alpha @ self.alpha) + 0.5 * (e @ Qe) \
            + 0.5 * C.lam_z * (self.beta[1:] @ self.beta[1:]) + 0.5e-3 * (self.gamma @ self.gamma)
        if self.net is not None:
            out = out + self.wd * self.net.wsq()
        return out

    def train(self, T, iters):
        if self.opt is None:
            self.opt = torch.optim.LBFGS(self.params, lr=1.0, max_iter=iters, max_eval=int(iters * 1.25),
                                         tolerance_grad=1e-7, tolerance_change=1e-12, history_size=20,
                                         line_search_fn="strong_wolfe")
        self.opt.param_groups[0]["max_iter"] = iters
        self.opt.param_groups[0]["max_eval"] = int(iters * 1.25)

        def closure():
            self.opt.zero_grad()
            l = self.loss(T)
            l.backward()
            return l
        self.opt.step(closure)

    @torch.no_grad()
    def predict(self, T):
        return torch.exp(self.eta(T)).cpu().numpy()


def dev_of(model, T):
    return deviance(T["y"].cpu().numpy(), model.predict(T))


def fit_2c(C, T, iters=4000):
    m = Joint(C, gnn=False)
    m.train(T, iters)
    return m


def run_rounds(C, base, T, wd, seed, rounds, Tval=None):
    m = Joint(C, gnn=True, wd=wd, seed=seed, init=base)
    curve = [dev_of(m, Tval)] if Tval is not None else []
    for _ in range(rounds):
        m.train(T, IT_ROUND)
        if Tval is not None:
            curve.append(dev_of(m, Tval))
    return m, curve


def run_city(root, city, event, dev):
    t0 = time.time()
    C = City(root, city, event, dev)
    Tfit, Tval, Ttr, Tho = C.tensors(C.fit_idx), C.tensors(C.val_idx), C.tensors(C.tr), C.tensors(C.ho)
    log(f"{city} ({event}): {len(C.y):,} cells ({len(C.ho):,} held out, {len(C.val_idx):,} internal validation), "
        f"{C.nD} drivers, {C.nS:,} segments; 2c penalties tau0={C.tau0:g} tau_g={C.taug:g} lam_z={C.lam_z:g}")

    # ---- selection on the internal validation cells
    base_fit = fit_2c(C, Tfit)
    v2c = dev_of(base_fit, Tval)
    sel = []
    for wd in WD_GRID:
        for sd in SEEDS:
            _, curve = run_rounds(C, base_fit, Tfit, wd, sd, R_MAX, Tval)
            sel += [dict(wd=wd, seed=sd, round=r, val_dev=v) for r, v in enumerate(curve)]
        log(f"  selection wd={wd:g}: best mean validation deviance "
            f"{pd.DataFrame(sel).query('wd == @wd').groupby('round').val_dev.mean().min():,.1f} (2c {v2c:,.1f})")
    S = pd.DataFrame(sel)
    mv = S.groupby(["wd", "round"]).val_dev.mean().reset_index().sort_values("val_dev")
    wd_star, r_star = float(mv.iloc[0].wd), int(mv.iloc[0]["round"])
    log(f"  chosen: wd={wd_star:g}, rounds={r_star} ({r_star * IT_ROUND} L-BFGS iterations)")

    # ---- final fits on all training cells, held-out deviance
    base = fit_2c(C, Ttr)
    d2c = dev_of(base, Tho)
    if event == "brake_A":
        gap = 100 * (d2c - C.frozen) / C.frozen
        frz = f"{C.frozen:,.1f}; difference {gap:+.3f}% -> {'OK' if abs(gap) <= 0.1 else 'CHECK FAILED (> 0.1%)'}"
    else:
        frz = "none for B: definition B uses the frozen definition-A penalties, as in steps 3a-3e and 4a"
    log(f"  2c (PyTorch) held-out deviance {d2c:,.1f} (frozen {frz})")
    res, psis, preds = [], [], []
    for sd in SEEDS:
        m, _ = run_rounds(C, base, Ttr, wd_star, sd, r_star)
        p = m.predict(Tho)
        preds.append(p)
        psis.append(m.psi.detach().cpu().numpy())
        dv = deviance(C.y[C.ho], p)
        res.append(dict(city=city, event=event, seed=sd, wd=wd_star, rounds=r_star, dev_2c=d2c, dev_gnn=dv,
                        pct=100 * (dv - d2c) / d2c))
    R = pd.DataFrame(res)
    ens = deviance(C.y[C.ho], np.mean(preds, axis=0))
    out = root / "results" / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"4b_{city}_{event}"
    S.to_csv(out / f"{tag}_selection.csv", index=False)
    R.to_csv(out / f"{tag}_heldout.csv", index=False)
    pd.DataFrame({"segment": C.segs, "drivers": C.ndrv, "psi_2c_torch": base.psi.detach().cpu().numpy(),
                  "psi_gnn": np.mean(psis, axis=0)}).to_csv(out / f"{tag}_segments.csv.gz", index=False)
    lines = [f"{city.upper()}  (event {event})",
             f"  held-out deviance: 2c {d2c:,.1f} [frozen {frz}] | GNN mean over seeds {R.dev_gnn.mean():,.1f} "
             f"-> {R.pct.mean():+.2f}%  (seeds: {', '.join(f'{x:+.2f}%' for x in R.pct)}; ensemble {100 * (ens - d2c) / d2c:+.2f}%)",
             f"  chosen on internal validation: wd={wd_star:g}, rounds={r_star}; validation 2c {v2c:,.1f} -> GNN {mv.iloc[0].val_dev:,.1f}",
             f"  meets the 1% criterion in this city: {'YES' if R.pct.mean() <= -1.0 else 'no'}"
             + ("   [rounds = 0: validation chose 2c itself, so the GNN equals 2c here]" if r_star == 0 else ""),
             f"  done in {(time.time() - t0) / 60:.1f} min"]
    return lines, dict(city=city, event=event, pct=R.pct.mean(), wd=wd_star, rounds=r_star)


def nonlinear_psi(X, sd, rng):
    p = X.shape[1]
    a1, a2, a3 = (rng.normal(0, 1 / np.sqrt(p), p) for _ in range(3))
    z = np.tanh(X @ a1) * (X @ a2) + 0.5 * np.sin(2 * (X @ a3))
    z = (z - z.mean()) / (z.std() + 1e-12)
    z = np.sqrt(0.7) * z + np.sqrt(0.3) * rng.normal(size=len(z))
    return sd * (z - z.mean()) / z.std()


def run_sim(root, city, dev, reps, chosen):
    """psi recovery: GNN vs 2c on data simulated from the fitted model (definition A)."""
    t0 = time.time()
    C = City(root, city, "brake_A", dev)
    allidx = np.arange(len(C.y))
    Tall = C.tensors(allidx)
    real = fit_2c(C, Tall)
    with torch.no_grad():
        base = (real.mu + Tall["Z"] @ real.beta).cpu().numpy()
    fz = root / "results" / "phase2c"
    drv = pd.read_csv(fz / f"{city}_brake_A_drivers.csv")
    seg = pd.read_csv(fz / f"{city}_brake_A_segments.csv.gz", dtype={"segment": "string"})
    sd_a, sd_p = float(drv["alpha_npg"].std()), float(seg["psi_npg"].std())
    gam = pd.read_csv(fz / f"{city}_brake_A_prior_coefficients.csv")["gamma"].to_numpy()
    X = C.XT.cpu().numpy()
    wd, rr = chosen["wd"], chosen["rounds"]
    rows = []
    for k, shape in enumerate(["iid", "smooth", "heavy", "covariate", "nonlinear"]):
        for r in range(reps):
            rng = np.random.default_rng(SEED + 80_000 + 100 * k + r)
            a_t = rng.normal(0, sd_a, C.nD)
            p_t = nonlinear_psi(X, sd_p, rng) if shape == "nonlinear" else \
                draw_psi(shape, sd_p, X, gam, np.zeros(C.nS), C.L, rng)
            ys = rng.poisson(C.km * np.exp(np.clip(base + a_t[C.d] + p_t[C.s], -30, 15))).astype(float)
            T = C.tensors(allidx, ys)
            m2 = fit_2c(C, T)
            mg, _ = run_rounds(C, m2, T, wd, r, rr) if rr > 0 else (m2, None)
            out = dict(city=city, shape=shape, rep=r)
            for name, m in (("2c", m2), ("gnn", mg)):
                rc = recovery(m.alpha.detach().cpu().numpy(), a_t, m.psi.detach().cpu().numpy(), p_t, C.ndrv)
                out[f"r1_{name}"], out[f"rall_{name}"] = rc["r_psi_1"], rc["r_psi_all"]
            rows.append(out)
        log(f"  {city} simulation {shape}: {reps} data sets done")
    D = pd.DataFrame(rows)
    D.to_csv(root / "results" / "phase4" / f"4b_{city}_brake_A_simulation.csv", index=False)
    D["dr1"] = D["r1_gnn"] - D["r1_2c"]
    G = D.groupby("shape", sort=False)
    St = G[["r1_2c", "r1_gnn", "rall_2c", "rall_gnn", "dr1"]].mean()
    Sd, Mn, Mx = G["dr1"].std(), G["dr1"].min(), G["dr1"].max()
    lines = [f"{city.upper()}  simulation (definition A; {reps} data sets per shape; wd={wd:g}, rounds={rr})"]
    if rr == 0:
        lines.append("  rounds = 0 in this city: validation chose 2c itself, so GNN = 2c and every difference is 0 by construction")
    lines.append("  truth shape   psi 1-driver: 2c / GNN   diff mean (sd) [min, max]     psi all: 2c / GNN   criterion (mean diff >= -0.02)")
    for sh, r in St.iterrows():
        crit = "reported only" if sh == "nonlinear" else ("pass" if r.dr1 >= -0.02 else "FAIL")
        lines.append(f"  {sh:<12}  {r.r1_2c:.3f} / {r.r1_gnn:.3f}      {r.dr1:+.3f} ({Sd[sh]:.3f}) [{Mn[sh]:+.3f}, {Mx[sh]:+.3f}]"
                     f"      {r.rall_2c:.3f} / {r.rall_gnn:.3f}      {crit}")
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines


def decide(out):
    """Registered decision: deviance criterion with A AND with B, and no recovery loss in the four old shapes."""
    lines, ok = ["PHASE 4b DECISION (registered criteria, Freeze v1)"], {}
    for ev in ("brake_A", "brake_B"):
        rs = [pd.read_csv(f) for f in sorted(out.glob(f"4b_*_{ev}_heldout.csv"))]
        if not rs:
            lines.append(f"  {ev}: not run yet")
            ok[ev] = None
            continue
        per = [(r.city.iloc[0], r.pct.mean(), int(r.rounds.iloc[0])) for r in rs]
        n = sum(p <= -1.0 for _, p, _ in per)
        ok[ev] = n >= 2
        lines.append(f"  deviance {ev}: " + ", ".join(f"{c} {p:+.2f}% (rounds {k})" for c, p, k in per)
                     + f" -> {n} of {len(per)} cities >= 1% -> {'MET' if ok[ev] else 'NOT MET'}")
    sims = [pd.read_csv(f) for f in sorted(out.glob("4b_*_brake_A_simulation.csv"))]
    if sims:
        D = pd.concat(sims)
        D["dr1"] = D["r1_gnn"] - D["r1_2c"]
        m = D[D["shape"] != "nonlinear"].groupby(["city", "shape"])["dr1"].mean()
        ok["sim"] = bool((m >= -0.02).all())
        worst = m.idxmin()
        nl = D[D["shape"] == "nonlinear"].groupby("city")["dr1"].mean()
        lines.append(f"  recovery (single-driver psi, four old shapes x cities): worst {worst[0]}/{worst[1]} {m.min():+.3f} "
                     f"-> {'PASS' if ok['sim'] else 'FAIL'}; nonlinear shape (reported only): "
                     + ", ".join(f"{c} {v:+.3f}" for c, v in nl.items()))
    else:
        lines.append("  recovery simulations: not run yet")
        ok["sim"] = None
    if None in ok.values():
        verdict = "INCOMPLETE - run the missing parts first"
    elif all(ok.values()):
        verdict = "4b ENTERS THE PAPER as a result (GNN prior improves prediction without hurting single-driver recovery)"
    else:
        failed = [k for k, v in ok.items() if not v]
        verdict = f"4b does NOT enter as an improvement (failed: {', '.join(failed)}); reported as a registered negative/robustness result"
    lines.append(f"  VERDICT: {verdict}")
    print("\n".join(lines), flush=True)
    (out / "phase4b_decision.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B"])
    ap.add_argument("--sim", action="store_true", help="recovery simulations (definition A; needs the 4b A run first)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--decide", action="store_true", help="final 4b decision from the A, B and simulation outputs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    root, dev = Path(a.root), torch.device(a.device)
    log(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    out = root / "results" / "phase4"
    rep = []
    if a.decide:
        decide(out)
        return
    if a.sim:
        for city in a.cities:
            h = pd.read_csv(out / f"4b_{city}_brake_A_heldout.csv").iloc[0]
            lines = run_sim(root, city, dev, a.reps, dict(wd=float(h.wd), rounds=int(h.rounds)))
            print("\n".join(lines), flush=True)
            rep += lines + [""]
        f = out / "phase4b_simulation_report.txt"
    else:
        summ = []
        for city in a.cities:
            lines, s = run_city(root, city, a.event, dev)
            print("\n".join(lines), flush=True)
            rep += lines + [""]
            summ.append(s)
        n_ok = sum(s["pct"] <= -1.0 for s in summ)
        rep.append(f"CRITERION ({a.event}): {n_ok} of {len(summ)} cities improve by >= 1% (mean over 3 seeds); "
                   f"needed: >= 2 -> {'MET' if n_ok >= 2 else 'NOT MET'}")
        print(rep[-1], flush=True)
        f = out / f"phase4b_report_{a.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
