"""
Phase 4c VERSION 3 (last attempt, registered 2026-12-23 23:24 before any v3 run) - driver x road INTERACTION
beyond the additive 2c model. GPU / PyTorch; development data only; locked test files not read; outputs in results/phase4/.

History: v1 rejected in method validation (over-fitting on alpha_hat / psi_hat); v2 too little power (under-fitting).
v1 real-data output is not used; v2 never ran on real data.

Model (primary, "MLP v3"):  eta_c = eta_2c(c) + h_c
    h = double-centred f,   f(u_d, v_s) = <B u_d, chi(v_s)>     K = 2 factors
    driver tower: LINEAR (B: 29 x 2)   - only 80-100 drivers, so the driver side must have few parameters
    segment tower: MLP 16 units -> 2; last layer starts small (sd 1e-3), not zero
    loss: Poisson + lam_h / 2 * sum_c km_c * h_c^2  (lam_h in {0.1, 1, 10})  + 1.0 * |weights|^2
    Adam lr 0.03, early stopping every 20 steps on the internal validation cells, up to 100 blocks
    eta_2c out-of-fold for training rows; 3-pass km-weighted double centring; unseen segments get h = 0
Secondary benchmark ("GLM ridge"): Poisson ridge on ALL double-centred products (driver descriptor x segment feature,
    29 x 27 = 783 columns, standardised), ridge chosen on the internal validation cells.
Controls (--controls, definition A, data simulated from the fitted 2c model, 1 seed each):
    linear 0.5, linear 0.3   = z(driver major-road share) x signalised segment
    nonlinear 0.5            = tanh(2 z(driver speed ratio)) x 1[segment log AADT > 1 sd]
    none
    oracle (corrected): 2c refitted with the true planted term as a KNOWN offset, vs plain 2c.
RULE before real data (MLP v3): negative control passes in all 3 cities AND linear-0.5 found (>= 0.5%) in >= 2 cities
    among those whose oracle gain is >= 0.5%. Linear 0.3 and nonlinear: reported as power (both methods).
    If the rule fails, 4c is CLOSED as "insufficient power; additive model not falsified". No v4.
Real-data criterion (unchanged): MLP v3 >= 0.5% better than 2c (mean over 3 seeds) in >= 2 of 3 cities, with A and B.

Usage (from D:\\hiwa\\IOT02):
    python phase4c_interact.py --controls        # first; real data only if the rule is met
    python phase4c_interact.py                   # definition A
    python phase4c_interact.py --event brake_B
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase4b_gnn import ROOT, CITIES, SEED, SEEDS, F64, City, fit_2c, log
from step2_phase2b import build_cells
from models.akm import deviance

LAMH_GRID = (0.1, 1.0, 10.0)
GLM_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)
WD, LR, STEPS_EVAL, R_MAX, HID, K = 1.0, 0.03, 20, 100, 16, 2
B_DRAWS = 2000


def unit_dev(y, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / m), 0.0)
    return 2 * (t - (y - m))


def zs(a):
    a = np.asarray(a, float)
    sd = a.std(axis=0)
    return (a - a.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


class Towers(torch.nn.Module):
    def __init__(self, pu, pv):
        super().__init__()
        self.u = torch.nn.Linear(pu, K, bias=False).to(F64)
        self.v = torch.nn.Sequential(torch.nn.Linear(pv, HID), torch.nn.ReLU(), torch.nn.Linear(HID, K)).to(F64)
        torch.nn.init.normal_(self.v[2].weight, std=1e-3)
        torch.nn.init.zeros_(self.v[2].bias)

    def forward(self, U, V):
        return (self.u(U) * self.v(V)).sum(1)

    def wsq(self):
        return sum((m.weight ** 2).sum() for m in (self.u, self.v[0], self.v[2]))


def centre(f, d, s, w, nD, nS, passes=3):
    """Double centring of a vector (n) or matrix (n x p) on a cell set; returns centred values and the shifts."""
    shp = (nD,) + tuple(f.shape[1:])
    A = torch.zeros(shp, dtype=F64, device=f.device)
    B = torch.zeros((nS,) + tuple(f.shape[1:]), dtype=F64, device=f.device)
    wd_ = torch.zeros(nD, dtype=F64, device=f.device).index_add_(0, d, w).clamp_min(1e-12)
    ws_ = torch.zeros(nS, dtype=F64, device=f.device).index_add_(0, s, w).clamp_min(1e-12)
    ww = w if f.dim() == 1 else w[:, None]
    dd = wd_ if f.dim() == 1 else wd_[:, None]
    sw = ws_ if f.dim() == 1 else ws_[:, None]
    r = f
    for _ in range(passes):
        a = torch.zeros(shp, dtype=F64, device=f.device).index_add_(0, d, ww * r) / dd
        r = r - a[d]
        A = A + a
        b = torch.zeros(B.shape, dtype=F64, device=f.device).index_add_(0, s, ww * r) / sw
        r = r - b[s]
        B = B + b
    return r, A, B


class Pipe:
    def __init__(self, C: City, y, peak, lratio):
        self.C, self.y, dev = C, y, C.dev
        self.t = lambda a, dt=F64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
        tr = C.tr
        folds = np.random.default_rng(SEED + 4).integers(0, 5, len(tr))
        self.eta = np.zeros(len(C.y))
        for k in range(6):
            fit_rows = tr if k == 5 else tr[folds != k]
            out_rows = C.ho if k == 5 else tr[folds == k]
            m = fit_2c(C, C.tensors(fit_rows, y))
            with torch.no_grad():
                To = C.tensors(out_rows, y)
                self.eta[out_rows] = (m.eta(To) - To["off"]).cpu().numpy()     # without log(km)
        X = C.XT.cpu().numpy()
        w, dd, ss = C.km[tr], C.d[tr], C.s[tr]
        wsum = np.bincount(dd, w, C.nD)
        Xd = np.column_stack([np.bincount(dd, w * X[ss, j], C.nD) for j in range(X.shape[1])]) / wsum[:, None]
        self.drv_lratio = np.bincount(dd, w * lratio[tr], C.nD) / wsum
        self.drv_major = Xd[:, C.names.index("major_road")]
        Dd = np.column_stack([Xd, np.bincount(dd, w * peak[tr], C.nD) / wsum, self.drv_lratio, np.log(wsum)])
        self.Dd = zs(Dd)
        kms = np.bincount(ss, w, C.nS)
        self.seen = kms > 0
        self.Vs = np.column_stack([X, zs(np.log1p(kms))])
        self.U, self.V = self.Dd[C.d], self.Vs[C.s]

    def rows(self, idx):
        C, t = self.C, self.t
        return dict(d=t(C.d[idx], torch.long), s=t(C.s[idx], torch.long), w=t(C.km[idx]), y=t(self.y[idx]),
                    off=t(np.log(C.km[idx]) + self.eta[idx]), U=t(self.U[idx]), V=t(self.V[idx]),
                    seen=t(self.seen[C.s[idx]].astype(float)))

    def train(self, R, lam_h, seed, rounds, Rval=None):
        C = self.C
        torch.manual_seed(SEED + 1000 * seed)
        net = Towers(self.U.shape[1], self.V.shape[1]).to(C.dev)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        curve = [self.dev(net, R, Rval)] if Rval is not None else []
        for _ in range(rounds):
            for _ in range(STEPS_EVAL):
                opt.zero_grad()
                h, _, _ = centre(net(R["U"], R["V"]), R["d"], R["s"], R["w"], C.nD, C.nS)
                eta = R["off"] + h
                l = (torch.exp(eta) - R["y"] * eta).sum() + 0.5 * lam_h * (R["w"] * h * h).sum() + WD * net.wsq()
                l.backward()
                opt.step()
            if Rval is not None:
                curve.append(self.dev(net, R, Rval))
        return net, curve

    @torch.no_grad()
    def h_on(self, net, R, Q):
        _, A, B = centre(net(R["U"], R["V"]), R["d"], R["s"], R["w"], self.C.nD, self.C.nS)
        return (net(Q["U"], Q["V"]) - A[Q["d"]] - B[Q["s"]]) * Q["seen"]

    @torch.no_grad()
    def pred(self, net, R, Q):
        return torch.exp(Q["off"] + self.h_on(net, R, Q)).cpu().numpy()

    def dev(self, net, R, Q):
        return deviance(Q["y"].cpu().numpy(), self.pred(net, R, Q))


def fit_mlp(P: Pipe, seeds):
    C = P.C
    Rfit, Rval, Rtr, Rho = P.rows(C.fit_idx), P.rows(C.val_idx), P.rows(C.tr), P.rows(C.ho)
    sel = []
    for lam in LAMH_GRID:
        for sd in seeds:
            _, curve = P.train(Rfit, lam, sd, R_MAX, Rval)
            sel += [dict(lam_h=lam, seed=sd, block=r, val_dev=v) for r, v in enumerate(curve)]
    S = pd.DataFrame(sel)
    mv = S.groupby(["lam_h", "block"]).val_dev.mean().reset_index().sort_values("val_dev")
    lam_s, r_s = float(mv.iloc[0].lam_h), int(mv.iloc[0].block)
    preds, checks = [], []
    for sd in seeds:
        net, _ = P.train(Rtr, lam_s, sd, r_s)
        preds.append(P.pred(net, Rtr, Rho))
        with torch.no_grad():
            h, _, _ = centre(net(Rtr["U"], Rtr["V"]), Rtr["d"], Rtr["s"], Rtr["w"], C.nD, C.nS)
            w = Rtr["w"]
            den_d = torch.zeros(C.nD, dtype=F64, device=C.dev).index_add_(0, Rtr["d"], w).clamp_min(1e-12)
            den_s = torch.zeros(C.nS, dtype=F64, device=C.dev).index_add_(0, Rtr["s"], w).clamp_min(1e-12)
            md = torch.zeros(C.nD, dtype=F64, device=C.dev).index_add_(0, Rtr["d"], w * h) / den_d
            ms = torch.zeros(C.nS, dtype=F64, device=C.dev).index_add_(0, Rtr["s"], w * h) / den_s
            checks.append(dict(sd_h=float(h.std()), max_drv_mean=float(md.abs().max()),
                               max_seg_mean=float(ms[torch.as_tensor(P.seen, device=C.dev)].abs().max()),
                               sd_h_heldout=float(P.h_on(net, Rtr, Rho).std())))
    return dict(S=S, lam=lam_s, blocks=r_s, val0=float(S[S.block == 0].val_dev.mean()), val_best=float(mv.iloc[0].val_dev),
                base=np.exp(Rho["off"].cpu().numpy()), preds=preds, checks=pd.DataFrame(checks))


def fit_glm(P: Pipe):
    """Secondary: Poisson ridge on all double-centred, standardised driver x segment feature products."""
    C, dev = P.C, P.C.dev

    def prod(R):
        return (R["U"].unsqueeze(2) * R["V"].unsqueeze(1)).reshape(len(R["y"]), -1)

    def design(Rref, Rq_list):
        Mref, A, B = centre(prod(Rref), Rref["d"], Rref["s"], Rref["w"], C.nD, C.nS)
        sd = Mref.std(0).clamp_min(1e-9)
        out = [Mref / sd]
        for Rq in Rq_list:
            out.append((prod(Rq) - A[Rq["d"]] - B[Rq["s"]]) * Rq["seen"][:, None] / sd)
        return out

    def fit(M, R, lam):
        b = torch.zeros(M.shape[1], dtype=F64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([b], lr=1.0, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-12,
                                history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            eta = R["off"] + M @ b
            l = (torch.exp(eta) - R["y"] * eta).sum() + 0.5 * lam * (b @ b)
            l.backward()
            return l
        opt.step(closure)
        return b.detach()

    Rfit, Rval, Rtr, Rho = P.rows(C.fit_idx), P.rows(C.val_idx), P.rows(C.tr), P.rows(C.ho)
    Mf, Mv = design(Rfit, [Rval])
    vd = {}
    for lam in GLM_GRID:
        b = fit(Mf, Rfit, lam)
        vd[lam] = deviance(Rval["y"].cpu().numpy(), torch.exp(Rval["off"] + Mv @ b).cpu().numpy())
    del Mf, Mv
    lam_s = min(vd, key=vd.get)
    Mt, Mh = design(Rtr, [Rho])
    b = fit(Mt, Rtr, lam_s)
    p = torch.exp(Rho["off"] + Mh @ b).cpu().numpy()
    del Mt, Mh
    torch.cuda.empty_cache() if dev.type == "cuda" else None
    return dict(lam=lam_s, preds=[p])


def boot(C, y, base, preds, thr=0.5):
    dh = C.d[C.ho]
    u0 = np.bincount(dh, unit_dev(y, base), C.nD)
    us = [np.bincount(dh, unit_dev(y, p), C.nD) for p in preds]
    W = np.random.default_rng(SEED + 9).multinomial(C.nD, np.full(C.nD, 1 / C.nD), size=B_DRAWS).astype(float)
    b0 = W @ u0
    bs = np.mean([100 * (W @ u - b0) / b0 for u in us], axis=0)
    obs = float(np.mean([100 * (u.sum() - u0.sum()) / u0.sum() for u in us]))
    return dict(pct=obs, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_not_better=float(np.mean(bs >= 0)),
                p_below=float(np.mean(bs > -thr)))


def load(root, city, event, dev):
    C = City(root, city, event, dev)
    c, _ = build_cells(root, city, event, 20.0)
    return C, c["peak"].to_numpy().astype(float), c["log_ratio"].to_numpy().astype(float)


def run_city(root, city, event, dev):
    t0 = time.time()
    C, peak, lr = load(root, city, event, dev)
    P = Pipe(C, C.y, peak, lr)
    d2c = deviance(C.y[C.ho], np.exp(np.log(C.km[C.ho]) + P.eta[C.ho]))
    if event == "brake_A":
        gap = 100 * (d2c - C.frozen) / C.frozen
        frz = f"frozen {C.frozen:,.1f}; difference {gap:+.3f}%"
        if abs(gap) > 0.1:
            raise SystemExit(f"STOP: 2c base does not reproduce the frozen deviance ({frz})")
    else:
        frz = "B uses the frozen A penalties"
    log(f"{city} ({event}): 2c held-out deviance {d2c:,.1f} ({frz})")
    F = fit_mlp(P, SEEDS)
    b = boot(C, C.y[C.ho], F["base"], F["preds"])
    G = fit_glm(P)
    g = boot(C, C.y[C.ho], F["base"], G["preds"])
    ck = F["checks"].mean()
    out = root / "results" / "phase4"
    tag = f"4c_{city}_{event}"
    F["S"].to_csv(out / f"{tag}_selection.csv", index=False)
    F["checks"].to_csv(out / f"{tag}_centring.csv", index=False)
    pd.DataFrame([dict(city=city, event=event, method="MLP v3", lam=F["lam"], blocks=F["blocks"], dev_2c=d2c, **b),
                  dict(city=city, event=event, method="GLM ridge", lam=G["lam"], blocks=np.nan, dev_2c=d2c, **g)]
                 ).to_csv(out / f"{tag}_heldout.csv", index=False)
    seen_c = P.seen[C.s[C.ho]]
    lines = [f"{city.upper()}  (event {event}; 2c held-out deviance {d2c:,.1f}, {frz})",
             f"  MLP v3 (primary):     {b['pct']:+.2f}%  [{b['lo']:+.2f}, {b['hi']:+.2f}]  P(not better) {b['p_not_better']:.3f}  "
             f"P(gain < 0.5%) {b['p_below']:.3f}   (lam_h={F['lam']:g}, blocks={F['blocks']}"
             + ("; blocks = 0: no interaction chosen" if F["blocks"] == 0 else "") + ")",
             f"  GLM ridge (secondary): {g['pct']:+.2f}%  [{g['lo']:+.2f}, {g['hi']:+.2f}]  P(not better) {g['p_not_better']:.3f}   "
             f"(ridge {G['lam']:g})",
             f"  centring check: sd(h) {ck.sd_h:.4f}, max |driver mean| {ck.max_drv_mean:.2e}, max |segment mean| {ck.max_seg_mean:.2e}; "
             f"sd(h) held-out {ck.sd_h_heldout:.4f}; held-out cells on seen segments {seen_c.mean():.1%} "
             f"(km {np.average(seen_c, weights=C.km[C.ho]):.1%})",
             f"  meets the 0.5% criterion (MLP v3): {'YES' if b['pct'] <= -0.5 else 'no'}",
             f"  done in {(time.time() - t0) / 60:.1f} min"]
    return lines, b["pct"]


def oracle_dev(C, ys, h):
    """2c refitted with the true planted term as a known offset (exposure km * exp(h)); held-out deviance."""
    km0 = C.km
    try:
        C.km = km0 * np.exp(h)
        m = fit_2c(C, C.tensors(C.tr, ys))
        with torch.no_grad():
            p = torch.exp(m.eta(C.tensors(C.ho, ys))).cpu().numpy()
    finally:
        C.km = km0
    return deviance(ys[C.ho], p)


def run_controls(root, city, dev):
    t0 = time.time()
    C, peak, lr = load(root, city, "brake_A", dev)
    allidx = np.arange(len(C.y))
    real = fit_2c(C, C.tensors(allidx))
    with torch.no_grad():
        Ta = C.tensors(allidx)
        eta = (real.eta(Ta) - Ta["off"]).cpu().numpy()
    P0 = Pipe(C, C.y, peak, lr)                          # descriptors (no outcomes used)
    X = C.XT.cpu().numpy()
    tD = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731

    def planted(raw):
        h, _, _ = centre(torch.as_tensor(raw, dtype=F64, device=dev), tD(C.d), tD(C.s),
                         torch.as_tensor(C.km, dtype=F64, device=dev), C.nD, C.nS)
        h = h.cpu().numpy()
        return h / h.std()
    lin = planted(zs(P0.drv_major)[C.d] * X[C.s, C.names.index("signal_any")])
    nl = planted(np.tanh(2 * zs(P0.drv_lratio))[C.d] * (X[C.s, C.names.index("log_aadt")] > 1.0))
    del P0
    rows, lines = [], [f"{city.upper()}  controls (definition A; data simulated from the fitted 2c model; 1 seed)"]
    for j, (label, h, kappa) in enumerate((("linear 0.5", lin, 0.5), ("linear 0.3", lin, 0.3),
                                           ("nonlinear 0.5", nl, 0.5), ("no interaction", lin, 0.0))):
        rng = np.random.default_rng(SEED + 90_000 + j)
        ys = rng.poisson(C.km * np.exp(np.clip(eta + kappa * h, -30, 15))).astype(float)
        P = Pipe(C, ys, peak, lr)
        F = fit_mlp(P, (0,))
        b = boot(C, ys[C.ho], F["base"], F["preds"])
        G = fit_glm(P)
        g = boot(C, ys[C.ho], F["base"], G["preds"])
        d0 = deviance(ys[C.ho], F["base"])
        ora = 100 * (oracle_dev(C, ys, kappa * h) - d0) / d0 if kappa > 0 else 0.0
        if kappa == 0:
            ok = b["pct"] > -0.5
        elif label == "linear 0.5":
            ok = None if ora > -0.5 else (b["pct"] <= -0.5)
        else:
            ok = "power"
        rows.append(dict(city=city, control=label, oracle_pct=ora, mlp_pct=b["pct"], mlp_lo=b["lo"], mlp_hi=b["hi"],
                         mlp_lam=F["lam"], mlp_blocks=F["blocks"], glm_pct=g["pct"], glm_lo=g["lo"], glm_hi=g["hi"],
                         glm_lam=G["lam"], status=ok))
        st = {True: "PASS", False: "FAIL", None: "NOT INFORMATIVE (oracle < 0.5%)", "power": "power (reported)"}[ok]
        lines.append(f"  {label:<15} oracle {ora:+.2f}% | MLP v3 {b['pct']:+.2f}% [{b['lo']:+.2f}, {b['hi']:+.2f}] "
                     f"(lam_h={F['lam']:g}, blocks={F['blocks']}) | GLM {g['pct']:+.2f}% [{g['lo']:+.2f}, {g['hi']:+.2f}] -> {st}")
        log(f"  {city}: control '{label}' done")
    pd.DataFrame(rows).to_csv(root / "results" / "phase4" / f"4c_{city}_controls.csv", index=False)
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B"])
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    root, dev = Path(a.root), torch.device(a.device)
    log(f"device: {dev}  (phase 4c version 3)")
    out = root / "results" / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    rep = ["phase 4c VERSION 3 (last attempt; registered before running)", ""]
    if a.controls:
        allrows = []
        for city in a.cities:
            lines, rows = run_controls(root, city, dev)
            print("\n".join(lines), flush=True)
            rep += lines + [""]
            allrows += rows
        R = pd.DataFrame(allrows)
        neg = R[R.control == "no interaction"].status
        lin = R[R.control == "linear 0.5"].status
        n_inf = int(lin.notna().sum())
        n_pass = int((lin == True).sum())  # noqa: E712
        ok = bool((neg == True).all()) and n_pass >= 2  # noqa: E712
        rep.append(f"RULE: negative control passed in {int((neg == True).sum())} of {len(neg)} cities; "  # noqa: E712
                   f"linear-0.5 found in {n_pass} of {n_inf} informative cities -> "
                   + ("MET: run definition A and B on real data" if ok else
                      "NOT MET: 4c CLOSED as 'insufficient power; additive model not falsified' (no real-data run)"))
        print(rep[-1], flush=True)
        f = out / "phase4c_controls_report.txt"
    else:
        pcts = []
        for city in a.cities:
            lines, p = run_city(root, city, a.event, dev)
            print("\n".join(lines), flush=True)
            rep += lines + [""]
            pcts.append(p)
        n = sum(p <= -0.5 for p in pcts)
        rep.append(f"CRITERION ({a.event}, MLP v3): {n} of {len(pcts)} cities improve by >= 0.5% -> "
                   + ("interaction present" if n >= 2 else "the additive model is sufficient"))
        print(rep[-1], flush=True)
        f = out / f"phase4c_report_{a.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
