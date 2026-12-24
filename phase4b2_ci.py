"""
Phase 4b-2 - uncertainty of the 4b gain: 95% intervals by a bootstrap over DRIVERS (2,000 draws),
the same method as 4a-2. Development data only; nothing frozen is changed; the 4b criterion is NOT re-decided here.

For each city and event it repeats the final 4b fits exactly (wd and rounds read from results/phase4/4b_*_heldout.csv,
same seeds), checks that the held-out deviances reproduce the 4b run (GPU sums can differ in the last digits;
tolerance 0.1%), saves the held-out predictions and computes
  * the mean-over-seeds change against 2c (the registered quantity) with its interval and P(not better),
  * the same for the 3-seed ensemble (reported only).

Usage (from D:\\hiwa\\IOT02):
    python phase4b2_ci.py                   # definition A
    python phase4b2_ci.py --event brake_B
Outputs: results\\phase4\\4b2_*
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase4b_gnn import ROOT, CITIES, SEED, SEEDS, City, fit_2c, run_rounds, log
from models.akm import deviance

B_DRAWS = 2000


def unit_dev(y, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / m), 0.0)
    return 2 * (t - (y - m))


def run_city(root, city, event, dev):
    t0 = time.time()
    out = root / "results" / "phase4"
    H = pd.read_csv(out / f"4b_{city}_{event}_heldout.csv")
    wd, rr = float(H.wd.iloc[0]), int(H.rounds.iloc[0])
    C = City(root, city, event, dev)
    Ttr, Tho = C.tensors(C.tr), C.tensors(C.ho)
    base = fit_2c(C, Ttr)
    yh = C.y[C.ho]
    preds = {"2c": base.predict(Tho)}
    for sd in SEEDS:
        m, _ = run_rounds(C, base, Ttr, wd, sd, rr)
        preds[f"gnn_s{sd}"] = m.predict(Tho)
    preds["gnn_ens"] = np.mean([preds[f"gnn_s{sd}"] for sd in SEEDS], axis=0)
    # reproduction check against the 4b run
    d2c = deviance(yh, preds["2c"])
    chk = [100 * abs(d2c - H.dev_2c.iloc[0]) / H.dev_2c.iloc[0]]
    for sd in SEEDS:
        chk.append(100 * abs(deviance(yh, preds[f"gnn_s{sd}"]) - H.loc[H.seed == sd, "dev_gnn"].iloc[0])
                   / H.loc[H.seed == sd, "dev_gnn"].iloc[0])
    worst = max(chk)
    log(f"{city} ({event}): wd={wd:g}, rounds={rr}; reproduction of 4b deviances: worst difference {worst:.3f}% "
        f"-> {'OK' if worst <= 0.1 else 'CHECK FAILED (> 0.1%)'}")

    nD = C.nD
    dh = C.d[C.ho]
    ud = {k: np.bincount(dh, unit_dev(yh, p), nD) for k, p in preds.items()}
    W = np.random.default_rng(SEED + 9).multinomial(nD, np.full(nD, 1 / nD), size=B_DRAWS).astype(float)
    b2c = W @ ud["2c"]
    pct = lambda k: 100 * (W @ ud[k] - b2c) / b2c  # noqa: E731
    bs_mean = np.mean([pct(f"gnn_s{sd}") for sd in SEEDS], axis=0)
    bs_ens = pct("gnn_ens")
    obs_mean = float(np.mean([100 * (ud[f"gnn_s{sd}"].sum() - ud["2c"].sum()) / ud["2c"].sum() for sd in SEEDS]))
    obs_ens = 100 * (ud["gnn_ens"].sum() - ud["2c"].sum()) / ud["2c"].sum()
    rows = []
    for name, o, bs in (("mean over seeds (registered)", obs_mean, bs_mean), ("3-seed ensemble (reported only)", obs_ens, bs_ens)):
        rows.append(dict(city=city, event=event, quantity=name, pct=o, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         p_not_better=float(np.mean(bs >= 0)), p_not_1pct=float(np.mean(bs > -1.0)), wd=wd, rounds=rr,
                         repro_worst_pct=worst))
    R = pd.DataFrame(rows)
    R.to_csv(out / f"4b2_{city}_{event}_ci.csv", index=False)
    pd.DataFrame({"y": yh, "km": C.km[C.ho], "driver": dh, "segment": C.s[C.ho], **{f"m_{k}": v for k, v in preds.items()}}
                 ).to_csv(out / f"4b2_{city}_{event}_heldout_predictions.csv.gz", index=False)
    lines = [f"{city.upper()}  (event {event}; GNN wd={wd:g}, rounds={rr}; 95% CI by driver bootstrap, {B_DRAWS} draws; "
             f"reproduction of 4b worst difference {worst:.3f}%)"]
    for r in R.itertuples():
        lines.append(f"  {r.quantity:<32} {r.pct:+.2f}%  [{r.lo:+.2f}, {r.hi:+.2f}]  P(not better) {r.p_not_better:.3f}  "
                     f"P(gain < 1%) {r.p_not_1pct:.3f}")
    lines.append(f"  done in {(time.time() - t0) / 60:.1f} min")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cities", nargs="+", default=CITIES)
    ap.add_argument("--event", default="brake_A", choices=["brake_A", "brake_B"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    root, dev = Path(a.root), torch.device(a.device)
    log(f"device: {dev}")
    rep = ["note: intervals describe sampling uncertainty over drivers only; they do not include the selection of wd and "
           "rounds on the internal validation cells. The registered 4b decision (phase4b_decision.txt) is not changed here.", ""]
    for city in a.cities:
        lines = run_city(root, city, a.event, dev)
        print("\n".join(lines), flush=True)
        rep += lines + [""]
    f = root / "results" / "phase4" / f"phase4b2_report_{a.event}.txt"
    f.write_text("\n".join(rep), encoding="utf-8")
    log(f"done. report: {f}")


if __name__ == "__main__":
    main()
