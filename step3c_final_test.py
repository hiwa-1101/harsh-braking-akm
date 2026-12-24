"""
Step 3c - REGISTER the analysis plan, then open the locked test crashes ONCE and run the final test.

Order of operations (all logged with time and sha256):
  1. write results\\step3\\analysis_plan.json (hypotheses, models, criteria, seeds) and its sha256,
     plus the sha256 of this script, to results\\step3\\plan_registry.txt
  2. check the locked test files against results\\step1\\locked_test\\lock.json (abort on any mismatch)
  3. run the test; write results\\step3\\final_test_report.txt and final_test.csv
A second run refuses to start unless --force is given; a forced run is written to the registry as RERUN.

Design (fixed in the plan): road scores come from braking only. Crash-model slopes are fitted on the
development crashes (Philadelphia 2016-19 all crashes; FARS 2017-19), then applied to the test crashes
(Philadelphia 2020-22; FARS 2020-22) with only the intercept re-estimated on the test data (the level of
crashes changed after 2020). Uncertainty: spatial block bootstrap over 0.02-degree tiles.

Usage (from D:\\hiwa\\IOT02):   python step3c_final_test.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import spearmanr

from step3a_dev_select import segment_scores, controls, micro_controls, z
from eval.crashmodel import nb_fit

ROOT = Path(r"D:\hiwa\IOT02")
SEED = 2026

PLAN = {
    "title": "Driver vs road decomposition of harsh braking - final prospective test (hypothesis 4)",
    "data": {
        "driving": "CityTrek-14K trips Jul 2017 - Mar 2019 (Philadelphia Jul 2017 - Aug 2018)",
        "development_crashes": "Philadelphia police-reported 2016-2019 (city); FARS fatal 2017-2019 (study boxes)",
        "test_crashes": "Philadelphia police-reported 2020-2022 (city); FARS fatal 2020-2022 (study boxes); "
                        "locked since step 1, counts per driven segment only (no year inside the locked files)",
    },
    "braking_definitions": {"primary": "A (>= 10 km/h drop in 1 s)", "main_sensitivity": "B (>= 18 km/h drop in 2 s)"},
    "road_scores": {
        "psi_2c": "phase-2c road effect: Poisson two-way model, features+network empirical-Bayes prior (PRIMARY, chosen on development data by a rule written before selection)",
        "road_only": "same prior and shrinkage, driver effects held at zero (fair competitor)",
        "raw": "log((events + 0.5) / km) per segment",
    },
    "crash_models": {
        "M0": "basic controls C0: log AADT + missing flag, log length, road class",
        "M1": "C0 + OSM infrastructure features (signals, stop, give-way, crossings, rail, junction size, sinuosity, max speed, lanes)",
        "M2": "C0 + psi_2c", "M3": "C0 + road_only", "M4": "C0 + raw", "M5": "C1 + psi_2c",
        "fitting": "negative binomial (NB2); slopes and dispersion from development crashes; intercept re-estimated on test crashes",
    },
    "hypotheses": {
        "H4a_primary": {
            "claim": "the driver-adjusted road effect predicts future crashes better than the same road model without driver adjustment",
            "data": "Philadelphia all crashes 2020-2022, all driven segments in the city",
            "statistic": "test log-likelihood of M2 minus M3 (dLL)",
            "accept_if": "dLL > 0 and the 95% spatial-block-bootstrap interval lies above 0, for BOTH definitions A and B",
            "also_reported": "controlled rank metric: Spearman correlation between each score and the test Pearson residuals of M0 "
                             "(crashes beyond what exposure and road class predict); difference psi_2c - road_only with 95% interval",
        },
        "H4a_secondary": {"data": "FARS fatal 2020-2022 in each city", "report": "dLL(M2 - M3) and dLL(M2 - M4) with 95% intervals; direction only, no acceptance rule"},
        "H4b_exploratory": {"statistic": "dLL(M5 - M1): does braking add beyond the infrastructure model", "report": "estimate and interval only"},
        "H4c_practical": {
            "statistic": "ratio (LL(M2) - LL(M0)) / (LL(M1) - LL(M0)) on the TEST crashes: the share of the out-of-sample log-likelihood gain "
                         "of a crash-trained infrastructure model that the braking-only score achieves without any crash data",
            "registered_expectation": ">= 0.5 in Philadelphia (development spatial cross-validation gave about 0.70-0.75)",
            "report": "ratio with 95% bootstrap interval; also the bootstrap sd of the M1 and M2 gains (stability)",
        },
    },
    "known_limitations_registered_in_advance": [
        "2020-2022 includes the COVID period; handled by re-estimating the intercept on test data",
        "the planned 2020-2021-only sensitivity analysis is not possible: locked files hold 2020-2022 totals without year",
        "Philadelphia 2022 crash counts are ~19% below 2021 (possible under-reporting)",
        "Memphis OSM traffic-control tags are sparse",
    ],
    "bootstrap": {"type": "spatial block, 0.02-degree tiles", "replicates_primary": 1000, "replicates_other": 300, "seed": SEED},
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def nb_ll_vec(y, mu, alpha):
    r = 1.0 / alpha
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))


def recal_ll(y, eta, alpha):
    """Best intercept for fixed slopes on the given data; returns total log-likelihood and fitted means."""
    r = 1.0 / alpha
    const = float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1)))  # does not depend on the intercept
    e = np.exp(np.clip(eta, -30, 30))

    def f(c):
        mu = np.exp(c) * e
        return -float(np.sum(r * np.log(r / (r + mu)) + y * np.log(np.maximum(mu, 1e-300) / (r + mu))))
    c = minimize_scalar(f, bounds=(-15, 15), method="bounded", options={"xatol": 1e-6}).x
    mu = np.exp(c) * e
    return const - f(c), mu


def design(df):
    C0 = controls(df)
    C1 = np.column_stack([C0, micro_controls(df)])
    s = {k: z(df[k]) for k in ("psi_2c", "road_only", "raw")}
    return {"M0": C0, "M1": C1, "M2": np.column_stack([C0, s["psi_2c"]]), "M3": np.column_stack([C0, s["road_only"]]),
            "M4": np.column_stack([C0, s["raw"]]), "M5": np.column_stack([C1, s["psi_2c"]])}


def run_set(df, dev_col, test_col, rng, nboot):
    yd, yt = df[dev_col].to_numpy(float), df[test_col].to_numpy(float)
    D = design(df)
    eta, alpha = {}, {}
    for m, X in D.items():
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd == 0] = 1.0
        mu[0], sd[0] = 0.0, 1.0
        Xs = (X - mu) / sd
        fm = nb_fit(yd, Xs)
        eta[m], alpha[m] = Xs[:, 1:] @ fm["coef"][1:], fm["alpha"]

    def stats(idx):
        ll, mu0 = {}, None
        for m in D:
            ll[m], mu = recal_ll(yt[idx], eta[m][idx], alpha[m])
            if m == "M0":
                mu0 = mu
        pres = (yt[idx] - mu0) / np.sqrt(mu0 + alpha["M0"] * mu0 ** 2)
        rho = {k: float(spearmanr(df[k].to_numpy()[idx], pres).statistic) for k in ("psi_2c", "road_only", "raw")}
        g1, g2 = ll["M1"] - ll["M0"], ll["M2"] - ll["M0"]
        return {"dLL_M2_M3": ll["M2"] - ll["M3"], "dLL_M2_M4": ll["M2"] - ll["M4"], "dLL_M5_M1": ll["M5"] - ll["M1"],
                "gain_M1": g1, "gain_M2": g2, "ratio_H4c": g2 / g1 if g1 > 0 else np.nan,
                "rho_psi": rho["psi_2c"], "rho_road_only": rho["road_only"], "rho_raw": rho["raw"],
                "d_rho_psi_road_only": rho["psi_2c"] - rho["road_only"]}

    full = stats(np.arange(len(df)))
    tiles = (np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str)).to_numpy()
    ut = np.unique(tiles)
    by = {t: np.where(tiles == t)[0] for t in ut}
    boots = [stats(np.concatenate([by[t] for t in rng.choice(ut, len(ut), replace=True)])) for _ in range(nboot)]
    B = pd.DataFrame(boots)
    ci = {k: (float(np.nanpercentile(B[k], 2.5)), float(np.nanpercentile(B[k], 97.5))) for k in B.columns}
    sd = {k: float(B[k].std()) for k in B.columns}
    return full, ci, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--force", action="store_true", help="allow a second run (recorded as RERUN)")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "step3"
    out.mkdir(parents=True, exist_ok=True)
    report_f = out / "final_test_report.txt"
    registry = out / "plan_registry.txt"
    if report_f.exists() and not a.force:
        sys.exit("The final test has already been run (results\\step3\\final_test_report.txt exists). It is run once.")

    # ---- 1. register the plan BEFORE touching the locked data
    plan_f = out / "analysis_plan.json"
    plan_f.write_text(json.dumps(PLAN, indent=2, ensure_ascii=False), encoding="utf-8")
    ph, sh = sha256_file(plan_f), sha256_file(Path(__file__))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with open(registry, "a", encoding="utf-8") as f:
        f.write(f"{'RERUN ' if a.force else ''}PLAN REGISTERED {stamp}  plan sha256 {ph}  script sha256 {sh}\n")
    log(f"plan registered: sha256 {ph[:16]}..., script sha256 {sh[:16]}...")

    # ---- 2. integrity check of the locked files
    lockdir = root / "results" / "step1" / "locked_test"
    lock = json.loads((lockdir / "lock.json").read_text())
    for name, meta in lock.items():
        got = sha256_file(lockdir / name)
        if got != meta["sha256"]:
            sys.exit(f"LOCK CHECK FAILED for {name}: file changed since step 1. Test not run.")
    with open(registry, "a", encoding="utf-8") as f:
        f.write(f"LOCK CHECK OK {time.strftime('%Y-%m-%d %H:%M:%S %z')}  files: {', '.join(lock)}\n")
        f.write(f"TEST DATA OPENED {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n")
    log("lock check passed; opening the test crashes")

    # ---- 3. the test
    rng = np.random.default_rng(SEED)
    rows, lines = [], [f"FINAL TEST (prospective), plan sha256 {ph}", f"registered {stamp}", ""]
    sets = [("philadelphia", "crashes_dev_all", "crashes_test_all", "in_phl_city", "all crashes, city", PLAN["bootstrap"]["replicates_primary"]),
            ("philadelphia", "fars_dev", "fars_test", "in_fars_box", "fatal FARS", PLAN["bootstrap"]["replicates_other"]),
            ("atlanta", "fars_dev", "fars_test", "in_fars_box", "fatal FARS", PLAN["bootstrap"]["replicates_other"]),
            ("memphis", "fars_dev", "fars_test", "in_fars_box", "fatal FARS", PLAN["bootstrap"]["replicates_other"])]
    cache = {}
    for city, dcol, tcol, flag, label, nb in sets:
        seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
        keep = [c for c in ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city", "in_fars_box"] if c in seg]
        dev = pd.read_csv(root / "results" / "step1" / f"{city}_segment_crashes_dev.csv", dtype={"segment": "string"})
        micro = pd.read_csv(root / "results" / "phase2c" / f"{city}_segment_features.csv", dtype={"segment": "string"})
        tname = f"{city}_crashes_test_all.csv" if tcol == "crashes_test_all" else f"{city}_fars_test.csv"
        test = pd.read_csv(lockdir / tname, dtype={"segment": "string"})
        for ev in ("brake_A", "brake_B"):
            t0 = time.time()
            if (city, ev) not in cache:
                cache[(city, ev)] = segment_scores(root, city, ev)[0]
            sc = cache[(city, ev)]
            df = (sc.merge(seg[keep], on="segment", how="left").merge(dev, on="segment", how="left")
                  .merge(micro, on="segment", how="left").merge(test, on="segment", how="left"))
            df = df[(df[flag] == 1) & df["length"].notna()].reset_index(drop=True)
            df[[dcol, tcol]] = df[[dcol, tcol]].fillna(0)
            full, ci, sd = run_set(df, dcol, tcol, rng, nb)
            rows.append({"city": city, "crashes": label, "event": ev, "n": len(df), "dev_crashes": int(df[dcol].sum()),
                         "test_crashes": int(df[tcol].sum()), **full, **{f"{k}_lo": v[0] for k, v in ci.items()},
                         **{f"{k}_hi": v[1] for k, v in ci.items()}, "sd_gain_M1": sd["gain_M1"], "sd_gain_M2": sd["gain_M2"]})
            f = lambda k: f"{full[k]:+.1f} [{ci[k][0]:+.1f}, {ci[k][1]:+.1f}]"  # noqa: E731
            g = lambda k: f"{full[k]:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]"  # noqa: E731
            lines += [f"{city.upper()} | {label} | {ev}: n={len(df):,} segments, dev crashes {int(df[dcol].sum()):,}, test crashes {int(df[tcol].sum()):,} ({nb} bootstrap)",
                      f"    H4a  dLL psi_2c - road_only: {f('dLL_M2_M3')}   |  dLL psi_2c - raw: {f('dLL_M2_M4')}",
                      f"    H4a  controlled rank (Spearman with test Pearson residuals of M0): psi_2c {full['rho_psi']:+.3f}, road_only {full['rho_road_only']:+.3f}, "
                      f"raw {full['rho_raw']:+.3f}; difference psi_2c - road_only {g('d_rho_psi_road_only')}",
                      f"    H4b  dLL (OSM + psi_2c) - OSM: {f('dLL_M5_M1')}",
                      f"    H4c  out-of-sample log-likelihood gain over M0: OSM model trained on crashes {f('gain_M1')} (bootstrap sd {sd['gain_M1']:.1f}); "
                      f"braking-only psi_2c {f('gain_M2')} (bootstrap sd {sd['gain_M2']:.1f})",
                      f"    H4c  ratio of the out-of-sample dLL gains (psi_2c / crash-trained OSM model): {g('ratio_H4c')}"]
            print("\n".join(lines[-6:]), flush=True)
            log(f"{city} {label} {ev} done in {(time.time() - t0) / 60:.1f} min")

    R = pd.DataFrame(rows)
    R.to_csv(out / "final_test.csv", index=False)
    prim = R[(R.city == "philadelphia") & (R.crashes == "all crashes, city")]
    ok = all((r.dLL_M2_M3 > 0) and (r.dLL_M2_M3_lo > 0) for r in prim.itertuples())
    lines += ["", "VERDICT H4a (primary, registered rule: dLL > 0 and 95% interval above 0 for both A and B): "
              + ("SUPPORTED" if ok else "NOT SUPPORTED")]
    for r in prim.itertuples():
        lines.append(f"    {r.event}: dLL {r.dLL_M2_M3:+.1f} [{r.dLL_M2_M3_lo:+.1f}, {r.dLL_M2_M3_hi:+.1f}]")
    report_f.write_text("\n".join(lines), encoding="utf-8")
    with open(registry, "a", encoding="utf-8") as fh:
        fh.write(f"TEST FINISHED {time.strftime('%Y-%m-%d %H:%M:%S %z')}  report sha256 {sha256_file(report_f)}\n")
    print("\n".join(lines[-3:]))
    log(f"done. report: {report_f}")


if __name__ == "__main__":
    main()
