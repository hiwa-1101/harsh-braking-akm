"""
H4d step 2 - REGISTER the H4d plan (sha256 + time), check the lock, open the locked conflict counts ONCE, run the test.
Philadelphia only (PennDOT collision type); FARS is not used (fatal crashes are rarely conflict-type and too few).

Label (registered): CONFIRMATORY, registered AFTER the all-crash final test (H4a-H4c, 2026-12-23) and BEFORE any analysis
of 2020-2022 crashes by collision type. The 2020-2022 raw files were on disk throughout; no code read them by collision
type before this test. Conflict crashes are a large part of all crashes, so H4d is not independent of the all-crash test;
it is a risky prediction because H4b (all crashes beyond OSM) was not supported.
A second run refuses to start unless --force (recorded as RERUN).
Usage (from D:\\hiwa\\IOT02):   python h4d_lock.py   (once, first)   then   python h4d_test.py
Outputs: results\\step4\\h4d_report.txt, h4d_results.csv, h4d_plan.json, plan_registry.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from step3a_dev_select import segment_scores, controls, micro_controls, z
from step3c_final_test import recal_ll
from eval.crashmodel import nb_fit

ROOT = Path(r"D:\hiwa\IOT02")
SEED = 2026

PLAN = {
    "title": "H4d - braking-derived road effect and CONFLICT-type crashes beyond the infrastructure model",
    "label": "confirmatory; registered after the all-crash final test and before any analysis of 2020-2022 crashes by collision type",
    "mechanism": "harsh braking is a precursor of vehicle-vehicle conflicts; H4b (all crashes) failed because ~1/3 of crashes "
                 "(pedestrian, fixed object, head-on, non-collision) are not braking conflicts (development evidence, step 3e)",
    "data": {"test": "Philadelphia PennDOT 2020-2022, CRN-deduplicated, snapped <= 20 m, driven city segments",
             "development": "same rule, 2016-2019", "conflict": "COLLISION_TYPE 1 rear-end, 4 angle, 5 sideswipe same direction",
             "other": "all other codes, unknown included"},
    "road_score": "psi_2c (phase 2c; identical code path to the final test of step 3c)",
    "models": {"M1": "C0 + OSM infrastructure features (C1)", "M5": "C1 + psi_2c", "M2": "C0 + psi_2c", "M3": "C0 + road_only",
               "fitting": "NB2; slopes and dispersion from development crashes of the same type; intercept re-estimated on test"},
    "primary": {"statistic": "dLL(M5 - M1) on conflict crashes 2020-2022",
                "accept_if": "dLL > 0 and 95% spatial-block-bootstrap interval above 0, for BOTH braking definitions A and B"},
    "contrast": {"statistic": "per-crash gain: dLL_conflict(M5 - M1) / n_conflict - dLL_other(M5 - M1) / n_other",
                 "accept_if": "> 0 with 95% interval above 0 for BOTH A and B",
                 "role": "mechanism specificity; H4d is 'supported' if the primary rule holds, 'supported and type-specific' if both hold"},
    "also_reported": ["dLL(M5 - M1) on other-type crashes", "dLL(M2 - M3) on conflict crashes (H4a-type)"],
    "bootstrap": {"type": "spatial block, 0.02-degree tiles", "replicates": 1000, "seed": SEED},
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def slopes(X, y):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    mu[0], sd[0] = 0.0, 1.0
    Xs = (X - mu) / sd
    fm = nb_fit(y, Xs)
    return Xs[:, 1:] @ fm["coef"][1:], fm["alpha"]


def run(df, rng, nboot):
    C0 = controls(df)
    C1 = np.column_stack([C0, micro_controls(df)])
    D = {"M1": C1, "M5": np.column_stack([C1, z(df["psi_2c"])]), "M2": np.column_stack([C0, z(df["psi_2c"])]),
         "M3": np.column_stack([C0, z(df["road_only"])])}
    fits = {}
    for kind in ("conflict", "other"):
        yd = df[f"{kind}_dev"].to_numpy(float)
        for m, X in D.items():
            fits[(kind, m)] = slopes(X, yd)

    def stats(idx):
        r = {}
        for kind in ("conflict", "other"):
            yt = df[f"{kind}_test"].to_numpy(float)[idx]
            ll = {m: recal_ll(yt, fits[(kind, m)][0][idx], fits[(kind, m)][1])[0] for m in D}
            r[f"dLL_M5_M1_{kind}"] = ll["M5"] - ll["M1"]
            r[f"dLL_M2_M3_{kind}"] = ll["M2"] - ll["M3"]
            r[f"n_{kind}"] = yt.sum()
        r["contrast_per_crash"] = r["dLL_M5_M1_conflict"] / max(r["n_conflict"], 1) - r["dLL_M5_M1_other"] / max(r["n_other"], 1)
        return r

    full = stats(np.arange(len(df)))
    tiles = (np.floor(df["mid_lon"] / 0.02).astype(int).astype(str) + "_" + np.floor(df["mid_lat"] / 0.02).astype(int).astype(str)).to_numpy()
    ut = np.unique(tiles)
    by = {t: np.where(tiles == t)[0] for t in ut}
    B = pd.DataFrame([stats(np.concatenate([by[t] for t in rng.choice(ut, len(ut), replace=True)])) for _ in range(nboot)])
    ci = {k: (float(np.nanpercentile(B[k], 2.5)), float(np.nanpercentile(B[k], 97.5))) for k in B.columns}
    return full, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "step4"
    report_f, registry = out / "h4d_report.txt", out / "plan_registry.txt"
    if report_f.exists() and not a.force:
        sys.exit("H4d has already been run (results\\step4\\h4d_report.txt exists). It is run once.")

    # 1. register the plan BEFORE opening the locked counts
    plan_f = out / "h4d_plan.json"
    plan_f.write_text(json.dumps(PLAN, indent=2, ensure_ascii=False), encoding="utf-8")
    ph, sh = sha256_file(plan_f), sha256_file(Path(__file__))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with open(registry, "a", encoding="utf-8") as f:
        f.write(f"{'RERUN ' if a.force else ''}H4d PLAN REGISTERED {stamp}  plan sha256 {ph}  script sha256 {sh}\n")
    log(f"H4d plan registered: sha256 {ph[:16]}..., script sha256 {sh[:16]}...")

    # 2. lock check
    lockdir = out / "locked_test"
    lock = json.loads((lockdir / "lock.json").read_text())
    name = "philadelphia_conflict_test.csv"
    if sha256_file(lockdir / name) != lock[name]["sha256"]:
        sys.exit(f"LOCK CHECK FAILED for {name}. Test not run.")
    with open(registry, "a", encoding="utf-8") as f:
        f.write(f"LOCK CHECK OK {time.strftime('%Y-%m-%d %H:%M:%S %z')}  file {name}\nTEST DATA OPENED {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n")
    log("lock check passed; opening the locked conflict counts")

    # 3. the test
    seg = pd.read_csv(root / "results" / "phase1" / "philadelphia_segments.csv.gz", dtype={"segment": "string"}, low_memory=False)
    keep = ["segment", "length", "aadt", "highway", "mid_lon", "mid_lat", "in_phl_city"]
    micro = pd.read_csv(root / "results" / "phase2c" / "philadelphia_segment_features.csv", dtype={"segment": "string"})
    dev = pd.read_csv(out / "philadelphia_conflict_dev.csv", dtype={"segment": "string"})
    test = pd.read_csv(lockdir / name, dtype={"segment": "string"})
    rng = np.random.default_rng(SEED)
    rows, lines = [], [f"H4d (confirmatory), plan sha256 {ph}", f"registered {stamp}", PLAN["label"], ""]
    verdict = {}
    for ev in ("brake_A", "brake_B"):
        sc, _ = segment_scores(root, "philadelphia", ev)
        df = (sc.merge(seg[keep], on="segment", how="left").merge(micro, on="segment", how="left")
              .merge(dev, on="segment", how="left").merge(test, on="segment", how="left"))
        df = df[(df["in_phl_city"] == 1) & df["length"].notna()].reset_index(drop=True)
        for c in ("conflict_dev", "other_dev", "conflict_test", "other_test"):
            df[c] = df[c].fillna(0)
        full, ci = run(df, rng, PLAN["bootstrap"]["replicates"])
        p_ok = full["dLL_M5_M1_conflict"] > 0 and ci["dLL_M5_M1_conflict"][0] > 0
        c_ok = full["contrast_per_crash"] > 0 and ci["contrast_per_crash"][0] > 0
        verdict[ev] = (p_ok, c_ok)
        rows.append(dict(event=ev, n_segments=len(df), **full, **{f"{k}_lo": v[0] for k, v in ci.items()},
                         **{f"{k}_hi": v[1] for k, v in ci.items()}))
        f = lambda k: f"{full[k]:+.1f} [{ci[k][0]:+.1f}, {ci[k][1]:+.1f}]"  # noqa: E731
        lines += [f"{ev}: {len(df):,} segments; test crashes: conflict {int(full['n_conflict']):,}, other {int(full['n_other']):,}",
                  f"  PRIMARY  conflict crashes, OSM + psi vs OSM: dLL {f('dLL_M5_M1_conflict')} -> {'met' if p_ok else 'not met'}",
                  f"  CONTRAST per-crash gain conflict - other: {full['contrast_per_crash']:+.5f} "
                  f"[{ci['contrast_per_crash'][0]:+.5f}, {ci['contrast_per_crash'][1]:+.5f}] -> {'met' if c_ok else 'not met'}",
                  f"  also: other crashes, OSM + psi vs OSM: dLL {f('dLL_M5_M1_other')}",
                  f"  also: conflict crashes, psi_2c vs road_only (H4a-type): dLL {f('dLL_M2_M3_conflict')}", ""]
        log(f"{ev} done")
    prim = all(v[0] for v in verdict.values())
    cont = all(v[1] for v in verdict.values())
    lines.append("H4d VERDICT: " + ("SUPPORTED AND TYPE-SPECIFIC" if prim and cont else "SUPPORTED" if prim else "NOT SUPPORTED")
                 + f" (primary {'met' if prim else 'not met'} for A and B; contrast {'met' if cont else 'not met'} for A and B)")
    pd.DataFrame(rows).to_csv(out / "h4d_results.csv", index=False)
    report_f.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    with open(registry, "a", encoding="utf-8") as fh:
        fh.write(f"H4d REPORT WRITTEN {time.strftime('%Y-%m-%d %H:%M:%S %z')}  sha256 {sha256_file(report_f)}\n")


if __name__ == "__main__":
    main()
