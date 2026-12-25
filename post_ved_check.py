"""
Command 212 - one check AFTER the registered VED test (post hoc; it cannot change the registered decisions)

Question: in 9.9% of the seconds the speed of the second before was used again, because no newer reading was near. The next
step then covers about two seconds and can look like a harsh brake. Do V1, V2 and V3 survive without such steps?

  1  repeats the registered analysis from the saved trip table and compares every line with the registered report
  2  harsh brakes per km in the four cities
  3  reads VED again; a reused speed is treated as missing when brakes are counted (distances stay as they were)

READING RULE, written before running: the result is called robust if V1, V2 and V3 all meet the registered pass marks for
A and B. If not, the claim that fails is reported as sensitive to the recording gaps. Either way it is reported.

Changes nothing in results\\ved.   Usage (from D:\\hiwa\\IOT02):   python post_ved_check.py
Writes results\\ved_post\\post_ved_report.txt
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import ved_test as V

root = Path(__file__).resolve().parent
ved, out = root / "results" / "ved", root / "results" / "ved_post"
EVENT_LINE = "    s, _ = add_events(s) "


def reader_without_reused_speeds():
    """The registered read_week with one step changed, so nothing else can differ."""
    lines = inspect.getsource(V.read_week).splitlines()
    at = [i for i, x in enumerate(lines) if x.startswith(EVENT_LINE)]
    if len(at) != 1:
        sys.exit("read_week is not the registered one.")
    lines[at[0]:at[0] + 1] = [
        "    again = np.r_[False, known[1:] & (j[1:] == j[:-1])]",
        "    s['velocity_kmh'] = np.where(again, np.nan, v)",
        "    s, _ = add_events(s)",
        "    s['velocity_kmh'] = v",
    ]
    space = dict(vars(V))
    exec("\n".join(lines), space)  # noqa: S102
    return space["read_week"]


def main():
    registered = (ved / "ved_confirmatory_report.txt").read_text(encoding="utf-8")
    if "finished" not in registered:
        sys.exit("The registered test is not finished.")
    changed = [Path(f).name for f, h in json.loads((ved / "freeze.json").read_text(encoding="utf-8"))["files"].items() if not Path(f).exists() or V.sha(f) != h]
    if changed:
        sys.exit(f"Not the registered files: {changed}")
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "post_ved_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say(f"POST HOC CHECK AFTER THE REGISTERED VED TEST ({V.NOW()}). The registered decisions do not change.")
    table = pd.read_csv(ved / "frozen_annarbor.csv", dtype={"segment": "string"})
    ids = {"driver_id": "string", "trip_id": "string", "segment": "string"}
    t = pd.read_csv(ved / "ved_trip_segment.csv.gz", dtype=ids, float_precision="round_trip")
    D, s = V.as_data(t, table)
    rate = {ev: s[f"rate_{ev}"].to_numpy() for ev in V.EVENTS}

    say("\n===== 1. SAME ANALYSIS AGAIN =====")
    start = len(lines)
    V.analyse(D, rate, say)
    new = [x for x in lines[start:] if x.strip()]
    same = sum(x in registered.splitlines() for x in new)
    say(f"   lines equal to the registered report: {same} of {len(new)}")

    say("\n===== 2. HARSH BRAKES PER KM =====")
    for c in V.CITIES:
        K = V.load(root, c)
        say(f"   {c:<13} A {K['y']['brake_A'].sum() / K['km'].sum():.3f}   B {K['y']['brake_B'].sum() / K['km'].sum():.3f}   ({K['km'].sum():,.0f} km)")
    say(f"   {'ann arbor':<13} A {t['brake_A'].sum() / D['km'].sum():.3f}   B {t['brake_B'].sum() / D['km'].sum():.3f}   ({D['km'].sum():,.0f} km)")

    say("\n===== 3. WITHOUT REUSED SPEEDS =====")
    V.read_week = reader_without_reused_speeds()
    files = sorted((root / "raw" / "ved").rglob("VED_*week*.csv"))
    u = V.read_ved(root, files, table, say)
    for ev in V.EVENTS:
        say(f"   {ev}: {u[ev].sum():,} instead of {t[ev].sum():,} ({u[ev].sum() / t[ev].sum() - 1:+.1%})")
    say(f"   distance: {u['metres'].sum() / t['metres'].sum() - 1:+.2%}")
    D2, s2 = V.as_data(u, table)
    r = V.analyse(D2, {ev: s2[f"rate_{ev}"].to_numpy() for ev in V.EVENTS}, say)

    say("\n===== READING RULE =====")
    for k in ("V1", "V2", "V3"):
        say(f"   {k} meets the registered pass mark (A, B): {r[k]}")
    say(f"   {'ROBUST' if all(all(x) for x in r.values()) else 'NOT ROBUST: report the claim that fails as sensitive to the recording gaps'}")
    say(f"finished {V.NOW()}")


if __name__ == "__main__":
    main()
