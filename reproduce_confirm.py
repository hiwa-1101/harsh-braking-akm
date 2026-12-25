"""
Command 196 - REPRODUCTION of the confirmatory run (not a new test).

Calls the registered confirm_test.py without changing it, on the same crash files, with the same seed,
and compares every result line with confirmatory_report.txt. The original report is only read.
Writes results\\confirm\\reproduction_report.txt

It stops if confirm_test.py, a frozen table or a crash file differs from the registered run.
The first run stays the result of the paper, whatever this one shows.

Usage (from D:\\hiwa\\IOT02):   python reproduce_confirm.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

import confirm_test as C

REGISTERED = "6936f3a605e2f1b531610c037c4ab1cc4e628939112c04535a82f868554b4fc1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    root = Path(ap.parse_args().root)
    out = root / "results" / "confirm"
    original = (out / "confirmatory_report.txt").read_text(encoding="utf-8").splitlines()
    if not any(x.startswith("finished ") for x in original):
        sys.exit("The original report is not complete; nothing was run.")

    # ---- the same script, tables and crash files as in the registered run
    if C.sha(Path(C.__file__)) != REGISTERED:
        sys.exit("confirm_test.py is not the registered version; nothing was run.")
    frozen = json.loads((out / "freeze.json").read_text(encoding="utf-8"))["files"]
    changed = [Path(f).name for f, h in frozen.items() if not Path(f).exists() or C.sha(f) != h]
    if changed:
        sys.exit(f"Changed since the registration: {changed}; nothing was run.")
    text = "\n".join(original)
    files = {c: sorted((root / "raw" / "confirm" / c).glob("*.csv")) for c in C.CITIES}
    listed = set(re.findall(r"sha256 ([0-9a-f]{64})", text))
    if {C.sha(f) for v in files.values() for f in v} != listed:
        sys.exit("The crash files are not the ones of the original run; nothing was run.")

    report, lines = out / "reproduction_report.txt", []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        report.write_text("\n".join(lines), encoding="utf-8")

    say(f"REPRODUCTION of the registered run, started {C.NOW()}. Same script, data and seed; not a new test.")
    head = len(lines)
    T = {c: pd.read_csv(out / f"frozen_{c}.csv", dtype={"segment": "string"}, low_memory=False) for c in C.CITIES}
    dev = pd.read_csv(root / "results" / "step1" / "philadelphia_segment_crashes_dev.csv", dtype={"segment": "string"}).set_index("segment")["crashes_dev_all"]
    ydev = T["philadelphia"]["segment"].map(dev).fillna(0).to_numpy(float)

    ready, R = {}, {}
    for c in C.CITIES:
        say(f"\n===== READING {c.upper()} {C.YEARS[c][0]}-{C.YEARS[c][1]} =====")
        ready[c] = C.load_city_crashes(root, c, files[c], T[c], say)
    for c in C.CITIES:
        say(f"\n===== RESULTS {c.upper()} {C.YEARS[c][0]}-{C.YEARS[c][1]} =====")
        d, y = ready[c]
        R[c] = C.analyse(d, y, c, say, dev=ydev if c == "philadelphia" else None)
    say("\n===== REGISTERED DECISIONS =====")
    for h in ("H1", "H2"):
        v = {c: C.verdict([R[c][h, e] for e in C.EVENTS]) for c in C.CITIES}
        both = set(v.values()) == {"SUPPORTED"}
        say(f"   {h}: Philadelphia {v['philadelphia']} | Atlanta {v['atlanta']} -> {'SUPPORTED in both cities' if both else 'NOT SUPPORTED in both cities; report each city as it is'}")
    say(f"   H3: Philadelphia {C.verdict([R['philadelphia']['H3', e] for e in C.EVENTS])}")

    # ---- compare with the original, line by line
    new = [x for x in "\n".join(lines[head:]).splitlines() if x.strip()]
    i = next(k for k, x in enumerate(original) if x.startswith("===== READING"))
    old = [x for x in original[i:] if x.strip() and not x.startswith("finished ")]
    diff = [(a, b) for a, b in zip(old, new) if a.rstrip() != b.rstrip()]
    say(f"\n===== COMPARISON: {len(old)} lines in the original, {len(new)} here, {len(diff)} different =====")
    for a, b in diff:
        say(f"   original: {a.strip()}\n   now:      {b.strip()}")
    say("REPRODUCED EXACTLY" if not diff and len(old) == len(new) else "NOT IDENTICAL: send this report; do not change any file")
    say(f"finished {C.NOW()}")


if __name__ == "__main__":
    main()
