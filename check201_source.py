"""
Command 201 - where does the 40% gain of check 200 come from?   (EXPLORATORY, no crash data)
This is the LAST exploratory check of the driver part.

The adjusted prediction differs from the insurer's prediction in two ways:
  score    observed/expected instead of brakes per km
  roads    it knows which roads the driver uses later (expected brakes instead of km)
and check 200 forced the later roads to be different roads, which real driving does not do.

So every combination is scored under two kinds of "later":
  habitual   other trips of the same driver, on whatever roads he or she uses (real life)
  new roads  other trips on other roads (as in check 200: a new job, a move, a new route)

  P0  km only                        P1  raw score x km                 what an insurer does
  P2  expected brakes only (roads)   P3  adjusted score x km            clean score, later roads unknown
                                     P4  adjusted score x expected      clean score, later roads known

READING RULES, written before running; A and B must agree, all 280 drivers, 95% driver-bootstrap interval:
  S1 "the full correction helps in real life":     P4 beats P1 for habitual driving, interval above 0
  S2 "the cleaner score alone helps":              P3 beats P1 for habitual driving, interval above 0
  If S1 holds and S2 does not, the gain comes from knowing the roads, not from a better judgement of the driver.

Writes only results\\check201\\.   Usage (from D:\\hiwa\\IOT02):   python check201_source.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import time
import warnings
from pathlib import Path

import numpy as np

from check199_drivers import CITIES, EVENTS, SEED, deviance, rho, shrink
from check200_driver_fair import expected, load, one_split

warnings.filterwarnings("ignore")
MIN_KM = 10.0
NAMES = {"P0": "km only", "P1": "raw score x km (insurer)", "P2": "later roads only", "P3": "adjusted score x km", "P4": "adjusted score x later roads"}


def halves(D, rng, new_roads):
    """Trips are always disjoint. 'habitual' keeps all roads in both halves."""
    if new_roads:
        return one_split(D, rng)
    order = np.lexsort((rng.random(D["nP"]), D["owner"]))
    first = np.r_[0, np.flatnonzero(np.diff(D["owner"][order])) + 1]
    pos = np.empty(D["nP"], int)
    pos[order] = np.arange(D["nP"]) - np.repeat(first, np.diff(np.r_[first, D["nP"]]))
    even = pos[D["p"]] % 2 == 0
    return even, ~even


def evaluate(D, ev, E, splits, new_roads):
    d, y, km, n = D["d"], D["y"][ev], D["km"], D["nD"]
    rng = np.random.default_rng(SEED)
    dev, times, info = {k: np.zeros(n) for k in NAMES}, np.zeros(n), []
    for _ in range(splits):
        A, B = halves(D, rng, new_roads)
        g = lambda m, v: np.bincount(d[m], v[m], n)  # noqa: E731
        ok = np.where((g(A, km) >= MIN_KM) & (g(B, km) >= MIN_KM))[0]
        oa, ob, ka, kb, ea, eb = (g(m, v)[ok] for m, v in ((A, y), (B, y), (A, km), (B, km), (A, E), (B, E)))
        raw, adj = shrink(oa, ka * oa.sum() / ka.sum()), shrink(oa, ea * oa.sum() / ea.sum())
        P = {"P0": kb, "P1": kb * np.exp(raw), "P2": eb, "P3": kb * np.exp(adj), "P4": eb * np.exp(adj)}
        for k, m in P.items():
            dev[k][ok] += deviance(ob, np.maximum(m * ob.sum() / m.sum(), 1e-9))
        times[ok] += 1
        top = lambda v: set(np.argsort(-v, kind="stable")[:max(1, round(0.1 * len(ok)))])  # noqa: E731, B023
        info.append((rho(ea / ka, eb / kb), rho(oa / ka, ob / kb), rho(adj, ob / eb), len(top(raw) - top(adj)) / len(top(raw)), rho(oa / ka, ea / ka)))
    use = times > 0
    return {k: v[use] / times[use] for k, v in dev.items()}, np.array(info).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    ap.add_argument("--splits", type=int, default=100)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "check201"
    out.mkdir(parents=True, exist_ok=True)
    lines, t0, rules = [], time.time(), {"S1": [], "S2": []}

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))
        (out / "check201_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("CHECK 201 - where does the gain come from? (exploratory, no crash data; the last check of the driver part)")
    data = {c: load(root, c) for c in CITIES}
    every = list(data["philadelphia"]["F"].columns)
    rng = np.random.default_rng(SEED)

    def gain(v, k, ref="P1"):
        g, b = v[ref] - v[k], v[ref]
        ci = np.percentile([100 * g[i].sum() / b[i].sum() for i in rng.integers(0, len(g), (2000, len(g)))], [2.5, 97.5])
        return 100 * g.sum() / b.sum(), ci[0], ci[1]

    for ev in EVENTS:
        E = {c: expected(data[c], ev, every) for c in CITIES}
        for new in (False, True):
            say(f"\n===== definition {ev[-1]}, later driving on {'NEW roads' if new else 'HABITUAL roads'} =====")
            res = {c: evaluate(data[c], ev, E[c], a.splits, new) for c in CITIES}
            for c in CITIES:
                v, m = res[c]
                say(f"   {c:<13} P1 raw {100 * (1 - v['P1'].sum() / v['P0'].sum()):4.0f}% | P2 roads {100 * (1 - v['P2'].sum() / v['P0'].sum()):4.0f}% | "
                    f"P3 adjusted score {100 * (1 - v['P3'].sum() / v['P0'].sum()):4.0f}% | P4 both {100 * (1 - v['P4'].sum() / v['P0'].sum()):4.0f}% of the km-only error explained")
                say(f"   {'':<13} the driver's road mix repeats {m[0]:.2f} | raw rate repeats {m[1]:.2f} | adjusted score repeats {m[2]:.2f} | raw rate follows the road mix {m[4]:.2f} | raw top 10% not in the adjusted top 10%: {m[3]:.0%}")
            v = {k: np.concatenate([res[c][0][k] for c in CITIES]) for k in NAMES}
            say(f"   ALL THREE CITIES ({len(v['P1'])} drivers), error against the insurer's prediction P1")
            for k in ("P2", "P3", "P4"):
                g, lo, hi = gain(v, k)
                say(f"      {k} {NAMES[k]:<30} gain {g:+.1f}% [{lo:+.1f}, {hi:+.1f}]")
                if not new and k in ("P3", "P4"):
                    rules["S2" if k == "P3" else "S1"].append(bool(lo > 0))

    say("\nREADING RULES (definition A, definition B)")
    for k, t in (("S1", "the full correction helps in real life"), ("S2", "the cleaner score alone helps")):
        say(f"   {k} {t}: {rules[k]} -> {'HOLDS' if all(rules[k]) else 'DOES NOT HOLD'}")
    say(f"finished in {(time.time() - t0) / 60:.0f} min")
    print(f"report: {out / 'check201_report.txt'}")


if __name__ == "__main__":
    main()
