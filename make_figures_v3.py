"""
Figures 1 to 6 of the paper. Every plotted result is read from the saved reports, never typed by hand.

Usage (from D:\\hiwa\\IOT02):   python make_figures_v3.py
Reads   results\\confirm\\confirmatory_report.txt, results\\ved\\ved_confirmatory_report.txt,
        results\\ved\\ved_rehearsal_report.txt, results\\check200\\check200_report.txt
Writes  results\\figures\\figure_1.png ... figure_6.png (400 dpi)
"""
import re
from pathlib import Path

import logging

import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1F5FA8", "#D97706", "#2E8B57", "#B22222", "#6B6B6B", "#6A4C93"
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 400, "axes.titlelocation": "left",
})
N = r"([+-]?\d+\.\d+|[+-]?\d+)"
CITY = ["PHILADELPHIA", "ATLANTA", "MEMPHIS"]


def read(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8", errors="replace").replace("\r", "")


def ved_block(text):
    """V1, V2, V3 with limits, the km-only variant and the road check, for definitions A and B."""
    res = {}
    for ev in "AB":
        b = text.split(f"--- definition {ev}")[1].split("--- definition")[0]
        v1 = re.search(rf"other roads and trips: {N} \[{N}, {N}\] \((\d+) cars\); brakes per km repeats {N}", b)
        v2 = re.search(rf"than the usual way by {N}% \[{N}, {N}\]", b)
        v3 = re.search(rf"other cities is {N}% \[{N}, {N}\]", b)
        km = re.search(rf"score x later km against the usual way, usual roads {N}%", b)
        road = re.findall(rf"(\d+)% of trips: repeats {N} \(([\d,]+) roads, {N} brakes", b)
        res[ev] = dict(V1=[float(v1[i]) for i in (1, 2, 3)], raw=float(v1[5]), cars=int(v1[4]), V2=[float(v2[i]) for i in (1, 2, 3)],
                       V3=[float(v3[i]) for i in (1, 2, 3)], km=float(km[1]), road=[(int(a), float(r), float(k)) for a, r, _, k in road])
    return res


def letter(ax, s, dx=-0.12):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, k):
    fig.savefig(OUT / f"figure_{k}.png", bbox_inches="tight", pad_inches=0.05)
    return fig


def box(ax, x, y, w, h, text, face, edge, size=8, bold=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, a, b, color="black"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, linewidth=1.1, color=color, shrinkA=0, shrinkB=0))


def figure_1():
    fig, ax = plt.subplots(figsize=(6.4, 4.35))
    ax.set(xlim=(0, 100), ylim=(0, 68))
    ax.axis("off")
    LB, LO, LG, LX = "#DCE9F7", "#FCE8CF", "#DDF0E3", "#EFEFEF"
    box(ax, 18, 60, 64, 7.5, "A harsh brake: is it the road or the driver?", LX, "black", 9, True)
    box(ax, 2, 45, 44, 9.5, "Exploration on known data\nCityTrek-14K: 280 drivers, 3 cities\nPhiladelphia crashes, 2016 to 2022", LX, GRAY)
    box(ax, 54, 45, 44, 9.5, "Plans, code, and pass marks\nregistered publicly on OSF before\nany test file was downloaded", LX, GRAY)
    arrow(ax, (38, 60), (24, 54.5))
    arrow(ax, (46, 49.75), (54, 49.75))
    box(ax, 2, 28, 44, 10, "Test 1: the road\nDo braking maps find crash roads\nbetter than counting traffic signals?", LO, ORANGE, 8, False)
    box(ax, 54, 28, 44, 10, "Test 2: the driver\nDoes a car's score hold on other roads,\nwith a reference from other cities?", LB, BLUE, 8, False)
    arrow(ax, (70, 45), (30, 38), ORANGE)
    arrow(ax, (76, 45), (76, 38), BLUE)
    box(ax, 2, 14, 44, 9, "New crashes\nPhiladelphia 2023-2025: 6,837\nAtlanta 2020-2024: 481,540", LO, ORANGE)
    box(ax, 54, 14, 44, 9, "New cars in a new city\nVED, Ann Arbor: 384 cars,\n32,540 trips", LB, BLUE)
    arrow(ax, (24, 28), (24, 23), ORANGE)
    arrow(ax, (76, 28), (76, 23), BLUE)
    box(ax, 2, 0.5, 44, 8.5, "Sparse braking map loses to\ntraffic signals in both cities", "white", ORANGE, 8.5, True)
    box(ax, 54, 0.5, 44, 8.5, "All three driver claims\nsupported", "white", BLUE, 8.5, True)
    arrow(ax, (24, 14), (24, 9), ORANGE)
    arrow(ax, (76, 14), (76, 9), BLUE)
    return save(fig, 1)


def figure_2():
    fig = plt.figure(figsize=(6.4, 4.6))
    g = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.42)
    ax = fig.add_subplot(g[0])
    v = np.array([50, 51, 50, 51, 50, 38, 33, 31, 32, 34, 37, 40, 43, 45, 46, 46, 37, 28, 24, 23, 24, 27, 31, 35, 38])
    t = np.arange(len(v))
    ax.plot(t, v, "-o", color=GRAY, markersize=3.5, linewidth=1.2)
    ax.plot(t[4:6], v[4:6], "-o", color=RED, linewidth=2.6, markersize=4.5)
    ax.plot(t[15:18], v[15:18], "-s", color=PURPLE, linewidth=2.6, markersize=4.5)
    ax.annotate("Definition A:\n12 km/h lost in 1 s\n(limit 10 km/h)", (4.6, 44), (6.6, 50.5), color=RED, fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax.annotate("Definition B:\n18 km/h lost in 2 s\n(limit 18 km/h)", (16.4, 34), (18.2, 47.5), color=PURPLE, fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.8))
    ax.set(xlabel="Time (s)", ylabel="Speed (km/h)", ylim=(18, 58), xlim=(-0.7, 24.7))
    ax.set_title("Illustrative speed trace")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    letter(ax, "a", -0.09)
    ax = fig.add_subplot(g[1])
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")
    ax.text(-9 * 1.0, 40.5, "b", fontsize=11, fontweight="bold")
    LB, LO, LG = "#DCE9F7", "#FCE8CF", "#DDF0E3"
    box(ax, 0, 25, 28, 13, "Reference cities\nHarsh brakes per km of\neach kind of road", LG, GREEN)
    box(ax, 36, 25, 28, 13, "Map of the new city\nExpected brakes on\neach road", LG, GREEN)
    box(ax, 0, 3, 28, 13, "Earlier trips of a car\nScore = observed /\nexpected brakes", LB, BLUE)
    box(ax, 36, 3, 28, 13, "Later trips of the car\nExpected brakes on the\nroads it drives", LO, ORANGE)
    box(ax, 73, 11, 27, 18, "Prediction\nscore x expected\nbrakes on the\nlater roads", "white", "black", 8.5, True)
    arrow(ax, (28, 31.5), (36, 31.5), GREEN)
    arrow(ax, (42, 25), (22, 16), GREEN)
    arrow(ax, (50, 25), (50, 16), GREEN)
    ax.plot([14, 14, 86.5], [3, 0.3, 0.3], color=BLUE, linewidth=1.1)
    arrow(ax, (86.5, 0.3), (86.5, 11), BLUE)
    arrow(ax, (64, 9.5), (73, 15), ORANGE)
    return save(fig, 2)


def figure_3():
    text = read("confirm", "confirmatory_report.txt")
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 5.0), gridspec_kw=dict(width_ratios=[1.15, 1], hspace=0.5, wspace=0.12))
    rows = ["Traffic signals", "Short segments first", "AADT", "Braking weights, A", "Braking weights, B", "Raw braking map, A", "Raw braking map, B"]
    color = [GREEN, "#A9A9A9", "#A9A9A9", BLUE, BLUE, ORANGE, ORANGE]
    hatch = ["", "", "", "", "////", "", "////"]
    for i, (key, name) in enumerate((("RESULTS PHILADELPHIA", "Philadelphia, 6,837 crashes, 2023-2025"), ("RESULTS ATLANTA", "Atlanta, 481,540 crashes, 2020-2024"))):
        b = text.split(key)[1].split("=====\n")[1].split("=====")[0]
        A, B = b.split("--- definition A")[1].split("--- definition B")
        top = lambda s, label: re.search(rf"{re.escape(label)}\s*\|[^|]*\|\s*{N}(?:\s+{N} \[{N}, {N}\])?", s)  # noqa: E731
        m = [top(b, "signals per km"), top(b, "short segments first"), top(b, "AADT "), top(A, "same city"), top(B, "same city"),
             top(A, "harsh brakes per km of road"), top(B, "harsh brakes per km of road")]
        share = [float(x[1]) for x in m]
        y = np.arange(len(rows))[::-1]
        ax = axs[i, 0]
        ax.barh(y, share, color=color, hatch=hatch, edgecolor="white", height=0.72)
        for yy, s in zip(y, share):
            ax.text(s + 0.7, yy, f"{s:.1f}", va="center", fontsize=8)
        ax.axvline(10, color="black", linewidth=0.8, linestyle=":")
        ax.set(yticks=y, yticklabels=rows, xlim=(0, 48))
        ax.set_title(name)
        letter(ax, "ac"[i], -0.52)
        ax = axs[i, 1]
        ax.axvline(0, color="black", linewidth=0.9)
        for yy, x, c, h in zip(y[1:], m[1:], color[1:], hatch[1:]):
            d, lo, hi = float(x[2]), float(x[3]), float(x[4])
            ax.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt="s" if h else "o", color=GRAY if c == "#A9A9A9" else c, markersize=5, capsize=3, linewidth=1.3,
                        markerfacecolor="white" if h else None)
        ax.set(yticks=y, yticklabels=[], xlim=(-3, 30), ylim=axs[i, 0].get_ylim())
        ax.set_title("Advantage of signals")
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
        letter(ax, "bd"[i], -0.02)
        ax.set_title("Advantage of signals", x=0.09)
    axs[1, 0].set_xlabel("Crashes on the top 10% of road length (%)")
    axs[1, 1].set_xlabel("Difference (percentage points)")
    return save(fig, 3)


def figure_4():
    ved = ved_block(read("ved", "ved_confirmatory_report.txt"))
    reh = read("ved", "ved_rehearsal_report.txt")
    known = {c: ved_block(reh.split(f"===== {c} as if")[1].split("=====\n", 1)[1].split("=====")[0]) for c in CITY}
    names = ["Ann Arbor\n(registered)", "Philadelphia", "Atlanta", "Memphis"]
    data = [ved] + [known[c] for c in CITY]
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.75), sharey=True, gridspec_kw=dict(wspace=0.1))
    spec = [("V1", "V1: the score repeats", "Rank correlation, other\nroads and other trips", (0.45, 1.0), 0.60, "Pass mark"),
            ("V2", "V2: it predicts better", "Error reduction against\nbrakes per km (%)", (-3, 58), 0, "Pass mark"),
            ("V3", "V3: the reference travels", "Extra error against a\nlocal reference (%)", (-5, 12), 10, "Pass mark")]
    for k, (key, title, xlab, lim, mark, _) in enumerate(spec):
        ax = axs[k]
        ax.axhspan(2.5, 3.5, color="#EAF1FA", zorder=0)
        ax.axvline(mark, color=RED, linestyle="--", linewidth=1.1)
        if key == "V1":
            ax.axvline(0.50, color=RED, linestyle=":", linewidth=1.3)
        for i, d in enumerate(data):
            for ev, off, c, mk in (("A", 0.15, BLUE, "o"), ("B", -0.15, ORANGE, "s")):
                m, lo, hi = d[ev][key]
                ax.errorbar(m, 3 - i + off, xerr=[[m - lo], [hi - m]], fmt=mk, color=c, markerfacecolor=c if i == 0 else "white", markersize=5, capsize=2.5, linewidth=1.3)
        ax.set(xlim=lim, ylim=(-0.5, 3.5), yticks=[3, 2, 1, 0], yticklabels=names, xlabel=xlab)
        ax.set_title(title)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
        letter(ax, "abc"[k], -0.02 if k else -0.42)
        ax.set_title(title, pad=5, x=0.09 if k else 0.0)
    h = [plt.Line2D([], [], color=BLUE, marker="o", linestyle="-", label="Definition A"), plt.Line2D([], [], color=ORANGE, marker="s", linestyle="-", label="Definition B"),
         plt.Line2D([], [], color=RED, linestyle="--", label="Pass mark"),
         plt.Line2D([], [], color=RED, linestyle=":", label="Lowest limit (V1)")]
    fig.legend(handles=h, ncols=4, loc="upper center", bbox_to_anchor=(0.52, -0.13))
    return save(fig, 4)


def figure_6():
    ved = ved_block(read("ved", "ved_confirmatory_report.txt"))
    reh = read("ved", "ved_rehearsal_report.txt")
    known = {c: ved_block(reh.split(f"===== {c} as if")[1].split("=====\n", 1)[1].split("=====")[0]) for c in CITY}
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    style = [("Ann Arbor", ved, BLUE, "o"), ("Philadelphia", known["PHILADELPHIA"], ORANGE, "s"), ("Atlanta", known["ATLANTA"], GREEN, "^"), ("Memphis", known["MEMPHIS"], PURPLE, "D")]
    for ax, ev, s in zip(axs, "AB", "ab"):
        for name, d, c, mk in style:
            x, y = [r[2] for r in d[ev]["road"]], [r[1] for r in d[ev]["road"]]
            ax.plot(x, y, "-" + mk, color=c, markersize=5.5, linewidth=1.5, label=name)
        ax.set_xscale("log")
        ax.set(xlim=(0.07, 90), ylim=(0, 1), xticks=[0.1, 1, 10, 50], xlabel="Harsh brakes per road and group")
        ax.set_xticklabels(["0.1", "1", "10", "50"])
        ax.minorticks_off()
        ax.set_title(f"Definition {ev}")
        ax.grid(color="#DDDDDD", linewidth=0.6)
        letter(ax, s, -0.13 if s == "a" else -0.03)
        if s == "b":
            ax.set_title(f"Definition {ev}", x=0.05)
    axs[0].set_ylabel("Correlation of the same road\nunder two groups of vehicles")
    axs[0].legend(loc="upper left")
    return save(fig, 6)


def figure_5():
    ved = ved_block(read("ved", "ved_confirmatory_report.txt"))
    reh = read("ved", "ved_rehearsal_report.txt")
    known = [ved_block(reh.split(f"===== {c} as if")[1].split("=====\n", 1)[1].split("=====")[0]) for c in CITY]
    data, names = [ved] + known, ["Ann\nArbor", "Phila-\ndelphia", "Atlanta", "Memphis"]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw=dict(wspace=0.32, width_ratios=[1.25, 1]))
    ax = axs[0]
    x = np.arange(4)
    ax.axhline(100, color="black", linewidth=1.0)
    ax.bar(x - 0.2, [100 - d["A"]["km"] for d in data], 0.36, color=ORANGE, label="Score x distance")
    ax.bar(x + 0.2, [100 - d["A"]["V2"][0] for d in data], 0.36, color=BLUE, hatch="///", edgecolor="white", label="Score x later roads")
    ax.set(xticks=x, xticklabels=names, ylabel="Error (brakes per km = 100)", ylim=(0, 440))
    ax.legend(loc="upper right")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    letter(ax, "a", -0.2)
    ax = axs[1]
    t = read("check200", "check200_report.txt")
    for ev, c, mk in (("A", BLUE, "o"), ("B", ORANGE, "s")):
        b = t.split(f"===== definition {ev}")[1].split("===== definition")[0].split("READING RULES")[0]
        r = re.findall(rf"(\d+) trips: rank correlation {N} \(raw {N}\)", b)
        ax.plot([int(a) for a, _, _ in r], [float(s) for _, s, _ in r], "-" + mk, color=c, markersize=5.5, linewidth=1.5, label=f"Definition {ev}")
    ax.axhline(0.60, color=RED, linestyle="--", linewidth=1.1)
    ax.text(25.6, 0.575, "0.60", color=RED, fontsize=8, ha="right")
    ax.set(xlabel="Trips used for the score", ylabel="Rank correlation of the score", ylim=(0.4, 0.9), xticks=[3, 5, 10, 15, 25], xlim=(1.5, 26.5))
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.02))
    ax.grid(color="#DDDDDD", linewidth=0.6)
    letter(ax, "b", -0.25)
    return save(fig, 5)


if __name__ == "__main__":
    for f in (figure_1, figure_2, figure_3, figure_4, figure_5, figure_6):
        f()
        print(f.__name__, "saved")
