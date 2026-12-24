"""
Figures and tables for the paper. Reads ONLY frozen result files (Freeze v1 / v2) and the step-1 / phase-1 tables;
writes to results/paper/ (PDF for the manuscript, PNG 300 dpi for review). Classic, print-safe style.

  Figure 1  analysis pipeline (boxes and arrows)
  Figure 2  the model: drivers, road graph, cells, Poisson likelihood, graph empirical-Bayes prior (conceptual)
  Figure 3  driver share of harsh-braking variance (NPMLE), three cities, all re-estimations shown
  Figure 4  raw rate vs road effect for the same segments; where the raw top decile lands after adjustment
  Figure 5  fairness: raw top-decile drivers who leave after road adjustment
  Figure 6  prospective crash test: (a) H4a, (b) H4c, (c) H4b and H4d, (d) exploratory development-only results
  Figure 7  machine-learning benchmarks (4a, 4b, 4c v3), A and B, 95% driver-bootstrap intervals
  Figure A1 study area
  Table 4   machine-learning benchmarks (csv + markdown); Table 5 fate of hypotheses (markdown)
Usage (from D:\\hiwa\\IOT02):   python make_figures.py          (or  --only 5 6)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(r"D:\hiwa\IOT02")
CITIES = ["philadelphia", "atlanta", "memphis"]
CNAME = {"philadelphia": "Philadelphia", "atlanta": "Atlanta", "memphis": "Memphis"}
EVN = {"brake_A": "Definition A", "brake_B": "Definition B"}
DARK, MID, LIGHT = "#1a1a1a", "#666666", "#bdbdbd"
ACC = "#2b5c8a"          # one muted accent (prints as mid-gray)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "lines.linewidth": 1.0, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "figure.dpi": 100})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


# ------------------------------------------------------------------ Figure 1
def fig1(root, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, body, shade="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=shade, ec=DARK, lw=0.8))
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=7.6, fontweight="bold")
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.5, color="#333333", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))

    top, bot, h, w = 26, 2, 17, 17.5
    box(0.5, top, w, h, "Trips", "CityTrek-14K\n280 drivers\n14,000 trips, 1 Hz")
    box(21.5, top, w, h, "Events", "harsh braking\nA / B / C\nglitch filter")
    box(42.5, top, w, h, "Cells", "map matching\ndriver x segment\nx period, km")
    box(63.5, top, w + 4, h, "Two-way model", "Poisson: driver \u03b1\n+ road \u03c8 + peak\ngraph EB prior")
    box(87.0, top, 12.5, h, "Shares", "NPMLE\nshares\nsimulations")
    box(0.5, bot, 30, h, "Development, 2016-2019", "crash models tuned\nmachine-learning benchmarks\nexploratory analyses", shade="#f2f2f2")
    box(35, bot, 30, h, "Preregister and lock", "plan + script sha256, time\nlocked 2020-2022 crashes\none run only", shade="#f2f2f2")
    box(69.5, bot, 30, h, "Prospective test, 2020-2022", "H4a, H4b, H4c: all crashes\nH4d: conflict crashes\nspatial block bootstrap", shade="#e6e6e6")
    for x0, x1 in ((18.5, 21.5), (39.5, 42.5), (60.5, 63.5), (85.5, 87.0)):
        arrow(x0 + 0.4, top + h / 2, x1 - 0.4, top + h / 2)
    arrow(74, top - 0.6, 74, bot + h + 0.6)
    arrow(30.9, bot + h / 2, 34.6, bot + h / 2)
    arrow(65.4, bot + h / 2, 69.1, bot + h / 2)
    ax.text(75.2, (top + bot + h) / 2, "road effect \u03c8\n(no crash data)", fontsize=7, va="center", color=MID)
    save(fig, out, "figure1_pipeline")


# ------------------------------------------------------------------ Figure 2 (model)
def fig_model(root, out):
    """Conceptual figure of the two-way model and the graph empirical-Bayes prior (no data)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")
    # drivers
    ax.text(7, 55, "Drivers", ha="center", fontsize=8.5, fontweight="bold")
    dy = [46, 35, 24]
    for i, y in enumerate(dy):
        ax.add_patch(plt.Circle((7, y), 3.0, fc="white", ec=DARK, lw=0.9))
        ax.text(7, y, f"$d_{i + 1}$", ha="center", va="center", fontsize=8)
        ax.text(10.6, y + 3.0, f"$\\alpha_{{{i + 1}}}$", fontsize=8, color=ACC)
    ax.text(7, 16.5, "driver effect\nshrunk to 0", ha="center", fontsize=6.8, color=MID)
    # road network
    ax.text(85, 55, "Road segments", ha="center", fontsize=8.5, fontweight="bold")
    nodes = {1: (76, 46), 2: (86, 49), 3: (96, 44), 4: (80, 35), 5: (92, 32), 6: (86, 23)}
    edges = [(1, 2), (2, 3), (1, 4), (2, 4), (3, 5), (4, 5), (4, 6), (5, 6)]
    for a, b in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        ax.plot([x0, x1], [y0, y1], color=LIGHT, lw=1.6, zorder=1)
    for k, (x, y) in nodes.items():
        shade = {1: "white", 2: LIGHT, 3: "white", 4: MID, 5: LIGHT, 6: "white"}[k]
        ax.add_patch(FancyBboxPatch((x - 2.4, y - 1.9), 4.8, 3.8, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=shade, ec=DARK, lw=0.9, zorder=2))
        ax.text(x, y, f"$s_{k}$", ha="center", va="center", fontsize=7.5, zorder=3, color="white" if shade == MID else DARK)
    ax.text(78, 17.0, "road effect $\\psi_s$ (shade)\nlines: shared junctions", ha="center", fontsize=6.6, color=MID)
    # cell box
    bx0, bx1, by0, by1 = 20, 69, 26, 46
    ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#f2f2f2", ec=DARK, lw=0.9))
    cx = (bx0 + bx1) / 2
    ax.text(cx, 43.2, "One cell: driver d, segment s, one period", ha="center", fontsize=7.4, fontweight="bold")
    ax.text(cx, 37.6, "$y_c \\sim \\mathrm{Poisson}\\left(\\mathrm{km}_c\\,\\exp(\\mu + \\alpha_d + \\psi_s + \\beta^{\\top} z_c)\\right)$",
            ha="center", fontsize=7.8)
    ax.text(cx, 29.2, "$y_c$ events, $\\mathrm{km}_c$ distance, $z_c$ peak hours\n"
            "drivers use many roads and roads have many drivers,\nso the two effects can be told apart",
            ha="center", fontsize=6.3, color="#333333", linespacing=1.4)
    for y in dy:
        ax.annotate("", xy=(bx0 - 0.6, 36), xytext=(10.2, y), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MID))
    for k in (1, 4, 6):
        x, y = nodes[k]
        ax.annotate("", xy=(bx1 + 0.6, 36), xytext=(x - 2.6, y), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MID))
    # prior
    ax.add_patch(FancyBboxPatch((55, 0.6), 44, 12.6, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=DARK, lw=0.9, ls="--"))
    ax.text(77.0, 11.2, "Graph empirical-Bayes prior on $\\psi$", ha="center", fontsize=7.6, fontweight="bold")
    ax.text(77.0, 7.2, "$\\psi \\sim \\mathcal{N}(X\\gamma,\\; Q^{-1}),\\quad Q = \\tau_g L + \\tau_0 I$", ha="center", fontsize=8)
    ax.text(77.0, 1.4, "a sparsely driven segment borrows from its features $X$\nand from its neighbors through the graph Laplacian $L$",
            ha="center", fontsize=6.0, color="#333333", linespacing=1.25)
    ax.annotate("", xy=(92, 29.6), xytext=(92, 13.8), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))
    # outputs
    ax.add_patch(FancyBboxPatch((1, 0.6), 49, 12.6, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=DARK, lw=0.9))
    ax.text(25.5, 11.2, "Outputs", ha="center", fontsize=7.6, fontweight="bold")
    ax.text(25.5, 3.4, "$\\alpha_d$: driver risk with road exposure removed\n$\\psi_s$: road risk with driver mix removed (crash-free)",
            ha="center", fontsize=6.6, color="#333333", linespacing=1.35)
    ax.annotate("", xy=(cx - 8, 13.8), xytext=(cx - 8, by0 - 0.6), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))
    save(fig, out, "figure2_model")


# ------------------------------------------------------------------ Figure 2
def fig2(root, out, min_km=0.5):
    """Raw rate vs driver-adjusted road effect for the same segments (file: figure4_raw_vs_psi)."""
    p = pd.read_csv(root / "results" / "step1" / "philadelphia_trip_segment.csv.gz", dtype={"segment": "string"},
                    usecols=["segment", "metres", "brake_A"])
    g = p.groupby("segment")[["metres", "brake_A"]].sum()
    g = g[g["metres"] >= 1000 * min_km]
    g["raw"] = np.log((g["brake_A"] + 0.5) / (g["metres"] / 1000))
    psi = pd.read_csv(root / "results" / "phase2c" / "philadelphia_brake_A_segments.csv.gz", dtype={"segment": "string"})
    d = g.join(psi.set_index("segment")["psi_2c"], how="inner")
    d["p_raw"], d["p_psi"] = d["raw"].rank(pct=True), d["psi_2c"].rank(pct=True)
    rho = d["raw"].rank().corr(d["psi_2c"].rank())
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.38})
    ax = axs[0]
    hb = ax.hexbin(d.p_raw, d.p_psi, gridsize=30, cmap="Greys", mincnt=1, bins="log", linewidths=0.1)
    ax.plot([0, 1], [0, 1], color=ACC, lw=0.9, ls="--")
    ax.set_xlabel("Percentile by raw harsh-braking rate")
    ax.set_ylabel("Percentile by road effect \u03c8")
    ax.set_title(f"(a) Two rankings of the same segments\n(Spearman \u03c1 = {rho:.2f})", loc="left")
    ax.set_aspect("equal")
    cb = fig.colorbar(hb, ax=ax, shrink=0.75, pad=0.03)
    cb.set_label("Segments per cell (log)", fontsize=7.5)
    ax = axs[1]
    top = d[d.p_raw > 0.9]
    dec = np.clip(np.ceil(top.p_psi * 10).astype(int), 1, 10)
    share = np.bincount(dec, minlength=11)[1:] / len(top)
    ax.bar(np.arange(1, 11), 100 * share, color=[LIGHT] * 9 + [DARK], edgecolor=DARK, lw=0.7, width=0.75)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile by road effect \u03c8 (10 = riskiest)")
    ax.set_ylabel("Share of raw top-10% segments (%)")
    ax.set_title("(b) Where the raw top 10% land\nafter driver adjustment", loc="left")
    ax.text(10, 100 * share[-1] + 1.2, f"{100 * share[-1]:.0f}% stay", ha="center", fontsize=7.5)
    ax.text(0.03, 0.95, f"{100 * (1 - share[-1]):.0f}% leave the top decile", transform=ax.transAxes, fontsize=7.5, va="top")
    fig.text(0.01, -0.06, f"Philadelphia, definition A, segments with at least {min_km:g} km driven (n = {len(d):,}; "
             f"raw top 10% n = {len(top):,}).", fontsize=7, color=MID)
    save(fig, out, "figure4_raw_vs_psi")


# ------------------------------------------------------------------ Figure 3
def fig3(root, out):
    rep = (root / "results" / "phase2c" / "phase2c_report_brake_A.txt").read_text(encoding="utf-8")
    pts = {}
    for block in re.split(r"\n(?=[A-Z]{4,}\s)", rep):
        m = re.match(r"([A-Z]+)\s", block)
        s = re.search(r"NPMLE feature-located ([\d.]+)%", block)
        if m and s and m.group(1).lower() in CITIES:
            pts[m.group(1).lower()] = float(s.group(1))
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for i, city in enumerate(CITIES):
        B = pd.read_csv(root / "results" / "phase2c" / f"{city}_brake_A_bootstrap.csv")
        v = pts.get(city, 100 * B["share_feat"].mean())
        ax.bar(i, v, width=0.55, color=LIGHT, edgecolor=DARK, lw=0.8, zorder=1)
        for kind, mk in (("pboot", "o"), ("sub", "^")):
            r = 100 * B.loc[B["type"] == kind, "share_feat"].to_numpy()
            x = i + (-0.12 if kind == "pboot" else 0.12) + np.random.default_rng(i).uniform(-0.04, 0.04, len(r))
            ax.scatter(x, r, s=9, marker=mk, facecolor="white", edgecolor=DARK, lw=0.6, zorder=3,
                       label=("parametric bootstrap" if kind == "pboot" else "80% driver subsample") if i == 0 else None)
        ax.text(i, -2.6, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(range(3), [CNAME[c] for c in CITIES])
    ax.tick_params(axis="x", pad=14)
    ax.set_ylabel("Driver share of variance (%)")
    ax.set_ylim(0, 30)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_title("Drivers explain a small share of\nharsh-braking risk; roads explain most", loc="left")
    fig.text(0.01, -0.14, "Bars and bold labels: NPMLE estimate (definition A). Markers: the 20 re-estimations\n"
             "(10 parametric bootstraps, 10 subsamples of 80% of drivers).", fontsize=7, color=MID)
    save(fig, out, "figure3_variance_shares")


# ------------------------------------------------------------------ Figure 4
def fig4(root, out):
    F = pd.read_csv(root / "results" / "step3" / "fairness_drivers.csv")
    ev = "brake_A" if (F.event == "brake_A").any() else F.event.iloc[0]
    F = F[F.event == ev].copy()
    F["n"] = F.groupby("city")["driver_id"].transform("size")
    F["p_raw"] = 1 - (F["rank_raw"] - 1) / F["n"]
    F["p_alpha"] = 1 - (F["rank_alpha"] - 1) / F["n"]
    top = F[F["top10_raw"]]
    leave = top["top10_leaves_conf"].astype(bool)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35})
    ax = axs[0]
    ax.scatter(F.p_raw, F.p_alpha, s=7, color=LIGHT, lw=0, label="all drivers")
    ax.scatter(top.p_raw[~leave], top.p_alpha[~leave], s=16, facecolor="white", edgecolor=DARK, lw=0.8, label="raw top 10%, stays or uncertain")
    ax.scatter(top.p_raw[leave], top.p_alpha[leave], s=18, marker="s", color=DARK, label="raw top 10%, leaves (95%, Bonferroni)")
    ax.axvline(0.9, color=MID, ls="--", lw=0.7)
    ax.axhline(0.9, color=MID, ls="--", lw=0.7)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=0.7)
    ax.set_xlabel("Percentile by raw braking rate")
    ax.set_ylabel("Percentile by driver effect \u03b1")
    ax.set_title("(a) Re-ranking after road adjustment", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), frameon=False, fontsize=7, ncol=1)
    ax = axs[1]
    groups = [("all drivers", F["road_mix_psi"]), ("raw top 10%,\nstays", top.loc[~leave, "road_mix_psi"]),
              ("raw top 10%,\nleaves", top.loc[leave, "road_mix_psi"])]
    for i, (lab, v) in enumerate(groups):
        v = v.dropna().to_numpy()
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=8,
                   color=MID if i < 2 else DARK, lw=0)
        if len(v):
            ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=DARK, lw=1.6)
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set_ylabel("Mean road effect \u03c8 of the driver's km")
    ax.set_title("(b) Leavers drive riskier roads", loc="left")
    fig.text(0.55, -0.10, f"{EVN[ev]}. Three cities pooled (ranks within city).\nHorizontal bars in (b): group means.",
             fontsize=7, color=MID)
    save(fig, out, "figure5_fairness")


# ------------------------------------------------------------------ Figure 5
def fig5(root, out):
    T = pd.read_csv(root / "results" / "step3" / "final_test.csv")
    phl = T[(T.city == "philadelphia") & (T.crashes.str.contains("all"))].set_index("event")
    H = pd.read_csv(root / "results" / "step4" / "h4d_results.csv").set_index("event")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
    evs = ["brake_A", "brake_B"]

    def ci_row(ax, y, est, lo, hi, filled=True, color=DARK):
        ax.plot([lo, hi], [y, y], color=color, lw=1.1)
        ax.plot(est, y, "o", ms=5, mfc=color if filled else "white", mec=color, mew=1.0)

    # (a) H4a
    ax = axs[0, 0]
    rows = [(f"All crashes, {e[-1]}", phl.loc[e, "dLL_M2_M3"], phl.loc[e, "dLL_M2_M3_lo"], phl.loc[e, "dLL_M2_M3_hi"]) for e in evs]
    rows += [(f"Conflict crashes, {e[-1]}", H.loc[e, "dLL_M2_M3_conflict"], H.loc[e, "dLL_M2_M3_conflict_lo"],
              H.loc[e, "dLL_M2_M3_conflict_hi"]) for e in evs]
    for i, (lab, e_, lo, hi) in enumerate(rows):
        ci_row(ax, -i, e_, lo, hi)
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.axvline(0, color=MID, lw=0.7)
    ax.set_xlabel("Test log-likelihood gain:\n\u03c8 vs road score without driver adjustment")
    ax.set_title("(a) H4a supported:\ndriver adjustment helps", loc="left")
    # (b) H4c
    ax = axs[0, 1]
    for i, e in enumerate(evs):
        ci_row(ax, -i, phl.loc[e, "ratio_H4c"], phl.loc[e, "ratio_H4c_lo"], phl.loc[e, "ratio_H4c_hi"])
    ax.axvline(0.5, color=MID, ls="--", lw=0.7)
    ax.text(0.505, -1.35, "registered\nexpectation 0.5", fontsize=7, color=MID)
    ax.set_yticks([0, -1], [f"All crashes, {e[-1]}" for e in evs])
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.6, 0.5)
    ax.set_xlabel("Share of the gain of the crash-trained\ninfrastructure model (OSM)")
    ax.set_title("(b) H4c supported: about 60%\nwithout crash data", loc="left")
    # (c) H4b, H4d
    ax = axs[1, 0]
    rows = [(f"H4b, all crashes, {e[-1]}", phl.loc[e, "dLL_M5_M1"], phl.loc[e, "dLL_M5_M1_lo"], phl.loc[e, "dLL_M5_M1_hi"]) for e in evs]
    rows += [(f"H4d, conflict, {e[-1]}", H.loc[e, "dLL_M5_M1_conflict"], H.loc[e, "dLL_M5_M1_conflict_lo"],
              H.loc[e, "dLL_M5_M1_conflict_hi"]) for e in evs]
    for i, (lab, e_, lo, hi) in enumerate(rows):
        ci_row(ax, -i, e_, lo, hi, color=MID)
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.axvline(0, color=DARK, lw=0.7)
    ax.set_xlabel("Test log-likelihood gain:\nOSM model + \u03c8 vs OSM model")
    ax.set_title("(c) H4b, H4d not supported:\nno detectable gain beyond OSM", loc="left")
    # (d) exploratory, development data only
    ax = axs[1, 1]
    rows = []
    mech = root / "results" / "step3" / "mechanism_report.txt"
    if mech.exists():
        for line in mech.read_text(encoding="utf-8").splitlines():
            m = re.match(r"(brake_[AB]) \| conflict types.*spatial CV gain ([+-][\d.]+) \(sd ([\d.]+)\)", line)
            if m:
                rows.append((f"3e, conflict, {m.group(1)[-1]}", float(m.group(2)), float(m.group(3))))
    X = pd.read_csv(root / "results" / "phase4" / "4x_crash_cv.csv")
    X = X[(X.city == "philadelphia") & X.crashes.str.contains("all")]
    for _, r in X.iterrows():
        rows.append((f"4x, GNN \u03c8 \u2212 2c \u03c8, {r.event[-1]}", r.diff_basic, r.diff_basic_sd))
    for i, (lab, e_, sd) in enumerate(rows):
        ax.plot([e_ - sd, e_ + sd], [-i, -i], color=MID, lw=1.1)
        ax.plot(e_, -i, "o", ms=5, mfc="white", mec=DARK, mew=1.0)
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.axvline(0, color=DARK, lw=0.7)
    ax.set_xlabel("Out-of-sample log-likelihood gain\n(development crashes, 2016-2019)")
    ax.set_title("(d) Exploratory, development\ndata only (not preregistered)", loc="left")
    fig.text(0.01, -0.06, "A, B: braking definitions. Filled markers: preregistered tests on locked 2020-2022 crashes, Philadelphia, with 95% spatial block "
             "bootstrap intervals.\nHollow markers: exploratory spatial cross-validation on 2016-2019 crashes, whiskers \u00b11 sd over "
             "fold assignments (not confidence intervals). The step-3e result did not replicate in H4d (panel c).",
             fontsize=7, color=MID)
    fig.tight_layout()
    save(fig, out, "figure6_prospective_test")


# ------------------------------------------------------------------ Figure 6 + Table 4
def ml_table(root):
    rows = []
    P = root / "results" / "phase4"
    for ev in ("brake_A", "brake_B"):
        for city in CITIES:
            g = pd.read_csv(P / f"4a_{city}_{ev}_grid.csv")
            s2 = pd.read_csv(P / f"4a2_{city}_{ev}_summary.csv")
            d2c = None
            rep = (P / f"phase4a_report_{ev}.txt").read_text(encoding="utf-8")
            blk = re.search(rf"{city.upper()}.*?2c \(AKM\) ([\d,\.]+)", rep, re.S)
            d2c = float(blk.group(1).replace(",", "")) if blk else np.nan
            road = g[g.variant == "L-road"].dev.min()
            rows.append(dict(event=ev, city=city, model="LightGBM, road features only", pct=100 * (road - d2c) / d2c, lo=np.nan, hi=np.nan))
            for v, lab in (("L-TE", "LightGBM with target encoding"), ("L-hybrid", "LightGBM boosted from the additive model"),
                           ("L-hybrid-noTE", "LightGBM hybrid, road features only")):
                r = s2[s2.variant == v].iloc[0]
                rows.append(dict(event=ev, city=city, model=lab, pct=r.pct_vs_2c, lo=r.lo, hi=r.hi))
            c4b = pd.read_csv(P / f"4b2_{city}_{ev}_ci.csv")
            r = c4b[c4b.quantity.str.startswith("mean")].iloc[0]
            rows.append(dict(event=ev, city=city, model="GNN prior inside the additive model (4b)", pct=r.pct, lo=r.lo, hi=r.hi))
            c4c = pd.read_csv(P / f"4c_{city}_{ev}_heldout.csv")
            r = c4c[c4c.method == "MLP v3"].iloc[0]
            rows.append(dict(event=ev, city=city, model="Driver x road interaction (4c v3)", pct=r.pct, lo=r.lo, hi=r.hi))
    return pd.DataFrame(rows)


def fig6(root, out):
    M = ml_table(root)
    M.to_csv(out / "table4_ml_benchmarks.csv", index=False)
    with open(out / "table4_ml_benchmarks.md", "w", encoding="utf-8") as f:
        f.write("Held-out deviance change relative to the additive model 2c (%); negative = better; 95% driver-bootstrap interval\n\n")
        piv = M.assign(cell=M.apply(lambda r: f"{r.pct:+.2f}" + ("" if np.isnan(r.lo) else f" [{r.lo:+.2f}, {r.hi:+.2f}]"), axis=1))
        for ev in ("brake_A", "brake_B"):
            t = piv[piv.event == ev].pivot(index="model", columns="city", values="cell")[CITIES]
            t = t.loc[list(dict.fromkeys(M.model))]
            md = "| model | " + " | ".join(CNAME[c] for c in CITIES) + " |\n|---|" + "---|" * len(CITIES) + "\n"
            md += "".join(f"| {m} | " + " | ".join(t.loc[m, c] for c in CITIES) + " |\n" for m in t.index)
            f.write(f"{EVN[ev]}\n\n{md}\n")
    models = list(dict.fromkeys(M.model))
    XMIN, XMAX = -4.6, 3.2
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    mk = {"philadelphia": "o", "atlanta": "s", "memphis": "^"}
    off = {"philadelphia": -0.22, "atlanta": 0.0, "memphis": 0.22}
    for ax, ev in zip(axs, ("brake_A", "brake_B")):
        for j, m in enumerate(models):
            for city in CITIES:
                r = M[(M.event == ev) & (M.model == m) & (M.city == city)].iloc[0]
                y = -j + off[city]
                if r.pct > XMAX:            # road-only LightGBM is far worse: arrow at the edge with its value
                    ax.annotate("", xy=(XMAX, y), xytext=(XMAX - 0.6, y), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=DARK))
                    ax.plot(XMAX - 0.8, y, mk[city], ms=4.2, mfc="white", mec=DARK, mew=0.8, label=CNAME[city] if j == 0 else None)
                    ax.text(XMAX - 1.1, y, f"+{r.pct:.1f}", ha="right", va="center", fontsize=6.8)
                    continue
                if not np.isnan(r.lo):
                    ax.plot([r.lo, r.hi], [y, y], color=MID, lw=0.9)
                ax.plot(r.pct, y, mk[city], ms=4.2, mfc=DARK if "GNN" in m else "white", mec=DARK, mew=0.8,
                        label=CNAME[city] if j == 0 else None)
        ax.set_xlim(XMIN, XMAX)
        ax.axvline(0, color=DARK, lw=0.7)
        ax.set_title(EVN[ev], loc="left")

    axs[0].set_yticks([-j for j in range(len(models))], models)
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.supxlabel("Change in held-out deviance relative to the additive driver + road model (%)", fontsize=9, y=0.02)
    fig.text(0.01, -0.05, "Negative values: better than the additive driver + road model (2c). Whiskers: 95% driver-bootstrap "
             "intervals (not available for the road-only model, whose values are printed:\nit is 6-12% worse). Filled markers: GNN prior, the only model that keeps the additive, "
             "interpretable structure and improves it.", fontsize=7, color=MID)
    fig.tight_layout()
    save(fig, out, "figure7_ml_benchmarks")
    print("  wrote table4_ml_benchmarks.csv / .md")


# ------------------------------------------------------------------ Figure A1
def figA1(root, out):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, city in zip(axs, CITIES):
        seg = pd.read_csv(root / "results" / "phase1" / f"{city}_segments.csv.gz", dtype={"segment": "string"},
                          low_memory=False, usecols=lambda c: c in ("segment", "mid_lon", "mid_lat"))
        psi = pd.read_csv(root / "results" / "phase2c" / f"{city}_brake_A_segments.csv.gz", dtype={"segment": "string"}, usecols=["segment"])
        d = seg.merge(psi, on="segment")
        ax.scatter(d.mid_lon, d.mid_lat, s=0.3, color=DARK, lw=0, rasterized=True)
        ax.set_aspect(1 / np.cos(np.radians(d.mid_lat.mean())))
        ax.set_title(f"{CNAME[city]}\n{len(d):,} segments\nin the fitted model", loc="left", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(LIGHT)
    save(fig, out, "figureA1_study_area")


def table3(out):
    rows = [
        ("H4a", "driver-adjusted road effect beats the same road model without driver adjustment, future crashes",
         "confirmatory", "2026-12-23, before the test", "supported (A and B); again for conflict crashes in H4d"),
        ("H4c", "share of a crash-trained infrastructure model's gain reached without crash data", "confirmatory",
         "2026-12-23, before the test", "supported: 0.59 [0.48, 0.71] (A), 0.66 [0.57, 0.76] (B)"),
        ("H4b", "gain beyond the infrastructure model, all crashes", "exploratory (registered as such)",
         "2026-12-23, before the test", "no detectable gain"),
        ("3e", "gain beyond the infrastructure model, conflict crashes, development data", "exploratory",
         "after H4b", "positive on development data"),
        ("H4d", "gain beyond the infrastructure model, conflict crashes, 2020-2022", "confirmatory",
         "2026-12-24, after H4b and 3e, before the test", "not supported (A and B): 3e did not replicate"),
        ("4b", "GNN prior improves held-out braking deviance by >= 1% in >= 2 of 3 cities, A and B", "registered (Freeze v1)",
         "2026-12-23", "met; all six gains have intervals below zero"),
        ("4c", "driver x road interaction improves held-out deviance by >= 0.5% in >= 2 of 3 cities", "registered; method validated by controls",
         "2026-12-23 / v3 2026-12-23", "not met (0 of 3, A and B): additive model sufficient"),
        ("4x", "GNN road effect improves the crash map", "exploratory", "after 4b", "no (slightly worse or equal)"),
    ]
    with open(out / "table5_fate_of_hypotheses.md", "w", encoding="utf-8") as f:
        f.write("| Hypothesis | Claim | Status | Registered | Result |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
    print("  wrote table5_fate_of_hypotheses.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--only", nargs="*", default=None, help="e.g. --only 1 2 6 7 A1 T3")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "results" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"1": fig1, "2": fig_model, "3": fig3, "4": fig2, "5": fig4, "6": fig5, "7": fig6, "A1": figA1, "T5": lambda r, o: table3(o)}
    for k, f in jobs.items():
        if a.only and k not in a.only:
            continue
        print(f"[{k}]")
        try:
            f(root, out)
        except Exception as e:          # one failing figure must not stop the others
            print(f"  FAILED: {type(e).__name__}: {e}")
    print(f"done. files in {out}")


if __name__ == "__main__":
    main()
