# -*- coding: utf-8 -*-
"""Figure 3a: numbers of the 57 structure-based false-positive candidates predicted as non-signal peptides (NO_SP)
by the five methods. Bars are counts; error bars are bootstrap 95% CIs of the counts (per-protein resampling, N = 2000).

Input : Dataset/Structure/Structure57.tsv
Output: output/Figure3_a.{pdf,png}, output/Figure3_a.tsv

SignalP 6.0 predicts all 57 as signal peptides by construction of the candidate set (Section 2.3 of the paper).

Usage: python code/analysis/Figure3_a.py
"""
import matplotlib.pyplot as plt

import common as S

METHODS = [("gensignalp", S.OURS_NAME), ("uspnet", "USPNet"), ("peftsp", "PEFT-SP"), ("tsignal", "TSignal"),
           ("signalp6", "SignalP 6.0")]

data = sorted(S.load_structure(), key=lambda r: r["accession"])
accs = [r["accession"] for r in data]
RES = []
for col, name in METHODS:
    k, lo, hi = S.count_ci(accs, [1.0 if r[col + "_type"] == "NO_SP" else 0.0 for r in data])
    RES.append(dict(method=name, n=len(data), non_sp=k, ci_low=lo, ci_high=hi))
S.write_table("Figure3_a", ["method", "n", "non_sp", "ci_low", "ci_high"], RES)

# ---------------------------------------------------------------- plot
S.setup()
W_IN, H_IN = 2.47, 2.62
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0.80 / W_IN, 0.50 / H_IN, 1.42 / W_IN, 1.92 / H_IN])
for i, r in enumerate(RES):
    ours = r["method"] == S.OURS_NAME
    ax.barh(i, r["non_sp"], height=0.62, color=S.OURS if ours else S.NEUTRAL, lw=0, zorder=2)
    if r["ci_high"] > r["ci_low"]:
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=S.INK, lw=0.8, zorder=3)
        for x in (r["ci_low"], r["ci_high"]):
            ax.plot([x, x], [i - 0.13, i + 0.13], color=S.INK, lw=0.8, zorder=3)
    ax.text(max(r["ci_high"], r["non_sp"]) + 1.2, i, "%d" % r["non_sp"] if r["non_sp"] else "0 (by construction)",
            ha="left", va="center", fontsize=6.4, color=S.INK, fontweight="bold" if ours else "normal")
ax.set_yticks(range(len(RES)))
ax.set_yticklabels([r["method"] for r in RES])
ax.get_yticklabels()[0].set_color(S.OURS_DARK)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_ylim(len(RES) - 0.5, -0.6)
ax.set_xlim(0, 57)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.axvline(57, color=S.AXIS, lw=0.7, ls=(0, (2.2, 1.6)), zorder=1)     # dashed line marks the maximum, 57
ax.text(57, -0.045, "57", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5, color=S.INK2)
ax.set_xlabel("Predicted as non-signal")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=S.GRID, lw=0.5)
ax.set_axisbelow(True)

S.panel_label(fig, 0.01, 1 - 0.03 / H_IN, "a")
S.save(fig, "Figure3_a")
