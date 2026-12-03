# -*- coding: utf-8 -*-
"""Figure 3b: signal segment-body contact depth of the 57 candidates, split into non-SP and SP groups by each method's
own predictions, with the Mann-Whitney AUC and two-sided p value.

Contact count = number of heavy-atom pairs within 5.0 A between the signal segment (residue 1 to the SignalP 6.0
cleavage site) and the protein body of a predicted full-length structure. Contact depth = arithmetic mean of the counts
from AlphaFold2, AlphaFold3 and OpenDDE (with MSA). AUC = U / (n_nonSP * n_SP).
SignalP 6.0 is not shown: it predicts all 57 candidates as signal peptides.

Input : Dataset/Structure/Structure57.tsv
Output: output/Figure3_b.{pdf,png}, output/Figure3_b.tsv

Usage: python code/analysis/Figure3_b.py
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

import common as S

METHODS = [("gensignalp", S.OURS_NAME), ("uspnet", "USPNet"), ("peftsp", "PEFT-SP"), ("tsignal", "TSignal")]
YMAX = 1400                       # points above this are drawn at the top edge

data = sorted(S.load_structure(), key=lambda r: r["accession"])
dep = np.array([np.mean([float(r[k]) for k in ("contact_af2", "contact_af3", "contact_opendde_msa")]) for r in data])
STAT = []
for col, name in METHODS:
    m = np.array([r[col + "_type"] == "NO_SP" for r in data])
    u, p = mannwhitneyu(dep[m], dep[~m], alternative="two-sided")
    STAT.append(dict(method=name, n_non_sp=int(m.sum()), n_sp=int((~m).sum()), auc=float(u) / (m.sum() * (~m).sum()),
                     p=float(p), median_non_sp=float(np.median(dep[m])), median_sp=float(np.median(dep[~m])), mask=m))
S.write_table("Figure3_b", ["method", "n_non_sp", "n_sp", "auc", "p", "median_non_sp", "median_sp"], STAT)

# ---------------------------------------------------------------- plot (methods ordered by AUC, highest first)
S.setup()
nclip = int((dep > YMAX).sum())
bx0, bw, gap = 0.62, 0.88, 0.17
BOT = 0.42 + (0.16 if nclip else 0)
W_IN, H_IN = bx0 + 4 * bw + 3 * gap + 0.12, BOT + 1.62 + 0.45
fig = plt.figure(figsize=(W_IN, H_IN))
rng = np.random.RandomState(0)    # horizontal jitter of the points only (visual), unrelated to the statistics
for g, s in enumerate(sorted(STAT, key=lambda s: -s["auc"])):
    ax = fig.add_axes([(bx0 + g * (bw + gap)) / W_IN, BOT / H_IN, bw / W_IN, 1.62 / H_IN])
    ours = s["method"] == S.OURS_NAME
    col = S.OURS if ours else S.INK2
    groups = [dep[s["mask"]], dep[~s["mask"]]]
    bp = ax.boxplot(groups, positions=[0, 1], widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color=col, lw=1.4), whiskerprops=dict(color=S.INK2, lw=0.7),
                    capprops=dict(color=S.INK2, lw=0.7), boxprops=dict(edgecolor=S.INK2, lw=0.7))
    for patch, fc in zip(bp["boxes"], ("#dbe8f8" if ours else S.NEUTRAL_LIGHT, "white")):
        patch.set_facecolor(fc)
    for x0, gv in zip((0, 1), groups):
        ax.scatter(x0 + rng.uniform(-0.17, 0.17, len(gv)), np.minimum(gv, YMAX), s=5, color=col, alpha=0.55,
                   linewidths=0, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["non-SP\n(%d)" % s["n_non_sp"], "SP\n(%d)" % s["n_sp"]], fontsize=6.2, linespacing=1.0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, YMAX)
    ax.grid(axis="y", color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(s["method"], fontsize=7, fontweight="bold", color=S.OURS_DARK if ours else S.INK, pad=13)
    ax.text(0.5, 1.015, "AUC %s, %s" % (S.f(s["auc"]), S.pclause(s["p"])), transform=ax.transAxes, ha="center",
            va="bottom", fontsize=6.0, color=S.INK if s["p"] < 0.05 else S.MUTED,
            fontweight="bold" if s["p"] < 0.05 else "normal")
    if g:
        ax.tick_params(axis="y", labelleft=False)
    else:
        ax.set_ylabel("Signal-segment contact depth\n(contacts, mean of 3 predictors)", linespacing=1.1)
if nclip:
    fig.text((bx0 + (4 * bw + 3 * gap) / 2) / W_IN, 0.05 / H_IN,
             "%d point%s above %d drawn at the top edge." % (nclip, "s" if nclip > 1 else "", YMAX),
             ha="center", va="bottom", fontsize=5.6, color=S.INK2)

S.panel_label(fig, 0.01, 1 - 0.03 / H_IN, "b")
S.save(fig, "Figure3_b")
