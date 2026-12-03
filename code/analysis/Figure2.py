# -*- coding: utf-8 -*-
"""Figure 2: forest plot of CS@0 recall differences (GenSignalP - competitor) on the independent dataset.

Input : Dataset/Independent/Independent688.tsv (the four Sec/SPI subsets)
Output: output/Figure2.{pdf,png}, output/Figure2.tsv

For each subset, the differences against the four existing methods (SignalP 6.0, PEFT-SP, TSignal, USPNet) get
per-protein paired bootstrap 95% CIs and p values (N = 2000); the four p values of a subset form one Holm family.
The pooled-bacteria row (Gram- + Gram+) is its own family. Archaea are reported only (no Holm correction).
b : c = number of proteins hit only by GenSignalP : only by the competitor.

Usage: python code/analysis/Figure2.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import common as S

COMPS = [("signalp6", "SignalP 6.0"), ("peftsp", "PEFT-SP"), ("tsignal", "TSignal"), ("uspnet", "USPNet")]
SUBSETS = [("Eukarya Sec/SPI", "Eukarya Sec/SPI"), ("Gram-negative Sec/SPI", "Gram− Sec/SPI"),
           ("Gram-positive Sec/SPI", "Gram+ Sec/SPI"), ("Archaea Sec/SPI", "Archaea Sec/SPI")]
POOLED = "Bacteria pooled Sec/SPI"
REPORT_ONLY = {"Archaea Sec/SPI"}

# ---------------------------------------------------------------- data
data = S.load_independent()
groups = [(label, sorted((r for r in data if r["subset"] == key), key=lambda r: r["accession"]))
          for key, label in SUBSETS]
groups.insert(3, (POOLED, groups[1][1] + groups[2][1]))

RES = []
for label, rows in groups:
    accs = [r["accession"] for r in rows]
    hA = np.array([S.cs_hit(r, "gensignalp") for r in rows])
    fam = []
    for col, name in COMPS:
        hB = np.array([S.cs_hit(r, col) for r in rows])
        d, lo, hi, p = S.paired_diff(accs, hA, hB)
        fam.append(dict(subset=label, competitor=name, n=len(rows), gensignalp_recall=hA.mean(),
                        competitor_recall=hB.mean(), delta=d, ci_low=lo, ci_high=hi,
                        b=int(((hA == 1) & (hB == 0)).sum()), c=int(((hA == 0) & (hB == 1)).sum()), p=p))
    adj = [None] * len(fam) if label in REPORT_ONLY else S.holm([r["p"] for r in fam])
    for r, a in zip(fam, adj):
        r["p_holm"] = a
    RES += fam

S.write_table("Figure2", ["subset", "competitor", "n", "gensignalp_recall", "competitor_recall", "delta",
                          "ci_low", "ci_high", "b", "c", "p", "p_holm"],
              [{k: ("report only" if v is None else v) for k, v in r.items()} for r in RES])


# ---------------------------------------------------------------- plot
def sg(x):
    return "0.000" if x == 0 else S.fs(x)


def p_txt(p):
    # if the 2-decimal value would read 0.05 although p < 0.05, show 4 decimals
    if S.pv(p) == "0.05" and p < 0.05:
        return S.f(p, 4)
    return S.pv(p)


S.setup()
nrow = len(RES) + len(groups)
fig = plt.figure(figsize=(S.FULL_W, 0.165 * nrow + 0.85))
top, bot = 1 - 0.32 / fig.get_figheight(), 0.58 / fig.get_figheight()
axL = fig.add_axes([0.0, bot, 0.33, top - bot])
axP = fig.add_axes([0.335, bot, 0.38, top - bot])
axT = fig.add_axes([0.725, bot, 0.275, top - bot])
for a in (axL, axT):
    a.axis("off")
for a in (axL, axP, axT):
    a.set_ylim(nrow - 0.5, -0.9)
axP.set_xlim(-0.12, 0.36)
axL.set_xlim(0, 1); axT.set_xlim(0, 1)

y = 0
for label, _ in groups:
    fam = [r for r in RES if r["subset"] == label]
    summary = label == POOLED
    for a in (axL, axP, axT):                                   # subset header row on a light band
        a.axhspan(y - 0.5, y + 0.5, color="#f3f2ee", lw=0, zorder=0)
    axL.text(0.02, y, "%s  (n = %d)" % (label, fam[0]["n"]), ha="left", va="center", fontweight="bold", fontsize=7)
    axT.text(0.02, y, "%s recall %s" % (S.OURS_NAME, S.f(fam[0]["gensignalp_recall"])), ha="left", va="center",
             fontsize=6.3, color=S.OURS_DARK)
    y += 1
    for r in fam:
        sig = r["ci_low"] > 0 or r["ci_high"] < 0
        col = S.OURS if sig else S.MUTED
        axL.text(0.07, y, "vs %s" % r["competitor"], ha="left", va="center", fontsize=6.8)
        axL.text(0.98, y, S.f(r["competitor_recall"]), ha="right", va="center", fontsize=6.3, color=S.INK2)
        axP.plot([r["ci_low"], r["ci_high"]], [y, y], color=col, lw=1.3 if sig else 1.0, solid_capstyle="butt", zorder=3)
        axP.plot([r["delta"]], [y], marker="D" if summary else "o", ms=4.6 if summary else 4.2,
                 mfc=col if sig else "white", mec=col, mew=1.0, zorder=4)
        axT.text(0.02, y, "%s [%s, %s]" % (sg(r["delta"]), sg(r["ci_low"]), sg(r["ci_high"])),
                 ha="left", va="center", fontsize=6.5)
        axT.text(0.62, y, "%d : %d" % (r["b"], r["c"]), ha="center", va="center", fontsize=6.5)
        ph = r["p_holm"]
        axT.text(0.97, y, "report only" if ph is None else p_txt(ph), ha="right", va="center", fontsize=6.5,
                 color=S.INK2 if ph is None else None,
                 fontweight="bold" if (ph is not None and ph < 0.05) else "normal")
        y += 1

axL.text(0.98, -0.75, "Competitor\nrecall", ha="right", va="bottom", fontsize=6.3, color=S.INK2, linespacing=1.0)
axT.text(0.02, -0.75, "Δ [95% CI]", ha="left", va="bottom", fontsize=6.5, fontweight="bold")
axT.text(0.62, -0.75, "b : c", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
axT.text(0.97, -0.75, "Holm p\n(bootstrap)", ha="right", va="bottom", fontsize=6.3, fontweight="bold", linespacing=1.0)

axP.vlines(0, -0.5, nrow - 0.5, color=S.INK2, lw=0.7, zorder=2)
axP.vlines([-0.1, 0.1, 0.2, 0.3], -0.5, nrow - 0.5, color=S.GRID, lw=0.5, zorder=1)
axP.spines["left"].set_visible(False)
axP.tick_params(axis="y", left=False, labelleft=False)
axP.set_xticks([-0.1, 0, 0.1, 0.2, 0.3])
axP.set_xticklabels([S.fs(v, 1) if v else "0" for v in (-0.1, 0, 0.1, 0.2, 0.3)])
axP.set_xlabel("Δ CS@0 recall (%s − competitor)" % S.OURS_NAME)
axP.text(-0.115, -0.75, "← competitor higher", ha="left", va="bottom", fontsize=6.2, color=S.MUTED)
axP.text(0.355, -0.75, "%s higher →" % S.OURS_NAME, ha="right", va="bottom", fontsize=6.2, color=S.MUTED)

hl = [Line2D([], [], color=S.OURS, marker="o", mfc=S.OURS, mec=S.OURS, lw=1.3, ms=4.2, label="95% CI excludes 0"),
      Line2D([], [], color=S.MUTED, marker="o", mfc="white", mec=S.MUTED, lw=1.0, ms=4.2, label="95% CI includes 0"),
      Line2D([], [], color=S.INK2, marker="D", mfc="white", mec=S.INK2, lw=0, ms=4.4,
             label="Pooled summary row (Gram− + Gram+)")]
fig.legend(handles=hl, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.3,
           handlelength=1.6, columnspacing=1.4, borderaxespad=0.3)
fig.text(0.725 + 0.275 * 0.97, 0.065, "b : c = hit only by %s : only by competitor" % S.OURS_NAME,
         fontsize=5.8, color=S.INK2, ha="right", va="center")

S.save(fig, "Figure2")
