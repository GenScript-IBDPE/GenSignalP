# -*- coding: utf-8 -*-
"""Figure 4: ablation and interpretability (benchmark dataset = SignalP 6.0 training set, nested cross-validation).

  (a) Encoder ablations: heat map of paired differences in 43 cells (kingdom x SP type x metric) of Eukarya,
      Gram-negative and Gram-positive bacteria. Top three rows: leave-one-encoder-out (all42 - pool without that
      encoder); bottom three rows: single encoder (all42 - pool with only that encoder). Colour = mean difference over
      three seeds; black dot = significant after Holm correction within the 43-test family.
      Eukaryotes have only NO_SP and Sec/SPI, so their MCC2 equals MCC1 and is not shown; Archaea are not shown.
  (b) Soft-voting weights of the deployed model for the 42 components in each kingdom, as multiples of the uniform
      value 1/42 on a log colour scale; right column = max/min weight ratio.
  (c) Left: CS@0 recall of the three component pools (all42 / fair15 = C <= 70 / long15 = C > 70) for Sec/SPI
      (three-seed means). Right: mean weight per component in each context window C, as a multiple of 1/42, using the
      all42 weights averaged over the three outer folds of nested cross-validation.

Input : code/analysis/source_data/Figure4*.tsv (summary statistics; the per-protein predictions on the benchmark
        dataset are not part of this release)
Output: output/Figure4.{pdf,png}

Usage: python code/analysis/Figure4.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D

import common as S

K4 = S.KINGDOMS
ENC_BY_NAME = {v: k for k, v in S.ENC_NAMES.items()}
ORDER = [(e, wc) for e in S.ENCS for wc in S.WCS]


def weights(name):
    """4 x 42 weight matrix (kingdom x component) from a source-data table, component order = ORDER."""
    rows = S.read_tsv(os.path.join(S.SOURCE_DATA, name))
    assert [(ENC_BY_NAME[r["encoder"]], (int(r["W"]), int(r["C"]))) for r in rows] == ORDER
    return np.array([[float(r[k]) for r in rows] for k in K4])


# ================================================================ (a) data
CON = [("leave_one_out", "ProtT5-XL"), ("leave_one_out", "ESM-2-3B"), ("leave_one_out", "ProstT5"),
       ("single_encoder", "ProtT5-XL"), ("single_encoder", "ESM-2-3B"), ("single_encoder", "ProstT5")]
ROW_NAMES = ["ProtT5-XL", "ESM-2-3B", "ProstT5", "ProtT5-XL only", "ESM-2-3B only", "ProstT5 only"]
TYPES = {"EUKARYA": ["SP"], "NEGATIVE": ["SP", "LIPO", "TAT", "TATLIPO", "PILIN"],
         "POSITIVE": ["SP", "LIPO", "TAT", "TATLIPO", "PILIN"]}
METS = ["MCC1", "MCC2", "CS_recall", "CS_precision"]
MET_LBL = {"MCC1": "MCC1", "MCC2": "MCC2", "CS_recall": "CS-R", "CS_precision": "CS-P"}
KA = list(TYPES)
COLS = [(k, t, m) for k in KA for t in TYPES[k] for m in METS if not (k == "EUKARYA" and m == "MCC2")]
ABL = {(r["contrast"], r["encoder"], r["kingdom"], r["sp_type"], r["metric"]): r
       for r in S.read_tsv(os.path.join(S.SOURCE_DATA, "Figure4a_encoder_ablation.tsv"))}
DA = np.array([[float(ABL[con + c]["delta"]) for c in COLS] for con in CON])
SA = np.array([[int(ABL[con + c]["holm_significant"]) for c in COLS] for con in CON])
NA = {(k, t): int(ABL[CON[0] + (k, t, "MCC1")]["n"]) for k in KA for t in TYPES[k]}

# ================================================================ (b) data: deployed soft-voting weights
TH = weights("Figure4b_softvote_weights_deployed.tsv")
RATIO = TH.max(1) / TH.min(1)
RATIO_LBL = [S.f(v, 2 if v < 10 else 1 if v < 100 else 0) for v in RATIO]     # 3 significant digits

# ================================================================ (c) data
POOLS = [("all42", "all42"), ("fair15", "fair15 (C ≤ 70)"), ("long15", "long15 (C > 70)")]
_pc = {(r["pool"], r["kingdom"]): float(r["cs_recall"]) for r in S.read_tsv(os.path.join(S.SOURCE_DATA, "Figure4c_pool_cs_recall.tsv"))}
PT = {p: [_pc[(p, k)] for k in K4] for p, _ in POOLS}
TM = weights("Figure4c_softvote_weights_nested_mean.tsv")
CS_ = [50, 60, 70, 100, 150, 200]
NC = [sum(1 for _, wc in ORDER if wc[1] == c) for c in CS_]
MULT = np.array([[TM[i, [j for j, (_, wc) in enumerate(ORDER) if wc[1] == c]].mean() * 42 for c in CS_] for i in range(4)])

# ================================================================ plot
S.setup()
ROW_H = 0.165
A_TOP_GAP, A_H, AB_GAP, B_H, BC_GAP, C_H, C_BOT = 0.56, len(CON) * ROW_H, 0.70, 4 * ROW_H, 0.68, 1.72, 0.46
H_IN = A_TOP_GAP + A_H + AB_GAP + B_H + BC_GAP + C_H + C_BOT
W_IN = S.FULL_W
fig = plt.figure(figsize=(W_IN, H_IN))


def ax_in(x, y, w, h):
    """Axes from (left, bottom, width, height) in inches."""
    return fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])


HM_X, HM_W = 1.50, 4.70                       # heat map (a): left edge and width
HM_X_B, HM_W_B = 0.90, HM_X + HM_W - 0.90     # heat map (b): same right edge, shorter row labels
A_BOT = H_IN - A_TOP_GAP - A_H
B_BOT = A_BOT - AB_GAP - B_H

# ---------------- (a)
cmapD = LinearSegmentedColormap.from_list("div", [S.DIV_NEG, "#f2a7a3", S.DIV_MID, "#9ec5f4", S.DIV_POS])
VMAX = 0.03
nca = len(COLS)
axA = ax_in(HM_X, A_BOT, HM_W, A_H)
axA.imshow(np.clip(DA, -VMAX, VMAX), cmap=cmapD, norm=Normalize(-VMAX, VMAX), aspect="auto",
           interpolation="nearest", extent=(-0.5, nca - 0.5, len(CON) - 0.5, -0.5))
ys, xs = np.nonzero(SA)
axA.scatter(xs, ys, s=6, c=S.INK, marker="o", linewidths=0, zorder=3)
axA.set_xticks([]); axA.set_yticks([])
for sp in axA.spines.values():
    sp.set_visible(False)
for j in range(1, nca):
    if COLS[j][0] != COLS[j - 1][0]:
        axA.axvline(j - 0.5, color="white", lw=3.0)
    elif COLS[j][1] != COLS[j - 1][1]:
        axA.axvline(j - 0.5, color="white", lw=1.4)
    else:
        axA.axvline(j - 0.5, color="white", lw=0.3)
axA.axhline(2.5, color="white", lw=3.0)
for y in (0.5, 1.5, 3.5, 4.5):
    axA.axhline(y, color="white", lw=0.6)
for k in KA:
    js = [j for j, c in enumerate(COLS) if c[0] == k]
    x0, x1 = js[0] - 0.42, js[-1] + 0.42
    axA.plot([x0, x1], [-2.05, -2.05], color=S.KING_COLORS[k], lw=2.2, clip_on=False, solid_capstyle="butt")
    axA.text((x0 + x1) / 2, -2.3, S.KING_NAMES[k], ha="center", va="bottom", fontsize=7, fontweight="bold", clip_on=False)
    for t in TYPES[k]:
        jt = [j for j in js if COLS[j][1] == t]
        axA.text((jt[0] + jt[-1]) / 2, -0.62, "%s\n(n = %d)" % (S.TYPE_NAMES[t], NA[(k, t)]), ha="center", va="bottom",
                 fontsize=5.8, linespacing=1.05, clip_on=False)
for j, (_, _, m) in enumerate(COLS):
    axA.text(j, len(CON) - 0.5 + 0.12, MET_LBL[m], ha="center", va="top", rotation=90, fontsize=5.5, color=S.INK2,
             clip_on=False)
for i, nm in enumerate(ROW_NAMES):
    axA.text(-0.8, i, nm, ha="right", va="center", fontsize=6.6, clip_on=False)
for (y0, y1), lbl in (((0, 2), "Leave one\nencoder out"), ((3, 5), "Single\nencoder")):
    yy = A_BOT + A_H - (y0 + y1 + 1) / 2 * ROW_H
    fig.text(0.03 / W_IN, yy / H_IN, lbl, fontsize=5.8, color=S.INK2, ha="left", va="center", linespacing=1.1)
axA.set_xlim(-0.5, nca - 0.5); axA.set_ylim(len(CON) - 0.5, -0.5)
caxA = ax_in(HM_X + HM_W + 0.16, A_BOT, 0.07, A_H)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-VMAX, VMAX), cmap=cmapD), cax=caxA, extend="both",
                  ticks=[-0.03, -0.015, 0, 0.015, 0.03], extendfrac=0.08)
cb.ax.set_yticklabels([S.fs(v, 3) if v else "0" for v in (-0.03, -0.015, 0, 0.015, 0.03)], fontsize=5.6)
cb.outline.set_visible(False)
cb.ax.tick_params(length=1.5, width=0.5)
caxA.set_title("Δ", fontsize=6.5, pad=4)

# ---------------- (b)
VB = TH * 42
normB = LogNorm(1 / 8, 8)
cmapB = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
axB = ax_in(HM_X_B, B_BOT, HM_W_B, B_H)
axB.imshow(VB, cmap=cmapB, norm=normB, aspect="auto", interpolation="nearest", extent=(-0.5, 41.5, 3.5, -0.5))
axB.set_xticks([]); axB.set_yticks([])
for sp in axB.spines.values():
    sp.set_visible(False)
for j in range(1, 42):
    axB.axvline(j - 0.5, color="white", lw=3.0 if j % 14 == 0 else 0.3)
for y in (0.5, 1.5, 2.5):
    axB.axhline(y, color="white", lw=0.6)
for i, k in enumerate(K4):
    axB.text(-0.8, i, S.KING_NAMES[k], ha="right", va="center", fontsize=6.6, clip_on=False)
    axB.text(42.1, i, RATIO_LBL[i], ha="left", va="center", fontsize=6.3, clip_on=False)
axB.text(42.1, -0.55, "max/\nmin", ha="left", va="bottom", fontsize=5.8, color=S.INK2, linespacing=1.0, clip_on=False)
for g, e in enumerate(S.ENCS):
    x0, x1 = g * 14 - 0.42, g * 14 + 13.42
    axB.plot([x0, x1], [-0.95, -0.95], color=S.ENC_COLORS[e], lw=2.2, clip_on=False, solid_capstyle="butt")
    axB.text((x0 + x1) / 2, -1.2, S.ENC_NAMES[e], ha="center", va="bottom", fontsize=7, fontweight="bold", clip_on=False)
for j, (_, (w, c)) in enumerate(ORDER):
    axB.text(j, 3.62, "%d/%d" % (w, c), ha="center", va="top", rotation=90, fontsize=5.5,
             color=S.INK if c > 70 else S.MUTED, clip_on=False)
axB.text(-0.8, 3.62, "W/C", ha="right", va="top", fontsize=5.8, color=S.INK2, clip_on=False)
axB.set_xlim(-0.5, 41.5); axB.set_ylim(3.5, -0.5)
caxB = ax_in(HM_X + HM_W + 0.40, B_BOT, 0.07, B_H)
cbB = fig.colorbar(plt.cm.ScalarMappable(norm=normB, cmap=cmapB), cax=caxB, ticks=[1 / 8, 1 / 2, 1, 2, 8])
cbB.ax.set_yticklabels(["1/8", "1/2", "1", "2", "8"], fontsize=5.6)
cbB.ax.minorticks_off()
cbB.outline.set_visible(False)
cbB.ax.tick_params(length=1.5, width=0.5)
caxB.set_title("× 1/42", fontsize=5.8, pad=4)

# ---------------- (c) left: three pools
C_TOP = B_BOT - BC_GAP
axC1 = ax_in(0.66, C_BOT, 2.45, C_H)
MK = {"all42": dict(marker="o", ms=5.2, mfc=None), "fair15": dict(marker="s", ms=4.4, mfc="white"),
      "long15": dict(marker="^", ms=5.0, mfc="white")}
OFF = {"all42": 0.0, "fair15": -0.22, "long15": 0.22}
for i, k in enumerate(K4):
    col = S.KING_COLORS[k]
    for p, _ in POOLS:
        st = MK[p]
        axC1.plot(PT[p][i], i + OFF[p], marker=st["marker"], ms=st["ms"], mec=col, mew=1.0,
                  mfc=col if st["mfc"] is None else st["mfc"], ls="none", zorder=3)
axC1.set_yticks(range(4))
axC1.set_yticklabels(["%s\nSec/SPI" % S.KING_NAMES[k] for k in K4], fontsize=6.5, linespacing=1.0)
axC1.set_ylim(3.55, -0.55)
axC1.set_xlim(0.60, 0.90)
axC1.set_xticks([0.6, 0.7, 0.8, 0.9])
axC1.set_xlabel("CS@0 recall")
axC1.grid(axis="x", color=S.GRID, lw=0.5)
axC1.set_axisbelow(True)
axC1.tick_params(axis="y", length=0)
axC1.spines["left"].set_visible(False)
hl = [Line2D([], [], marker=MK[p]["marker"], ms=MK[p]["ms"] - 0.4, mec=S.INK2,
             mfc=S.INK2 if MK[p]["mfc"] is None else "white", ls="none", label=lbl) for p, lbl in POOLS]
axC1.legend(handles=hl, loc="lower left", bbox_to_anchor=(-0.16, 1.03), ncol=3, fontsize=5.8, handletextpad=0.15,
            columnspacing=0.7, borderaxespad=0)

# ---------------- (c) right: mean weight per component in each C
axC2 = ax_in(4.08, C_BOT, 2.2, C_H)
xpos = np.arange(len(CS_))
axC2.axhline(1, color=S.INK2, lw=0.7, zorder=1)
axC2.text(-0.27, 0.93, "uniform", ha="left", va="top", fontsize=5.6, color=S.INK2)
for i, k in enumerate(K4):
    axC2.plot(xpos, MULT[i], color=S.KING_COLORS[k], lw=1.4, marker="o", ms=3.4, mec="white", mew=0.6, zorder=3)
ends = {k: MULT[i, -1] for i, k in enumerate(K4)}
lab_y = dict(ends)
order = sorted(K4, key=lambda k: ends[k])
for a1, a2 in zip(order, order[1:]):              # end labels at least 0.26 apart
    if lab_y[a2] - lab_y[a1] < 0.26:
        lab_y[a2] = lab_y[a1] + 0.26
xe = len(CS_) - 1
for k in K4:
    axC2.text(xe + 0.32, lab_y[k], S.KING_NAMES[k], ha="left", va="center", fontsize=6.2, clip_on=False)
    axC2.plot([xe + 0.06, xe + 0.28], [ends[k], lab_y[k]], color=S.KING_COLORS[k], lw=0.7, clip_on=False)
axC2.set_xticks(xpos)
axC2.set_xticklabels(["%d\n(%d)" % (c, n) for c, n in zip(CS_, NC)], fontsize=6.2, linespacing=1.0)
axC2.set_xlim(-0.3, len(CS_) - 0.7)
axC2.set_ylim(0, 4.0)
axC2.set_yticks([0, 1, 2, 3, 4])
axC2.grid(axis="y", color=S.GRID, lw=0.5)
axC2.set_axisbelow(True)
axC2.set_xlabel("Context window C (components per C)")
axC2.set_ylabel("Mean weight per component\n(× uniform)", linespacing=1.1)

S.panel_label(fig, 0.004, 1 - 0.02 / H_IN, "a")
S.panel_label(fig, 0.004, (B_BOT + B_H + 0.36) / H_IN, "b")
S.panel_label(fig, 0.004, (C_TOP + 0.30) / H_IN, "c")
S.save(fig, "Figure4")
