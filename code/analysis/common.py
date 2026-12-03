# -*- coding: utf-8 -*-
"""Shared helpers for the figure scripts: paths, data loading, statistics, number formatting and figure style.

Statistics follow Section 2.6 and Supplementary Section S1.6 of the paper:
  * per-protein paired bootstrap, N = 2000 resamples, 95% percentile interval,
    two-sided p = min(1, 2 * min(Pr[d* <= 0], Pr[d* >= 0]));
  * proteins are sorted by accession before resampling and every call starts a new
    np.random.RandomState(12345), so a given comparison on a given protein set always gets the same interval;
  * Holm step-down correction within a correction family.
Numbers shown in the figures are rounded half up (0.0625 -> 0.063), as in the paper.
"""
import csv
import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATASET = os.path.join(ROOT, "Dataset")
SOURCE_DATA = os.path.join(HERE, "source_data")
OUT_DIR = os.environ.get("GENSIGNALP_FIG_DIR", os.path.join(HERE, "output"))

# Liberation Sans (SIL Open Font License, see fonts/LICENSE) is bundled so that the layout matches the paper figures
for _f in os.listdir(os.path.join(HERE, "fonts")):
    if _f.endswith(".ttf"):
        fm.fontManager.addfont(os.path.join(HERE, "fonts", _f))

SEED, N_BOOT = 12345, 2000


# ---------------------------------------------------------------- data
def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_independent():
    return read_tsv(os.path.join(DATASET, "Independent", "Independent688.tsv"))


def load_structure():
    return read_tsv(os.path.join(DATASET, "Structure", "Structure57.tsv"))


def cs_hit(row, method):
    """CS@0 hit: predicted type equals the true type and the predicted cleavage site equals the true one."""
    cs = row[method + "_cs"]
    return float(row[method + "_type"] == row["truth_type"] and cs not in ("", "NA") and int(cs) == int(row["truth_cs"]))


# ---------------------------------------------------------------- statistics
def resample_idx(accs, n_boot=N_BOOT, seed=SEED):
    """(n_boot, n) index matrix into `accs` (original order); resampling is done over the accession-sorted list."""
    accs = list(accs)
    n = len(accs)
    assert n and len(set(accs)) == n, "accessions must be non-empty and unique"
    perm = np.array(sorted(range(n), key=accs.__getitem__), dtype=np.intp)
    return perm[np.random.RandomState(seed).randint(0, n, size=(n_boot, n))]


def paired_diff(accs, hA, hB):
    """Paired bootstrap of mean(hA) - mean(hB): returns (delta, ci_low, ci_high, p)."""
    hA, hB = np.asarray(hA, float), np.asarray(hB, float)
    idx = resample_idx(accs)
    d = hA[idx].mean(1) - hB[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return float(hA.mean() - hB.mean()), float(lo), float(hi), p


def count_ci(accs, h):
    """Count of hits and its bootstrap 95% interval: returns (count, ci_low, ci_high)."""
    h = np.asarray(h, float)
    c = h[resample_idx(accs)].sum(1)
    lo, hi = np.percentile(c, [2.5, 97.5])
    return int(h.sum()), float(lo), float(hi)


def holm(ps):
    """Holm step-down adjusted p values, in the order of `ps`."""
    m = len(ps)
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(sorted(range(m), key=lambda i: ps[i])):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- number formatting (round half up)
def hu(x, nd):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def f(x, nd=3):
    """Fixed-point string, rounded half up."""
    return "%.*f" % (nd, hu(x, nd))


def fs(x, nd=3):
    """Signed fixed-point string with a true minus sign (+0.025 / −0.010)."""
    return ("%+.*f" % (nd, hu(x, nd))).replace("-", "−")


def pv(p):
    """p value as in the paper: < 0.001; 3 decimals below 0.01; otherwise 2 decimals (3 if that would read 0.01)."""
    if p < 0.001:
        return "< 0.001"
    if p < 0.01:
        return f(p, 3)
    s2 = f(p, 2)
    return f(p, 3) if float(s2) == 0.01 else s2


def pclause(p):
    v = pv(p)
    return "p " + v if v.startswith("<") else "p = " + v


# ---------------------------------------------------------------- figure style
MM = 1 / 25.4
FULL_W = 178 * MM            # double-column width

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
NEUTRAL, NEUTRAL_LIGHT = "#b9b7b0", "#e4e3de"
OURS, OURS_DARK = "#2a78d6", "#1c5cab"
DIV_POS, DIV_MID, DIV_NEG = "#2a78d6", "#f0efec", "#e34948"

ENCS = ["prott5", "esm2", "prostt5"]
ENC_NAMES = {"prott5": "ProtT5-XL", "esm2": "ESM-2-3B", "prostt5": "ProstT5"}
ENC_COLORS = {"prott5": "#2a78d6", "esm2": "#eb6834", "prostt5": "#1baf7a"}
KINGDOMS = ["EUKARYA", "NEGATIVE", "POSITIVE", "ARCHAEA"]
KING_NAMES = {"EUKARYA": "Eukarya", "NEGATIVE": "Gram−", "POSITIVE": "Gram+", "ARCHAEA": "Archaea"}
KING_COLORS = {"EUKARYA": "#6250d6", "NEGATIVE": "#008300", "POSITIVE": "#e87ba4", "ARCHAEA": "#eda100"}
TYPE_NAMES = {"SP": "Sec/SPI", "LIPO": "Sec/SPII", "TAT": "Tat/SPI", "TATLIPO": "Tat/SPII", "PILIN": "Sec/SPIII"}
OURS_NAME = "GenSignalP"
# the 14 (W, C) windows, in the component order of the soft-voting weight tables (within each encoder)
WCS = [(50, 50), (50, 70), (50, 100), (50, 150), (50, 200), (60, 60), (60, 70), (60, 100), (60, 150), (60, 200),
       (70, 70), (70, 100), (70, 150), (70, 200)]


def setup():
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600, "figure.dpi": 150,
    })


def panel_label(fig, x, y, s):
    fig.text(x, y, s, fontsize=9, fontweight="bold", ha="left", va="top", transform=fig.transFigure)


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, "%s.%s" % (name, ext))
        fig.savefig(p, dpi=600 if ext == "png" else None, facecolor="white")
        print("wrote", os.path.relpath(p, ROOT))


def write_table(name, cols, rows):
    """Write the numbers behind a figure to output/<name>.tsv."""
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, name + ".tsv")
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    print("wrote", os.path.relpath(p, ROOT))
