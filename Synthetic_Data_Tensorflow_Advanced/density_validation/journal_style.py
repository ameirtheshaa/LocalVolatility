#!/usr/bin/env python3
r"""Journal-mode publication style, built on top of the deck's pubstyle.py.

pubstyle.py targets the beamer deck (sans-serif Computer Modern, slide geometry). This
module targets a print journal instead: serif Computer Modern, single/double-column
widths, smaller fonts, no suptitles, panel tags "(a)"/"(b)" in the top-left corner. It
imports pubstyle via sys.path so the two styles cannot drift apart on the pieces they
share (colour helpers, check_fit, etc.), but journal_use() below REPLACES the rcParams
pubstyle.use() would install, since the two decks want different fonts/sizes/geometry.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FORWARD_TEST = os.path.join(
    os.path.dirname(HERE), "nn_boundary_deficit_results", "forward_test")
sys.path.insert(0, FORWARD_TEST)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pubstyle as PS  # noqa: E402  (re-exported for colour/geometry helpers, etc.)

# ---------------------------------------------------------------- geometry ----
SINGLE_COL_WIDTH = 3.4   # in
DOUBLE_COL_WIDTH = 7.0   # in

# ------------------------------------------------------------------ colour ----
NN_COLOR = "#1a3a6b"          # dark blue: the NN / autodiff route
RAW_FD_COLOR = "#d1495b"      # accent red: raw-quote finite differences
TRUTH_COLOR = "black"         # ground truth / reference lines
EXTRAP_BAND_COLOR = "#dddddd"  # light grey: extrapolation-region shading


def use():
    """Install the journal rcParams. Call once at the top of every journal figure script."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 120,

        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,

        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,

        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#000000",
        "text.color": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,

        "axes.grid": False,

        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,

        "lines.linewidth": 1.1,
        "lines.solid_capstyle": "round",

        "legend.frameon": False,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, s, dx=-0.15, dy=1.05):
    """Bold "(a)"/"(b)" panel tag at the top-left corner of `ax`, in axes coordinates."""
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8.0,
            fontweight="bold", va="bottom", ha="left")


def save(fig, stem, outdir):
    """Write outdir/<stem>.pdf (vector) and outdir/<stem>.png (400 dpi), bbox_inches='tight'."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p, dpi=400, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    for p in paths:
        print(f"  -> {p}  ({os.path.getsize(p)/1024:.0f} KB)")
    return paths
