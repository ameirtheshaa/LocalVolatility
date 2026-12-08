"""Constants for the journal figure set: figure list, quote ranges, tolerances, paths.

Constants plus three tiny lookup helpers.  Stdlib only: every other module (style, data_io,
prov, the extract and render stages) imports this one, so it must stay import-light.

FIGURES is the numbered sequence (Main 1-6, Appendix A1-A2); SUPPLEMENTARY lists figures that sit
outside it (S1), so adding one never renumbers the others.  figure() and size() look in both.
"""
import os

# ------------------------------------------------------------------ figures ----
DOUBLE_COL_IN = 7.0
SINGLE_COL_IN = 3.4
SINGLE_WIDE_COL_IN = 3.6                 # Figure 6 only: the width of render/option_vs_dax.py (FIG_SIZE = (3.6, 2.7))

_WIDTH_IN = {"double": DOUBLE_COL_IN, "single": SINGLE_COL_IN, "single_wide": SINGLE_WIDE_COL_IN}

# Ordered; `number` is the label in the paper ("A1", "A2" = appendix).  `short_title` is a
# plain-ASCII working title for logs / tables of contents, not the journal caption.
# `width` is "double" (7.0 in), "single" (3.4 in) or "single_wide" (3.6 in, Figure 6 only).
FIGURES = [
    dict(key="dax_rawfd", number="1", placement="main", out_stem="F1_dax_rawfd",
         width="double", height_in=2.7,
         short_title="DAX quotes: raw second differences vs NN density"),
    dict(key="selfconsistency", number="2", placement="main", out_stem="F2_selfconsistency",
         width="double", height_in=3.2,
         short_title="Self-consistency: NN density vs local-vol terminal law"),
    dict(key="ivsmile", number="3", placement="main", out_stem="F3_ivsmile",
         width="double", height_in=3.4,
         short_title="Density-reconstructed implied-vol smile vs market smile"),
    dict(key="bsbench", number="4", placement="main", out_stem="F4_bsbench",
         width="double", height_in=2.6,
         short_title="Recovered density vs Black-Scholes benchmark"),
    dict(key="realised", number="5", placement="main", out_stem="F5_realised",
         width="single", height_in=2.6,
         short_title="Realised DAX vs 7 Aug 2001 risk-neutral densities"),
    dict(key="option_vs_dax", number="6", placement="main", out_stem="F6_option_vs_dax",
         width="single_wide", height_in=2.7,
         short_title="Realised DAX closes vs option-implied density at the longest maturity"),
    dict(key="synth_benchmark", number="A1", placement="appendix",
         out_stem="A1_synth_benchmark", width="double", height_in=2.6,
         short_title="Synthetic benchmark: raw-quote FD vs NN density vs exact"),
    dict(key="extraction_check", number="A2", placement="appendix",
         out_stem="A2_extraction_check", width="single", height_in=2.6,
         short_title="Derivative extraction: autodiff vs finite-difference step sweep"),
]

# Supplementary figures, outside the numbered sequence above (FIGURES keeps its order and its keys).
# S1: the committed full 316-close realised window, a sensitivity check on Main Figure 5.
SUPPLEMENTARY = [
    dict(key="realised_extended", number="S1", placement="supplementary",
         out_stem="F5S_realised_extended_window", width="single", height_in=2.6,
         short_title="Realised DAX over the full 316-close window vs 7 Aug 2001 risk-neutral densities"),
]

# --------------------------------------------------------- data / market facts ----
TAUS = (0.123, 0.200, 0.373, 0.603, 0.871)
REP_TAU = 0.373

# Lowest / highest quoted strike per maturity.
QUOTED_RANGE = {0.123: (3800., 8400.), 0.200: (4800., 7000.), 0.373: (3600., 10000.),
                0.603: (3600., 8000.), 0.871: (3600., 9000.)}
TRAINED_RANGE = (3600., 10000.)
GRID_RANGE = (100., 15000.)

# Fig 4 rule: a downside threshold is "supported" if it lies within
#   [max(3600, lowest quote - SUPPORT_MARGIN), min(10000, highest quote + SUPPORT_MARGIN)].
SUPPORT_MARGIN = 250.0

# Rounding tolerances on second differences of quotes.  EPS_ROUND is half the 0.001
# quotation step; EPS_ROUND_CONSERVATIVE is the full step.
EPS_ROUND = 0.0005
EPS_ROUND_CONSERVATIVE = 0.001

S0 = 5752.51
R = 0.04
QUOTE_DATE = "7 August 2001"
N_CALLS = 217
N_INTERIOR = 207

# -------------------------------------------------------------------- paths ----
PF = os.path.dirname(os.path.abspath(__file__))        # .../Synthetic_Data_Tensorflow_Advanced/paper_figures
ADV = os.path.dirname(PF)                               # .../Synthetic_Data_Tensorflow_Advanced
W0 = os.path.dirname(ADV)                               # this worktree root

DATA_DIR = os.path.join(PF, "data")
OUT_PDF = os.path.join(PF, "out", "pdf")
OUT_PNG = os.path.join(PF, "out", "png")
OUT_GRAY = os.path.join(PF, "out", "gray")

# Frozen, unmodified snapshots of figure inputs that live only in other worktrees (see
# provenance/PROVENANCE.json).  Read-only.
SNAP_W1 = os.path.join(PF, "provenance", "snapshots", "selfconsistency_W1")
SNAP_W2 = os.path.join(PF, "provenance", "snapshots", "ivbs_W2")

# Byte-identical copies, kept INSIDE the package, of inputs that used to be read from elsewhere in the
# repository (provenance/PROVENANCE.json: `w0_caches` and `realised_W3`).  The archive-runnable extracts
# read these, so they need nothing outside paper_figures/ for these inputs.
W0_CACHES = os.path.join(PF, "provenance", "w0_caches")                  # fig1/2/3_data.npz (pinned pub3 caches)
SNAP_W3 = os.path.join(PF, "provenance", "snapshots", "realised_W3")     # the five merged realised-figure files
FT_W3 = os.path.join(SNAP_W3, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                     "forward_test")

# Repository locations.  NOT part of the package: a read through PUB3 or FT is repository-only (the stats
# json of the pinned pub3 caches, d2surface.py, forward_test.py).  The files that were copied above are
# read through W0_CACHES / FT_W3 instead.
PUB3 = os.path.join(ADV, "presentation", "figures", "forward_density", "pub3")
FT = os.path.join(ADV, "nn_boundary_deficit_results", "forward_test")

# The main checkout holds the frozen trained models; relocatable through the environment.
MAIN = os.environ.get(
    "LV_MAIN",
    "/Users/ameirshaa/Dropbox/School/Graduate/CERN/Temp_Files/Temp_Stuff/Git/LocalVolatility")
_MAIN_ADV = os.path.join(MAIN, "Synthetic_Data_Tensorflow_Advanced")
FWD_MODELS = os.environ.get(
    "FWD_MODELS", os.path.join(_MAIN_ADV, "nn_boundary_deficit_results", "dax_expk", "models"))
FWD_DATA = os.environ.get(
    "FWD_DATA", os.path.join(_MAIN_ADV, "nn_boundary_deficit_results", "dax_expk", "data"))
FIG1_RUNS = os.environ.get(
    "FIG1_RUNS", os.path.join(_MAIN_ADV, "models", "runs", "fig1_noise_sweep"))

# Frozen model directories guarded by prov.check_model_dirs() (names as in
# provenance/model_integrity_baseline.json).
MODEL_DIRS = {"nbexpk7": os.path.join(FWD_MODELS, "nbexpk7"),
              "fig1_noise_sweep": FIG1_RUNS}

_BY_KEY = {f["key"]: f for f in FIGURES + SUPPLEMENTARY}


# ------------------------------------------------------------------ helpers ----
def figure(key):
    """The manifest entry for `key` (a copy: mutating it does not touch FIGURES or SUPPLEMENTARY)."""
    try:
        return dict(_BY_KEY[key])
    except KeyError:
        raise KeyError(f"unknown figure key {key!r}; known: {[f['key'] for f in FIGURES + SUPPLEMENTARY]}") from None


def size(key):
    """(width_in, height_in) of figure `key`: single / double / single_wide column width, per-figure height."""
    f = figure(key)
    try:
        width = _WIDTH_IN[f["width"]]
    except KeyError:
        raise ValueError(f"figure {key!r}: width must be one of {sorted(_WIDTH_IN)}, got {f['width']!r}") from None
    return (width, float(f["height_in"]))


def tau_key(t):
    """The canonical maturity from TAUS equal to `t` within 1e-9; ValueError if none is."""
    t = float(t)
    for c in TAUS:
        if abs(c - t) <= 1e-9:
            return c
    raise ValueError(f"tau {t!r} is not one of the manifest maturities {TAUS}")
