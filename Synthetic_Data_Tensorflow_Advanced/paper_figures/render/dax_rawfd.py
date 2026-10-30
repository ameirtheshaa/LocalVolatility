"""Stage 2 for Main Figure 1 (key ``dax_rawfd``): DAX, 7 August 2001, tau = 0.373.

(a) the reported call prices (black dots) and the NN price curve (blue) over the trained strike range;
(b) the NN density from automatic differentiation (blue; dotted and shaded outside the quoted strike
    range) against the raw second differences of the quotes (vermilion diamonds; faded where the
    value is within the rounding bound of zero).  Linear y axis, so the spike heights are to scale.

Reads ``data/dax_rawfd`` only (written by extract/dax_rawfd.py); numpy + matplotlib, no TensorFlow.

Run:  ``python -m paper_figures.render.dax_rawfd``  (from Synthetic_Data_Tensorflow_Advanced).
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

_ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ADV not in sys.path:                     # also allow ``python render/dax_rawfd.py``
    sys.path.insert(0, _ADV)

from paper_figures import data_io, manifest as M, style as S      # noqa: E402

KEY = "dax_rawfd"
XLIM = (3400.0, 10200.0)                     # both panels: the trained range plus 200 points each side
DENSITY_SCALE = 1e4                          # panel (b) is drawn in units of 1e-4
WIDTH_RATIOS = (0.9, 1.1)                    # (b) carries the three-entry legend and the spikes

# Legend wording of panel (b): the shared vocabulary of style.LABELS, one name for the density ("NN density";
# the caption says how it is obtained, "automatic differentiation") and "rounding bound" like the caption.
# The faded entry keeps its two-space indent as a sub-entry of the line above.
LABEL_NN_DENSITY = S.LABELS["nn_density"]                         # "NN density"
LABEL_RAW_FD = S.LABELS["raw_fd"]                                 # "Second difference of quotes"
LABEL_RAW_FD_FADED = S.LABELS["raw_fd_faded"]                     # "  within rounding bound of zero"

# Legend wording of panel (a): the caption calls the quoted prices "reported prices" (their source is not documented in
# the data), and "Market quotes" would claim a source.  A constant local to this figure: no other figure draws
# style.LABELS["market"], and the shared vocabulary stays as tests/test_style.py pins it.
LABEL_REPORTED = "Reported prices"


def _legend(ax, order, right):
    """One legend per axes, entries in the given label order, right-aligned at axes fraction `right`
    (the end of the quoted strike range, so that it does not run into the shaded extrapolation strip)."""
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend([by_label[s] for s in order], order, loc="upper right", bbox_to_anchor=(right, 1.0),
              handlelength=1.5, labelspacing=0.35, borderaxespad=0.15, handletextpad=0.5)


def draw(arrays, meta):
    """Build the figure from the arrays / metadata of data/dax_rawfd (S.use() must be active)."""
    tau = meta["tau_rep"]
    q_lo, q_hi = meta["quoted_range"]
    Kq, Cq = arrays["Kq"], arrays["Cq"]
    K_curve, C_curve = arrays["K_curve"], arrays["Cnn_curve"]
    K_f, f_nn = arrays["K_f"], DENSITY_SCALE * arrays["f_nn"]
    Ki, fA = arrays["Kq_int"], DENSITY_SCALE * arrays["fA"]
    within = arrays["within"].astype(bool)

    fig, (axa, axb) = S.new_figure(KEY, ncols=2, width_ratios=WIDTH_RATIOS)
    fig.subplots_adjust(left=0.072, right=0.992, bottom=0.142, top=0.925, wspace=0.245)

    # ------------------------------------------------------------ (a) prices ----
    axa.plot(Kq, Cq, zorder=3, label=LABEL_REPORTED, **S.ROLE["market"])
    axa.plot(K_curve, C_curve, zorder=2, label=S.LABELS["nn_price"], **S.ROLE["nn"])
    top = 1.04 * float(max(Cq.max(), C_curve.max()))
    axa.set_xlim(*XLIM)
    axa.set_ylim(-0.025 * top, top)
    axa.set_xlabel(r"Strike $K$")
    axa.set_ylabel(r"Call price $C(K)$")
    axa.yaxis.set_major_locator(MultipleLocator(500))
    S.panel_label(axa, "(a)")
    axa.text(0.04, 0.05, S.tau_label(tau), transform=axa.transAxes, ha="left", va="bottom",
             fontsize=7)
    right = (q_hi - XLIM[0]) / (XLIM[1] - XLIM[0])             # axes fraction of the last quoted strike
    _legend(axa, [LABEL_REPORTED, S.LABELS["nn_price"]], right)

    # ----------------------------------------------------------- (b) density ----
    axb.set_xlim(*XLIM)
    S.shade_outside(axb, q_lo, q_hi)
    axb.axhline(0.0, zorder=1, **S.ROLE["zero"])
    axb.plot(Ki[within], fA[within], zorder=2, label=LABEL_RAW_FD_FADED, **S.ROLE["raw_fd_faded"])
    S.split_line(axb, K_f, f_nn, q_lo, q_hi, S.ROLE["nn"]["color"], S.ROLE["nn"]["lw"],
                 label=LABEL_NN_DENSITY, zorder=3)
    axb.plot(Ki[~within], fA[~within], zorder=4, label=LABEL_RAW_FD, **S.ROLE["raw_fd"])
    ytop = 1.07 * float(fA.max())
    axb.set_ylim(-0.045 * ytop, ytop)
    axb.set_xlabel(r"Strike $K$")
    axb.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    axb.yaxis.set_major_locator(MultipleLocator(10))
    S.panel_label(axb, "(b)")
    _legend(axb, [LABEL_NN_DENSITY, LABEL_RAW_FD, LABEL_RAW_FD_FADED], right)
    return fig


def render(out_root=None):
    """Draw the figure from data/dax_rawfd and write the PDF + PNG; returns both paths."""
    S.use()
    arrays, meta = data_io.load_data(KEY)
    fig = draw(arrays, meta)
    try:
        return S.save(fig, M.figure(KEY)["out_stem"], out_root=out_root)
    finally:
        plt.close(fig)


def main():
    pdf, png = render()
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
