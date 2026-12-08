"""Stage 2 for Appendix A2 (key ``extraction_check``): autodiff against central differences of the
same network, as a function of the step h.

Log-log axes.  Black line with small markers: mean over the five maturities of the mean (over strikes)
relative difference |FD_h - AD| / max|AD|; grey band: min-max over maturities; dashed grey lines:
reference powers h^-2 (float32 round-off branch) and h^+2 (truncation branch), offset from the data
so they do not sit on top of it; the fitted slopes of the two branches are written next to them;
thin solid mid-grey vertical line behind the data (solid, so that it cannot be read as a third
reference power): the smallest mean difference on the 1-2-5 grid of steps that was evaluated, h = 50,
labelled "Grid minimum" in the legend and "h = 50" next to the line (a grid minimum, not an optimum).

Reads ``data/extraction_check`` only (written by extract/extraction_check.py); numpy + matplotlib, no
TensorFlow.

Run:  ``python -m paper_figures.render.extraction_check``  (from Synthetic_Data_Tensorflow_Advanced).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

_ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ADV not in sys.path:                     # also allow ``python render/extraction_check.py``
    sys.path.insert(0, _ADV)

from paper_figures import data_io, manifest as M, style as S      # noqa: E402

KEY = "extraction_check"
XLIM = (0.07, 1200.0)
YLIM = (3e-5, 150.0)
REF_OFFSET = 0.5                             # reference lines run at 0.5 x the lower edge of the band
REF_ANCHOR = {"round": 0.2, "trunc": 400.0}  # steps at which the reference lines are anchored
MARKER_MS = 2.4
H_STAR_LW = 0.6                              # the grid-minimum line: thinner than the dashed references (0.8)
LABEL_GRID_MIN = "Grid minimum"                # legend entry of that line


def _nearest(hs, h):
    return int(np.argmin(np.abs(np.log(hs) - np.log(h))))


def draw(arrays, meta):
    """Build the figure from the arrays / metadata of data/extraction_check (S.use() must be active)."""
    hs, mean = arrays["hs"], arrays["overall_mean"]
    lo, hi = arrays["band_lo"], arrays["band_hi"]
    sl = meta["slopes"]
    h_star = meta["h_star"]

    fig, ax = S.new_figure(KEY)
    fig.subplots_adjust(left=0.195, right=0.975, bottom=0.16, top=0.965)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)

    ax.fill_between(hs, lo, hi, zorder=1, label="Range over maturities", **S.ROLE["band"])
    ax.plot(hs, mean, marker="o", ms=MARKER_MS, mew=0, zorder=3, label="Mean over maturities",
            **S.ROLE["metric"])

    # reference powers over the two fit windows, parallel to the data and below the band
    for name, power in (("round", -2.0), ("trunc", 2.0)):
        h_a = hs[_nearest(hs, REF_ANCHOR[name])]
        y_a = REF_OFFSET * lo[_nearest(hs, REF_ANCHOR[name])]
        h_ref = np.array([sl[name]["h_lo"], sl[name]["h_hi"]])
        ax.plot(h_ref, y_a * (h_ref / h_a) ** power, zorder=2,
                label=r"$\propto h^{\pm 2}$" if name == "round" else "_nolegend_",
                **S.ROLE["ref_slope"])

    # the grid minimum (the step with the smallest mean difference among those evaluated): thin, solid,
    # mid-grey (the grey of the role table), behind the data
    ax.axvline(h_star, zorder=0, color=S.ROLE["bs"]["color"], ls="-", lw=H_STAR_LW, label=LABEL_GRID_MIN)
    ax.text(h_star * 1.12, 5.5e-5, rf"$h = {h_star:g}$", ha="left", va="center", fontsize=7)

    # fitted slopes of the two branches (two decimals, from the data)
    ax.text(0.55, 4.5, rf"slope ${sl['round']['slope']:.2f}$", ha="left", va="center", fontsize=7)
    ax.text(600.0, 2.8e-2, rf"slope $+{sl['trunc']['slope']:.2f}$", ha="right", va="center",
            fontsize=7)

    ax.set_xlabel(r"Finite-difference step $h$ (index points)")
    ax.set_ylabel("Mean difference relative to peak")
    order = ["Mean over maturities", "Range over maturities", r"$\propto h^{\pm 2}$", LABEL_GRID_MIN]
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend([by_label[s] for s in order], order, loc="lower left", handlelength=1.6,
              labelspacing=0.35, borderaxespad=0.3, handletextpad=0.5)
    return fig


def render(out_root=None):
    """Draw the figure from data/extraction_check and write the PDF + PNG; returns both paths."""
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
