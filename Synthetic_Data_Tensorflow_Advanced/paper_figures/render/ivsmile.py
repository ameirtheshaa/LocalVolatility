"""Stage 2 for Main Figure 3 (ivsmile).  Reads data/ivsmile.{npz,json} only (numpy + matplotlib).

2 x 3 grid, columns tau = 0.123, 0.373, 0.871; height ratios (2.2, 1).

Top row     implied vol (%): market quotes (black dots) and the vol implied by the call prices
            rebuilt from the recovered density (blue line).
Bottom row  differences in vol points, same x axis:
              density - NN   (blue line through the quotes): the density reprices the NN surface
                              essentially exactly, so the line lies on the zero line;
              NN - market    (black dots): the calibration's own misfit.
At tau = 0.123 a hatched span marks the three quotes whose reconstructed price lies below
discounted intrinsic value, where no implied vol exists (both rows).  One legend for the figure.
"""
import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import style as S

KEY = "ivsmile"
HATCH = "////"
HATCH_LW = 0.45                                 # thin hatch strokes
X_PAD = 0.035                                   # x-axis margin beyond the quoted range (x units)
Y_PAD_FRAC = 0.06                               # y margin as a fraction of the data range
LABEL_REC = "Recovered density"
LABEL_DENS_NN = r"Density $-$ NN"
LABEL_NN_MKT = r"NN $-$ market"
LABEL_UNDEFINED = "No implied vol (price below intrinsic)"


def _column(arrays, meta, tau):
    """Everything one column needs (vol in percent, differences in vol points)."""
    i = meta["constants"]["taus"].index(tau)
    sel = arrays["q_tau_idx"] == i
    return dict(
        i=i, x_q=arrays["q_x"][sel], iv_mkt=100.0 * arrays["q_iv_mkt"][sel],
        res_dn=arrays["q_res_dens_nn_vp"][sel], res_nm=arrays["q_res_nn_mkt_vp"][sel],
        x_d=arrays["d_x"][i], iv_d=100.0 * arrays["d_iv_dens"][i],
        x_lo=meta["per_tau"][i]["x_lo"], x_hi=meta["per_tau"][i]["x_hi"])


def bottom_ylim(arrays):
    """Shared y-limits of the bottom row: the range of both plotted differences (all maturities)
    plus a margin, so that no point is clipped."""
    vals = np.concatenate([np.asarray(arrays["q_res_dens_nn_vp"], float),
                           np.asarray(arrays["q_res_nn_mkt_vp"], float)])
    vals = vals[np.isfinite(vals)]
    lo, hi = float(vals.min()), float(vals.max())
    pad = Y_PAD_FRAC * (hi - lo) + 0.2
    return lo - pad, hi + pad


def _top_ylim(col):
    vals = np.concatenate([col["iv_mkt"], col["iv_d"]])
    vals = vals[np.isfinite(vals)]
    lo, hi = float(vals.min()), float(vals.max())
    pad = Y_PAD_FRAC * (hi - lo)
    return lo - pad, hi + pad


def _hatched_span(ax, lo, hi, color):
    """Unfilled hatched vertical span without an outline (hatch width fixed at creation)."""
    with matplotlib.rc_context({"hatch.linewidth": HATCH_LW}):
        return ax.axvspan(lo, hi, fill=False, edgecolor=color, hatch=HATCH, linewidth=0,
                          zorder=0.6)


def draw(arrays, meta):
    """The figure (left open; the caller saves and closes it)."""
    S.use()
    taus = list(meta["panel_taus"])
    fig, axes = S.new_figure(
        KEY, nrows=2, ncols=len(taus), sharex="col",
        gridspec_kw=dict(height_ratios=(2.2, 1), left=0.078, right=0.993, top=0.935, bottom=0.18,
                         wspace=0.30, hspace=0.09))
    grey = S.ROLE["zero"]["color"]
    und = meta["undefined"]
    ylim_bot = bottom_ylim(arrays)

    for c, tau in enumerate(taus):
        col = _column(arrays, meta, tau)
        top, bot = axes[0, c], axes[1, c]

        # ---- top row: implied vol (%) ----
        top.plot(col["x_d"], col["iv_d"], **S.ROLE["nn"], zorder=3)
        top.plot(col["x_q"], col["iv_mkt"], **S.ROLE["market"], zorder=4)
        ylo, yhi = _top_ylim(col)
        top.set_ylim(ylo, yhi)
        top.yaxis.set_major_locator(MultipleLocator(10.0 if yhi - ylo > 25.0 else 5.0))
        top.text(0.97, 0.95, S.tau_label(tau), transform=top.transAxes, ha="right", va="top")
        S.panel_label(top, "(" + "abc"[c] + ")")

        # ---- bottom row: differences in vol points ----
        bot.axhline(0.0, **S.ROLE["zero"], zorder=1)
        bot.plot(col["x_q"], col["res_dn"], **S.ROLE["nn"], zorder=3)
        bot.plot(col["x_q"], col["res_nm"], **S.ROLE["market"], zorder=4)
        bot.set_ylim(*ylim_bot)
        bot.yaxis.set_major_locator(MultipleLocator(5.0))
        bot.set_xlabel(r"$x = \log(K/F_\tau)$")

        for ax in (top, bot):
            ax.set_xlim(col["x_lo"] - X_PAD, col["x_hi"] + X_PAD)
            ax.xaxis.set_major_locator(MultipleLocator(0.2))
            if abs(tau - und["tau"]) < 1e-9:    # the quotes with no defined implied vol
                _hatched_span(ax, und["span_x"][0], und["span_x"][1], grey)

    axes[0, 0].set_ylabel("Implied vol. (%)")
    axes[1, 0].set_ylabel("Difference (vol pts)")

    # ONE legend for the whole figure, in the bottom margin below the x labels
    handles = [Line2D([], [], **S.ROLE["market"]), Line2D([], [], **S.ROLE["nn"]),
               Line2D([], [], **S.ROLE["nn"]), Line2D([], [], **S.ROLE["market"]),
               Patch(fill=False, edgecolor=grey, hatch=HATCH, linewidth=0)]
    labels = [S.LABELS["market"], LABEL_REC, LABEL_DENS_NN, LABEL_NN_MKT, LABEL_UNDEFINED]
    with matplotlib.rc_context({"hatch.linewidth": HATCH_LW}):
        fig.legend(handles, labels, loc="lower center", ncol=len(handles),
                   bbox_to_anchor=(0.5, 0.0), borderaxespad=0.15, handlelength=1.5,
                   handletextpad=0.5, columnspacing=1.2)
    return fig


def render(data_dir=None, out_root=None):
    """Load data/ivsmile.*, draw, save F3_ivsmile.{pdf,png}; returns (pdf_path, png_path)."""
    arrays, meta = D.load_data(KEY, data_dir)
    fig = draw(arrays, meta)
    try:
        return S.save(fig, M.figure(KEY)["out_stem"], out_root=out_root)
    finally:
        plt.close(fig)


def main():
    print("wrote", *render())


if __name__ == "__main__":
    main()
