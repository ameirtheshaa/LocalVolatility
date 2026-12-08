"""Stage 2 for Main Figure 3 (ivsmile).  Reads data/ivsmile.{npz,json} only (numpy + matplotlib).

Question: does the density reproduce the market?

2 x 3 grid, columns tau = 0.123, 0.373, 0.871; height ratios (2.2, 1).

Top row     implied vol (%): the market quotes ("Market", black dots) and the vol implied by the call
            prices reconstructed from the NN density ("From density", thick blue line).
Bottom row  one curve, "Difference": From density minus Market in vol points, on the strikes of the
            quotes, against a thin grey zero line.  A quote whose reconstructed price has no implied vol
            is left out of the difference.

One legend per row, both inside the first column's axes on empty ground (the top row's at the upper
right, the bottom row's at the lower right).  The maturity tau of each column is the only annotation.
"""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import style as S

KEY = "ivsmile"
X_PAD = 0.035                                   # x-axis margin beyond the quoted range (x units)
Y_PAD_FRAC = 0.06                               # y margin as a fraction of the data range
LABEL_MARKET = "Market"                         # black dots: the observed implied volatilities
LABEL_FROM_DENSITY = "From density"             # blue line: implied volatilities of the calls reconstructed from the density
LABEL_DIFFERENCE = "Difference"                 # From density minus Market, in vol points
XLABEL = r"$x=\log(K/F_T)$"                      # T only in the subscript of F_T; maturities are tau
PANEL_TAG = "(%s) "                              # panel label = tag + tau label, e.g. "(a) $\tau = 0.123$"
LEGEND_KW = dict(handlelength=1.5, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.15)


def _column(arrays, meta, tau):
    """Everything one column needs (vol in percent; iv_q_dens = the density's vol at the quote strikes)."""
    i = meta["constants"]["taus"].index(tau)
    sel = arrays["q_tau_idx"] == i
    return dict(
        i=i, x_q=arrays["q_x"][sel], iv_mkt=100.0 * arrays["q_iv_mkt"][sel],
        iv_q_dens=100.0 * arrays["q_iv_dens"][sel],
        x_d=arrays["d_x"][i], iv_d=100.0 * arrays["d_iv_dens"][i],
        x_lo=meta["per_tau"][i]["x_lo"], x_hi=meta["per_tau"][i]["x_hi"])


def difference(col):
    """The bottom-row curve of one column: (x, From density minus Market) in vol points on the quote strikes.
    A quote with no implied vol from the density (NaN) is left out."""
    d = col["iv_q_dens"] - col["iv_mkt"]
    ok = np.isfinite(d)
    return col["x_q"][ok], d[ok]


def bottom_ylim(arrays):
    """Shared y-limits of the bottom row: the range of the plotted difference (all maturities)
    plus a margin, so that no point is clipped."""
    vals = 100.0 * (np.asarray(arrays["q_iv_dens"], float) - np.asarray(arrays["q_iv_mkt"], float))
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


def draw(arrays, meta):
    """The figure (left open; the caller saves and closes it)."""
    S.use()
    taus = list(meta["panel_taus"])
    fig, axes = S.new_figure(
        KEY, nrows=2, ncols=len(taus), sharex="col",
        gridspec_kw=dict(height_ratios=(2.2, 1), left=0.078, right=0.993, top=0.925, bottom=0.125,
                         wspace=0.30, hspace=0.09))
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
        S.panel_label(top, PANEL_TAG % "abc"[c] + S.tau_label(tau))

        # ---- bottom row: From density minus Market, in vol points, on the quote strikes ----
        bot.axhline(0.0, **S.ROLE["zero"], zorder=1)
        bot.plot(*difference(col), **S.ROLE["metric"], zorder=3)
        bot.set_ylim(*ylim_bot)
        bot.yaxis.set_major_locator(MultipleLocator(5.0))
        bot.set_xlabel(XLABEL)

        for ax in (top, bot):
            ax.set_xlim(col["x_lo"] - X_PAD, col["x_hi"] + X_PAD)
            ax.xaxis.set_major_locator(MultipleLocator(0.2))

    axes[0, 0].set_ylabel("Implied vol. (%)")
    axes[1, 0].set_ylabel("Difference (vol pts)")

    # one legend per row, inside the first column's axes on empty ground: the top row's at the upper right of
    # panel (a) (the smile is low there), the bottom row's at the lower right (the difference is near zero there)
    axes[0, 0].legend([Line2D([], [], **S.ROLE["market"]), Line2D([], [], **S.ROLE["nn"])],
                      [LABEL_MARKET, LABEL_FROM_DENSITY], loc="upper right", **LEGEND_KW)
    axes[1, 0].legend([Line2D([], [], **S.ROLE["metric"])], [LABEL_DIFFERENCE], loc="lower right", **LEGEND_KW)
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
