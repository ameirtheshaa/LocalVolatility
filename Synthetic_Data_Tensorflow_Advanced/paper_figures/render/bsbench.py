"""Stage 2 for Main Figure 4 (bsbench).  Reads data/bsbench.{npz,json} only (numpy + matplotlib).

The one question: does the recovered distribution put more probability on a large fall than Black-Scholes?

(a) tau = 0.373: densities of x = log(S_T / F_T) over the quoted range -- the recovered (NN) density (blue,
    solid) against a constant-volatility Black-Scholes lognormal at the market at-the-money-forward vol (grey
    dashed).  The thin vertical line at 0.8 F_T and its label are the one annotation, besides the maturity label.
    Dotting is reserved, package-wide, for strikes outside the quoted range, so there is no dotted line here.
(b) Q(S_T < 0.8 F_T) in percent against maturity.  Blue: recovered (the line joins the accepted maturities);
    grey dashed: Black-Scholes.  A maturity that failed an acceptance test (tau = 0.123: poor wing fit near the
    threshold) is an open marker with no line through or to it and no legend entry.  The dagger marks the
    tau = 0.2 point whose threshold lies below the lowest quoted strike (footnote in the caption).

The artwork names the objects and nothing else: both legends are the two short names LABEL_RECOVERED and
LABEL_BS.  What the quantities are (the digital identity), the quote brackets and the upper bound, the exclusion
rule and the strikes where the network departs from the quotes are explained in the manuscript text, not
drawn.  data/bsbench keeps the brackets (b_br_*); this renderer does not read them.

Maturities are written tau everywhere (panel text, the maturity axis, tick labels); T appears only in
S_T and F_T.
"""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import style as S

KEY = "bsbench"
Y_HEADROOM = 1.45                               # panel (a): ymax = Y_HEADROOM * highest peak (room for the legend)
MS_FILLED = 3.4
MS_OPEN = 3.9
MS_BS = 2.4
Y_FLOOR_PCT = 0.8                               # panel (b): the y axis starts this far below zero (percent)
Y_TOP_PCT = 25.0                                # panel (b): y axis top (percent); the legend sits in the empty upper left
DAGGER_SIZE = 14
DAGGER_OFFSET_PT = (4.0, -7.0)                  # dagger: right of the tau = 0.2 marker, in the strip between the lines
LINE_LABEL = r"$0.8F_T$"
LINE_LABEL_Y = 0.60                             # top of the 0.8 F_T label, as a fraction of the panel height
# Legend wording: one short name per object, the same two in both panels.  Constants of this figure (style.LABELS
# keeps its shared vocabulary).  The en dash of "Black-Scholes" goes through mathtext: a plain U+2013 would print
# a tofu box in cmr10 (see style.py).
LABEL_RECOVERED = "Recovered"
LABEL_BS = r"Black$\endash$Scholes"
XLABEL_A = r"$x=\log(S_T/F_T)$"
YLABEL_B = r"Probability of a fall below $0.8F_T$ (%)"
XLABEL_B = r"Maturity $\tau$ (years)"


class AcceptanceStop(RuntimeError):
    """The data say a maturity other than the expected one failed an acceptance test."""


def _check_acceptance(meta):
    acc = meta["acceptance"]
    if acc["stop"] or acc["deviations"]:
        raise AcceptanceStop(f"not rendering: acceptance deviations {acc['deviations']}")
    if list(acc["failed_taus"]) != list(acc["expected_failed_taus"]):
        raise AcceptanceStop(f"not rendering: failed maturities {acc['failed_taus']} differ from "
                             f"the expected {acc['expected_failed_taus']}")


def _panel_a(ax, arrays, meta):
    pa = meta["panel_a"]
    x, g_rec, g_bs = arrays["a_x"], arrays["a_g_rec"], arrays["a_g_bs"]
    nn, bs = S.ROLE["nn"], S.ROLE["bs"]
    ax.axvline(pa["x_alpha"], **S.ROLE["zero"], zorder=1)
    ax.plot(x, g_bs, **bs, zorder=2)
    ax.plot(x, g_rec, **nn, zorder=3)                                  # solid over the whole range
    ymax = Y_HEADROOM * max(float(g_rec.max()), float(g_bs.max()))
    ax.set_xlim(pa["x_lo"], pa["x_hi"])
    ax.set_ylim(0.0, ymax)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.text(pa["x_alpha"] + 0.012, LINE_LABEL_Y * ymax, LINE_LABEL, ha="left", va="top", fontsize=7)
    ax.text(0.035, 0.95, S.tau_label(pa["tau"]), transform=ax.transAxes, ha="left", va="top")
    ax.set_xlabel(XLABEL_A)
    ax.set_ylabel(r"Density of $x$")
    # an opaque white legend box without an outline: no curve may run behind it (the tests check the whole box)
    ax.legend([Line2D([], [], **nn), Line2D([], [], **bs)], [LABEL_RECOVERED, LABEL_BS], loc="upper right",
              borderaxespad=0.4, handlelength=1.8, frameon=True, framealpha=1.0, facecolor="white",
              edgecolor="none", fancybox=False, borderpad=0.4)
    S.panel_label(ax, "(a)")


def _panel_b(ax, arrays, meta):
    tau = arrays["b_tau"]
    q_rec, q_bs = 100.0 * arrays["b_Q_rec"], 100.0 * arrays["b_Q_bs"]       # percent
    acc = np.asarray(arrays["b_accepted"], dtype=bool)
    nn, bs = S.ROLE["nn"], S.ROLE["bs"]
    excl = {**S.ROLE["excluded"], "color": S.ROLE["excluded"]["mec"], "ms": MS_OPEN}   # marker only, no line

    ax.plot(tau, q_bs, **bs, marker="o", ms=MS_BS, mew=0, zorder=2)
    ax.plot(tau[acc], q_rec[acc], **nn, marker="o", ms=MS_FILLED, mew=0, zorder=3)
    ax.plot(tau[~acc], q_rec[~acc], **excl, zorder=4)         # open marker: no connector, no legend entry

    i_fn = int(np.argmin(np.abs(tau - meta["footnote"]["tau"])))        # the support-limited point
    ax.annotate(r"$^{\dagger}$", xy=(tau[i_fn], q_rec[i_fn]), xytext=DAGGER_OFFSET_PT,
                textcoords="offset points", ha="left", va="center", fontsize=DAGGER_SIZE)

    ax.set_xlim(0.04, 0.95)
    ax.set_ylim(-Y_FLOOR_PCT, Y_TOP_PCT)                # a little room below 0 so no marker is clipped
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(5.0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.set_xlabel(XLABEL_B)
    ax.set_ylabel(YLABEL_B)
    handles = [Line2D([], [], **nn, marker="o", ms=MS_FILLED, mew=0),       # the plotted line and markers
               Line2D([], [], **bs, marker="o", ms=MS_BS, mew=0)]           # (no entry for the open marker)
    ax.legend(handles, [LABEL_RECOVERED, LABEL_BS], loc="upper left", borderaxespad=0.4, handlelength=1.8)
    S.panel_label(ax, "(b)")


def draw(arrays, meta):
    """The figure (left open; the caller saves and closes it).  Refuses to draw if the data say
    that any maturity other than the expected one failed an acceptance test."""
    _check_acceptance(meta)
    S.use()
    fig, (ax_a, ax_b) = S.new_figure(
        KEY, ncols=2,
        gridspec_kw=dict(width_ratios=(1.35, 1.0), left=0.085, right=0.99, top=0.925, bottom=0.185,
                         wspace=0.30))
    _panel_a(ax_a, arrays, meta)
    _panel_b(ax_b, arrays, meta)
    return fig


def render(data_dir=None, out_root=None):
    """Load data/bsbench.*, draw, save F4_bsbench.{pdf,png}; returns (pdf_path, png_path)."""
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
