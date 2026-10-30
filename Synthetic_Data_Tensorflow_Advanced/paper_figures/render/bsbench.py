"""Stage 2 for Main Figure 4 (bsbench).  Reads data/bsbench.{npz,json} only (numpy + matplotlib).

(a) tau = 0.373: densities of x = log(S_T / F_T) over the quoted range -- the NN density (blue, solid
    throughout) against a constant-volatility Black-Scholes lognormal at the market at-the-money-forward
    vol (grey dashed); the thin vertical line marks the downside threshold 0.8 F_T.  The wing
    x > x_dotted_from (K >= 7200, the start of the upside shortfall of Figure 3: from there on every
    quoted strike has an NN call price at least 33% below the market price) is a light hatched span
    behind the curves; it stops a little below the legend box, so that no hatch lies under the box and
    no hatch edge coincides with an edge of the box (see WING_GAP_PT).  Dotting is reserved,
    package-wide, for strikes outside the quoted range, so there is no dotted line anywhere in this panel.
(b) Q(S_T < 0.8 F_T) in percent against maturity.  Blue: NN (digital identity
    1 + e^{r tau} dC_NN/dK at K = 0.8 F_T); grey dashed: Black-Scholes.  Black brackets, drawn a little
    to the right of the markers: the model-free bracket of the same probability from first differences
    of the quoted call prices (a vertical bar with caps; a short horizontal tick where the two
    neighbouring differences coincide; a cap with a downward arrow where 0.8 F_T lies below the first
    midpoint and only an upper bound exists; the legend has an entry for that glyph).  A maturity that
    failed an acceptance test (tau = 0.123: poor wing fit near the threshold) is an open marker with no
    line through or to it and a grey bracket of the same glyph as the black ones; its quoted bracket
    is only 0.09 percentage points tall, below the pen width on the page, so it reads as a short tick.
    The dagger marks the tau = 0.2 point whose threshold lies below the lowest quoted strike (footnote
    in the caption).

Maturities are written tau everywhere (panel text, the maturity axis, tick labels); T appears only in
S_T and F_T (the discount exponent is e^{r tau}).
"""
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import style as S

KEY = "bsbench"
Y_HEADROOM = 1.45                               # panel (a): ymax = Y_HEADROOM * highest peak (room for the legend)
HATCH = "\\" * 4                                # panel (a) wing: backslashes; figure 3's hatch is "////" (another meaning)
HATCH_LW = 0.45                                 # thin hatch strokes
MS_FILLED = 3.4
MS_OPEN = 3.9
MS_BS = 2.4
Y_FLOOR_PCT = 0.8                               # panel (b): the y axis starts this far below zero (percent)
Y_TOP_PCT = 25.0                                # room for the four-line legend above the highest bracket
DAGGER_SIZE = 14
DAGGER_OFFSET_PT = (4.0, -7.0)                  # dagger: right of the tau = 0.2 marker, in the strip between the lines
BR_DX = 0.04                                    # brackets sit this far (years) to the right of the markers
BR_CAP_PT = 5.0                                 # width of a bracket cap (points)
BR_LW = 0.7                                     # bar and cap line width
UB_ARROW_PT = 8.0                               # cap-to-arrow-tip length of an upper-bound glyph (points)
UB_ARROW = dict(arrowstyle="<|-", lw=BR_LW, shrinkA=0.0, shrinkB=0.0, mutation_scale=6.0)   # its arrow (plot and legend)
WING_GAP_PT = 2.0                               # panel (a): the hatched wing stops this far below the legend box
LEGEND_B_HANDLEHEIGHT = 1.1                     # the bracket glyph needs a taller handle box than a line
LINE_LABEL = r"$0.8F_T$"
LINE_LABEL_Y = 0.60                             # top of the 0.8 F_T label, as a fraction of the panel height
EXCLUDED_LABEL = "excluded (open; grey bracket)"
BRACKET_LABEL = "quote first differences (bracket)"
UPPER_BOUND_LABEL = "upper bound only"           # panel (b): the cap with a downward arrow (tau = 0.2)
DIGITAL_LABEL = "NN (digital identity)"          # panel (b)
XLABEL_A = r"$x=\log(S_T/F_T)$"
YLABEL_B = r"$Q(S_T<0.8F_T)$ (%)"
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


def wing_label(panel_a):
    """Legend text of the hatched wing; the percentage is the floor of the smallest NN shortfall there."""
    return rf"quoted strikes, NN $\geq$ {panel_a['shortfall_pct_floor']}% below market"


def _bracket_style(color):
    """A thin vertical bar with a cap at each end (the cap is a '_' marker: its width is in points)."""
    return dict(color=color, ls="-", lw=BR_LW, marker="_", ms=BR_CAP_PT, mew=BR_LW, solid_capstyle="butt")


class _BracketHandler(HandlerBase):
    """Legend glyph of a quote bracket: a thin vertical bar with a short cap at each end."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x = -xdescent + 0.5 * width
        yc = -ydescent + 0.5 * height
        half = 0.5 * height - 0.5 * BR_LW                      # keep the end caps inside the handle box
        return [Line2D([x, x], [yc - half, yc + half], transform=trans, **_bracket_style("k"))]


class _UpperBoundHandler(HandlerBase):
    """Legend glyph of an upper bound: a cap with the arrow of the plot pointing down from it.

    The same style as the arrow in the plot (UB_ARROW, black); the glyph spans the handle box top to bottom,
    like the bar of the bracket glyph, so it is a little shorter than the arrow in the plot (UB_ARROW_PT)."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x = -xdescent + 0.5 * width
        top = -ydescent + height - 0.5 * BR_LW                  # the cap and the arrow tip stay inside the box
        tip = -ydescent + 0.5 * BR_LW
        cap = Line2D([x], [top], transform=trans, **{**_bracket_style("k"), "ls": "none"})
        arrow = FancyArrowPatch((x, tip), (x, top), transform=trans, color="k", **UB_ARROW)
        return [cap, arrow]


def _hatched_wing(ax, lo, hi, color, top):
    """Unfilled hatched vertical span without an outline, from the bottom of the panel up to `top` (an axes
    fraction); the hatch width is fixed at creation."""
    with matplotlib.rc_context({"hatch.linewidth": HATCH_LW}):
        return ax.axvspan(lo, hi, ymin=0.0, ymax=top, fill=False, edgecolor=color, hatch=HATCH, linewidth=0,
                          zorder=0.6)


def _wing_top(ax, legend):
    """Height (axes fraction) at which the hatched wing stops: WING_GAP_PT below the legend box.

    Run to the top of the panel behind the opaque legend box, the hatch is clipped at the same edges as the
    box (the panel's top and right edges); a PDF viewer then composites the antialiased edge pixels so that the
    stroke ends show through as a row of dashes above the legend and a column of dots at its right.  With no
    hatch behind the box and no coincident edge there is nothing to show through."""
    fig = ax.figure
    box = legend.get_window_extent(fig.canvas.get_renderer())
    return (box.y0 - WING_GAP_PT * fig.dpi / 72.0 - ax.bbox.y0) / ax.bbox.height


def _panel_a(ax, arrays, meta):
    pa = meta["panel_a"]
    x, g_rec, g_bs = arrays["a_x"], arrays["a_g_rec"], arrays["a_g_bs"]
    nn, grey = S.ROLE["nn"], S.ROLE["zero"]["color"]
    ax.axvline(pa["x_alpha"], **S.ROLE["zero"], zorder=1)
    ax.plot(x, g_bs, **S.ROLE["bs"], zorder=2)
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
    with matplotlib.rc_context({"hatch.linewidth": HATCH_LW}):
        wing = Patch(fill=False, edgecolor=grey, hatch=HATCH, linewidth=0)
    # an opaque white legend box (a safeguard: the wing stops below it, so no hatch should reach the text)
    leg = ax.legend([Line2D([], [], **nn), Line2D([], [], **S.ROLE["bs"]), wing],
                    [S.LABELS["nn_density"], S.LABELS["bs"], wing_label(pa)], loc="upper right",
                    borderaxespad=0.0, handlelength=1.8, frameon=True, framealpha=1.0, facecolor="white",
                    edgecolor="none", fancybox=False, borderpad=0.4)
    _hatched_wing(ax, pa["x_dotted_from"], pa["x_hi"], grey, _wing_top(ax, leg))   # the misfit wing, behind the curves
    S.panel_label(ax, "(a)")


def _brackets(ax, tau, accepted, lo, hi, ub):
    """The model-free brackets (percent): one glyph per maturity, offset to the right of the markers.

    lo, hi finite   vertical bar from lo to hi with a cap at each end (a short horizontal tick where
                    lo == hi: the neighbouring first differences coincide)
    only ub finite  a cap at ub and a short arrow pointing down from it (an upper bound only)
    Excluded maturities are drawn in grey, accepted ones in black.  Returns the glyph artists.
    """
    artists = []
    for t, ok, a, b, u in zip(tau, accepted, lo, hi, ub):
        colour = "k" if ok else S.ROLE["zero"]["color"]
        x = float(t) + BR_DX
        if np.isfinite(a) and np.isfinite(b):
            artists += ax.plot([x, x], [a, b], zorder=3.5, **_bracket_style(colour))
        elif np.isfinite(u):
            artists += ax.plot([x], [u], zorder=3.5, **{**_bracket_style(colour), "ls": "none"})
            artists.append(ax.annotate(
                "", xy=(x, float(u)), xycoords="data", xytext=(0.0, -UB_ARROW_PT), textcoords="offset points",
                arrowprops={**UB_ARROW, "color": colour}, zorder=3.5, annotation_clip=False))
    return artists


def _panel_b(ax, arrays, meta):
    tau = arrays["b_tau"]
    q_rec, q_bs = 100.0 * arrays["b_Q_rec"], 100.0 * arrays["b_Q_bs"]       # percent
    acc = np.asarray(arrays["b_accepted"], dtype=bool)
    nn, bs = S.ROLE["nn"], S.ROLE["bs"]
    excl = {**S.ROLE["excluded"], "color": S.ROLE["excluded"]["mec"], "ms": MS_OPEN}   # marker only, no line

    ax.plot(tau, q_bs, **bs, marker="o", ms=MS_BS, mew=0, zorder=2)
    ax.plot(tau[acc], q_rec[acc], **nn, marker="o", ms=MS_FILLED, mew=0, zorder=3)
    ax.plot(tau[~acc], q_rec[~acc], **excl, zorder=4)         # no connector: no line reaches this marker
    _brackets(ax, tau, acc, 100.0 * arrays["b_br_lo"], 100.0 * arrays["b_br_hi"], 100.0 * arrays["b_br_ub"])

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
    bracket = Line2D([], [], **_bracket_style("k"))
    upper = Line2D([], [], **{**_bracket_style("k"), "ls": "none"})       # a cap; its handler adds the arrow
    # The upper-bound entry is last: put under the bracket entry instead, the long "excluded" label would end
    # beside the cap of the tau = 0.603 bracket (1.8 pt of clearance; the legend ink must keep 2 pt).
    handles = [Line2D([], [], **nn, marker="o", ms=MS_FILLED, mew=0),
               Line2D([], [], **bs, marker="o", ms=MS_BS, mew=0),
               bracket,
               Line2D([], [], **excl),
               upper]
    ax.legend(handles, [DIGITAL_LABEL, S.LABELS["bs"], BRACKET_LABEL, EXCLUDED_LABEL, UPPER_BOUND_LABEL],
              loc="upper left", borderaxespad=0.4, handlelength=1.8, handleheight=LEGEND_B_HANDLEHEIGHT,
              handler_map={bracket: _BracketHandler(), upper: _UpperBoundHandler()})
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
