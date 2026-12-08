"""Stage 2 of Main Figure 2 (key "selfconsistency"): reads data/selfconsistency.{npz,json} only.

The figure answers one question: are the two learned models consistent?  Short legends name the objects, the
axes are plain, and the only annotation is tau; the technical wording (definitions, percentiles, run counts)
belongs to the manuscript text, not to the artwork.

(a) tau = 0.373.  The density from the curvature of the NN price surface ("From prices", blue; dotted
    outside the trained strike range, shown lightly) against the density of the simulated local-volatility
    model ("From volatility", black dashed; the mean of the 16 independent runs), both convolved with the
    same Gaussian kernel, and a grey band, "Simulation variation": +-2 s.d. across the runs, the variability
    of ONE run.  No shading, no residual strip.
(b) "Difference": the distance between the curvature CDF and the empirical CDF of the simulation, averaged
    over the 16 runs, at the five maturities (dots joined by a line), against a grey band, "Simulation
    variation": the spread (median to 95th percentile) of the same distance for one run against the pool of
    the other 15, i.e. what the simulation noise alone produces.  The maturities are equally spaced
    (categorical axis, the tick labels give their values); the line and the band run through them.

numpy + matplotlib only (no TensorFlow).
Run:  python -m paper_figures.render.selfconsistency   (from Synthetic_Data_Tensorflow_Advanced)
"""
import os

import numpy as np
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import matplotlib.pyplot as plt

if __package__:
    from .. import data_io as D
    from .. import manifest as M
    from .. import style as S
else:                                   # run as a script: python paper_figures/render/selfconsistency.py
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import manifest as M
    from paper_figures import style as S

KEY = "selfconsistency"
DENSITY_SCALE = 1e4                     # densities are ~1e-4 per index point (axis label: x 10^-4)

# Legend wording, one module-level constant per string (as render/dax_rawfd.py does with LABEL_REPORTED); the
# shared style.LABELS dictionary is unchanged.  The grey band has one name in both panels.
LABEL_FROM_PRICES = "From prices"                # (a) the NN density: blue line
LABEL_FROM_VOL = "From volatility"               # (a) terminal law of the simulated local-vol model: black dashed
LABEL_VARIATION = "Simulation variation"         # (a) and (b): the grey band
LABEL_DIFFERENCE = "Difference"                  # (b) the dots joined by a line; also the y axis label

A_HEADROOM = 1.3                        # (a): y range = this x the NN peak, up to a tick (room for the legend)
A_TICK = 2.0                            # (a): y tick step (density in units of 1e-4)
B_HEADROOM = 1.2                        # (b): y range = this x the largest plotted value, up to a tick
B_TICK = 0.002                          # (b): y tick step; the distances are drawn unscaled
B_XPAD = 0.4                            # (b): x margin beyond the first and the last maturity (category units)
DIFF_MS = 4.0                           # (b): the dots of the difference line
LEGEND_KW = dict(loc="upper right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.3, handlelength=2.2,
                 labelspacing=0.3)      # both panels: upper right, above the data

# figure layout: absolute margins (inches), column ratios of the gridspec
LEFT, RIGHT, WSPACE = 0.085, 0.985, 0.27
BOTTOM_IN, TOP_IN = 0.44, 0.22
COL_RATIOS = (1.45, 1.0)                # (a) : (b)


def _panel_a(ax, a, meta):
    """The two densities of the representative maturity and the variation of one simulation run."""
    lo, hi = meta["trained_range"]
    K = a["a_K"]
    gA = DENSITY_SCALE * a["a_gA"]
    mean = DENSITY_SCALE * a["a_gB_mean"]            # the mean of the runs, not a single run
    sd = DENSITY_SCALE * a["a_gB_sd"]                # across-run s.d.: the variation of ONE run
    if not 1.0 <= gA.max() < 10.0:
        raise ValueError(f"peak density {gA.max():.3g} x 1e-4: the axis label assumes a 1e-4 scale")
    ax.set_xlim(*meta["panel_a"]["xlim"])
    band = ax.fill_between(K, mean - 2.0 * sd, mean + 2.0 * sd, zorder=1.6, **S.ROLE["band"])
    nn = S.ROLE["nn"]
    nn_lines = S.split_line(ax, K, gA, lo, hi, color=nn["color"], lw=nn["lw"], label=LABEL_FROM_PRICES,
                            zorder=3)                # dotted outside the trained range, no legend entry
    sim, = ax.plot(K, mean, zorder=4, label=LABEL_FROM_VOL, **S.ROLE["lv_sim"])
    ax.set_ylim(0.0, A_TICK * np.ceil(A_HEADROOM * gA.max() / A_TICK))     # empty band above the curves
    ax.yaxis.set_major_locator(MultipleLocator(A_TICK))
    ax.set_xlabel(r"Strike $K$")
    ax.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    ax.text(0.03, 0.95, S.tau_label(meta["panel_a"]["tau"]), transform=ax.transAxes,
            ha="left", va="top")
    solid = next(ln for ln in nn_lines if ln.get_label() == LABEL_FROM_PRICES)
    ax.legend([solid, sim, band], [LABEL_FROM_PRICES, LABEL_FROM_VOL, LABEL_VARIATION], **LEGEND_KW)
    S.panel_label(ax, "(a)")


def _panel_b(ax, a, meta):
    """The difference between the two distributions at each maturity against the simulation variation."""
    taus = a["taus"]
    x = np.arange(taus.size)
    diff = a["ks_seed_mean"]                         # mean over the runs of the distance between the two distributions
    ref_lo, ref_hi = a["floor_median"], a["floor_q95"]   # spread of the same distance with only simulation noise
    top = max(diff.max(), ref_hi.max())
    if not 1e-3 <= top < 1e-2:
        raise ValueError(f"largest plotted distance {top:.3g}: the y ticks assume a 1e-3 scale")
    band = ax.fill_between(x, ref_lo, ref_hi, zorder=1, **S.ROLE["band"])
    line, = ax.plot(x, diff, marker="o", ms=DIFF_MS, mew=0, zorder=3, label=LABEL_DIFFERENCE,
                    **S.ROLE["metric"])
    ax.set_xlim(-B_XPAD, taus.size - 1 + B_XPAD)
    ax.set_ylim(0.0, B_TICK * np.ceil(B_HEADROOM * top / B_TICK))     # empty band above the data holds the legend
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.3f}" for t in taus])
    ax.yaxis.set_major_locator(MultipleLocator(B_TICK))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel(r"Maturity $\tau$ (years)")
    ax.set_ylabel(LABEL_DIFFERENCE)
    ax.legend([line, band], [LABEL_DIFFERENCE, LABEL_VARIATION], **LEGEND_KW)
    S.panel_label(ax, "(b)")


def make_figure(data_dir=None):
    """Build the (unsaved) figure from data/: returns ``(fig, meta)``; the caller closes `fig`.

    Axes order: ``fig.axes == [(a), (b)]``: two panels of the same height side by side.
    """
    S.use()
    a, meta = D.load_data(KEY, data_dir)
    w, h = M.size(KEY)
    fig = plt.figure(figsize=(w, h))
    gs = fig.add_gridspec(1, 2, width_ratios=COL_RATIOS, left=LEFT, right=RIGHT,
                          bottom=BOTTOM_IN / h, top=1.0 - TOP_IN / h, wspace=WSPACE)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a, a, meta)
    _panel_b(ax_b, a, meta)
    return fig, meta


def render(data_dir=None, out_root=None):
    """Draw the figure from data/ and write F2_selfconsistency.{pdf,png}; return both paths."""
    fig, meta = make_figure(data_dir)
    try:
        return S.save(fig, meta["figure"]["out_stem"], out_root=out_root)
    finally:
        plt.close(fig)


def main():
    pdf, png = render()
    print(f"selfconsistency: wrote {pdf}\n                 and   {png}")


if __name__ == "__main__":
    main()
