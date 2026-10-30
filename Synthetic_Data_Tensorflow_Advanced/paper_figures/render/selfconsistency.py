"""Stage 2 of Main Figure 2 (key "selfconsistency"): reads data/selfconsistency.{npz,json} only.

(a) tau = 0.373, two stacked axes that share the strike axis.
    Main: density from the curvature of the NN price surface (blue solid; dotted outside the
    trained strike range) against the density of the simulated local-vol model, the MEAN of 16
    independent runs (black dashed), both convolved with the same Gaussian kernel; light grey
    band: +-2 s.d. across the runs, the sampling variability of ONE run.  The very light grey block
    left of the trained strike range is labelled in the same legend ("outside trained range"); its
    swatch is the colour of the block, not of the (darker) band.
    Residual strip (no panel letter): 100 (NN - simulation mean) / NN peak, in percent, as a thin
    blue line, with the bands centred at zero on the same scale -- light, +-2 s.d. of a single run;
    darker, +-2 s.d./4 = +-2 s.e. of the plotted mean.  At the 0.5% scale of the strip the s.e.
    band is wider than the line; on the density axes it is narrower than the pen.
(b) KS distance between the curvature CDF and the empirical CDF of the simulation at the five
    maturities (full height of the right column): the 16 single runs (dots), their mean
    (diamond) and, per maturity, a grey box from the median to the 95th percentile of the Monte
    Carlo sampling reference with a black tick at the mean of the 16 reference values.  The boxes
    are separate (categorical axis): nothing is interpolated between maturities.

numpy + matplotlib only (no TensorFlow).
Run:  python -m paper_figures.render.selfconsistency   (from Synthetic_Data_Tensorflow_Advanced)
"""
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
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
KS_SCALE = 1e3                          # KS distances are ~1e-3 (axis label: x 10^-3)

LABEL_NN = "NN density (price curvature)"
LABEL_BAND_SD = r"Sampling variability, single run ($\pm2$ s.d.)"
LABEL_RESID = r"NN $-$ simulation mean"                 # strip legend: the difference line
LABEL_BAND_SE = r"$\pm2$ s.e. of the {n}-run mean"       # strip legend: the dark band ({n} = number of runs)
LABEL_BAND_SD_STRIP = r"$\pm2$ s.d., single run"         # strip legend: the light band
YLABEL_STRIP = "Difference\n(% of peak)"
LABEL_OUTSIDE = "outside trained range"                  # main legend: the shading outside the trained strikes
LABEL_REF = "MC sampling reference (median to 95th pct.)"
LABEL_REF_MEAN = "reference mean"

# style.py has no darker band role: the +-2 s.e. band takes one of its existing mid-greys.
BAND_SE_COLOUR = S.ROLE["zero"]["color"]
RESID_LW = 0.8                          # the difference line of the strip
ZERO_LW = 0.4                           # hairline at zero difference
A_HEADROOM = 1.75                       # main (a): y range = this x the NN peak (four-row legend above the curves)
LEGEND_HEADROOM = 1.4                   # panel (b): y range = this x the largest plotted value

# figure layout: absolute margins (inches), column / row ratios of the gridspec
LEFT, RIGHT, WSPACE, HSPACE = 0.085, 0.985, 0.27, 0.075
BOTTOM_IN, TOP_IN = 0.44, 0.22
COL_RATIOS = (1.45, 1.0)                # (a) : (b)
ROW_RATIOS = (6.5, 3.5)                 # main density : residual strip (the strip must hold its legend)

DOT_ALPHA = 0.45                        # single runs: the metric role colour, translucent
DOT_MS = 2.6
MEAN_MS = 4.8
BOX_HALF = 0.31                         # half-width of a reference box (category units)
JITTER_HALF = 0.25                      # half-width of the dot cloud
# Rank -> slot of the dot cloud: bit-reversed order, so runs of similar KS get far-apart x slots
# (deterministic; no random numbers).
_SLOT = np.array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15])


def jitter(values, half=JITTER_HALF):
    """Deterministic x offsets in [-half, half] for 16 values: slot = bit-reversed rank."""
    values = np.asarray(values, dtype=float)
    if values.size != _SLOT.size:
        raise ValueError(f"expected {_SLOT.size} values, got {values.size}")
    rank = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return np.linspace(-half, half, values.size)[_SLOT[rank]]


def residual_pct(a, meta):
    """The strip's data: (K, difference, light half-width, dark half-width), all in percent of the peak."""
    peak = meta["panel_a"]["peak_density"]
    half_sd = 100.0 * 2.0 * a["a_gB_sd"] / peak                  # +-2 s.d.: one run
    half_se = half_sd / np.sqrt(meta["provenance"]["n_runs"])      # +-2 s.e.: the plotted 16-run mean
    return a["a_K"], 100.0 * (a["a_gA"] - a["a_gB_mean"]) / peak, half_sd, half_se


def _panel_a_main(ax, a, meta):
    lo, hi = meta["trained_range"]
    K = a["a_K"]
    gA = DENSITY_SCALE * a["a_gA"]
    mean = DENSITY_SCALE * a["a_gB_mean"]            # the 16-run mean simulation, not a single run
    sd = DENSITY_SCALE * a["a_gB_sd"]                # across-run s.d.: the sampling variability of ONE run
    if not 1.0 <= gA.max() < 10.0:
        raise ValueError(f"peak density {gA.max():.3g} x 1e-4: the axis label assumes a 1e-4 scale")
    ax.set_xlim(*meta["panel_a"]["xlim"])
    S.shade_outside(ax, lo, hi)
    band_sd = ax.fill_between(K, mean - 2.0 * sd, mean + 2.0 * sd, zorder=1.6, **S.ROLE["band"])
    nn = S.ROLE["nn"]
    nn_lines = S.split_line(ax, K, gA, lo, hi, color=nn["color"], lw=nn["lw"], label=LABEL_NN,
                            zorder=3)
    label_sim = f"{S.LABELS['lv_sim']} ({meta['provenance']['n_runs']}-run mean)"   # the curve IS the mean
    sim, = ax.plot(K, mean, zorder=4, label=label_sim, **S.ROLE["lv_sim"])
    ax.set_ylim(0.0, np.ceil(A_HEADROOM * gA.max() * 2.0) / 2.0)     # empty band above the curves
    ax.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    ax.tick_params(labelbottom=False)                # the strike axis is labelled on the strip below
    ax.text(0.03, 0.95, S.tau_label(meta["panel_a"]["tau"]), transform=ax.transAxes,
            ha="left", va="top")
    solid = next(ln for ln in nn_lines if ln.get_label() == LABEL_NN)
    shade = Patch(**S.ROLE["shade"])                 # the swatch is the colour of the shading (S.shade_outside)
    ax.legend([solid, sim, band_sd, shade], [LABEL_NN, label_sim, LABEL_BAND_SD, LABEL_OUTSIDE],
              loc="upper right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.3, handlelength=2.2,
              labelspacing=0.3)
    S.panel_label(ax, "(a)")


def _panel_a_strip(ax, a, meta):
    """Residual strip: difference of the two densities with the two bands, same x window and shading.

    Legend: three entries at the package font size, in two small legends because a single three-row
    legend (or a two-column one) cannot fit above the bands: upper left, the difference line and the dark
    band; lower left, the light band.  Both are clear of the bands, the line and the ticks.
    """
    lo, hi = meta["trained_range"]
    K, diff, half_sd, half_se = residual_pct(a, meta)
    ylim = meta["panel_a"]["residual_ylim_pct"]
    S.shade_outside(ax, lo, hi)
    band_sd = ax.fill_between(K, -half_sd, half_sd, zorder=1.6, **S.ROLE["band"])
    band_se = ax.fill_between(K, -half_se, half_se, zorder=1.8, facecolor=BAND_SE_COLOUR, edgecolor="none")
    ax.axhline(0.0, color=S.ROLE["metric"]["color"], lw=ZERO_LW, zorder=2.5)
    line, = ax.plot(K, diff, color=S.ROLE["nn"]["color"], ls="-", lw=RESID_LW, zorder=3)
    ax.set_ylim(-ylim, ylim)
    ax.set_yticks([-2.0, 0.0, 2.0])
    ax.set_xlabel(r"Strike $K$")
    ax.set_ylabel(YLABEL_STRIP)
    tight = dict(borderaxespad=0.1, borderpad=0.05, handlelength=1.3, labelspacing=0.0, handletextpad=0.4)
    upper = ax.legend([line, band_se], [LABEL_RESID, LABEL_BAND_SE.format(n=meta["provenance"]["n_runs"])],
                      loc="upper left", bbox_to_anchor=(0.02, 1.0), **tight)    # clear of the y tick at +2
    ax.add_artist(upper)                                                         # keep it when adding the second
    ax.legend([band_sd], [LABEL_BAND_SD_STRIP], loc="lower left",
              bbox_to_anchor=(0.02, 0.06), **tight)                              # above the inward x ticks


def _panel_b(ax, a, meta):
    taus = a["taus"]
    n = taus.size
    x = np.arange(n)
    ks, mean = KS_SCALE * a["ks_seeds"], KS_SCALE * a["ks_seed_mean"]
    ref_lo, ref_hi = KS_SCALE * a["floor_median"], KS_SCALE * a["floor_q95"]
    ref_mean = KS_SCALE * a["ref_mean"]
    dot_color = S.ROLE["metric"]["color"]
    tick = dict(color=dot_color, lw=1.0, solid_capstyle="butt")   # black reads on the grey box and outside it
    for i in range(n):
        ax.add_patch(Rectangle((i - BOX_HALF, ref_lo[i]), 2 * BOX_HALF, ref_hi[i] - ref_lo[i],
                               zorder=1, **S.ROLE["band"]))
        ax.plot([i - BOX_HALF, i + BOX_HALF], [ref_mean[i]] * 2, zorder=2, **tick)
        ax.plot(i + jitter(ks[i]), ks[i], ls="none", marker="o", ms=DOT_MS, mew=0,
                color=dot_color, alpha=DOT_ALPHA, zorder=3)
    ax.plot(x, mean, ls="none", marker="D", ms=MEAN_MS, mew=0, color=dot_color, zorder=4)
    top = max(ks.max(), ref_hi.max())
    if not 1.0 <= top < 10.0:
        raise ValueError(f"largest KS distance {top:.3g} x 1e-3: the axis label assumes a 1e-3 scale")
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0.0, np.ceil(LEGEND_HEADROOM * top))      # empty band above the data holds the legend
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.3f}" for t in taus])
    ax.set_xlabel(r"Maturity $\tau$ (years)")
    ax.set_ylabel(r"KS distance ($\times 10^{-3}$)")
    prov = meta["provenance"]
    handles = [Line2D([], [], ls="none", marker="o", ms=DOT_MS, mew=0, color=dot_color,
                      alpha=DOT_ALPHA),
               Line2D([], [], ls="none", marker="D", ms=MEAN_MS, mew=0, color=dot_color),
               Patch(**S.ROLE["band"]),
               Line2D([], [], **tick)]
    labels = [f"single runs ({prov['M']:,} paths each)", f"mean of {prov['n_runs']} runs", LABEL_REF,
              LABEL_REF_MEAN]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.3,
              handlelength=1.3, labelspacing=0.3, handletextpad=0.5)
    S.panel_label(ax, "(b)")


def make_figure(data_dir=None):
    """Build the (unsaved) figure from data/: returns ``(fig, meta)``; the caller closes `fig`.

    Axes order: ``fig.axes == [main (a), residual strip of (a), (b)]``.
    """
    S.use()
    a, meta = D.load_data(KEY, data_dir)
    w, h = M.size(KEY)
    fig = plt.figure(figsize=(w, h))
    gs = fig.add_gridspec(2, 2, height_ratios=ROW_RATIOS, width_ratios=COL_RATIOS, left=LEFT, right=RIGHT,
                          bottom=BOTTOM_IN / h, top=1.0 - TOP_IN / h, wspace=WSPACE, hspace=HSPACE)
    ax_main = fig.add_subplot(gs[0, 0])
    ax_strip = fig.add_subplot(gs[1, 0], sharex=ax_main)
    ax_b = fig.add_subplot(gs[:, 1])                      # (b) spans the full height of the right column
    _panel_a_main(ax_main, a, meta)
    _panel_a_strip(ax_strip, a, meta)
    _panel_b(ax_b, a, meta)
    fig.align_ylabels([ax_main, ax_strip])
    # the panel letters sit PANEL_DY above their axes (an axes fraction): put (b), whose axes is taller than
    # the main one, at the same height as (a)
    letter_b = next(t for t in ax_b.texts if t.get_text() == "(b)")
    letter_b.set_y(1.0 + (S.PANEL_DY - 1.0) * ax_main.get_position().height / ax_b.get_position().height)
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
