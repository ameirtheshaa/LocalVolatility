"""Stage 2 of Main Figure 2 (key "selfconsistency"): reads data/selfconsistency.{npz,json} only.

(a) tau = 0.373: density from the curvature of the NN price surface (blue; dotted outside the
    trained strike range) against the density of the simulated local-vol model (dark-grey
    dashed), both convolved with the same Gaussian kernel; the grey band is +-2 s.d. of the
    simulated density across 16 independent runs.
(b) KS distance between the curvature CDF and the empirical CDF of the simulation at the five
    maturities: the 16 single runs (dots), their mean (diamond) and, per maturity, a grey box
    from the median to the 95th percentile of the Monte Carlo sampling reference.  The boxes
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
    from .. import style as S
else:                                   # run as a script: python paper_figures/render/selfconsistency.py
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import style as S

KEY = "selfconsistency"
DENSITY_SCALE = 1e4                     # densities are ~1e-4 per index point (axis label: x 10^-4)
KS_SCALE = 1e3                          # KS distances are ~1e-3 (axis label: x 10^-3)

LABEL_NN = "NN density (price curvature)"
LABEL_BAND = r"Sampling variability ($\pm2$ s.d.)"
LABEL_REF = "MC sampling reference (median to 95th pct.)"

DOT_ALPHA = 0.45                        # single runs: the metric role colour, translucent
DOT_MS = 2.6
MEAN_MS = 4.8
LEGEND_HEADROOM = 1.35                  # panel (b): y range = this x the largest plotted value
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


def _panel_a(ax, a, meta):
    lo, hi = meta["trained_range"]
    K = a["a_K"]
    gA = DENSITY_SCALE * a["a_gA"]
    gB = DENSITY_SCALE * a["a_gB"]
    sd = DENSITY_SCALE * a["a_gB_sd"]
    if not 1.0 <= gA.max() < 10.0:
        raise ValueError(f"peak density {gA.max():.3g} x 1e-4: the axis label assumes a 1e-4 scale")
    ax.set_xlim(*meta["panel_a"]["xlim"])
    S.shade_outside(ax, lo, hi)
    band = ax.fill_between(K, gB - 2.0 * sd, gB + 2.0 * sd, zorder=2, **S.ROLE["band"])
    nn = S.ROLE["nn"]
    nn_lines = S.split_line(ax, K, gA, lo, hi, color=nn["color"], lw=nn["lw"], label=LABEL_NN,
                            zorder=3)
    sim, = ax.plot(K, gB, zorder=4, label=S.LABELS["lv_sim"], **S.ROLE["lv_sim"])
    ax.set_ylim(0.0, np.ceil(1.14 * gA.max() * 5.0) / 5.0)
    ax.set_xlabel(r"Strike $K$")
    ax.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    ax.text(0.97, 0.95, S.tau_label(meta["panel_a"]["tau"]), transform=ax.transAxes,
            ha="right", va="top")
    solid = next(ln for ln in nn_lines if ln.get_label() == LABEL_NN)
    ax.legend([solid, sim, band], [LABEL_NN, S.LABELS["lv_sim"], LABEL_BAND],
              loc="upper left", bbox_to_anchor=(0.0, 0.93), borderaxespad=0.4, handlelength=2.2,
              labelspacing=0.35)
    S.panel_label(ax, "(a)")


def _panel_b(ax, a, meta):
    taus = a["taus"]
    n = taus.size
    x = np.arange(n)
    ks, mean = KS_SCALE * a["ks_seeds"], KS_SCALE * a["ks_seed_mean"]
    ref_lo, ref_hi = KS_SCALE * a["floor_median"], KS_SCALE * a["floor_q95"]
    dot_color = S.ROLE["metric"]["color"]
    for i in range(n):
        ax.add_patch(Rectangle((i - BOX_HALF, ref_lo[i]), 2 * BOX_HALF, ref_hi[i] - ref_lo[i],
                               zorder=1, **S.ROLE["band"]))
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
               Patch(**S.ROLE["band"])]
    labels = [f"single runs ({prov['M']:,} paths each)", f"mean of {prov['n_runs']} runs", LABEL_REF]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.3,
              handlelength=1.3, labelspacing=0.35, handletextpad=0.5)
    S.panel_label(ax, "(b)")


def make_figure(data_dir=None):
    """Build the (unsaved) figure from data/: returns ``(fig, meta)``; the caller closes `fig`."""
    S.use()
    a, meta = D.load_data(KEY, data_dir)
    fig, (ax_a, ax_b) = S.new_figure(KEY, ncols=2, gridspec_kw=dict(width_ratios=[1.45, 1.0]))
    _panel_a(ax_a, a, meta)
    _panel_b(ax_b, a, meta)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.165, top=0.925, wspace=0.27)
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
