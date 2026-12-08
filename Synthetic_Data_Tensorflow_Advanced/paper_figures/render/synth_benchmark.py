"""Stage 2 for Appendix Figure A1 (``synth_benchmark``): draw the figure from data/ only.

Three panels in a row (width ratios 1 : 1 : 1.15), 7.0 x 2.6 in:
    (a) noise-free quotes,  (b) quotes with 0.3 vol pt of implied-vol noise per quote -- exact
        density, NN density and the raw second difference of the quotes at tau = 0.373, one
        shared y range set from the truth;
    (c) relative L1 density error against the noise level (log y): median with min-max bars of
        the raw second difference and of the NN density over 5 maturities x 2 seeds.

Reads paper_figures/data/synth_benchmark.{npz,json} (written by extract/synth_benchmark.py) and
nothing else: no TensorFlow, no model, no quote file.  Colours come from style.ROLE only.

Run (from Synthetic_Data_Tensorflow_Advanced):  python -m paper_figures.render.synth_benchmark
"""
import os
import sys

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

_ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ADV not in sys.path:                  # running as a script: make `paper_figures` importable
    sys.path.insert(0, _ADV)

from paper_figures import data_io as D    # noqa: E402
from paper_figures import manifest as M   # noqa: E402
from paper_figures import style as S      # noqa: E402

KEY = "synth_benchmark"

# --------------------------------------------------------------------- layout ----
# Everything in inches, so that the panel geometry does not depend on the figure size.
LEFT, RIGHT = 0.52, 0.08                  # left: y tick labels + y label of (a)
BOTTOM, TOP = 0.42, 0.42                  # top: shared legend + panel labels
GAP_AB, GAP_BC = 0.30, 0.74               # (b) has no y labels; (c) has tick labels + a y label
WIDTH_RATIOS = (1.0, 1.0, 1.15)
LEGEND_TOP_IN = 0.04                      # distance of the shared legend from the top edge

NN_LW = 1.6                               # NN density line (drawn first, under the exact one)
CAP_STYLE = dict(elinewidth=0.7, capsize=1.6, capthick=0.7)
X_OFFSET = 0.10                           # (c): raw second difference left, NN right of the tick
C_YLIM = (6e-4, 1e2)                      # (c) relative error, as a fraction (0.06% .. 10000%)
C_YTICKS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)

_NN_LINE = dict(S.ROLE["nn"], lw=NN_LW)
_NN_MARKER = dict(marker="s", ms=3.0, color=S.ROLE["nn"]["color"], mec=S.ROLE["nn"]["color"],
                  ls="none")              # blue squares: NN in panel (c)


def _noise_text(vol_pts):
    return "noise-free" if vol_pts == 0 else f"{vol_pts:g} vol pt noise"


def _tick_label(vol_pts):
    return "0" if vol_pts == 0 else f"{vol_pts:.1f}"


def _percent(frac, _pos=None):
    """Tick label of a relative error given as a fraction: 0.001 -> '0.1%', 10 -> '1000%'."""
    return f"{100.0 * frac:g}%"


def _geometry(width, height):
    """Axes rectangles [left, bottom, width, height] (figure fractions) of the three panels."""
    w = (width - LEFT - RIGHT - GAP_AB - GAP_BC) / sum(WIDTH_RATIOS)
    h = height - BOTTOM - TOP
    xs, x = [], LEFT
    for ratio, gap in zip(WIDTH_RATIOS, (GAP_AB, GAP_BC, 0.0)):
        xs.append((x, ratio * w))
        x += ratio * w + gap
    return [[x0 / width, BOTTOM / height, wi / width, h / height] for x0, wi in xs]


def _density_panel(ax, arrays, f_nn, f_fd, ylim, xlim, text, sc):
    """Panel (a) / (b), density times `sc`; returns the number of off-scale raw-FD markers."""
    ylo, yhi = ylim
    # stacking: zero line < raw second difference < NN (drawn first) < exact (on top).  The two
    # curves sit above the diamonds so that, where the quotes are exact, the chain of diamonds
    # does not hide the curves it is meant to be compared with.
    ax.axhline(0.0, zorder=1, **S.ROLE["zero"])
    K, y = arrays["K_fd"], sc * f_fd
    inside = (y >= ylo) & (y <= yhi)
    ax.plot(K[inside], y[inside], zorder=2, **S.ROLE["raw_fd"])
    n_off = S.offscale_markers(ax, K, y, ylo, yhi, S.ROLE["raw_fd"]["color"], zorder=2)
    ax.plot(arrays["K_dense"], sc * f_nn, zorder=3, **_NN_LINE)
    ax.plot(arrays["K_truth"], sc * arrays["f_truth"], zorder=4, **S.ROLE["truth"])
    ax.set_xlim(*xlim)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([4000, 6000, 8000, 10000])
    ax.set_xlabel(r"Strike $K$")
    ax.text(0.97, 0.95, text, transform=ax.transAxes, ha="right", va="top", fontsize=7)
    return n_off


def _error_panel(ax, arrays):
    """Panel (c): median + min-max bars of both methods against the noise level (log y)."""
    x = np.arange(len(arrays["c_noise_vol_pts"]), dtype=float)

    def series(prefix, dx, style, label):
        med, lo, hi = (arrays[f"c_{prefix}_{k}"] for k in ("median", "min", "max"))
        ax.errorbar(x + dx, med, yerr=np.vstack([med - lo, hi - med]), label=label, zorder=3,
                    **CAP_STYLE, **style)

    series("fd", -X_OFFSET, S.ROLE["raw_fd"], S.LABELS["raw_fd"])
    series("nn", +X_OFFSET, _NN_MARKER, S.LABELS["nn_density"])
    ax.set_yscale("log")
    ax.set_ylim(*C_YLIM)
    ax.set_yticks(C_YTICKS)
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([_tick_label(v) for v in arrays["c_noise_vol_pts"]])
    ax.set_xlabel("Implied-vol noise (vol pts)")
    ax.set_ylabel(r"Relative $L^1$ density error")
    ax.legend(loc="upper left", borderaxespad=0.3, handletextpad=0.5)


def render(out_root=None, data_dir=None, close=True):
    """Draw the figure from data/ and save pdf + png; returns a dict describing the result.

    out_root / data_dir default to manifest.OUT_* / manifest.DATA_DIR (tests pass temporary ones).
    """
    arrays, meta = D.load_data(KEY, data_dir=data_dir)
    cap, der = meta["caption"], meta["derived"]
    ylim, xlim = tuple(der["ylim_scaled"]), tuple(der["quoted_range"])
    sc, peak = float(der["density_scale"]), float(np.max(arrays["f_truth"]))
    if abs(peak - der["peak_density"]) > 1e-12 * peak or \
            not np.allclose(ylim, [sc * f * peak for f in der["ylim_fraction"]], rtol=1e-12):
        raise RuntimeError("data/synth_benchmark.json: y-limits are not the truth-peak rule")

    S.use()
    fig, axes = S.new_figure(KEY, ncols=3, gridspec_kw={"width_ratios": list(WIDTH_RATIOS)})
    width, height = fig.get_size_inches()
    for ax, rect in zip(axes, _geometry(width, height)):
        ax.set_position(rect)
    ax_a, ax_b, ax_c = axes
    ax_b.sharey(ax_a)                                         # one y range for (a) and (b)

    counts = {}
    for name, ax, f_nn, f_fd in (("clean", ax_a, arrays["f_nn_clean"], arrays["f_fd_clean"]),
                                 ("noisy", ax_b, arrays["f_nn_noisy"], arrays["f_fd_noisy"])):
        counts[name] = _density_panel(ax, arrays, f_nn, f_fd, ylim, xlim,
                                      _noise_text(cap[name]["noise_vol_pts"]), sc)
        if counts[name] != der["offscale"][name]["total"]:
            raise RuntimeError(f"off-scale count of panel {name!r} ({counts[name]}) differs from "
                               f"the extracted value ({der['offscale'][name]['total']})")
    ax_a.set_yticks([0, 1, 2, 3, 4])
    ax_a.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    ax_b.tick_params(labelleft=False)
    _error_panel(ax_c, arrays)

    for ax, tag in zip(axes, ("(a)", "(b)", "(c)")):
        S.panel_label(ax, tag)

    # one legend for (a) and (b), centred above the pair
    handles = [Line2D([], [], **S.ROLE["truth"]), Line2D([], [], **_NN_LINE),
               Line2D([], [], **S.ROLE["raw_fd"])]
    labels = [S.LABELS["truth"], S.LABELS["nn_density"], S.LABELS["raw_fd"]]
    pos_a, pos_b = ax_a.get_position(), ax_b.get_position()
    fig.legend(handles, labels, loc="upper center", ncol=3, borderaxespad=0.0, borderpad=0.0,
               handlelength=1.5, handletextpad=0.5, columnspacing=1.2,
               bbox_to_anchor=(0.5 * (pos_a.x0 + pos_b.x1), 1.0 - LEGEND_TOP_IN / height))

    info = {"paths": S.save(fig, meta["out_stem"], out_root=out_root), "offscale": counts}
    if close:
        plt.close(fig)
    else:
        info["fig"] = fig                                     # the caller closes it
    return info


def main():
    info = render()
    for p in info["paths"]:
        print("wrote", os.path.relpath(p, M.W0))
    print("off-scale raw-FD points:", info["offscale"])


if __name__ == "__main__":
    main()
