"""Stage 2 for Main Figure 5 (key ``realised``, F5_realised, 3.4 x 2.6 in, single panel) and for the
supplementary Figure S1 (F5S_realised_extended_window, same size and layout).

Reads only data/realised.{npz,json} and data/realised_aligned.npz (written by extract/realised.py);
numpy + matplotlib through the shared style module, no TensorFlow, no scipy.

MAIN Figure 5 draws the realised KDE of the horizon-aligned window (the 221 closes up to the longest
expiry, discounted at the model's 4.0%; data/realised_aligned.npz).  render_extended() draws the same
figure with the committed full 316-close KDE (4.5%; data/realised.npz), which is Figure S1, a
sensitivity check: the implied curves and the N(0,1) reference are identical in the two.

One panel, explicitly qualitative: the occupation distribution of the realised DAX path (black,
kernel density estimate) against the five option-implied densities of 7 Aug 2001 (blues, light to
dark with maturity), each standardised by its own mean and standard deviation, with the N(0,1)
curve as a symmetric yardstick.  Implied curves are the clipped, renormalised densities g(z); each
is solid inside that maturity's QUOTED strike range and dotted outside it.  No histogram, no title
and no skewness numbers on the canvas (they are caption / table material).  The one-column legend
names the data only and sits inside the axes in the empty upper-left corner (z < -1, density above
0.25), where no curve reaches; build_figure measures the gap (legend_clearance_pt) and refuses to
draw a legend that touches a curve.

Run with ``python -m paper_figures.render.realised`` from Synthetic_Data_Tensorflow_Advanced (writes both
figures).
"""
import os
import sys

import numpy as np

if __package__:
    from .. import data_io as D
    from .. import manifest as M
    from .. import style as S
else:                                    # run as a script: put the folder holding the package on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import manifest as M
    from paper_figures import style as S

import matplotlib.pyplot as plt          # noqa: E402  (after style, which selects the Agg backend)

KEY = "realised"
ALIGNED_KEY = "realised_aligned"          # data/realised_aligned.*: the horizon-aligned window (MAIN Figure 5)
EXTENDED_KEY = "realised_extended"        # manifest.SUPPLEMENTARY entry: Figure S1

TAU_LW = 1.0                             # implied curves (the realised role is lw 1.5 in style.ROLE)
LEGEND_FONTSIZE = 7.0
LEGEND_HANDLELENGTH = 1.6
LEGEND_PAD_FONTS = 0.4                   # legend-to-axes gap, in font sizes
MIN_CLEARANCE_PT = 4.0                   # required gap between the legend box and any curve
TEXT_PAD_PT = 1.5                        # white space between the axis labels (their boxes) and the page edge
TOP_PAD_PT = 2.0                         # white space above the top tick label
RIGHT_PAD_PT = 2.0                       # white space right of the axes
Y_TICK_STEP = 0.2
# The realised KDE is not stroked where it is below this density (within about half a line width of
# the axis).  Drawing it there too -- even below the spine, zorder 2.4 against 2.5 -- measurably
# thickens the x axis (1.1 pt against 0.6 pt for the bare spine at z = 3.0 .. 3.6), so the stroke
# is dropped; the arrays in data/ are complete.
KDE_DRAW_MIN = 0.002


def _crop(z, lo, hi):
    """Slice of the increasing grid `z` covering [lo, hi] plus one sample beyond each end."""
    i0 = max(int(np.searchsorted(z, lo, side="left")) - 1, 0)
    i1 = min(int(np.searchsorted(z, hi, side="right")), z.size - 1)
    return slice(i0, i1 + 1)


def _solid_handle(lines):
    """The Line2D of a split_line result that carries the legend label (the solid, in-range one)."""
    return next(ln for ln in lines if not ln.get_label().startswith("_"))


def legend_clearance_pt(fig, ax, leg, curves):
    """Smallest gap, in points, between the legend box and any plotted curve (negative: they overlap).

    `curves` is a list of (x, y, linewidth_pt) in data coordinates.  Every polyline is sampled
    densely in display space, so a curve crossing the box between two samples is still caught;
    half the line width is subtracted from the distance.
    """
    fig.canvas.draw()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    pt_per_px = 72.0 / fig.dpi
    gap = np.inf
    for x, y, lw in curves:
        px = ax.transData.transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
        t = np.linspace(0.0, px.shape[0] - 1.0, 8 * px.shape[0])
        X = np.interp(t, np.arange(px.shape[0]), px[:, 0])
        Y = np.interp(t, np.arange(px.shape[0]), px[:, 1])
        dx = np.maximum(np.maximum(bb.x0 - X, X - bb.x1), 0.0)
        dy = np.maximum(np.maximum(bb.y0 - Y, Y - bb.y1), 0.0)
        dist = np.hypot(dx, dy) * pt_per_px
        inside = (dx == 0.0) & (dy == 0.0)
        gap = min(gap, -1.0 if inside.any() else float(dist.min()) - 0.5 * lw)
    return float(gap)


def _ticklabels_in_view(axis, lo, hi):
    return [t for t, loc in zip(axis.get_ticklabels(), axis.get_ticklocs()) if lo <= loc <= hi]


def _fit_margins(fig, ax):
    """Set left / bottom / top / right so the labels sit a fixed distance from the page edge.

    The y label hangs a fixed distance left of the axes, the x label below it and the top tick
    label half its height above it, so one provisional layout gives the three offsets; the
    margins then follow from them.
    """
    fig.subplots_adjust(left=0.2, bottom=0.2, right=0.98, top=0.9)           # provisional
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pt = 72.0 / fig.dpi
    w_pt, h_pt = (v * 72.0 for v in fig.get_size_inches())
    left_off = (ax.bbox.x0 - ax.yaxis.label.get_window_extent(rend).x0) * pt
    bottom_off = (ax.bbox.y0 - ax.xaxis.label.get_window_extent(rend).y0) * pt
    top_off = max(0.0, max(t.get_window_extent(rend).y1
                           for t in _ticklabels_in_view(ax.yaxis, *ax.get_ylim())) - ax.bbox.y1) * pt
    fig.subplots_adjust(left=(left_off + TEXT_PAD_PT) / w_pt, bottom=(bottom_off + TEXT_PAD_PT) / h_pt,
                        right=1.0 - RIGHT_PAD_PT / w_pt, top=1.0 - (top_off + TOP_PAD_PT) / h_pt)


def texts_too_close_to_edge(fig, ax, leg, pad_pt=TEXT_PAD_PT - 0.01):
    """Strings (axis labels, tick labels in view, legend entries) closer than `pad_pt` to the figure edge."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72.0
    texts = [ax.xaxis.label, ax.yaxis.label, *leg.get_texts()]
    for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        texts += _ticklabels_in_view(axis, lo, hi)
    bad = []
    for t in texts:
        if not t.get_text():
            continue
        bb = t.get_window_extent(rend)
        if bb.x0 < pad or bb.y0 < pad or bb.x1 > fig.bbox.width - pad or bb.y1 > fig.bbox.height - pad:
            bad.append(t.get_text())
    return bad


def legend_box_in_data(fig, ax, leg):
    """The legend box as (z_min, z_max, density_min, density_max) in data coordinates."""
    fig.canvas.draw()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return float(x0), float(x1), float(y0), float(y1)


def build_figure(arrays, meta=None):
    """Draw the figure from the extract's arrays; returns ``(fig, ax, info)``.

    `info` carries the artists and the numbers the tests look at: the legend, the plotted curves
    as (x, y, lw) in data coordinates, the y-limit and the measured legend clearance.  The caller
    owns the figure (``plt.close(fig)`` when done).
    """
    if meta is not None and meta.get("key") != KEY:
        raise ValueError(f"meta describes {meta.get('key')!r}, not {KEY!r}")
    S.use()
    fig, ax = S.new_figure(KEY)

    taus = [float(t) for t in arrays["taus"]]
    zk, kde, gauss = arrays["kde_z"], arrays["kde"], arrays["gauss_ref"]
    xlim = (float(zk[0]), float(zk[-1]))
    colors = S.tau_colors(len(taus))

    curves = []                                                    # (x, y, lw) of everything plotted
    # symmetric yardstick, behind everything
    (ln_gauss,) = ax.plot(zk, gauss, label=S.LABELS["gauss"], zorder=1.5, **S.ROLE["gauss_ref"])
    curves.append((zk, gauss, S.ROLE["gauss_ref"]["lw"]))

    # implied densities: solid inside the maturity's quoted strike range, dotted outside it
    ln_tau = []
    for j, tau in enumerate(taus):
        sl = _crop(arrays["z"][j], *xlim)
        x, y = arrays["z"][j][sl], arrays["g"][j][sl]
        lines = S.split_line(ax, x, y, float(arrays["z_lo"][j]), float(arrays["z_hi"][j]), colors[j],
                             TAU_LW, label=S.tau_label(tau), zorder=2 + 0.01 * j)
        ln_tau.append(_solid_handle(lines))
        curves.append((x, y, TAU_LW))

    # realised occupation distribution: on top of the implied curves, below the axis spines
    # (zorder 2.5), stroked wherever it is not lying on the axis (see KDE_DRAW_MIN)
    z_spine = ax.spines["bottom"].get_zorder()
    kde_drawn = np.where(kde >= KDE_DRAW_MIN, kde, np.nan)
    (ln_real,) = ax.plot(zk, kde_drawn, label=S.LABELS["realised"], zorder=z_spine - 0.1, clip_on=True,
                         **S.ROLE["realised"])
    curves.append((zk, kde, S.ROLE["realised"]["lw"]))

    ax.set_xlim(*xlim)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("Standardised level $z$")
    ax.set_ylabel("Density")
    ymax = max(float(np.max(y)) for _, y, _ in curves)
    top = Y_TICK_STEP * float(np.ceil(1.03 * ymax / Y_TICK_STEP))
    ax.set_ylim(0.0, top)
    ax.set_yticks(np.arange(0.0, top + 0.5 * Y_TICK_STEP, Y_TICK_STEP))

    # one-column legend in the empty upper-left corner of the axes
    handles = [ln_real, *ln_tau, ln_gauss]
    leg = ax.legend(handles, [h.get_label() for h in handles], ncol=1, loc="upper left",
                    bbox_to_anchor=(0.0, 1.0), borderaxespad=LEGEND_PAD_FONTS, borderpad=0.0,
                    fontsize=LEGEND_FONTSIZE, handlelength=LEGEND_HANDLELENGTH, handletextpad=0.5,
                    labelspacing=0.3, frameon=False)
    _fit_margins(fig, ax)

    clearance = legend_clearance_pt(fig, ax, leg, curves)
    if clearance < MIN_CLEARANCE_PT:
        raise RuntimeError(f"the legend is too close to (or covers) the data: clearance {clearance:.2f} pt, "
                           f"need {MIN_CLEARANCE_PT} pt")
    crowded = texts_too_close_to_edge(fig, ax, leg)
    if crowded:
        raise RuntimeError(f"text too close to the figure edge: {crowded}")
    info = dict(legend=leg, curves=curves, ylim_top=float(top), clearance_pt=clearance,
                legend_box=legend_box_in_data(fig, ax, leg),
                line_realised=ln_real, lines_tau=ln_tau, line_gauss=ln_gauss)
    return fig, ax, info


def main_arrays(arrays, aligned):
    """Arrays of MAIN Figure 5: `arrays` (data/realised.npz: implied curves, N(0,1) reference) with the
    realised KDE of the aligned window (`aligned`, data/realised_aligned.npz) in place of the full-window one.

    The two KDEs are on the same 841-point grid (checked), so nothing else changes.
    """
    if not np.array_equal(arrays["kde_z"], aligned["kde_z"]):
        raise ValueError("the aligned KDE is not on the grid of data/realised.npz")
    out = dict(arrays)
    out["kde"] = np.asarray(aligned["kde"], float)
    return out


def load_main(data_dir=None):
    """``(arrays, meta)`` of MAIN Figure 5 from data/: realised.* with the KDE of realised_aligned.npz."""
    arrays, meta = D.load_data(KEY, data_dir)
    aligned, _ = D.load_data(ALIGNED_KEY, data_dir)
    return main_arrays(arrays, aligned), meta


def _save(arrays, meta, out_stem, out_root):
    fig, _, _ = build_figure(arrays, meta)
    try:
        return S.save(fig, out_stem, out_root=out_root)
    finally:
        plt.close(fig)


def render(arrays=None, meta=None, data_dir=None, out_root=None):
    """MAIN Figure 5 (F5_realised): built from data/ -- the aligned window's KDE -- unless `arrays`/`meta`
    are given, in which case exactly those arrays are drawn; saved to out/pdf and out/png.  Returns (pdf, png)."""
    if arrays is None:
        arrays, meta = load_main(data_dir)
    return _save(arrays, meta, M.figure(KEY)["out_stem"], out_root)


def render_extended(arrays=None, meta=None, data_dir=None, out_root=None):
    """Figure S1 (F5S_realised_extended_window): the same figure with the committed full 316-close window,
    discounted at 4.5% (data/realised.npz as it is).  Returns (pdf, png)."""
    if arrays is None:
        arrays, meta = D.load_data(KEY, data_dir)
    return _save(arrays, meta, M.figure(EXTENDED_KEY)["out_stem"], out_root)


def main():
    pdf, png = render()
    print(f"wrote {pdf}\nwrote {png}")
    pdf_s, png_s = render_extended()
    print(f"wrote {pdf_s}\nwrote {png_s}")
    return pdf, png


if __name__ == "__main__":
    main()
