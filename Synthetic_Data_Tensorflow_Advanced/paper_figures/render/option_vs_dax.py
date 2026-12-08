"""Stage 2 for Figure 6 (key option_vs_dax, stem F6_option_vs_dax): realised DAX histogram against the option-implied density."""  # figure 6: one-line module docstring
# figure 6: One question: does the option-implied distribution share the negative asymmetry of the DAX path that followed?
# figure 6: Black histogram (25 bins, density) of the 316 realised daily closes, discounted to 7 Aug 2001; blue curve (the NN role
# figure 6: of style.py) of the option-implied density at tau = 0.871 in the same discounted units, clipped to the plot window.
# figure 6: In the plot: two legend entries and two axis labels.  No maturity, skewness value, Gaussian, other maturity or annotation.
# figure 6: Reads data/option_vs_dax.{npz,json} only, through data_io (numpy + matplotlib through the shared style module; no TensorFlow).
# figure 6: Run:  python -m paper_figures.render.option_vs_dax   (from Synthetic_Data_Tensorflow_Advanced)
import os  # figure 6: for the script entry point
import sys  # figure 6: for the script entry point

import numpy as np  # figure 6: array handling

if __package__:  # figure 6: imported as paper_figures.render.option_vs_dax
    from .. import data_io as D  # figure 6: location of the data file
    from .. import style as S  # figure 6: journal style, roles, legend vocabulary and the saver
else:  # figure 6: run as a script: put the folder holding the package on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # figure 6: Synthetic_Data_Tensorflow_Advanced
    from paper_figures import data_io as D  # figure 6: location of the data file
    from paper_figures import style as S  # figure 6: journal style, roles, legend vocabulary and the saver

import matplotlib.pyplot as plt  # figure 6: after style, which selects the Agg backend
from matplotlib.ticker import FuncFormatter, MultipleLocator  # figure 6: tick placement and fixed-point y tick labels

FIG_SIZE = (3.6, 2.7)  # figure 6: (width, height) in inches, kept here until the manifest carries Figure 6; the manifest agent may change it
KEY = "option_vs_dax"  # figure 6: data key (data/option_vs_dax.npz)
OUT_STEM = "F6_option_vs_dax"  # figure 6: stem of out/pdf/<stem>.pdf and out/png/<stem>.png
REQUIRED_ARRAYS = ("y_real", "y_grid", "g_dens", "x_lo", "x_hi")  # figure 6: the arrays that are drawn (real_dates, tau and rate stay in the file)

N_BINS = 25  # figure 6: equal-width histogram bins across [x_lo, x_hi]
BAR_EDGE_COLOR = "white"  # figure 6: thin white edge on every black bar
BAR_EDGE_LW = 0.3  # figure 6: width of that edge in points
LABEL_REALISED = S.LABELS["realised"]  # figure 6: legend entry of the histogram: "Realised DAX" (shared vocabulary of style.py)
LABEL_IMPLIED = "Option-implied density"  # figure 6: legend entry of the blue curve
XLABEL = "Discounted DAX index (7 Aug 2001)"  # figure 6: plain ASCII, no mathtext
YLABEL = "Density (per index point)"  # figure 6: plain ASCII, no mathtext
LEGEND_KW = dict(loc="upper left", frameon=False, fontsize=7.0, handlelength=1.5, handletextpad=0.5,  # figure 6: upper left, no frame, the small legend font of the other figures
                 labelspacing=0.35, borderpad=0.0, borderaxespad=0.6)  # figure 6: compact rows; 0.6 font sizes keep the box clear of the 3 pt inward ticks

X_MAX_INTERVALS = 5  # figure 6: at most this many x tick intervals across the window
Y_MIN_INTERVALS, Y_MAX_INTERVALS = 3, 6  # figure 6: y tick intervals between the baseline and the top of the axes
DATA_HEADROOM = 1.05  # figure 6: the top of the y axis is at least this multiple of the tallest bar or curve point
LEGEND_GAP_PT = 4.0  # figure 6: gap the y limit is built to leave between the legend box and the data below it
MIN_CLEARANCE_PT = 3.0  # figure 6: smallest gap between the legend box and any bar or curve that build_figure accepts
TEXT_PAD_PT = 1.5  # figure 6: white space between any text (or the axis) and the page edge


def checked(arrays):  # figure 6: validate before drawing
    """(y_real, y_grid, g_dens, x_lo, x_hi) as float64 and Python floats; ValueError if they cannot be drawn faithfully."""  # figure 6: validation docstring
    missing = [k for k in REQUIRED_ARRAYS if k not in arrays]  # figure 6: arrays the drawing needs but the data does not have
    if missing:  # figure 6: say which
        raise ValueError(f"data/{KEY}.npz lacks the arrays {missing}")  # figure 6: report them
    y_real, y_grid, g = (np.asarray(arrays[k], dtype=float) for k in ("y_real", "y_grid", "g_dens"))  # figure 6: the three arrays
    x_lo, x_hi = float(arrays["x_lo"]), float(arrays["x_hi"])  # figure 6: the plot window (0-d arrays or scalars)
    if y_real.ndim != 1 or y_grid.ndim != 1 or y_grid.shape != g.shape:  # figure 6: shapes
        raise ValueError(f"y_real, y_grid and g_dens must be 1-D, y_grid and g_dens of one length; got {y_real.shape}, {y_grid.shape}, {g.shape}")  # figure 6: report them
    if not (np.isfinite(y_real).all() and np.isfinite(y_grid).all() and np.isfinite(g).all() and np.isfinite([x_lo, x_hi]).all()):  # figure 6: no NaN or inf
        raise ValueError("y_real, y_grid, g_dens, x_lo and x_hi must be finite")  # figure 6: report it
    if not x_lo < x_hi:  # figure 6: a window with an inside
        raise ValueError(f"the plot window must satisfy x_lo < x_hi; got [{x_lo}, {x_hi}]")  # figure 6: report it
    if y_real.size == 0:  # figure 6: nothing to bin
        raise ValueError("y_real is empty")  # figure 6: report it
    if y_real.min() < x_lo or y_real.max() > x_hi:  # figure 6: hist(range=...) would silently drop closes and renormalise
        raise ValueError(f"every realised close must lie in the plot window [{x_lo}, {x_hi}]; y_real spans [{y_real.min():.2f}, {y_real.max():.2f}]")  # figure 6: report it
    if y_grid.size < 2 or np.any(np.diff(y_grid) <= 0.0) or np.any(g < 0.0):  # figure 6: a strictly increasing grid and a non-negative density
        raise ValueError("y_grid must be strictly increasing with at least two points and g_dens must be non-negative")  # figure 6: report it
    if np.count_nonzero((y_grid >= x_lo) & (y_grid <= x_hi)) < 2:  # figure 6: a curve needs two points inside the window
        raise ValueError("fewer than two grid points lie inside the plot window")  # figure 6: report it
    return y_real, y_grid, g, x_lo, x_hi  # figure 6: validated inputs


def nice_step(span, max_intervals):  # figure 6: x tick step
    """Smallest of 1, 2 or 5 times a power of ten that cuts `span` into at most `max_intervals` intervals."""  # figure 6: tick step docstring
    raw = span / max_intervals  # figure 6: the step if the intervals were unconstrained
    k = int(np.floor(np.log10(raw)))  # figure 6: its decade
    return next(m * 10.0 ** k for m in (1, 2, 5, 10) if m * 10.0 ** k >= raw * (1.0 - 1e-12))  # figure 6: first nice step that is not smaller


def y_top_and_step(needed):  # figure 6: y limit and y tick step
    """(top, step) of the y axis: the lowest multiple of a 1-2-5 step, with 3 to 6 intervals, that is at least `needed`."""  # figure 6: y limit docstring
    decade = int(np.floor(np.log10(needed)))  # figure 6: decade of the required height
    best = None  # figure 6: (top, -step), so that the lowest top wins and ties go to the coarser step
    for k in range(decade - 2, decade + 1):  # figure 6: steps from a hundredth to a whole decade of `needed`
        for m in (1, 2, 5):  # figure 6: 1-2-5 sequence
            step = m * 10.0 ** k  # figure 6: candidate tick step
            n = int(np.ceil(needed / step - 1e-12))  # figure 6: intervals needed to reach `needed`
            if Y_MIN_INTERVALS <= n <= Y_MAX_INTERVALS and (best is None or (n * step, -step) < best):  # figure 6: allowed, and lower than the best so far
                best = (n * step, -step)  # figure 6: keep it
    return best[0], -best[1]  # figure 6: top and step


def _fit_margins(fig, ax):  # figure 6: layout
    """Set the four margins so that axis labels and tick labels sit TEXT_PAD_PT inside the page edge."""  # figure 6: margin docstring
    fig.subplots_adjust(left=0.2, bottom=0.2, right=0.95, top=0.95)  # figure 6: provisional layout; the label overhangs do not depend on the margins
    fig.canvas.draw()  # figure 6: materialise the tick labels
    ab, tb = ax.bbox, ax.get_tightbbox(fig.canvas.get_renderer())  # figure 6: axes box and the box around the axes with all its labels (pixels)
    pt = 72.0 / fig.dpi  # figure 6: points per pixel
    w_pt, h_pt = (v * 72.0 for v in fig.get_size_inches())  # figure 6: page size in points
    fig.subplots_adjust(left=((ab.x0 - tb.x0) * pt + TEXT_PAD_PT) / w_pt, bottom=((ab.y0 - tb.y0) * pt + TEXT_PAD_PT) / h_pt,  # figure 6: left and bottom overhang plus the pad
                        right=1.0 - ((tb.x1 - ab.x1) * pt + TEXT_PAD_PT) / w_pt, top=1.0 - ((tb.y1 - ab.y1) * pt + TEXT_PAD_PT) / h_pt)  # figure 6: right and top overhang plus the pad


def texts_too_close_to_edge(fig, ax, leg, pad_pt=TEXT_PAD_PT - 0.01):  # figure 6: check that no label is clipped or cramped
    """Strings (axis labels, tick labels in view, legend entries) closer than `pad_pt` to the page edge."""  # figure 6: edge check docstring
    fig.canvas.draw()  # figure 6: lay everything out
    rend = fig.canvas.get_renderer()  # figure 6: renderer for the extents
    pad = pad_pt * fig.dpi / 72.0  # figure 6: pad in pixels
    texts = [ax.xaxis.label, ax.yaxis.label, *leg.get_texts()]  # figure 6: labels and legend entries
    for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):  # figure 6: both axes
        texts += [t for t, loc in zip(axis.get_ticklabels(), axis.get_ticklocs()) if lo <= loc <= hi]  # figure 6: tick labels that are in view
    bad = []  # figure 6: offenders
    for t in texts:  # figure 6: every string
        bb = t.get_window_extent(rend)  # figure 6: its box in pixels
        if bb.x0 < pad or bb.y0 < pad or bb.x1 > fig.bbox.width - pad or bb.y1 > fig.bbox.height - pad:  # figure 6: closer to a page edge than the pad
            bad.append(t.get_text())  # figure 6: report it
    return bad  # figure 6: empty when every string is clear of the edge


def legend_clearance_pt(fig, ax, leg, bars, line):  # figure 6: check that the legend clears the data
    """Smallest gap in points between the legend box and any bar or the curve; negative when they overlap."""  # figure 6: clearance docstring
    fig.canvas.draw()  # figure 6: lay everything out
    bb = leg.get_window_extent(fig.canvas.get_renderer())  # figure 6: legend box in pixels
    pt = 72.0 / fig.dpi  # figure 6: points per pixel
    gap = np.inf  # figure 6: smallest gap so far
    for r in bars:  # figure 6: every bar
        eb = r.get_window_extent()  # figure 6: its box in pixels
        dx, dy = max(bb.x0 - eb.x1, eb.x0 - bb.x1, 0.0), max(bb.y0 - eb.y1, eb.y0 - bb.y1, 0.0)  # figure 6: box-to-box distance per axis
        gap = min(gap, -1.0 if dx == 0.0 == dy else float(np.hypot(dx, dy)) * pt)  # figure 6: touching boxes count as overlap
    px = ax.transData.transform(line.get_xydata())  # figure 6: the curve in pixels
    t = np.linspace(0.0, px.shape[0] - 1.0, 8 * px.shape[0])  # figure 6: eight samples per segment, so a crossing between two points is caught
    X, Y = np.interp(t, np.arange(px.shape[0]), px[:, 0]), np.interp(t, np.arange(px.shape[0]), px[:, 1])  # figure 6: dense polyline
    dx, dy = np.maximum(np.maximum(bb.x0 - X, X - bb.x1), 0.0), np.maximum(np.maximum(bb.y0 - Y, Y - bb.y1), 0.0)  # figure 6: distance to the box per axis
    inside = (dx == 0.0) & (dy == 0.0)  # figure 6: samples inside the box
    gap = min(gap, -1.0 if inside.any() else float(np.hypot(dx, dy).min()) * pt - 0.5 * line.get_linewidth())  # figure 6: less half the stroke width
    return float(gap)  # figure 6: points


def _needed_top(fig, ax, leg, bars, line):  # figure 6: headroom for the legend
    """The y-axis top at which the legend box clears every bar and the curve under its x span by LEGEND_GAP_PT."""  # figure 6: headroom docstring
    fig.canvas.draw()  # figure 6: lay everything out
    bb = leg.get_window_extent(fig.canvas.get_renderer())  # figure 6: legend box in pixels
    pt = 72.0 / fig.dpi  # figure 6: points per pixel
    (xa, _), (xb, _) = ax.transData.inverted().transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])  # figure 6: x span of the legend in data units
    lo, hi = ax.get_xlim()  # figure 6: the window
    slack = LEGEND_GAP_PT / (ax.bbox.width * pt) * (hi - lo)  # figure 6: the gap, as an x distance, so a bar just beside the box counts
    under = [r.get_height() for r in bars if r.get_x() < xb + slack and r.get_x() + r.get_width() > xa - slack]  # figure 6: bars below the legend
    x, y = line.get_xdata(), line.get_ydata()  # figure 6: the curve
    under += list(y[(x >= xa - slack) & (x <= xb + slack)])  # figure 6: curve points below the legend
    axes_h = ax.bbox.height * pt  # figure 6: axes height in points
    drop = (ax.bbox.y1 - bb.y0) * pt + LEGEND_GAP_PT + 0.5 * line.get_linewidth()  # figure 6: legend bottom below the axes top, plus the gap and half the stroke
    return max(under, default=0.0) / (1.0 - drop / axes_h)  # figure 6: height h sits at h/top of the axes, the legend bottom at 1 - drop/axes_h


def _draw(fig, ax, y_real, y_grid, g, x_lo, x_hi):  # figure 6: everything on the axes
    """Draw the histogram, the curve, the labels and the legend on `ax`; returns the `info` dict of build_figure."""  # figure 6: drawing docstring
    inside = (y_grid >= x_lo) & (y_grid <= x_hi)  # figure 6: the curve is clipped to the plot window
    _, _, bars = ax.hist(y_real, bins=N_BINS, range=(x_lo, x_hi), density=True, color=S.ROLE["realised"]["color"],  # figure 6: 25 black bars across the window, area 1
                         edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_LW, label=LABEL_REALISED, zorder=2)  # figure 6: thin white edges; the first legend entry
    (line,) = ax.plot(y_grid[inside], g[inside], label=LABEL_IMPLIED, zorder=3, **S.ROLE["nn"])  # figure 6: the blue curve, in the NN role of style.py
    data_top = DATA_HEADROOM * float(max(max(r.get_height() for r in bars), g[inside].max()))  # figure 6: the tallest bar or curve point, plus headroom

    ax.set_xlim(x_lo, x_hi)  # figure 6: the plot window
    ax.xaxis.set_major_locator(MultipleLocator(nice_step(x_hi - x_lo, X_MAX_INTERVALS)))  # figure 6: a few round index levels
    ax.set_xlabel(XLABEL)  # figure 6: first of the two texts besides the legend
    ax.set_ylabel(YLABEL)  # figure 6: second of the two texts besides the legend

    def set_y(top, step):  # figure 6: y limits, ticks and fixed-point tick labels in one place
        decimals = max(0, -int(np.floor(np.log10(step) + 1e-9)))  # figure 6: digits after the point that the step needs
        ax.set_ylim(0.0, top)  # figure 6: the baseline is density zero
        ax.yaxis.set_major_locator(MultipleLocator(step))  # figure 6: ticks on multiples of the step
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 * step else f"{v:.{decimals}f}"))  # figure 6: 0, 0.0002, ...: no offset or exponent text

    set_y(*y_top_and_step(data_top))  # figure 6: provisional limits, to lay out the legend and the margins
    leg = ax.legend([bars, line], [LABEL_REALISED, LABEL_IMPLIED], **LEGEND_KW)  # figure 6: exactly two entries, histogram first
    _fit_margins(fig, ax)  # figure 6: fixes the axes height, which the legend headroom depends on
    set_y(*y_top_and_step(max(data_top, _needed_top(fig, ax, leg, bars, line))))  # figure 6: final limits: all data fit and the legend clears what lies under it
    _fit_margins(fig, ax)  # figure 6: the tick labels may have changed width

    clearance = legend_clearance_pt(fig, ax, leg, bars, line)  # figure 6: measured, not assumed
    if clearance < MIN_CLEARANCE_PT:  # figure 6: refuse a legend that touches the data
        raise RuntimeError(f"the legend is too close to (or covers) the data: clearance {clearance:.2f} pt, need {MIN_CLEARANCE_PT} pt")  # figure 6: say so
    crowded = texts_too_close_to_edge(fig, ax, leg)  # figure 6: clipped or cramped labels
    if crowded:  # figure 6: refuse them
        raise RuntimeError(f"text too close to the figure edge: {crowded}")  # figure 6: name them
    return dict(bars=bars, line=line, legend=leg, window=(x_lo, x_hi), n_real=int(y_real.size),  # figure 6: what the tests look at
                ylim_top=float(ax.get_ylim()[1]), clearance_pt=clearance)  # figure 6: the y limit and the measured legend clearance


def build_figure(arrays, meta=None):  # figure 6: draw
    """Draw Figure 6 from the arrays of data/option_vs_dax.npz; returns (fig, ax, info).  The caller closes the figure."""  # figure 6: builder docstring
    if meta is not None and meta.get("key") != KEY:  # figure 6: the json sidecar must describe this figure's data
        raise ValueError(f"meta describes {meta.get('key')!r}, not {KEY!r}")  # figure 6: report it
    y_real, y_grid, g, x_lo, x_hi = checked(arrays)  # figure 6: validated inputs
    S.use()  # figure 6: journal rcParams, once, before the figure exists
    fig, ax = plt.subplots(figsize=FIG_SIZE)  # figure 6: one panel at the module's size
    try:  # figure 6: a figure that fails a check is closed, not leaked
        info = _draw(fig, ax, y_real, y_grid, g, x_lo, x_hi)  # figure 6: draw and check
    except BaseException:  # figure 6: any failure, including KeyboardInterrupt
        plt.close(fig)  # figure 6: release it
        raise  # figure 6: and pass the error on
    return fig, ax, info  # figure 6: the caller owns the figure


def render(arrays=None, meta=None, data_dir=None, out_root=None):  # figure 6: draw and save
    """Draw the figure from data/option_vs_dax.{npz,json} (or from `arrays`/`meta`) and write the PDF and PNG; returns both paths."""  # figure 6: render docstring
    if arrays is None:  # figure 6: the default is the stored data
        arrays, meta = D.load_data(KEY, data_dir)  # figure 6: read it through data_io, like every other renderer
    fig, _, _ = build_figure(arrays, meta)  # figure 6: draw
    try:  # figure 6: always release the figure
        return S.save(fig, OUT_STEM, out_root=out_root)  # figure 6: out/pdf/F6_option_vs_dax.pdf and out/png/F6_option_vs_dax.png
    finally:  # figure 6: also when save refuses the figure
        plt.close(fig)  # figure 6: release it


def main():  # figure 6: command-line entry
    pdf, png = render()  # figure 6: write both files
    print(f"wrote {pdf}\nwrote {png}")  # figure 6: say where
    return pdf, png  # figure 6: for callers


if __name__ == "__main__":  # figure 6: script entry point
    main()  # figure 6: python -m paper_figures.render.option_vs_dax
