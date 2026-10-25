"""Journal style for the paper figure set.

This is the ONLY module that holds colours, role styles and fixed legend strings.  Figure code
refers to *roles* (``ROLE["nn"]``, ``LABELS["truth"]``), never to colour literals, so the whole
set can be restyled -- or checked for grayscale separability -- in one place.

Independent of the deck's pubstyle.py and of density_validation/journal_style.py: neither is
imported, directly or indirectly.  numpy + matplotlib only (no TensorFlow).

Visual language (binding across all seven figures): NN / recovered density blue solid; raw
finite differences of quotes vermilion diamonds (rounding-consistent values faded, never open);
market quotes black dots; exact synthetic truth black solid; local-volatility simulation BLACK
dashed (chosen over dark grey so it separates from the blue NN line in grayscale); Black-Scholes
grey dashed; realised DAX thick black; the standardised N(0,1) reference grey DASH-DOT (so it is
never read as the Black-Scholes benchmark); strikes outside a maturity's quoted range dotted and
lightly shaded; OPEN markers mean excluded / support-limited and nothing else.

Typical use::

    from paper_figures import style as S
    S.use()                                         # once, before creating any figure
    fig, axes = S.new_figure("selfconsistency", ncols=2)
    ax = axes[0]
    ax.plot(x, f_nn, **S.ROLE["nn"], label=S.LABELS["nn_density"])
    S.panel_label(ax, "(a)")
    S.save(fig, S.M.figure("selfconsistency")["out_stem"])

Text typeset outside ``$...$`` must be plain ASCII *and* avoid the characters ``< > | \\ ^ _ { } ~ "``:
matplotlib's cmr10 is a raw TeX font, so it prints those as accents, quotes, dashes or inverted
punctuation (``<`` comes out as an inverted exclamation mark) -- and every non-ASCII character
either as a tofu box or as a different glyph (U+00B1 prints as "ffi"), in both cases without a
warning that names the problem.  Write such symbols through mathtext instead: ``$<$``, ``$|x|$``,
``$f_T$``, ``$\\pm$``, ``$\\tau$``, ``$\\endash$``.  save() refuses to write a figure that breaks
this rule.
"""
import logging
import os
import re
import struct
import warnings
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")                    # headless + deterministic; set before pyplot loads
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.text import Text         # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib import font_manager      # noqa: E402

if __package__:
    from . import manifest as M
else:                                    # imported as a top-level module (PF on sys.path)
    import manifest as M

# ----------------------------------------------------------------- palette ----
# Private names: the single place where colour literals live.
_BLUE = "#1f4e8c"                        # the NN / autodiff route
_BLUE_LIGHT = "#a9c1e3"                  # halo under the NN line
_ORANGE = "#D55E00"                      # raw second differences of quotes (Okabe-Ito vermillion)
_GREY_DARK = "#4d4d4d"
_GREY_MID = "#7f7f7f"
_GREY_REF = "#9a9a9a"
_GREY_BAND = "#d9d9d9"
_GREY_SHADE = "#efefef"

DOTTED = (0, (1, 1.3))                   # dash pattern for "outside the supported range"
DASHED = (0, (4, 2))

# Role -> keyword arguments for Line2D / Axes.plot (or for Axes.fill_between / axvspan where
# the keys are facecolor / edgecolor).  Marker roles have ls="none" and no line.
ROLE = {
    "nn":           dict(color=_BLUE, ls="-", lw=1.3),
    "nn_halo":      dict(color=_BLUE_LIGHT, ls="-", lw=3.2),      # underlay when NN overlays truth
    "raw_fd":       dict(marker="D", ms=3.0, color=_ORANGE, mec=_ORANGE, ls="none"),
    "raw_fd_faded": dict(marker="D", ms=3.0, color=_ORANGE, alpha=0.3, mew=0, ls="none"),
    "market":       dict(marker="o", ms=2.6, color="k", mew=0, ls="none"),
    "truth":        dict(color="k", ls="-", lw=0.9),
    "lv_sim":       dict(color="k", ls=DASHED, lw=1.0),            # black dashed: separable from the blue NN line in grayscale
    "band":         dict(facecolor=_GREY_BAND, edgecolor="none"),
    "bs":           dict(color=_GREY_MID, ls=DASHED, lw=1.1),
    "realised":     dict(color="k", lw=1.5),
    "zero":         dict(color=_GREY_REF, lw=0.5),
    "shade":        dict(facecolor=_GREY_SHADE, edgecolor="none"),
    "excluded":     dict(marker="o", mfc="white", mec=_BLUE, mew=0.9, ls="none"),
    "ref_slope":    dict(color=_GREY_REF, ls=(0, (3, 2)), lw=0.8),
    "metric":       dict(color="k", lw=1.1),                      # non-density error metrics
    # symmetric N(0,1) reference in standardised coordinates -- NOT the Black-Scholes benchmark
    # (in price space a lognormal is right-skewed), so it gets its own dash-dot style and label
    "gauss_ref":    dict(color=_GREY_MID, ls=(0, (5, 1.5, 1, 1.5)), lw=0.8),
}

# Fixed legend strings (plain ASCII outside mathtext, see the module docstring).  The en dash
# of "Black-Scholes" goes through mathtext because U+2013 is not in cmr10 (a plain U+2013
# character would print a tofu box).
LABELS = {
    "nn_density":   "NN density (autodiff)",
    "nn_price":     r"NN price $C_{\mathrm{NN}}$",
    "raw_fd":       "Second difference of quotes",
    "raw_fd_faded": "  within quote precision of zero",
    "market":       "Market quotes",
    "truth":        "Exact density",
    "lv_sim":       "Simulated local-vol model",
    "bs":           r"Black$\endash$Scholes (ATM vol)",
    "realised":     "Realised DAX",
    "gauss":        r"$N(0,1)$ reference",
    "qskew":        "5/50/95% quantile skewness",
}

PANEL_DX = -0.13                         # panel-label offset from the axes' left edge (axes fraction)
PANEL_DY = 1.04
PNG_DPI = 600

_RC = {
    # text
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,     # tick labels through mathtext: real minus signs
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    # lines, axes, ticks
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    # output
    "pdf.fonttype": 42,
    "savefig.dpi": PNG_DPI,
    "figure.dpi": 100,
    "savefig.bbox": "standard",              # never "tight": the page must equal the figure size
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def use(reset=True):
    """Install the journal rcParams.  Call once, before creating any figure.

    reset=True first restores matplotlib's built-in defaults (the user's matplotlibrc is not
    consulted), so the only departures from stock matplotlib are the ones listed in _RC.
    """
    try:
        font_manager.findfont("cmr10", fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError("font 'cmr10' (bundled with matplotlib) was not found; the figures "
                           "would silently fall back to another font") from exc
    if reset:
        matplotlib.rcdefaults()
    matplotlib.rcParams.update(_RC)


def new_figure(key, **subplot_kw):
    """``plt.subplots`` at manifest.size(key): returns ``(fig, axes)``; kwargs go to subplots.

    Call use() first.  Close the figure with ``plt.close(fig)`` when done (save() does not).
    """
    return plt.subplots(figsize=M.size(key), **subplot_kw)


# --------------------------------------------------------------- small helpers ----
def tau_colors(n=5):
    """`n` RGB tuples from matplotlib's Blues, sampled over [0.40, 0.95], light -> dark."""
    if n < 1:
        raise ValueError("n must be >= 1")
    cmap = matplotlib.colormaps["Blues"]
    return [tuple(cmap(v)[:3]) for v in np.linspace(0.40, 0.95, n)]


def tau_label(t):
    r"""Legend / title text for a maturity, always three decimals: ``$\tau = 0.200$``."""
    return rf"$\tau = {t:.3f}$"


def panel_label(ax, text, dx=PANEL_DX):
    """Upright "(a)"-style tag at axes fraction (dx, 1.04); same offset in every figure.

    `dx` is the x position in axes-fraction units (default -0.13), not a shift on top of it.
    """
    return ax.text(dx, PANEL_DY, text, transform=ax.transAxes, ha="left", va="bottom",
                   fontsize=8, fontweight="normal", fontstyle="normal")


def shade_outside(ax, lo, hi):
    """Light-grey spans from the left axis edge to `lo` and from `hi` to the right edge.

    Uses the current x-limits (set them first); they are frozen afterwards.  zorder 0.
    Returns the list of span artists (none if [lo, hi] covers the whole axis).
    """
    x0, x1 = ax.get_xlim()
    a, b = min(x0, x1), max(x0, x1)
    spans = []
    if lo > a:
        spans.append(ax.axvspan(a, min(lo, b), zorder=0, **ROLE["shade"]))
    if hi < b:
        spans.append(ax.axvspan(max(hi, a), b, zorder=0, **ROLE["shade"]))
    ax.set_xlim(x0, x1)
    return spans


def split_line(ax, x, y, lo, hi, color, lw, label=None, zorder=2):
    """Plot y(x) solid where lo <= x <= hi and dotted outside; return the Line2D list.

    `x` must be non-decreasing.  The curve is cut at *samples*: the inside segment is
    x[i0..i1] (first / last sample inside [lo, hi]), the dotted segments are x[..i0] and
    x[i1..].  Each dotted segment therefore shares exactly one sample -- its boundary sample
    -- with the solid one and never overlaps it, so a dotted stroke is never drawn on top of a
    solid one.  Only the inside segment carries `label`.  Returned order: left-outside,
    inside, right-outside (absent parts are omitted).  If no sample lies inside, the whole
    curve is drawn dotted and carries the label.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if lo > hi:
        raise ValueError(f"lo={lo} must not exceed hi={hi}")
    if x.size > 1 and not np.all(np.diff(x) >= 0):
        raise ValueError("x must be non-decreasing")
    style = dict(color=color, lw=lw, zorder=zorder)
    inside = np.flatnonzero((x >= lo) & (x <= hi))
    if inside.size == 0:
        return list(ax.plot(x, y, ls=DOTTED, label=label, **style))
    i0, i1 = int(inside[0]), int(inside[-1])
    lines = []
    if i0 > 0:
        lines += ax.plot(x[:i0 + 1], y[:i0 + 1], ls=DOTTED, label="_nolegend_", **style)
    lines += ax.plot(x[i0:i1 + 1], y[i0:i1 + 1], ls="-", label=label, **style)
    if i1 < x.size - 1:
        lines += ax.plot(x[i1:], y[i1:], ls=DOTTED, label="_nolegend_", **style)
    return lines


def offscale_markers(ax, x, y, ylo, yhi, color, **kw):
    """Mark points outside [ylo, yhi]: "^" at yhi for y > yhi, "v" at ylo for y < ylo.

    Markers are drawn with clip_on=False so they sit on the axis edge uncut; autoscaling is
    left alone.  Extra keyword arguments go to Axes.plot.  Returns the number of off-scale
    points (NaN y or non-finite x are ignored).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x)
    with np.errstate(invalid="ignore"):
        up = ok & (y > yhi)
        down = ok & (y < ylo)
    style = dict(ls="none", ms=3.0, mew=0, zorder=4)
    style.update(kw)
    style.pop("clip_on", None)
    for mask, marker, edge in ((up, "^", yhi), (down, "v", ylo)):
        if mask.any():
            ax.plot(x[mask], np.full(int(mask.sum()), float(edge)), marker=marker, color=color,
                    clip_on=False, scalex=False, scaley=False, **style)
    return int(up.sum() + down.sum())


# -------------------------------------------------------------------- saving ----
_PDF_META = {"Creator": "paper_figures", "CreationDate": None, "Producer": None}
_PNG_META = {"Software": None}


@contextmanager
def _quiet_fonttools():
    """fontTools logs 'created timestamp seems very low' for cmr10 on every save; hide it."""
    lg = logging.getLogger("fontTools.ttLib.tables._h_e_a_d")
    old = lg.level
    lg.setLevel(logging.ERROR)
    try:
        yield
    finally:
        lg.setLevel(old)


def _pdf_page_size_in(path):
    with open(path, "rb") as fh:
        data = fh.read()
    m = re.search(rb"/MediaBox\s*\[\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*\]", data)
    if m is None:
        raise RuntimeError(f"{path}: no /MediaBox found")
    x0, y0, x1, y1 = (float(g) for g in m.groups())
    return (x1 - x0) / 72.0, (y1 - y0) / 72.0


def _png_size_px(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    return struct.unpack(">II", head[16:24])


def _check_page_size(fig, pdf_path, png_path):
    fw, fh = fig.get_size_inches()
    pw, ph = _pdf_page_size_in(pdf_path)
    if abs(pw - fw) * 72.0 > 0.02 or abs(ph - fh) * 72.0 > 0.02:
        raise RuntimeError(f"{pdf_path}: page is {pw:.4f} x {ph:.4f} in, figure is "
                           f"{fw:.4f} x {fh:.4f} in (was a tight bounding box used?)")
    wpx, hpx = _png_size_px(png_path)
    if abs(fw * PNG_DPI - wpx) > 1.0 or abs(fh * PNG_DPI - hpx) > 1.0:    # int() truncation
        raise RuntimeError(f"{png_path}: {wpx} x {hpx} px, expected {fw * PNG_DPI:.2f} x "
                           f"{fh * PNG_DPI:.2f} px")


# ASCII characters that cmr10 (a raw TeX font) prints as something else when they sit in plain
# text: < > as inverted punctuation, | and { as dashes, \ and " as quotes, ^ _ ~ } as accents.
_PLAIN_TEXT_BAD = frozenset('<>|\\^_{}~"')


def _plain_segments(s, parse_math):
    """The parts of `s` that matplotlib typesets as plain text (outside $...$ pairs)."""
    n = len(re.findall(r"(?<!\\)\$", s))
    if not parse_math or n == 0 or n % 2 == 1:          # no math: the whole string is plain
        return [s.replace("\\$", "$")]
    return [seg.replace("\\$", "$") for seg in re.split(r"(?<!\\)\$", s)[0::2]]


def _text_problems(fig):
    """['text': offending characters, ...] for every visible Text that cmr10 would misprint."""
    problems = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        bad = {c for c in s if ord(c) > 126}                       # non-ASCII, even inside $...$
        for seg in _plain_segments(s, t.get_parse_math()):
            bad |= {c for c in seg if c in _PLAIN_TEXT_BAD}
        if bad:
            problems.append(f"{s!r}: {' '.join(repr(c) for c in sorted(bad))}")
    return problems


def save(fig, out_stem, out_root=None):
    """Write ``out/pdf/<out_stem>.pdf`` and ``out/png/<out_stem>.png`` (600 dpi); return both.

    * never a tight bounding box: the page equals ``fig.get_size_inches()`` (checked);
    * volatile metadata is stripped (no creation date, producer, software tag), so identical
      figures give identical bytes;
    * text that cmr10 would misprint -- non-ASCII characters, or ``< > | \\ ^ _ { } ~ "`` outside
      mathtext -- raises RuntimeError before anything is written (see the module docstring);
    * a glyph missing from the font ("Glyph ... missing from font(s) cmr10") deletes the
      outputs and raises RuntimeError instead of shipping a tofu box.

    `out_root` (default: paper_figures/out) is the directory that holds the pdf/ and png/
    sub-folders; tests and demos pass a temporary one.  The figure is left open.
    """
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    if out_root is None:
        pdf_dir, png_dir = M.OUT_PDF, M.OUT_PNG
    else:
        pdf_dir, png_dir = os.path.join(out_root, "pdf"), os.path.join(out_root, "png")
    pdf_path = os.path.join(pdf_dir, out_stem + ".pdf")
    png_path = os.path.join(png_dir, out_stem + ".png")

    with warnings.catch_warnings(record=True) as caught, _quiet_fonttools(), \
            matplotlib.rc_context({"savefig.bbox": "standard"}):
        warnings.simplefilter("always")
        fig.canvas.draw()                    # materialise the tick labels so they are checked too
        problems = _text_problems(fig)
        if not problems:
            os.makedirs(pdf_dir, exist_ok=True)
            os.makedirs(png_dir, exist_ok=True)
            fig.savefig(pdf_path, format="pdf", dpi=PNG_DPI, metadata=dict(_PDF_META))
            fig.savefig(png_path, format="png", dpi=PNG_DPI, metadata=dict(_PNG_META))
    if problems:
        raise RuntimeError("figure text that cmr10 cannot typeset correctly (use ASCII and put "
                           "symbols in mathtext, e.g. $\\pm$ $\\tau$ $\\endash$ $<$ $f_T$): "
                           + "; ".join(problems))
    bad = sorted({str(w.message) for w in caught if "missing from font" in str(w.message)})
    if bad:
        for p in (pdf_path, png_path):
            if os.path.exists(p):
                os.remove(p)
        raise RuntimeError("figure uses glyphs that cmr10 does not have (typeset them through "
                           "mathtext): " + "; ".join(bad))
    for w in caught:                         # pass every other warning on to the caller
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    _check_page_size(fig, pdf_path, png_path)
    return pdf_path, png_path
