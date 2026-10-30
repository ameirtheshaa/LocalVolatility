#!/usr/bin/env python3
r"""Render the publication figure from pubfig_realised_data.npz / _stats.json.

No TensorFlow import anywhere in this file: everything model-side was already reduced
to arrays by pubfig_realised_compute.py, so this script is pure matplotlib/numpy and
runs in well under a second. Re-running it must be byte-for-byte deterministic (see
main(), which strips the volatile PDF/PNG metadata fields), so the figure can be
regenerated for a diff without producing spurious churn.

Style is intentionally NOT taken from pubstyle.py -- that module is tuned for the
beamer deck (sans-serif, viridis, 2-up panels). This is a manuscript figure: serif
Computer Modern, single narrow panel, no title, no grid, no top/right spines. See the
rcParams block in main().
"""
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
IN_NPZ = os.path.join(HERE, "pubfig_realised_data.npz")
IN_JSON = os.path.join(HERE, "pubfig_realised_stats.json")
OUTDIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "presentation",
                      "figures", "forward_density")

_trapz = getattr(np, "trapezoid", None) or np.trapz

# Toggle for the "with vs without the Gaussian reference" comparison the plan asks
# for. main() is called once per rendered variant by __main__.
INCLUDE_GAUSSIAN = os.environ.get("PUBFIG_NO_GAUSSIAN", "0") != "1"
GRAYSCALE = os.environ.get("PUBFIG_GRAYSCALE", "0") == "1"
SUPPLEMENT = os.environ.get("PUBFIG_SUPPLEMENT", "0") == "1"

K_TRAIN_LO, K_TRAIN_HI = 3600.0, 10000.0
MASS_OUTSIDE_DOTTED_THRESHOLD = 0.01  # 1%: below this, draw the whole curve solid


def set_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        # cmr10 (the plain text serif face) has no U+2212 glyph -- only the 'cm'
        # MATHTEXT fontset does. Tick labels go through mathtext (use_mathtext=True
        # above), so they get a proper minus regardless; the on-canvas skewness
        # numbers are set in mathtext explicitly (see the "proper minus sign" note
        # by their ax.text call) rather than via a manual unicode substitution that
        # cmr10 cannot render.
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 100,
    })


def kde_fixed(x, grid, h):
    """Copied from pub_realised.py -- KDE at a prescribed bandwidth, pre-shrunk so the
    drawn curve has s.d. exactly 1."""
    from scipy.stats import gaussian_kde
    xs = np.asarray(x, float) / np.sqrt(1.0 + h ** 2)
    k = gaussian_kde(xs)
    k.set_bandwidth(bw_method=h / xs.std(ddof=1))
    return k(grid)


def nq(x):
    """Copied from pub_realised.py -- normal-quantile transform of the empirical CDF
    at Blom positions.  No bandwidth."""
    xs = np.sort(np.asarray(x, float))
    n = xs.size
    return xs, norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))


def cdf_of(g, z):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(z))])
    return np.clip(c / c[-1], 1e-12, 1.0 - 1e-12)


def tau_ramp(n):
    """Single-hue lightness ramp, light (short tau) -> dark (long tau).  Stays
    correctly ordered when printed in grayscale, unlike a hue-based map."""
    cmap = plt.cm.Blues
    return [cmap(t) for t in np.linspace(0.35, 0.95, n)]


def draw_split(ax, x, y, in_dom, color, lw, zorder, label=None):
    """Draw y(x) solid where in_dom, dotted where not, as ONE logical curve (so the
    legend gets a single solid-style handle) -- the dotted excursion is a visual
    footnote, not a second series."""
    ax.plot(x, y, color=color, lw=lw, zorder=zorder, label=label)
    if not in_dom.all():
        # dotted overlay exactly on the out-of-domain stretches, drawn on top
        out = ~in_dom
        # split into contiguous runs so the dotted segments don't bridge gaps
        idx = np.where(out)[0]
        splits = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
        for seg in splits:
            if seg.size < 2:
                continue
            ax.plot(x[seg], y[seg], color=color, lw=lw, ls=(0, (1, 1)), zorder=zorder + 0.5)


def render_main(d, st, include_gaussian, grayscale, suffix=""):
    set_rc()
    taus = list(st["taus"])
    per_tau = st["per_tau"]
    z_all = d["z"]           # (n_tau, n_K) -- each tau's OWN native z-grid
    g_all = d["g"]           # (n_tau, n_K)
    mask_in = d["mask_in_domain"]   # (n_K,) -- same K-window for every tau
    z_his = d["z_his"]

    cols = tau_ramp(len(taus))
    if grayscale:
        cols = [(0, 0, 0, a) for a in np.linspace(0.35, 0.95, len(taus))]

    fig, ax = plt.subplots(figsize=(3.4, 2.5))

    # ---- realised DAX: histogram (behind) + Scott-bandwidth KDE (on top) ----
    ax.hist(z_his, bins=30, density=True, color="0.85", edgecolor="none",
            alpha=0.25, zorder=1)
    from scipy.stats import gaussian_kde
    h_scott = float(gaussian_kde(z_his).factor)
    zg = np.linspace(-4.5, 4.5, 700)
    his_curve = kde_fixed(z_his, zg, h_scott)
    ax.plot(zg, his_curve, color="black", lw=1.6, zorder=5, label="Realised DAX")

    # ---- five Q densities, analytic, single-hue ramp ----
    tau_handles = []
    skew_check_max = 0.0
    for j, T in enumerate(taus):
        zj, gj = z_all[j], g_all[j]
        # per-plan: only dot the out-of-domain stretch for a tau whose mass outside
        # the calibrated quote domain is actually >= 1%; below that, draw solid --
        # dotting every curve regardless would flag a fact (K<3600 or K>10000) that
        # is negligible for the short maturities and misleadingly uniform-looking.
        this_mask = (mask_in if per_tau[j]["mass_outside_domain"] >= MASS_OUTSIDE_DOTTED_THRESHOLD
                     else np.ones_like(mask_in))
        draw_split(ax, zj, gj, this_mask, cols[j], 0.9, 3 + 0.01 * j)
        h = plt.Line2D([], [], color=cols[j], lw=0.9)
        tau_handles.append(h)

        # integration + canvas-vs-JSON assertion, on the SAME native z-grid the
        # compute step used -- no independent z-window to (dis)agree about
        ig = float(_trapz(gj, zj))
        assert abs(ig - per_tau[j]["integral_g"]) < 1e-3, (
            f"tau={T}: canvas integral(g)={ig:.5f} != JSON {per_tau[j]['integral_g']:.5f}")
        m1 = float(_trapz(zj * gj, zj)) / ig
        m2 = float(_trapz((zj - m1) ** 2 * gj, zj)) / ig
        sk_canvas = float(_trapz(((zj - m1) / np.sqrt(m2)) ** 3 * gj, zj)) / ig
        d_sk = abs(sk_canvas - per_tau[j]["skew_quadrature"])
        skew_check_max = max(skew_check_max, d_sk)
        assert d_sk < 1e-3, (
            f"tau={T}: canvas skew {sk_canvas:.4f} != JSON skew_quadrature "
            f"{per_tau[j]['skew_quadrature']:.4f}")

    # ---- standard Gaussian reference ----
    if include_gaussian:
        ax.plot(zg, norm.pdf(zg), color="0.55", lw=0.8, ls=(0, (3, 2)), zorder=2,
                label="Standard Gaussian")

    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Standardised value")
    ax.set_ylabel("Density")

    # ---- legend with a right-aligned skewness column ----
    handles = [plt.Line2D([], [], color="black", lw=1.6)] + tau_handles
    if include_gaussian:
        handles.append(plt.Line2D([], [], color="0.55", lw=0.8, ls=(0, (3, 2))))
    labels = (["Realised DAX"] + [rf"$\tau = {t:.2f}$ yr" for t in taus]
              + (["Standard Gaussian"] if include_gaussian else []))
    skews = ([st["realised"]["skew_primary_discounted"]]
             + [pt["skew_quadrature"] for pt in per_tau]
             + ([None] if include_gaussian else []))

    leg = ax.legend(handles, labels, loc="upper left", frameon=False,
                    handlelength=1.6, labelspacing=0.35, borderaxespad=0.3,
                    bbox_to_anchor=(0.0, 0.93))
    # Final layout FIRST, then read the legend rows' positions: the skewness column
    # is placed in axes-fraction coordinates on exactly those rows, and nothing moves
    # afterwards (savefig is called without bbox_inches="tight").
    fig.tight_layout(pad=0.4)
    fig.canvas.draw()
    to_axes = ax.transAxes.inverted()
    texts = leg.get_texts()
    rows = [to_axes.transform(((t.get_window_extent().x0 + t.get_window_extent().x1) / 2,
                               (t.get_window_extent().y0 + t.get_window_extent().y1) / 2))[1]
            for t in texts]
    label_x1 = max(to_axes.transform((t.get_window_extent().x1, 0.0))[0] for t in texts)
    x_col = label_x1 + 0.13          # right edge of the numbers
    pitch = rows[0] - rows[1]
    ax.text(x_col, rows[0] + pitch, "Skewness", transform=ax.transAxes,
            ha="right", va="center", fontsize=plt.rcParams["legend.fontsize"])
    for y, sk in zip(rows, skews):
        if sk is None:
            continue
        # mathtext for a true minus sign (cmr10 has no U+2212 glyph)
        ax.text(x_col, y, rf"${sk:.2f}$", transform=ax.transAxes, ha="right",
                va="center", fontsize=plt.rcParams["legend.fontsize"])

    # the column must clear every curve: at each row, the curves' maximum over the
    # column's horizontal span must lie below that row
    xspan = ax.transData.inverted().transform(
        ax.transAxes.transform([[label_x1, 0.0], [x_col, 0.0]]))[:, 0]
    probe = np.linspace(xspan[0], xspan[1], 25)
    curves_xy = [(zg, his_curve)] + [(z_all[j], g_all[j]) for j in range(len(taus))]
    if include_gaussian:
        curves_xy.append((zg, norm.pdf(zg)))
    top = max(float(np.interp(px, xs, ys, left=0.0, right=0.0))
              for px in probe for xs, ys in curves_xy)
    top_axes = ax.transAxes.inverted().transform(ax.transData.transform((0.0, top)))[1]
    lowest = min(y for y, sk in zip(rows, skews) if sk is not None)
    assert top_axes < lowest - 0.3 * pitch, "skewness column collides with a curve"

    stem = "pubfig_realised_skew" + suffix
    for ext, kw in ((".pdf", dict(metadata={"CreationDate": None})),
                   (".png", dict(dpi=600, metadata={"Software": None}))):
        fig.savefig(os.path.join(OUTDIR, stem + ext), **kw)
    plt.close(fig)
    return skew_check_max


def render_supplement(d, st):
    set_rc()
    taus = list(st["taus"])
    per_tau = st["per_tau"]
    z_all = d["z"]
    g_all = d["g"]
    mask_in = d["mask_in_domain"]
    z_his = d["z_his"]
    cols = tau_ramp(len(taus))

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    lim = 3.3
    ax.plot([-lim, lim], [-lim, lim], color="0.55", lw=0.8, ls=(0, (3, 2)), zorder=1,
            label="Standard Gaussian")

    xs, zz = nq(z_his)
    ax.plot(xs, zz, color="black", lw=1.6, zorder=5, label="Realised DAX")

    for j, T in enumerate(taus):
        zj, gj = z_all[j], g_all[j]
        F = cdf_of(gj, zj)
        y = norm.ppf(F)
        this_mask = (mask_in if per_tau[j]["mass_outside_domain"] >= MASS_OUTSIDE_DOTTED_THRESHOLD
                     else np.ones_like(mask_in))
        draw_split(ax, zj, y, this_mask, cols[j], 0.9, 3 + 0.01 * j)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Standardised value")
    ax.set_ylabel(r"$\Phi^{-1}(F)$")

    tau_handles = [plt.Line2D([], [], color=cols[j], lw=0.9) for j in range(len(taus))]
    handles = ([plt.Line2D([], [], color="black", lw=1.6)] + tau_handles
               + [plt.Line2D([], [], color="0.55", lw=0.8, ls=(0, (3, 2)))])
    labels = (["Realised DAX"] + [rf"$\tau = {t:.2f}$ yr" for t in taus]
              + ["Standard Gaussian"])
    ax.legend(handles, labels, loc="upper left", frameon=False, handlelength=1.6,
              labelspacing=0.35, borderaxespad=0.3)

    fig.tight_layout(pad=0.4)
    for ext, kw in ((".pdf", dict(metadata={"CreationDate": None})),
                   (".png", dict(dpi=600, metadata={"Software": None}))):
        fig.savefig(os.path.join(OUTDIR, "pubfigS_realised_nq" + ext), **kw)
    plt.close(fig)


def main():
    d = np.load(IN_NPZ, allow_pickle=True)
    st = json.load(open(IN_JSON))
    os.makedirs(OUTDIR, exist_ok=True)

    skew_check_max = render_main(d, st, include_gaussian=INCLUDE_GAUSSIAN,
                                 grayscale=GRAYSCALE,
                                 suffix="_nogauss" if not INCLUDE_GAUSSIAN else
                                        ("_grayscale" if GRAYSCALE else ""))
    print(f"canvas-vs-JSON skew max abs diff: {skew_check_max:.2e}")

    if INCLUDE_GAUSSIAN and not GRAYSCALE:
        for ext in (".pdf", ".png"):
            p = os.path.join(OUTDIR, "pubfig_realised_skew" + ext)
            print(f"wrote {p}  sha256={hashlib.sha256(open(p, 'rb').read()).hexdigest()}")
        # Internal diagnostic only -- not proposed for the manuscript (PUBFIG_REALISED.md).
        if SUPPLEMENT:
            render_supplement(d, st)
            for ext in (".pdf", ".png"):
                p = os.path.join(OUTDIR, "pubfigS_realised_nq" + ext)
                print(f"wrote {p}  sha256={hashlib.sha256(open(p, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
