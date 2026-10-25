"""Stage 2 for Main Figure 4 (bsbench).  Reads data/bsbench.{npz,json} only (numpy + matplotlib).

(a) tau = 0.373: densities of x = log(S_tau / F_tau) over the quoted range -- the recovered
    density (blue) against a constant-volatility Black-Scholes lognormal at the matched ATM-forward
    vol (grey dashed); the thin vertical line marks the downside threshold 0.8 F_tau.
(b) Q(S_tau < 0.8 F_tau) against maturity.  Blue: recovered density (digital price read off the NN
    call surface); grey dashed: Black-Scholes.  A maturity that failed a predefined acceptance
    test (tau = 0.123: poor wing fit near the threshold) is drawn as an open marker, joined by a
    dotted connector, and kept out of the solid line.  The dagger marks the tau = 0.2 point whose
    threshold lies below the lowest quoted strike (footnote in the caption).
"""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import style as S

KEY = "bsbench"
Y_HEADROOM = 1.34                               # panel (a): ymax = Y_HEADROOM * highest peak
MS_FILLED = 3.4
MS_OPEN = 3.9
MS_BS = 2.4
Y_FLOOR = 0.008                                 # panel (b): the y axis starts this far below zero
DAGGER_SIZE = 11
EXCLUDED_LABEL = "excluded (poor wing fit)"
REC_LABEL = "Recovered density"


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
    ax.axvline(pa["x_alpha"], **S.ROLE["zero"], zorder=1)
    ax.plot(x, g_bs, **S.ROLE["bs"], zorder=2)
    ax.plot(x, g_rec, **S.ROLE["nn"], zorder=3)
    ymax = Y_HEADROOM * max(float(g_rec.max()), float(g_bs.max()))
    ax.set_xlim(pa["x_lo"], pa["x_hi"])
    ax.set_ylim(0.0, ymax)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.text(pa["x_alpha"] + 0.012, 0.965 * ymax, r"$0.8F_\tau$", ha="left", va="top", fontsize=7)
    ax.text(0.035, 0.95, S.tau_label(pa["tau"]), transform=ax.transAxes, ha="left", va="top")
    ax.set_xlabel(r"$x = \log(S_\tau/F_\tau)$")
    ax.set_ylabel(r"Density of $x$")
    handles = [Line2D([], [], **S.ROLE["nn"]), Line2D([], [], **S.ROLE["bs"])]
    ax.legend(handles, [REC_LABEL, S.LABELS["bs"]], loc="upper right", borderaxespad=0.4,
              handlelength=1.8)
    S.panel_label(ax, "(a)")


def _panel_b(ax, arrays, meta):
    tau, q_rec, q_bs = arrays["b_tau"], arrays["b_Q_rec"], arrays["b_Q_bs"]
    acc = np.asarray(arrays["b_accepted"], dtype=bool)
    nn, bs = S.ROLE["nn"], S.ROLE["bs"]
    excl = {**S.ROLE["excluded"], "color": S.ROLE["excluded"]["mec"], "ms": MS_OPEN}   # marker only, no line

    ax.plot(tau, q_bs, **bs, marker="o", ms=MS_BS, mew=0, zorder=2)
    ax.plot(tau[acc], q_rec[acc], **nn, marker="o", ms=MS_FILLED, mew=0, zorder=3)
    for j in np.flatnonzero(~acc):                      # dotted connector from each excluded point
        k = min(int(j) + 1, tau.size - 1)               # to the next maturity on the solid line
        ax.plot(tau[[j, k]], q_rec[[j, k]], color=nn["color"], lw=nn["lw"], ls=S.DOTTED, zorder=2.5)
    ax.plot(tau[~acc], q_rec[~acc], **excl, zorder=4)

    i_fn = int(np.argmin(np.abs(tau - meta["footnote"]["tau"])))        # the support-limited point
    ax.annotate(r"$^{\dagger}$", xy=(tau[i_fn], q_rec[i_fn]), xytext=(-1.5, 2.5),
                textcoords="offset points", ha="right", va="bottom", fontsize=DAGGER_SIZE)

    ax.set_xlim(0.04, 0.95)
    ax.set_ylim(-Y_FLOOR, 0.19)                         # a little room below 0 so no marker is clipped
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel(r"Maturity $\tau$ (years)")
    ax.set_ylabel(r"$Q(S_\tau < 0.8F_\tau)$")
    handles = [Line2D([], [], **nn, marker="o", ms=MS_FILLED, mew=0),
               Line2D([], [], **bs, marker="o", ms=MS_BS, mew=0),
               Line2D([], [], **excl)]
    ax.legend(handles, [REC_LABEL, S.LABELS["bs"], EXCLUDED_LABEL], loc="upper left",
              borderaxespad=0.4, handlelength=1.8)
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
