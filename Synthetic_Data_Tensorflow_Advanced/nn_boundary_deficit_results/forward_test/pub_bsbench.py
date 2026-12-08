#!/usr/bin/env python3
r"""Figure 8 (deck numbering): the recovered density against a Black-Scholes economic
benchmark -- a lognormal at the ATM-forward vol.

Panel (a), tau=0.373 (the widest quote range of the five): the recovered density
versus the BS lognormal, in log-moneyness x = log(S_T/F_T), plotted as
g(x) = f(K) K so the Jacobian is explicit (solid vs dashed).

Panel (b), included when it adds interpretation beyond panel (a): Q(S_T < 0.8 F_T)
against tau for the market (reconstructed) and BS densities, wherever both are
inside the reliable support -- panel (b) shows how the two disagree GROWS with
maturity, which panel (a) (a single tau) cannot show; that is the interpretive
content that justifies keeping it.

Reads data/ivbs_arrays.npz and data/ivbs_metrics.json; writes fig8_bsbench.{pdf,png}.
No TensorFlow import.
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ivbs_core as C          # noqa: E402
import pubstyle as PS          # noqa: E402

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "presentation",
                      "figures", "forward_density")
DATA = os.path.join(HERE, "data")

PANEL_A_TAU = 0.373


def main():
    PS.use()
    arr = np.load(DATA + "/ivbs_arrays.npz")
    metrics = json.load(open(DATA + "/ivbs_metrics.json"))
    taus_all = [float(t) for t in arr["taus"]]
    S0, r = float(arr["S0"]), float(arr["r"])
    K = arr["K"]
    f_all = arr["f"]
    cols = PS.tau_colors(len(taus_all))

    bs_rows = {row["tau"]: row for row in metrics["bs_benchmark_params"]}

    ia = taus_all.index(PANEL_A_TAU)
    T = taus_all[ia]
    F = S0 * np.exp(r * T)
    sigma_atm = bs_rows[T]["sigma_atm"]
    f = f_all[ia]
    f_bs = C.lognormal_pdf(K, F, sigma_atm, T)

    x = np.log(K / F)
    g_mkt = f * K
    g_bs = f_bs * K

    # decide whether panel (b) adds interpretation: does the mkt/BS gap in
    # Q(S<0.8F) vary materially (>20% relative) across tau?
    mq = {}
    import csv
    with open(DATA + "/moments_quantiles_tails.csv") as fh:
        for r_ in csv.DictReader(fh):
            mq.setdefault(float(r_["tau"]), {})[r_["side"]] = r_
    ratios = [float(mq[t]["market"]["ratio_Q0p8"]) for t in taus_all]
    include_b = (max(ratios) / max(min(ratios), 1e-9)) > 1.2  # ratio varies with tau

    ncols = 2 if include_b else 1
    fig = plt.figure(figsize=(PS.SLIDE_W, 2.35 if include_b else 2.35))
    gs = fig.add_gridspec(1, ncols, width_ratios=[1.35, 1.0] if include_b else [1.0])

    # Panel (a) x-range restricted to the RELIABLE SUPPORT (trained band intersected
    # with a margin beyond the quoted range, same convention as the analysis script)
    # rather than an arbitrary +-0.9 window -- outside it neither density is being
    # evaluated on ground the model was fit on.
    x_lo, x_hi = np.log(3600.0 / F), np.log(10000.0 / F)

    ax = fig.add_subplot(gs[0, 0])
    win = (x >= x_lo) & (x <= x_hi)
    ax.plot(x[win], g_bs[win], "--", color=PS.GREY, lw=1.3, zorder=3,
            label="Black-Scholes (ATM-fwd vol)")
    ax.plot(x[win], g_mkt[win], "-", color=cols[ia], lw=1.6, zorder=4,
            label="recovered density")
    ax.axvline(0.0, color=PS.GREY, lw=0.5, ls=(0, (1, 1.6)))
    ax.set_xlim(x_lo, x_hi)
    # headroom above the peak so the legend box (upper right) sits in clear white
    # space rather than clipping the curve tip, which both peaks (mkt and BS) sit
    # close to at x~0.
    ax.set_ylim(0.0, 1.32 * max(g_bs[win].max(), g_mkt[win].max()))
    ax.set_xlabel(r"$x=\log(S_T/F_T)$")
    ax.set_ylabel(r"$g(x)=f(K)\,K$")
    ax.set_title(rf"$\tau={T:.3f}$", fontsize=7.4)
    ax.legend(fontsize=5.8, loc="upper right", framealpha=0.9, handlelength=1.6)
    PS.panel_tag(ax, "(a)")

    if include_b:
        axb = fig.add_subplot(gs[0, 1])
        q_mkt = [float(mq[t]["market"]["Q_below_0p8F"]) for t in taus_all]
        q_bs = [float(mq[t]["bs"]["Q_below_0p8F"]) for t in taus_all]
        # "resolved" (review item 2d) = inside the reliable support AND the
        # reconstruction's own IV error near 0.8F is within tolerance -- NOT just
        # "reliable" (support-only). tau=0.123's ratio of 20x is NOT resolved: 0.8F
        # sits at x~-0.22, in the poorly-fit deep-ITM downside wing there (see
        # nearest_quote_iv_err_0p8 in moments_quantiles_tails.csv).
        resolved_mkt = [mq[t]["market"]["resolved_0p8"] == "True" for t in taus_all]
        axb.plot(taus_all, q_bs, "--o", color=PS.GREY, lw=1.2, ms=3.2, zorder=3,
                label="Black-Scholes (ATM-fwd vol)")
        axb.plot(taus_all, q_mkt, "-", color=PS.REF, lw=1.4, zorder=4,
                label="recovered density")
        for j, ok_ in enumerate(resolved_mkt):
            if ok_:
                axb.plot(taus_all[j], q_mkt[j], "o", color=PS.REF, ms=4.2, zorder=5)
            else:
                # open marker: not well resolved -- fit quality poor near 0.8F here
                axb.plot(taus_all[j], q_mkt[j], "o", mfc="none", mec=PS.ACCENT,
                        mew=1.1, ms=5.6, zorder=6)
        axb.set_xlabel(r"maturity $\tau$ (years)")
        axb.set_ylabel(r"$Q(S_T<0.8F_T)$")
        axb.legend(fontsize=5.8, loc="upper left", framealpha=0.9)
        PS.panel_tag(axb, "(b)")

    PS.finish(fig, left=0.10, right=0.985, top=0.88, bottom=0.16,
             wspace=0.32 if include_b else 0.0)
    PS.check_fit(fig, "fig8_bsbench")
    PS.save(fig, OUTDIR, "fig8_bsbench")
    print(f"panel (b) included: {include_b}  (Q(S<0.8F) ratio range "
          f"{min(ratios):.2f}-{max(ratios):.2f} across tau; "
          f"resolved flags: {resolved_mkt if include_b else 'n/a'})")


if __name__ == "__main__":
    main()
