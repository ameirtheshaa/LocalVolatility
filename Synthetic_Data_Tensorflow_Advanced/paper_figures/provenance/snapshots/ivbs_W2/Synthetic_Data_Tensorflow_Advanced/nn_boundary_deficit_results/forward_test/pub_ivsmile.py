#!/usr/bin/env python3
r"""Figure 7 (deck numbering): the recovered density, turned back into calls and
inverted to implied vol, against the market smile it was extracted from.

Three compact panels (tau = 0.123, 0.373, 0.871 -- short, middle, long of the five
quoted maturities), x-axis x = log(K/F_T). Market IV as open circles; the
density-reconstructed IV (RAW truncated integral -- never the tail-corrected or
renormalised diagnostics) as a solid curve on a dense strike grid, with small filled
markers at the actual quotes. Metrics live in the caption (pub_captions.py), not on
the canvas.

Reads data/ivbs_arrays.npz and data/ivbs_metrics.json; writes fig7_ivsmile.{pdf,png}.
This script has no TensorFlow import -- it only reads the compute cache.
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

PANEL_TAUS = (0.123, 0.373, 0.871)
N_DENSE = 121


def main():
    PS.use()
    arr = np.load(DATA + "/ivbs_arrays.npz")
    metrics = json.load(open(DATA + "/ivbs_metrics.json"))
    taus_all = [float(t) for t in arr["taus"]]
    S0, r = float(arr["S0"]), float(arr["r"])
    K = arr["K"]
    f_all = arr["f"]

    panels = [taus_all.index(t) for t in PANEL_TAUS]
    cols = PS.tau_colors(len(taus_all))

    fig, axes = plt.subplots(1, 3, figsize=(PS.SLIDE_W, 2.05), sharey=False)

    for ax, i in zip(axes, panels):
        T = taus_all[i]
        F = S0 * np.exp(r * T)
        f = f_all[i]
        col = cols[i]

        Kq = np.array(arr[f"quotes_K_{i}"], dtype=float)
        Pq = np.array(arr[f"quotes_P_{i}"], dtype=float)
        iv_mkt = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(Pq, Kq)])

        Kd = np.linspace(Kq.min(), Kq.max(), N_DENSE)
        C_fd = C.reconstruct_calls(K, f, T, r, Kd)
        iv_d = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(C_fd, Kd)])
        C_fq = C.reconstruct_calls(K, f, T, r, Kq)
        iv_q = np.array([C.implied_vol(p, S0, k, T, r) for p, k in zip(C_fq, Kq)])

        x_mkt = np.log(Kq / F)
        x_d = np.log(Kd / F)
        okd = np.isfinite(iv_d)
        okm = np.isfinite(iv_mkt)
        okq = np.isfinite(iv_q)

        ax.plot(x_d[okd], 100 * iv_d[okd], "-", color=col, lw=1.4, zorder=3,
                label="density-reconstructed")
        ax.plot(x_mkt[okm], 100 * iv_mkt[okm], "o", mfc="none", mec=PS.REF,
                mew=0.7, ms=3.4, zorder=4, label="market quote")
        ax.plot(x_mkt[okq], 100 * iv_q[okq], ".", color=col, ms=3.0, zorder=5,
                mec="none")
        # quotes with NO defined reconstructed IV (C_f at/below discounted intrinsic
        # -- see excluded_quotes.csv): marked unobtrusively as a small tick at the
        # bottom axis, rather than silently dropped from the panel.
        undef_mask = okm & ~okq
        if undef_mask.any():
            ylo = ax.get_ylim()[0]
            ax.plot(x_mkt[undef_mask], np.full(undef_mask.sum(), ylo),
                    "|", color=PS.ACCENT, ms=5, mew=0.8, zorder=6, clip_on=False)
        ax.axvline(0.0, color=PS.GREY, lw=0.5, ls=(0, (1, 1.6)))
        ax.set_title(rf"$\tau={T:.3f}$", fontsize=7.4, pad=3)
        ax.set_xlabel(r"$x=\log(K/F_T)$", fontsize=6.6, labelpad=1.5)
        if ax is axes[0]:
            ax.set_ylabel("implied vol (%)", fontsize=6.6)
            ax.legend(fontsize=5.6, loc="upper right", framealpha=0.9,
                      handlelength=1.4, borderpad=0.3)
        PS.panel_tag(ax, f"({'abc'[panels.index(i)]})")

    PS.finish(fig, left=0.085, right=0.985, top=0.90, bottom=0.20, wspace=0.28)
    PS.check_fit(fig, "fig7_ivsmile")
    PS.save(fig, OUTDIR, "fig7_ivsmile")


if __name__ == "__main__":
    main()
