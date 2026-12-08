#!/usr/bin/env python3
r"""Render fig_selfconsistency (paper figure) and figS_selfconsistency_all (supplement).

Plot-only and deterministic: reads selfconsistency_data.json / selfconsistency_curves.csv
written by pub_selfconsistency_compute.py, touches no model, draws no random numbers, and
writes PDFs with a fixed (empty) creation date so reruns are byte-identical.

  fig_selfconsistency        (a) price-curvature density vs local-vol-SDE terminal density at
                                 the representative maturity, MC +/-2 sd band
                             (b) D_KS(tau) at every maturity against the measured MC noise floor
  figS_selfconsistency_all   all five maturities: densities (top), route A - route B with the
                             MC +/-2 sd band (bottom)
  fig_selfconsistency_numbers.tex   caption macros, so no number is typed by hand

The implied-vol row and the per-panel diagnostics of the internal dashboard
(fig_nn_d2_vs_reprice.py -> nn_d2_vs_reprice_7aug.png) are deliberately not reproduced.
"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import pubstyle as PS

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "presentation",
                      "figures", "forward_density")
DATA_JSON = os.path.join(HERE, "selfconsistency_data.json")
DATA_CSV = os.path.join(HERE, "selfconsistency_curves.csv")
TAU_REP_INDEX = 2            # must match pub_selfconsistency_compute.TAU_REP_INDEX
FIG_W = 7.0                  # journal double-column text width (in)
SC = 1e4                     # densities are ~1e-4 per index point

LINE_A = dict(color=PS.tau_colors(5)[1], lw=1.25, ls=(0, (4.0, 2.0)), zorder=4)
LINE_B = dict(color=PS.REF, lw=1.25, zorder=3)
BAND_B = dict(color="#C9C9C9", lw=0, zorder=2)
OUTSIDE = dict(color="#F2F2F2", lw=0, zorder=0)


def style():
    PS.use()
    plt.rcParams.update({"font.size": 8.0, "axes.labelsize": 8.0, "xtick.labelsize": 7.2,
                         "ytick.labelsize": 7.2, "legend.fontsize": 7.2, "axes.grid": False,
                         "legend.frameon": False})


def save(fig, stem):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(OUTDIR, f"{stem}.{ext}")
        md = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(p, dpi=400, metadata=md)
        print(f"  -> {p}  ({os.path.getsize(p) / 1024:.0f} KB)")
    plt.close(fig)


def load():
    st = json.load(open(DATA_JSON))
    raw = np.genfromtxt(DATA_CSV, delimiter=",", names=True)
    taus = st["provenance"]["taus"]
    cur = [raw[np.isclose(raw["tau"], T)] for T in taus]
    assert all(c.size == st["provenance"]["K_grid"]["n"] for c in cur)
    return st, taus, cur


def xwindow(c, lo_q=1e-3, hi_q=1 - 1e-3, pad=0.04):
    """Strike window holding the central 99.8% of route A, padded slightly."""
    lo = float(np.interp(lo_q, c["FA"], c["K"]))
    hi = float(np.interp(hi_q, c["FA"], c["K"]))
    w = hi - lo
    return lo - pad * w, hi + pad * w


def shade_outside_train(ax, k_train, xlim):
    lo, hi = k_train
    if xlim[0] < lo:
        ax.axvspan(xlim[0], lo, **OUTSIDE)
    if xlim[1] > hi:
        ax.axvspan(hi, xlim[1], **OUTSIDE)


def density_panel(ax, c, k_train, xlim):
    shade_outside_train(ax, k_train, xlim)
    K = c["K"]
    ax.fill_between(K, SC * (c["gB"] - 2 * c["gB_sd"]), SC * (c["gB"] + 2 * c["gB_sd"]),
                    **BAND_B)
    ax.plot(K, SC * c["gB"], **LINE_B)
    ax.plot(K, SC * c["gA"], **LINE_A)
    ax.set_xlim(*xlim)
    ax.set_ylim(bottom=0)


def main():
    style()
    st, taus, cur = load()
    rows = st["rows"]
    k_train = st["provenance"]["K_train"]
    i_rep = TAU_REP_INDEX
    T_rep = taus[i_rep]
    ks = np.array([r["ks"] for r in rows])
    fl_med = np.array([r["floor_median"] for r in rows])
    fl_q95 = np.array([r["floor_q95"] for r in rows])
    ks_mean = np.array([r["ks_seed_mean"] for r in rows])
    ks_sd = np.array([r["ks_seed_sd"] for r in rows])

    # ============================================================ paper figure ===
    fig = plt.figure(figsize=(FIG_W, 2.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    c = cur[i_rep]
    xlim = xwindow(c)
    density_panel(ax, c, k_train, xlim)
    PS.thousands(ax)
    ax.set_xlabel(r"strike $K$")
    ax.set_ylabel(r"density $f(K,\tau)$  [$10^{-4}$]")
    ax.text(0.03, 0.95, rf"$\tau = {T_rep:.3f}$", transform=ax.transAxes, va="top", ha="left")
    hl = [plt.Line2D([], [], **{k: v for k, v in LINE_A.items() if k != "zorder"}),
          plt.Line2D([], [], **{k: v for k, v in LINE_B.items() if k != "zorder"}),
          plt.Rectangle((0, 0), 1, 1, fc=BAND_B["color"], ec="none")]
    ax.legend(hl, ["Price curvature", "Local-vol SDE", r"MC $\pm 2$ s.d."],
              loc="upper right", handlelength=2.2)
    PS.panel_tag(ax, "(a)", dx=-0.13, dy=1.02)

    bx = fig.add_subplot(gs[0, 1])
    bx.fill_between(taus, 1e3 * fl_med, 1e3 * fl_q95, color="#DADADA", lw=0, zorder=1,
                    label=r"MC noise, 50th$-$95th pct.")
    # points: D_KS at the production size M, mean over the independent runs, +/-1 sd bars
    bx.plot(taus, 1e3 * ks_mean, color=PS.REF, lw=0.8, zorder=3)
    bx.errorbar(taus, 1e3 * ks_mean, yerr=1e3 * ks_sd, ls="none", marker="o", ms=4.2,
                mfc=PS.REF, mec=PS.REF, ecolor=PS.REF, elinewidth=0.8, capsize=1.8,
                zorder=4, label=r"$D_{\mathrm{KS}}$ (mean $\pm$ s.d.)")
    bx.plot([T_rep], [1e3 * ks_mean[i_rep]], ls="none", marker="o", ms=7.4, mfc="none",
            mec=LINE_A["color"], mew=1.0, zorder=5)
    bx.set_xlabel(r"maturity $\tau$ (years)")
    bx.set_ylabel(r"$D_{\mathrm{KS}}$  [$10^{-3}$]")
    top = 1e3 * max((ks_mean + ks_sd).max(), fl_q95.max())
    bx.set_ylim(0, 0.5 * np.ceil(2.0 * 1.12 * top))
    bx.set_xlim(0, 1.05 * max(taus))
    bx.grid(axis="y", color="#E3E3E3", lw=0.5)
    bx.legend(loc="lower right", handlelength=1.6)
    PS.panel_tag(bx, "(b)", dx=-0.17, dy=1.02)

    PS.finish(fig, left=0.075, right=0.985, top=0.93, bottom=0.175, wspace=0.30)
    PS.check_fit(fig, "fig_selfconsistency")
    save(fig, "fig_selfconsistency")

    # ======================================================= supplementary figure ===
    fig, axes = plt.subplots(2, 5, figsize=(FIG_W, 3.3), sharex="col",
                             gridspec_kw=dict(height_ratios=[1.25, 1.0], hspace=0.10,
                                              wspace=0.22))
    for i, (T, c) in enumerate(zip(taus, cur)):
        xl = xwindow(c)
        a = axes[0, i]
        density_panel(a, c, k_train, xl)
        a.set_title(rf"$\tau = {T:.3f}$", fontsize=7.6, pad=3)
        r = axes[1, i]
        shade_outside_train(r, k_train, xl)
        r.fill_between(c["K"], -2 * SC * c["gB_sd"], 2 * SC * c["gB_sd"], **BAND_B)
        r.axhline(0, color=PS.GREY, lw=0.5, zorder=2)
        r.plot(c["K"], SC * (c["gA"] - c["gB"]), color=PS.REF, lw=0.8, zorder=3)
        r.set_xlim(*xl)
        r.set_xlabel(r"$K$")
        r.xaxis.set_major_locator(plt.MaxNLocator(3))
        PS.thousands(r)
        for q in (a, r):
            q.tick_params(labelsize=6.4)
    axes[0, 0].set_ylabel(r"$f(K,\tau)$  [$10^{-4}$]")
    axes[1, 0].set_ylabel("curvature $-$ SDE\n" r"[$10^{-4}$]")
    hl = [plt.Line2D([], [], **{k: v for k, v in LINE_A.items() if k != "zorder"}),
          plt.Line2D([], [], **{k: v for k, v in LINE_B.items() if k != "zorder"}),
          plt.Rectangle((0, 0), 1, 1, fc=BAND_B["color"], ec="none")]
    fig.legend(hl, ["Price curvature", "Local-vol SDE", r"MC $\pm 2$ s.d."],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    PS.finish(fig, left=0.085, right=0.99, top=0.86, bottom=0.12, wspace=0.22, hspace=0.10)
    PS.check_fit(fig, "figS_selfconsistency_all")
    save(fig, "figS_selfconsistency_all")

    write_numbers(st, taus)


def write_numbers(st, taus):
    """LaTeX macros for the caption / text, all derived from the JSON."""
    rows, dtc, prov = st["rows"], st["dt_check"], st["provenance"]
    i_max = int(np.argmax([r["ks"] for r in rows]))
    L = ["% generated by pub_selfconsistency.py -- do not edit"]

    def cmd(name, val):
        L.append(rf"\newcommand{{\{name}}}{{{val}}}")

    cmd("SCtauRep", f"{taus[TAU_REP_INDEX]:.3f}")
    cmd("SCksMax", f"{rows[i_max]['ks']:.4f}")
    cmd("SCksMaxTau", f"{taus[i_max]:.3f}")
    j_max = int(np.argmax([r["ks_seed_mean"] for r in rows]))
    cmd("SCksMeanMax", f"{rows[j_max]['ks_seed_mean']:.4f}")
    cmd("SCksMeanMaxTau", f"{taus[j_max]:.3f}")
    cmd("SCksPooledMax", f"{max(r['ks_pooled'] for r in rows):.4f}")
    cmd("SCksMin", f"{min(r['ks'] for r in rows):.4f}")
    cmd("SCfloorLo", f"{min(r['floor_median'] for r in rows):.4f}")
    cmd("SCfloorHi", f"{max(r['floor_q95'] for r in rows):.4f}")
    cmd("SCmassMin", f"{min(r['mass']['mass'] for r in rows):.4f}")
    cmd("SCnegMassMax", f"{max(r['mass']['neg_mass'] for r in rows):.1e}")
    cmd("SCpaths", f"{prov['M']:,}")
    cmd("SCseeds", f"{len(prov['seeds'])}")
    cmd("SCdt", f"{prov['dt']:g}")
    cmd("SCdtKS", f"{dtc['ks_dt_mean']:.4f}")
    cmd("SCdtHalfKS", f"{dtc['ks_dt2_mean']:.4f}")
    cmd("SCdtGap", f"{dtc['pooled_dt_vs_dt2']:.4f}")
    cmd("SCbandwidth", f"{rows[TAU_REP_INDEX]['h']:.0f}")
    cmd("SCKtrainLo", f"{prov['K_train'][0]:,.0f}")
    cmd("SCKtrainHi", f"{prov['K_train'][1]:,.0f}")
    p = os.path.join(OUTDIR, "fig_selfconsistency_numbers.tex")
    with open(p, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"  -> {p}")


if __name__ == "__main__":
    main()
