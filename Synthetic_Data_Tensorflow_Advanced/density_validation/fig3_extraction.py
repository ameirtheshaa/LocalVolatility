#!/usr/bin/env python3
r"""Figure 3 (journal): central-difference step-size sweep, autodiff (B) vs FD-on-NN (C).

Single-column panel. Log-log error (pooled mean line + per-tau min-max band) against
step h, with faint +-2 reference slopes anchored to the data, fitted slopes on the two
asymptotic branches (float32 round-off at small h, O(h^2) truncation at large h), and
the chosen h* marked.

Also computes (stored in fig3_stats.json but NOT plotted): retained mass of f_NN per
maturity, negativity fractions in/out of the trained domain, and the min f_NN in each
region.
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FORWARD_TEST = os.path.join(
    os.path.dirname(HERE), "nn_boundary_deficit_results", "forward_test")
sys.path.insert(0, FORWARD_TEST)
sys.path.insert(0, HERE)

import journal_style as JS   # noqa: E402
import derivs as DV          # noqa: E402
import d2surface as D2       # noqa: E402
import forward_test as FT    # noqa: E402

OUTDIR = os.path.join(os.path.dirname(HERE), "presentation", "figures",
                      "forward_density", "pub3")
STATS_JSON = os.path.join(OUTDIR, "fig3_stats.json")
DATA_NPZ = os.path.join(OUTDIR, "fig3_data.npz")

K_TRAIN_LO, K_TRAIN_HI = 3600.0, 10000.0


def compute():
    phi, eta, S0, Tmax, taus = D2.load()
    K = D2.grid()

    meta = json.load(open(os.path.join(FT.MODELS, FT.DAYS[D2.DAY]["model"], "metadata.json")))
    K_min, K_max = float(meta["config"]["K_min"]), float(meta["config"]["K_max"])

    hs, per_tau, overall = D2.h_sweep(phi, S0, Tmax, taus, K=K)
    ov_mean = np.array([o[0] for o in overall], dtype=float)
    ov_max = np.array([o[1] for o in overall], dtype=float)
    per_tau_arr = np.array([per_tau[T] for T in taus], dtype=float)  # (n_tau, n_h)

    h_star = float(hs[int(np.argmin(ov_mean))])
    slope_round = float(D2.fit_slope(hs, ov_mean, 0.1, 1.0))
    slope_trunc = float(D2.fit_slope(hs, ov_mean, 200.0, hs[-1]))

    stats = dict(S0=float(S0), r=float(FT.R), Tmax=float(Tmax),
                 taus=[float(t) for t in taus],
                 K_train_lo=K_min, K_train_hi=K_max,
                 K_lo=float(D2.K_LO), K_hi=float(D2.K_HI),
                 hs=[float(h) for h in hs],
                 overall_mean=[float(v) for v in ov_mean],
                 overall_max=[float(v) for v in ov_max],
                 h_star=h_star, slope_round=slope_round, slope_trunc=slope_trunc,
                 best_err=float(ov_mean.min()))

    # -------------------- extra diagnostics (not plotted) --------------------
    in_dom = DV.in_domain_mask(K, K_min, K_max)
    extrap = ~in_dom
    rows = []
    for T in taus:
        f = D2.density(phi, S0, Tmax, T, K, clip=False)
        mass_full = DV.retained_mass(f, K, np.ones_like(in_dom))
        n_neg_in, n_in = DV.neg_count(f, in_dom)
        n_neg_ex, n_ex = DV.neg_count(f, extrap)
        rows.append(dict(
            tau=float(T),
            retained_mass_unclipped=mass_full,
            neg_frac_in_domain=float(n_neg_in / n_in) if n_in else None,
            neg_frac_extrapolated=float(n_neg_ex / n_ex) if n_ex else None,
            min_f_in_domain=float(f[in_dom].min()),
            min_f_extrapolated=float(f[extrap].min()) if n_ex else None,
        ))
    stats["per_maturity_diagnostics"] = rows
    stats["worst_retained_mass"] = float(min(r["retained_mass_unclipped"] for r in rows))

    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(stats, open(STATS_JSON, "w"), indent=2)
    np.savez(DATA_NPZ, hs=np.array(hs, float), overall_mean=ov_mean, overall_max=ov_max,
             per_tau=per_tau_arr, taus=np.array(taus, float))
    print(f"wrote {STATS_JSON}")
    print(f"wrote {DATA_NPZ}")
    return stats


def plot(stats):
    JS.use()
    d = np.load(DATA_NPZ)
    hs = d["hs"]
    ov_mean = d["overall_mean"]
    per_tau = d["per_tau"]  # (n_tau, n_h)
    band_lo = per_tau.min(axis=0)
    band_hi = per_tau.max(axis=0)

    h_star = stats["h_star"]
    slope_round = stats["slope_round"]
    slope_trunc = stats["slope_trunc"]

    fig, ax = plt.subplots(figsize=(JS.SINGLE_COL_WIDTH, 2.6))

    ax.fill_between(hs, band_lo, band_hi, color=JS.NN_COLOR, alpha=0.15, lw=0,
                    label="per-$\\tau$ range")
    ax.plot(hs, ov_mean, color=JS.NN_COLOR, marker="o", ms=3.0, lw=1.1,
            label="mean over $\\tau$")

    # Reference slopes h^-2 / h^+2, anchored to the data at one point on each branch, then
    # offset vertically by a constant factor (parallel on log-log axes) so the dashed line is
    # visually distinguishable from the data it is checking rather than sitting exactly on top
    # of it. The two segments are one conceptual reference (+-2 power law), so they share a
    # single legend entry rather than two near-duplicate "slope -2"/"slope +2" labels.
    i_lo = int(np.argmin(np.abs(hs - 0.2)))
    h_ref = np.array([hs[0], 1.0])
    y_ref = 1.8 * ov_mean[i_lo] * (h_ref / hs[i_lo]) ** -2
    ax.plot(h_ref, y_ref, color="grey", ls="--", lw=0.9, alpha=0.8, zorder=1,
            label=r"$\propto h^{\pm 2}$")

    i_hi = int(np.argmin(np.abs(hs - 400.0)))
    h_ref2 = np.array([200.0, hs[-1]])
    y_ref2 = 0.5 * ov_mean[i_hi] * (h_ref2 / hs[i_hi]) ** 2
    ax.plot(h_ref2, y_ref2, color="grey", ls="--", lw=0.9, alpha=0.8, zorder=1)

    ax.axvline(h_star, color=JS.RAW_FD_COLOR, lw=0.9, ls=":", zorder=2)
    ax.annotate(rf"$h^*={h_star:g}$", xy=(h_star, ov_mean.min()),
                xytext=(h_star * 1.35, ov_mean.min() * 1.9),
                fontsize=7.0, color=JS.RAW_FD_COLOR, ha="left", va="center")

    # Fitted-slope annotations carry the actual numbers (mathtext renders the "-"/"+" as a
    # proper minus/plus sign, not a bare hyphen) -- these replace the old per-branch reference
    # labels, which would otherwise just repeat the same "-2"/"+2" the legend now states once.
    ax.annotate(rf"fitted ${slope_round:.2f}$", xy=(hs[1], ov_mean[1]),
                xytext=(hs[1] * 1.3, ov_mean[1] * 1.6),
                fontsize=7.0, color=JS.NN_COLOR, ha="left", va="center")
    ax.annotate(rf"fitted ${slope_trunc:+.2f}$", xy=(hs[-2], ov_mean[-2]),
                xytext=(hs[-2] * 0.3, ov_mean[-2] * 8.0),
                fontsize=7.0, color=JS.NN_COLOR, ha="left", va="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"step $h$")
    ax.set_ylabel(r"relative error $|f_C - f_B| \,/\, \max f_B$")
    ax.legend(loc="upper center", fontsize=6.5)

    fig.tight_layout()
    JS.save(fig, "fig3_extraction", OUTDIR)


def main():
    stats = compute()
    plot(stats)


if __name__ == "__main__":
    main()
