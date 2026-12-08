#!/usr/bin/env python3
r"""Figure 2 (journal): DAX 7-Aug-2001 calls and their implied density, NN vs raw quotes.

Three estimators, kept strictly apart (see derivs.py's module docstring):
    (A) raw-quote FD   -- Breeden-Litzenberger applied directly to the quoted call prices
    (B) NN + autodiff  -- e^{rT} d^2 C_NN/dK^2 via nested tf.GradientTape (d2surface.d2_autodiff)

Panel (a): observed quotes + the fitted C_NN(K) over the trained strike range.
Panel (b): f_NN(K) (solid in-domain, dashed/faded extrapolated, shaded extrapolation
           band) against the raw-quote-FD density estimate (unconnected markers).

Caches numeric results to fig2_stats.json / fig2_data.npz so re-running is fast and
auditable; every number here is reproducible from those two files alone.
"""
import hashlib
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
STATS_JSON = os.path.join(OUTDIR, "fig2_stats.json")
DATA_NPZ = os.path.join(OUTDIR, "fig2_data.npz")

_trapz = getattr(np, "trapezoid", None) or np.trapz

DAY = D2.DAY  # "7aug"
EPS_ROUND = 5e-4  # half the 0.001 rounding unit the quoted prices carry (see price_decimal_digits)


def _arrhash(a):
    """Short sha256 of an array's bytes, for auditing that we differenced the ACTUAL quotes."""
    return hashlib.sha256(np.ascontiguousarray(a, dtype=float).tobytes()).hexdigest()[:16]


def _price_decimal_digits():
    """Max number of decimal digits in the raw quoted-price CSV column, read as strings so
    trailing zeros dropped by float parsing don't hide the true rounding unit."""
    import pandas as pd
    path = os.path.join(FT.DATA, FT.DAYS[DAY]["csv"])
    df = pd.read_csv(path, dtype=str)
    df.columns = [str(c).replace(chr(10), " ").strip() for c in df.columns]
    pc = [c for c in df.columns if "price" in c.lower()][0]
    tc = [c for c in df.columns if "type" in c.lower()][0]
    vals = df.loc[df[tc].astype(float) == 1, pc].dropna()
    digits = [len(v.split(".")[1]) if "." in v else 0 for v in vals]
    return int(max(digits))


def _longest_true_run(mask):
    """Longest run of consecutive True values in a 1-D boolean array."""
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best)


def compute(phi=None, S0=None, Tmax=None, taus=None):
    if phi is None:
        phi, eta, S0, Tmax, taus = D2.load()
    quotes = FT.load_quotes(DAY)

    meta = json.load(open(os.path.join(FT.MODELS, FT.DAYS[DAY]["model"], "metadata.json")))
    K_min, K_max = float(meta["config"]["K_min"]), float(meta["config"]["K_max"])
    assert 3000.0 < K_min < 4200.0 and 9000.0 < K_max < 11000.0, (
        f"trained range {K_min}..{K_max} outside the expected ballpark ~3600..10000")
    assert float(meta["config"]["S0"]) == float(FT.DAYS[DAY]["S0"]) == float(S0), (
        f"S0 mismatch: metadata {meta['config']['S0']}, forward_test {FT.DAYS[DAY]['S0']}")
    assert float(meta["config"]["r"]) == FT.R, (
        f"r mismatch: metadata {meta['config']['r']}, forward_test {FT.R}")

    price_decimal_digits = _price_decimal_digits()

    K_grid = D2.grid()
    stats = dict(day=DAY, S0=float(S0), r=float(FT.R), Tmax=float(Tmax),
                 K_train_lo=K_min, K_train_hi=K_max,
                 K_lo=float(D2.K_LO), K_hi=float(D2.K_HI), n_K=int(D2.N_K),
                 taus=[float(t) for t in taus], n_quotes_total=int(len(quotes)),
                 price_decimal_digits=price_decimal_digits, eps_round=EPS_ROUND)
    arr = dict(K_grid=K_grid, taus=np.array(taus, dtype=float))

    per_mat = []
    n_neg_total, n_interior_total = 0, 0
    n_beyond_neg_total = n_beyond_pos_total = n_indistinct_total = 0
    neg_mass_sum, absmass_sum = 0.0, 0.0
    for i, T in enumerate(taus):
        sq = quotes[np.isclose(quotes["T"], T)].sort_values("K").reset_index(drop=True)
        Kq = sq["K"].to_numpy(dtype=float)
        Cq = sq["P"].to_numpy(dtype=float)
        quote_hash = _arrhash(Cq)

        # (A) raw-quote FD: nonuniform 3-point second difference on the ACTUAL quote array,
        # discounted by e^{rT}. Interior points only -- the stencil has no endpoints anyway.
        Kq_int, d2q = DV.second_diff_nonuniform(Kq, Cq)
        fA = DV.density_from_d2(d2q, FT.R, T)
        n_neg = int(np.sum(fA < 0))
        n_interior = int(fA.size)
        n_neg_total += n_neg
        n_interior_total += n_interior

        # Rounding-noise floor: a raw-FD value with |f_A| below this bound is indistinguishable
        # from zero given the quoted prices' finite precision -- its SIGN carries no information.
        # rounding_bound() is on the undiscounted D^2; multiply by e^{rT} for density units,
        # consistent with density_from_d2's own e^{rT} factor.
        bound = DV.rounding_bound(Kq, EPS_ROUND) * np.exp(FT.R * T)
        indistinct = np.abs(fA) <= bound
        beyond_neg = fA < -bound
        beyond_pos = fA > bound
        n_indistinct = int(np.sum(indistinct))
        n_beyond_neg = int(np.sum(beyond_neg))
        n_beyond_pos = int(np.sum(beyond_pos))
        n_indistinct_total += n_indistinct
        n_beyond_neg_total += n_beyond_neg
        n_beyond_pos_total += n_beyond_pos
        max_run_zero = _longest_true_run(indistinct)

        neg_mass_raw_fd = DV.neg_mass(fA, Kq_int, np.ones_like(fA, dtype=bool))
        absmass_raw_fd = float(_trapz(np.abs(fA), Kq_int))
        neg_mass_raw_fd_frac = (neg_mass_raw_fd / absmass_raw_fd) if absmass_raw_fd > 0 else None
        neg_mass_sum += neg_mass_raw_fd
        absmass_sum += absmass_raw_fd

        # (B) NN + autodiff, priced at the quote strikes -- calibration sanity check.
        C_nn_at_quotes = D2.call_nn(phi, S0, Tmax, T, Kq)
        price_rmse = float(np.sqrt(np.mean((C_nn_at_quotes - Cq) ** 2)))

        # (B) at the interior quote strikes -- for the L1 distance and spike ratio below.
        fB_at_quotes = D2.density(phi, S0, Tmax, T, Kq_int, clip=False)

        # (B) on the dense comparison grid -- the density curve for panel (b).
        fB_grid = D2.density(phi, S0, Tmax, T, K_grid, clip=False)

        in_dom = DV.in_domain_mask(K_grid, K_min, K_max)
        extrap = ~in_dom
        n_neg_in, n_in = DV.neg_count(fB_grid, in_dom)
        n_neg_ex, n_ex = DV.neg_count(fB_grid, extrap)
        mass_full = DV.retained_mass(fB_grid, K_grid, np.ones_like(in_dom))
        mass_trained = DV.retained_mass(fB_grid, K_grid, in_dom)

        # spike_ratio: how many multiples of the NN peak (within the trained K-domain) the
        # raw-FD "kink" spikes reach -- both sides of the ratio restricted to K_train.
        in_train_q = DV.in_domain_mask(Kq_int, K_min, K_max)
        spike_ratio = (float(fA[in_train_q].max() / fB_grid[in_dom].max())
                       if in_train_q.any() else None)

        # L1 DISTANCE between (A) and (B) at the interior quote strikes -- "distance", not
        # "error": f_B is the NN's own density, not a ground truth, so this is not a residual
        # against truth. derivs.rel_L1(f_hat, f_true, K, mask) normalises by \int f_true dK;
        # here f_true = f_B, i.e. the NN curve is only the yardstick, not truth.
        l1_dist = DV.rel_L1(fA, fB_at_quotes, Kq_int, np.ones_like(fA, dtype=bool))

        per_mat.append(dict(
            tau=float(T), n_quotes=int(Kq.size), n_interior=n_interior,
            quote_price_hash=quote_hash,
            raw_fd_n_neg=n_neg, raw_fd_neg_frac=float(n_neg / n_interior),
            raw_fd_n_neg_raw=n_neg,
            raw_fd_n_neg_beyond_rounding=n_beyond_neg,
            raw_fd_n_indistinct_from_zero=n_indistinct,
            raw_fd_n_pos_beyond_rounding=n_beyond_pos,
            max_run_zero=max_run_zero,
            neg_mass_raw_fd=neg_mass_raw_fd,
            neg_mass_raw_fd_frac=neg_mass_raw_fd_frac,
            spike_ratio=spike_ratio,
            L1_dist_A_B=l1_dist,
            nn_price_rmse=price_rmse,
            nn_neg_in_domain=dict(n_neg=n_neg_in, n_pts=n_in,
                                  frac=float(n_neg_in / n_in) if n_in else None),
            nn_neg_extrapolated=dict(n_neg=n_neg_ex, n_pts=n_ex,
                                     frac=float(n_neg_ex / n_ex) if n_ex else None),
            retained_mass_full=mass_full, retained_mass_trained=mass_trained))

        arr[f"Kq_{i}"] = Kq
        arr[f"Cq_{i}"] = Cq
        arr[f"Kq_int_{i}"] = Kq_int
        arr[f"fA_{i}"] = fA
        arr[f"bound_{i}"] = bound
        arr[f"C_nn_at_quotes_{i}"] = C_nn_at_quotes
        arr[f"fB_grid_{i}"] = fB_grid

    stats["per_maturity"] = per_mat
    stats["pooled"] = dict(
        raw_fd_n_neg=n_neg_total, raw_fd_n_interior=n_interior_total,
        raw_fd_neg_frac=float(n_neg_total / n_interior_total),
        raw_fd_n_neg_beyond_rounding=n_beyond_neg_total,
        raw_fd_n_indistinct_from_zero=n_indistinct_total,
        raw_fd_n_pos_beyond_rounding=n_beyond_pos_total,
        neg_mass_raw_fd_sum=neg_mass_sum,
        neg_mass_raw_fd_frac_pooled=(neg_mass_sum / absmass_sum) if absmass_sum > 0 else None)

    # pick the maturity closest to tau=0.373 for the plotted panels
    i_plot = int(np.argmin([abs(t - 0.373) for t in taus]))
    n_quotes_per = [r["n_quotes"] for r in per_mat]
    i_densest = int(np.argmax(n_quotes_per))
    stats["plot_tau_index"] = i_plot
    stats["plot_tau"] = float(taus[i_plot])
    stats["densest_ladder_index"] = i_densest
    stats["plot_matches_densest"] = bool(i_plot == i_densest)

    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(stats, open(STATS_JSON, "w"), indent=2)
    np.savez(DATA_NPZ, **arr)
    print(f"wrote {STATS_JSON}")
    print(f"wrote {DATA_NPZ}")
    return stats, arr


def plot(stats, arr, phi, S0, Tmax):
    JS.use()
    i = stats["plot_tau_index"]
    T = stats["plot_tau"]
    K_min, K_max = stats["K_train_lo"], stats["K_train_hi"]
    K_grid = arr["K_grid"]
    Kq, Cq = arr[f"Kq_{i}"], arr[f"Cq_{i}"]
    Kq_int, fA = arr[f"Kq_int_{i}"], arr[f"fA_{i}"]
    bound = arr[f"bound_{i}"]
    fB_grid = arr[f"fB_grid_{i}"]
    indistinct = np.abs(fA) <= bound

    sc = 1e4  # density scale, matches deck convention

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(JS.DOUBLE_COL_WIDTH, 2.6))

    # ---------------- panel (a): quotes + C_NN over the trained range --------
    in_train = (K_grid >= K_min) & (K_grid <= K_max)
    Kg_t = K_grid[in_train]
    C_nn_curve = D2.call_nn(phi, S0, Tmax, T, Kg_t)
    axa.plot(Kq, Cq, ls="none", marker="o", ms=2.6, mew=0, color=JS.TRUTH_COLOR,
             label="quotes", zorder=3)
    axa.plot(Kg_t, C_nn_curve, color=JS.NN_COLOR, lw=1.3, label=r"$C_{\rm NN}(K)$", zorder=2)
    axa.set_xlabel(r"Strike $K$")
    axa.set_ylabel(r"Call price $C(K)$")
    axa.legend(loc="upper right")
    JS.panel_label(axa, "(a)")

    # ---------------- panel (b): density, NN in/out of domain + raw FD -------
    extrap_lo = K_grid < K_min
    extrap_hi = K_grid > K_max
    in_dom = (~extrap_lo) & (~extrap_hi)

    axb.axhline(0.0, color="grey", lw=0.5, zorder=1)
    axb.axvspan(K_grid.min(), K_min, color=JS.EXTRAP_BAND_COLOR, zorder=0)
    axb.axvspan(K_max, K_grid.max(), color=JS.EXTRAP_BAND_COLOR, zorder=0)

    axb.plot(K_grid[in_dom], sc * fB_grid[in_dom], color=JS.NN_COLOR, lw=1.3,
             label=r"$f_{\rm NN}(K)$", zorder=3)
    axb.plot(K_grid[extrap_lo], sc * fB_grid[extrap_lo], color=JS.NN_COLOR, lw=1.0,
             ls="--", alpha=0.55, zorder=2)
    axb.plot(K_grid[extrap_hi], sc * fB_grid[extrap_hi], color=JS.NN_COLOR, lw=1.0,
             ls="--", alpha=0.55, zorder=2)
    # Beyond the quote-rounding bound: filled markers -- these carry real signal.
    beyond = ~indistinct
    axb.plot(Kq_int[beyond], sc * fA[beyond], ls="none", marker="D", ms=3.0, mew=0.3,
             mfc=JS.RAW_FD_COLOR, mec=JS.RAW_FD_COLOR, alpha=0.85,
             label="raw-quote FD", zorder=4)
    # Indistinguishable from zero given quote rounding: hollow markers -- sign is meaningless
    # noise here, so these are drawn to read as "consistent with zero", not as negative signal.
    axb.plot(Kq_int[indistinct], sc * fA[indistinct], ls="none", marker="D", ms=3.0, mew=0.5,
             mfc="none", mec=JS.RAW_FD_COLOR, alpha=0.85,
             label=r"raw-quote FD, $|f|\leq$ rounding", zorder=4)

    xlo, xhi = Kq.min() - 0.04 * (Kq.max() - Kq.min()), Kq.max() + 0.04 * (Kq.max() - Kq.min())
    axb.set_xlim(xlo, xhi)
    mask_x = (K_grid >= xlo) & (K_grid <= xhi)
    ylo = sc * min(fA.min(), fB_grid[mask_x].min()) * 1.15
    yhi = sc * max(fA.max(), fB_grid[mask_x].max()) * 1.15
    axb.set_ylim(ylo, yhi)
    axb.set_xlabel(r"Strike $K$")
    axb.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    axb.legend(loc="upper right")
    JS.panel_label(axb, "(b)")

    fig.tight_layout()
    JS.save(fig, "fig2_dax", OUTDIR)


def main():
    phi, eta, S0, Tmax, taus = D2.load()
    stats, arr = compute(phi, S0, Tmax, taus)
    plot(stats, arr, phi, S0, Tmax)


if __name__ == "__main__":
    main()
