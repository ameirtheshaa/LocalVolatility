"""Stage 1 for Main Figure 6 (key ``option_vs_dax``, F6_option_vs_dax): the realised DAX path against the option-implied
density of 7 August 2001 at the longest maturity (tau = 0.871), both in DISCOUNTED index points.

Input (read-only; its path and sha256 go into meta["sources"]): data/realised.npz, the committed bundle of the realised
figure: realised_closes / realised_dates (316 closes, 7 Aug 2001 .. 1 Nov 2002), the strike grid K (5961 strikes,
100 .. 15000, step 2.5), raw_f (the five UNCLIPPED neural-network densities, rows in the order of `taus`) and taus.  The
row used is the one whose tau equals 0.871 (np.isclose).  No TensorFlow, no model evaluation: everything here is
post-processing of arrays.

Method (decided by the user, not changed here; also written to meta["conventions"]):
  * model rate r = 0.04 (manifest.R);
  * realised: the close S_i with index i (i = 0 is 7 Aug 2001) is discounted to 7 Aug 2001 as y_i = S_i exp(-r i/252),
    the trading-day index over 252 being the package's convention;
  * implied: f = max(raw_f, 0), renormalised on K with the trapezoid rule so that its integral is 1; in discounted units
    the density is g(y) = f(K) exp(r tau) at y = K exp(-r tau), evaluated on the strike grid, so that its trapezoid
    integral on y is the same 1;
  * quantile skewness (q95 + q05 - 2 q50)/(q95 - q05) of the discounted values: realised closes np.quantile(method=
    "linear"), implied density the cumulative trapezoid of g inverted with np.interp (the statistic of Figures 4 and 5);
  * the quoted strike range at tau = 0.871 is manifest.QUOTED_RANGE (3600 .. 9000) multiplied by exp(-r tau);
  * plot window X_LO .. X_HI (discounted index points): constants below, documented in meta["window"].

Outputs (see data_io): paper_figures/data/option_vs_dax.npz (y_real, y_grid, g_dens, real_dates, x_lo, x_hi, tau, rate)
and data/option_vs_dax.json.  Run with ``python -m paper_figures.extract.option_vs_dax`` from
Synthetic_Data_Tensorflow_Advanced.
"""
import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid

if __package__:
    from .. import data_io as D
    from .. import manifest as M
else:                                    # run as a script: put the folder holding the package on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import manifest as M

KEY = "option_vs_dax"
SOURCE_KEY = "realised"                  # data/realised.npz: the only input (committed; its sha256 is recorded)
_TRAPZ = getattr(np, "trapezoid", None) or np.trapz

RATE = M.R                               # 0.04, the calibrated model's rate (asserted in build)
TAU = M.tau_key(0.871)                   # the longest maturity: the row of raw_f whose tau equals it
TRADING_DAYS = 252.0                     # the package's convention: trading-day index over 252
N_REALISED = 316
X_LO, X_HI = 2000.0, 8500.0              # plot window of Main Figure 6, in discounted index points
P_TAIL = (0.05, 0.50, 0.95)
TOL_NORM = 1e-12                         # the trapezoid integrals of f (on K) and g (on y) must be 1 to this

CONVENTIONS = (
    "All levels are index points DISCOUNTED to the quote date, 7 Aug 2001, at the model rate r = 0.04. "
    "Realised: the close S_i with trading-day index i (i = 0 is 7 Aug 2001) is y_i = S_i exp(-r i/252), the "
    "package's trading-day index over 252 convention. "
    "Implied (tau = 0.871, the row of the unclipped neural-network density raw_f): f = max(raw_f, 0) is "
    "renormalised on the strike grid K with the trapezoid rule so that the integral of f dK is 1; the density in "
    "discounted units is g(y) = f(K) exp(r tau) at y = K exp(-r tau), evaluated on the strike grid, so that the "
    "trapezoid integral of g dy is the same 1. "
    "Quantile skewness is (q95 + q05 - 2 q50)/(q95 - q05) of the discounted values; realised quantiles are "
    "np.quantile(method='linear'), implied quantiles invert the cumulative trapezoid of g with np.interp. "
    "The quoted strike range at tau = 0.871 is manifest.QUOTED_RANGE multiplied by exp(-r tau); the implied masses "
    "below and above it are trapezoid sums of g on the grid nodes K <= 3600 and K >= 9000 (both are grid nodes), "
    "so that the mass below, the mass inside and the mass above add up to 1. "
    "The absolute clipped mass is the trapezoid integral on K of max(-raw_f, 0)."
)


def _rel(path):
    """`path` relative to the worktree root, with forward slashes (no machine-specific prefix)."""
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def _need(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ------------------------------------------------------------- numerical helpers ----
def cdf_on_grid(x, w):
    """Cumulative trapezoid of w on x, starting at 0 and divided by its last value."""
    c = np.concatenate([[0.0], cumulative_trapezoid(w, x)])
    return c / c[-1]


def quantiles_on_grid(x, w, ps):
    """Quantiles of the density w(x) at probabilities `ps` (np.interp inversion of the grid CDF)."""
    c = cdf_on_grid(x, w)
    return [float(np.interp(p, c, x)) for p in ps]


def quantile_skew(q):
    """(q_hi + q_lo - 2 q_mid)/(q_hi - q_lo) for q = (q_lo, q_mid, q_hi)."""
    return float((q[2] + q[0] - 2.0 * q[1]) / (q[2] - q[0]))


# ------------------------------------------------------------------------ extract ----
def build(data_dir=None):
    """Compute everything; return ``(arrays, meta)`` ready for data_io.save_data (no disk writes).

    `data_dir` (default manifest.DATA_DIR) is where data/realised.npz is read from.
    """
    npz_path = D.data_paths(SOURCE_KEY, data_dir)[0]
    with np.load(npz_path, allow_pickle=False) as npz:
        closes = np.asarray(npz["realised_closes"], float)
        dates = np.asarray(npz["realised_dates"])
        K = np.asarray(npz["K"], float)
        taus = np.asarray(npz["taus"], float)
        raw_f = np.asarray(npz["raw_f"], float)

    # ---- input checks
    _need(RATE == 0.04, f"the model rate is {RATE}, expected 0.04")
    n = closes.size
    _need(closes.ndim == 1 and n == N_REALISED and dates.shape == (n,), f"realised window: {n} closes, expected {N_REALISED}")
    _need(dates.dtype.kind == "U" and list(dates) == sorted(set(dates)), "realised_dates are not strictly increasing ISO dates")
    _need(K.ndim == 1 and K.size == 5961 and np.all(np.diff(K) > 0.0), "strike grid is not the 5961-point increasing grid")
    dK = float(np.diff(K)[0])
    _need(np.allclose(np.diff(K), dK, rtol=0, atol=1e-9), "strike grid is not uniform")
    _need(raw_f.shape == (taus.size, K.size), f"raw_f has shape {raw_f.shape}, expected {(taus.size, K.size)}")
    hit = np.flatnonzero(np.isclose(taus, TAU))
    _need(hit.size == 1, f"{hit.size} rows of raw_f have tau equal to {TAU}")
    j = int(hit[0])
    _need(abs(taus[j] - TAU) <= 1e-12, f"row {j} has tau {taus[j]!r}, expected {TAU}")
    K_lo, K_hi = M.QUOTED_RANGE[TAU]                    # the quoted strikes of this maturity (manifest), undiscounted
    _need(K_lo in K and K_hi in K, "the quoted range ends are not nodes of the strike grid")

    # ================================================================ realised ==
    i_day = np.arange(n)
    y_real = closes * np.exp(-RATE * i_day / TRADING_DAYS)
    q_real = np.quantile(y_real, P_TAIL, method="linear")

    # ================================================================= implied ==
    f_clip = np.maximum(raw_f[j], 0.0)
    m_clip = float(_TRAPZ(f_clip, K))
    f = f_clip / m_clip                                 # clipped and renormalised: trapezoid integral on K is 1
    y_grid = K * np.exp(-RATE * TAU)
    g_dens = f * np.exp(RATE * TAU)
    integral_f = float(_TRAPZ(f, K))
    integral_g = float(_TRAPZ(g_dens, y_grid))
    _need(abs(integral_f - 1.0) <= TOL_NORM, f"integral of f on K is {integral_f!r}")
    _need(abs(integral_g - 1.0) <= TOL_NORM, f"integral of g on y is {integral_g!r}")
    _need(bool(np.all(g_dens >= 0.0)), "g has a negative value")
    q_impl = quantiles_on_grid(y_grid, g_dens, P_TAIL)

    # ---- the discounted quoted range, the implied mass below / inside / above it, the realised share below it
    disc = float(np.exp(-RATE * TAU))
    quoted_lo, quoted_hi = K_lo * disc, K_hi * disc
    below, above = K <= K_lo, K >= K_hi
    inside = (K >= K_lo) & (K <= K_hi)
    mass_below = float(_TRAPZ(g_dens[below], y_grid[below]))
    mass_above = float(_TRAPZ(g_dens[above], y_grid[above]))
    mass_inside = float(_TRAPZ(g_dens[inside], y_grid[inside]))
    split_sum = mass_below + mass_inside + mass_above
    _need(abs(split_sum - 1.0) <= TOL_NORM, f"mass below + inside + above is {split_sum!r}, not 1")
    n_below = int(np.count_nonzero(y_real < quoted_lo))

    # ---- absolute clipped mass of the raw density at this maturity
    clip_mass = float(_TRAPZ(np.maximum(-raw_f[j], 0.0), K))
    _need(clip_mass > 0.0, "no negative mass in the raw density: nothing was clipped")

    derived = dict(
        n=int(n), first_date=str(dates[0]), last_date=str(dates[-1]),
        tau=TAU, rate=RATE, rate_pct=100.0 * RATE, discount_factor_tau=disc,
        median_real=float(q_real[1]), median_impl=q_impl[1],
        q05_real=float(q_real[0]), q95_real=float(q_real[2]), q05_impl=q_impl[0], q95_impl=q_impl[2],
        qskew_real=quantile_skew(q_real), qskew_impl=quantile_skew(q_impl),
        quoted_K_lo=float(K_lo), quoted_K_hi=float(K_hi), quoted_lo=quoted_lo, quoted_hi=quoted_hi,
        mass_below_quotes=mass_below, mass_inside_quotes=mass_inside, mass_above_quotes=mass_above,
        mass_below_quotes_pct=100.0 * mass_below, mass_above_quotes_pct=100.0 * mass_above,
        n_real_below_quotes=n_below, share_real_below_quotes=n_below / n,
        share_real_below_quotes_pct=100.0 * n_below / n,
        clip_mass=clip_mass,
        y_real_min=float(y_real.min()), y_real_max=float(y_real.max()),
    )
    definitions = dict(
        y_real="S_i exp(-r i/252), i = 0 the first close (7 Aug 2001), r = 0.04",
        g_dens="max(raw_f, 0) renormalised to trapezoid integral 1 on K, times exp(r tau), at y_grid = K exp(-r tau)",
        qskew="(q95 + q05 - 2 q50)/(q95 - q05) of the discounted values; _real: np.quantile(method='linear'), "
              "_impl: np.interp inversion of the cumulative trapezoid of g_dens on y_grid",
        quoted_lo="manifest.QUOTED_RANGE[0.871][0] * exp(-r tau); quoted_hi: the same for the upper end",
        mass_below_quotes="trapezoid integral of g_dens on y_grid on the nodes K <= quoted_K_lo; mass_above_quotes: "
                          "the nodes K >= quoted_K_hi; both as fractions, the *_pct keys in percent",
        share_real_below_quotes="number of discounted realised closes below quoted_lo, divided by n",
        clip_mass="trapezoid integral on K of max(-raw_f, 0) for this maturity, in absolute value",
    )
    window = dict(
        x_lo=X_LO, x_hi=X_HI, unit="discounted index points",
        note="plot window of Main Figure 6, constants of extract/option_vs_dax.py; stored as the npz scalars "
             "x_lo and x_hi",
    )
    checks = dict(
        integral_f_minus_one=integral_f - 1.0, integral_g_minus_one=integral_g - 1.0,
        mass_split_sum_minus_one=split_sum - 1.0, tol=TOL_NORM,
        tau_row=j, tau_row_minus_requested=float(taus[j] - TAU), raw_f_integral=float(_TRAPZ(raw_f[j], K)),
        clipped_total_mass_before_renormalisation=m_clip, quoted_range_ends_are_grid_nodes=True,
    )
    meta = dict(
        key=KEY,
        sources={"realised_npz": {"path": _rel(npz_path), "sha256": D.sha256(npz_path)}},
        conventions=CONVENTIONS, window=window, definitions=definitions,
        grid=dict(n_K=int(K.size), K_lo=float(K[0]), K_hi=float(K[-1]), dK=dK, n_real=int(n),
                  trading_days=TRADING_DAYS, tail_probs=list(P_TAIL)),
        derived=derived, checks=checks,
    )
    arrays = dict(y_real=y_real, y_grid=y_grid, g_dens=g_dens, real_dates=dates,
                  x_lo=X_LO, x_hi=X_HI, tau=TAU, rate=RATE)
    return arrays, meta


def main(data_dir=None):
    arrays, meta = build(data_dir)
    npz_path, json_path = D.save_data(KEY, arrays, meta, data_dir=data_dir)
    d = meta["derived"]
    print(f"wrote {npz_path}\nwrote {json_path}")
    print(f"n = {d['n']} closes, {d['first_date']} .. {d['last_date']}; r = {d['rate']:g}, tau = {d['tau']:g}")
    print(f"discounted medians (index points): realised {d['median_real']:.3f}, implied {d['median_impl']:.3f}")
    print(f"quantile skewness 5/50/95: realised {d['qskew_real']:+.4f}, implied {d['qskew_impl']:+.4f}")
    print(f"discounted quoted strikes at tau = {d['tau']:g}: {d['quoted_lo']:.3f} .. {d['quoted_hi']:.3f} "
          f"(undiscounted {d['quoted_K_lo']:g} .. {d['quoted_K_hi']:g})")
    print(f"implied mass below / above the discounted quoted range: {d['mass_below_quotes_pct']:.4f}% / "
          f"{d['mass_above_quotes_pct']:.4f}%")
    print(f"realised closes below the lowest discounted quoted strike: {d['n_real_below_quotes']} of {d['n']} "
          f"= {d['share_real_below_quotes_pct']:.3f}%")
    print(f"absolute clipped mass {d['clip_mass']:.4e}; discounted realised min / max "
          f"{d['y_real_min']:.3f} / {d['y_real_max']:.3f}")
    return npz_path, json_path


if __name__ == "__main__":
    main()
