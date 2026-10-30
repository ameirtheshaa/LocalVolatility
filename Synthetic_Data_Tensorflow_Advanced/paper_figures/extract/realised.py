"""Stage 1 for Main Figure 5 (key ``realised``, F5_realised): the realised DAX path against the five
option-implied densities of 7 August 2001.  An explicitly QUALITATIVE comparison.

What the figure may claim (binding for the caption): both the realised occupation distribution and
the implied densities are negatively skewed, and that sign is all they share.  The realised curve
is the physical measure P, ONE path (lag-1 autocorrelation 0.993), a multi-time occupation
distribution of index levels; each implied curve is a risk-neutral (Q) single-maturity terminal
density.  Standardisation removes location and scale.  This is neither a forecast validation nor a
goodness-of-fit test.

Inputs (read-only; their sha256 values go into meta["sources"]):
  * the merged W3 bundle  pubfig_realised_data.npz / pubfig_realised_stats.json  (and the W3
    compute / render scripts and notes, read for definitions only), read from the byte-identical
    snapshot provenance/snapshots/realised_W3/ (manifest.FT_W3), so nothing outside paper_figures/
    is needed;
  * the frozen W2 snapshot behind Figure 4: moments_quantiles_tails.csv and ivbs_arrays.npz.
No TensorFlow, no model evaluation: everything here is post-processing of arrays.

Outputs (see data_io): paper_figures/data/realised.npz and realised.json, the committed full 316-close
window (the reference of Figure S1, also read for the implied curves of Figure 5); and
data/realised_aligned.npz and realised_aligned.json, the closes up to the longest expiry (n = 221), the
window of MAIN Figure 5 (build_aligned).  Run with ``python -m paper_figures.extract.realised`` from
Synthetic_Data_Tensorflow_Advanced; one run writes both pairs.

Definitions (also written to meta["definitions"]):
  * quantile skewness  (q95 + q05 - 2 q50) / (q95 - q05), the Figure 4 statistic (column
    ``bowley_skew`` of the W2 csv); invariant under affine maps, so identical in K and in z;
  * implied, "clipped": quantiles of the PLOTTED density g(z), by the cumulative trapezoid of g
    over z and np.interp inversion;  implied, "raw": the same on raw_f over K after dividing raw_f
    by its own trapezoid mass (W2's convention).  clipping effect = clipped - raw;
  * realised: np.quantile(z_his, p, method="linear") over the 316 standardised discounted levels.

Corrections to the W3 notes found while building this (checked numerically below):
  * the stretch drawn dotted is outside each maturity's QUOTED strike range
    (manifest.QUOTED_RANGE), not outside the global trained box [3600, 10000];
  * that stretch is not near-zero density (tau = 0.871 at K = 3600: g = 0.072);
  * g is the CLIPPED, renormalised density sigma * max(raw_f, 0) / m_clip, not raw f;
  * the cached "-0.04" truncated skew at tau = 0.871 is truncated to the trained range
    [3600, 10000]; truncated to its quoted range [3600, 9000] it is -0.084;
  * the negative raw-density excursions at K in [137.5, 932.5] hold for tau = 0.123 only (other
    maturities reach K = 1995; at tau = 0.871 they reach z = -3.96, just inside the plot window).
"""
import csv
import datetime
import json
import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import gaussian_kde

if __package__:
    from .. import data_io as D
    from .. import manifest as M
else:                                    # run as a script: put the folder holding the package on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import manifest as M

KEY = "realised"
_TRAPZ = getattr(np, "trapezoid", None) or np.trapz

Z_GRID = (-4.2, 4.2, 841)                # the plotted window, step 0.01
P_TAIL = (0.05, 0.50, 0.95)
P_QUART = (0.25, 0.50, 0.75)
TRADING_DAYS = 252.0
N_REALISED = 316
Z_LOW = -1.0                             # "more than one s.d. below the mean" (full-window standardisation)
MOMENT_DEPENDENCE_THRESHOLD = 0.1        # |full - quoted| at or above this: the moment skew depends on the extrapolation

# ------------------------------------------------------------------ input files ----
_W2_FT = os.path.join(M.SNAP_W2, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                      "forward_test")
SOURCE_FILES = {
    "w3_data_npz": os.path.join(M.FT_W3, "pubfig_realised_data.npz"),
    "w3_stats_json": os.path.join(M.FT_W3, "pubfig_realised_stats.json"),
    "w3_compute_py": os.path.join(M.FT_W3, "pubfig_realised_compute.py"),    # how mu, sigma, g were built
    "w3_render_py": os.path.join(M.FT_W3, "pubfig_realised_render.py"),      # the KDE construction
    "w3_notes_md": os.path.join(M.FT_W3, "PUBFIG_REALISED.md"),              # read for definitions only
    "w2_moments_csv": os.path.join(_W2_FT, "data", "moments_quantiles_tails.csv"),
    "w2_ivbs_arrays_npz": os.path.join(_W2_FT, "data", "ivbs_arrays.npz"),
    "w2_ivbs_core_py": os.path.join(_W2_FT, "ivbs_core.py"),                 # definition of bowley_skew
}


def _rel(path):
    """`path` relative to the worktree root, with forward slashes (no machine-specific prefix)."""
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def sources_block():
    """{name: {"path": worktree-relative path, "sha256": hex}} for every input file."""
    return {name: {"path": _rel(p), "sha256": D.sha256(p)} for name, p in sorted(SOURCE_FILES.items())}


# ------------------------------------------------------------- numerical helpers ----
def cdf_on_grid(x, w):
    """Cumulative trapezoid of w over x, starting at 0 and divided by its last value."""
    c = np.concatenate([[0.0], cumulative_trapezoid(w, x)])
    return c / c[-1]


def quantiles_on_grid(x, w, ps):
    """Quantiles of the density w(x) at probabilities `ps` (np.interp inversion of the grid CDF)."""
    c = cdf_on_grid(x, w)
    return [float(np.interp(p, c, x)) for p in ps]


def quantile_skew(q):
    """(q_hi + q_lo - 2 q_mid) / (q_hi - q_lo) for q = (q_lo, q_mid, q_hi)."""
    return float((q[2] + q[0] - 2.0 * q[1]) / (q[2] - q[0]))


def moments_on_grid(x, w):
    """(mean, sd, third standardised moment) of the density w(x) by trapezoid quadrature."""
    wn = w / _TRAPZ(w, x)
    m = float(_TRAPZ(x * wn, x))
    sd = float(np.sqrt(_TRAPZ((x - m) ** 2 * wn, x)))
    return m, sd, float(_TRAPZ(((x - m) / sd) ** 3 * wn, x))


def sample_skew(x):
    """Third standardised moment of a sample (population normalisation, as scipy.stats.skew)."""
    d = np.asarray(x, float) - np.mean(x)
    return float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5)


def standardise(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=1)


def kde_fixed(x, grid, h):
    """Gaussian KDE with kernel s.d. `h` (absolute, in the units of `x`), data pre-shrunk by
    (1 + h^2)^(-1/2) so that the drawn curve has unit variance to within about 0.3%.

    Construction identical to kde_fixed in pubfig_realised_render.py (scipy gaussian_kde; with
    h = the Scott factor the kernel is the Scott-bandwidth one).
    """
    xs = np.asarray(x, float) / np.sqrt(1.0 + h ** 2)
    k = gaussian_kde(xs)
    k.set_bandwidth(bw_method=h / xs.std(ddof=1))
    return k(grid)


def window_stats(z):
    """5/50/95 quantile skewness, 25/50/75 quartile skewness, lag-1 autocorrelation and the AR(1)
    effective sample size of the standardised series `z` (np.quantile, method="linear")."""
    z = np.asarray(z, float)
    q = np.quantile(z, P_TAIL, method="linear")
    qq = np.quantile(z, P_QUART, method="linear")
    rho = float(np.corrcoef(z[:-1], z[1:])[0, 1])
    return dict(q05=float(q[0]), q50=float(q[1]), q95=float(q[2]), qskew=quantile_skew(q),
                q25=float(qq[0]), q75=float(qq[2]), bowley_quartile=quantile_skew(qq),
                lag1_autocorr=rho, n_eff_ar1=float(z.size * (1.0 - rho) / (1.0 + rho)))


def third_friday(year, month):
    """The third Friday of the given month, as a date."""
    d = datetime.date(year, month, 1)
    return d + datetime.timedelta(days=(4 - d.weekday()) % 7 + 14)


def max_drawdown(c):
    """(fall as a fraction of the running peak, peak index, trough index) of the largest decline of `c`."""
    c = np.asarray(c, float)
    dd = (np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)
    i_tr = int(np.argmax(dd))
    return float(dd[i_tr]), int(np.argmax(c[:i_tr + 1])), i_tr


def _need(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ------------------------------------------------------------------------ extract ----
def _read_w2_market_rows():
    """{tau: row} of the 'market' rows of the W2 moments csv (the Figure 4 densities)."""
    rows = {}
    with open(SOURCE_FILES["w2_moments_csv"], newline="") as fh:
        for r in csv.DictReader(fh):
            if r["side"] == "market":
                rows[M.tau_key(float(r["tau"]))] = r
    _need(set(rows) == set(M.TAUS), f"W2 csv 'market' rows {sorted(rows)} != manifest maturities")
    return rows


def build():
    """Compute everything; return ``(arrays, meta)`` ready for data_io.save_data (no disk writes)."""
    sources = sources_block()
    with np.load(SOURCE_FILES["w3_data_npz"], allow_pickle=False) as npz:
        w3 = {k: npz[k] for k in npz.files}
    with open(SOURCE_FILES["w3_stats_json"], "r", encoding="utf-8") as fh:
        st = json.load(fh)
    with np.load(SOURCE_FILES["w2_ivbs_arrays_npz"], allow_pickle=False) as npz:
        w2 = {k: npz[k] for k in ("K", "f", "conv_K_2", "conv_f_2")}
    w2_rows = _read_w2_market_rows()

    taus = list(M.TAUS)
    K, raw, z_w3, g = w3["K"], w3["raw_f"], w3["z"], w3["g"]
    _need(np.allclose(w3["taus"], taus, rtol=0, atol=1e-12), "W3 maturities differ from manifest.TAUS")
    _need(K.ndim == 1 and raw.shape == z_w3.shape == g.shape == (len(taus), K.size), "W3 array shapes")
    _need(np.array_equal(K, w2["conv_K_2"]), "W3 strike grid differs from the W2 5961-point grid")
    w2_raw_diff = float(np.abs(raw - w2["conv_f_2"]).max())
    _need(w2_raw_diff <= 1e-12 * float(np.abs(raw).max()),
          f"W3 raw_f differs from W2 conv_f_2 by {w2_raw_diff:.3e}: not the Figure 4 density")
    dK = float(np.diff(K)[0])
    _need(np.allclose(np.diff(K), dK, rtol=0, atol=1e-9), "strike grid is not uniform")

    # ================================================================ realised (P) ==
    closes = np.asarray(w3["realised_closes"], float)
    dates = [str(s) for s in w3["realised_dates"]]
    n = closes.size
    rate = float(st["realised"]["rate_primary"])
    _need(n == N_REALISED == st["realised"]["n"], f"realised window has {n} closes, expected {N_REALISED}")
    _need(dates[0] == st["realised"]["start"] and dates[-1] == st["realised"]["end"], "realised window dates")
    i_day = np.arange(n)
    z_his = standardise(closes * np.exp(-rate * i_day / TRADING_DAYS))
    z_his_diff = float(np.abs(z_his - w3["z_his"]).max())
    _need(z_his_diff <= 1e-12, f"z_his is not reproduced from the closes (max diff {z_his_diff:.3e})")

    skew_his = sample_skew(z_his)
    skew_his_undisc = sample_skew(standardise(closes))
    skew_his_r04 = sample_skew(standardise(closes * np.exp(-M.R * i_day / TRADING_DAYS)))
    rs = st["realised"]
    for name, mine, theirs in (("skew_primary_discounted", skew_his, rs["skew_primary_discounted"]),
                               ("undiscounted", skew_his_undisc, rs["sensitivity"]["undiscounted"]),
                               ("discounted_r04", skew_his_r04, rs["sensitivity"]["discounted_r04"])):
        _need(abs(mine - theirs) <= 1e-9, f"realised moment skew {name}: {mine} != W3 {theirs}")
    rho = float(np.corrcoef(z_his[:-1], z_his[1:])[0, 1])
    _need(abs(rho - rs["lag1_autocorr"]) <= 1e-12, "lag-1 autocorrelation differs from W3")
    n_eff = float(n * (1.0 - rho) / (1.0 + rho))                # AR(1) approximation

    q_his = np.quantile(z_his, P_TAIL, method="linear")
    q_his_quart = np.quantile(z_his, P_QUART, method="linear")
    i_min = int(np.argmin(closes))

    # KDE of the standardised levels on the fixed plotting grid
    h_scott = float(gaussian_kde(z_his).factor)                 # n^(-1/5) for a 1-D Scott bandwidth
    _need(abs(h_scott - n ** -0.2) <= 1e-12, "Scott factor is not n^(-1/5)")
    zk = np.linspace(*Z_GRID)
    kde = kde_fixed(z_his, zk, h_scott)
    kde_mean, kde_sd, kde_skew = moments_on_grid(zk, kde)
    kde_integral = float(_TRAPZ(kde, zk))
    w3_kde = st["checks"]["check9_kde_robustness"]["scott"]
    _need(abs(h_scott - w3_kde["bandwidth"]) <= 1e-12, "KDE bandwidth differs from W3")
    _need(abs(kde_skew - w3_kde["skew"]) <= 1e-3, f"KDE skew {kde_skew} differs from W3 {w3_kde['skew']}")
    _need(abs(kde_integral - 1.0) <= 1e-6, f"KDE integral over the window is {kde_integral}")
    gauss = np.exp(-0.5 * zk ** 2) / np.sqrt(2.0 * np.pi)

    realised = dict(
        start=dates[0], end=dates[-1], n=n,
        window_years=n / TRADING_DAYS,
        S_first=float(closes[0]), S_last=float(closes[-1]), S_min=float(closes[i_min]), date_min=dates[i_min],
        fall_end_to_start=float(closes[-1] / closes[0] - 1.0),
        fall_end_to_start_pct_abs=float(-100.0 * (closes[-1] / closes[0] - 1.0)),
        fall_trough=float(closes[i_min] / closes[0] - 1.0),
        fall_trough_pct_abs=float(-100.0 * (closes[i_min] / closes[0] - 1.0)),
        discount_rate=rate, discount_rate_pct=100.0 * rate,
        model_rate=M.R, model_rate_pct=100.0 * M.R,
        z_min=float(z_his.min()), z_max=float(z_his.max()),
        q05=float(q_his[0]), q50=float(q_his[1]), q95=float(q_his[2]),
        qskew=quantile_skew(q_his),
        q25=float(q_his_quart[0]), q75=float(q_his_quart[2]),
        bowley_quartile=quantile_skew(q_his_quart),
        skew_moment=skew_his, skew_moment_undiscounted=skew_his_undisc, skew_moment_r04=skew_his_r04,
        lag1_autocorr=rho, n_eff_ar1=n_eff,
        kde=dict(bandwidth=h_scott, pre_shrink=float(1.0 / np.sqrt(1.0 + h_scott ** 2)),
                 grid_lo=Z_GRID[0], grid_hi=Z_GRID[1], n_grid=Z_GRID[2],
                 integral=kde_integral, mean=kde_mean, sd=kde_sd, skew=kde_skew,
                 mode=float(zk[int(np.argmax(kde))]), peak=float(kde.max()),
                 w3_skew=float(w3_kde["skew"])),
    )

    st_r04 = window_stats(standardise(closes * np.exp(-M.R * i_day / TRADING_DAYS)))
    realised.update(qskew_r04=st_r04["qskew"], bowley_quartile_r04=st_r04["bowley_quartile"],
                    lag1_autocorr_r04=st_r04["lag1_autocorr"], n_eff_ar1_r04=st_r04["n_eff_ar1"])

    # ====================== horizon-aligned window: closes dated on or before the longest expiry ==
    tau_long = max(taus)
    d_all = [datetime.date.fromisoformat(s) for s in dates]
    days_exact = tau_long * 365.25
    expiry = d_all[0] + datetime.timedelta(days=round(days_exact))
    friday = third_friday(expiry.year, expiry.month)
    _need(expiry == friday, f"start + round({tau_long} * 365.25) days = {expiry} is not the third Friday of its "
                            f"month ({friday})")
    n_al = sum(d <= expiry for d in d_all)
    _need(all(d <= expiry for d in d_all[:n_al]) and all(d > expiry for d in d_all[n_al:]) and 0 < n_al < n,
          "closes are not in date order around the expiry")
    c_al, i_al = closes[:n_al], np.arange(n_al)
    st_al = window_stats(standardise(c_al * np.exp(-rate * i_al / TRADING_DAYS)))
    st_al_r04 = window_stats(standardise(c_al * np.exp(-M.R * i_al / TRADING_DAYS)))
    dd_frac, i_pk, i_tr = max_drawdown(c_al)
    low = np.flatnonzero(z_his < Z_LOW)                          # full-window standardisation
    _need(low.size > 0, "no standardised close below -1")
    days_past = (d_all[-1] - expiry).days
    months_past = days_past / (365.25 / 12.0)

    # sensitivity: the same windows discounted by calendar days / 365.25 instead of the trading-day index / 252
    t_cal = np.array([(d - d_all[0]).days for d in d_all], float) / 365.25

    def cal_stats(nn, r):
        return window_stats(standardise(closes[:nn] * np.exp(-r * t_cal[:nn])))

    def pick(nn):
        a, b = cal_stats(nn, rate), cal_stats(nn, M.R)
        return dict(qskew=a["qskew"], bowley_quartile=a["bowley_quartile"], lag1_autocorr=a["lag1_autocorr"],
                    qskew_r04=b["qskew"], bowley_quartile_r04=b["bowley_quartile"])

    aligned = dict(
        expiry_date=expiry.isoformat(), expiry_tau=tau_long, expiry_days_from_start=int(round(days_exact)),
        expiry_days_exact=days_exact,
        expiry_third_friday=friday.isoformat(), expiry_is_third_friday=bool(expiry == friday),
        expiry_weekday=expiry.strftime("%A"), expiry_is_trading_day=bool(expiry in d_all),
        start=dates[0], end=dates[n_al - 1], n=int(n_al), window_years=n_al / TRADING_DAYS,
        n_after_expiry=int(n - n_al), days_past_expiry=int(days_past),
        months_past_expiry=round(months_past, 1), months_past_expiry_exact=months_past,
        S_first=float(c_al[0]), S_last=float(c_al[-1]),
        fall_end_to_start_pct_abs=float(-100.0 * (c_al[-1] / c_al[0] - 1.0)),
        fall_peak_to_trough_pct=100.0 * dd_frac, date_peak=dates[i_pk], date_trough=dates[i_tr],
        S_peak=float(c_al[i_pk]), S_trough=float(c_al[i_tr]),
        discount_rate=rate, model_rate=M.R,
        q05=st_al["q05"], q50=st_al["q50"], q95=st_al["q95"], qskew=st_al["qskew"],
        q25=st_al["q25"], q75=st_al["q75"], bowley_quartile=st_al["bowley_quartile"],
        lag1_autocorr=st_al["lag1_autocorr"], n_eff_ar1=st_al["n_eff_ar1"],
        qskew_r04=st_al_r04["qskew"], bowley_quartile_r04=st_al_r04["bowley_quartile"],
        lag1_autocorr_r04=st_al_r04["lag1_autocorr"], n_eff_ar1_r04=st_al_r04["n_eff_ar1"],
        z_low_threshold=Z_LOW, n_zlow_full=int(low.size), n_zlow_after_expiry=int((low >= n_al).sum()),
        all_zlow_after_expiry=bool((low >= n_al).all()),
        sensitivity_calendar_day_discount=dict(
            day_count="calendar days since the first close / 365.25 (every other number in this file "
                      "discounts with the trading-day index / 252)",
            aligned=pick(n_al), full=pick(n)),
    )

    # =============================================================== implied (Q) ==
    z_bounds = np.zeros((len(taus), 2))
    K_bounds = np.zeros((len(taus), 2))
    mus, sigmas = np.zeros(len(taus)), np.zeros(len(taus))
    per_tau = []
    chk = dict(z_recompute=0.0, g_recompute_rel=0.0, g_mean_abs=0.0, g_sd_dev=0.0, integral_g_dev=0.0,
               stats_skew_quadrature=0.0, stats_skew_trunc_trained=0.0, stats_mass_outside_trained=0.0,
               stats_neg_mass=0.0)
    lo_trained, hi_trained = M.TRAINED_RANGE
    for j, tau in enumerate(taus):
        rec = st["per_tau"][j]
        _need(abs(rec["tau"] - tau) <= 1e-12, f"W3 per_tau[{j}] is tau={rec['tau']}, expected {tau}")
        mu, sd = float(rec["mu"]), float(rec["sd"])
        K_lo, K_hi = M.QUOTED_RANGE[tau]                   # the maturity's own quoted strikes, NOT the global box
        z_lo, z_hi = (K_lo - mu) / sd, (K_hi - mu) / sd
        mus[j], sigmas[j] = mu, sd
        K_bounds[j], z_bounds[j] = (K_lo, K_hi), (z_lo, z_hi)
        f, zj, gj = raw[j], z_w3[j], g[j]

        chk["z_recompute"] = max(chk["z_recompute"], float(np.abs((K - mu) / sd - zj).max()))
        # g is the clipped, renormalised density in standardised units (NOT raw f)
        fc = np.maximum(f, 0.0)
        m_clip = float(_TRAPZ(fc, K))
        g_re = sd * (fc / m_clip)
        chk["g_recompute_rel"] = max(chk["g_recompute_rel"], float(np.abs(g_re - gj).max() / gj.max()))
        m_g, sd_g, skew_g = moments_on_grid(zj, gj)
        int_g = float(_TRAPZ(gj, zj))
        chk["g_mean_abs"] = max(chk["g_mean_abs"], abs(m_g))
        chk["g_sd_dev"] = max(chk["g_sd_dev"], abs(sd_g - 1.0))
        chk["integral_g_dev"] = max(chk["integral_g_dev"], abs(int_g - 1.0))

        # ---- negative (clipped) mass and where it sits
        neg_mass = float(_TRAPZ(np.maximum(-f, 0.0), K))
        idx_neg = np.flatnonzero(f < 0.0)
        in_window = (zj >= Z_GRID[0]) & (zj <= Z_GRID[1])
        chk["stats_neg_mass"] = max(chk["stats_neg_mass"], abs(neg_mass - rec["neg_mass"]))

        # ---- quantile skewness: plotted (clipped) density vs raw density
        q_z = quantiles_on_grid(zj, gj, P_TAIL)
        q_zq = quantiles_on_grid(zj, gj, P_QUART)
        w_raw = f / float(_TRAPZ(f, K))
        q_raw = quantiles_on_grid(K, w_raw, P_TAIL)
        q_rawq = quantiles_on_grid(K, w_raw, P_QUART)
        qs_clip, qs_raw = quantile_skew(q_z), quantile_skew(q_raw)
        q05_K = mu + sd * q_z[0]
        q95_K = mu + sd * q_z[2]

        # ---- the same statistic on the W2 primary grid (4x finer) and in W2's csv
        row = w2_rows[tau]
        w2_csv = float(row["bowley_skew"])
        w_p = w2["f"][j] / float(_TRAPZ(w2["f"][j], w2["K"]))
        q_p = quantiles_on_grid(w2["K"], w_p, P_TAIL)
        w2_recomputed = quantile_skew(q_p)
        _need(abs(w2_recomputed - w2_csv) <= 1e-8,
              f"tau={tau}: this extractor's quantile skew on the W2 primary grid {w2_recomputed} != "
              f"W2 csv {w2_csv}: the definitions differ")
        w2_dq = max(abs(q_p[0] - float(row["q05"])), abs(q_p[1] - float(row["q50"])),
                    abs(q_p[2] - float(row["q95"])))
        _need(w2_dq <= 1e-6, f"tau={tau}: W2 quantiles (K units) not reproduced, max diff {w2_dq}")

        # ---- mass outside the maturity's quoted range (and outside the global trained box)
        cdf_g = cdf_on_grid(zj, gj)
        mass_below = float(np.interp(K_lo, K, cdf_g))
        mass_above = float(1.0 - np.interp(K_hi, K, cdf_g))
        mass_out_trained = float(np.interp(lo_trained, K, cdf_g) + 1.0 - np.interp(hi_trained, K, cdf_g))
        chk["stats_mass_outside_trained"] = max(chk["stats_mass_outside_trained"],
                                                abs(mass_out_trained - rec["mass_outside_domain"]))

        # ---- moment skew (supporting table only) and truncations of it
        chk["stats_skew_quadrature"] = max(chk["stats_skew_quadrature"], abs(skew_g - rec["skew_quadrature"]))
        in_trained = (K >= lo_trained) & (K <= hi_trained)
        in_quoted = (K >= K_lo) & (K <= K_hi)
        skew_trunc_trained = moments_on_grid(zj[in_trained], gj[in_trained])[2]
        skew_trunc_quoted = moments_on_grid(zj[in_quoted], gj[in_quoted])[2]
        chk["stats_skew_trunc_trained"] = max(chk["stats_skew_trunc_trained"],
                                              abs(skew_trunc_trained - rec["skew_truncated_domain"]))

        # raw (unclipped, mass-normalised over its own grid) moment skew: W2's `skew` column, grid effect only
        skew_raw_moment = moments_on_grid(K, f)[2]
        w2_skew = float(row["skew"])
        _need(abs(skew_raw_moment - w2_skew) <= 5e-4,
              f"tau={tau}: raw moment skew {skew_raw_moment} differs from the W2 csv {w2_skew}")
        full_minus_quoted = skew_g - skew_trunc_quoted

        sup_lo = max(lo_trained, K_lo - M.SUPPORT_MARGIN)
        sup_hi = min(hi_trained, K_hi + M.SUPPORT_MARGIN)
        per_tau.append(dict(
            tau=tau, mu=mu, sigma=sd, K_lo=K_lo, K_hi=K_hi, z_lo=z_lo, z_hi=z_hi,
            dotted_left_visible=bool(z_lo > Z_GRID[0]), dotted_right_visible=bool(z_hi < Z_GRID[1]),
            g_at_z_lo=float(np.interp(K_lo, K, gj)), g_at_z_hi=float(np.interp(K_hi, K, gj)),
            # quantile skewness, 5/50/95
            qskew_clipped=qs_clip, qskew_raw=qs_raw, clip_effect=qs_clip - qs_raw,
            q05_z=q_z[0], q50_z=q_z[1], q95_z=q_z[2],
            q05_K=q05_K, q50_K=mu + sd * q_z[1], q95_K=q95_K, q05_K_raw=q_raw[0], q95_K_raw=q_raw[2],
            q05_minus_K_lo=q05_K - K_lo, q05_minus_K_lo_in_sigma=(q05_K - K_lo) / sd,
            q05_below_lowest_quote=bool(q05_K < K_lo), q05_supported=bool(sup_lo <= q05_K <= sup_hi),
            q95_minus_K_hi=q95_K - K_hi, q95_above_highest_quote=bool(q95_K > K_hi),
            q95_supported=bool(sup_lo <= q95_K <= sup_hi),
            # quartile (25/50/75) robustness value
            bowley_quartile_clipped=quantile_skew(q_zq), bowley_quartile_raw=quantile_skew(q_rawq),
            # clipped (negative) mass of the raw density
            neg_mass=neg_mass, neg_K_lo=float(K[idx_neg[0]]), neg_K_hi=float(K[idx_neg[-1]]),
            neg_z_lo=float(zj[idx_neg[0]]), neg_z_hi=float(zj[idx_neg[-1]]),
            neg_g_min=float(sd * f.min()), neg_in_window=bool(np.any((f < 0.0) & in_window)),
            integral_g=int_g,
            # mass outside the quoted strike range / the trained box
            mass_below_K_lo=mass_below, mass_above_K_hi=mass_above, mass_outside_quoted=mass_below + mass_above,
            mass_outside_quoted_pct=100.0 * (mass_below + mass_above), mass_outside_trained=mass_out_trained,
            # moment skewness: supporting table only
            skew_moment=skew_g, skew_trunc_trained=skew_trunc_trained, skew_trunc_quoted=skew_trunc_quoted,
            skew_quantile_20k=float(rec["skew_quantile_20k"]),
            skew_moment_raw=skew_raw_moment, skew_moment_raw_w2=w2_skew,
            diff_skew_moment_raw_vs_w2=skew_raw_moment - w2_skew,
            moment_full_minus_quoted=full_minus_quoted,
            moment_skew_extrapolation_dependent=bool(abs(full_minus_quoted) >= MOMENT_DEPENDENCE_THRESHOLD),
            # Figure 4 cross-check (W2 'market' rows)
            w2_qskew=w2_csv, w2_qskew_recomputed=w2_recomputed, w2_quantile_max_abs_diff_K=w2_dq,
            diff_raw_vs_w2=qs_raw - w2_csv,          # grid effect (5961-point vs 23841-point grid)
            diff_clipped_vs_w2=qs_clip - w2_csv,     # grid effect + clipping effect
        ))

    _need(chk["z_recompute"] <= 1e-12, f"z is not (K - mu)/sigma (max diff {chk['z_recompute']:.3e})")
    _need(chk["g_recompute_rel"] <= 1e-12, f"g is not sigma*max(raw_f,0)/m_clip ({chk['g_recompute_rel']:.3e})")
    _need(chk["g_mean_abs"] <= 1e-9 and chk["g_sd_dev"] <= 1e-9, "g is not standardised to mean 0, sd 1")
    _need(chk["integral_g_dev"] <= 1e-9, "g does not integrate to 1")
    _need(chk["stats_skew_quadrature"] <= 1e-9, "moment skew differs from W3 skew_quadrature")
    _need(chk["stats_skew_trunc_trained"] <= 1e-9, "trained-range truncated skew differs from W3")
    _need(chk["stats_mass_outside_trained"] <= 1e-9, "mass outside the trained box differs from W3")
    _need(chk["stats_neg_mass"] <= 1e-9, "clipped mass differs from W3 neg_mass")
    neg_masses = [p["neg_mass"] for p in per_tau]
    _need(max(neg_masses) <= 1e-3, f"clipped mass {max(neg_masses):.3e} exceeds 1e-3")

    # ------------------------------------------------------------- derived block ----
    qs_c = [p["qskew_clipped"] for p in per_tau]
    qs_r = [p["qskew_raw"] for p in per_tau]
    out_q = [p["mass_outside_quoted_pct"] for p in per_tau]
    sk_m = [p["skew_moment"] for p in per_tau]
    j_neg_max = int(np.argmax(neg_masses))
    dep_all = bool(all(p["moment_skew_extrapolation_dependent"] for p in per_tau))
    sk_raw = [p["skew_moment_raw"] for p in per_tau]
    all_implied_negative = bool(max(qs_c) < 0.0 and max(qs_r) < 0.0)
    realised_negative = bool(realised["qskew"] < 0.0)
    _need(all_implied_negative and realised_negative, "a quantile skewness is not negative")
    derived = dict(
        qskew_realised=realised["qskew"],
        qskew_clipped_lo=min(qs_c), qskew_clipped_hi=max(qs_c), qskew_clipped_mean=float(np.mean(qs_c)),
        qskew_raw_lo=min(qs_r), qskew_raw_hi=max(qs_r),
        qskew_ratio_realised_to_implied_mean=realised["qskew"] / float(np.mean(qs_c)),
        bowley_quartile_realised=realised["bowley_quartile"],
        bowley_quartile_clipped_lo=min(p["bowley_quartile_clipped"] for p in per_tau),
        bowley_quartile_clipped_hi=max(p["bowley_quartile_clipped"] for p in per_tau),
        all_implied_qskew_negative=all_implied_negative, realised_qskew_negative=realised_negative,
        clip_effect_abs_max=max(abs(p["clip_effect"]) for p in per_tau),
        neg_mass_max=max(neg_masses), neg_mass_min=min(neg_masses), neg_mass_max_tau=taus[j_neg_max],
        w2_diff_raw_abs_max=max(abs(p["diff_raw_vs_w2"]) for p in per_tau),
        w2_diff_clipped_abs_max=max(abs(p["diff_clipped_vs_w2"]) for p in per_tau),
        mass_outside_quoted_pct_lo=min(out_q), mass_outside_quoted_pct_hi=max(out_q),
        q05_below_lowest_quote_taus=[p["tau"] for p in per_tau if p["q05_below_lowest_quote"]],
        n_q05_below_lowest_quote=sum(p["q05_below_lowest_quote"] for p in per_tau),
        skew_moment_lo=min(sk_m), skew_moment_hi=max(sk_m),
        skew_trunc_trained_longest=per_tau[-1]["skew_trunc_trained"],
        skew_trunc_quoted_longest=per_tau[-1]["skew_trunc_quoted"],
        g_at_z_lo_longest=per_tau[-1]["g_at_z_lo"],
        g_at_z_lo_max=max(p["g_at_z_lo"] for p in per_tau),
        n_taus_with_visible_dotted=sum(p["dotted_left_visible"] or p["dotted_right_visible"] for p in per_tau),
        window_exceeds_longest_maturity=bool(realised["window_years"] > max(taus)),
        moment_skew_extrapolation_dependent_all=dep_all,
        moment_skew_extrapolation_threshold=MOMENT_DEPENDENCE_THRESHOLD,
        moment_skew_full_minus_quoted_abs_min=min(abs(p["moment_full_minus_quoted"]) for p in per_tau),
        skew_moment_raw_lo=min(sk_raw), skew_moment_raw_hi=max(sk_raw),
        skew_moment_raw_positive_taus=[p["tau"] for p in per_tau if p["skew_moment_raw"] > 0.0],
    )

    definitions = dict(
        qskew="(q95 + q05 - 2*q50)/(q95 - q05) from the 5/50/95% quantiles; same statistic as Figure 4 "
              "(W2 column bowley_skew); affine invariant, so identical in K and in z",
        bowley_quartile="same formula with the 25/50/75% quantiles (robustness value)",
        qskew_clipped="quantiles of the plotted density g(z): cumulative trapezoid over z, divided by its last "
                      "value, inverted with np.interp",
        qskew_raw="quantiles of raw_f over K after dividing raw_f by its own trapezoid mass (W2 convention); "
                  "raw_f is the unclipped autodiff density",
        clip_effect="qskew_clipped - qskew_raw",
        qskew_realised="np.quantile(z_his, p, method='linear') over the 316 standardised discounted levels",
        g="g(z) = sigma * max(raw_f, 0) / m_clip with m_clip the trapezoid integral of max(raw_f, 0) over K, "
          "plotted at z = (K - mu)/sigma; mu, sigma = level-space quadrature moments of the clipped "
          "renormalised density (from pubfig_realised_stats.json)",
        z_bounds="z_lo = (K_lo - mu)/sigma, z_hi = (K_hi - mu)/sigma with (K_lo, K_hi) = "
                 "manifest.QUOTED_RANGE[tau]; dotted = outside [z_lo, z_hi]",
        neg_mass="trapezoid integral over K of max(-raw_f, 0)",
        mass_outside_quoted="mass of g below z_lo plus above z_hi",
        skew_moment="third standardised moment of g by trapezoid quadrature (supporting table only)",
        skew_trunc_trained="moment skew of g restricted to K in [3600, 10000], renormalised (= W3 "
                           "skew_truncated_domain)",
        skew_trunc_quoted="moment skew of g restricted to the maturity's quoted strike range, renormalised",
        z_his="standardised discounted level: (x - mean)/sd(ddof=1) of S_i * exp(-0.045 * i/252), i = 0..315",
        kde="scipy gaussian_kde, kernel s.d. h = Scott factor n^(-1/5) = 0.3163 (standardised units), data "
            "pre-shrunk by (1 + h^2)^(-1/2) (construction of kde_fixed in pubfig_realised_render.py)",
        n_eff_ar1="n (1 - rho)/(1 + rho), rho = lag-1 autocorrelation (AR(1) approximation)",
        aligned="closes dated on or before the longest expiry; same procedure as the full window, recomputed on "
                "that prefix: S_i * exp(-0.045 * i/252), i = 0..n-1, standardised with ddof=1, np.quantile "
                "method='linear'; *_r04 = the same with the model's 4%",
        aligned_expiry="expiry_date = first close date + round(0.871 * 365.25) days; it must be the third Friday "
                       "of its month (expiry_third_friday, computed from the calendar) or the extract fails",
        fall_peak_to_trough_pct="largest decline from a running peak within the aligned closes, % of the peak",
        months_past_expiry="(last close - expiry) in days / (365.25/12), rounded to one decimal "
                           "(months_past_expiry_exact is unrounded)",
        n_zlow_full="number of full-window standardised closes (z_his) below -1; n_zlow_after_expiry: how many "
                    "of them are dated after the expiry",
        calendar_day_sensitivity="sensitivity_calendar_day_discount: the same aligned / full statistics when the "
                                 "4.5% (or 4%) discount runs over calendar days/365.25 instead of the trading-day "
                                 "index/252; quantile skewness is affine invariant, so only this day count can "
                                 "move it",
        skew_moment_raw="third standardised moment of the RAW (unclipped) autodiff density, mass-normalised over its "
                        "own grid (W2 column 'skew'); the far-left negative excursion makes it differ from the "
                        "clipped skew_moment, and at tau = 0.123 it is positive",
        moment_skew_extrapolation_dependent_all="true iff |skew_moment (clipped, full support) - skew_trunc_quoted| "
                                                ">= 0.1 at every maturity",
        w2_cross_check="W2 'market' rows of moments_quantiles_tails.csv (same raw NN density, 23841-point grid): "
                       "diff_raw_vs_w2 is the grid effect, diff_clipped_vs_w2 adds the clipping effect",
    )
    notes = dict(
        scope="Qualitative only (shared sign of the asymmetry); not a forecast validation or a goodness-of-fit "
              "test. Realised: physical measure P, one path, multi-time occupation distribution of index "
              "levels. Implied: risk-neutral measure Q, single-maturity terminal densities. Standardisation "
              "removes location and scale.",
        w3_corrections=[
            "dotted = outside each maturity's quoted strike range (manifest.QUOTED_RANGE), not the global box "
            "[3600, 10000] used by pubfig_realised_render.py",
            "the dotted stretch is not near-zero density where it starts (see per_tau[*].g_at_z_lo and "
            "g_at_z_hi); it does decay further out",
            "g is the clipped, renormalised density, not raw f (raw_f is stored separately)",
            "the cached -0.04 truncated skew at tau = 0.871 is truncated to the trained range [3600, 10000]; "
            "truncated to the quoted range it is per_tau[4].skew_trunc_quoted",
            "negative raw-density excursions span K = 137.5..1995 over the maturities (see per_tau[*].neg_K_*), "
            "not only 137.5..932.5",
        ],
    )

    arrays = dict(
        taus=np.asarray(taus), K=K, raw_f=raw, z=z_w3, g=g, mu=mus, sigma=sigmas,
        K_lo=K_bounds[:, 0], K_hi=K_bounds[:, 1], z_lo=z_bounds[:, 0], z_hi=z_bounds[:, 1],
        z_his=z_his, realised_closes=closes, realised_dates=np.array(dates),
        kde_z=zk, kde=kde, gauss_ref=gauss,
    )
    checks = dict(
        z_his_recomputed_max_abs_diff=z_his_diff,
        w2_K_grid_identical=True, w2_raw_f_max_abs_diff=w2_raw_diff,
        w2_qskew_recomputed_max_abs_diff=max(abs(p["w2_qskew_recomputed"] - p["w2_qskew"]) for p in per_tau),
        kde_skew_vs_w3_abs_diff=abs(kde_skew - w3_kde["skew"]),
        z_recomputed_max_abs_diff=chk["z_recompute"], g_recomputed_max_rel_diff=chk["g_recompute_rel"],
        g_mean_abs_max=chk["g_mean_abs"], g_sd_minus_one_abs_max=chk["g_sd_dev"],
        integral_g_minus_one_abs_max=chk["integral_g_dev"],
        stats_skew_quadrature_max_abs_diff=chk["stats_skew_quadrature"],
        stats_skew_trunc_trained_max_abs_diff=chk["stats_skew_trunc_trained"],
        stats_mass_outside_trained_max_abs_diff=chk["stats_mass_outside_trained"],
        stats_neg_mass_max_abs_diff=chk["stats_neg_mass"],
        raw_moment_skew_vs_w2_max_abs_diff=max(abs(p["diff_skew_moment_raw_vs_w2"]) for p in per_tau),
        aligned_closes_are_a_date_ordered_prefix=True,
    )
    meta = dict(
        key=KEY, sources=sources, definitions=definitions, notes=notes,
        grid=dict(n_K=int(K.size), K_lo=float(K[0]), K_hi=float(K[-1]), dK=dK, z_window=list(Z_GRID[:2]),
                  n_z_window=Z_GRID[2], tail_probs=list(P_TAIL), quartile_probs=list(P_QUART),
                  trained_range=list(M.TRAINED_RANGE), support_margin=M.SUPPORT_MARGIN),
        realised=realised, aligned=aligned, per_tau=per_tau, derived=derived, checks=checks,
        moment_skew_extrapolation_dependent_all=dep_all,                 # mirror of derived.*, for convenience
    )
    return arrays, meta


# ================================================================ horizon-aligned window (Main Figure 5) ==
ALIGNED_KEY = "realised_aligned"
N_ALIGNED = 221                          # closes dated on or before the longest expiry (asserted)
RATE_MODEL = M.R                         # 4.0%: the calibrated model's rate, the discount rate of Main Figure 5
TOL_PARITY = 1e-12                       # aligned 4.5% values vs the `aligned` block of realised.json


def lag1_acf_standard(z):
    """The standard sample autocorrelation at lag 1 (Box-Jenkins form):
    sum_{t=1}^{n-1} (z_t - zbar)(z_{t+1} - zbar) / sum_{t=1}^{n} (z_t - zbar)^2, zbar the mean over the WHOLE sample.

    One mean and one sum of squares for the whole sample, unlike np.corrcoef(z[:-1], z[1:]) (window_stats'
    lag1_autocorr), which centres and scales each shifted copy separately.  Unchanged by an affine map of z.
    """
    d = np.asarray(z, float)
    d = d - d.mean()
    return float(np.sum(d[:-1] * d[1:]) / np.sum(d * d))


def _rate_stats(z, rate):
    """window_stats(z) plus the discount rate, the extreme standardised levels and the z < -1 count."""
    out = window_stats(z)
    out.update(rate=float(rate), rate_pct=100.0 * float(rate), z_min=float(np.min(z)), z_max=float(np.max(z)),
               n_zlow=int(np.sum(z < Z_LOW)))
    return out


def build_aligned(full_meta):
    """Arrays and meta of the horizon-aligned realised window, ``(arrays, meta)`` for data_io.save_data.

    This is the window of MAIN Figure 5: the closes dated on or before the longest option expiry, which
    is the third Friday (21 Jun 2002) that start + round(0.871 * 365.25) days gives and that
    start + round(0.871 * 365) days (ACT/365) gives as well; both are asserted.  The 316-close window
    of realised.npz / realised.json is the reference of Figure S1 and is not touched here.

    Procedure (the same as the committed full-window one, recomputed on the aligned prefix): level
    S_i * exp(-r i / 252) with i the trading-day index counted from the first close of the full series,
    standardised by the aligned sample's mean and sd (ddof = 1); np.quantile(method="linear");
    kernel density estimate: scipy gaussian_kde with the Scott factor n^(-1/5), data pre-shrunk by
    (1 + h^2)^(-1/2), on the same 841-point grid.  The discount rate is the model's 4.0%; the
    committed 4.5% is kept for continuity.

    `full_meta` is the meta that build() returned: the 4.5% aligned values and the full-window values
    computed here must reproduce its `aligned` and `realised` blocks to 1e-12.  No disk writes.
    """
    src = {k: v for k, v in sources_block().items() if k.startswith("w3_")}
    with np.load(SOURCE_FILES["w3_data_npz"], allow_pickle=False) as npz:
        closes = np.asarray(npz["realised_closes"], float)
        dates = [str(s) for s in npz["realised_dates"]]
    with open(SOURCE_FILES["w3_stats_json"], "r", encoding="utf-8") as fh:
        st = json.load(fh)
    n_full = closes.size
    rate_orig = float(st["realised"]["rate_primary"])
    _need(n_full == N_REALISED == len(dates), "full realised window length")
    _need(rate_orig == full_meta["realised"]["discount_rate"], "the committed discount rate differs from build()'s")

    # ---- the longest expiry, from tau, under both day counts, and the third-Friday rule ----
    tau_long = max(M.TAUS)
    d_all = [datetime.date.fromisoformat(s) for s in dates]
    days_365_25, days_act365 = int(round(tau_long * 365.25)), int(round(tau_long * 365.0))
    expiry = d_all[0] + datetime.timedelta(days=days_365_25)
    expiry_act365 = d_all[0] + datetime.timedelta(days=days_act365)
    friday = third_friday(expiry.year, expiry.month)
    _need(expiry == friday, f"start + round({tau_long} * 365.25) = {expiry} is not the third Friday ({friday})")
    _need(expiry_act365 == expiry, f"start + round({tau_long} * 365) = {expiry_act365} differs from the "
                                   f"365.25 rule's {expiry}")
    n_al = sum(d <= expiry for d in d_all)
    _need(all(d <= expiry for d in d_all[:n_al]) and all(d > expiry for d in d_all[n_al:]) and 0 < n_al < n_full,
          "closes are not in date order around the expiry")
    _need(n_al == N_ALIGNED, f"{n_al} closes are dated on or before {expiry}; expected {N_ALIGNED}")
    c_al, i_al = closes[:n_al], np.arange(n_al)

    # ---- standardised, discounted levels and their statistics, at 4.0% (main) and 4.5% (continuity) ----
    z_main = standardise(c_al * np.exp(-RATE_MODEL * i_al / TRADING_DAYS))
    z_orig = standardise(c_al * np.exp(-rate_orig * i_al / TRADING_DAYS))
    s_main, s_orig = _rate_stats(z_main, RATE_MODEL), _rate_stats(z_orig, rate_orig)
    # the standard (Box-Jenkins) lag-1 autocorrelation and the effective sample size built on it: aligned block only
    for blk, z, rate in ((s_main, z_main, RATE_MODEL), (s_orig, z_orig, rate_orig)):
        rho_acf = lag1_acf_standard(z)
        blk.update(lag1_acf_standard=rho_acf, n_eff_acf=float(z.size * (1.0 - rho_acf) / (1.0 + rho_acf)))
        lvl = lag1_acf_standard(c_al * np.exp(-rate * i_al / TRADING_DAYS))     # the standardisation must not matter
        _need(abs(lvl - rho_acf) <= 1e-12, f"standard lag-1 autocorrelation at {100 * rate:g}% changes under the "
                                           f"standardisation: {lvl!r} vs {rho_acf!r}")

    # ---- kernel density estimate on the fixed plotting grid (as committed) ----
    h = float(gaussian_kde(z_main).factor)
    _need(abs(h - n_al ** -0.2) <= 1e-12, "Scott factor is not n^(-1/5)")
    zk = np.linspace(*Z_GRID)
    kde = kde_fixed(z_main, zk, h)
    kde_mean, kde_sd, kde_skew = moments_on_grid(zk, kde)
    kde_integral = float(_TRAPZ(kde, zk))
    _need(abs(kde_integral - 1.0) <= 1e-6, f"aligned KDE integral over the window is {kde_integral}")

    # ---- falls of the index within the aligned closes ----
    dd_frac, i_pk, i_tr = max_drawdown(c_al)

    # ---- the full 316-close window relative to the expiry (the extent of Figure S1) ----
    zf_orig = standardise(closes * np.exp(-rate_orig * np.arange(n_full) / TRADING_DAYS))
    zf_main = standardise(closes * np.exp(-RATE_MODEL * np.arange(n_full) / TRADING_DAYS))
    f_orig, f_main = _rate_stats(zf_orig, rate_orig), _rate_stats(zf_main, RATE_MODEL)
    low_o, low_m = np.flatnonzero(zf_orig < Z_LOW), np.flatnonzero(zf_main < Z_LOW)
    days_past = (d_all[-1] - expiry).days
    months_past = days_past / (365.25 / 12.0)

    # ---- parity with the committed analysis: the 4.5% aligned values, the model-rate ones, the full window ----
    fa, fr = full_meta["aligned"], full_meta["realised"]
    keys_all = ("q05", "q50", "q95", "qskew", "q25", "q75", "bowley_quartile", "lag1_autocorr", "n_eff_ar1")
    keys_r04 = ("qskew", "bowley_quartile", "lag1_autocorr", "n_eff_ar1")      # the only *_r04 keys build() stores
    diffs = {}
    for k in keys_all:
        diffs[f"aligned_4.5pct_{k}"] = abs(s_orig[k] - fa[k])
        diffs[f"full_4.5pct_{k}"] = abs(f_orig[k] - fr[k])
    for k in keys_r04:
        diffs[f"aligned_4.0pct_{k}"] = abs(s_main[k] - fa[k + "_r04"])
        diffs[f"full_4.0pct_{k}"] = abs(f_main[k] - fr[k + "_r04"])
    d_qskew_45 = abs(s_orig["qskew"] - fa["qskew"])
    _need(d_qskew_45 <= TOL_PARITY,
          f"aligned 5/50/95 skew at {100 * rate_orig:g}% is {s_orig['qskew']!r}, realised.json's aligned.qskew is "
          f"{fa['qskew']!r} (|diff| {d_qskew_45:.2e} > {TOL_PARITY:g})")
    worst = max(diffs.values())
    _need(worst <= TOL_PARITY, f"aligned / full-window statistics differ from realised.json by up to {worst:.2e}: "
                               f"{max(diffs, key=diffs.get)}")
    for name, mine, theirs in (("n", n_al, fa["n"]), ("n_zlow_full", int(low_o.size), fa["n_zlow_full"]),
                               ("n_zlow_after_expiry", int((low_o >= n_al).sum()), fa["n_zlow_after_expiry"]),
                               ("days_past_expiry", days_past, fa["days_past_expiry"]),
                               ("months_past_expiry", round(months_past, 1), fa["months_past_expiry"]),
                               ("expiry_date", expiry.isoformat(), fa["expiry_date"]),
                               ("end", dates[n_al - 1], fa["end"]),
                               ("date_peak", dates[i_pk], fa["date_peak"]), ("date_trough", dates[i_tr], fa["date_trough"])):
        _need(mine == theirs, f"{name}: {mine!r} != realised.json aligned.{name} {theirs!r}")
    for name, mine, theirs in (("fall_peak_to_trough_pct", 100.0 * dd_frac, fa["fall_peak_to_trough_pct"]),
                               ("fall_start_to_end_pct", float(-100.0 * (c_al[-1] / c_al[0] - 1.0)),
                                fa["fall_end_to_start_pct_abs"])):
        _need(abs(mine - theirs) <= TOL_PARITY, f"{name}: {mine!r} != realised.json {theirs!r}")

    aligned = dict(
        start=dates[0], end=dates[n_al - 1], n=int(n_al), window_years=n_al / TRADING_DAYS,
        expiry_date=expiry.isoformat(), expiry_tau=tau_long,
        expiry_days_365_25=days_365_25, expiry_days_act365=days_act365,
        expiry_days_exact_365_25=tau_long * 365.25, expiry_days_exact_act365=tau_long * 365.0,
        expiry_act365_date=expiry_act365.isoformat(), expiry_same_under_both_day_counts=bool(expiry_act365 == expiry),
        expiry_third_friday=friday.isoformat(), expiry_is_third_friday=bool(expiry == friday),
        expiry_weekday=expiry.strftime("%A"), expiry_is_trading_day=bool(expiry in d_all),
        S_first=float(c_al[0]), S_last=float(c_al[-1]), S_peak=float(c_al[i_pk]), S_trough=float(c_al[i_tr]),
        date_peak=dates[i_pk], date_trough=dates[i_tr],
        fall_peak_to_trough_pct=100.0 * dd_frac,
        fall_start_to_end_pct=float(-100.0 * (c_al[-1] / c_al[0] - 1.0)),
        model_rate=s_main,                   # 4.0%: the statistics of Main Figure 5
        original_rate=s_orig,                # 4.5%: the committed rate, for continuity (and Figure S1)
        kde=dict(rate=RATE_MODEL, bandwidth=h, pre_shrink=float(1.0 / np.sqrt(1.0 + h ** 2)),
                 grid_lo=Z_GRID[0], grid_hi=Z_GRID[1], n_grid=Z_GRID[2], integral=kde_integral,
                 mean=kde_mean, sd=kde_sd, skew=kde_skew, mode=float(zk[int(np.argmax(kde))]),
                 peak=float(kde.max())),
        z_low_threshold=Z_LOW)
    full = dict(
        start=dates[0], end=dates[-1], n=int(n_full), window_years=n_full / TRADING_DAYS,
        n_after_expiry=int(n_full - n_al), days_past_expiry=int(days_past),
        months_past_expiry=round(months_past, 1), months_past_expiry_exact=months_past,
        S_first=float(closes[0]), S_last=float(closes[-1]),
        fall_start_to_end_pct=float(-100.0 * (closes[-1] / closes[0] - 1.0)),
        original_rate=dict(f_orig, n_zlow_after_expiry=int((low_o >= n_al).sum()),
                           all_zlow_after_expiry=bool((low_o >= n_al).all())),      # the committed 4.5% (Figure S1)
        model_rate=dict(f_main, n_zlow_after_expiry=int((low_m >= n_al).sum()),
                        all_zlow_after_expiry=bool((low_m >= n_al).all())),
        z_low_threshold=Z_LOW)

    definitions = dict(
        aligned="closes dated on or before the longest expiry (n = 221): the date-ordered prefix of the 316 closes",
        expiry="expiry_date = first close date + round(0.871 * 365.25) days = expiry_days_365_25; it must be the "
               "third Friday of its month (computed from the calendar) and must equal first close date + "
               "round(0.871 * 365) days (expiry_days_act365, the ACT/365 count) or the extract fails",
        level="S_i * exp(-r * i / 252), i = 0..n-1 the trading-day index counted from the first close of the full "
              "series; z = (level - mean)/sd, the mean and the ddof=1 standard deviation taken over the sample of "
              "the block that holds the numbers: the 221 aligned closes for the `aligned` block, z_his and "
              "z_his_original_rate; the 316 closes of the full window for the `full` block",
        model_rate="r = 0.04, the calibrated model's rate: the statistics and the density estimate of Main Figure 5",
        original_rate="r = 0.045, the rate of the committed 316-close analysis (Figure S1); aligned.original_rate."
                      "qskew reproduces the `aligned.qskew` of realised.json to 1e-12 (asserted)",
        qskew="(q95 + q05 - 2*q50)/(q95 - q05) from the 5/50/95% quantiles, np.quantile(method='linear'): the "
              "statistic of Figure 4 and of the implied curves of Figure 5",
        bowley_quartile="the same formula with the 25/50/75% quantiles (a robustness value, never called "
                        "'Bowley' for the 5/50/95 one)",
        lag1_autocorr="np.corrcoef(z[:-1], z[1:])[0, 1]", n_eff_ar1="n (1 - rho)/(1 + rho), AR(1) approximation",
        lag1_acf_standard="standard sample autocorrelation at lag 1 (Box-Jenkins form) of the standardised levels z of "
                          "that rate: sum_{t=1}^{n-1} (z_t - zbar)(z_{t+1} - zbar) / sum_{t=1}^{n} (z_t - zbar)^2, "
                          "zbar the mean of z over the whole aligned sample (n = 221); one mean and one denominator "
                          "for the whole sample, unlike lag1_autocorr (np.corrcoef of z[:-1] and z[1:]); unchanged "
                          "by the affine standardisation (asserted on the un-standardised levels to 1e-12)",
        n_eff_acf="n (1 - rho)/(1 + rho) with n = 221 and rho = lag1_acf_standard (AR(1) approximation); n_eff_ar1 is "
                  "the same formula with rho = lag1_autocorr",
        kde="scipy gaussian_kde on z at the model rate, kernel s.d. h = Scott factor n^(-1/5) (n = 221), data "
            "pre-shrunk by (1 + h^2)^(-1/2), on linspace(-4.2, 4.2, 841): the construction of the committed "
            "realised.npz KDE, applied to the aligned sample",
        fall_peak_to_trough_pct="largest decline from a running peak within the aligned closes, % of the peak",
        fall_start_to_end_pct="100 * (1 - last aligned close / first close)",
        months_past_expiry="(last close of the FULL window - expiry) in days / (365.25/12), one decimal "
                           "(months_past_expiry_exact is unrounded)",
        n_zlow="number of standardised levels below -1 in that window's own standardisation",
        full="the 316-close window of Figure S1 (committed): the same statistics, recomputed here and asserted "
             "equal to realised.json's `realised` block to 1e-12")
    notes = dict(
        scope="Qualitative only (shared sign of the asymmetry); not a forecast validation or a goodness-of-fit "
              "test. Realised: physical measure P, ONE serially dependent path (lag-1 autocorrelation about 0.97), "
              "a multi-time occupation distribution of index levels. Implied: risk-neutral measure Q, "
              "single-maturity terminal densities.",
        expiry_metadata="NOT verified against the quote files: the CSVs that hold the maturity dates are 0-byte "
                        "Dropbox placeholders in the main checkout and absent from this worktree. The expiry is "
                        "derived from tau = 0.871 and the third-Friday rule (both day counts agree on 21 Jun 2002; "
                        "the other expiries are also third Fridays). Confirm against the source: if it differs, "
                        "n changes.",
        day_count="the 365.25 rule used here does not reproduce tau = 0.373 or 0.603, which ACT/365 does; the "
                  "longest expiry is the same under both",
        rates="main Figure 5: 4.0% (model rate); Figure S1 and the committed analysis: 4.5%")
    arrays = dict(kde_z=zk, kde=kde, z_his=z_main, z_his_original_rate=z_orig,
                  closes=c_al, dates=np.array(dates[:n_al]), i_day=i_al)
    checks = dict(
        parity_max_abs_diff=worst, aligned_qskew_4p5_vs_realised_json=d_qskew_45, tol=TOL_PARITY,
        scott_factor_minus_n_pow_minus_0p2=abs(h - n_al ** -0.2), kde_integral_minus_one=abs(kde_integral - 1.0),
        aligned_is_a_date_ordered_prefix=True, expiry_is_third_friday=True, expiry_same_under_both_day_counts=True,
        n_equals_221=True, parity_items=sorted(diffs))
    meta = dict(
        key=ALIGNED_KEY, sources=src, definitions=definitions, notes=notes,
        grid=dict(z_window=list(Z_GRID[:2]), n_z_window=Z_GRID[2], tail_probs=list(P_TAIL),
                  quartile_probs=list(P_QUART)),
        aligned=aligned, full=full, checks=checks)
    return arrays, meta


def main(data_dir=None):
    arrays, meta = build()
    npz_path, json_path = D.save_data(KEY, arrays, meta, data_dir=data_dir)
    d, r = meta["derived"], meta["realised"]
    print(f"wrote {npz_path}\nwrote {json_path}")
    print(f"quantile skewness 5/50/95: realised {r['qskew']:+.4f}; implied (clipped) "
          f"{d['qskew_clipped_lo']:+.4f} .. {d['qskew_clipped_hi']:+.4f}; "
          f"raw {d['qskew_raw_lo']:+.4f} .. {d['qskew_raw_hi']:+.4f}")
    print(f"clipped mass max {d['neg_mass_max']:.3e} (tau {d['neg_mass_max_tau']}); clipping effect "
          f"{d['clip_effect_abs_max']:.2e}; W2 diff raw {d['w2_diff_raw_abs_max']:.1e}, "
          f"clipped {d['w2_diff_clipped_abs_max']:.1e}")
    a = meta["aligned"]
    print(f"aligned window to {a['expiry_date']} (third Friday: {a['expiry_is_third_friday']}): n={a['n']}, "
          f"qskew {a['qskew']:+.4f}, quartile {a['bowley_quartile']:+.4f}, lag-1 {a['lag1_autocorr']:.4f}; "
          f"{a['months_past_expiry']} months past; z<-1: {a['n_zlow_after_expiry']}/{a['n_zlow_full']} after")
    print(f"moment skew extrapolation-dependent at every maturity: "
          f"{meta['moment_skew_extrapolation_dependent_all']}")
    al_arrays, al_meta = build_aligned(meta)
    al_npz, al_json = D.save_data(ALIGNED_KEY, al_arrays, al_meta, data_dir=data_dir)
    m, o, f = (al_meta["aligned"]["model_rate"], al_meta["aligned"]["original_rate"], al_meta["full"])
    print(f"wrote {al_npz}\nwrote {al_json}")
    print(f"MAIN Figure 5 window {al_meta['aligned']['start']} .. {al_meta['aligned']['end']} "
          f"(expiry {al_meta['aligned']['expiry_date']}, {al_meta['aligned']['expiry_days_365_25']} days under "
          f"365.25 and {al_meta['aligned']['expiry_days_act365']} under ACT/365), n={al_meta['aligned']['n']}: "
          f"5/50/95 skew {m['qskew']:+.4f} at {m['rate_pct']:g}%, {o['qskew']:+.4f} at {o['rate_pct']:g}%; "
          f"quartile {m['bowley_quartile']:+.4f}; lag-1 {m['lag1_autocorr']:.4f}")
    return npz_path, json_path


if __name__ == "__main__":
    main()
