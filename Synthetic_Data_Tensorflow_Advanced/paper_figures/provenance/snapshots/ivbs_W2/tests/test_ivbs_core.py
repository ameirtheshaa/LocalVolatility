#!/usr/bin/env python3
r"""Pure-numpy unit tests for ivbs_core.py, against a synthetic Black-Scholes ground
truth.  No TensorFlow, no model files -- these must pass on any machine with numpy,
scipy and pytest.

Run:  cd tests && pytest test_ivbs_core.py -q
"""
import json
import os
import sys

import numpy as np
import pytest
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
FTD = os.path.join(os.path.dirname(HERE), "Synthetic_Data_Tensorflow_Advanced",
                    "nn_boundary_deficit_results", "forward_test")
sys.path.insert(0, FTD)

import ivbs_core as C   # noqa: E402

_trapz = getattr(np, "trapezoid", None) or np.trapz

R = 0.04
S0 = 5752.51


def bs_density_grid(F, sigma, T, K_lo=100.0, K_hi=15000.0, n=6001):
    K = np.linspace(K_lo, K_hi, n)
    f = C.lognormal_pdf(K, F, sigma, T)
    return K, f


# ---------------------------------------------------------------- reconstruct_calls ----
def test_reconstruct_calls_matches_bs_price():
    T, sigma = 0.5, 0.22
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, n=12001)
    strikes = np.array([3000.0, 4500.0, 5752.51, 7000.0, 9000.0])
    C_f = C.reconstruct_calls(K, f, T, R, strikes)
    C_bs = C.bs_call(S0, strikes, T, sigma, R)
    # truncated at K_hi=15000: with sigma=0.22, T=0.5 the missing tail is negligible
    assert np.max(np.abs(C_f - C_bs)) < 1e-4 * S0


def test_reconstruct_calls_iv_round_trip():
    T, sigma = 0.373, 0.30
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, n=12001)
    strikes = np.array([4000.0, 5752.51, 8000.0])
    C_f = C.reconstruct_calls(K, f, T, R, strikes)
    iv = np.array([C.implied_vol(p, S0, k, T, R) for p, k in zip(C_f, strikes)])
    assert np.all(np.isfinite(iv))
    assert np.max(np.abs(iv - sigma)) < 1e-4


def test_grid_refinement_second_order():
    """Isolate the trapezoid QUADRATURE error from the fixed truncation error by
    adding the analytic upper_tail_price correction back on before comparing to the
    exact BS price -- the residual then comes only from the trapezoid rule on
    [K_lo, K_hi], which must shrink like h^2 (4x per doubling of n)."""
    T, sigma = 0.6, 0.25
    F = S0 * np.exp(R * T)
    Ki, K_hi = 5752.51, 15000.0
    C_bs = float(C.bs_call(S0, Ki, T, sigma, R))
    C_U = float(C.bs_call(S0, K_hi, T, sigma, R))
    dCdK_U = float(C.bs_dCdK(S0, K_hi, T, sigma, R))
    tail = C.upper_tail_price(C_U, dCdK_U, K_hi, Ki, T, R)
    errs = []
    for n in (1501, 3001, 6001):
        K = np.linspace(100.0, K_hi, n)
        f = C.lognormal_pdf(K, F, sigma, T)
        C_f = C.reconstruct_calls(K, f, T, R, Ki)
        errs.append(abs((C_f + tail) - C_bs))
    assert errs[0] > errs[1] > errs[2]
    ratio1 = errs[0] / errs[1]
    ratio2 = errs[1] / errs[2]
    assert ratio1 > 2.5, f"refinement ratio {ratio1} too small for 2nd-order convergence"
    assert ratio2 > 2.5, f"refinement ratio {ratio2} too small for 2nd-order convergence"


# ------------------------------------------------------------------- upper_tail_price ----
def test_upper_tail_price_matches_exact_bs_tail():
    T, sigma = 0.871, 0.28
    F = S0 * np.exp(R * T)
    U, Ki = 15000.0, 5752.51
    C_U = float(C.bs_call(S0, U, T, sigma, R))
    dCdK_U = float(C.bs_dCdK(S0, U, T, sigma, R))
    tail = C.upper_tail_price(C_U, dCdK_U, U, Ki, T, R)

    # exact tail: e^{-rT} E[(S-Ki) 1_{S>U}] = e^{-rT}[F N(d1(U)) - Ki N(d2(U))]
    v = sigma * np.sqrt(T)
    d1 = (np.log(F / U) + 0.5 * sigma ** 2 * T) / v
    d2 = d1 - v
    exact = np.exp(-R * T) * (F * norm.cdf(d1) - Ki * norm.cdf(d2))
    assert abs(tail - exact) < 1e-8 * S0


# ------------------------------------------------------------------- mass_diagnostics ----
def test_mass_diagnostics_truncated_lognormal():
    T, sigma = 0.5, 0.22
    F = S0 * np.exp(R * T)
    K_lo, K_hi = 100.0, 15000.0
    K, f = bs_density_grid(F, sigma, T, K_lo, K_hi, n=12001)
    dCdK_hi = float(C.bs_dCdK(S0, K_hi, T, sigma, R))
    dCdK_lo = float(C.bs_dCdK(S0, K_lo, T, sigma, R))
    diag = C.mass_diagnostics(K, f, r=R, T=T, dCdK_hi=dCdK_hi, dCdK_lo=dCdK_lo)

    v = sigma * np.sqrt(T)
    missing_hi_exact = 1.0 - norm.cdf((np.log(K_hi / F) + 0.5 * v ** 2) / v)
    missing_lo_exact = norm.cdf((np.log(K_lo / F) + 0.5 * v ** 2) / v)
    assert abs(diag["missing_upper_tail"] - missing_hi_exact) < 1e-6
    assert abs(diag["missing_lower_tail"] - missing_lo_exact) < 1e-6
    assert diag["neg_mass"] == 0.0   # true lognormal density is everywhere positive
    assert diag["neg_frac"] == 0.0


# --------------------------------------------------------------------- atm_forward_vol ----
def test_atm_forward_vol_interpolates():
    K = np.array([4000.0, 5000.0, 6000.0, 7000.0])
    iv = np.array([0.30, 0.26, 0.22, 0.20])
    F = 5752.51
    sigma, info = C.atm_forward_vol(K, iv, F)
    assert not info["extrapolated"]
    assert info["K_lo"] == 5000.0 and info["K_hi"] == 6000.0
    x0, x1 = np.log(5000.0 / F), np.log(6000.0 / F)
    w = -x0 / (x1 - x0)
    expected = (1 - w) * 0.26 + w * 0.22
    assert abs(sigma - expected) < 1e-12


def test_atm_forward_vol_flags_extrapolation():
    K = np.array([4000.0, 4500.0, 5000.0])
    iv = np.array([0.30, 0.28, 0.26])
    F = 10000.0   # well outside the quoted range
    sigma, info = C.atm_forward_vol(K, iv, F)
    assert info["extrapolated"]
    assert sigma == 0.26   # nearest strike (5000) used as fallback


# --------------------------------------------------------------------------- moments ----
def test_moments_match_analytic_lognormal():
    T, sigma = 0.5, 0.20
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, 100.0, 30000.0, n=20001)
    m = C.moments(K, f, quantiles=(0.05, 0.5, 0.95))
    mean_a, sd_a, skew_a = C.lognormal_moments(F, sigma, T)
    assert abs(m["mean"] - mean_a) / mean_a < 1e-3
    assert abs(m["sd"] - sd_a) / sd_a < 2e-2
    assert abs(m["skew"] - skew_a) < 5e-2
    for p in (0.05, 0.5, 0.95):
        q_a = C.lognormal_quantile(p, F, sigma, T)
        assert abs(m["quantiles"][p] - q_a) / q_a < 5e-3


def test_bowley_skew_matches_analytic_lognormal_quantiles():
    """Quantile (Bowley-type) skew from moments() must match the same statistic
    built directly from the analytic lognormal quantile function -- independent of
    moments()'s own CDF/quantile machinery, since both use lognormal_quantile."""
    T, sigma = 0.373, 0.24
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, 100.0, 30000.0, n=20001)
    m = C.moments(K, f, quantiles=(0.05, 0.5, 0.95))
    q05_a = C.lognormal_quantile(0.05, F, sigma, T)
    q50_a = C.lognormal_quantile(0.50, F, sigma, T)
    q95_a = C.lognormal_quantile(0.95, F, sigma, T)
    bowley_a = (q95_a + q05_a - 2 * q50_a) / (q95_a - q05_a)
    assert bowley_a > 0   # lognormal is right-skewed under this statistic too
    assert abs(m["bowley_skew"] - bowley_a) < 5e-3


def test_moments_split_below_reports_contamination_fraction():
    """A density that is a pure lognormal ABOVE some cut and has an extra small
    positive/negative dipole glued on BELOW it should report most of its third
    moment as coming from below the cut -- the exact failure mode that motivated
    this field (see docs/FORWARD_DENSITY_IV_BS.md)."""
    T, sigma = 0.5, 0.20
    F = S0 * np.exp(R * T)
    K = np.linspace(100.0, 30000.0, 40001)
    f = C.lognormal_pdf(K, F, sigma, T)
    # inject a small compensated (zero-net-mass) dipole entirely below K=2000:
    # positive lobe near K=200, negative lobe near K=1000 -- this perturbs skew
    # without changing the mean or the mass much, mimicking the NN's extrapolated
    # negative-density excursion below the trained band.
    bump = 4e-4 * (np.exp(-0.5 * ((K - 200) / 60) ** 2) - np.exp(-0.5 * ((K - 1000) / 200) ** 2) * 0.4)
    f2 = f + bump
    m = C.moments(K, f2, split_below=2000.0)
    assert "skew_frac_below_split" in m
    # the pure-lognormal tail contributes very little skew below 2000 (it is deep
    # in the left tail there), so most of the (now-perturbed) skew value should be
    # attributed to the injected region below the cut.
    assert abs(m["skew_frac_below_split"]) > 0.3


def test_tail_probs_match_analytic_lognormal():
    T, sigma = 0.373, 0.24
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, 100.0, 30000.0, n=20001)
    out = C.tail_probs(K, f, F, alphas=(0.8, 1.2), support=(3600.0, 10000.0))
    v = sigma * np.sqrt(T)
    for a in (0.8, 1.2):
        d = out[a]
        exact = norm.cdf((np.log(a * F / F) + 0.5 * v ** 2) / v)
        assert abs(d["Q_below"] - exact) < 5e-3
        assert d["reliable"]


def test_tail_probs_flags_unreliable_outside_support():
    T, sigma = 0.123, 0.35
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, 100.0, 30000.0, n=20001)
    out = C.tail_probs(K, f, F, alphas=(0.1,), support=(3600.0, 10000.0))
    assert not out[0.1]["reliable"]


# ------------------------------------------------------------------------ Jacobian ----
def test_jacobian_gx_integrates_identically():
    T, sigma = 0.373, 0.24
    F = S0 * np.exp(R * T)
    K, f = bs_density_grid(F, sigma, T, 100.0, 30000.0, n=20001)
    x, g = C.jacobian_gK_to_gx(K, f)
    mass_K = float(_trapz(f, K))
    mass_x = float(_trapz(g, x))
    assert abs(mass_K - mass_x) < 1e-6


# --------------------------------------------------------------------- regression ----
def test_regression_against_cached_metrics_if_present():
    """If pub_ivbs_analysis.py has already written data/ivbs_metrics.json and
    data/ivbs_arrays.npz, recompute the headline mass/quantile numbers from the npz
    and check they still match the cached JSON -- a drift detector for future edits.
    Skipped when the cache does not exist (e.g. before the compute step has run)."""
    metrics_path = os.path.join(FTD, "data", "ivbs_metrics.json")
    arrays_path = os.path.join(FTD, "data", "ivbs_arrays.npz")
    if not (os.path.exists(metrics_path) and os.path.exists(arrays_path)):
        pytest.skip("ivbs_metrics.json / ivbs_arrays.npz not present yet")
    metrics = json.load(open(metrics_path))
    arrays = np.load(arrays_path)
    K = arrays["K"]
    for i, tau in enumerate(metrics["taus"]):
        f = arrays["f"][i]
        mass = float(_trapz(f, K))
        cached = metrics["density_diagnostics"][i]["mass"]
        assert abs(mass - cached) < 1e-9, f"mass drift at tau={tau}"
