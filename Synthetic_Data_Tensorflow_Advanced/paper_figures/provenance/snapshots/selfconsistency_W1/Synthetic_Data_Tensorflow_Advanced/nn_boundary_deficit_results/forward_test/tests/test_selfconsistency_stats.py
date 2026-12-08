"""Unit tests for selfconsistency_stats (pure numpy; no TF, no model).

    pytest Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/forward_test/tests -q
"""
import os
import sys

import numpy as np
import pytest
from scipy.stats import lognorm, norm, kstwo, ks_1samp, ks_2samp, gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import selfconsistency_stats as SC  # noqa: E402

# A lognormal terminal law with DAX-like scale: S0 e^{r tau} forward, 20% vol, tau = 0.37.
S0, R, TAU, VOL = 5752.51, 0.04, 0.373, 0.20
MU = np.log(S0) + (R - 0.5 * VOL ** 2) * TAU
LAW = lognorm(s=VOL * np.sqrt(TAU), scale=np.exp(MU))
K = np.linspace(100.0, 15000.0, 5961)


def bs_call(K_):
    d1 = (np.log(S0 / K_) + (R + 0.5 * VOL ** 2) * TAU) / (VOL * np.sqrt(TAU))
    d2 = d1 - VOL * np.sqrt(TAU)
    return S0 * norm.cdf(d1) - K_ * np.exp(-R * TAU) * norm.cdf(d2)


def test_breeden_litzenberger_density_and_cdf_normalised():
    # route A on a known surface: e^{rT} d2C/dK2 by central differences == lognormal pdf
    h = 1.0
    f = np.exp(R * TAU) * (bs_call(K + h) - 2 * bs_call(K) + bs_call(K - h)) / h ** 2
    assert np.max(np.abs(f - LAW.pdf(K))) < 1e-3 * LAW.pdf(K).max()
    m = SC.retained_mass(f, K, 3600.0, 10000.0)
    assert abs(m["mass"] - 1.0) < 1e-4
    F = SC.cdf_from_density(f, K)
    assert F[0] == 0.0 and F[-1] == pytest.approx(1.0)
    assert np.all(np.diff(F) >= 0)
    assert np.max(np.abs(F - LAW.cdf(K))) < 2e-4


def test_ks_curve_vs_sample_matches_scipy_exact():
    rng = np.random.default_rng(0)
    S = LAW.rvs(size=5000, random_state=rng)
    D, x = SC.ks_curve_vs_sample(K, LAW.cdf(K), S)
    ref = ks_1samp(S, LAW.cdf)
    # only difference: F is linearly interpolated on a 2.5-wide grid
    assert D == pytest.approx(ref.statistic, abs=5e-5)
    assert x == pytest.approx(ref.statistic_location, abs=1e-6)


def test_ks_large_sample_is_small():
    rng = np.random.default_rng(1)
    S = LAW.rvs(size=1_000_000, random_state=rng)
    D, _ = SC.ks_curve_vs_sample(K, LAW.cdf(K), S)
    assert D < 2e-3


def test_ks_identical_and_shifted():
    s = np.random.default_rng(2).normal(size=1000)
    assert SC.ks_two_sample(s, s)[0] == 0.0
    # CDF of the empirical sample itself, on a grid of the sorted points, gives ~1/n
    D, _ = SC.ks_two_sample(s, s + 10.0)
    assert D == 1.0


def test_ks_two_sample_matches_scipy():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=3000), rng.normal(0.05, 1.0, size=7000)
    assert SC.ks_two_sample(a, b)[0] == pytest.approx(ks_2samp(a, b).statistic, abs=1e-12)


def test_masked_ks_reports_location_inside_window():
    # sample from a law whose disagreement with F sits in the left tail only
    rng = np.random.default_rng(4)
    S = LAW.rvs(size=20000, random_state=rng)
    S[: 1500] = rng.uniform(1000.0, 2000.0, 1500)      # contaminate below the window
    D_all, x_all = SC.ks_curve_vs_sample(K, LAW.cdf(K), S)
    D_in, x_in = SC.ks_curve_vs_sample(K, LAW.cdf(K), S, lo=3600.0, hi=10000.0)
    assert D_in <= D_all + 1e-12
    assert 3600.0 <= x_in <= 10000.0
    assert x_all < 3600.0 or D_all == D_in


def test_retained_mass_negative_lobe():
    f = LAW.pdf(K).copy()
    lobe = (K > 1000) & (K < 1500)
    f[lobe] = -1e-5
    m = SC.retained_mass(f, K)
    assert m["neg_mass"] == pytest.approx(1e-5 * 500, rel=0.02)
    assert m["mass_clip"] - m["mass"] == pytest.approx(m["neg_mass"])
    assert m["min_f"] == -1e-5


def test_loo_noise_floor_matches_kolmogorov_iid():
    rng = np.random.default_rng(5)
    M, Rr = 4000, 16
    runs = [rng.normal(size=M) for _ in range(Rr)]
    floor = SC.loo_noise_floor(runs)
    ref = kstwo(M).mean()
    assert np.median(floor) == pytest.approx(ref, rel=0.20)
    # and the Kolmogorov helper agrees with the large-n asymptote 0.8687/sqrt(M)
    assert SC.kolmogorov_iid(M)["mean"] == pytest.approx(0.8687 / np.sqrt(M), rel=0.03)


def test_loo_noise_floor_ignores_common_bias():
    rng = np.random.default_rng(6)
    M, Rr = 4000, 12
    base = [rng.normal(size=M) for _ in range(Rr)]
    shifted = [b + 0.3 for b in base]            # the same bias in every run
    assert np.allclose(SC.loo_noise_floor(base), SC.loo_noise_floor(shifted))


def test_kde_fixed_matches_direct_gaussian_kde():
    rng = np.random.default_rng(7)
    S = LAW.rvs(size=4000, random_state=rng)
    h = SC.bandwidth(S)
    g = SC.kde_fixed(S, K, h)
    ref = gaussian_kde(S, bw_method=h / S.std(ddof=1))(K)
    assert np.max(np.abs(g - ref)) < 5e-3 * ref.max()
    assert SC.retained_mass(g, K)["mass"] == pytest.approx(1.0, abs=1e-6)


def test_seed_spread():
    c = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
    m, sd = SC.seed_spread(c)
    assert np.allclose(m, [3.0, 2.0]) and np.allclose(sd, [2.0, 0.0])


def test_smooth_curve_adds_variance_in_quadrature():
    s, h = 300.0, 50.0
    f = norm.pdf(K, 6000.0, s)
    g = SC.smooth_curve(f, K, h)
    assert SC.retained_mass(g, K)["mass"] == pytest.approx(1.0, abs=1e-6)
    assert np.max(np.abs(g - norm.pdf(K, 6000.0, np.hypot(s, h)))) < 1e-4 * g.max()
