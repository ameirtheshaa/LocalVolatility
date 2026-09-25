r"""Fast pytest suite for the forward-density validation package.

Sections map onto the task list:
  a) second_diff_nonuniform correctness
  b) Black-Scholes: e^{rT} D^2 C vs lognormal density
  c) k~ -> K Jacobian identity
  d) PDE truth (constant sigma) vs Black-Scholes
  e) hat-kernel (shared-path MC) non-negativity identity
  f) metrics: known values + error handling
  g) nn_synth sanity checks (skipped if model assets are missing)

conftest.py puts density_validation/ and Synthetic_Data_Tensorflow_Advanced/ on sys.path so
these modules import as plain top-level names, matching the sys.path.insert convention used
elsewhere in this repo (e.g. nn_boundary_deficit_results/forward_test/d2surface.py).
"""
import os

import numpy as np
import pytest

from derivs import (
    second_diff_nonuniform, density_from_d2, jacobian_k_to_K,
    rel_L1, neg_point_frac, neg_count, neg_mass, retained_mass, in_domain_mask,
)
from analytical_solutions import black_scholes_call, lognormal_density
import truth

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ------------------------------------------------------------------------- (a) second_diff_nonuniform
def test_second_diff_exact_on_quadratic_nonuniform():
    rng = np.random.default_rng(0)
    for trial in range(20):
        n = rng.integers(5, 30)
        K = np.sort(rng.uniform(0, 100, size=n))
        K = np.unique(K)
        if K.size < 5:
            continue
        a, b, c = rng.uniform(-5, 5, size=3)
        C = a * K**2 + b * K + c
        Ki, d2 = second_diff_nonuniform(K, C)
        expected = np.full_like(Ki, 2 * a)
        denom = max(abs(2 * a), 1.0)
        rel_err = np.max(np.abs(d2 - expected)) / denom
        assert rel_err < 1e-9, f"trial {trial}: rel_err={rel_err}"


def test_second_diff_matches_uniform_formula():
    K = np.linspace(0, 10, 41)
    C = np.sin(K) + 0.5 * K**2
    Ki, d2 = second_diff_nonuniform(K, C)
    h = K[1] - K[0]
    d2_uniform = (C[2:] - 2 * C[1:-1] + C[:-2]) / h**2
    np.testing.assert_allclose(d2, d2_uniform, rtol=1e-12, atol=1e-12)


def test_second_diff_error_ratio_halves_to_quarter():
    def err_for(n):
        K = np.linspace(0, 2 * np.pi, n)
        C = np.sin(K)
        Ki, d2 = second_diff_nonuniform(K, C)
        exact = -np.sin(Ki)
        return np.max(np.abs(d2 - exact))

    e1 = err_for(41)   # h = 2pi/40
    e2 = err_for(81)   # h = 2pi/80 (h halved)
    ratio = e1 / e2
    assert 3.5 < ratio < 4.5, f"expected ~4x error reduction, got {ratio}"


def test_second_diff_rejects_non_increasing():
    K = np.array([0.0, 1.0, 1.0, 2.0])
    C = np.array([0.0, 1.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        second_diff_nonuniform(K, C)

    K2 = np.array([0.0, 1.0, 0.5, 2.0])
    with pytest.raises(ValueError):
        second_diff_nonuniform(K2, K2.copy())


# ------------------------------------------------------------------------- (b) Black-Scholes
def test_bs_second_diff_matches_lognormal_density():
    S0, r, sigma, T = 1000.0, 0.04, 0.3, 0.5
    K = np.linspace(1.0, 5000.0, 20000)
    C = black_scholes_call(S0, K, T, r, sigma)
    Ki, d2 = second_diff_nonuniform(K, C)
    f_hat = density_from_d2(d2, r, T)
    f_true = lognormal_density(Ki, S0, T, r, sigma)

    mask = in_domain_mask(Ki, 200.0, 3000.0)
    err = rel_L1(f_hat, f_true, Ki, mask)
    assert err < 1e-4, f"rel_L1={err}"

    # Guard: dropping the e^{rT} discount factor gives a mass visibly != 1.
    mass_with_discount = retained_mass(f_hat, Ki, mask)
    mass_without_discount = retained_mass(np.exp(-r * T) * f_hat, Ki, mask)
    assert abs(mass_with_discount - 1.0) < 0.05
    assert abs(mass_without_discount - 1.0) > 0.015


# ------------------------------------------------------------------------- (c) Jacobian
def test_jacobian_k_to_K_matches_chain_rule_on_toy_function():
    S0, r, K_max, T = 1000.0, 0.04, 3000.0, 0.7

    # Toy smooth g(k~) = sin(3*k~) + 0.5*k~^2  => C(K) = S0 * g(e^{-rT}K/K_max)
    def g(kt):
        return np.sin(3 * kt) + 0.5 * kt**2

    def d2g(kt):
        return -9 * np.sin(3 * kt) + 0.5 * 2

    alpha = np.exp(-r * T) / K_max
    K = np.linspace(1.0, 3000.0, 500)
    kt = alpha * K

    d2C_dK2_analytic = S0 * d2g(kt) * alpha**2
    d2C_dK2_via_jacobian = S0 * d2g(kt) * jacobian_k_to_K(T, r, K_max, S0) / S0
    # jacobian_k_to_K already includes S0, so multiply by d2g only:
    d2C_dK2_via_jacobian = d2g(kt) * jacobian_k_to_K(T, r, K_max, S0)

    np.testing.assert_allclose(d2C_dK2_via_jacobian, d2C_dK2_analytic, rtol=1e-10)


# ------------------------------------------------------------------------- (d) PDE truth vs BS
def test_pde_truth_constant_sigma_matches_black_scholes():
    S0, r, sigma, T = 1000.0, 0.04, 0.3, 0.5

    def sigma_fn(T_, K_):
        return np.full_like(np.asarray(K_, dtype=float), sigma)

    Ki, f_true, K_grid, C_dict = truth.density_truth(
        sigma_fn, S0, r, [T], K_max_grid=6.0 * S0, dK=1.0, n_T_steps=300)
    f_hat = f_true[T]
    f_bs = lognormal_density(Ki, S0, T, r, sigma)

    mask = in_domain_mask(Ki, 100.0, 3000.0)
    err = rel_L1(f_hat, f_bs, Ki, mask)
    assert err < 1e-3, f"rel_L1={err}"

    mass = retained_mass(f_hat, Ki, mask)
    assert abs(mass - 1.0) < 0.01, f"mass={mass}"

    # Also cross-check the PDE call price itself against the BS formula (independent of the
    # FD read-off), away from the K=0 boundary layer.
    C = C_dict[T]
    bs_price = black_scholes_call(S0, K_grid, T, r, sigma)
    price_mask = (K_grid > 50) & (K_grid < 3000)
    rel_price_err = np.max(np.abs(C[price_mask] - bs_price[price_mask])) / S0
    assert rel_price_err < 1e-3, f"rel_price_err={rel_price_err}"


def test_sigma_eq41_matches_pipeline():
    import sys
    ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if ADV not in sys.path:
        sys.path.insert(0, ADV)
    import tensorflow as tf
    from config import DupirePipelineConfig, VolatilityConfig
    from dupire_pipeline import DataGenerator

    cfg = DupirePipelineConfig(volatility_config=VolatilityConfig.dupire_exact(
        sigma_base=0.3, t_shift=0.1, x_shift=0.1))
    gen = DataGenerator(cfg)

    ts = [0.0, 0.1, 0.5, 1.0, 1.5]
    xs = [0.0, 0.3, 1.0, 2.0, 3.0]
    for t in ts:
        for x in xs:
            sigma_pipeline = float(gen.exact_sigma(tf.constant(t, dtype=tf.float32),
                                                    tf.constant(x, dtype=tf.float32)).numpy())
            sigma_truth = float(truth.sigma_eq41(t, x, sigma_base=0.3, t_shift=0.1, x_shift=0.1))
            assert abs(sigma_pipeline - sigma_truth) < 1e-5, (t, x, sigma_pipeline, sigma_truth)


# ------------------------------------------------------------------------- (e) hat-kernel identity
def test_hat_kernel_second_diff_nonnegative_on_shared_paths():
    rng = np.random.default_rng(1)
    S0, r, T = 1000.0, 0.04, 0.5
    n_paths = 20000
    # lognormal-ish terminal spot sample (shared across strikes -> hat-kernel identity applies)
    S_T = S0 * np.exp((r - 0.5 * 0.3**2) * T + 0.3 * np.sqrt(T) * rng.standard_normal(n_paths))

    for K in [np.linspace(200, 3000, 30), np.sort(rng.uniform(200, 3000, size=37))]:
        K = np.unique(K)
        payoff = np.maximum(S_T[None, :] - K[:, None], 0.0)
        C = np.exp(-r * T) * payoff.mean(axis=1)
        Ki, d2 = second_diff_nonuniform(K, C)
        scale = max(np.max(np.abs(C)), 1.0)
        assert np.all(d2 >= -1e-12 * scale), f"min d2={d2.min()}"


# ------------------------------------------------------------------------- (f) metrics
def test_metrics_known_values():
    K = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    f_hat = np.array([1.0, 2.0, -1.0, 0.5, 0.0])
    f_true = np.array([1.0, 2.0, 1.0, 0.5, 0.0])
    mask = np.array([True, True, True, True, True])

    assert neg_point_frac(f_hat, mask) == pytest.approx(0.2)
    n_neg, n_tot = neg_count(f_hat, mask)
    assert (n_neg, n_tot) == (1, 5)

    nm = neg_mass(f_hat, K, mask)
    # negative region is a single point (K=2, f=-1); trapezoid of max(-f,0) over the whole
    # array with only one negative sample contributes via its neighbouring trapezoids.
    assert nm > 0.0

    rm = retained_mass(f_hat, K, mask)
    assert rm == pytest.approx(float(_trapz(f_hat, K)))

    err = rel_L1(f_hat, f_true, K, mask)
    assert err > 0.0


def test_metrics_reject_non_bool_mask():
    K = np.array([0.0, 1.0, 2.0])
    f = np.array([1.0, 2.0, 3.0])
    with pytest.raises(TypeError):
        neg_point_frac(f, np.array([1, 0, 1]))


def test_metrics_reject_all_false_mask():
    K = np.array([0.0, 1.0, 2.0])
    f = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        neg_point_frac(f, np.array([False, False, False]))


def test_metrics_reject_shape_mismatch():
    K = np.array([0.0, 1.0, 2.0])
    f = np.array([1.0, 2.0])
    mask = np.array([True, True, True])
    with pytest.raises(ValueError):
        neg_point_frac(f, mask)
    with pytest.raises(ValueError):
        rel_L1(f, K, K, mask)


# ------------------------------------------------------------------------- (g) nn_synth (skip if missing)
_MAIN_ASSETS_DEFAULT = ("/Users/ameirshaa/Dropbox/School/Graduate/CERN/Temp_Files/"
                         "Temp_Stuff/Git/LocalVolatility/Synthetic_Data_Tensorflow_Advanced")


def _synth_run_dir():
    assets_root = os.environ.get("LV_ASSETS", _MAIN_ASSETS_DEFAULT)
    return os.path.join(assets_root, "models", "runs", "synthetic_expk_nonconst_dupire")


@pytest.fixture(scope="module")
def synth_model():
    run_dir = _synth_run_dir()
    required = ["NN_phi_final.keras", "NN_eta_final.keras", "metadata.json"]
    if not all(os.path.exists(os.path.join(run_dir, f)) for f in required):
        pytest.skip(f"synthetic exp_k model assets not found under {run_dir}")
    import nn_synth
    return nn_synth.load_synth(run_dir)


def test_nn_synth_k0_boundary(synth_model):
    for T in [0.25, 0.5, 1.0]:
        C0 = synth_model.call(T, np.array([1e-3]))[0]
        rel_err = abs(C0 - synth_model.S0) / synth_model.S0
        assert rel_err < 1e-3, f"T={T}: C(0)={C0}, S0={synth_model.S0}"


def test_nn_synth_autodiff_matches_fd_on_call(synth_model):
    T = 0.5
    h = 5.0
    K = np.linspace(600.0, 2900.0, 200)
    d2_auto = synth_model.d2_autodiff(T, K)

    K_fd = np.concatenate([K - h, K, K + h])
    K_fd_sorted = np.unique(K_fd)
    C_fd = synth_model.call(T, K_fd_sorted)
    Ki, d2_fd_full = second_diff_nonuniform(K_fd_sorted, C_fd)
    # Interpolate the FD curve (computed on a merged, sorted grid) back onto K.
    d2_fd_on_K = np.interp(K, Ki, d2_fd_full)

    peak = max(np.max(np.abs(d2_auto)), np.max(np.abs(d2_fd_on_K)))
    rel_err = np.max(np.abs(d2_auto - d2_fd_on_K)) / peak
    assert rel_err < 1e-2, f"rel_err={rel_err}"


def test_rounding_bound_is_tight_worst_case():
    import numpy as np
    from derivs import rounding_bound, second_diff_nonuniform
    rng = np.random.default_rng(0)
    K = np.cumsum(rng.choice([50.0, 100.0, 200.0], size=40)) + 3000.0
    eps = 5e-4
    b = rounding_bound(K, eps)
    worst = eps * (-1.0) ** np.arange(K.size)          # alternating +-eps maximises |D^2 e|
    _, d2 = second_diff_nonuniform(K, worst)
    assert np.allclose(np.abs(d2), b, rtol=1e-12)
    for _ in range(200):
        e = rng.uniform(-eps, eps, K.size)
        assert np.all(np.abs(second_diff_nonuniform(K, e)[1]) <= b * (1 + 1e-12))


def test_pde_boundary_nodes_match_black_scholes():
    """Regression: the CN explicit half once dropped the C(T,0)=S0 neighbour, leaving a
    dK-independent price deficit (~-90 at T=0.5, S0=1000) at the first nodes."""
    import numpy as np
    from scipy.stats import norm
    from truth import dupire_pde_calls
    S0, r, sig, T = 1000.0, 0.04, 0.3, 0.5
    Kg, Cd = dupire_pde_calls(lambda t, K: np.full_like(K, sig), S0, r, [T], 6 * S0, 2.0, 500)
    K = Kg[1:30]
    d1 = (np.log(S0 / K) + (r + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
    bs = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sig * np.sqrt(T))
    assert np.max(np.abs(Cd[T][1:30] - bs)) < 1e-2


def test_pde_second_order_in_time_for_eq41():
    """Midpoint-in-time coefficients make CN second order for time-dependent local vol."""
    import numpy as np
    from truth import dupire_pde_calls, sigma_eq41
    S0, r, T = 1000.0, 0.04, 0.3
    sf = lambda t, K: sigma_eq41(t, K / S0, 0.1, 0.1, 0.1)
    C = {}
    for n in (60, 120, 240):
        Kg, Cd = dupire_pde_calls(sf, S0, r, [T], 4 * S0, 2.0, n)
        C[n] = Cd[T]
    m = (Kg > 500) & (Kg < 2000)
    e1 = np.max(np.abs(C[60] - C[120])[m])
    e2 = np.max(np.abs(C[120] - C[240])[m])
    assert e1 / e2 > 3.0, (e1, e2)          # ~4 for second order, ~2 for first order
