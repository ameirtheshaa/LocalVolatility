r"""Derivative transformations and density metrics shared by the three validation figures.

Three estimators are kept strictly apart throughout this package:

    (A) raw-quote FD   f_A(K_i) = e^{rT} D^2_K C_quotes(K_i)     -- discrete observations only
    (B) NN + autodiff  f_B(K)   = e^{rT} d^2 C_NN / dK^2         -- nested GradientTape
    (C) FD on NN       f_C(K)   = e^{rT} D^2_h C_NN(K)           -- same smooth function as (B)

A vs B tests calibration-before-differentiation; B vs C tests extraction only.

Everything here is plain numpy so it can be unit-tested without TensorFlow.
"""
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz


def second_diff_nonuniform(K, C):
    r"""Three-point second derivative on a (possibly) nonuniform strike ladder.

        D^2 C_i = 2/(h1+h2) * [ (C_{i+1}-C_i)/h2 - (C_i-C_{i-1})/h1 ],
        h1 = K_i - K_{i-1},  h2 = K_{i+1} - K_i.

    Exact for quadratics on any grid; second-order accurate on a uniform grid and first-order
    (O(h2-h1)) on a nonuniform one.  Returns (K_interior, D2) -- endpoints have no stencil.
    Strikes must be strictly increasing (duplicate strikes are an input error, not a zero-width
    stencil to be skipped silently).
    """
    K = np.asarray(K, dtype=float)
    C = np.asarray(C, dtype=float)
    if K.ndim != 1 or K.shape != C.shape:
        raise ValueError("K and C must be 1-D arrays of equal length")
    if K.size < 3:
        raise ValueError("need at least 3 strikes")
    if np.any(np.diff(K) <= 0):
        raise ValueError("strikes must be strictly increasing")
    h1 = K[1:-1] - K[:-2]
    h2 = K[2:] - K[1:-1]
    d2 = 2.0 / (h1 + h2) * ((C[2:] - C[1:-1]) / h2 - (C[1:-1] - C[:-2]) / h1)
    return K[1:-1], d2


def density_from_d2(d2, r, T):
    """Breeden-Litzenberger: f(K,T) = e^{rT} d^2C/dK^2 (C is the DISCOUNTED call price)."""
    return np.exp(r * T) * np.asarray(d2, dtype=float)


def jacobian_k_to_K(T, r, K_max, S0):
    r"""Factor converting d^2 phi~/dk~^2 into d^2 C/dK^2 for the pipeline's coordinates

        k~ = e^{-rT} K / K_max,   C = S0 * phi~   =>   d^2C/dK^2 = S0 (e^{-rT}/K_max)^2 d^2phi~/dk~^2
    """
    return S0 * (np.exp(-r * T) / K_max) ** 2


# ----------------------------------------------------------------------------- metrics --
# Every metric takes an explicit boolean `mask` selecting the points it is allowed to see.
# That forces the caller to state whether extrapolated strikes are in or out; there is no
# default that could silently mix an out-of-domain failure into an in-domain number.

def _masked(mask, *arrs):
    mask = np.asarray(mask)
    if mask.dtype != bool:
        raise TypeError("mask must be a boolean array")
    for a in arrs:
        if np.shape(a) != mask.shape:
            raise ValueError("mask and arrays must share a shape")
    if not mask.any():
        raise ValueError("mask selects no points")
    return [np.asarray(a, dtype=float)[mask] for a in arrs]


def in_domain_mask(K, K_lo, K_hi):
    K = np.asarray(K, dtype=float)
    return (K >= K_lo) & (K <= K_hi)


def rel_L1(f_hat, f_true, K, mask):
    r"""\int |f_hat - f_true| dK / \int f_true dK over the masked points (trapezoid in K)."""
    fh, ft, k = _masked(mask, f_hat, f_true, K)
    if k.size < 2:
        raise ValueError("need >= 2 points for a trapezoid")
    return float(_trapz(np.abs(fh - ft), k) / _trapz(ft, k))


def neg_point_frac(f, mask):
    (x,) = _masked(mask, f)
    return float(np.mean(x < 0))


def neg_count(f, mask):
    (x,) = _masked(mask, f)
    return int(np.sum(x < 0)), int(x.size)


def neg_mass(f, K, mask):
    r"""\int max(-f, 0) dK over the masked points."""
    x, k = _masked(mask, f, K)
    return float(_trapz(np.maximum(-x, 0.0), k))


def retained_mass(f, K, mask):
    r"""\int f dK (unclipped) over the masked points."""
    x, k = _masked(mask, f, K)
    return float(_trapz(x, k))


def rounding_bound(K, eps):
    r"""Worst-case |D^2 e_i| of `second_diff_nonuniform` when every price carries an error
    |e| <= eps (e.g. eps = 5e-4 for prices quoted to 3 decimals):

        |D^2 e_i| <= 2/(h1+h2) * (2 eps/h2 + 2 eps/h1) = 4 eps / (h1 h2).

    A raw-FD value with |D^2 C_i| below this bound is indistinguishable from zero given the
    quote precision; its sign carries no information.  Returns the bound at interior strikes.
    """
    K = np.asarray(K, dtype=float)
    h1 = K[1:-1] - K[:-2]
    h2 = K[2:] - K[1:-1]
    return 4.0 * eps / (h1 * h2)
