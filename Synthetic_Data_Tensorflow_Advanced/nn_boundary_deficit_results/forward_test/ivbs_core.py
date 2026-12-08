#!/usr/bin/env python3
r"""Pure numpy/scipy core for the market-reconstruction (Fig 7) and BS-benchmark (Fig 8)
figures.  Deliberately has NO TensorFlow import, so it is fast to unit-test
(tests/test_ivbs_core.py) and can be imported by the analysis script without paying the
TF-load cost a second time.

Conventions (shared with forward_test.py / d2surface.py, duplicated here rather than
imported so this module stays TF-free):
    S0 = 5752.51, r = 0.04, q = 0.  Forward F_T = S0 e^{rT}.
    Calls are quoted, so C(K,T) = e^{-rT} E[(S_T-K)^+] and the risk-neutral density on
    strikes is f(K) = e^{rT} d^2C/dK^2 (per unit K).

bs_call / implied_vol below are bit-for-bit the same formulas as forward_test.bs_call /
forward_test.implied_vol (branch-free BS price, Brent inversion) -- checked by
tests/test_ivbs_core.py against forward_test's own outputs when TF is available, and
kept here as an independent, TF-free copy so pub_ivbs_analysis.py never needs to import
TensorFlow.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ============================================================ Black-Scholes ====
def bs_call(S, K, tau, sig, r):
    """Black-Scholes call, q=0.  Branch-free: works for scalars and arrays alike."""
    S, K, tau, sig = np.broadcast_arrays(*(np.asarray(v, float) for v in (S, K, tau, sig)))
    v = np.where((sig > 0) & (tau > 0), sig * np.sqrt(np.maximum(tau, 0.0)), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * tau) / v
        bs = S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d1 - v)
    intrinsic = np.maximum(S - K * np.exp(-r * tau), 0.0)
    return np.where(np.isfinite(bs), bs, intrinsic)


def bs_vega(S, K, tau, sig, r):
    """Analytic BS vega = S sqrt(tau) phi(d1) (per unit vol, e.g. dC for d_sigma=1)."""
    S, K, tau, sig = (np.asarray(v, float) for v in (S, K, tau, sig))
    v = sig * np.sqrt(tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * tau) / v
    return S * np.sqrt(tau) * norm.pdf(d1)


def bs_dCdK(S, K, tau, sig, r):
    """Analytic dC/dK = -e^{-r tau} N(d2).  Used only by the tests as an independent
    check of upper_tail_price / mass_diagnostics against a closed form."""
    S, K, tau, sig = (np.asarray(v, float) for v in (S, K, tau, sig))
    v = sig * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * tau) / v
    d2 = d1 - v
    return -np.exp(-r * tau) * norm.cdf(d2)


def implied_vol(P, S, K, tau, r):
    """Brent inversion of bs_call.  NaN when the quote sits outside no-arbitrage bounds.

    Identical logic to forward_test.implied_vol (same bracket, same tolerances); kept
    as a separate scalar routine here so this module needs no TensorFlow import.
    """
    lo = max(S - K * np.exp(-r * tau), 0.0)
    if not (lo + 1e-8 < P < S - 1e-8):
        return np.nan
    f = lambda s: float(bs_call(S, K, tau, s, r)) - P
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-10, maxiter=200)
    except ValueError:
        return np.nan


def implied_vol_array(P, S, K, tau, r):
    P, S, K, tau = (np.atleast_1d(np.asarray(v, float)) for v in (P, S, K, tau))
    P, S, K, tau = np.broadcast_arrays(P, S, K, tau)
    return np.array([implied_vol(p, s, k, t, r) for p, s, k, t in
                      zip(P.ravel(), S.ravel(), K.ravel(), tau.ravel())]).reshape(P.shape)


# ================================================== call reconstruction ====
def reconstruct_calls(K_grid, f, T, r, strikes):
    r"""C_f(K_i) = e^{-rT} \int_{K_i}^{U} (S-K_i) f(S) dS, by trapezoid on K_grid.

    This is the TRUNCATED, RAW integral -- exactly what the grid supports, with no
    tail correction and no renormalisation.  It is reported as the primary
    reconstruction; upper_tail_price() below is the (separately labelled) correction
    for the mass beyond U = K_grid[-1].

    K_grid must be sorted ascending. For each strike K_i (K_i must lie within
    [K_grid[0], K_grid[-1]) for the integral to include any interior points), the
    integrand (S-K_i) f(S) is evaluated at K_i itself (where it is exactly zero) and
    at every grid node strictly above K_i, then integrated by the trapezoid rule on
    that node set -- so the result is a genuine Riemann-sum limit as the grid is
    refined, not an ad hoc interpolation.
    """
    K_grid = np.asarray(K_grid, float)
    f = np.asarray(f, float)
    U = K_grid[-1]
    out = np.empty(len(np.atleast_1d(strikes)), dtype=float)
    for i, Ki in enumerate(np.atleast_1d(strikes).astype(float)):
        mask = K_grid > Ki
        nodes = np.concatenate([[Ki], K_grid[mask]])
        vals = np.concatenate([[0.0], (K_grid[mask] - Ki) * f[mask]])
        out[i] = np.exp(-r * T) * float(_trapz(vals, nodes))
    return out if np.ndim(strikes) else float(out[0])


def upper_tail_price(C_U, dCdK_U, U, K_i, T, r):
    r"""Analytic price contribution from S > U = K_grid[-1], NEVER added silently.

    Derivation (integration by parts on C(K) = e^{-rT} E[(S-K)^+]):
        \int_U^\infty (S-K_i) f(S) dS
            = \int_U^\infty (S-U) f(S) dS + (U-K_i) \int_U^\infty f(S) dS
            = e^{rT} C(U) + (U-K_i) * (-e^{rT} dC/dK|_U)
    so, after re-applying the e^{-rT} discount,
        tail price = C(U) + (U - K_i) * (-dC/dK|_U).
    T, r are accepted for API symmetry with reconstruct_calls/mass_diagnostics; the
    discount factor cancels out of the algebra above and does not appear explicitly.
    """
    return C_U + (np.asarray(U, float) - np.asarray(K_i, float)) * (-np.asarray(dCdK_U, float))


def mass_diagnostics(K, f, r=None, T=None, dCdK_hi=None, dCdK_lo=None):
    r"""Retained mass, negative-density mass, and (if the boundary slopes are
    supplied) the missing tail mass on either side of the grid.

    - mass: raw trapezoid \int f dK on the grid (no clipping).
    - neg_mass / neg_frac: the mass and point-fraction where f < 0 -- reported, never
      silently clipped away (HARD RULE: primary results are never renormalised).
    - missing_upper_tail = e^{rT}(-dC/dK)|_U = \int_U^\infty f dS (exact identity;
      needs dCdK_hi, r, T).
    - missing_lower_tail = 1 - e^{rT}(-dC/dK)|_L (needs dCdK_lo, r, T; assumes the
      TRUE density integrates to 1 over (0,\infty) -- exact for the analytic
      lognormal test fixture, approximate for the NN density since its own total
      mass is only known up to the retained-mass diagnostic itself).
    """
    K = np.asarray(K, float)
    f = np.asarray(f, float)
    mass = float(_trapz(f, K))
    fneg = np.where(f < 0.0, f, 0.0)
    out = dict(mass=mass, neg_mass=float(_trapz(fneg, K)),
               neg_frac=float(np.mean(f < 0.0)), min_f=float(f.min()))
    if dCdK_hi is not None and r is not None and T is not None:
        out["missing_upper_tail"] = float(-np.exp(r * T) * dCdK_hi)
    if dCdK_lo is not None and r is not None and T is not None:
        mass_above_lo = float(-np.exp(r * T) * dCdK_lo)
        out["missing_lower_tail"] = 1.0 - mass_above_lo
    return out


# ======================================================= ATM-forward vol ====
def atm_forward_vol(K_quotes, iv_quotes, F):
    """Linear interpolation of the market IV in x = log(K/F) between the two quoted
    strikes bracketing x = 0 (i.e. K = F).  Returns (sigma_atm, info) with info
    carrying the bracketing strikes and an `extrapolated` flag: True when F lies
    outside the quoted range, in which case the nearest-strike IV is used instead
    and the flag records that fallback.
    """
    K_quotes = np.asarray(K_quotes, float)
    iv_quotes = np.asarray(iv_quotes, float)
    order = np.argsort(K_quotes)
    K_quotes, iv_quotes = K_quotes[order], iv_quotes[order]
    x = np.log(K_quotes / F)

    if x[0] > 0 or x[-1] < 0:
        # F outside the quoted range: fall back to the nearest strike.
        j = int(np.argmin(np.abs(x)))
        return float(iv_quotes[j]), dict(extrapolated=True, K_lo=float(K_quotes[j]),
                                          K_hi=float(K_quotes[j]), iv_lo=float(iv_quotes[j]),
                                          iv_hi=float(iv_quotes[j]))
    i = int(np.searchsorted(x, 0.0))
    if x[i] == 0.0:
        return float(iv_quotes[i]), dict(extrapolated=False, K_lo=float(K_quotes[i]),
                                          K_hi=float(K_quotes[i]), iv_lo=float(iv_quotes[i]),
                                          iv_hi=float(iv_quotes[i]))
    i0, i1 = i - 1, i
    x0, x1 = x[i0], x[i1]
    w = -x0 / (x1 - x0)          # x=0 sits a fraction w of the way from x0 to x1
    sigma = float((1 - w) * iv_quotes[i0] + w * iv_quotes[i1])
    return sigma, dict(extrapolated=False, K_lo=float(K_quotes[i0]), K_hi=float(K_quotes[i1]),
                        iv_lo=float(iv_quotes[i0]), iv_hi=float(iv_quotes[i1]))


# =========================================================== lognormal ====
def lognormal_pdf(S, F, sigma, T):
    """f(S) with log S ~ N(log F - sigma^2 T/2, sigma^2 T); this is exactly the
    Black-Scholes risk-neutral density of S_T under a forward F and flat vol sigma:
    E[S] = F, and C_BS(K) = e^{-rT} E[(S-K)^+] reproduces bs_call(F e^{-rT}... )."""
    S = np.asarray(S, float)
    v2 = sigma ** 2 * T
    mu = np.log(F) - 0.5 * v2
    out = np.zeros_like(S)
    pos = S > 0
    out[pos] = np.exp(-0.5 * (np.log(S[pos]) - mu) ** 2 / v2) / (S[pos] * np.sqrt(2 * np.pi * v2))
    return out


def lognormal_quantile(p, F, sigma, T):
    v2 = sigma ** 2 * T
    mu = np.log(F) - 0.5 * v2
    return np.exp(mu + norm.ppf(p) * np.sqrt(v2))


def lognormal_moments(F, sigma, T):
    """Analytic (mean, sd, skew) of the above lognormal -- for cross-checks."""
    v2 = sigma ** 2 * T
    mean = F
    var = F ** 2 * (np.exp(v2) - 1.0)
    skew = (np.exp(v2) + 2.0) * np.sqrt(np.exp(v2) - 1.0)
    return float(mean), float(np.sqrt(var)), float(skew)


# ============================================================== moments ====
def moments(S, f, quantiles=(0.05, 0.50, 0.95), split_below=None):
    """(mean, sd, skew, quantiles) of f over S by RAW trapezoid integration.

    The mean/variance/skew are mass-normalised (divided by \\int f dS) because a
    probability-weighted moment is only meaningful that way -- this is a property of
    the *statistic*, not a renormalisation of f itself, and the realised mass is
    returned alongside so a reader can see how far from 1 it was.

    ALSO returns `bowley_skew` = (q95+q05-2*q50)/(q95-q05), the quantile
    (Bowley-type) skewness from the SAME three quantiles this function already
    computes. Unlike the central-moment `skew` above, it is bounded, robust to a
    small amount of mass sitting anywhere outside the quantile window, and does not
    flip sign because of a compensating positive/negative pair of far-tail lobes --
    exactly the failure mode `skew` has on the full support here (see
    docs/FORWARD_DENSITY_IV_BS.md). `quantiles` MUST include the values used for
    `bowley_skew` (0.05, 0.50, 0.95 by default) for it to be computed; otherwise it
    is NaN.

    `split_below`, if given, additionally reports what fraction of the (raw,
    mass-normalised) THIRD CENTRAL MOMENT integral comes from S < split_below --
    i.e. how much of `skew` is being set by that region. A large-magnitude or
    sign-flipping fraction is the signature of a moment contaminated by
    extrapolation outside a trained/quoted region, which is exactly the diagnostic
    this field exists for.
    """
    S = np.asarray(S, float)
    f = np.asarray(f, float)
    mass = float(_trapz(f, S))
    w = f / mass
    mean = float(_trapz(S * w, S))
    var = float(_trapz((S - mean) ** 2 * w, S))
    sd = float(np.sqrt(max(var, 0.0)))
    skew = float(_trapz(((S - mean) / sd) ** 3 * w, S)) if sd > 0 else float("nan")
    cdf = np.concatenate([[0.0], cumulative_trapezoid(w, S)])
    cdf = cdf / cdf[-1]
    qs = {float(p): float(np.interp(p, cdf, S)) for p in quantiles}
    bowley = float("nan")
    if 0.05 in qs and 0.5 in qs and 0.95 in qs and (qs[0.95] - qs[0.05]) != 0:
        bowley = (qs[0.95] + qs[0.05] - 2 * qs[0.5]) / (qs[0.95] - qs[0.05])
    out = dict(mass=mass, mean=mean, sd=sd, skew=skew, bowley_skew=bowley, quantiles=qs)
    if split_below is not None and sd > 0:
        z3 = ((S - mean) / sd) ** 3 * w
        cum3 = np.concatenate([[0.0], cumulative_trapezoid(z3, S)])
        total3 = cum3[-1]                      # == skew, by construction
        below3 = float(np.interp(split_below, S, cum3))
        out["split_below"] = float(split_below)
        out["skew_frac_below_split"] = float(below3 / total3) if total3 != 0 else float("nan")
    return out


def tail_probs(S, f, F, alphas=(0.8, 1.2), support=None):
    """Q(S < alpha F) and Q(S > alpha F) by mass-normalised grid CDF, for each alpha.

    `support` = (lo, hi), the reliable strike band; if alpha*F falls outside it the
    entry is flagged unreliable=True rather than silently reported.
    """
    S = np.asarray(S, float)
    f = np.asarray(f, float)
    mass = float(_trapz(f, S))
    w = f / mass
    cdf = np.concatenate([[0.0], cumulative_trapezoid(w, S)])
    cdf = cdf / cdf[-1]
    out = {}
    for a in alphas:
        thr = a * F
        reliable = True if support is None else (support[0] <= thr <= support[1])
        q_below = float(np.interp(thr, S, cdf))
        out[float(a)] = dict(threshold=float(thr), Q_below=q_below,
                              Q_above=1.0 - q_below, reliable=bool(reliable))
    return out


def jacobian_gK_to_gx(K, f):
    """g(x) = f(K) K,  x = log K  (log-moneyness density from the strike density).
    Returns (x, g).  \\int g dx must equal \\int f dK (Jacobian check)."""
    K = np.asarray(K, float)
    f = np.asarray(f, float)
    x = np.log(K)
    g = f * K
    return x, g
