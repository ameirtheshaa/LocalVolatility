r"""Pure-numpy numerics for the price-curvature vs local-vol-SDE self-consistency figure.

No TensorFlow, no model, no file I/O: every function here takes arrays and returns arrays or
floats, so tests/test_selfconsistency_stats.py can check each one against a case with a
known answer.  pub_selfconsistency_compute.py supplies the model-side inputs.

The two routes being compared
    A  f_A(K) = e^{r tau} d2C_NN/dK2           a CURVE on a strike grid
    B  S_tau from Euler paths under sigma_NN   a SAMPLE
so every comparison here is curve-vs-sample (one-sample KS) or sample-vs-sample (the noise
floor).  KS is evaluated EXACTLY at the sample jump points, not on the strike grid: on the
7 Aug grid (dK = 2.5) the analytic CDF moves by up to ~2e-3 per cell, the same order as the
statistic being measured, so a grid-sampled sup would be quietly biased low.

Antithetic sampling.  forward_test._dW mirrors the first M/2 paths into the second M/2, so the
two halves of one run are NOT independent.  Anything that needs an independent replicate
(SE bands, the KS noise floor) takes it from independent SEEDS, never from half-splits.
"""
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------- densities / CDFs --
def cumtrapz0(f, K):
    """Cumulative trapezoid integral of f on K, starting at 0."""
    f, K = np.asarray(f, float), np.asarray(K, float)
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(K))])


def cdf_from_density(f, K, clip=True):
    """CDF on K of a density curve: negatives clipped (by default), then normalised to F[-1]=1.

    Normalising on the grid is only honest when the grid retains ~all the mass; check that
    with retained_mass() -- this function does not.
    """
    f = np.maximum(np.asarray(f, float), 0.0) if clip else np.asarray(f, float)
    F = cumtrapz0(f, K)
    if not F[-1] > 0:
        raise ValueError("density integrates to <= 0 on the grid")
    return F / F[-1]


def retained_mass(f_raw, K, lo=None, hi=None):
    """Mass bookkeeping for an UNCLIPPED density on grid K.

    mass       raw integral over the whole grid (the "retained mass")
    mass_clip  integral after clipping negatives
    neg_mass   mass_clip - mass (>= 0): the mass carried by negative lobes
    mass_in    raw integral over [lo, hi] (e.g. the trained strike range), if given
    """
    f = np.asarray(f_raw, float)
    K = np.asarray(K, float)
    out = dict(mass=float(_trapz(f, K)),
               mass_clip=float(_trapz(np.maximum(f, 0.0), K)))
    out["neg_mass"] = out["mass_clip"] - out["mass"]
    out["min_f"] = float(f.min())
    if lo is not None and hi is not None:
        m = (K >= lo) & (K <= hi)
        out["mass_in"] = float(_trapz(f[m], K[m]))
    return out


def empirical_cdf(S, K):
    """Right-continuous empirical CDF of sample S evaluated on K."""
    s = np.sort(np.asarray(S, float))
    return np.searchsorted(s, np.asarray(K, float), side="right") / s.size


# ---------------------------------------------------------------------- KS statistics --
def ks_curve_vs_sample(K, F, S, lo=None, hi=None):
    """sup_x |F(x) - F_n(x)| for a continuous CDF F (given on grid K, linearly interpolated)
    against the empirical CDF of S.  Exact: the sup of |F - F_n| is attained at a jump of F_n,
    where both one-sided limits are checked.

    lo, hi restrict the sup to x in [lo, hi] (e.g. the trained strike range).  Samples outside
    the grid are allowed: F is 0 below K[0] and 1 above K[-1].

    Returns (D, x_at).
    """
    s = np.sort(np.asarray(S, float))
    n = s.size
    Fs = np.interp(s, K, F, left=0.0, right=1.0)
    i = np.arange(1, n + 1)
    # at a jump, F_n goes from (i-1)/n to i/n -- ties are handled because the last copy of a
    # tied value carries the full upper limit, and every copy is checked against both limits.
    up = np.abs(i / n - Fs)
    dn = np.abs(Fs - (i - 1) / n)
    d = np.maximum(up, dn)
    if lo is not None or hi is not None:
        keep = np.ones(n, bool)
        if lo is not None:
            keep &= s >= lo
        if hi is not None:
            keep &= s <= hi
        if not keep.any():
            return 0.0, float("nan")
        d = np.where(keep, d, -1.0)
    j = int(np.argmax(d))
    return float(d[j]), float(s[j])


def ks_two_sample(a, b):
    """Exact two-sample KS statistic sup_x |F_a(x) - F_b(x)| and where it is attained."""
    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    x = np.concatenate([a, b])
    Fa = np.searchsorted(a, x, side="right") / a.size
    Fb = np.searchsorted(b, x, side="right") / b.size
    d = np.abs(Fa - Fb)
    j = int(np.argmax(d))
    return float(d[j]), float(x[j])


def loo_noise_floor(samples_by_seed):
    """KS-scale Monte Carlo noise floor from R independent runs of the SAME simulation.

    For each run r:  D_r = sup |F_r - Fbar_{-r}|, with Fbar_{-r} the pooled empirical CDF of
    the other R-1 runs.  Any bias common to all runs (discretisation, the model itself) is
    in both terms and cancels, leaving only sampling noise at the per-run size M.  The pool
    carries its own noise, var(Fbar_{-r}) = var(F_r)/(R-1), so D_r is rescaled by
    1/sqrt(1 + 1/(R-1)) to put it on the one-sample scale sup|F_r - F_true|.

    Because the runs use the production sampler (antithetic included), this is the noise
    floor of the statistic actually reported, not an i.i.d. idealisation.

    Returns the array of rescaled D_r (length R).
    """
    R = len(samples_by_seed)
    if R < 3:
        raise ValueError("need >= 3 independent runs")
    corr = 1.0 / np.sqrt(1.0 + 1.0 / (R - 1))
    out = []
    for r in range(R):
        pool = np.concatenate([s for q, s in enumerate(samples_by_seed) if q != r])
        out.append(ks_two_sample(samples_by_seed[r], pool)[0] * corr)
    return np.asarray(out)


def kolmogorov_iid(M, qs=(0.5, 0.95)):
    """Reference only: mean and quantiles of the one-sample KS statistic for M i.i.d. draws."""
    from scipy.stats import kstwo
    dist = kstwo(int(M))
    return dict(mean=float(dist.mean()), **{f"q{int(round(100 * q))}": float(dist.ppf(q))
                                            for q in qs})


# ------------------------------------------------------------------------ smoothing --
def kde_fixed(S, K, h):
    """Gaussian KDE of sample S on uniform grid K with FIXED absolute bandwidth h.

    Linear binning onto K followed by an exact Gaussian convolution: with dK << h the binning
    error is O((dK/h)^2) (dK=2.5, h~50 on the 7 Aug grid -> ~2e-3 relative), and it makes a
    40000-sample, 6000-point KDE cost milliseconds instead of a 2.4e8 kernel sum.  Samples
    outside the grid are dropped; their share is what kde_fixed(...).sum()*dK is short of 1.
    """
    K = np.asarray(K, float)
    dK = K[1] - K[0]
    if not np.allclose(np.diff(K), dK, rtol=1e-9, atol=1e-9 * abs(dK)):
        raise ValueError("kde_fixed needs a uniform grid")
    s = np.asarray(S, float)
    n = s.size
    u = (s - K[0]) / dK
    inside = (u >= 0) & (u <= K.size - 1)
    u = u[inside]
    i0 = np.minimum(np.floor(u).astype(int), K.size - 2)
    w1 = u - i0
    counts = np.bincount(i0, weights=1.0 - w1, minlength=K.size)
    counts += np.bincount(i0 + 1, weights=w1, minlength=K.size)
    half = int(np.ceil(8.0 * h / dK))
    x = np.arange(-half, half + 1) * dK
    ker = np.exp(-0.5 * (x / h) ** 2) / (np.sqrt(2.0 * np.pi) * h)
    return np.convolve(counts, ker, mode="same")[:K.size] / n


def smooth_curve(f, K, h):
    """Convolve a density CURVE on uniform grid K with the same Gaussian kernel kde_fixed uses.

    This is how route A is put on the same footing as the KDE of route B: identical kernel,
    applied to the exact curve (no sampling), so any remaining gap is not a smoothing artefact.
    """
    K = np.asarray(K, float)
    dK = K[1] - K[0]
    half = int(np.ceil(8.0 * h / dK))
    x = np.arange(-half, half + 1) * dK
    ker = np.exp(-0.5 * (x / h) ** 2) / (np.sqrt(2.0 * np.pi) * h)
    return np.convolve(np.asarray(f, float), ker, mode="same")[:K.size] * dK


def bandwidth(S):
    """The fixed bandwidth used for BOTH routes: sd(S) * n_eff^{-1/5}, n_eff = M/2.

    n_eff = M/2 because an antithetic run of M paths carries M/2 independent draws.
    Same rule as the original diagnostic, so the smoothing is unchanged.
    """
    S = np.asarray(S, float)
    return float(S.std(ddof=1)) * (S.size // 2) ** (-0.2)


def seed_spread(curves):
    """Across-seed mean and SD of a stack of per-seed curves (shape R x N).

    The SD is the uncertainty of ONE run at the production M -- i.e. the right band to draw
    around the production-seed curve.  (The SE of the R-seed mean would be SD/sqrt(R).)
    """
    c = np.asarray(curves, float)
    return c.mean(axis=0), c.std(axis=0, ddof=1)
