#!/usr/bin/env python3
r"""Compute pass for the single publication figure: realised DAX vs option-implied
densities (qualitative skew check).

WHAT THIS DOES AND DOES NOT CLAIM.  It supports one modest, qualitative claim: the
realised DAX path (P measure, 2001-08-07 -> 2002-11-01) and the 7 August 2001
option-implied risk-neutral densities (Q measure, one per quoted maturity) are BOTH
negatively skewed.  It is not a validation, not a hypothesis test, and not a claim
that the P path "should" look like any one Q density -- the two mismatches (P vs Q,
and a multi-time occupation path vs a single-maturity terminal density) stay explicit
throughout, in the JSON and in the manuscript text built from it.

WHERE THE NUMBERS COME FROM.  Everything model-side is read through d2surface.py
(D2), which is itself the audited, single source of truth for how the pipeline turns
network weights into a strike density (nested-tape autodiff, never MC, never a local
re-implementation of the exp_k ansatz).  This script adds no density-side computation
of its own: it only calls D2.load / D2.grid / D2.density / D2.d2_fd / D2.exact_moments
/ D2.mass_table / D2.quantile_sample and post-processes what they return.  The
realised side is read through realised.py (RL), the P-measure sibling.

STANDARDISATION IS LOCATION/SCALE ONLY.  The realised series is standardised by its
own sample mean and sd (ddof=1) -- see std().  The NN density is standardised by the
mean and sd of its OWN clipped, renormalised mass (D2.exact_moments, which integrates
max(f, 0) exactly the way the pipeline's own moment code does), not by a discounted
quantile sample.  A discounted quantile sample IS still computed as an independent
cross-check (the historical convention), because discounting a fixed-T sample by a
single scalar exp(-rT) cannot change its standardised skew (skew is scale/location
invariant) -- so the two conventions had better agree, and checking that they do is
itself informative.

NO MC, NO KDE ON THE MODEL SIDE.  The five Q curves are analytic: g(z) = sigma * f(mu
+ sigma*z), evaluated by linear interpolation of the RAW (unclipped) density onto a
z-grid.  The 20k Blom quantile-sample skew is kept only as a cross-check against the
quadrature skew, per the plan; it never enters the plotted curve.

Run (needs TensorFlow, no MC, ~5 autodiff evaluations on 5961 points -- well under a
minute):
    FWD_MODELS=<main>/.../dax_expk/models FWD_DATA=<main>/.../dax_expk/data \
        /opt/anaconda3/bin/python pubfig_realised_compute.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm
from scipy.stats import skew as sk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import d2surface as D2          # noqa: E402
import forward_test as FT       # noqa: E402
import realised as RL           # noqa: E402

_trapz = getattr(np, "trapezoid", None) or np.trapz

OUT_NPZ = os.path.join(HERE, "pubfig_realised_data.npz")
OUT_JSON = os.path.join(HERE, "pubfig_realised_stats.json")

# -------------------------------------------------------------- realised window --
START, N_DAYS = "2001-08-07", 316
RATE_PRIMARY = 0.045            # Nicolas's convention -- the primary realised statistic
RATE_SENS = 0.04                # sensitivity: the model's own risk-free rate
TRADING_DAYS = 252.0

# ------------------------------------------------------------------- NN side --
N_Q = 20000                     # Blom quantile-sample cross-check, historical convention
K_TRAIN_LO, K_TRAIN_HI = 3600.0, 10000.0   # the calibrated quote domain
K_LO_SENS = 1000.0              # sensitivity grid edge

# Display/evaluation grid for the REALISED KDE robustness curves only (unrelated to
# the analytic Q densities, which use their own native z-grid -- see the per-tau loop).
ZG_LO, ZG_HI, N_ZG = -4.5, 4.5, 900

# copied verbatim from pub_realised.py (not imported -- that module pulls in
# pubstyle/matplotlib, which this compute step has no business depending on)
def kde_fixed(x, grid, h):
    """KDE at a prescribed bandwidth, pre-shrunk so the drawn curve has s.d. exactly 1."""
    xs = np.asarray(x, float) / np.sqrt(1.0 + h ** 2)
    k = gaussian_kde(xs)
    k.set_bandwidth(bw_method=h / xs.std(ddof=1))
    return k(grid)


def nq(x):
    """Normal-quantile transform of the empirical CDF at Blom positions.  No bandwidth."""
    xs = np.sort(np.asarray(x, float))
    n = xs.size
    return xs, norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))


def std(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=1)


def moments_on_grid(x, w):
    """(mean, sd, skew) of the density w(x) by direct quadrature.  w need not be
    pre-normalised."""
    wn = w / _trapz(w, x)
    m = float(_trapz(x * wn, x))
    sd = float(np.sqrt(_trapz((x - m) ** 2 * wn, x)))
    z = (x - m) / sd
    return m, sd, float(_trapz(z ** 3 * wn, x))


def weighted_skew(centers, weights):
    """Skew of a binned distribution: centers weighted by (nonnegative) weights."""
    w = np.asarray(weights, float)
    x = np.asarray(centers, float)
    wn = w / w.sum()
    m = float(np.sum(x * wn))
    sd = float(np.sqrt(np.sum((x - m) ** 2 * wn)))
    return float(np.sum(((x - m) / sd) ** 3 * wn))


def main():
    t0 = time.time()
    checks = {}
    stats = {}
    arr = {}

    # ============================================================ realised (P) --
    c = RL.load_dax()
    RL.assert_same_index(c)
    w = c.loc[pd.Timestamp(START):].iloc[:N_DAYS]
    assert len(w) == N_DAYS, f"only {len(w)} closes from {START}, need {N_DAYS}"
    assert not w.isna().any(), "NaNs in the realised window"
    S0_series = float(c.loc[pd.Timestamp(START)])
    assert abs(S0_series - 5752.51) < 0.01, f"7 Aug close {S0_series} != S0 5752.51"

    dates = [str(d.date()) for d in w.index]
    closes = w.to_numpy(float)
    i_arr = np.arange(N_DAYS)

    dfac_primary = np.exp(-RATE_PRIMARY * i_arr / TRADING_DAYS)
    disc_primary = closes * dfac_primary
    z_his = std(disc_primary)
    skew_his_primary = float(sk(z_his))

    skew_his_undiscounted = float(sk(std(closes)))
    dfac_sens = np.exp(-RATE_SENS * i_arr / TRADING_DAYS)
    skew_his_r04 = float(sk(std(closes * dfac_sens)))

    autocorr1 = float(np.corrcoef(z_his[:-1], z_his[1:])[0, 1])

    checks["check1_series_identity"] = dict(
        source="^GDAXI Close, tracked CSV (dax_gdaxi_close.csv)",
        window_start=dates[0], window_end=dates[-1], n=len(w),
        S_first=float(closes[0]), S_last=float(closes[-1]),
        S0_expected=5752.51, S0_got=S0_series, no_nans=True,
        window_start_expected="2001-08-07", window_end_expected="2002-11-01",
    )
    assert dates[0] == "2001-08-07" and dates[-1] == "2002-11-01", (
        f"window {dates[0]} -> {dates[-1]} != expected 2001-08-07 -> 2002-11-01")

    checks["check2_occupation_sample"] = dict(
        note=("the realised sample is ONE ordered path in time, not i.i.d. draws; "
              "it is an occupation sample, kept in date order in the bundle"),
        lag1_autocorr=autocorr1,
    )

    stats["realised"] = dict(
        start=dates[0], end=dates[-1], n=len(w),
        rate_primary=RATE_PRIMARY,
        skew_primary_discounted=skew_his_primary,
        sensitivity=dict(undiscounted=skew_his_undiscounted,
                         discounted_r04=skew_his_r04),
        lag1_autocorr=autocorr1,
    )
    print(f"[realised] {dates[0]} -> {dates[-1]}  n={len(w)}  "
          f"skew(disc 0.045)={skew_his_primary:+.4f}  "
          f"skew(undisc)={skew_his_undiscounted:+.4f}  "
          f"skew(disc 0.04)={skew_his_r04:+.4f}")

    # ============================================================ NN model (Q) --
    phi, eta, S0, Tmax, taus = D2.load()
    K = D2.grid()
    taus = [float(t) for t in taus]

    model_dir = os.path.join(FT.MODELS, FT.DAYS[D2.DAY]["model"])
    meta = json.load(open(os.path.join(model_dir, "metadata.json")))
    weight_path = os.path.join(model_dir, "NN_phi_final.keras")
    sha256 = hashlib.sha256(open(weight_path, "rb").read()).hexdigest()

    assert FT.DAYS[D2.DAY]["date"] == "2001-08-07"
    assert meta["config"]["S0"] == 5752.51
    assert meta["config"]["K_max"] == 10000.0
    assert abs(meta["config"]["T_max"] - 0.871) < 1e-9

    checks["check3_single_load"] = dict(
        date=FT.DAYS[D2.DAY]["date"], S0=meta["config"]["S0"], r=FT.R,
        K_max=meta["config"]["K_max"], T_max=meta["config"]["T_max"],
        weight_file="NN_phi_final.keras", weight_sha256=sha256,
        taus=taus,
    )
    print(f"[model] nbexpk7  S0={S0}  Tmax={Tmax}  r={FT.R}  taus={taus}")
    print(f"  weight sha256 = {sha256}")

    # autodiff vs FD, core-region max relative difference (independent confirmation)
    core_diffs = {}
    for T in taus:
        an = D2.d2_autodiff(phi, S0, Tmax, T, K)
        fd = D2.d2_fd(phi, S0, Tmax, T, K, D2.H_FD)
        pk = float(np.max(np.abs(an)))
        core = np.abs(an) >= 0.01 * pk
        rel = np.abs(fd[core] - an[core]) / np.abs(an[core])
        core_diffs[f"{T:.3f}"] = float(rel.max())
    checks["check4_autodiff_vs_fd"] = dict(
        per_tau_max_rel_core=core_diffs,
        max_over_all=float(max(core_diffs.values())),
    )
    print(f"  autodiff vs FD, core max rel diff: {max(core_diffs.values()):.2e}")

    # retained/negative mass and martingale check, straight from d2surface's own
    # audited helper -- no local re-implementation
    mass_rows = D2.mass_table(phi, S0, Tmax, taus, K)
    D2.print_mass_table(mass_rows)

    martingale = []
    prev_mean = -np.inf
    for r in mass_rows:
        martingale.append(dict(tau=r["tau"], mean=r["mean"], fwd=r["fwd"],
                               fwd_err_pct=r["fwd_err_pct"]))
        assert r["mean"] > prev_mean, "martingale mean did not increase with tau"
        prev_mean = r["mean"]
    checks["check5_martingale_mean"] = dict(
        rows=martingale,
        note="E[K] under f increases with tau, tracking S0*exp(r*tau) forward",
    )

    neg_mass_all = [r["mass_clip"] - r["mass"] for r in mass_rows]  # magnitude, >=0
    worst_neg = max(neg_mass_all)
    checks["check8_negative_mass"] = dict(
        per_tau=dict(zip([f"{t:.3f}" for t in taus], neg_mass_all)),
        worst=worst_neg, threshold=1e-3,
    )
    if worst_neg > 1e-3:
        raise SystemExit(
            f"STOP: negative mass {worst_neg:.2e} exceeds 1e-3 at some maturity; "
            "refusing to paper over it. See checks['check8_negative_mass'].")
    print(f"  worst negative mass across maturities: {worst_neg:.2e} (OK, < 1e-3)")

    # ---------------------------------------------------------- per-tau densities --
    # NATIVE z-grid per maturity: z_tau = (K - mu_tau) / sd_tau, applied to the SAME
    # K array at the SAME indices.  Because K is uniformly spaced and mu/sd are just
    # constants, this is an exact affine relabelling of the comparison grid, not a
    # resampling -- g_tau = sd_tau * f(K) at those same indices reproduces
    # D2.exact_moments' own skew to float precision, with no interpolation error and
    # no need to decide how far out a fixed z-window should reach (a fixed window
    # wide enough for the long maturities is nowhere near wide enough for the short
    # ones, whose K-grid in standardised units runs out past z=+20 because K_HI=15000
    # is many sigmas above the mean when sigma is small). This is also exactly what
    # the render script re-derives from mu/sd/K/raw_f to check the canvas against the
    # JSON, so the two can never silently disagree about which z-grid was meant.
    raw_f_all = []
    z_all, g_all = [], []
    mu_list, sd_list = [], []
    skew_quad, skew_quant, skew_trunc, skew_klo1000 = [], [], [], []
    mass_outside_list, integral_g_list = [], []
    mean_check_list, sd_check_list = [], []

    mask_in = (K >= K_TRAIN_LO) & (K <= K_TRAIN_HI)   # same K-window for every tau

    for T in taus:
        f = D2.density(phi, S0, Tmax, T, K)          # raw, unclipped -- the diagnostic curve
        fc = np.maximum(f, 0.0)
        m_clip = float(_trapz(fc, K))

        # mu, sigma by quadrature of max(f,0), renormalised -- exactly D2.exact_moments
        mu_q, sd_q, skew_q, _ = D2.exact_moments(phi, S0, Tmax, T, K, space="level")
        mu_list.append(mu_q)
        sd_list.append(sd_q)
        skew_quad.append(skew_q)

        # g(z) = sigma * f(mu + sigma*z) on the native grid -- analytic, no KDE, no MC.
        # f HERE means the same max(f,0)-renormalised density that mu/sigma themselves
        # come from (fn = fc / m_clip), not the raw signed d2C/dK2: the raw curve carries
        # a well-documented float32 artifact -- a tiny (<0.08% of mass) but very FAR-OUT
        # negative bump at K in [137, 932], i.e. z below -11 for the shortest maturity --
        # that check8 already prices into "negative mass" and stops the run on if it ever
        # grows past 1e-3.  Feeding that raw signed curve into z^2/z^3-weighted moments
        # blows their far-tail weighting out of proportion to its actual (tiny) mass, so
        # the plotted, standardised Q density uses the clipped, renormalised density like
        # every other moment in this script, keeping the JSON and the canvas consistent.
        fn = fc / m_clip
        z_tau = (K - mu_q) / sd_q
        g = sd_q * fn
        z_all.append(z_tau)
        g_all.append(g)
        raw_f_all.append(f)

        ig = float(_trapz(g, z_tau))
        integral_g_list.append(ig)
        assert ig >= 0.995, f"tau={T}: integral of g over the comparison grid = {ig:.4f} < 0.995"

        # mass outside the calibrated quote domain [3600, 10000]
        mass_in = float(_trapz(fc[mask_in], K[mask_in]))
        mass_outside_list.append(1.0 - mass_in / m_clip)

        # independent mean/sd check on g itself (uses RAW f, so a tiny deviation from
        # exactly 0/1 is expected and is itself a report of how much the negative
        # excursions move the first two moments)
        m1 = float(_trapz(z_tau * g, z_tau)) / ig
        m2 = float(_trapz((z_tau - m1) ** 2 * g, z_tau)) / ig
        mean_check_list.append(m1)
        sd_check_list.append(float(np.sqrt(m2)))
        assert abs(m1) < 0.02, f"tau={T}: g(z) mean {m1:.4f} not ~0"
        assert abs(np.sqrt(m2) - 1.0) < 0.02, f"tau={T}: g(z) sd {np.sqrt(m2):.4f} not ~1"

        # cross-check: 20k Blom quantile sample, historical convention
        q = D2.quantile_sample(phi, S0, Tmax, T, n=N_Q, K=K)
        skew_quant.append(float(sk(std(q))))

        # sensitivity: truncated to the calibrated domain, renormalised
        Kt, ft = K[mask_in], fc[mask_in]
        _, _, sk_t = moments_on_grid(Kt, ft)
        skew_trunc.append(sk_t)

        # sensitivity: K_lo = 1000 (wider low edge than the calibrated domain, narrower
        # than the full comparison grid)
        Kv = np.linspace(K_LO_SENS, D2.K_HI, D2.N_K)
        _, _, sk_v, _ = D2.exact_moments(phi, S0, Tmax, T, Kv, space="level")
        skew_klo1000.append(sk_v)

    arr.update(K=K, taus=np.array(taus), raw_f=np.array(raw_f_all),
               z=np.array(z_all), g=np.array(g_all), mask_in_domain=mask_in,
               realised_dates=np.array(dates), realised_closes=closes, z_his=z_his)

    stats["per_tau"] = [dict(
        tau=taus[j], mu=mu_list[j], sd=sd_list[j],
        skew_quadrature=skew_quad[j], skew_quantile_20k=skew_quant[j],
        skew_truncated_domain=skew_trunc[j], skew_klo_1000=skew_klo1000[j],
        mass_outside_domain=mass_outside_list[j], integral_g=integral_g_list[j],
        neg_mass=neg_mass_all[j],
    ) for j in range(len(taus))]

    checks["check6_standardisation"] = dict(
        realised=dict(mean=float(z_his.mean()), sd=float(z_his.std(ddof=1))),
        per_tau_g=[dict(tau=taus[j], mean=mean_check_list[j], sd=sd_check_list[j])
                   for j in range(len(taus))],
    )
    checks["check7_integral_g"] = dict(
        per_tau=dict(zip([f"{t:.3f}" for t in taus], integral_g_list)),
        threshold=0.995,
    )

    print("\nper-tau skew (quadrature / 20k-quantile / truncated-domain / K_lo=1000):")
    for j, T in enumerate(taus):
        print(f"  tau={T:5.3f}  {skew_quad[j]:+.4f} / {skew_quant[j]:+.4f} / "
              f"{skew_trunc[j]:+.4f} / {skew_klo1000[j]:+.4f}   "
              f"mass_outside={100*mass_outside_list[j]:.3f}%  "
              f"int(g)={integral_g_list[j]:.5f}")

    # ---------------------------------------------------- KDE robustness (realised) --
    zg = np.linspace(ZG_LO, ZG_HI, N_ZG)
    base_scott = float(gaussian_kde(z_his).factor)
    base_silverman = float(gaussian_kde(z_his, bw_method="silverman").factor)
    kde_factors = dict(half_scott=0.5 * base_scott, scott=base_scott,
                       double_scott=2.0 * base_scott, silverman=base_silverman)
    kde_rows = {}
    for name, h in kde_factors.items():
        curve = kde_fixed(z_his, zg, h)
        m1, sd1, sk1 = moments_on_grid(zg, curve)
        mode_z = float(zg[np.argmax(curve)])
        kde_rows[name] = dict(bandwidth=h, skew=sk1, mode=mode_z)
        assert sk1 < 0.0, f"KDE({name}) skew {sk1:.4f} not negative"
        assert mode_z > 0.0, f"KDE({name}) mode {mode_z:.4f} not > 0"
    checks["check9_kde_robustness"] = kde_rows
    print("\nKDE robustness (realised curve): "
          + ", ".join(f"{k}: skew={v['skew']:+.3f} mode={v['mode']:+.3f}"
                       for k, v in kde_rows.items()))

    # -------------------------------------------------- histogram robustness (realised) --
    hist_rows = {}
    for nb in (20, 30, 42, 60):
        counts, edges = np.histogram(z_his, bins=nb)
        centers = 0.5 * (edges[:-1] + edges[1:])
        sk_h = weighted_skew(centers, counts)
        hist_rows[str(nb)] = sk_h
        assert sk_h < 0.0, f"hist(bins={nb}) skew {sk_h:.4f} not negative"
    checks["check10_histogram_robustness"] = hist_rows
    print("histogram robustness (realised, binned skew): "
          + ", ".join(f"bins={k}: {v:+.3f}" for k, v in hist_rows.items()))

    # ------------------------------------------------------------- regression check --
    main_stats_path = os.environ.get(
        "MAIN_PUB_STATS",
        os.path.join(os.path.dirname(HERE), "..", "..", "..",
                     "Synthetic_Data_Tensorflow_Advanced",
                     "nn_boundary_deficit_results", "forward_test", "pub_stats.json"))
    # Prefer an explicit path if given; otherwise look in the sibling of this worktree's
    # HERE that would exist in a plain (non-worktree) checkout -- if that is absent (as
    # in a git worktree, which has no such sibling tree of its own), fall back to None
    # and report the check as skipped rather than guessing a path.
    reg = dict(status="skipped", reason="old pub_stats.json not found from this worktree")
    candidates = [main_stats_path]
    env_main = os.environ.get("MAIN_CHECKOUT")
    if env_main:
        candidates.append(os.path.join(env_main, "Synthetic_Data_Tensorflow_Advanced",
                                        "nn_boundary_deficit_results", "forward_test",
                                        "pub_stats.json"))
    for cand in candidates:
        cand = os.path.abspath(cand)
        if os.path.exists(cand):
            old = json.load(open(cand))
            old_his = old["f2_moments"]["his"]["skew_level"]
            old_ours = [o["skew_level"] for o in old["f2_moments"]["ours"]]
            d_his = abs(skew_his_primary - old_his)
            # The old pub_compute.py measured "ours" skew off the SAME 20k discounted
            # Blom quantile sample this script keeps as skew_quant (the historical
            # convention) -- not off the quadrature skew, which is a different (if
            # closely agreeing) estimator with its own ~0.02 spread at the shortest
            # maturity (documented in d2surface.quantile_sample's own docstring). The
            # apples-to-apples regression check is therefore against skew_quant.
            d_ours = [abs(skew_quant[j] - old_ours[j]) for j in range(len(taus))]
            reg = dict(status="compared", path=cand,
                       old_his=old_his, new_his=skew_his_primary, diff_his=d_his,
                       old_ours=old_ours, new_ours_quantile=skew_quant,
                       new_ours_quadrature=skew_quad, diff_ours=d_ours,
                       within_tol=bool(d_his < 0.01 and max(d_ours) < 0.01))
            assert reg["within_tol"], (
                f"regression: recomputed skews differ from old pub_stats.json by more "
                f"than 0.01: his diff={d_his:.4f}, ours diff={d_ours}")
            break
    checks["check11_regression_vs_old_pub_stats"] = reg
    if reg["status"] == "compared":
        print(f"\nregression vs old pub_stats.json: his diff={reg['diff_his']:.4f}  "
              f"ours max diff={max(reg['diff_ours']):.4f}  (tol 0.01, OK)")
    else:
        print(f"\nregression check: {reg['reason']}")

    # A grep for a small set of forbidden internal tokens is run separately, outside
    # this script and outside the JSON it writes -- naming the tokens literally in
    # either place would make the grep match its own documentation. See
    # PUBFIG_REALISED.md for the result.

    stats["checks"] = checks
    stats["meta"] = dict(runtime_s=time.time() - t0,
                         K_lo=D2.K_LO, K_hi=D2.K_HI, n_K=D2.N_K, h_fd=D2.H_FD,
                         K_train_lo=K_TRAIN_LO, K_train_hi=K_TRAIN_HI,
                         zg_lo=ZG_LO, zg_hi=ZG_HI, n_zg=N_ZG,
                         z_note="per-tau native z-grid: z_tau = (K - mu_tau) / sd_tau")
    stats["S0"] = S0
    stats["r"] = FT.R
    stats["Tmax"] = Tmax
    stats["taus"] = taus

    np.savez(OUT_NPZ, **arr)
    with open(OUT_JSON, "w") as fh:
        json.dump(stats, fh, indent=1)
    print(f"\nwrote {OUT_NPZ}\nwrote {OUT_JSON}\ntotal runtime {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
