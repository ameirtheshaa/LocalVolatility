"""Stage 1 of Main Figure 2 (key "selfconsistency"): price-curvature density vs simulated law.

The figure asks whether the density read from the curvature of the learned call-price surface
(route A) agrees with the terminal distribution of the learned local-volatility model, obtained
by simulation (route B).  Nothing is simulated, trained or evaluated here.  This module reads the
frozen snapshots of the run that produced both routes (provenance/snapshots/selfconsistency_W1,
plus three files of provenance/snapshots/ivbs_W2 for the clipping check; every file is
hash-checked against provenance/PROVENANCE.json first), recomputes what can be recomputed from
the cached values, and writes data/selfconsistency.{npz,json} for render/.

Definitions (pub_selfconsistency_compute.py, selfconsistency_stats.py, pub_selfconsistency.py):

* route A    f_A(K) = exp(r tau) d2C_NN/dK2 on a 2.5-point strike grid, negatives clipped and
             renormalised, then convolved with the SAME Gaussian kernel (bandwidth
             h = sd * (M/2)^(-1/5)) that the route-B KDE uses.  The curve drawn as "NN density"
             is this smoothed curve (gA).
* route B    Euler-Maruyama in S, dt = 1e-3, M = 40,000 antithetic paths per run, 16 independent
             runs (seeds 42..57); seed 42 is the production run.  gB = KDE of the seed-42
             terminal values, gB_sd = across-seed s.d. of the 16 KDEs (the sampling variability
             of ONE run), gB_mean = their mean, which is the simulated curve drawn in panel (a).
* KS         exact one-sample Kolmogorov-Smirnov distance between the UNSMOOTHED route-A CDF
             and the empirical CDF of one run, evaluated at the jump points of the sample.
* reference  empirical leave-one-out "noise floor": each run against the pool of the other 15,
             rescaled to the one-run scale.  Any bias common to all runs cancels in it.
* pooled KS  the same KS with all 16 runs pooled (640,000 paths).
* clipping   the route-A CDF entering the KS is the cumulative trapezoid of max(f_raw, 0) on the
             grid K = 100..15000, divided by its total.  clip_effect() measures how far that CDF
             lies from the price-implied one, 1 + exp(r tau) dC/dK (see definitions["clipping"]).

The cached out-of-band count of the source JSON is deliberately never read into the data
files: it is dominated by the tails of the whole grid and is not a caption fact.

Run:  python -m paper_figures.extract.selfconsistency   (from Synthetic_Data_Tensorflow_Advanced)
"""
import json
import os
from decimal import ROUND_CEILING, Decimal

import numpy as np

if __package__:
    from .. import data_io as D
    from .. import manifest as M
else:                                   # run as a script: python paper_figures/extract/selfconsistency.py
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import manifest as M

KEY = "selfconsistency"
SNAP_NAME = "selfconsistency_W1"
W2_NAME = "ivbs_W2"

FT_DIR = os.path.join(M.SNAP_W1, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                      "forward_test")
W2_FT_DIR = os.path.join(M.SNAP_W2, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                         "forward_test")
DATA_JSON = os.path.join(FT_DIR, "selfconsistency_data.json")
CURVES_CSV = os.path.join(FT_DIR, "selfconsistency_curves.csv")
W2_NPZ = os.path.join(W2_FT_DIR, "data", "ivbs_arrays.npz")
W2_PROV = os.path.join(W2_FT_DIR, "data", "ivbs_provenance.json")
PROVENANCE_JSON = os.path.join(M.PF, "provenance", "PROVENANCE.json")

# (file name inside forward_test/, role).  "data" files are read; "definition" files are only
# the code whose definitions this module follows (they are hash-checked and listed, not run).
SOURCE_FILES = (("selfconsistency_data.json", "data"),
                ("selfconsistency_curves.csv", "data"),
                ("selfconsistency_stats.py", "definition"),
                ("pub_selfconsistency_compute.py", "definition"),
                ("pub_selfconsistency.py", "definition"))
# The same for the second snapshot (paths relative to its forward_test/ folder).
W2_SOURCE_FILES = (("data/ivbs_arrays.npz", "data"),
                   ("data/ivbs_provenance.json", "data"),
                   ("pub_compute_ivbs.py", "definition"))

# Panel (a) window, as in pub_selfconsistency.xwindow: route-A CDF quantiles, padded.
WINDOW_QUANTILES = (1e-3, 1.0 - 1e-3)
WINDOW_PAD = 0.04
TAU_REP_INDEX = 2                       # pub_selfconsistency_compute.TAU_REP_INDEX
LADDER_STEPS = (123, 246, 492, 984)     # shortest-maturity step ladder of the source run
_RTOL = 1e-12                           # recomputed-vs-cached comparison (JSON round-trips exactly)
_CSV_RTOL = 1e-6                        # CSV columns are written with %.8g: compare to 8 digits
_CSV_ATOL = 2e-8                        # ... and CDF-valued columns to 2e-8 absolute
SHARE_MIN_TAU = 0.373                   # clip share of the pooled KS is quoted for tau >= this
# Residual strip y range: RESIDUAL_YLIM_HEADROOM x the larger of the widest band and the largest
# |difference| (both % of the peak), rounded UP to a multiple of RESIDUAL_YLIM_STEP.
RESIDUAL_YLIM_HEADROOM = 1.15
RESIDUAL_YLIM_STEP = 0.2

_DEFINITIONS = {
    "route_a": "NN density from the curvature of the call-price surface, exp(r tau) d2C/dK2, "
               "negatives clipped and renormalised, convolved with the Gaussian kernel of the "
               "route-B KDE.",
    "route_b": "KDE of the terminal values of the Euler-simulated local-vol model "
               "(dt = 0.001, 40,000 antithetic paths per run), same kernel as route A; panel (a) "
               "draws the mean of the 16 runs (gB_mean).",
    "band_sd": "light band: gB_mean +- 2 gB_sd; gB_sd is the across-seed s.d. of the 16 route-B "
               "KDEs, i.e. the empirical sampling variability of a single run.",
    "band_se": "dark band: gB_mean +- 2 gB_sd / sqrt(16), the sampling error of the plotted "
               "16-run mean.  Neither band is a confidence interval for the true density.",
    "residual": "residual strip under panel (a): 100 (gA - gB_mean) / max gA, in percent of the NN peak, "
                "with the bands centred at zero (+-2 s.d. light, +-2 s.d./4 dark, same scale); its y range "
                "is +-residual_ylim_pct, 1.15 x the larger of the widest band and the largest difference, "
                "rounded up to 0.2.",
    "panel_a_window": "fractions of the panel-(a) x-window count the strikes of the 2.5-point grid "
                      "inside the plotted range xlim; 'trained' restricts them to K in [3600, 10000]; "
                      "'mass' weights them by gA.",
    "ks": "exact one-sample KS distance between the unsmoothed route-A CDF and the empirical CDF "
          "of one run.",
    "reference": "leave-one-out noise floor: each run against the pool of the other 15, rescaled "
                 "to the one-run scale; box = median to 95th percentile over the 16 runs, tick = "
                 "mean of the 16 reference values.",
    "welch": "Welch t statistic (unequal variances, 16 against 16) of the run KS distances "
             "against the reference values; the pairing of a run with its own reference value "
             "(correlation 0.66-0.89) is ignored, which makes the statistic conservative.",
    "pooled_ks": "the same KS with all 16 runs pooled (640,000 paths).",
    "pooled_noise": "orientation only: reference median (95th percentile) divided by sqrt(16), the "
                    "noise-only KS scale of a 16-run pool if KS noise scales as 1/sqrt(n); "
                    "pooled_over_scaled_q95 = pooled KS / (reference q95 / sqrt(16)).",
    "derived_gaps": "max_gap_rel_peak = max over the 5961-point grid of |gA - gB_mean| / max gA; "
                    "l1_rel_trained = trapezoid integral of |gA - gB_mean| over K in [3600, 10000] "
                    "divided by that of gA; the *_seed42 values use gB (seed 42, the production "
                    "run) instead of gB_mean; band_halfwidth_pct_peak = 200 max(gB_sd) / "
                    "max(gB_mean).",
    "dt_check": "dt vs dt/2 on coupled Brownian paths, all 16 seeds, tau = 0.373 only; a separate "
                "simulation from the 16 production runs, so its mean KS at dt differs slightly from "
                "the panel (b) seed mean at tau = 0.373.",
    "ladder": "single seed (42), uncoupled runs, tau = 0.123 only, 123 to 984 steps; "
              "margin_over_q95_sd = (ladder KS - reference q95 at tau = 0.123) / s.d. of the 16 "
              "run KS at tau = 0.123.",
    "clipping": "Route A as used in the KS is F_A = cumtrapz(max(f_raw, 0)) / Z on the grid "
                "K = 100..15000 (step 2.5; csv column FA, recomputed here to 2e-8); f_raw is the csv "
                "column fA_raw, equal at the shared strikes to the raw density of the W2 snapshot "
                "ivbs_arrays.npz (same frozen network nbexpk7: identical model hashes) to 4e-6 of its "
                "peak, and Z = mass_clip = integral of max(f_raw, 0).  The price-implied CDF is "
                "F_u(K) = 1 + exp(r tau) dC/dK = Q(K_hi) - integral from K to K_hi of f_raw, with "
                "Q(K_hi) = 1 (W2 dCdK_hi = 0 to 1e-15), so F_u(K_lo) = 1 - integral f_raw = q0, the "
                "mass the network puts below K = 100 (W2's central difference with h = 50 gives q0 "
                "within 1-2e-5, its O(h^2) bias; the central difference of the cached prices with "
                "h = 10 agrees with F_u to float32 noise, at most 6.2e-5).  clip_cdf_shift = max "
                "|F_A - F_u| over K at or beyond the last strike with f_raw < 0 (about 1000-2000), "
                "where the simulated paths live; there F_A - F_u = (Z - 1)(1 - F_A) >= 0.  "
                "clip_cdf_shift_grid = the same over the whole grid; it is larger because below "
                "K = 100 the network holds mass q0 that F_A, defined on the grid, discards (largest "
                "at K = 135-225, where F_A is about 0).  F_A >= F_u in the bulk: the seed-42 grid KS "
                "is attained where the simulated CDF lies below F_A, so replacing F_A by F_u lowers "
                "it (seed42_grid_ks_change < 0).",
}

_CAVEATS = [
    "The KS distance mixes the network's Dupire-equation residual, Euler time-discretisation "
    "error and Monte Carlo noise; it is not a direct measure of the Dupire residual.",
    "The sampling reference compares one run with the others pooled, so it cannot represent a "
    "bias shared by all runs (model bias).",
    "The light band in panel (a) is the empirical sampling variability of ONE run (+-2 s.d. over "
    "16 runs); the dark band is the sampling error of the plotted 16-run mean (+-2 s.e.).  Neither "
    "is a confidence interval for the true density.",
    "The drawn NN and simulation curves are both smoothed with the same Gaussian kernel; the KS "
    "distance uses the unsmoothed route-A CDF.",
    "The step-refinement ladder is one seed and uncoupled; the coupled dt vs dt/2 test exists "
    "only at tau = 0.373.",
    "Route A is clipped at zero and renormalised on the grid K = 100..15000 before the KS; this "
    "moves its CDF away from the price-implied one by at most clip_cdf_shift where the sample "
    "lives (see definitions['clipping']).",
]


# ------------------------------------------------------------------------ helpers ----
def _trapz(y, x):
    return float((getattr(np, "trapezoid", None) or np.trapz)(y, x))


def _cumtrapz0(f, K):
    """Cumulative trapezoid integral of f on K, starting at 0 (selfconsistency_stats.cumtrapz0)."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(K))])


def _close(a, b, what, rtol=_RTOL, atol=0.0):
    """Raise unless a == b to `rtol` (default: the JSON round-trip precision; a, b scalars)."""
    if not np.isclose(a, b, rtol=rtol, atol=atol):
        raise ValueError(f"{what}: recomputed {a!r} != cached {b!r}")


def ceil_sig(x, n=2):
    """`x` rounded UP to `n` significant digits (a true upper bound of x, exact in decimal)."""
    d = Decimal(repr(float(x)))
    return float(d.quantize(Decimal(1).scaleb(d.adjusted() - (n - 1)), rounding=ROUND_CEILING))


def _rel_w0(path):
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def checked_sources():
    """[{path (relative to the worktree), sha256, role}] after verifying the recorded hashes."""
    with open(PROVENANCE_JSON, "r", encoding="utf-8") as fh:
        rec = json.load(fh)["sources"]
    todo = [(SNAP_NAME, os.path.join(FT_DIR, n), role) for n, role in SOURCE_FILES]
    todo += [(W2_NAME, os.path.normpath(os.path.join(W2_FT_DIR, n)), role) for n, role in W2_SOURCE_FILES]
    out = []
    for snap, path, role in todo:
        by_copy = {f["copy"]: f for f in rec[snap]["files"]}
        copy = os.path.relpath(path, M.PF).replace(os.sep, "/")
        if copy not in by_copy:
            raise RuntimeError(f"{copy} is not listed in provenance/PROVENANCE.json")
        want = by_copy[copy]
        got = D.sha256(path)
        if got != want["sha256"] or os.path.getsize(path) != want["size"]:
            raise RuntimeError(f"snapshot file {copy} differs from PROVENANCE.json "
                               f"(sha256 {got[:12]}.. vs {want['sha256'][:12]}..)")
        out.append({"path": _rel_w0(path), "sha256": got, "role": role})
    return out


def _load_curves(taus, n_grid):
    """{tau: structured-array slice} of the per-tau curves, with grid and CDF sanity checks."""
    raw = np.genfromtxt(CURVES_CSV, delimiter=",", names=True)
    cur = []
    for T in taus:
        c = raw[np.isclose(raw["tau"], T, rtol=0.0, atol=1e-9)]
        if c.size != n_grid:
            raise ValueError(f"tau={T}: {c.size} CSV rows, expected {n_grid}")
        if not np.all(np.diff(c["FA"]) >= 0):
            raise ValueError(f"tau={T}: route-A CDF is not non-decreasing")
        cur.append(c)
    if sum(c.size for c in cur) != raw.size:
        raise ValueError("CSV holds rows for maturities other than the five in the JSON")
    for c in cur[1:]:
        if not np.array_equal(c["K"], cur[0]["K"]):
            raise ValueError("strike grids differ between maturities")
    return cur


def window(K, FA, quantiles=WINDOW_QUANTILES, pad=WINDOW_PAD):
    """Strike window holding the central 99.8% of route A, padded 4% (pub_selfconsistency.xwindow)."""
    lo = float(np.interp(quantiles[0], FA, K))
    hi = float(np.interp(quantiles[1], FA, K))
    w = hi - lo
    return lo - pad * w, hi + pad * w


def welch(a, b):
    """(t, degrees of freedom) of Welch's unequal-variance t test of mean(a) against mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    return float(t), float(df)


def _check_structure(st, taus):
    prov, rows = st["provenance"], st["rows"]
    if tuple(prov["taus"]) != tuple(taus) or tuple(taus) != M.TAUS:
        raise ValueError(f"maturities {prov['taus']} differ from manifest.TAUS {M.TAUS}")
    if tuple(prov["K_train"]) != M.TRAINED_RANGE:
        raise ValueError(f"K_train {prov['K_train']} != manifest.TRAINED_RANGE")
    if taus[TAU_REP_INDEX] != M.REP_TAU:
        raise ValueError("representative maturity differs from manifest.REP_TAU")
    if (prov["S0"], prov["r"]) != (M.S0, M.R):
        raise ValueError("S0 / r differ from the manifest")
    if len(rows) != len(taus) or [r["tau"] for r in rows] != list(taus):
        raise ValueError("rows are not one per manifest maturity, in order")
    n_runs = len(prov["seeds"])
    if n_runs != 16 or prov["production_seed"] != prov["seeds"][0]:
        raise ValueError("expected 16 seeds with the production seed first")
    for r in rows:
        if len(r["ks_seeds"]) != n_runs or len(r["floor"]) != n_runs:
            raise ValueError(f"tau={r['tau']}: per-run arrays are not of length {n_runs}")
        if r["M_pooled"] != n_runs * prov["M"]:
            raise ValueError(f"tau={r['tau']}: pooled size {r['M_pooled']} != {n_runs} x M")
    return n_runs


# ------------------------------------------------------------------- panel (a) bands ----
def panel_a_band_stats(K, gA, gM, gSd, xlim, n_runs, trained):
    """Statistics of the two bands of panel (a), from the plotted arrays.

    Light band: gB_mean +- 2 s.d. (a single run); dark band: gB_mean +- 2 s.d./sqrt(n_runs) (the
    plotted mean).  Percentages are of the gA peak; fractions are over the strikes inside `xlim`.
    """
    K, gA, gM, gSd = (np.asarray(x, float) for x in (K, gA, gM, gSd))
    win = (K >= xlim[0]) & (K <= xlim[1])
    tr = win & (K >= trained[0]) & (K <= trained[1])
    peak = float(gA.max())
    se = gSd / np.sqrt(n_runs)
    gap = np.abs(gA - gM)
    out_se, out_sd = gap > 2.0 * se, gap > 2.0 * gSd
    w = gA[win]
    resid = 100.0 * (gA - gM) / peak                  # the difference plotted in the residual strip, % of peak
    sd_half = float(100.0 * (2.0 * gSd[win]).max() / peak)
    need = max(sd_half, float(np.abs(resid[win]).max()))
    ylim = float(np.round(np.ceil(RESIDUAL_YLIM_HEADROOM * need / RESIDUAL_YLIM_STEP) * RESIDUAL_YLIM_STEP, 6))

    def pct(mask, sel):
        return float(100.0 * mask[sel].mean())

    def mass(mask):
        return float(100.0 * np.sum(w * mask[win]) / np.sum(w))

    return dict(
        n_window_points=int(win.sum()), n_window_points_trained=int(tr.sum()), se_divisor=float(np.sqrt(n_runs)),
        peak_density=peak,
        max_gap_mean_pct=float(100.0 * gap[win].max() / peak),
        max_gap_mean_at_K=float(K[win][np.argmax(gap[win])]),
        band_se_halfwidth_max_pct_peak=float(100.0 * (2.0 * se[win]).max() / peak),
        band_sd_halfwidth_max_pct_peak=sd_half,
        residual_min_pct=float(resid[win].min()), residual_min_at_K=float(K[win][np.argmin(resid[win])]),
        residual_max_pct=float(resid[win].max()), residual_max_at_K=float(K[win][np.argmax(resid[win])]),
        residual_ylim_pct=ylim,
        frac_outside_band_pct=pct(out_se, win), frac_outside_band_pct_trained=pct(out_se, tr),
        frac_mass_outside_band_pct=mass(out_se),
        frac_outside_sd_band_pct=pct(out_sd, win), frac_outside_sd_band_pct_trained=pct(out_sd, tr),
        frac_mass_outside_sd_band_pct=mass(out_sd))


# ------------------------------------------------------------------ clipping effect ----
def clip_effect(cur, rows, taus, ks_pooled, w2):
    """Per-maturity effect of clipping + renormalising route A on its CDF (see definitions).

    cur: curve slices of the W1 csv; rows: cached W1 rows; ks_pooled: pooled KS per maturity;
    w2: the loaded W2 ivbs_arrays.npz.  Returns (per_tau list of dicts, aggregate dict).
    """
    r = M.R
    Kw, Cw, fw = w2["K"], w2["C_nn"], w2["f"]
    dKw = float(w2["dK_primary"])
    n_h10 = int(round(10.0 / dKw))                       # central difference with h = 10 index points
    per = []
    for i, T in enumerate(taus):
        c, row = cur[i], rows[i]
        K, f, FA, FB = c["K"], c["fA_raw"], c["FA"], c["FB"]
        P = _cumtrapz0(np.maximum(f, 0.0), K)
        Z = float(P[-1])                                 # mass_clip
        Fr = _cumtrapz0(f, K)
        m_raw = float(Fr[-1])
        neg_mass = Z - m_raw
        if np.max(np.abs(P / Z - FA)) > _CSV_ATOL:
            raise ValueError(f"tau={T}: route-A CDF of the csv is not cumtrapz(max(f,0)) / total")
        for name, got, want in (("mass", m_raw, row["mass"]["mass"]), ("mass_clip", Z, row["mass"]["mass_clip"]),
                                ("neg_mass", neg_mass, row["mass"]["neg_mass"])):
            _close(got, want, f"tau={T} {name}", _CSV_RTOL, 1e-9)
        # price-implied CDF: anchored at the upper end, where the cached network has dC/dK = 0
        q_hi = 1.0 + np.exp(r * T) * float(w2["dCdK_hi"][i])
        if abs(q_hi - 1.0) > 1e-9:
            raise ValueError(f"tau={T}: Q(K_hi) = {q_hi} is not 1")
        q0 = q_hi - m_raw
        q0_fd = 1.0 + np.exp(r * T) * float(w2["dCdK_lo"][i])
        Fu = q0 + Fr
        d = FA - Fu
        last_neg = int(np.flatnonzero(f < 0)[-1])
        bulk = np.arange(K.size) > last_neg
        tr = (K >= M.TRAINED_RANGE[0]) & (K <= M.TRAINED_RANGE[1])
        j_b = int(np.argmax(np.abs(d) * bulk))
        j_g = int(np.argmax(np.abs(d)))
        shift_bulk, shift_grid = float(abs(d[j_b])), float(abs(d[j_g]))
        j0 = last_neg + 1
        _close(shift_bulk, (Z - 1.0) * (1.0 - FA[j0]), f"tau={T} bulk shift identity", 0.0, _CSV_ATOL)
        if d[bulk].min() < -_CSV_ATOL:
            raise ValueError(f"tau={T}: route A falls below the price-implied CDF in the bulk")
        # consistency of the raw density and of the anchor with the second snapshot (same network)
        idx = np.rint((K - Kw[0]) / dKw).astype(int)
        if not np.allclose(Kw[idx], K, rtol=0, atol=1e-6):
            raise ValueError("W2 strike grid does not contain the W1 strikes")
        dens_rel = float(np.max(np.abs(fw[i][idx] - f)) / np.max(np.abs(f)))
        Qfd = 1.0 + np.exp(r * T) * (Cw[i][2 * n_h10:] - Cw[i][:-2 * n_h10]) / (2 * n_h10 * dKw)
        dev = float(np.max(np.abs(Qfd - np.interp(Kw[n_h10:-n_h10], K, Fu))))
        if dens_rel > 1e-4 or dev > 2e-4:
            raise ValueError(f"tau={T}: W1 raw density / price-implied CDF disagree with the W2 arrays "
                             f"({dens_rel:.2e}, {dev:.2e})")
        # effect on the seed-42 run: grid-resolved KS against F_A and against F_u
        ks_a, ks_u = float(np.max(np.abs(FB - FA))), float(np.max(np.abs(FB - Fu)))
        outside = np.arange(K.size) <= last_neg
        cert = float(np.max(np.maximum(np.abs(FB - FA), np.abs(FB - Fu))[outside]))
        per.append(dict(
            tau=T, mass_raw=m_raw, mass_clip=Z, neg_mass=neg_mass, mass_below_grid=float(q0),
            mass_below_grid_w2_fd=float(q0_fd), K_lobe_end=float(K[last_neg]),
            shift_bulk=shift_bulk, shift_bulk_at_K=float(K[j_b]),
            shift_trained=float(np.max(np.abs(d[tr]))),
            shift_grid=shift_grid, shift_grid_at_K=float(K[j_g]),
            renorm_delta=float((Z - 1.0) / Z),
            share_of_pooled_ks_pct=float(100.0 * shift_bulk / ks_pooled[i]),
            share_grid_of_pooled_ks_pct=float(100.0 * shift_grid / ks_pooled[i]),
            seed42_grid_ks=ks_a, seed42_grid_ks_unclipped=ks_u, seed42_grid_ks_change=ks_u - ks_a,
            seed42_max_below_bulk=cert,
            w1_w2_density_max_rel=dens_rel, digital_fd_max_dev=dev))
    big = [p for p in per if p["tau"] >= SHARE_MIN_TAU]
    agg = dict(
        clip_cdf_shift_max=max(p["shift_bulk"] for p in per),
        clip_cdf_shift_max_up=ceil_sig(max(p["shift_bulk"] for p in per)),
        clip_cdf_shift_min=min(p["shift_bulk"] for p in per),
        clip_cdf_shift_grid_max=max(p["shift_grid"] for p in per),
        clip_cdf_shift_grid_max_up=ceil_sig(max(p["shift_grid"] for p in per)),
        clip_share_pct_lo=min(p["share_of_pooled_ks_pct"] for p in big),
        clip_share_pct_hi=max(p["share_of_pooled_ks_pct"] for p in big),
        clip_share_taus=[p["tau"] for p in big],
        clip_ks_change_seed42_min=min(p["seed42_grid_ks_change"] for p in per),
        clip_ks_change_seed42_max=max(p["seed42_grid_ks_change"] for p in per),
        clip_ks_drop_seed42_min=-max(p["seed42_grid_ks_change"] for p in per),
        clip_ks_drop_seed42_max=-min(p["seed42_grid_ks_change"] for p in per))
    return per, agg


# -------------------------------------------------------------------------- build ----
def build():
    """Compute ``(arrays, meta)`` for data/selfconsistency from the verified snapshots."""
    sources = checked_sources()
    with open(DATA_JSON, "r", encoding="utf-8") as fh:
        st = json.load(fh)
    prov, rows = st["provenance"], st["rows"]
    taus = list(prov["taus"])
    n_runs = _check_structure(st, taus)
    cur = _load_curves(taus, prov["K_grid"]["n"])
    lo_tr, hi_tr = M.TRAINED_RANGE

    # ---- per-maturity statistics, recomputed from the per-run values and checked ----
    ks_seeds = np.array([r["ks_seeds"] for r in rows], dtype=float)         # (5, 16)
    floor = np.array([r["floor"] for r in rows], dtype=float)               # (5, 16)
    per_tau, derived_tau = [], []
    for i, r in enumerate(rows):
        ks, fl = ks_seeds[i], floor[i]
        mean, sd = float(np.mean(ks)), float(np.std(ks, ddof=1))
        med, q95, mx = float(np.median(fl)), float(np.quantile(fl, 0.95)), float(np.max(fl))
        _close(mean, r["ks_seed_mean"], f"tau={r['tau']} seed-mean KS")
        _close(sd, r["ks_seed_sd"], f"tau={r['tau']} seed s.d. of KS")
        _close(med, r["floor_median"], f"tau={r['tau']} reference median")
        _close(q95, r["floor_q95"], f"tau={r['tau']} reference 95th percentile")
        _close(mx, r["floor_max"], f"tau={r['tau']} reference maximum")
        _close(ks[0], r["ks"], f"tau={r['tau']} production-seed KS")
        n_above = int(np.sum(ks > q95))
        welch_t, welch_df = welch(ks, fl)
        c = cur[i]
        K, gA, gB, gBm, gBsd, FA, FB = (c[k] for k in ("K", "gA", "gB", "gB_mean", "gB_sd", "FA", "FB"))
        tr = (K >= lo_tr) & (K <= hi_tr)
        peak = float(np.max(gA))
        gap, gap42 = np.abs(gA - gBm), np.abs(gA - gB)
        j = int(np.argmax(gap))
        l1 = _trapz(gap[tr], K[tr]) / _trapz(gA[tr], K[tr])
        l1_42 = _trapz(gap42[tr], K[tr]) / _trapz(gA[tr], K[tr])
        sd_over_peak = float(np.max(gBsd) / np.max(gBm))
        _close(sd_over_peak, r["band_rel_max"], f"tau={r['tau']} band height over peak", _CSV_RTOL)
        grid_ks = float(np.max(np.abs(FA - FB)))
        if grid_ks > r["ks"] + 1e-7:      # the grid is a subset of the exact supremum
            raise ValueError(f"tau={r['tau']}: CDF difference on the grid {grid_ks} exceeds the "
                             f"cached exact KS {r['ks']}")
        per_tau.append(dict(
            tau=r["tau"], h=r["h"], n_runs=n_runs,
            ks_prod=float(ks[0]), ks_mean=mean, ks_sd=sd, ks_se=sd / np.sqrt(n_runs),
            ks_min=float(ks.min()), ks_max=float(ks.max()),
            ks_pooled=r["ks_pooled"], M_pooled=r["M_pooled"],
            floor_median=med, floor_q95=q95, floor_max=mx,
            ref_mean=float(np.mean(fl)), n_above_ref_max=int(np.sum(ks > mx)),
            welch_t=welch_t, welch_df=welch_df,
            n_above_q95=n_above, mean_minus_q95=mean - q95,
            mass_A_outside_trained=r["mass_A_outside_train"],
            frac_MC_outside_trained=r["frac_MC_outside_train"]))
        derived_tau.append(dict(
            tau=r["tau"],
            max_gap_rel_peak=float(gap[j] / peak), max_gap_rel_peak_pct=float(100.0 * gap[j] / peak),
            max_gap_at_K=float(K[j]),
            l1_rel_trained=float(l1), l1_rel_trained_pct=float(100.0 * l1),
            max_gap_rel_peak_seed42=float(np.max(gap42) / peak),
            max_gap_rel_peak_seed42_pct=float(100.0 * np.max(gap42) / peak),
            l1_rel_trained_seed42=float(l1_42), l1_rel_trained_seed42_pct=float(100.0 * l1_42),
            sd_over_peak=sd_over_peak, band_halfwidth_pct_peak=float(200.0 * sd_over_peak),
            peak_density=peak, peak_K=float(K[int(np.argmax(gA))]),
            grid_ks_seed42=grid_ks,
            pooled_noise_median=med / np.sqrt(n_runs), pooled_noise_q95=q95 / np.sqrt(n_runs),
            pooled_ks_over_noise_median=float(r["ks_pooled"] / (med / np.sqrt(n_runs))),
            pooled_over_scaled_q95=float(r["ks_pooled"] / (q95 / np.sqrt(n_runs)))))

    # ---- clipping effect on the route-A CDF (second snapshot: same network, boundary slopes) ----
    with open(W2_PROV, "r", encoding="utf-8") as fh:
        w2_hash = {k: v["sha256"] for k, v in json.load(fh)["hash_before"].items()}
    if w2_hash != prov["model_sha256"]:
        raise ValueError("the W2 snapshot was computed with a different network than W1")
    with np.load(W2_NPZ, allow_pickle=False) as z:
        w2 = {k: z[k] for k in ("K", "C_nn", "f", "dK_primary", "dCdK_hi", "dCdK_lo", "taus", "r")}
    if not (np.array_equal(w2["taus"], taus) and float(w2["r"]) == M.R):
        raise ValueError("the W2 arrays are not for the five manifest maturities / the manifest rate")
    clip_tau, clip_agg = clip_effect(cur, rows, taus, [p["ks_pooled"] for p in per_tau], w2)
    for p, c in zip(per_tau, clip_tau):
        p["clip_cdf_shift"] = c["shift_bulk"]
        p["clip_cdf_shift_grid"] = c["shift_grid"]

    # ---- panel (a): tau = 0.373, inside the original plot window (+1 grid point each side) ----
    ca = cur[TAU_REP_INDEX]
    xlim = window(ca["K"], ca["FA"])
    dK = float(ca["K"][1] - ca["K"][0])
    sel = (ca["K"] >= xlim[0] - dK) & (ca["K"] <= xlim[1] + dK)
    ref_mean = np.array([p["ref_mean"] for p in per_tau])
    arrays = {
        "taus": np.array(taus),
        "ks_seeds": ks_seeds, "floor": floor,
        "ks_seed_mean": np.array([p["ks_mean"] for p in per_tau]),
        "ks_seed_sd": np.array([p["ks_sd"] for p in per_tau]),
        "ks_prod": np.array([p["ks_prod"] for p in per_tau]),
        "ks_pooled": np.array([p["ks_pooled"] for p in per_tau]),
        "floor_median": np.array([p["floor_median"] for p in per_tau]),
        "floor_q95": np.array([p["floor_q95"] for p in per_tau]),
        "floor_max": np.array([p["floor_max"] for p in per_tau]),
        "ref_mean": ref_mean,
        "n_above_q95": np.array([p["n_above_q95"] for p in per_tau], dtype=np.int64),
        "n_above_ref_max": np.array([p["n_above_ref_max"] for p in per_tau], dtype=np.int64),
        "bandwidth": np.array([p["h"] for p in per_tau]),
        "a_K": ca["K"][sel], "a_gA": ca["gA"][sel], "a_gB": ca["gB"][sel],
        "a_gB_sd": ca["gB_sd"][sel], "a_gB_mean": ca["gB_mean"][sel],
    }
    band = panel_a_band_stats(arrays["a_K"], arrays["a_gA"], arrays["a_gB_mean"], arrays["a_gB_sd"],
                              xlim, n_runs, M.TRAINED_RANGE)
    _close(band["max_gap_mean_pct"], derived_tau[TAU_REP_INDEX]["max_gap_rel_peak_pct"],
           "plotted-curve gap vs whole-grid gap", 1e-9)

    # ---- dt vs dt/2 (coupled, tau = 0.373) ----
    dtc = st["dt_check"]
    seeds_dt = [p["seed"] for p in dtc["per_seed"]]
    if seeds_dt != list(prov["seeds"]) or not dtc["coupled"] or dtc["tau"] != M.REP_TAU:
        raise ValueError("dt check is not the coupled 16-seed run at the representative maturity")
    ks_dt = np.array([p["ks_dt"] for p in dtc["per_seed"]])
    ks_dt2 = np.array([p["ks_dt2"] for p in dtc["per_seed"]])
    gap_dt = np.array([p["ks_dt_vs_dt2"] for p in dtc["per_seed"]])
    _close(ks_dt.mean(), dtc["ks_dt_mean"], "dt-check mean KS at dt")
    _close(ks_dt2.mean(), dtc["ks_dt2_mean"], "dt-check mean KS at dt/2")
    _close(gap_dt.max(), dtc["per_run_dt_vs_dt2_max"], "dt-check largest per-run gap")
    d = ks_dt2 - ks_dt
    _close(d.mean(), dtc["dks_mean"], "dt-check mean KS change")
    _close(d.std(ddof=1) / np.sqrt(d.size), dtc["dks_se"], "dt-check s.e. of the KS change")
    arrays.update(dtc_seed=np.array(seeds_dt, dtype=np.int64), dtc_ks_dt=ks_dt, dtc_ks_dt2=ks_dt2,
                  dtc_gap=gap_dt)
    dt_check = dict(tau=dtc["tau"], dt=dtc["dt"], dt2=dtc["dt2"], n_steps=dtc["n_steps"],
                    coupled=True, n_runs=len(seeds_dt),
                    ks_dt_mean=dtc["ks_dt_mean"], ks_dt2_mean=dtc["ks_dt2_mean"],
                    ks_change_mean=dtc["dks_mean"], ks_change_se=dtc["dks_se"],
                    pooled_ks_dt=dtc["pooled_ks_dt"], pooled_ks_dt2=dtc["pooled_ks_dt2"],
                    pooled_gap=dtc["pooled_dt_vs_dt2"], per_run_gap_max=dtc["per_run_dt_vs_dt2_max"],
                    M_pooled=dtc["M_pooled"])

    # ---- step ladder (tau = 0.123, seed 42, uncoupled) ----
    lad = st["ladder"]
    steps = [s["n"] for s in lad["steps"]]
    if tuple(steps) != LADDER_STEPS or lad["tau"] != taus[0]:
        raise ValueError(f"unexpected step ladder {steps} at tau={lad['tau']}")
    _close(lad["steps"][0]["ks"], rows[0]["ks"], "ladder entry at dt = 0.001 vs production KS")
    ladder_ks = np.array([s["ks"] for s in lad["steps"]])
    margin_sd = (ladder_ks - per_tau[0]["floor_q95"]) / per_tau[0]["ks_sd"]
    arrays.update(ladder_n=np.array(steps, dtype=np.int64),
                  ladder_dt=np.array([s["dt"] for s in lad["steps"]]),
                  ladder_ks=ladder_ks,
                  ladder_sdB=np.array([s["sdB"] for s in lad["steps"]]))
    ladder = dict(tau=lad["tau"], seed=prov["production_seed"], coupled=False, n_steps=steps,
                  dt=[s["dt"] for s in lad["steps"]], ks=[s["ks"] for s in lad["steps"]],
                  refinement_factor=steps[-1] // steps[0], sdA=lad["sdA"],
                  sdB=[s["sdB"] for s in lad["steps"]],
                  margin_over_q95_sd=margin_sd.tolist(), margin_min_sd=float(margin_sd.min()))

    # ---- aggregates over the five maturities ----
    def pk(key):
        return [p[key] for p in per_tau]

    i_max = int(np.argmax(pk("ks_mean")))
    ratio = [t["pooled_over_scaled_q95"] for t in derived_tau]
    aggregate = dict(
        ks_prod_min=min(pk("ks_prod")), ks_prod_max=max(pk("ks_prod")),
        ks_mean_min=min(pk("ks_mean")), ks_mean_max=max(pk("ks_mean")), ks_mean_max_tau=taus[i_max],
        pooled_ks_min=min(pk("ks_pooled")), pooled_ks_max=max(pk("ks_pooled")),
        pooled_over_scaled_q95_min=min(ratio), pooled_over_scaled_q95_max=max(ratio),
        floor_median_min=min(pk("floor_median")), floor_median_max=max(pk("floor_median")),
        floor_q95_min=min(pk("floor_q95")), floor_q95_max=max(pk("floor_q95")),
        max_gap_rel_peak_pct_max=max(t["max_gap_rel_peak_pct"] for t in derived_tau),
        l1_rel_trained_pct_max=max(t["l1_rel_trained_pct"] for t in derived_tau),
        **clip_agg)

    fig = M.figure(KEY)
    meta = {
        "key": KEY,
        "figure": dict(number=fig["number"], out_stem=fig["out_stem"],
                       width_in=M.size(KEY)[0], height_in=M.size(KEY)[1]),
        "sources": sources,
        "snapshot": dict(name=SNAP_NAME, producer_git_sha=prov["git_sha"]),
        "taus": taus, "tau_rep": M.REP_TAU, "tau_rep_index": TAU_REP_INDEX,
        "trained_range": list(M.TRAINED_RANGE),
        "provenance": dict(
            model=prov["model"], day=prov["day"], S0=prov["S0"], r=prov["r"],
            M=prov["M"], n_runs=n_runs, M_pooled=n_runs * prov["M"], seeds=prov["seeds"],
            production_seed=prov["production_seed"], dt=prov["dt"], n_steps=prov["n_steps"],
            antithetic=prov["antithetic"], scheme=prov["scheme"],
            bandwidth=pk("h"), bandwidth_rep=per_tau[TAU_REP_INDEX]["h"],
            K_grid=dict(prov["K_grid"], dK=dK), model_sha256=prov["model_sha256"]),
        "panel_a": dict(tau=M.REP_TAU, curve="gB_mean", xlim=list(xlim),
                        window_quantiles=list(WINDOW_QUANTILES), window_pad=WINDOW_PAD,
                        n_points=int(sel.sum()),
                        mass_outside_trained=per_tau[TAU_REP_INDEX]["mass_A_outside_trained"],
                        mass_outside_trained_pct=100.0 * per_tau[TAU_REP_INDEX]["mass_A_outside_trained"],
                        **band),
        "per_tau": per_tau,
        "dt_check": dt_check,
        "ladder": ladder,
        "derived": dict(per_tau=derived_tau, aggregate=aggregate,
                        clipping=dict(same_network_w1_w2=True, anchor="Q(K_hi) = 1 + exp(r tau) dCdK_hi = 1",
                                      per_tau=clip_tau)),
        "reference_iid": dict(M=prov["M"], **rows[0]["ks_iid"]),
        "definitions": _DEFINITIONS,
        "caveats": _CAVEATS,
    }
    return arrays, meta


def run(data_dir=None):
    """Build and write data/selfconsistency.{npz,json}; return the two paths."""
    arrays, meta = build()
    return D.save_data(KEY, arrays, meta, data_dir=data_dir)


def main():
    npz, js = run()
    _, meta = D.load_data(KEY)
    print(f"selfconsistency: wrote {npz}\n                 and   {js}")
    for p in meta["per_tau"]:
        print(f"  tau={p['tau']:.3f}  KS mean {p['ks_mean']:.5f}  pooled {p['ks_pooled']:.5f}  "
              f"reference {p['floor_median']:.5f}..{p['floor_q95']:.5f}  above q95 "
              f"{p['n_above_q95']}/{p['n_runs']}  Welch t {p['welch_t']:.2f}  clip shift "
              f"{p['clip_cdf_shift']:.2e}")


if __name__ == "__main__":
    main()
