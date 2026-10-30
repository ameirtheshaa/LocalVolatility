"""Stage 1 for Appendix A2 (key ``extraction_check``): autodiff second derivative of the trained
network against central differences of the SAME network, as a function of the step h.

This validates the extraction of d2C_NN/dK2 only -- not the calibration, not the density.

What this module does
---------------------
* reads the pinned pub3 caches ``fig3_data.npz`` (byte-identical copy in provenance/w0_caches/, manifest.
  W0_CACHES) and ``fig3_stats.json`` (repository, manifest.PUB3); no TensorFlow, no network
  evaluation: the sweep itself was produced by ``d2surface.h_sweep`` and is cached;
* refits the two log-log slopes with plain numpy, exactly as ``d2surface.fit_slope`` does (a
  degree-1 polynomial fit of log(error) on log(h) over h in [0.1, 1] and over h in [200, h_max],
  applied to the mean-over-maturities error), and asserts both against the cached values (1e-9);
* recomputes h* = argmin of the mean error and checks it, the best error and the "overall = mean over
  maturities" identity against the cache;
* stores the per-maturity min / max band and the mass / negativity diagnostics (for a table);
* reads the strike ladder of the tau = 0.373 DAX quotes from the pinned fig2 cache (the one Figure 1
  uses) and records the at-the-money strike spacing -- the gap between the two quotes that bracket the
  forward -- next to h*, with a flag saying whether the two are equal (recorded, never forced).

Metric (see ``d2surface.h_sweep``): per maturity, the mean over K in [100, 15000] of
|FD_h - AD| / max_K |AD|, where FD_h is the central second difference of the network's own price
with step h and AD the nested-tape second derivative; "overall" is the mean over the five maturities.

Run:  ``python -m paper_figures.extract.extraction_check``  (from Synthetic_Data_Tensorflow_Advanced).
"""
import json
import os
import sys

import numpy as np

_ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ADV not in sys.path:                     # also allow ``python extract/extraction_check.py``
    sys.path.insert(0, _ADV)

from paper_figures import data_io, manifest as M, prov      # noqa: E402

KEY = "extraction_check"
FIG3_DATA = os.path.join(M.W0_CACHES, "fig3_data.npz")      # byte-identical copy of pub3/fig3_data.npz
FIG3_STATS = os.path.join(M.PUB3, "fig3_stats.json")        # repository read (no copy in the package)
FIG3_SCRIPT = os.path.join(M.ADV, "density_validation", "fig3_extraction.py")
D2SURFACE_PY = os.path.join(M.FT, "d2surface.py")
FIG2_DATA = os.path.join(M.W0_CACHES, "fig2_data.npz")  # the DAX quote ladders of Figure 1 (Kq_<i>); copy of pub3/

# the two asymptotic branches of the sweep: float32 round-off at small h, O(h^2) truncation at large h
ROUND_WINDOW = (0.1, 1.0)
TRUNC_LO = 200.0                             # upper end of the window is the largest step of the sweep
TOL_SLOPE = 1e-9
RTOL_ARRAYS = 1e-12


def fit_loglog_slope(hs, errs, lo, hi):
    """Slope of log(err) against log(h) over the steps lo <= h <= hi (the d2surface.fit_slope rule)."""
    hs, errs = np.asarray(hs, dtype=float), np.asarray(errs, dtype=float)
    m = (hs >= lo) & (hs <= hi)
    return float(np.polyfit(np.log(hs[m]), np.log(errs[m]), 1)[0]), int(m.sum())


def _rel(path):
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def _source(path, role):
    return {"path": _rel(path), "sha256": data_io.sha256(path), "role": role}


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def load_cache():
    """(arrays, stats) of the pinned fig3 cache."""
    with np.load(FIG3_DATA, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    with open(FIG3_STATS, "r", encoding="utf-8") as fh:
        stats = json.load(fh)
    return arrays, stats


def atm_quote_spacing(Kq, tau=M.REP_TAU):
    """The at-the-money strike spacing of one maturity's quote ladder `Kq` (sorted strikes).

    The forward is F = S0 exp(r tau); the spacing is the gap between the two quotes that bracket it,
    K_below <= F < K_above.  `gaps_nearby` lists the gaps one step either side of that pair, so a
    reader can see that the ladder is uniform around the money.  Pure numpy.
    """
    Kq = np.asarray(Kq, dtype=float)
    _check(bool(np.all(np.diff(Kq) > 0)), "the strike ladder must be strictly increasing")
    fwd = float(M.S0 * np.exp(M.R * tau))
    j = int(np.searchsorted(Kq, fwd, side="right")) - 1          # Kq[j] <= fwd < Kq[j + 1]
    _check(0 <= j < Kq.size - 1, f"the forward {fwd:.2f} lies outside the quoted strikes")
    near = Kq[max(j - 1, 0): j + 3]
    return {"tau": float(tau), "forward": fwd, "K_below": float(Kq[j]), "K_above": float(Kq[j + 1]),
            "spacing": float(Kq[j + 1] - Kq[j]), "gaps_nearby": [float(g) for g in np.diff(near)],
            "n_quotes": int(Kq.size)}


def analyse(cache, stats):
    """Recompute slopes / h* / band from the cached sweep and assert them against the cache.

    Pure numpy.  Returns ``(arrays, info)`` with the derived arrays and the numbers for the meta.
    """
    hs = np.asarray(cache["hs"], dtype=float)
    mean = np.asarray(cache["overall_mean"], dtype=float)
    mx = np.asarray(cache["overall_max"], dtype=float)
    per_tau = np.asarray(cache["per_tau"], dtype=float)
    taus = np.asarray(cache["taus"], dtype=float)
    _check(tuple(float(t) for t in taus) == tuple(M.TAUS), "maturities differ from the manifest")
    _check(per_tau.shape == (len(taus), len(hs)), f"per_tau has shape {per_tau.shape}")
    _check(bool(np.all(np.diff(hs) > 0)), "steps must be increasing")

    # the cached sweep is internally consistent and matches its json twin
    _check(np.allclose(hs, stats["hs"], rtol=0, atol=0), "hs differ between npz and json")
    _check(np.allclose(mean, stats["overall_mean"], rtol=RTOL_ARRAYS, atol=0),
           "overall_mean differs between npz and json")
    _check(np.allclose(mx, stats["overall_max"], rtol=RTOL_ARRAYS, atol=0),
           "overall_max differs between npz and json")
    _check(np.allclose(per_tau.mean(axis=0), mean, rtol=RTOL_ARRAYS, atol=0),
           "overall_mean is not the mean over maturities of per_tau")
    _check(bool(np.all(mx >= mean)), "overall_max < overall_mean somewhere")
    _check(tuple(float(t) for t in stats["taus"]) == tuple(M.TAUS), "stats maturities differ")

    # slopes, refit with numpy and compared with the cached d2surface.fit_slope results
    slopes = {}
    for name, (lo, hi), cached in (("round", ROUND_WINDOW, stats["slope_round"]),
                                   ("trunc", (TRUNC_LO, float(hs[-1])), stats["slope_trunc"])):
        s, n = fit_loglog_slope(hs, mean, lo, hi)
        _check(abs(s - cached) <= TOL_SLOPE,
               f"slope {name}: refit {s!r} differs from the cached {cached!r} by {abs(s - cached):.2e}")
        slopes[name] = {"h_lo": float(lo), "h_hi": float(hi), "n_points": n, "slope": s,
                        "cached": float(cached), "abs_diff": float(abs(s - cached)),
                        "expected_exponent": -2.0 if name == "round" else 2.0}

    # optimal step
    i_star = int(np.argmin(mean))
    h_star = float(hs[i_star])
    _check(h_star == float(stats["h_star"]), f"h* {h_star} != cached {stats['h_star']}")
    _check(np.isclose(mean[i_star], stats["best_err"], rtol=RTOL_ARRAYS, atol=0), "best error differs")

    band_lo, band_hi = per_tau.min(axis=0), per_tau.max(axis=0)

    # mass / negativity diagnostics, per maturity (not plotted)
    diag = []
    for t, d in zip(taus, stats["per_maturity_diagnostics"]):
        _check(abs(float(t) - d["tau"]) < 1e-12, "diagnostics are not in maturity order")
        diag.append({"tau": float(d["tau"]),
                     "retained_mass": float(d["retained_mass_unclipped"]),
                     "neg_frac_in_domain": float(d["neg_frac_in_domain"]),
                     "neg_frac_extrapolated": float(d["neg_frac_extrapolated"]),
                     "min_f_in_domain": float(d["min_f_in_domain"]),
                     "min_f_extrapolated": float(d["min_f_extrapolated"])})
    mass = [d["retained_mass"] for d in diag]
    _check(min(mass) == float(stats["worst_retained_mass"]), "worst retained mass differs")
    ex = [d["neg_frac_extrapolated"] for d in diag]
    ranges = {
        "retained_mass_min": min(mass), "retained_mass_max": max(mass),
        "neg_frac_in_domain_max": max(d["neg_frac_in_domain"] for d in diag),
        "neg_pct_in_domain_max": 100.0 * max(d["neg_frac_in_domain"] for d in diag),
        "neg_frac_extrap_min": min(ex), "neg_frac_extrap_max": max(ex),
        "neg_pct_extrap_min": 100.0 * min(ex), "neg_pct_extrap_max": 100.0 * max(ex),
        "min_f_in_domain_min": min(d["min_f_in_domain"] for d in diag),
        "min_f_in_domain_max": max(d["min_f_in_domain"] for d in diag),
        "min_f_extrap_min": min(d["min_f_extrapolated"] for d in diag),
        "min_f_extrap_max": max(d["min_f_extrapolated"] for d in diag)}

    arrays = {"hs": hs, "overall_mean": mean, "overall_max": mx, "per_tau": per_tau,
              "band_lo": band_lo, "band_hi": band_hi, "taus": taus}
    info = {
        "n_h": int(hs.size), "n_tau": int(taus.size), "h_min": float(hs[0]), "h_max": float(hs[-1]),
        "slopes": slopes, "h_star": h_star, "i_star": i_star, "best_err": float(mean[i_star]),
        "at_h_star": {"mean": float(mean[i_star]), "max": float(mx[i_star]),
                      "band_lo": float(band_lo[i_star]), "band_hi": float(band_hi[i_star])},
        "at_h_min": {"mean": float(mean[0]), "band_lo": float(band_lo[0]), "band_hi": float(band_hi[0])},
        "at_h_max": {"mean": float(mean[-1]), "band_lo": float(band_lo[-1]),
                     "band_hi": float(band_hi[-1])},
        "diagnostics": diag, "worst_retained_mass": float(min(mass)), "ranges": ranges}
    return arrays, info


def build():
    """Run every step; return ``(arrays, meta)`` ready for data_io.save_data."""
    pinned = prov.check_w0_caches()
    screened = prov.check_no_placeholders([FIG3_DATA, FIG3_STATS, FIG2_DATA])
    cache, stats = load_cache()
    arrays, info = analyse(cache, stats)
    with np.load(FIG2_DATA, allow_pickle=False) as z:           # Figure 1's ladder, tau = 0.373
        atm = atm_quote_spacing(z[f"Kq_{M.TAUS.index(M.REP_TAU)}"], M.REP_TAU)

    meta = {
        "key": KEY, "figure": M.figure(KEY),
        "S0": float(stats["S0"]), "r": float(stats["r"]), "Tmax": float(stats["Tmax"]),
        "taus": [float(t) for t in stats["taus"]],
        "K_range": [float(stats["K_lo"]), float(stats["K_hi"])],
        "trained_range": [float(stats["K_train_lo"]), float(stats["K_train_hi"])],
        "metric": {
            "definition": "per maturity: mean over K in [K_lo, K_hi] of |FD_h - AD| / max_K |AD|; "
                          "FD_h = central second difference of the network's own call price with step "
                          "h, AD = nested-tape autodiff d2C/dK2 of the same network",
            "mean_line": "mean over the five maturities", "band": "min and max over the five maturities",
            "h_unit": "index points"},
        "reference_checks": {"pinned_caches_verified": int(pinned["files"]),
                             "inputs_screened_for_placeholders": int(screened["files"])},
        **info,
        # the at-the-money strike spacing of the tau = 0.373 quotes, set beside h* (equal here; never forced)
        "atm": atm, "atm_spacing": atm["spacing"],
        "atm_spacing_equals_h_star": bool(atm["spacing"] == info["h_star"]),
        "sources": {
            "fig3_data": _source(FIG3_DATA, "pinned cache: step sweep (hs, overall_mean, overall_max, per_tau)"),
            "fig3_stats": _source(FIG3_STATS, "pinned cache: slopes, h*, diagnostics asserted against"),
            "fig3_script": _source(FIG3_SCRIPT, "script that generated the pinned fig3 cache (reference)"),
            "fig2_data": _source(FIG2_DATA, "pinned cache of Figure 1: the tau = 0.373 quote strikes "
                                            "(Kq_2) behind the at-the-money spacing"),
            "d2surface": _source(D2SURFACE_PY, "h_sweep (metric definition) and fit_slope (slope rule)")},
        "derived": {
            "slopes.*": "refit with numpy (degree-1 polynomial fit of log error on log h) over h in "
                        "[0.1, 1] and [200, h_max]; equal to the cached d2surface.fit_slope values to 1e-9",
            "h_star, i_star, best_err, at_h_star.*": "recomputed from the cached mean error",
            "band_lo, band_hi": "min / max over maturities of per_tau (not in the cache)",
            "at_h_*": "values of the cached sweep at the smallest step, at h* and at the largest step",
            "ranges.*": "min / max over maturities of the cached diagnostics (retained mass is the "
                        "unclipped integral of the density over K in [100, 15000])",
            "atm, atm_spacing, atm_spacing_equals_h_star": "not in the fig3 cache: the gap between the two "
                        "tau = 0.373 quotes that bracket the forward S0 exp(r tau), from the strike ladder "
                        "Kq_2 of the pinned fig2 cache; the flag compares it with h* and is recorded as "
                        "found, never forced"},
        "verified_against_cache": ["slope_round (1e-9)", "slope_trunc (1e-9)", "h_star", "best_err",
                                   "overall_mean = mean over maturities of per_tau (1e-12)",
                                   "npz vs json copies of hs / overall_mean / overall_max",
                                   "worst_retained_mass"],
        "arrays": {"hs": "finite-difference steps (index points)",
                   "overall_mean": "mean over maturities of the mean relative difference",
                   "overall_max": "max over maturities and strikes (not plotted)",
                   "per_tau": "mean relative difference per maturity (rows) and step (columns)",
                   "band_lo": "min over maturities", "band_hi": "max over maturities",
                   "taus": "maturities"}}
    return arrays, meta


def main():
    arrays, meta = build()
    npz, js = data_io.save_data(KEY, arrays, meta)
    s = meta["slopes"]
    print(f"wrote {npz}\nwrote {js}")
    print(f"slopes: {s['round']['slope']:+.4f} (n={s['round']['n_points']}), "
          f"{s['trunc']['slope']:+.4f} (n={s['trunc']['n_points']}); h* = {meta['h_star']:g}; "
          f"best error {meta['best_err']:.3e}")
    print(f"at-the-money quote spacing at tau={meta['atm']['tau']}: {meta['atm_spacing']:g} "
          f"(quotes {meta['atm']['K_below']:g} and {meta['atm']['K_above']:g} bracket F = "
          f"{meta['atm']['forward']:.2f}); equals h*: {meta['atm_spacing_equals_h_star']}")
    return arrays, meta


if __name__ == "__main__":
    main()
