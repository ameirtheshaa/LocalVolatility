"""Macro registry for Main Figure 5 (key ``realised``): every number the caption, the text and the
supporting table quote.  Dot-paths index data/realised.json; per-maturity records are a LIST in
manifest.TAUS order (0.123, 0.200, 0.373, 0.603, 0.871), so their macros carry the index word
One .. Five (macros are letters only).  Negative values are formatted with an ASCII hyphen, so
typeset them in math mode.  Two-decimal macros are for running text, "Tab" ones (three decimals)
for tables.

Headline statistic: the 5/50/95% QUANTILE skewness (Figure 4's statistic).  Moment skewness is
supporting-table material only.  "Implied" always means the plotted, clipped and renormalised
density; "Raw" the unclipped autodiff density.

Two realised windows.  MAIN Figure 5 uses the closes up to the longest expiry (n = 221, data/realised_aligned.json,
discounted at the model's 4.0%); Figure S1 uses the committed full 316-close window (data/realised.json, 4.5%).
The "PFRealisedMain*" and "PFRealisedExt*" entries at the end read realised_aligned.json through their own
``key``; suffix Model = the 4.0% model rate, Orig = the 4.5% rate of the original (committed) analysis.  The
older "PFRealisedAligned*" entries (4.5%, unsuffixed; RFour = 4.0%) read the `aligned` block of realised.json.
"""

_WORDS = ("One", "Two", "Three", "Four", "Five")        # index 0..4 into per_tau


def _e(macro, path, fmt, desc):
    return dict(macro=macro, path=path, fmt=fmt, desc=desc)


ENTRIES = [
    # ---------------------------------------------------------------- realised path (P)
    _e("PFRealisedN", "realised.n", "{:d}", "number of daily closes in the realised window"),
    _e("PFRealisedWindowYears", "realised.window_years", "{:.2f}",
       "realised window in years (trading days / 252); longer than every maturity"),
    _e("PFRealisedFallPct", "realised.fall_end_to_start_pct_abs", "{:.0f}",
       "fall of the index from the first to the last close of the window, percent"),
    _e("PFRealisedTroughFallPct", "realised.fall_trough_pct_abs", "{:.0f}",
       "fall from the first close to the lowest close of the window, percent"),
    _e("PFRealisedQskew", "realised.qskew", "{:.2f}", "realised 5/50/95% quantile skewness"),
    _e("PFRealisedQskewTab", "realised.qskew", "{:.3f}", "realised 5/50/95% quantile skewness, 3 d.p."),
    _e("PFRealisedQuartileBowley", "realised.bowley_quartile", "{:.2f}", "realised 25/50/75% quartile skewness"),
    _e("PFRealisedQuartileBowleyTab", "realised.bowley_quartile", "{:.3f}",
       "realised 25/50/75% quartile skewness, 3 d.p."),
    _e("PFRealisedMomentSkew", "realised.skew_moment", "{:.2f}",
       "realised moment skewness (4.5% discounted, standardised levels)"),
    _e("PFRealisedMomentSkewTab", "realised.skew_moment", "{:.3f}", "realised moment skewness, 3 d.p."),
    _e("PFRealisedMomentSkewRFour", "realised.skew_moment_r04", "{:.3f}",
       "realised moment skewness with the model's 4% discount rate"),
    _e("PFRealisedMomentSkewUndisc", "realised.skew_moment_undiscounted", "{:.3f}",
       "realised moment skewness without discounting"),
    _e("PFRealisedKdeSkew", "realised.kde.skew", "{:.2f}", "moment skewness of the drawn Scott-bandwidth KDE"),
    _e("PFRealisedKdeBandwidth", "realised.kde.bandwidth", "{:.3f}",
       "KDE kernel s.d. in standardised units (Scott factor n^(-1/5))"),
    _e("PFRealisedKdeSd", "realised.kde.sd", "{:.3f}", "standard deviation of the drawn KDE (about 1 by construction)"),
    _e("PFRealisedLagOneAutocorr", "realised.lag1_autocorr", "{:.3f}",
       "lag-1 autocorrelation of the standardised realised levels"),
    _e("PFRealisedNeff", "realised.n_eff_ar1", "{:.1f}", "AR(1) effective sample size of the realised path"),
    _e("PFRealisedRatePct", "realised.discount_rate_pct", "{:.1f}", "discount rate applied to the realised levels, percent"),
    _e("PFRealisedModelRatePct", "realised.model_rate_pct", "{:.1f}", "risk-free rate of the calibrated model, percent"),
    # ------------------------------------------------------------ implied densities (Q): summary
    _e("PFRealisedQskewImpliedLo", "derived.qskew_clipped_lo", "{:.2f}",
       "most negative implied quantile skewness over the five maturities"),
    _e("PFRealisedQskewImpliedHi", "derived.qskew_clipped_hi", "{:.2f}",
       "least negative implied quantile skewness over the five maturities"),
    _e("PFRealisedQskewImpliedMean", "derived.qskew_clipped_mean", "{:.2f}",
       "mean implied quantile skewness over the five maturities"),
    _e("PFRealisedQskewImpliedLoTab", "derived.qskew_clipped_lo", "{:.3f}", "as above, 3 d.p."),
    _e("PFRealisedQskewImpliedHiTab", "derived.qskew_clipped_hi", "{:.3f}", "as above, 3 d.p."),
    _e("PFRealisedQskewRatio", "derived.qskew_ratio_realised_to_implied_mean", "{:.1f}",
       "realised quantile skewness divided by the mean implied one"),
    _e("PFRealisedQuartileBowleyImpliedLo", "derived.bowley_quartile_clipped_lo", "{:.2f}",
       "most negative implied quartile skewness"),
    _e("PFRealisedQuartileBowleyImpliedHi", "derived.bowley_quartile_clipped_hi", "{:.2f}",
       "least negative implied quartile skewness"),
    _e("PFRealisedClipMassMax", "derived.neg_mass_max", "sci2",
       "largest clipped (negative) mass of the raw density over the maturities"),
    _e("PFRealisedClipMassMin", "derived.neg_mass_min", "sci2", "smallest clipped mass over the maturities"),
    _e("PFRealisedClipEffectMax", "derived.clip_effect_abs_max", "sci1",
       "largest change of the quantile skewness caused by clipping and renormalising"),
    _e("PFRealisedFigFourGridDiffMax", "derived.w2_diff_raw_abs_max", "sci1",
       "largest |raw quantile skewness here - Figure 4 value| (grid effect only)"),
    _e("PFRealisedFigFourClippedDiffMax", "derived.w2_diff_clipped_abs_max", "sci1",
       "largest |plotted (clipped) quantile skewness - Figure 4 value| (clipping plus grid effect)"),
    _e("PFRealisedMassOutsideQuotedLoPct", "derived.mass_outside_quoted_pct_lo", "{:.2f}",
       "smallest probability mass outside a maturity's quoted strike range, percent"),
    _e("PFRealisedMassOutsideQuotedHiPct", "derived.mass_outside_quoted_pct_hi", "{:.1f}",
       "largest probability mass outside a maturity's quoted strike range, percent"),
    _e("PFRealisedMomentSkewImpliedLo", "derived.skew_moment_lo", "{:.3f}",
       "most negative implied moment skewness (supporting table)"),
    _e("PFRealisedMomentSkewImpliedHi", "derived.skew_moment_hi", "{:.3f}",
       "least negative implied moment skewness (supporting table)"),
    _e("PFRealisedTruncTrainedLongest", "derived.skew_trunc_trained_longest", "{:.2f}",
       "longest-maturity moment skewness truncated to the trained range [3600, 10000]"),
    _e("PFRealisedTruncTrainedLongestTab", "derived.skew_trunc_trained_longest", "{:.3f}", "as above, 3 d.p."),
    _e("PFRealisedTruncQuotedLongest", "derived.skew_trunc_quoted_longest", "{:.2f}",
       "longest-maturity moment skewness truncated to its quoted range [3600, 9000]"),
    _e("PFRealisedTruncQuotedLongestTab", "derived.skew_trunc_quoted_longest", "{:.3f}", "as above, 3 d.p."),
    _e("PFRealisedGAtLowestQuoteLongest", "derived.g_at_z_lo_longest", "{:.2f}",
       "plotted density at the lowest quoted strike for the longest maturity (not near zero)"),
]

# --------------------------------------------------------------------- per maturity (index word)
for _j, _w in enumerate(_WORDS):
    _p = f"per_tau.{_j}."
    ENTRIES += [
        _e(f"PFRealisedTauValue{_w}", _p + "tau", "{:.3f}", f"maturity {_j} in years"),
        _e(f"PFRealisedZLo{_w}", _p + "z_lo", "{:.2f}", "standardised position of the lowest quoted strike"),
        _e(f"PFRealisedZHi{_w}", _p + "z_hi", "{:.2f}", "standardised position of the highest quoted strike"),
        _e(f"PFRealisedGAtZLo{_w}", _p + "g_at_z_lo", "{:.3f}", "plotted density at the lowest quoted strike"),
        _e(f"PFRealisedGAtZHi{_w}", _p + "g_at_z_hi", "{:.3f}", "plotted density at the highest quoted strike"),
        _e(f"PFRealisedQskewImplied{_w}", _p + "qskew_clipped", "{:.3f}",
           "5/50/95% quantile skewness of the plotted (clipped) density"),
        _e(f"PFRealisedQskewRaw{_w}", _p + "qskew_raw", "{:.3f}",
           "5/50/95% quantile skewness of the raw (unclipped) density"),
        _e(f"PFRealisedClipEffect{_w}", _p + "clip_effect", "{:.4f}", "clipped minus raw quantile skewness"),
        _e(f"PFRealisedFigFourQskew{_w}", _p + "w2_qskew", "{:.3f}",
           "the Figure 4 value of the same statistic (W2 snapshot csv)"),
        _e(f"PFRealisedQuartileBowleyImplied{_w}", _p + "bowley_quartile_clipped", "{:.3f}",
           "25/50/75% quartile skewness of the plotted density"),
        _e(f"PFRealisedClipMass{_w}", _p + "neg_mass", "sci2", "clipped (negative) mass of the raw density"),
        _e(f"PFRealisedMassOutsideQuotedPct{_w}", _p + "mass_outside_quoted_pct", "{:.2f}",
           "probability mass outside the quoted strike range, percent"),
        _e(f"PFRealisedQuantileLowMinusLowestQuote{_w}", _p + "q05_minus_K_lo", "{:.0f}",
           "5% quantile minus the lowest quoted strike, index points (negative: below the lowest quote)"),
        _e(f"PFRealisedMomentSkewImplied{_w}", _p + "skew_moment", "{:.3f}",
           "moment skewness of the plotted density (supporting table)"),
        _e(f"PFRealisedTruncTrained{_w}", _p + "skew_trunc_trained", "{:.3f}",
           "moment skewness truncated to the trained range [3600, 10000]"),
        _e(f"PFRealisedTruncQuoted{_w}", _p + "skew_trunc_quoted", "{:.3f}",
           "moment skewness truncated to the maturity's quoted strike range"),
    ]

# ------------------------------------------------------------------ R2: horizon-aligned window
# Closes dated on or before the longest expiry (start + 0.871 y = the third Friday of June 2002).  Same
# trading-day discounting (4.5%, index/252) and standardisation as the full window, recomputed on that
# prefix; the "RFour" macros use the model's 4%.  Calendar-day discounting moves the quantile skewness
# by up to 0.005 (see aligned.sensitivity_calendar_day_discount); none of these displays changes by it.
ENTRIES += [
    _e("PFRealisedAlignedN", "aligned.n", "{:d}", "closes dated on or before the longest expiry"),
    _e("PFRealisedAlignedWindowYears", "aligned.window_years", "{:.2f}",
       "aligned window in years (trading days / 252); about the longest maturity"),
    _e("PFRealisedAlignedQskew", "aligned.qskew", "{:.2f}",
       "5/50/95% quantile skewness of the aligned closes (4.5% discount)"),
    _e("PFRealisedAlignedQskewRFour", "aligned.qskew_r04", "{:.2f}",
       "as above with the model's 4% discount rate"),
    _e("PFRealisedAlignedQuartile", "aligned.bowley_quartile", "{:.2f}",
       "25/50/75% quartile skewness of the aligned closes (4.5% discount)"),
    _e("PFRealisedAlignedQuartileRFour", "aligned.bowley_quartile_r04", "{:.2f}",
       "as above with the model's 4% discount rate"),
    _e("PFRealisedAlignedLagOne", "aligned.lag1_autocorr", "{:.3f}",
       "lag-1 autocorrelation of the aligned standardised closes"),
    _e("PFRealisedAlignedNEff", "aligned.n_eff_ar1", "{:.1f}", "AR(1) effective sample size of the aligned closes"),
    _e("PFRealisedAlignedFallPct", "aligned.fall_peak_to_trough_pct", "{:.0f}",
       "largest peak-to-trough fall within the aligned closes, percent of the peak"),
    _e("PFRealisedAlignedEndFallPct", "aligned.fall_end_to_start_pct_abs", "{:.0f}",
       "fall from the first to the last aligned close, percent"),
    _e("PFRealisedMonthsPast", "aligned.months_past_expiry", "{:.1f}",
       "months from the longest expiry to the last close of the plotted window"),
    _e("PFRealisedZlowN", "aligned.n_zlow_full", "{:d}",
       "full-window standardised closes more than one s.d. below the mean"),
    _e("PFRealisedZlowAfterN", "aligned.n_zlow_after_expiry", "{:d}",
       "how many of those are dated after the longest expiry"),
    _e("PFRealisedNAfter", "aligned.n_after_expiry", "{:d}", "closes of the plotted window dated after the longest expiry"),
    _e("PFRealisedQskewRFour", "realised.qskew_r04", "{:.2f}",
       "full-window 5/50/95% quantile skewness with the model's 4% discount rate"),
]

# ------------------------------------------------------------- R2: moment skewness per maturity
# Letters A..E = maturities 0.123 .. 0.871.  Full / Quoted: the clipped plotted density g on its full support /
# truncated to the maturity's quoted strike range.  Raw: the unclipped autodiff density, mass-normalised over its own
# grid (positive at A: the far-left negative excursion carries a large third-moment weight).
for _j, _l in enumerate("ABCDE"):
    ENTRIES += [
        _e(f"PFRealisedMomFull{_l}", f"per_tau.{_j}.skew_moment", "{:.2f}",
           "moment skewness of the clipped density, full support"),
        _e(f"PFRealisedMomQuoted{_l}", f"per_tau.{_j}.skew_trunc_quoted", "{:.2f}",
           "moment skewness of the clipped density truncated to the quoted strike range"),
        _e(f"PFRealisedMomRaw{_l}", f"per_tau.{_j}.skew_moment_raw", "{:.2f}",
           "moment skewness of the raw (unclipped, mass-normalised) density, full support"),
    ]

# ------------------------------------------------- R3: MAIN Figure 5 (aligned window) and Figure S1 (full window)
# Every entry below reads data/realised_aligned.json (its own `key`), not data/realised.json.  Model = 4.0%
# (main Figure 5), Orig = 4.5% (the original analysis; Figure S1).  Implied-density ranges are NOT repeated
# here: the 5/50/95% range is PFRealisedQskewImpliedLo / Hi and the quartile range
# PFRealisedQuartileBowleyImpliedLo / Hi (two decimals; they do not depend on the realised window).
# MainLagOne / MainNEff use the pairwise Pearson lag-1 correlation (np.corrcoef of z[:-1] and z[1:]); the "Acf" macros
# use the standard sample autocorrelation (Box-Jenkins form: one mean, one sum of squares), which is smaller here.
_AL = "realised_aligned"


def _a(macro, path, fmt, desc, **kw):
    return dict(macro=macro, key=_AL, path=path, fmt=fmt, desc=desc, **kw)


ENTRIES += [
    # ---- main Figure 5: closes up to the longest expiry, discounted at the model's 4.0%
    _a("PFRealisedMainN", "aligned.n", "{:d}", "closes dated on or before the longest expiry (main Figure 5)"),
    _a("PFRealisedMainStart", "aligned.start", "date", "first close of the aligned window", kind="text"),
    _a("PFRealisedMainExpiry", "aligned.expiry_date", "date",
       "longest expiry (tau = 0.871), the last day of the aligned window", kind="text"),
    _a("PFRealisedMainExpiryDays", "aligned.expiry_days_365_25", "{:d}",
       "days from the first close to the longest expiry (the ACT/365 count gives the same)"),
    _a("PFRealisedMainQskewModel", "aligned.model_rate.qskew", "{:.2f}",
       "5/50/95% quantile skewness of the aligned closes, discounted at the model's 4.0%"),
    _a("PFRealisedMainQskewOrig", "aligned.original_rate.qskew", "{:.2f}",
       "the same at the original analysis' 4.5% (continuity with Figure S1)"),
    _a("PFRealisedMainQuartileModel", "aligned.model_rate.bowley_quartile", "{:.2f}",
       "25/50/75% quartile skewness of the aligned closes, 4.0% discount"),
    _a("PFRealisedMainQuartileOrig", "aligned.original_rate.bowley_quartile", "{:.2f}",
       "the same at 4.5%"),
    _a("PFRealisedMainLagOne", "aligned.model_rate.lag1_autocorr", "{:.2f}",
       "lag-1 autocorrelation of the standardised aligned closes, 4.0% discount"),
    _a("PFRealisedMainNEff", "aligned.model_rate.n_eff_ar1", "{:.1f}",
       "AR(1) effective sample size of the aligned closes, 4.0% discount"),
    _a("PFRealisedMainLagOneAcf", "aligned.model_rate.lag1_acf_standard", "{:.2f}",
       "standard (Box-Jenkins) lag-1 sample autocorrelation of the aligned closes, 4.0% discount"),
    _a("PFRealisedMainNEffAcf", "aligned.model_rate.n_eff_acf", "{:.1f}",
       "AR(1) effective sample size n(1-rho)/(1+rho) with the standard lag-1 autocorrelation, 4.0% discount"),
    _a("PFRealisedMainFallPct", "aligned.fall_peak_to_trough_pct", "{:.0f}",
       "largest peak-to-trough fall within the aligned closes, percent of the peak"),
    _a("PFRealisedMainEndFallPct", "aligned.fall_start_to_end_pct", "{:.0f}",
       "fall from the first to the last aligned close, percent"),
    _a("PFRealisedMainZlowN", "aligned.model_rate.n_zlow", "{:d}",
       "aligned closes more than one s.d. below the aligned mean (aligned standardisation, 4.0%)"),
    # ---- Figure S1: the committed full 316-close window, original 4.5% unless stated
    _a("PFRealisedExtQskewOrig", "full.original_rate.qskew", "{:.2f}",
       "5/50/95% quantile skewness of the full 316-close window, original 4.5% discount (Figure S1)"),
    _a("PFRealisedExtQskewModel", "full.model_rate.qskew", "{:.2f}",
       "the same discounted at the model's 4.0%"),
    _a("PFRealisedExtQuartileOrig", "full.original_rate.bowley_quartile", "{:.2f}",
       "25/50/75% quartile skewness of the full window, 4.5% discount"),
    _a("PFRealisedExtLagOne", "full.original_rate.lag1_autocorr", "{:.2f}",
       "lag-1 autocorrelation of the standardised full-window closes, 4.5% discount"),
    _a("PFRealisedExtMonthsPast", "full.months_past_expiry", "{:.1f}",
       "months from the longest expiry to the last close of the full window"),
]
