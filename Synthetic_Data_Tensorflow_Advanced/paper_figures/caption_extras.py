"""Integrator-level macro entries: the numbers the final captions and FIGURES.md need that the
per-figure registries (pfnumbers/<key>.py) do not provide at the required precision or form.

The per-figure registries are frozen; this module adds, WITHOUT touching them,

* GENERAL   the document-wide macros (quote date, spot, rate, call counts, the five maturities, the
            trained strike range, figure numbers);
* EXTRAS    caption-precision variants (prefix ``PFX``) of numbers that exist in a registry at a
            different number of digits, plus a few numbers no registry carries (dates, fit-window
            edges, the strike at which the recovered and lognormal densities cross, ...);
* BOUNDS    registry macros that a caption uses as a bound ("at most X"): make_numbers.py hard-fails
            unless the formatted value is still a true bound of the stored value.

Entry format (same as pfnumbers/__init__.py plus a data key)::

    dict(key="bsbench", macro="PFXBsbQrecB", path="per_tau.1.Q_rec_pct", fmt="{:.1f}", desc="...")

Optional fields

    kind   "math" (default; the value is wrapped in \\ensuremath) or "text" (plain text)
    bound  "upper" | "lower": the formatted value must be >= (upper) / <= (lower) the stored one; the
           value is rounded in that direction (ceiling / floor at the precision of ``fmt``)
    fn     callable(meta) -> number, instead of a dot-path (``path`` then only documents the formula)

``fmt`` is a full str.format string, "sci0".."sci3" (mantissa decimals; typeset a\\times10^{b}) or
"date" (ISO date -> "7 Aug 2001").  Directed rounding supports "{:.Nf}" and "sciN" only.

Macro names are letters only and start with PF; per-maturity macros use the letter / word suffixes of
the registries (A..E = 0.123 .. 0.871; One..Five).
"""

_LETTERS = "ABCDE"
_WORDS = ("One", "Two", "Three", "Four", "Five")

# ------------------------------------------------------------------------------ general ----
GENERAL = [
    dict(key="dax_rawfd", macro="PFQuoteDate", path="quote_date", fmt="{}", kind="text",
         desc="quote date of the option data"),
    dict(key="dax_rawfd", macro="PFSpot", path="S0", fmt="{:.2f}", desc="spot level S0 of the DAX"),
    dict(key="dax_rawfd", macro="PFRate", path="r", fmt="{:.2f}", desc="risk-free rate r (per annum)"),
    dict(key="dax_rawfd", macro="PFNCalls", path="n_calls", fmt="{:d}",
         desc="call quotes used, all maturities (no 'active' filter)"),
    dict(key="dax_rawfd", macro="PFNInterior", path="n_interior_total", fmt="{:d}",
         desc="interior strikes (three-point second differences), all maturities"),
    *[dict(key="selfconsistency", macro=f"PFTau{L}", path=f"taus.{i}", fmt="{:.3f}",
           desc=f"maturity {i + 1} of 5, years")
      for i, L in enumerate(_LETTERS)],
    dict(key="dax_rawfd", macro="PFKTrainLo", path="trained_range.0", fmt="{:.0f}",
         desc="lower end of the trained strike range"),
    dict(key="dax_rawfd", macro="PFKTrainHi", path="trained_range.1", fmt="{:.0f}",
         desc="upper end of the trained strike range"),
    dict(key="extraction_check", macro="PFKGridLo", path="K_range.0", fmt="{:.0f}",
         desc="lowest strike of the full-support grid (extended-strike grid)"),
    dict(key="extraction_check", macro="PFKGridHi", path="K_range.1", fmt="{:.0f}",
         desc="highest strike of the full-support grid (extended-strike grid)"),
]

# Figure numbers come from manifest.FIGURES (pseudo data key "manifest"; see make_numbers.py).
FIGURE_NUMBER_MACROS = (
    ("PFnumDax", "dax_rawfd"), ("PFnumSelf", "selfconsistency"), ("PFnumIvs", "ivsmile"),
    ("PFnumBsb", "bsbench"), ("PFnumReal", "realised"), ("PFnumOption", "option_vs_dax"),
    ("PFnumSynth", "synth_benchmark"), ("PFnumExt", "extraction_check"),
)


# ------------------------------------------------------------------------------- computed ----
def _max_gap_h10_h20(meta):
    """Largest |F_digital(h=10) - F_digital(h=20)| over the five maturities."""
    return max(abs(r["F_digital_h10"] - r["F_digital_h20"]) for r in meta["per_tau"])


def _max_gap_h5_h10(meta):
    """Largest |F_digital(h=5) - F_digital(h=10)| over the five maturities."""
    return max(abs(r["F_digital_h5"] - r["F_digital_h10"]) for r in meta["per_tau"])


def _other_runs(meta):
    """Runs of the pool each run is compared with in Figure 2(b): all runs but its own."""
    return meta["provenance"]["n_runs"] - 1


def _arb_over_diff(meta):
    """Smallest accepted |recovered - Black-Scholes| difference over the bound on the far-tail negativity effect."""
    p = meta["pooled"]
    return p["smallest_abs_diff_accepted"] / p["arb_cdf_negativity_bound_max_bound"]


def _clip_share(i):
    """Largest clipping shift of route A's distribution function as a share (percent) of the pooled KS, maturity index i."""
    def fn(meta):
        p = meta["per_tau"][i]
        return 100.0 * p["clip_cdf_shift"] / p["ks_pooled"]
    return fn


def _q05_below_lowest_quote(meta):
    """Points by which the 5% quantile of the recovered density at tau = 0.2 lies below the lowest quoted strike."""
    return meta["footnote"]["lowest_quote"] - meta["per_tau"][1]["qskew_quantiles_rec"][0]


def _bracket_margin(i):
    """Q_lo - Q_BS (percentage points): by how much the lower end of the quote bracket exceeds Black-Scholes, maturity index i."""
    def fn(meta):
        q = meta["per_tau"][i]["quote_bracket"]
        return q["Q_lo_pct"] - q["bs_pct"]
    return fn


def _price_dev_over_eps(meta):
    """Largest gap of the A1 quote prices from the PDE truth, in units of the DAX rounding bound eps = 0.0005."""
    return meta["caption"]["quote_exact_vs_truth_price_dev"] / 0.0005


# --------------------------------------------------------------------------------- extras ----
_BSB_LETTER_IDX = tuple(zip("BCDE", (1, 2, 3, 4)))         # accepted maturities of Figure 4

EXTRAS = [
    # ---- Figure 2: pooled KS at three significant figures -------------------------------
    dict(key="selfconsistency", macro="PFXSelfPooledKsMin", path="derived.aggregate.pooled_ks_min",
         fmt="sci2", desc="smallest pooled KS (640,000 paths) over maturities, 3 s.f."),
    dict(key="selfconsistency", macro="PFXSelfPooledKsMax", path="derived.aggregate.pooled_ks_max",
         fmt="sci2", desc="largest pooled KS (640,000 paths) over maturities, 3 s.f."),

    dict(key="selfconsistency", macro="PFXSelfMaxGapProdPct", path="derived.per_tau.2.max_gap_rel_peak_seed42_pct",
         fmt="{:.2f}",
         desc="largest gap of the seed-42 production run from the curvature density at tau = 0.373, percent of "
              "the peak, 2 d.p. (the 16-run mean's is PFSelfMaxGapPctThree)"),
    dict(key="selfconsistency", macro="PFXSelfIidMedian", path="reference_iid.q50", fmt="{:.4f}",
         desc="median KS distance of 40,000 i.i.d. draws from the exact law (Kolmogorov reference)"),
    dict(key="selfconsistency", macro="PFXSelfIidQNinetyFive", path="reference_iid.q95", fmt="{:.4f}",
         desc="95th percentile of the KS distance of 40,000 i.i.d. draws from the exact law"),
    dict(key="selfconsistency", macro="PFXSelfMaxGapMeanPct", path="panel_a.max_gap_mean_pct", fmt="{:.2f}",
         bound="upper",
         desc="largest gap of the 16-run mean from the curvature density at tau = 0.373, percent of the peak, "
              "2 d.p., rounded up (the caption's 'at most')"),
    dict(key="selfconsistency", macro="PFXSelfBandSePct", path="panel_a.band_se_halfwidth_max_pct_peak",
         fmt="{:.2f}", bound="upper",
         desc="largest half-width of the +-2 s.e. band of the 16-run mean, percent of the peak, rounded up"),
    dict(key="selfconsistency", macro="PFXSelfPooledKsLo", path="derived.aggregate.pooled_ks_min", fmt="sci1",
         desc="smallest pooled KS (640,000 paths) over maturities, 2 s.f. (the caption's range)"),
    dict(key="selfconsistency", macro="PFXSelfPooledKsHi", path="derived.aggregate.pooled_ks_max", fmt="sci1",
         desc="largest pooled KS (640,000 paths) over maturities, 2 s.f. (the caption's range)"),
    dict(key="selfconsistency", macro="PFXSelfClipShareA", fn=_clip_share(0), fmt="{:.1f}",
         path="100 * per_tau.0.clip_cdf_shift / per_tau.0.ks_pooled",
         desc="clipping shift of route A's distribution function as a share of the pooled KS, percent, tau = 0.123 "
              "(the registry's PFSelfClipShareLoPct/HiPct cover tau >= 0.373)"),
    dict(key="selfconsistency", macro="PFXSelfClipShareB", fn=_clip_share(1), fmt="{:.1f}",
         path="100 * per_tau.1.clip_cdf_shift / per_tau.1.ks_pooled",
         desc="the same share, percent, tau = 0.200"),
    dict(key="selfconsistency", macro="PFXSelfOtherRuns", fn=_other_runs, fmt="{:d}",
         path="provenance.n_runs - 1",
         desc="runs in the pool each run is compared with (all but its own), Figure 2(b) reference"),

    # ---- Figure 3 -----------------------------------------------------------------------
    dict(key="ivsmile", macro="PFXIvsUndefKLo", path="undefined.K.0", fmt="{:.0f}",
         desc="lowest strike with no implied volatility (price below discounted intrinsic value), tau = 0.123"),
    dict(key="ivsmile", macro="PFXIvsUndefKHi", path="undefined.K.2", fmt="{:.0f}",
         desc="highest strike with no implied volatility (price below discounted intrinsic value), tau = 0.123"),
    dict(key="ivsmile", macro="PFXIvsFarPMax", path="upside_far_0373.P_max", fmt="{:.3f}",
         desc="highest market price among the far upside quotes, tau = 0.373, index points, 3 d.p."),
    dict(key="ivsmile", macro="PFXIvsShortPmaxC", path="upside_shortfall.per_tau.0.P_max", fmt="{:.1f}",
         desc="highest market price among the quotes of the upside shortfall, tau = 0.373 (the price at its first "
              "strike K = 7200), index points, 1 d.p."),

    # ---- Figure 4: recovered / Black-Scholes downside probability, one decimal ----------
    *[dict(key="bsbench", macro=f"PFXBsbQrec{L}", path=f"per_tau.{i}.Q_rec_pct", fmt="{:.1f}",
           desc=f"recovered Q(S < 0.8F), percent, 1 d.p., tau index {i}")
      for L, i in _BSB_LETTER_IDX],
    *[dict(key="bsbench", macro=f"PFXBsbQbs{L}", path=f"per_tau.{i}.Q_bs_pct", fmt="{:.1f}",
           desc=f"Black-Scholes Q(S < 0.8F), percent, 1 d.p., tau index {i}")
      for L, i in _BSB_LETTER_IDX],
    dict(key="bsbench", macro="PFXBsbQskewRecMin", path="pooled.qskew_rec_min", fmt="{:.3f}",
         desc="most negative recovered 5/50/95% quantile skewness over maturities, 3 d.p."),
    dict(key="bsbench", macro="PFXBsbQskewRecMax", path="pooled.qskew_rec_max", fmt="{:.3f}",
         desc="least negative recovered 5/50/95% quantile skewness over maturities, 3 d.p."),
    dict(key="bsbench", macro="PFXBsbQskewBsMin", path="pooled.qskew_bs_min", fmt="{:.3f}",
         desc="smallest Black-Scholes 5/50/95% quantile skewness over maturities, 3 d.p."),
    dict(key="bsbench", macro="PFXBsbQskewBsMax", path="pooled.qskew_bs_max", fmt="{:.3f}",
         desc="largest Black-Scholes 5/50/95% quantile skewness over maturities, 3 d.p."),
    *[dict(key="bsbench", macro=f"PFXBsbQskewRec{L}", path=f"per_tau.{i}.qskew_rec", fmt="{:.3f}",
           desc=f"recovered 5/50/95% quantile skewness of S_T, 3 d.p., tau index {i}")
      for i, L in enumerate("ABCDE")],
    *[dict(key="bsbench", macro=f"PFXBsbQskewBs{L}", path=f"per_tau.{i}.qskew_bs", fmt="{:.3f}",
           desc=f"Black-Scholes 5/50/95% quantile skewness of S_T, 3 d.p., tau index {i}")
      for i, L in enumerate("ABCDE")],
    dict(key="bsbench", macro="PFXBsbQskewRecMaxFine", path="pooled.qskew_rec_max", fmt="{:.4f}",
         desc="least negative recovered 5/50/95% quantile skewness over maturities, 4 d.p."),
    dict(key="bsbench", macro="PFXBsbQskewRecMinFine", path="pooled.qskew_rec_min", fmt="{:.4f}",
         desc="most negative recovered 5/50/95% quantile skewness over maturities, 4 d.p."),
    dict(key="bsbench", macro="PFXBsbCrossX", path="panel_a.crossings_x.0", fmt="{:.2f}",
         desc="log-moneyness x below which the recovered density exceeds the lognormal one (first crossing)"),
    dict(key="bsbench", macro="PFXBsbAlpha", path="constants.alpha", fmt="{:g}",
         desc="downside threshold, K* = alpha F"),
    dict(key="bsbench", macro="PFXBsbFootTau", path="footnote.tau", fmt="{:g}",
         desc="maturity of the support-margin footnote, written as in the footnote"),
    dict(key="bsbench", macro="PFXBsbIvErrA", path="per_tau.0.acc.iv_err_vp", fmt="{:.2f}",
         desc="IV error (density minus market) at the quote nearest 0.8F, tau = 0.123, vol points, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbPxErrA", path="per_tau.0.acc.price_err_nn", fmt="{:.2f}",
         desc="NN minus market price at that quote, tau = 0.123, index points, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbAbsErrA", path="per_tau.0.acc.abs_iv_err_vp", fmt="{:.2f}",
         desc="absolute IV error at the quote nearest 0.8F, tau = 0.123, vol points, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbQfiveBelowB", fn=_q05_below_lowest_quote, fmt="{:.0f}",
         path="footnote.lowest_quote - per_tau.1.qskew_quantiles_rec.0",
         desc="points by which the 5% quantile of the recovered (unclipped) density at tau = 0.2 lies below the "
              "lowest quoted strike (Figure 5's clipped density: PFRealisedQuantileLowMinusLowestQuoteTwo)"),
    dict(key="bsbench", macro="PFXBsbArbOverDiff", fn=_arb_over_diff, fmt="{:.0f}",
         path="pooled.smallest_abs_diff_accepted / pooled.arb_cdf_negativity_bound_max_bound",
         desc="smallest accepted |recovered - Black-Scholes| difference over the bound on the far-tail "
              "negativity effect (about 17)"),
    dict(key="bsbench", macro="PFXBsbMarginLine", path="acceptance.rule.w2.support_margin.line", fmt="{:d}",
         desc="line of the support-margin constant in the W2 analysis code (pub_ivbs_analysis.py)"),
    dict(key="bsbench", macro="PFXBsbTolLine", path="acceptance.rule.w2.fit_tolerance.line", fmt="{:d}",
         desc="line of the fit-tolerance constant in the W2 analysis code (pub_ivbs_analysis.py)"),
    dict(key="bsbench", macro="PFXBsbFdPrimary", path="constants.fd_primary", fmt="{:g}",
         desc="central-difference half-width h of the primary digital price, strike units"),
    dict(key="bsbench", macro="PFXBsbFdTolBrief", path="derived.checks.fd_tol_brief", fmt="sci0",
         desc="agreement asked for between the three difference steps h = 5, 10, 20"),
    dict(key="bsbench", macro="PFXBsbFdGapTenTwenty", fn=_max_gap_h10_h20, bound="upper", fmt="sci0",
         path="max over maturities of |F_digital(h=10) - F_digital(h=20)|",
         desc="largest disagreement between the h = 10 and h = 20 digital prices (rounded up, 1 s.f.)"),
    dict(key="bsbench", macro="PFXBsbFdGapFiveTen", fn=_max_gap_h5_h10, bound="upper", fmt="sci1",
         path="max over maturities of |F_digital(h=5) - F_digital(h=10)|",
         desc="largest disagreement between the h = 5 and h = 10 digital prices (rounded up, 2 s.f.)"),

    dict(key="bsbench", macro="PFXBsbCnnNoiseMin", path="pooled.cnn_noise_sigma_min", fmt="sci1",
         desc="smallest evaluation-noise s.d. of the cached float32 NN call price, index points"),
    dict(key="bsbench", macro="PFXBsbCnnNoiseMax", path="pooled.cnn_noise_sigma_max", fmt="sci1",
         desc="largest evaluation-noise s.d. of the cached float32 NN call price, index points"),
    dict(key="bsbench", macro="PFXBsbFdNoiseFiveMax", path="pooled.fd_noise_h5_max", fmt="sci1", bound="upper",
         desc="largest noise of the h = 5 central difference caused by that evaluation noise (rounded up)"),

    # ---- Figure 4, R3: model-free brackets of Q(S_T < 0.8 F_T) from first differences of the quotes; two decimals
    #      (nearest rounding) for the prose of FIGURES.md.  No bound word is used with them: the registry's
    #      PFBsbBr* macros (rounded outwards) and PFBsbNnOutMaxPp carry the bound statements. ----
    dict(key="bsbench", macro="PFXBsbNnOutA", path="per_tau.0.quote_bracket.nn_outside_pp", fmt="{:.2f}",
         desc="distance (percentage points) by which the network's Q lies outside its quote bracket, tau = 0.123 "
              "(excluded maturity; below the bracket)"),
    dict(key="bsbench", macro="PFXBsbNnOutC", path="per_tau.2.quote_bracket.nn_outside_pp", fmt="{:.2f}",
         desc="the same distance at tau = 0.373 (above the degenerate bracket), percentage points, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbNnOutD", path="per_tau.3.quote_bracket.nn_outside_pp", fmt="{:.2f}",
         desc="the same distance at tau = 0.603 (below the bracket), percentage points, 2 d.p."),
    *[dict(key="bsbench", macro=f"PFXBsbBrMargin{L}", fn=_bracket_margin(i), fmt="{:.2f}",
           path=f"per_tau.{i}.quote_bracket.Q_lo_pct - per_tau.{i}.quote_bracket.bs_pct",
           desc=f"lower end of the quote bracket minus the Black-Scholes probability, percentage points, 2 d.p., "
                f"tau index {i}")
      for L, i in (("C", 2), ("D", 3), ("E", 4))],
    dict(key="bsbench", macro="PFXBsbBrPointC", path="per_tau.2.quote_bracket.Q_lo_pct", fmt="{:.2f}",
         desc="the (degenerate) quote bracket at tau = 0.373: lower end = upper end, percent, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbBrLoFineA", path="per_tau.0.quote_bracket.Q_lo_pct", fmt="{:.2f}",
         desc="lower end of the quote bracket at tau = 0.123, percent, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbBrHiFineA", path="per_tau.0.quote_bracket.Q_hi_pct", fmt="{:.2f}",
         desc="upper end of the quote bracket at tau = 0.123, percent, 2 d.p."),
    dict(key="bsbench", macro="PFXBsbNnPctFineA", path="per_tau.0.quote_bracket.nn_pct", fmt="{:.2f}",
         desc="the network's Q(S < 0.8F) at tau = 0.123, percent, 2 d.p."),

    # ---- Figure 5 ---------------------------------------------------------------------
    dict(key="realised", macro="PFXRealisedStart", path="realised.start", fmt="date", kind="text",
         desc="first close of the realised window"),
    dict(key="realised", macro="PFXRealisedEnd", path="realised.end", fmt="date", kind="text",
         desc="last close of the realised window"),
    dict(key="realised", macro="PFXRealisedExpiry", path="aligned.expiry_date", fmt="date", kind="text",
         desc="longest expiry (tau = 0.871), the end of the horizon-aligned window"),
    # Correction pass v2: names for the implied 25/50/75% quartile skewness that the captions and the FIGURES prose may use.
    # Each alias reads the same data path in the same format as the registry macro it mirrors (named in its description),
    # so the two values cannot differ; the registry names stay as they are and are used nowhere in prose.
    dict(key="realised", macro="PFXRealisedQuartileImpliedLo", path="derived.bowley_quartile_clipped_lo", fmt="{:.2f}",
         desc="alias of PFRealisedQuartileBowleyImpliedLo: most negative implied 25/50/75% quartile skewness (clipped "
              "densities), 2 d.p."),
    dict(key="realised", macro="PFXRealisedQuartileImpliedHi", path="derived.bowley_quartile_clipped_hi", fmt="{:.2f}",
         desc="alias of PFRealisedQuartileBowleyImpliedHi: least negative implied 25/50/75% quartile skewness (clipped "
              "densities), 2 d.p."),
    *[dict(key="realised", macro=f"PFXRealisedQuartileImplied{w}", path=f"per_tau.{i}.bowley_quartile_clipped",
           fmt="{:.3f}",
           desc=f"alias of PFRealisedQuartileBowleyImplied{w}: 25/50/75% quartile skewness of the plotted (clipped) "
                f"density at maturity {i + 1} of 5, 3 d.p.")
      for i, w in enumerate(_WORDS)],
    dict(key="realised", macro="PFXRealisedQuartileFull", path="realised.bowley_quartile", fmt="{:.2f}",
         desc="quartile (25/50/75%) skewness of the full realised window, 2 d.p."),
    dict(key="realised", macro="PFXRealisedMomGapMin", path="derived.moment_skew_full_minus_quoted_abs_min",
         fmt="{:.2f}", bound="lower",
         desc="smallest |moment skewness on the full support - moment skewness within the quoted strikes| over the five "
              "maturities, 2 d.p., rounded down (the threshold of the extrapolation-dependence claim is 0.1)"),
    dict(key="realised", macro="PFXRealisedClipEffectMax", path="derived.clip_effect_abs_max",
         fmt="sci2", bound="upper",
         desc="largest change of the quantile skewness caused by clipping and renormalising (rounded up, 3 s.f.)"),
    dict(key="realised", macro="PFXRealisedQskewRFourTab", path="realised.qskew_r04", fmt="{:.3f}",
         desc="realised 5/50/95% quantile skewness of the full window discounted at the model's 4%, 3 d.p."),
    dict(key="realised", macro="PFXRealisedKGridLo", path="grid.K_lo", fmt="{:.0f}",
         desc="lowest strike of the full-support grid"),
    dict(key="realised", macro="PFXRealisedKGridHi", path="grid.K_hi", fmt="{:.0f}",
         desc="highest strike of the full-support grid"),
    *[dict(key="realised", macro=f"PFXRealisedKLo{w}", path=f"per_tau.{i}.K_lo", fmt="{:.0f}",
           desc=f"lowest quoted strike, maturity index {i} ({w})")
      for i, w in enumerate(_WORDS)],
    *[dict(key="realised", macro=f"PFXRealisedKHi{w}", path=f"per_tau.{i}.K_hi", fmt="{:.0f}",
           desc=f"highest quoted strike, maturity index {i} ({w})")
      for i, w in enumerate(_WORDS)],

    # ---- Appendix A1 ------------------------------------------------------------------
    dict(key="synth_benchmark", macro="PFXSynthNoisySeed", path="caption.noisy.seed", fmt="{:d}",
         desc="seed of the noise realisation drawn in panel (b)"),
    # the registry macros PFSynthNNMed* / PFSynthNNMax* print one decimal (pinned by tests/test_synth_benchmark.py);
    # the caption needs two, because one decimal understates the upper end of the range (1.63 -> 1.6)
    dict(key="synth_benchmark", macro="PFXSynthNNMedZero", path="caption.nn_median_pct.0", fmt="{:.2f}",
         desc="median NN density error on exact data, percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNMedLow", path="caption.nn_median_pct.1", fmt="{:.2f}",
         desc="median NN density error at 0.1 vol pt, percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNMedMid", path="caption.nn_median_pct.2", fmt="{:.2f}",
         desc="median NN density error at 0.3 vol pt (the pool of panel (b)), percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNMedHigh", path="caption.nn_median_pct.3", fmt="{:.2f}",
         desc="median NN density error at 1.0 vol pt, percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNMedLo", path="caption.nn_median_lo_pct", fmt="{:.2f}",
         desc="smallest NN median error over the four noise levels, percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNMedHi", path="caption.nn_median_hi_pct", fmt="{:.2f}",
         desc="largest NN median error over the four noise levels, percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNMaxHigh", path="caption.nn_max_pct.3", fmt="{:.2f}",
         desc="largest NN density error at 1.0 vol pt (the worst of all 40 runs), percent, 2 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthNNNegFracMax", path="caption.nn_neg_frac_max_pct", fmt="{:.1f}",
         bound="upper",
         desc="largest share of dense NN points below zero in any of the 40 runs, percent, 1 d.p., rounded up"),
    dict(key="synth_benchmark", macro="PFXSynthPriceDevUb", path="caption.quote_exact_vs_truth_price_dev",
         fmt="{:.3f}", bound="upper",
         desc="largest gap between the quote files' exact prices and the PDE truth at tau = 0.373, "
              "index points, rounded up (the caption's 'within')"),
    dict(key="synth_benchmark", macro="PFXSynthPriceDevFine", path="caption.quote_exact_vs_truth_price_dev",
         fmt="{:.4f}",
         desc="largest gap between the quote files' exact prices and the PDE truth at tau = 0.373, index points, 4 d.p."),
    dict(key="synth_benchmark", macro="PFXSynthPriceDevOverEps", fn=_price_dev_over_eps, fmt="{:.0f}",
         path="caption.quote_exact_vs_truth_price_dev / 0.0005",
         desc="that largest gap in units of the DAX rounding bound eps = 0.0005 (about 73)"),

    # ---- Appendix A2: edges of the two fit windows ------------------------------------
    dict(key="extraction_check", macro="PFXExtRoundHHi", path="slopes.round.h_hi", fmt="{:g}",
         desc="upper end of the small-step fit window (round-off branch)"),
    dict(key="extraction_check", macro="PFXExtTruncHLo", path="slopes.trunc.h_lo", fmt="{:g}",
         desc="lower end of the large-step fit window (truncation branch)"),
]

# --------------------------------------------------------------------------------- bounds ----
# Registry macros that the captions use as a bound.  make_numbers.py verifies each: the formatted
# value must be >= ("upper") or <= ("lower") the stored value, so "at most X" stays literally true.
BOUNDS = {
    "PFSelfMaxGapPctThree": "upper",      # F2: curves differ by at most 0.8% of the peak
    "PFIvsMaxDensNn": "upper",            # F3: density minus NN, tau = 0.123, vol points
    "PFIvsMaxDensNnRest": "upper",        # F3: density minus NN, tau >= 0.200, vol points
    "PFIvsMaxCfCnn": "upper",             # F3: density minus NN, price, index points
    "PFRealisedClipMassMax": "upper",     # F5: clipped mass
    "PFBsbGapNormMax": "upper",           # F4 notes: legacy normalised value sits up to this far below the primary
    "PFBsbFdSpreadMax": "upper",          # F4 notes: the three difference steps agree to this at tau = 0.603
    # --- revision R2 ---
    # figC stores the *_bound fields already rounded in the stated direction; the checks here make sure that the
    # printed number is still a true bound of the stored (unrounded) one.
    "PFIvsFarUpPmaxA": "upper",           # F3: market prices of at most 0.24 index points (tau = 0.123, x > 0.2)
    "PFBsbQskewQuoteRangeHiA": "upper",   # F4 notes: resolution intervals of the quote-based skewness
    "PFBsbQskewQuoteRangeHiC": "upper",
    "PFBsbQskewQuoteRangeHiD": "upper",
    "PFBsbQskewQuoteUbB": "upper",
    "PFBsbQskewQuoteUbE": "upper",
    "PFBsbQskewQuoteHiUbB": "upper",       # figC, final round: the same bound at tau = 0.2
    "PFBsbQskewQuoteHiUbE": "upper",
    "PFBsbTolRobustLo": "upper",          # F4 notes: tolerances from this value on give the same exclusion
    "PFBsbArbBound": "upper",             # F4 notes: effect bound of the far-tail negativity
    "PFSelfClipShiftMax": "upper",        # F2: clipping effect of at most 3.5e-4 (also flagged in the registry)
    "PFSelfClipShiftGridMax": "upper",
    "PFIvsArbQminA": "lower",             # F3: "down to -3.0e-4" is a lower bound of the (negative) minimum
    "PFIvsArbQminAll": "lower",
    "PFBsbQskewQuoteRangeLoA": "lower",
    "PFBsbQskewQuoteRangeLoC": "lower",
    "PFBsbQskewQuoteRangeLoD": "lower",
    "PFBsbTolRobustHi": "lower",          # F4 notes: ... up to (not including) this value
    "PFSelfFracOutsidePct": "lower",      # F2: the difference leaves the dark band over 25% of the window
    "PFSelfBandSdPct": "upper",           # FIGURES F2: the light band has a half-width of at most 2.22% of the peak
    "PFIvsArbQminOverNoiseMin": "lower",  # FIGURES F3: the minima are at least 16 s.d. of the float32 noise
    "PFSynthNNNegMassMax": "upper",       # A1: negative mass of up to 1.3e-3
    # --- revision R3: figC's model-free brackets of Q(S_T < 0.8 F_T) (the *_bound fields are stored rounded outwards) ---
    "PFBsbNnOutMaxPp": "upper",           # F4: the NN lies within 0.2 percentage points of the brackets
    "PFBsbBrLoA": "lower",                # F4 notes: bracket ends, lower ends rounded down, upper ends rounded up
    "PFBsbBrLoC": "lower",
    "PFBsbBrLoD": "lower",
    "PFBsbBrLoE": "lower",
    "PFBsbBrHiA": "upper",
    "PFBsbBrHiC": "upper",
    "PFBsbBrHiD": "upper",
    "PFBsbBrHiE": "upper",
    "PFBsbBrUbB": "upper",                # F4: at tau = 0.2 the quotes give only an upper bound of 7.1% (7.01% before rounding up)
    "PFBsbBrRoundMax": "upper",           # F4 notes: rounding half-width of one first-difference Q, at most 1.1e-5
    # the shortfall range "33-99% below the market" (F3, F4 captions) contains the true range [33.2, 98.96]; "at least 33%" (F4 notes)
    "PFIvsShortRelMinC": "lower",
    "PFIvsShortRelMaxC": "upper",
}
