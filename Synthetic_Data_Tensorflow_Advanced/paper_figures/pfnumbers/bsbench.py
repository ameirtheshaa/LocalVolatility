"""Caption / text numbers of Main Figure 4 (bsbench): macro registry.

Each entry points into the meta of data/bsbench.json (dot-path; integer components index lists,
the per-maturity list `per_tau` is in manifest.TAUS order).  Macro names are letters only; the
maturity letter suffix is A = 0.123, B = 0.200, C = 0.373, D = 0.603, E = 0.871.

Probabilities are Q(S_tau < 0.8 F_tau) in PERCENT (the recovered value is the digital price read
off the NN call surface; no normalisation).  "Pp" = percentage points, recovered minus
Black-Scholes.  Quantile skewness is the 5/50/95% quantile skewness of S_T (price level).
Negative values print with an ASCII hyphen-minus.
"""

TAU_LETTERS = "ABCDE"
TAU_TEXT = {"A": "0.123", "B": "0.200", "C": "0.373", "D": "0.603", "E": "0.871"}


def _per_tau(stem, path_tail, fmt, what, letters=TAU_LETTERS):
    """One entry per maturity letter: macro PF<stem><letter>, path per_tau.<i>.<path_tail>."""
    return [dict(macro=f"{stem}{letter}", path=f"per_tau.{TAU_LETTERS.index(letter)}.{path_tail}",
                 fmt=fmt, desc=f"{what}, tau = {TAU_TEXT[letter]}")
            for letter in letters]


ENTRIES = [
    # ---- panel (b): downside probability, recovered vs Black-Scholes ----
    *_per_tau("PFBsbQrec", "Q_rec_pct", "{:.2f}", "recovered Q(S < 0.8F), percent"),
    *_per_tau("PFBsbQbs", "Q_bs_pct", "{:.2f}", "Black-Scholes Q(S < 0.8F), percent"),
    *_per_tau("PFBsbRatio", "ratio", "{:.1f}", "ratio of recovered to Black-Scholes Q(S < 0.8F)",
              letters="BCDE"),
    dict(macro="PFBsbRatioA", path="per_tau.0.ratio", fmt="{:.0f}",
         desc="ratio of recovered to Black-Scholes Q(S < 0.8F), tau = 0.123 (excluded from the headline)"),
    *_per_tau("PFBsbDiffPp", "diff_pp", "{:.1f}", "recovered minus Black-Scholes Q(S < 0.8F), percentage points"),
    dict(macro="PFBsbQrecHead", path="per_tau.2.Q_rec_pct", fmt="{:.1f}",
         desc="headline: recovered Q(S < 0.8F) at tau = 0.373, percent"),
    dict(macro="PFBsbQbsHead", path="per_tau.2.Q_bs_pct", fmt="{:.1f}",
         desc="headline: Black-Scholes Q(S < 0.8F) at tau = 0.373, percent"),
    *_per_tau("PFBsbSigma", "sigma_atm_pct", "{:.1f}", "ATM-forward implied vol, percent"),
    # ---- quantile skewness of S_T ----
    *_per_tau("PFBsbQskewRec", "qskew_rec", "{:.2f}", "recovered 5/50/95% quantile skewness of S_T"),
    *_per_tau("PFBsbQskewBs", "qskew_bs", "{:.2f}", "Black-Scholes 5/50/95% quantile skewness of S_T"),
    dict(macro="PFBsbQskewRecMin", path="pooled.qskew_rec_min", fmt="{:.2f}",
         desc="most negative recovered quantile skewness over maturities"),
    dict(macro="PFBsbQskewRecMax", path="pooled.qskew_rec_max", fmt="{:.2f}",
         desc="least negative recovered quantile skewness over maturities"),
    dict(macro="PFBsbQskewBsMin", path="pooled.qskew_bs_min", fmt="{:.2f}",
         desc="smallest Black-Scholes quantile skewness over maturities"),
    dict(macro="PFBsbQskewBsMax", path="pooled.qskew_bs_max", fmt="{:.2f}",
         desc="largest Black-Scholes quantile skewness over maturities"),
    # ---- the footnote at tau = 0.2 ----
    dict(macro="PFBsbKstarB", path="footnote.K_star", fmt="{:.0f}", desc="0.8 F_T at tau = 0.2"),
    dict(macro="PFBsbGapB", path="footnote.gap_below_lowest", fmt="{:.0f}",
         desc="points by which 0.8 F_T lies below the lowest quoted strike at tau = 0.2"),
    dict(macro="PFBsbLowB", path="footnote.lowest_quote", fmt="{:.0f}",
         desc="lowest quoted strike at tau = 0.2"),
    dict(macro="PFBsbMargin", path="footnote.margin", fmt="{:.0f}", desc="predefined support margin, points"),
    # ---- acceptance tests ----
    dict(macro="PFBsbTolFit", path="acceptance.rule.w2.fit_tolerance.value", fmt="{:.0f}",
         desc="predefined tolerance on the nearest-quote |IV error|, vol points"),
    dict(macro="PFBsbNearA", path="per_tau.0.acc.nearest_K", fmt="{:.0f}",
         desc="quote nearest 0.8F at tau = 0.123"),
    dict(macro="PFBsbIvErrA", path="per_tau.0.acc.iv_err_vp", fmt="{:.1f}",
         desc="IV error there (density minus market), vol points, tau = 0.123"),
    dict(macro="PFBsbAbsErrA", path="per_tau.0.acc.abs_iv_err_vp", fmt="{:.1f}",
         desc="absolute IV error there, vol points, tau = 0.123"),
    dict(macro="PFBsbPxErrA", path="per_tau.0.acc.price_err_nn", fmt="{:.1f}",
         desc="NN minus market price there, index points, tau = 0.123"),
    dict(macro="PFBsbVegaA", path="per_tau.0.acc.vega_per_volpt", fmt="{:.2f}",
         desc="Black-Scholes vega there, index points per vol point, tau = 0.123"),
    *_per_tau("PFBsbIvErr", "acc.iv_err_vp", "{:.1f}", "IV error at the quote nearest 0.8F, vol points",
              letters="BCDE"),
    # ---- numerical cross-checks ----
    dict(macro="PFBsbMassMin", path="pooled.mass_min", fmt="{:.4f}", desc="smallest total raw density mass"),
    dict(macro="PFBsbMassMax", path="pooled.mass_max", fmt="{:.4f}", desc="largest total raw density mass"),
    dict(macro="PFBsbGapNormMax", path="pooled.gap_norm_max", fmt="sci1",
         desc="largest |F_digital - F_norm| (W2 legacy normalised value)"),
    dict(macro="PFBsbGapRawMax", path="pooled.gap_raw_max", fmt="sci1",
         desc="largest |F_digital - F_raw| (edge term plus integral of the raw density)"),
    dict(macro="PFBsbFdSpreadMax", path="pooled.fd_spread_max", fmt="sci1",
         desc="largest spread of the digital price over the three difference steps h = 5, 10, 20"),
    dict(macro="PFBsbQbsGapMax", path="pooled.q_bs_gap_max", fmt="sci1",
         desc="largest |analytic - W2 grid| Black-Scholes Q(S < 0.8F)"),

    # ---- R2: where the upside wing is hatched in panel (a), and the 95% quantile of the raw density ----
    dict(macro="PFBsbXmisfitC", path="per_tau.2.x_misfit", fmt="{:.2f}",
         desc="log-moneyness from which every quote has |NN - market IV| > 3 vol points, tau = 0.373"),
    dict(macro="PFBsbKmisfitC", path="per_tau.2.K_misfit", fmt="{:.0f}",
         desc="strike of that first quote, tau = 0.373"),
    dict(macro="PFBsbXdotC", path="per_tau.2.x_dotted_from", fmt="{:.2f}",
         desc="log-moneyness from which the wing is hatched in panel (a): start of the upside "
              "shortfall (NN price at least 30% below the market), tau = 0.373"),
    dict(macro="PFBsbKdotC", path="per_tau.2.K_dotted_from", fmt="{:.0f}",
         desc="strike of the start of the upside shortfall, tau = 0.373"),
    *_per_tau("PFBsbXqnf", "x95", "{:.2f}", "log-moneyness of the 95% quantile of the raw density",
              letters="CDE"),

    # ---- R2: model-free 5/50/95% quantile skewness from first differences of the quotes ----
    *[m for L in "ACD" for m in (
        dict(macro=f"PFBsbQskewQuote{L}", path=f"per_tau.{TAU_LETTERS.index(L)}.quote_qskew.skew", fmt="{:.2f}",
             desc=f"quote-based quantile skewness (point), tau = {TAU_TEXT[L]}"),
        dict(macro=f"PFBsbQskewQuoteRangeLo{L}", path=f"per_tau.{TAU_LETTERS.index(L)}.quote_qskew.lo_bound",
             fmt="{:.2f}",
             desc=f"lower end of the quote-based skewness resolution interval (rounded down), tau = {TAU_TEXT[L]}"),
        dict(macro=f"PFBsbQskewQuoteRangeHi{L}", path=f"per_tau.{TAU_LETTERS.index(L)}.quote_qskew.hi_bound",
             fmt="{:.2f}",
             desc=f"upper end of the quote-based skewness resolution interval (rounded up), tau = {TAU_TEXT[L]}"))],
    dict(macro="PFBsbQskewQuoteUbB", path="per_tau.1.quote_qskew.skew_ub_bound", fmt="{:.2f}",
         desc="tau = 0.2: quote-based skewness is NOT defined (5% level not bracketed); upper bound with the "
              "5% quantile clamped at the lowest strike midpoint"),
    dict(macro="PFBsbQskewQuoteUbE", path="per_tau.4.quote_qskew.skew_ub_bound", fmt="{:.2f}",
         desc="tau = 0.871: quote-based skewness is NOT defined (5% level not bracketed); upper bound with "
              "the 5% quantile clamped at the lowest strike midpoint"),
    dict(macro="PFBsbQskewQuoteHiUbB", path="per_tau.1.quote_qskew.hi_ub_bound", fmt="{:.2f}",
         desc="tau = 0.2: upper bound over the resolution intervals of the 50% and 95% quantiles (rounded up)"),
    dict(macro="PFBsbQskewQuoteHiUbE", path="per_tau.4.quote_qskew.hi_ub_bound", fmt="{:.2f}",
         desc="tau = 0.871: upper bound over the resolution intervals of the 50% and 95% quantiles"),
    dict(macro="PFBsbQskewQuoteLowQuoteE", path="per_tau.4.quote_qskew.skew_q05_at_lowest_quote", fmt="{:.2f}",
         desc="tau = 0.871: quote-based skewness with the 5% quantile put at the lowest quoted strike "
              "(descriptive, not a bound)"),
    dict(macro="PFBsbQuoteLowPctE", path="per_tau.4.quote_qskew.Q_low_pct", fmt="{:.1f}",
         desc="tau = 0.871: first-difference distribution function at the lowest strike midpoint, percent"),

    # ---- R2: network vs market at-the-money-forward vol; sensitivity of Q_BS to it ----
    dict(macro="PFBsbSigmaGapMin", path="pooled.sigma_gap_min", fmt="{:.2f}",
         desc="smallest (network - market) at-the-money-forward implied vol over maturities, vol points"),
    dict(macro="PFBsbSigmaGapMax", path="pooled.sigma_gap_max", fmt="{:.2f}",
         desc="largest (network - market) at-the-money-forward implied vol over maturities, vol points"),
    *_per_tau("PFBsbSigmaNn", "sigma_atm_nn_pct", "{:.1f}", "network at-the-money-forward implied vol, percent"),
    *_per_tau("PFBsbDQdSigma", "dqds_pp_per_volpt", "{:.2f}",
              "dQ_BS/dsigma at the market ATM vol, percentage points per vol point", letters="BCDE"),
    *_per_tau("PFBsbExcessVol", "excess_equiv_vol_vp", "{:.1f}",
              "at-the-money vol change that would equal the recovered-minus-BS excess, vol points",
              letters="BCDE"),
    dict(macro="PFBsbDiffPpNnE", path="per_tau.4.diff_pp_nn", fmt="{:.1f}",
         desc="tau = 0.871: recovered minus Black-Scholes at the NETWORK's at-the-money vol, percentage points"),
    dict(macro="PFBsbQbsNnE", path="per_tau.4.Q_bs_nn_pct", fmt="{:.2f}",
         desc="tau = 0.871: Black-Scholes Q(S < 0.8F) at the network's at-the-money vol, percent"),

    # ---- R2: tau = 0.2 is an extrapolation ----
    dict(macro="PFBsbKlowMidB", path="per_tau.1.quote_low_mid.K", fmt="{:.0f}",
         desc="tau = 0.2: lowest strike midpoint of the quotes"),
    dict(macro="PFBsbQquoteLowB", path="per_tau.1.quote_low_mid.Q_quote_pct", fmt="{:.1f}",
         desc="tau = 0.2: first-difference distribution function of the quotes at that strike, percent"),
    dict(macro="PFBsbQnnLowB", path="per_tau.1.quote_low_mid.Q_nn_pct", fmt="{:.1f}",
         desc="tau = 0.2: the network's digital (h = 10) at the same strike, percent"),
    dict(macro="PFBsbQfiveB", path="per_tau.1.qskew_quantiles_rec.0", fmt="{:.0f}",
         desc="tau = 0.2: 5% quantile of the raw recovered density"),

    # ---- R2: accepted-maturity (tau >= 0.2) skewness ranges ----
    dict(macro="PFBsbQskewRecAccMin", path="pooled.qskew_rec_acc_min", fmt="{:.2f}",
         desc="most negative recovered quantile skewness over the accepted maturities"),
    dict(macro="PFBsbQskewRecAccMax", path="pooled.qskew_rec_acc_max", fmt="{:.2f}",
         desc="least negative recovered quantile skewness over the accepted maturities"),
    dict(macro="PFBsbQskewBsAccMin", path="pooled.qskew_bs_acc_min", fmt="{:.2f}",
         desc="smallest Black-Scholes quantile skewness over the accepted maturities"),
    dict(macro="PFBsbQskewBsAccMax", path="pooled.qskew_bs_acc_max", fmt="{:.2f}",
         desc="largest Black-Scholes quantile skewness over the accepted maturities"),

    # ---- R2: robustness of the exclusion to the fit tolerance; effect bound of the far-tail negativity ----
    dict(macro="PFBsbTolRobustLo", path="acceptance.tolerance_robust_lo_bound", fmt="{:.1f}",
         desc="lower end (rounded up) of the fit tolerances, vol points, for which tau = 0.123 is the only "
              "excluded maturity"),
    dict(macro="PFBsbTolRobustHi", path="acceptance.tolerance_robust_hi_bound", fmt="{:.1f}",
         desc="upper end (rounded down) of that interval of fit tolerances, vol points"),
    dict(macro="PFBsbArbBound", path="pooled.arb_cdf_negativity_bound_max_bound", fmt="sci1",
         desc="largest |negative implied distribution function| of the network (rounded up): bound on its "
              "possible effect on Q(S < 0.8F)"),
    dict(macro="PFBsbMinDiffAcc", path="pooled.smallest_abs_diff_accepted", fmt="sci1",
         desc="smallest |recovered - Black-Scholes| Q(S < 0.8F) among the accepted maturities (probability)"),

    # ---- R3: model-free brackets of Q(S_T < 0.8 F_T) from first differences of the quotes (percent).  Lo is
    #      rounded down and hi rounded up, so the stated bracket contains the true one; the rounding is stored
    #      in the data (the *_pct_bound fields). ----
    *[m for L, i in (("C", 2), ("D", 3), ("E", 4)) for m in (
        dict(macro=f"PFBsbBrLo{L}", path=f"per_tau.{i}.quote_bracket.Q_lo_pct_bound", fmt="{:.1f}",
             desc=f"lower end of the quote-based bracket of Q(S < 0.8F), percent, rounded down, tau = {TAU_TEXT[L]}"),
        dict(macro=f"PFBsbBrHi{L}", path=f"per_tau.{i}.quote_bracket.Q_hi_pct_bound", fmt="{:.1f}",
             desc=f"upper end of the quote-based bracket of Q(S < 0.8F), percent, rounded up, tau = {TAU_TEXT[L]}"))],
    dict(macro="PFBsbBrLoA", path="per_tau.0.quote_bracket.Q_lo_pct_bound", fmt="{:.1f}",
         desc="lower end of the quote-based bracket, percent, rounded down, tau = 0.123 (excluded maturity)"),
    dict(macro="PFBsbBrHiA", path="per_tau.0.quote_bracket.Q_hi_pct_bound", fmt="{:.1f}",
         desc="upper end of the quote-based bracket, percent, rounded up, tau = 0.123 (excluded maturity)"),
    dict(macro="PFBsbBrUbB", path="per_tau.1.quote_bracket.Q_ub_pct_bound", fmt="{:.1f}",
         desc="tau = 0.2: upper bound of Q(S < 0.8F) from the quotes' first difference at the first midpoint, "
              "percent, rounded up (K* lies below every quoted strike)"),
    dict(macro="PFBsbBrUbBTwo", path="per_tau.1.quote_bracket.Q_ub_pct", fmt="{:.2f}",
         desc="tau = 0.2: first-difference Q at the first strike midpoint, percent, two decimals (nearest, not a "
              "bound: PFBsbBrUbB is the same value rounded up to one decimal)"),
    dict(macro="PFBsbNnOutMaxPp", path="quote_bracket_summary.nn_outside_max_pp_bound", fmt="{:.1f}",
         desc="largest distance (percentage points, rounded up) by which the network's Q lies outside its "
              "quote bracket, over the accepted maturities with K* inside the quotes"),
    dict(macro="PFBsbBrRoundMax", path="quote_bracket_summary.rounding_halfwidth_max_bound", fmt="sci1",
         desc="largest rounding half-width of one first-difference Q, 2 eps e^{r tau} / dK (probability, rounded up)"),
]
