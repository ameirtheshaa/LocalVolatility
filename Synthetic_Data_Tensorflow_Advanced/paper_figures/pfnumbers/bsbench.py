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
]
