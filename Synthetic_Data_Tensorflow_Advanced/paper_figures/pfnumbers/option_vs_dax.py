"""Macro registry for Main Figure 6 (key ``option_vs_dax``): every number the caption and the text quote.  Dot-paths index
data/option_vs_dax.json, all under ``derived`` (macros are letters only; negative values are formatted with an ASCII hyphen
and wrapped in \\ensuremath by make_numbers.py, so they print with a true minus).

Both curves of the figure are in DISCOUNTED index points: the realised closes y_i = S_i exp(-r i/252) (r = 4%, i the
trading-day index from 7 Aug 2001) and the implied density g(y) = f(K) exp(r tau) at y = K exp(-r tau) of the longest maturity
(tau = 0.871; f is the clipped, renormalised neural-network density).  "Quotes" are the quoted strikes of that maturity
(3600 .. 9000), discounted by exp(-r tau).  Percent values carry no percent sign: write \\PFxxx\\% in LaTeX.  Every entry is
rounded to nearest and none is a bound, so no caption may put a bounding phrase in front of one of them.
"""


def _e(macro, path, fmt, desc, **kw):
    return dict(macro=macro, path=path, fmt=fmt, desc=desc, **kw)


ENTRIES = [
    # ---------------------------------------------------------------- the data of the figure
    _e("PFOptN", "derived.n", "{:d}", "number of daily closes in the realised window"),
    _e("PFOptFirstDate", "derived.first_date", "date", "first close of the realised window", kind="text"),
    _e("PFOptLastDate", "derived.last_date", "date", "last close of the realised window", kind="text"),
    _e("PFOptRate", "derived.rate_pct", "{:.1f}", "model rate r that discounts both curves, percent"),
    _e("PFOptTau", "derived.tau", "{:.3f}", "maturity of the implied density, years"),
    # ---------------------------------------------------------------- location and asymmetry (discounted values)
    _e("PFOptRealMedian", "derived.median_real", "{:.0f}", "median of the discounted realised closes, index points"),
    _e("PFOptImplMedian", "derived.median_impl", "{:.0f}", "median of the discounted implied density, index points"),
    _e("PFOptSkewReal", "derived.qskew_real", "{:.2f}",
       "5/50/95% quantile skewness of the discounted realised closes"),
    _e("PFOptSkewImpl", "derived.qskew_impl", "{:.2f}",
       "5/50/95% quantile skewness of the discounted implied density (clipped, renormalised)"),
    # ---------------------------------------------------------------- the quoted strikes and what lies beyond them
    _e("PFOptBelowQuotesReal", "derived.share_real_below_quotes_pct", "{:.0f}",
       "share of the discounted realised closes below the lowest discounted quoted strike, percent"),
    _e("PFOptMassBelowQuotes", "derived.mass_below_quotes_pct", "{:.0f}",
       "implied probability mass below the lowest discounted quoted strike, percent"),
    _e("PFOptMassAboveQuotes", "derived.mass_above_quotes_pct", "{:.1f}",
       "implied probability mass above the highest discounted quoted strike, percent, one decimal"),
    _e("PFOptClipMass", "derived.clip_mass", "sci1",
       "absolute clipped (negative) mass of the raw density at this maturity, two significant figures"),
    _e("PFOptQuotedLo", "derived.quoted_lo", "{:.0f}",
       "lowest quoted strike of this maturity, discounted by exp(-r tau), index points"),
    _e("PFOptQuotedHi", "derived.quoted_hi", "{:.0f}",
       "highest quoted strike of this maturity, discounted by exp(-r tau), index points"),
]
