"""Caption / text numbers of Main Figure 3 (ivsmile): macro registry.

Each entry points into the meta of data/ivsmile.json (dot-path; integer components index lists,
the per-maturity lists are in manifest.TAUS order).  Macro names are letters only; the maturity
letter suffix is A = 0.123, B = 0.200, C = 0.373, D = 0.603, E = 0.871.

Conventions: implied-vol differences are in vol points and are model minus market (NN - market);
"Up" = the upside wing x > 0.15, "Down" = the downside wing x < -0.15, signed means.
Negative values print with an ASCII hyphen-minus.
"""

TAU_LETTERS = "ABCDE"
TAU_TEXT = {"A": "0.123", "B": "0.200", "C": "0.373", "D": "0.603", "E": "0.871"}


def _per_tau(stem, path_tail, fmt, what):
    """One entry per maturity: macro PF<stem><letter>, path per_tau.<i>.<path_tail>."""
    return [dict(macro=f"{stem}{letter}", path=f"per_tau.{i}.{path_tail}", fmt=fmt,
                 desc=f"{what}, tau = {TAU_TEXT[letter]}")
            for i, letter in enumerate(TAU_LETTERS)]


ENTRIES = [
    # ---- all quotes ----
    dict(macro="PFIvsNQuotesAll", path="overall.n_quotes", fmt="{:d}", desc="number of quoted calls"),
    dict(macro="PFIvsNDefinedAll", path="overall.n_defined", fmt="{:d}",
         desc="quotes with a defined implied vol (density, NN and market)"),
    dict(macro="PFIvsNUndefinedAll", path="overall.n_undefined", fmt="{:d}",
         desc="quotes whose reconstructed price lies below discounted intrinsic value"),
    dict(macro="PFIvsRmseAll", path="overall.rmse", fmt="{:.2f}",
         desc="RMSE of NN minus market implied vol over the defined quotes, vol points"),
    dict(macro="PFIvsMaeAll", path="overall.mae", fmt="{:.2f}", desc="mean absolute NN minus market IV error, vol points"),
    dict(macro="PFIvsMaxErrAll", path="overall.max_abs", fmt="{:.1f}",
         desc="largest absolute NN minus market IV error, vol points"),
    dict(macro="PFIvsPriceRmseAll", path="overall.price_rmse_nn", fmt="{:.1f}",
         desc="RMSE of NN price minus market price over all quotes, index points"),
    dict(macro="PFIvsPriceMaxAll", path="overall.price_max_abs_nn", fmt="{:.1f}",
         desc="largest |NN price - market price| over all quotes, index points"),
    dict(macro="PFIvsMaxCfCnn", path="overall.max_abs_Cf_minus_Cnn", fmt="sci1",
         desc="largest |C_f - C_NN| over all quotes, index points (density reprices the NN surface)"),
    dict(macro="PFIvsMaxDensNn", path="overall.max_abs_dens_nn_vp", fmt="{:.3f}",
         desc="largest |IV(density) - IV(NN)|, vol points (at the lowest-vega quote, tau = 0.123)"),
    dict(macro="PFIvsMaxDensNnRest", path="overall.max_abs_dens_nn_vp_ex_tau123", fmt="sci1",
         desc="largest |IV(density) - IV(NN)| over the other maturities, vol points"),
    dict(macro="PFIvsUpMeanAll", path="overall.up.mean", fmt="{:.2f}",
         desc="pooled signed upside-wing mean NN minus market IV error, vol points"),
    dict(macro="PFIvsUpNAll", path="overall.up.n", fmt="{:d}", desc="quotes in the pooled upside wing"),
    dict(macro="PFIvsDownMeanAll", path="overall.down.mean", fmt="{:.2f}",
         desc="pooled signed downside-wing mean NN minus market IV error, vol points"),
    dict(macro="PFIvsDownNAll", path="overall.down.n", fmt="{:d}", desc="quotes in the pooled downside wing"),
    # ---- per maturity ----
    *_per_tau("PFIvsRmse", "rmse_nn_mkt_vp", "{:.2f}", "RMSE of NN minus market IV, vol points"),
    *_per_tau("PFIvsUpMean", "up.mean", "{:.2f}", "signed upside-wing mean NN minus market IV, vol points"),
    *_per_tau("PFIvsUpN", "up.n", "{:d}", "quotes in the upside wing"),
    *_per_tau("PFIvsDownMean", "down.mean", "{:.2f}", "signed downside-wing mean NN minus market IV, vol points"),
    *_per_tau("PFIvsDownN", "down.n", "{:d}", "quotes in the downside wing"),
    dict(macro="PFIvsNQuotesA", path="per_tau.0.n_quotes", fmt="{:d}", desc="quotes at tau = 0.123"),
    dict(macro="PFIvsNDefinedA", path="per_tau.0.n_defined", fmt="{:d}",
         desc="quotes with a defined implied vol at tau = 0.123"),
    # ---- the upside wing at tau = 0.373 and 0.871 ----
    dict(macro="PFIvsUpWorstC", path="per_tau.2.up.min", fmt="{:.2f}",
         desc="most negative upside NN minus market IV error, tau = 0.373, vol points"),
    dict(macro="PFIvsUpWorstCK", path="per_tau.2.up.min_K", fmt="{:.0f}",
         desc="strike of that point, tau = 0.373"),
    dict(macro="PFIvsUpWorstE", path="per_tau.4.up.min", fmt="{:.2f}",
         desc="most negative upside NN minus market IV error, tau = 0.871, vol points"),
    dict(macro="PFIvsUpWorstEK", path="per_tau.4.up.min_K", fmt="{:.0f}",
         desc="strike of that point, tau = 0.871"),
    dict(macro="PFIvsFarK", path="upside_far_0373.K_from", fmt="{:.0f}",
         desc="far upside quotes at tau = 0.373 start at this strike"),
    dict(macro="PFIvsFarN", path="upside_far_0373.n", fmt="{:d}", desc="number of those quotes"),
    dict(macro="PFIvsFarLo", path="upside_far_0373.min", fmt="{:.2f}",
         desc="most negative NN minus market IV error among them, vol points"),
    dict(macro="PFIvsFarHi", path="upside_far_0373.max", fmt="{:.2f}",
         desc="least negative NN minus market IV error among them, vol points"),
    dict(macro="PFIvsFarPxMin", path="upside_far_0373.price_err_min", fmt="{:.2f}",
         desc="most negative NN minus market price among the far upside quotes, tau = 0.373, index points"),
    dict(macro="PFIvsFarPxMax", path="upside_far_0373.price_err_max", fmt="{:.3f}",
         desc="least negative NN minus market price among the far upside quotes, tau = 0.373, index points"),
    dict(macro="PFIvsFarPMax", path="upside_far_0373.P_max", fmt="{:.2f}",
         desc="highest market price among the far upside quotes, tau = 0.373, index points"),
    dict(macro="PFIvsFarVegaMax", path="upside_far_0373.vega_per_volpt_max", fmt="{:.2f}",
         desc="highest vega among the far upside quotes, tau = 0.373, index points per vol point"),
    # ---- tau = 0.123: deep in-the-money quotes ----
    dict(macro="PFIvsItmKFirst", path="itm_summary.K_first", fmt="{:.0f}", desc="first deep ITM strike, tau = 0.123"),
    dict(macro="PFIvsItmKLast", path="itm_summary.K_last", fmt="{:.0f}", desc="last deep ITM strike, tau = 0.123"),
    dict(macro="PFIvsItmErrFirst", path="itm_summary.err_first", fmt="{:.1f}",
         desc="NN minus market IV error at the first deep ITM strike, vol points"),
    dict(macro="PFIvsItmErrLast", path="itm_summary.err_last", fmt="{:.1f}",
         desc="NN minus market IV error at the last deep ITM strike, vol points"),
    dict(macro="PFIvsItmErrAbsMin", path="itm_summary.err_abs_min", fmt="{:.1f}",
         desc="smallest |IV error| over the deep ITM strikes, vol points"),
    dict(macro="PFIvsItmErrAbsMax", path="itm_summary.err_abs_max", fmt="{:.1f}",
         desc="largest |IV error| over the deep ITM strikes, vol points"),
    dict(macro="PFIvsItmPxFirst", path="itm_summary.price_err_first", fmt="{:.1f}",
         desc="NN minus market price at the first deep ITM strike, index points"),
    dict(macro="PFIvsItmPxLast", path="itm_summary.price_err_last", fmt="{:.1f}",
         desc="NN minus market price at the last deep ITM strike, index points"),
    dict(macro="PFIvsItmPxAbsMin", path="itm_summary.price_err_abs_min", fmt="{:.1f}",
         desc="smallest |price error| over the deep ITM strikes, index points"),
    dict(macro="PFIvsItmPxAbsMax", path="itm_summary.price_err_abs_max", fmt="{:.1f}",
         desc="largest |price error| over the deep ITM strikes, index points"),
    dict(macro="PFIvsItmVegaFirst", path="itm_summary.vega_per_volpt_first", fmt="{:.2f}",
         desc="Black-Scholes vega at the first deep ITM strike, index points per vol point"),
    dict(macro="PFIvsItmVegaLast", path="itm_summary.vega_per_volpt_last", fmt="{:.2f}",
         desc="Black-Scholes vega at the last deep ITM strike, index points per vol point"),
    dict(macro="PFIvsVegaAtm", path="itm_summary.vega_atm_per_volpt", fmt="{:.1f}",
         desc="Black-Scholes vega at the quote nearest the forward, tau = 0.123, index points per vol point"),
    # ---- tau = 0.123: quotes with no implied vol ----
    dict(macro="PFIvsGapMin", path="undefined.gap_min", fmt="{:.2f}",
         desc="smallest gap of C_f / C_NN below discounted intrinsic value, index points"),
    dict(macro="PFIvsGapMax", path="undefined.gap_max", fmt="{:.2f}",
         desc="largest gap of C_f / C_NN below discounted intrinsic value, index points"),

    # ---- R2: static no-arbitrage of the network -- its implied distribution function Q(S <= K) =
    #      1 + e^{r tau} dC_NN/dK (central difference, h = 10) is slightly negative far below the quotes.
    #      Magnitudes are rounded outwards (bound) so "down to X" is a true bound; edges: Q < -1e-5. ----
    dict(macro="PFIvsArbQminA", path="static_arbitrage.per_tau.0.q_min_bound", fmt="sci1",
         desc="most negative implied distribution function of the network, tau = 0.123 (magnitude rounded up)"),
    dict(macro="PFIvsArbKhiA", path="static_arbitrage.per_tau.0.K_neg_hi_r100", fmt="{:.0f}",
         desc="upper edge of the strikes with Q < -1e-5, tau = 0.123, nearest 100"),
    dict(macro="PFIvsArbKloC", path="static_arbitrage.per_tau.2.K_neg_lo_r10", fmt="{:.0f}",
         desc="lower edge of the strikes with Q < -1e-5, tau = 0.373, nearest 10"),
    dict(macro="PFIvsArbKhiC", path="static_arbitrage.per_tau.2.K_neg_hi_r10", fmt="{:.0f}",
         desc="upper edge of the strikes with Q < -1e-5, tau = 0.373, nearest 10"),
    dict(macro="PFIvsArbQminAll", path="static_arbitrage.q_min_all_bound", fmt="sci1",
         desc="most negative implied distribution function over the five maturities (magnitude rounded up)"),
    dict(macro="PFIvsArbQminAllHtwenty", path="static_arbitrage.q_min_all_h20_bound", fmt="sci1",
         desc="the same with the h = 20 difference (magnitude rounded up)"),
    dict(macro="PFIvsArbKhiZeroA", path="static_arbitrage.per_tau.0.K_neg_hi_zero_r100", fmt="{:.0f}",
         desc="upper edge of the strikes with Q < 0 (no noise margin), tau = 0.123, nearest 100"),
    dict(macro="PFIvsArbNoiseQ", path="static_arbitrage.noise_sigma_Q_h10_max_bound", fmt="sci1",
         desc="float32 noise (s.d.) of the h = 10 difference of the network prices, largest over maturities"),
    dict(macro="PFIvsArbThresholdSigma", path="static_arbitrage.threshold_over_noise_min", fmt="{:.1f}",
         desc="the 1e-5 negativity threshold in units of that noise (smallest over maturities)"),
    dict(macro="PFIvsArbQminOverNoiseMin", path="static_arbitrage.q_min_over_noise_min", fmt="{:.0f}",
         desc="|q_min| over the noise s.d. of the h = 10 difference, smallest over the maturities"),

    # ---- R2: the upside shortfall of the network (NN price at least 30% below the market from K_s on) ----
    *[m for L, i in (("C", 0), ("E", 1)) for m in (
        dict(macro=f"PFIvsShortK{L}", path=f"upside_shortfall.per_tau.{i}.K_s", fmt="{:.0f}",
             desc=f"first strike of the upside shortfall, tau = {'0.373' if L == 'C' else '0.871'}"),
        dict(macro=f"PFIvsShortX{L}", path=f"upside_shortfall.per_tau.{i}.x_s", fmt="{:.2f}",
             desc=f"log-moneyness of that strike, tau = {'0.373' if L == 'C' else '0.871'}"),
        dict(macro=f"PFIvsShortN{L}", path=f"upside_shortfall.per_tau.{i}.n", fmt="{:d}",
             desc=f"quotes from that strike up, tau = {'0.373' if L == 'C' else '0.871'}"),
        dict(macro=f"PFIvsShortRelMin{L}", path=f"upside_shortfall.per_tau.{i}.rel_shortfall_pct_min",
             fmt="{:.0f}", desc=f"smallest NN price shortfall below the market, percent, tau = "
                                f"{'0.373' if L == 'C' else '0.871'}"),
        dict(macro=f"PFIvsShortRelMax{L}", path=f"upside_shortfall.per_tau.{i}.rel_shortfall_pct_max",
             fmt="{:.0f}", desc=f"largest NN price shortfall below the market, percent, tau = "
                                f"{'0.373' if L == 'C' else '0.871'}"),
        dict(macro=f"PFIvsShortIvLo{L}", path=f"upside_shortfall.per_tau.{i}.iv_lo", fmt="{:.1f}",
             desc=f"NN minus market IV error of smallest magnitude from that strike up, vol points, tau = "
                  f"{'0.373' if L == 'C' else '0.871'}"),
        dict(macro=f"PFIvsShortIvHi{L}", path=f"upside_shortfall.per_tau.{i}.iv_hi", fmt="{:.1f}",
             desc=f"NN minus market IV error of largest magnitude from that strike up, vol points, tau = "
                  f"{'0.373' if L == 'C' else '0.871'}"))],

    # ---- R2: tau = 0.123, far upside (x > 0.2): the network is ABOVE the market on tiny prices ----
    dict(macro="PFIvsFarUpPmaxA", path="upside_shortfall.far_up_0123.P_max_bound", fmt="{:.2f}",
         desc="highest market price among the tau = 0.123 quotes with x > 0.2, index points (rounded up)"),
    dict(macro="PFIvsFarUpIvLoA", path="upside_shortfall.far_up_0123.iv_lo", fmt="{:+.1f}",
         desc="NN minus market IV error of smallest magnitude, tau = 0.123, x > 0.2, vol points"),
    dict(macro="PFIvsFarUpIvHiA", path="upside_shortfall.far_up_0123.iv_hi", fmt="{:+.1f}",
         desc="NN minus market IV error of largest magnitude, tau = 0.123, x > 0.2, vol points"),
    dict(macro="PFIvsFarUpRelMinA", path="upside_shortfall.far_up_0123.rel_excess_pct_min", fmt="{:.0f}",
         desc="smallest excess of the NN price over the market price, percent, tau = 0.123, x > 0.2"),
    dict(macro="PFIvsFarUpRelMaxA", path="upside_shortfall.far_up_0123.rel_excess_pct_max", fmt="{:.0f}",
         desc="largest excess of the NN price over the market price, percent, tau = 0.123, x > 0.2"),
    dict(macro="PFIvsFarUpKfromA", path="upside_shortfall.far_up_0123.K_from", fmt="{:.0f}",
         desc="first strike with x > 0.2 at tau = 0.123"),
    dict(macro="PFIvsFarUpNA", path="upside_shortfall.far_up_0123.n", fmt="{:d}",
         desc="number of tau = 0.123 quotes with x > 0.2"),
]
