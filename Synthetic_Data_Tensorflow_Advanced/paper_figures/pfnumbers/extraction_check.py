"""Macro registry for Appendix A2 (key ``extraction_check``).

Every entry is a dot-path into ``data/extraction_check.json``.  The metric is, per maturity, the mean
over strikes K in [100, 15000] of |FD_h - AD| / max_K |AD|; "mean" below is the mean over the five
maturities, "range" the min-max over maturities.  The sweep validates the extraction of
d2C_NN/dK2 only -- not the calibration, not the density.
"""

ENTRIES = [
    # ---- step sweep and fitted slopes -------------------------------------------------------
    dict(macro="PFExtNh", path="n_h", fmt="{:d}", desc="number of finite-difference steps in the sweep"),
    dict(macro="PFExtNTau", path="n_tau", fmt="{:d}", desc="number of maturities"),
    dict(macro="PFExtHMin", path="h_min", fmt="{:g}", desc="smallest step (index points)"),
    dict(macro="PFExtHMax", path="h_max", fmt="{:g}", desc="largest step (index points)"),
    dict(macro="PFExtKLo", path="K_range.0", fmt="{:.0f}", desc="lowest strike of the comparison grid"),
    dict(macro="PFExtKHi", path="K_range.1", fmt="{:.0f}", desc="highest strike of the comparison grid"),
    dict(macro="PFExtSlopeRound", path="slopes.round.slope", fmt="{:.2f}",
         desc="fitted log-log slope of the mean difference over h in [0.1, 1] (round-off branch)"),
    dict(macro="PFExtSlopeTrunc", path="slopes.trunc.slope", fmt="{:+.2f}",
         desc="fitted log-log slope of the mean difference over h in [200, 800] (truncation branch)"),
    dict(macro="PFExtNRound", path="slopes.round.n_points", fmt="{:d}",
         desc="step sizes in the small-step fit window"),
    dict(macro="PFExtNTrunc", path="slopes.trunc.n_points", fmt="{:d}",
         desc="step sizes in the large-step fit window"),
    dict(macro="PFExtHStar", path="h_star", fmt="{:g}",
         desc="step minimising the mean difference (optimal for the finite-difference cross-check only)"),
    dict(macro="PFExtBestErr", path="best_err", fmt="sci1",
         desc="mean difference at h*"),
    dict(macro="PFExtMaxAtStar", path="at_h_star.max", fmt="sci1",
         desc="largest difference over maturities and strikes at h*"),
    dict(macro="PFExtBandLoAtStar", path="at_h_star.band_lo", fmt="sci1",
         desc="smallest per-maturity mean difference at h*"),
    dict(macro="PFExtBandHiAtStar", path="at_h_star.band_hi", fmt="sci1",
         desc="largest per-maturity mean difference at h*"),
    dict(macro="PFExtMeanAtHMin", path="at_h_min.mean", fmt="{:.1f}",
         desc="mean difference at the smallest step"),
    dict(macro="PFExtMeanAtHMax", path="at_h_max.mean", fmt="sci1",
         desc="mean difference at the largest step"),

    # ---- mass / negativity diagnostics of the extracted density (per maturity, summarised) -----
    dict(macro="PFExtMassMin", path="ranges.retained_mass_min", fmt="{:.4f}",
         desc="smallest retained mass of the unclipped density on K in [100, 15000]"),
    dict(macro="PFExtMassMax", path="ranges.retained_mass_max", fmt="{:.4f}",
         desc="largest retained mass of the unclipped density on K in [100, 15000]"),
    dict(macro="PFExtNegInDomain", path="ranges.neg_pct_in_domain_max", fmt="{:.0f}",
         desc="largest share (percent) of grid points inside the trained box with negative density"),
    dict(macro="PFExtNegExtrapMin", path="ranges.neg_pct_extrap_min", fmt="{:.0f}",
         desc="smallest share (percent) of extrapolated grid points with negative density"),
    dict(macro="PFExtNegExtrapMax", path="ranges.neg_pct_extrap_max", fmt="{:.0f}",
         desc="largest share (percent) of extrapolated grid points with negative density"),
    dict(macro="PFExtMinFInMin", path="ranges.min_f_in_domain_min", fmt="sci1",
         desc="smallest density value inside the trained box (positive), over maturities"),
    dict(macro="PFExtMinFInMax", path="ranges.min_f_in_domain_max", fmt="sci1",
         desc="largest of the per-maturity density minima inside the trained box"),
    dict(macro="PFExtMinFExtrapMin", path="ranges.min_f_extrap_min", fmt="sci2",
         desc="most negative density on the extrapolated grid, over maturities"),
    dict(macro="PFExtMinFExtrapMax", path="ranges.min_f_extrap_max", fmt="sci2",
         desc="least negative of the per-maturity density minima on the extrapolated grid"),

    # ---- link to Figure 1: the at-the-money strike spacing of the tau = 0.373 quotes (R2) ------
    dict(macro="PFExtAtmSpacing", path="atm_spacing", fmt="{:.0f}",
         desc="strike spacing of the tau = 0.373 quotes at the money (gap between the two quotes "
              "bracketing the forward), index points; set beside h* in the caption"),
]
