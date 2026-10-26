"""Caption / text macros of Main Figure 2 (selfconsistency); paths index data/selfconsistency.json.

Per-maturity macros end in a word for the maturity (macro names may not contain digits):

    One = 0.123   Two = 0.200   Three = 0.373   Four = 0.603   Five = 0.871

The round-2 macros (RefMean, AboveMax, Welch) use the letters of the other figures instead:

    A = 0.123   B = 0.200   C = 0.373   D = 0.603   E = 0.871

Naming: PFSelf<Quantity>[<Word>].  "Ref" is the Monte Carlo sampling reference of panel (b)
(leave-one-out noise floor); its box runs from the median (RefMedian) to the 95th percentile
(RefQNinetyFive) over the 16 runs.  Percent quantities carry the number only: write the percent
sign in the caption (a bare percent sign would start a LaTeX comment inside a macro body).
"""

TAU_WORDS = ("One", "Two", "Three", "Four", "Five")

# (macro suffix, path template, fmt, description); "{i}" is the maturity index 0..4
_PER_TAU = (
    ("KsProd", "per_tau.{i}.ks_prod", "{:.4f}",
     "KS distance of the production run (seed 42)"),
    ("KsMean", "per_tau.{i}.ks_mean", "{:.4f}", "mean KS distance over the 16 runs"),
    ("KsSd", "per_tau.{i}.ks_sd", "{:.4f}", "sample s.d. of the KS distance over the 16 runs"),
    ("KsPooled", "per_tau.{i}.ks_pooled", "{:.4f}",
     "KS distance of the 16 runs pooled (640,000 paths)"),
    ("RefMedian", "per_tau.{i}.floor_median", "{:.4f}",
     "sampling reference: median over the 16 leave-one-out values (lower edge of the box)"),
    ("RefQNinetyFive", "per_tau.{i}.floor_q95", "{:.4f}",
     "sampling reference: 95th percentile of the 16 leave-one-out values (upper edge of the box)"),
    ("AboveRef", "per_tau.{i}.n_above_q95", "{:d}",
     "number of the 16 runs whose KS distance exceeds the reference 95th percentile"),
    ("MaxGapPct", "derived.per_tau.{i}.max_gap_rel_peak_pct", "{:.1f}",
     "max |gA - gB_mean| as percent of the peak NN density (whole grid, 16-run mean simulation)"),
    ("AreaGapPct", "derived.per_tau.{i}.l1_rel_trained_pct", "{:.1f}",
     "area between gA and gB_mean (L1 difference) over the trained range, percent of the NN mass there"),
    ("MaxGapProdPct", "derived.per_tau.{i}.max_gap_rel_peak_seed42_pct", "{:.1f}",
     "max |gA - gB| as percent of the peak NN density (seed-42 simulation, as plotted)"),
    ("BandHalfPct", "derived.per_tau.{i}.band_halfwidth_pct_peak", "{:.1f}",
     "largest half-width (2 s.d.) of the sampling band as percent of the peak density"),
)

# Round 2: (macro suffix, path template, fmt, description); suffix letter A..E
_PER_TAU_LETTER = (
    ("RefMean", "per_tau.{i}.ref_mean", "{:.4f}",
     "mean of the 16 reference (leave-one-out) values; the tick across the box in panel (b)"),
    ("AboveMax", "per_tau.{i}.n_above_ref_max", "{:d}",
     "number of the 16 runs whose KS distance exceeds the largest of the 16 reference values"),
    ("Welch", "per_tau.{i}.welch_t", "{:.1f}",
     "Welch t statistic of the 16 run KS distances against the 16 reference values"),
)

_GLOBAL = (
    ("PFSelfTauRep", "tau_rep", "{:.3f}", "representative maturity shown in panel (a)"),
    ("PFSelfTrainedLo", "trained_range.0", "{:,.0f}", "lower end of the trained strike range"),
    ("PFSelfTrainedHi", "trained_range.1", "{:,.0f}", "upper end of the trained strike range"),
    ("PFSelfPaths", "provenance.M", "{:,d}", "simulated paths per run"),
    ("PFSelfRuns", "provenance.n_runs", "{:d}", "independent runs per maturity"),
    ("PFSelfPooledPaths", "provenance.M_pooled", "{:,d}", "paths of the pooled sample"),
    ("PFSelfDt", "provenance.dt", "{:g}", "Euler time step"),
    ("PFSelfBandwidth", "provenance.bandwidth_rep", "{:.0f}",
     "Gaussian kernel bandwidth at the representative maturity (index points)"),
    ("PFSelfOutsideTrainedPct", "panel_a.mass_outside_trained_pct", "{:.1f}",
     "percent of the NN probability mass outside the trained range at the representative maturity"),
    # across maturities
    ("PFSelfKsProdMin", "derived.aggregate.ks_prod_min", "{:.4f}", "smallest production-run KS"),
    ("PFSelfKsProdMax", "derived.aggregate.ks_prod_max", "{:.4f}", "largest production-run KS"),
    ("PFSelfKsMeanMin", "derived.aggregate.ks_mean_min", "{:.4f}", "smallest 16-run mean KS"),
    ("PFSelfKsMeanMax", "derived.aggregate.ks_mean_max", "{:.4f}", "largest 16-run mean KS"),
    ("PFSelfKsMeanMaxTau", "derived.aggregate.ks_mean_max_tau", "{:.3f}",
     "maturity of the largest 16-run mean KS"),
    ("PFSelfPooledKsMin", "derived.aggregate.pooled_ks_min", "{:.4f}", "smallest pooled KS"),
    ("PFSelfPooledKsMax", "derived.aggregate.pooled_ks_max", "{:.4f}", "largest pooled KS"),
    ("PFSelfRefMedianMin", "derived.aggregate.floor_median_min", "{:.4f}",
     "smallest reference median over maturities"),
    ("PFSelfRefMedianMax", "derived.aggregate.floor_median_max", "{:.4f}",
     "largest reference median over maturities"),
    ("PFSelfRefQNinetyFiveMin", "derived.aggregate.floor_q95_min", "{:.4f}",
     "smallest reference 95th percentile over maturities"),
    ("PFSelfRefQNinetyFiveMax", "derived.aggregate.floor_q95_max", "{:.4f}",
     "largest reference 95th percentile over maturities"),
    ("PFSelfMaxGapPctMax", "derived.aggregate.max_gap_rel_peak_pct_max", "{:.1f}",
     "largest max-gap percent over maturities (16-run mean simulation)"),
    ("PFSelfAreaGapPctMax", "derived.aggregate.l1_rel_trained_pct_max", "{:.1f}",
     "largest area-gap (L1) percent over maturities (16-run mean simulation)"),
    # dt vs dt/2, coupled, representative maturity
    ("PFSelfDtCheckKsCoarse", "dt_check.ks_dt_mean", "{:.6f}",
     "coupled dt check: mean KS at dt = 0.001"),
    ("PFSelfDtCheckKsFine", "dt_check.ks_dt2_mean", "{:.6f}",
     "coupled dt check: mean KS at dt/2"),
    ("PFSelfDtCheckChange", "dt_check.ks_change_mean", "{:.6f}",
     "coupled dt check: mean change of KS from dt to dt/2"),
    ("PFSelfDtCheckChangeSe", "dt_check.ks_change_se", "{:.6f}",
     "coupled dt check: standard error of that change"),
    ("PFSelfDtCheckPooledGap", "dt_check.pooled_gap", "{:.5f}",
     "coupled dt check: sup distance between the pooled dt and dt/2 CDFs (640,000 paths each)"),
    ("PFSelfDtCheckRunGapMax", "dt_check.per_run_gap_max", "{:.4f}",
     "coupled dt check: largest per-run sup distance between the dt and dt/2 CDFs"),
    # step ladder, shortest maturity, single uncoupled run
    ("PFSelfLadderTau", "ladder.tau", "{:.3f}", "maturity of the step ladder"),
    ("PFSelfLadderFactor", "ladder.refinement_factor", "{:d}",
     "ratio of the finest to the coarsest step count in the ladder"),
    # ---- round 2: panel (a) plots the 16-run mean with two bands (light: +-2 s.d., single run;
    #      dark: +-2 s.e., the plotted mean); fractions are over the panel-(a) x-window
    ("PFSelfBandSePct", "panel_a.band_se_halfwidth_max_pct_peak", "{:.2f}",
     "largest half-width of the dark band (2 s.e. = 2 s.d./4) as percent of the NN peak, x-window"),
    ("PFSelfBandSdPct", "panel_a.band_sd_halfwidth_max_pct_peak", "{:.2f}",
     "largest half-width of the light band (2 s.d., single run) as percent of the NN peak, x-window"),
    ("PFSelfFracOutsidePct", "panel_a.frac_outside_band_pct", "{:.0f}",
     "percent of the x-window where |gA - 16-run mean| exceeds the dark band (2 s.e.)"),
    ("PFSelfFracOutsideTrainedPct", "panel_a.frac_outside_band_pct_trained", "{:.0f}",
     "the same, restricted to the trained strike range inside the x-window"),
    ("PFSelfFracOutsideSdPct", "panel_a.frac_outside_sd_band_pct", "{:.0f}",
     "percent of the x-window where |gA - 16-run mean| exceeds the light band (2 s.d.)"),
    ("PFSelfPooledRatioMin", "derived.aggregate.pooled_over_scaled_q95_min", "{:.1f}",
     "smallest ratio of the pooled KS to the reference 95th percentile divided by sqrt(16)"),
    ("PFSelfPooledRatioMax", "derived.aggregate.pooled_over_scaled_q95_max", "{:.1f}",
     "largest ratio of the pooled KS to the reference 95th percentile divided by sqrt(16)"),
    ("PFSelfLadderMarginMinSd", "ladder.margin_min_sd", "{:.1f}",
     "smallest ladder KS minus the tau = 0.123 reference 95th percentile, in s.d. of the 16 run KS"),
    # ---- round 2: effect of clipping + renormalising route A on its CDF (clip_cdf_shift)
    dict(macro="PFSelfClipShiftMax", path="derived.aggregate.clip_cdf_shift_max_up", fmt="sci1",
         bound="upper",
         desc="largest distance between route A's CDF as used and the price-implied CDF where the "
              "simulated paths live (K beyond the last negative lobe), rounded up to 2 s.f."),
    dict(macro="PFSelfClipShiftGridMax", path="derived.aggregate.clip_cdf_shift_grid_max_up",
         fmt="sci1", bound="upper",
         desc="the same over the whole grid 100..15000 (largest at K = 135-225, below the sample), "
              "rounded up to 2 s.f."),
    ("PFSelfClipShareLoPct", "derived.aggregate.clip_share_pct_lo", "{:.0f}",
     "smallest, over tau >= 0.373, of clip_cdf_shift as percent of the pooled KS"),
    ("PFSelfClipShareHiPct", "derived.aggregate.clip_share_pct_hi", "{:.0f}",
     "largest, over tau >= 0.373, of clip_cdf_shift as percent of the pooled KS"),
    ("PFSelfClipKsDropMin", "derived.aggregate.clip_ks_drop_seed42_min", "sci1",
     "smallest reduction of the seed-42 grid KS when the price-implied CDF replaces route A's"),
    ("PFSelfClipKsDropMax", "derived.aggregate.clip_ks_drop_seed42_max", "sci1",
     "largest reduction of the seed-42 grid KS when the price-implied CDF replaces route A's"),
)

_LADDER = (("PFSelfLadderSteps", "ladder.n_steps.{i}", "{:d}", "step count of ladder rung"),
           ("PFSelfLadderKs", "ladder.ks.{i}", "{:.5f}", "KS distance of ladder rung"))


def _entries():
    out = [e if isinstance(e, dict) else dict(macro=e[0], path=e[1], fmt=e[2], desc=e[3]) for e in _GLOBAL]
    for suffix, path, fmt, desc in _PER_TAU:
        for i, word in enumerate(TAU_WORDS):
            out.append(dict(macro=f"PFSelf{suffix}{word}", path=path.format(i=i), fmt=fmt,
                            desc=f"{desc}; maturity index {i} ({word})"))
    for suffix, path, fmt, desc in _PER_TAU_LETTER:
        for i, letter in enumerate("ABCDE"):
            out.append(dict(macro=f"PFSelf{suffix}{letter}", path=path.format(i=i), fmt=fmt,
                            desc=f"{desc}; maturity index {i} ({letter})"))
    for macro, path, fmt, desc in _LADDER:
        for i, word in enumerate(("One", "Two", "Three", "Four")):
            out.append(dict(macro=f"{macro}{word}", path=path.format(i=i), fmt=fmt,
                            desc=f"{desc} {i + 1} of 4 (123, 246, 492, 984 steps)"))
    for e in out:       # the quoted gap is that of the CURVE PLOTTED in panel (a): the 16-run mean
        if e["macro"] == "PFSelfMaxGapPctThree":
            e["path"] = "panel_a.max_gap_mean_pct"
            e["desc"] = ("max |gA - gB_mean| as percent of the peak NN density at tau = 0.373: the "
                         "16-run mean, i.e. the simulated curve plotted in panel (a)")
    return out


ENTRIES = _entries()
