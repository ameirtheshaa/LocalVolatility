"""Caption macros for Appendix Figure A1 (synth_benchmark); format: see pfnumbers/__init__.py.

Every `path` is a dot-path into the meta of data/synth_benchmark.json.  Percentages are stored as
percent numbers (0.19 means 0.19%), so a macro such as PFSynthFDMedZero prints "0.19" WITHOUT a
percent sign: write \\PFSynthFDMedZero\\% in the caption.  Level words: Zero = noise-free,
Low = 0.1 vol pt, Mid = 0.3 vol pt, High = 1.0 vol pt of implied-vol noise per quote.

Medians and min-max ranges are over 5 maturities x 2 seeds = 10 cases per noise level; the two
cases drawn in panels (a) and (b) are tau = 0.373, seed 1 (macros PFSynthClean... / PFSynthNoisy...).
"""

_LEVELS = ("Zero", "Low", "Mid", "High")         # index 0..3 in every per-level list of the meta
_NOISE = ("noise-free", "0.1 vol pt", "0.3 vol pt", "1.0 vol pt")


def _e(macro, path, fmt, desc):
    return dict(macro=macro, path=path, fmt=fmt, desc=desc)


def _per_level():
    out = []
    for i, (lv, noise) in enumerate(zip(_LEVELS, _NOISE)):
        fd_fmt = "{:.2f}" if i == 0 else "{:.0f}"     # 0.19 on exact quotes, whole percent beyond
        out += [
            _e(f"PFSynthFDMed{lv}", f"caption.fd_median_pct.{i}", fd_fmt,
               f"median relative L1 error of the raw second difference, {noise}, percent"),
            _e(f"PFSynthFDMin{lv}", f"caption.fd_min_pct.{i}", fd_fmt,
               f"smallest of the 10 raw second-difference errors, {noise}, percent"),
            _e(f"PFSynthFDMax{lv}", f"caption.fd_max_pct.{i}", fd_fmt,
               f"largest of the 10 raw second-difference errors, {noise}, percent"),
            _e(f"PFSynthNNMed{lv}", f"caption.nn_median_pct.{i}", "{:.1f}",
               f"median relative L1 error of the NN density, {noise}, percent"),
            _e(f"PFSynthNNMin{lv}", f"caption.nn_min_pct.{i}", "{:.1f}",
               f"smallest of the 10 NN density errors, {noise}, percent"),
            _e(f"PFSynthNNMax{lv}", f"caption.nn_max_pct.{i}", "{:.1f}",
               f"largest of the 10 NN density errors, {noise}, percent"),
            _e(f"PFSynthFDNeg{lv}", f"caption.fd_neg_count.{i}", "{:d}",
               f"raw second-difference values below zero, {noise}, out of the pooled points"),
            _e(f"PFSynthFDNegPct{lv}", f"caption.fd_neg_pct.{i}", "{:.0f}",
               f"share of raw second-difference values below zero, {noise}, percent"),
            _e(f"PFSynthNNRMSE{lv}", f"caption.nn_price_rmse_exact_median.{i}", "{:.1f}",
               f"median RMSE of the NN price against the exact price, {noise}, index points"),
            _e(f"PFSynthNoiseRMS{lv}", f"caption.injected_noise_rms_median.{i}", "{:.1f}",
               f"median RMS of the injected price noise, {noise}, index points"),
        ]
        out.append(_e(f"PFSynthNoise{lv}", f"caption.noise_vol_pts.{i}",
                      "{:g}" if i == 0 else "{:.1f}",
                      f"implied-vol noise per quote, {noise}, vol points"))
    return out


ENTRIES = _per_level() + [
    _e("PFSynthFDNegTotal", "caption.fd_neg_total", "{:d}",
       "raw second-difference points pooled per noise level (5 maturities x 2 seeds)"),
    _e("PFSynthNNMedLo", "caption.nn_median_lo_pct", "{:.1f}",
       "smallest NN median error over the four noise levels, percent"),
    _e("PFSynthNNMedHi", "caption.nn_median_hi_pct", "{:.1f}",
       "largest NN median error over the four noise levels, percent"),
    _e("PFSynthTau", "caption.tau", "{:.3f}", "maturity of panels (a) and (b)"),
    _e("PFSynthNSeeds", "caption.n_seeds", "{:d}", "noise realisations per level"),
    _e("PFSynthNMaturities", "caption.n_maturities", "{:d}", "maturities pooled per level"),
    _e("PFSynthNCases", "caption.n_cases", "{:d}", "cases pooled per noise level"),
    _e("PFSynthNQuotes", "caption.n_quotes", "{:d}", "quotes at tau = 0.373"),
    _e("PFSynthNInterior", "caption.n_interior", "{:d}",
       "interior strikes (three-point stencil) at tau = 0.373"),
    # the two cases drawn in panels (a) and (b): tau = 0.373, seed 1
    _e("PFSynthFDStrikeLo", "derived.scoring.fd_interval.0", "{:.0f}",
       "lowest interior strike at tau = 0.373: first point of the raw second difference"),
    _e("PFSynthFDStrikeHi", "derived.scoring.fd_interval.1", "{:.0f}",
       "highest interior strike at tau = 0.373: last point of the raw second difference"),
    _e("PFSynthFDFloor", "caption.fd_stencil_floor_pct", "{:.2f}",
       "relative L1 error of the raw second difference applied to the PDE truth's own prices at "
       "the tau = 0.373 strikes: the stencil's truncation error, percent"),
    _e("PFSynthPriceDev", "caption.quote_exact_vs_truth_price_dev", "{:.3f}",
       "largest gap between the quote files' exact prices and the PDE truth's prices at "
       "tau = 0.373, index points"),
    _e("PFSynthTruthRefine", "derived.truth.consistency.refine_relL1_max", "sci1",
       "largest change of the PDE truth when the strike grid is coarsened (relative L1, any maturity)"),
    _e("PFSynthCleanFD", "caption.clean.fd_rel_L1_pct", "{:.2f}",
       "panel (a): relative L1 error of the raw second difference, percent"),
    _e("PFSynthCleanNN", "caption.clean.nn_rel_L1_pct", "{:.2f}",
       "panel (a): relative L1 error of the NN density, percent"),
    _e("PFSynthCleanOffscale", "caption.clean.n_offscale", "{:d}",
       "panel (a): raw second-difference points beyond the axis"),
    _e("PFSynthNoisyNoise", "caption.noisy.noise_vol_pts", "{:g}",
       "panel (b): implied-vol noise per quote, vol points"),
    _e("PFSynthNoisyFD", "caption.noisy.fd_rel_L1_pct", "{:.0f}",
       "panel (b): relative L1 error of the raw second difference, percent"),
    _e("PFSynthNoisyNN", "caption.noisy.nn_rel_L1_pct", "{:.2f}",
       "panel (b): relative L1 error of the NN density, percent"),
    _e("PFSynthNoisyFDNeg", "caption.noisy.fd_neg_count", "{:d}",
       "panel (b): raw second-difference values below zero (of the interior strikes)"),
    _e("PFSynthNoisyOffscale", "caption.noisy.n_offscale", "{:d}",
       "panel (b): raw second-difference points beyond the axis (drawn as triangles)"),
    _e("PFSynthNoisyOffscaleUp", "caption.noisy.n_offscale_up", "{:d}",
       "panel (b): points above the top of the axis"),
    _e("PFSynthNoisyOffscaleDown", "caption.noisy.n_offscale_down", "{:d}",
       "panel (b): points below the bottom of the axis"),
    _e("PFSynthNoisyFDRank", "caption.noisy.fd_rank_in_pool", "{:d}",
       "panel (b): rank of its raw second-difference error among the 10 cases (10 = largest)"),
    _e("PFSynthNoisyFDPoolMed", "caption.noisy.fd_pool_median_pct", "{:.0f}",
       "median raw second-difference error of the 10 cases at 0.3 vol pt, percent"),
    # honest caveat: where the NN density is negative at all
    _e("PFSynthNNNegFracMax", "caption.nn_neg_frac_max_pct", "{:.0f}",
       "largest share of dense NN points below zero in any of the 40 runs, percent"),
    _e("PFSynthNNNegDepthMax", "caption.nn_neg_depth_max_pct", "{:.1f}",
       "deepest NN dip below zero, percent of the exact peak"),
    _e("PFSynthNNNegMassMax", "caption.nn_neg_mass_max", "sci1",
       "largest negative mass of the NN density in any run"),
    _e("PFSynthNNNegTau", "caption.nn_neg_taus.0", "{:.3f}",
       "the only maturity at which the NN density goes negative"),
]
