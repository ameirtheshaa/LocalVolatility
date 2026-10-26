# Figure manifest: forward-density figure set

Main Figures {{PFnumDax}}-{{PFnumReal}} and Appendix Figures {{PFnumSynth}}-{{PFnumExt}}, DAX call quotes of {{PFQuoteDate}} (spot {{PFSpot}}, rate {{PFRate}}, {{PFNCalls}} call quotes at the five maturities τ = {{PFTauA}}, {{PFTauB}}, {{PFTauC}}, {{PFTauD}}, {{PFTauE}}; trained strike range {{PFKTrainLo}}-{{PFKTrainHi}}).

> **Generated file.** `python -m paper_figures.make_figures_md` (step `figures_md` of `build_all.py`) writes this file from
> `FIGURES.template.md`, `captions.tex`, `out/paper_numbers.json` and `provenance/*.json`. Edit the template, not this file.
> Every number is the value of a macro of `out/paper_numbers.tex` (resolved from `data/*.json`); the captions are the final captions of
> `captions.tex` with the macros resolved. A booklet of all seven figures with these captions is `out/forward_density_figures.pdf`.

## 1. Manifest

{{table:manifest}}

Labels used by the captions and the deck: `fig:dax`, `fig:self`, `fig:ivs`, `fig:bsb`, `fig:real`, `fig:synth`, `fig:ext` (Figures {{PFnumDax}}, {{PFnumSelf}}, {{PFnumIvs}}, {{PFnumBsb}}, {{PFnumReal}}, {{PFnumSynth}}, {{PFnumExt}}).
Double-column figures are 7.0 in wide and single-column figures 3.4 in wide; the booklet scales the double-column ones to the 6.77 in text width of its A4 pages (0.97×) and shows the single-column ones at natural size.

**How the numbers are written.** `\PFxxx{}` macros are `\ensuremath{...}` (true minus sign, `a\times10^{b}`, `40{,}000`); a macro followed by a space needs `{}`; a percentage is `\PFxxx\%`. Macros whose value a caption or this file uses as a bound ("at most", "up to", "within", "down to", "at least", "over") are rounded so the bound stays literally true (`make_numbers.py` fails otherwise; `out/paper_numbers.json` records for every numeric macro whether the shown number is a true upper bound, `displayed_ge_value`, or lower bound, `displayed_le_value`, of the stored value); `PFX...` macros are caption-precision variants or numbers no per-figure registry carries (`caption_extras.py`).

**Caption budget.** Each caption has 70 to 225 words. Counted on the resolved text:

{{table:budget}}

## 2. The figures

### Figure {{PFnumDax}}: DAX prices, raw second differences against the NN density

{{files:Dax}}

**Caption (final).**

> {{caption:Dax}}

**Claim supported.** On the {{PFQuoteDate}} DAX call prices, three-point second differences are isolated spikes (the largest {{PFDaxSpikeRep}}× the peak of the NN density at τ = {{PFDaxTau}}, the maturity with the widest quoted strike range and the lowest RMS misfit; {{PFDaxSpikeMin}}-{{PFDaxSpikeMax}}× over the five maturities) between values within the rounding bound, whereas the NN density is one smooth estimate that is non-negative inside the quoted strikes.

**Limitation.** Nothing in this figure measures the accuracy of the NN density (the DAX has no known density, and Figure {{PFnumSynth}} tests i.i.d. noise, not piecewise-linear prices), its implied distribution function dips slightly below zero outside the quoted strikes (Figure {{PFnumIvs}}), and the one-point sensitivity example holds at τ = {{PFDaxTau}} only.

{{table:dax}}

**Proposed manuscript sentences.**

1. Figure {{PFnumDax}} contrasts two density estimates for the DAX call prices of {{PFQuoteDate}} at τ = {{PFDaxTau}}: the NN density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K², obtained by automatic differentiation of the calibrated price surface, and the three-point second differences of the {{PFDaxQuotesRep}} reported prices on their non-uniform strike ladder.
2. The second differences are isolated spikes, the largest {{PFDaxSpikeRep}} times the NN peak at this maturity ({{PFDaxSpikeMin}}-{{PFDaxSpikeMax}} across the five), separated by values within the rounding bound of zero ({{PFDaxWithinRep}} of {{PFDaxInteriorRep}} interior strikes at this maturity, from {{PFDaxWithinA}} of {{PFDaxInteriorA}} at τ = {{PFTauA}} to {{PFDaxWithinE}} of {{PFDaxInteriorE}} at τ = {{PFTauE}}); {{PFDaxNegRaw}} of the {{PFDaxInterior}} interior strikes over all maturities are negative, but none exceeds the bound, so their sign is unresolved and they are not evidence of a negative probability.
3. The prices are piecewise linear over long stretches ({{PFDaxRunQuotes}} consecutive prices collinear to rounding between K = {{PFDaxRunLo}} and {{PFDaxRunHi}} at this maturity), so the curvature collects at the kinks and the prices alone do not determine the density at this spacing; moving one at-the-money price by {{PFDaxSensDelta}} index point shifts the raw estimate by {{PFDaxSensShift}}, {{PFDaxSensRatio}} times the NN peak at this maturity.
4. The NN density is one smooth estimate fitting these prices to {{PFDaxRmseRep}} index points RMS and non-negative inside the quoted strikes; far below them (K ≈ {{PFIvsArbKloC}}-{{PFIvsArbKhiC}} at this maturity) its implied distribution function dips slightly below zero (Figure {{PFnumIvs}}), and Figure {{PFnumSynth}} tests accuracy under i.i.d. noise, not piecewise-linear prices.

**Establishes:** that raw second differences of these prices cannot serve as a density at this strike spacing, and that the NN density is a smooth alternative that is non-negative inside the quoted strikes.

**Does not establish:** that the NN density is accurate (there is no known truth here), that a negative raw second difference is a negative probability, that the NN density is non-negative outside the quoted strikes, or that the sensitivity ratio of {{PFDaxSensRatio}} holds at other maturities (it is {{PFDaxSensRatioD}}-{{PFDaxSensRatioB}} there; never generalise it).

**Further limits and notes.**

- Choice of maturity: the plotted maturity, τ = {{PFDaxTau}}, is the most favourable of the five (the widest quoted strike range and the lowest RMS misfit: {{PFDaxRmseRep}} index points, against {{PFDaxRmseMax}} at the worst maturity); the per-maturity counts in the caption ({{PFDaxWithinA}} of {{PFDaxInteriorA}} at τ = {{PFTauA}} to {{PFDaxWithinE}} of {{PFDaxInteriorE}} at τ = {{PFTauE}}) and the table cover the rest.
- The precision bound uses ε = {{PFDaxEpsRound}}, half the {{PFDaxEpsCons}} reporting step. With the full step (ε = {{PFDaxEpsCons}}) {{PFDaxWithinCons}} values are within the bound and {{PFDaxNegBeyondCons}} negative values lie beyond it. The prices are reported to {{PFDaxEpsCons}} index points and long runs are collinear to within that step (section 4), so ε covers rounding only and is a lower bound on the price uncertainty.
- The longest collinear run at this maturity ({{PFDaxRunQuotes}} prices, K = {{PFDaxRunLo}}-{{PFDaxRunHi}}) has no second difference that is exactly zero: its largest deviation from the straight line is {{PFDaxRunDev}} index points, below ε.
- Outside the quoted strike range the NN density does take small negative values: {{PFDaxNNnegExtrapPctMin}}-{{PFDaxNNnegExtrapPctMax}}% of the extrapolated grid points, the most negative {{PFDaxNNminFExtrapMin}}; its implied distribution function is slightly negative there (section 4, Figure {{PFnumIvs}}). Inside the quoted ranges and inside the trained box it has {{PFDaxNNnegQuoted}} negative grid points (all maturities).
- Static no-arbitrage at this maturity: the NN's implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is below −10<sup>−5</sup> over K = {{PFIvsArbKloC}}-{{PFIvsArbKhiC}} at τ = {{PFDaxTau}}, all of it far below the lowest quoted strike ({{PFXRealisedKLoThree}}); Figure {{PFnumIvs}} states the violation for every maturity (its minimum, {{PFIvsArbQminAll}}, is at τ = {{PFTauA}}), and the caption of this figure gives the range for the maturity it plots.
- One inference-only evaluation: the price curve of the frozen network nbexpk7 at τ = {{PFDaxTau}} on {{PFDaxInferPoints}} strikes, reproducing the cached prices at the quote strikes to a relative tolerance of {{PFDaxInferTol}}.

**Left out of the caption for length (70-225 words).** The non-uniform strike ladder; the within-bound counts at τ = {{PFTauB}} and {{PFTauD}} ({{PFDaxWithinB}} of {{PFDaxInteriorB}} and {{PFDaxWithinD}} of {{PFDaxInteriorD}}; see the table); the one-point sensitivity example ({{PFDaxSensRatio}}× at this maturity, {{PFDaxSensRatioD}}-{{PFDaxSensRatioB}}× at the others); the RMS misfit range {{PFDaxRmseMin}}-{{PFDaxRmseMax}} across maturities; the ε = {{PFDaxEpsCons}} full-step counts; and the extrapolated negative fractions of the NN density ({{PFDaxNNnegExtrapPctMin}}-{{PFDaxNNnegExtrapPctMax}}%).

### Figure {{PFnumSelf}}: self-consistency, NN density against the simulated terminal law

{{files:Self}}

**Caption (final).**

> {{caption:Self}}

**Claim supported.** At τ = {{PFSelfTauRep}} the NN density (read from the curvature of the learned price surface) and the terminal distribution of the learned local-volatility model (simulated: {{PFSelfRuns}} independent runs of {{PFSelfPaths}} antithetic Euler paths) differ by at most {{PFXSelfMaxGapMeanPct}}% of the peak (mean of the runs); the {{PFSelfRuns}}-run mean resolves that difference over {{PFSelfFracOutsidePct}}% of the plotted strikes, but it stays within single-run variability, and the Kolmogorov-Smirnov distances are small at every maturity (run means {{PFSelfKsMeanMin}}-{{PFSelfKsMeanMax}}).

**Limitation.** A difference is resolved at τ = {{PFTauA}} ({{PFSelfAboveRefOne}} of {{PFSelfRuns}} runs above the reference's 95th percentile, surviving {{PFSelfLadderFactor}}× step refinement in single runs) and, less strongly, at τ = {{PFTauB}} ({{PFSelfAboveRefTwo}} of {{PFSelfRuns}}), single runs do not clearly resolve one at τ ≥ {{PFTauC}} ({{PFSelfAboveRefThree}}, {{PFSelfAboveRefFour}} and {{PFSelfAboveRefFive}} of {{PFSelfRuns}} runs above the 95th percentile), at τ = {{PFSelfTauRep}} the {{PFSelfRuns}}-run mean leaves its ±2 s.e. band over {{PFSelfFracOutsidePct}}% of the window but the difference stays inside the ±2 s.d. band of a single run, and the KS distance mixes the network's Dupire-equation residual with Euler and sampling error, so it is not a direct measure of the Dupire residual.

{{table:self}}

**Proposed manuscript sentences.**

1. Figure {{PFnumSelf}} tests the internal consistency of the calibrated model, whose price network and local-volatility network η are trained jointly, η through the Dupire-equation residual (a soft loss, not an exact constraint): the NN density, obtained from the curvature of the learned call-price surface (clipped at zero and renormalised), is compared with the terminal distribution of the local-volatility model, simulated by an Euler scheme with Δt = {{PFSelfDt}} ({{PFSelfRuns}} independent runs of {{PFSelfPaths}} antithetic paths); both curves are smoothed with the same Gaussian kernel (h = {{PFSelfBandwidth}} at τ = {{PFSelfTauRep}}).
2. At τ = {{PFSelfTauRep}} the two curves differ by at most {{PFXSelfMaxGapMeanPct}}% of the peak (mean of the runs). The lower strip shows the difference with two bands: it leaves the dark band (±2 standard errors of the {{PFSelfRuns}}-run mean, the Monte Carlo error of the plotted mean) over {{PFSelfFracOutsidePct}}% of the plotted strikes, so the {{PFSelfRuns}}-run mean resolves it there, but it stays inside the light band (±2 standard deviations of a single run, the sampling variability of one run, not a confidence interval) throughout, so it is within single-run variability.
3. The Kolmogorov-Smirnov distances are small at every maturity (run means {{PFSelfKsMeanMin}}-{{PFSelfKsMeanMax}}) but exceed the Monte Carlo sampling reference at τ = {{PFTauA}} ({{PFSelfAboveRefOne}} of {{PFSelfRuns}} runs above its 95th percentile, also in single runs with an {{PFSelfLadderFactor}}-fold smaller time step) and, less strongly, at τ = {{PFTauB}} ({{PFSelfAboveRefTwo}} of {{PFSelfRuns}}); at τ ≥ {{PFTauC}} single runs do not clearly resolve a difference ({{PFSelfAboveRefThree}} of {{PFSelfRuns}} runs above the 95th percentile at τ = {{PFTauC}}, {{PFSelfAboveRefFour}} at {{PFTauD}} and {{PFSelfAboveRefFive}} at {{PFTauE}}), and no significance is claimed there.
4. Pooling all {{PFSelfPooledPaths}} paths suggests a small systematic difference at every maturity (pooled KS {{PFXSelfPooledKsMin}} to {{PFXSelfPooledKsMax}}, which is {{PFSelfPooledRatioMin}} to {{PFSelfPooledRatioMax}} times the 95th percentile of the reference scaled by 1/√{{PFSelfRuns}} (the "scaled reference" below), a comparison for orientation only, against a clipping effect of at most {{PFSelfClipShiftMax}}); the KS distance combines the network's Dupire-equation residual, the Euler time-discretisation error and Monte Carlo noise, and is not a direct measure of the Dupire residual.

**Establishes:** that the learned price surface and the learned local-volatility dynamics are close at every maturity, with a resolved difference at τ = {{PFTauA}} and, less strongly, at τ = {{PFTauB}}, and, from the pooled paths, a small systematic difference suggested at every maturity.

**Does not establish:** exact agreement, either a difference or its absence at τ ≥ {{PFTauC}} (single runs do not clearly resolve one), that the sampling reference captures any bias shared by all runs (it cannot), that either band is a confidence interval, or that the comparison of the pooled distance with the scaled reference (ratio {{PFSelfPooledRatioMin}}-{{PFSelfPooledRatioMax}}) is a significance test (it is for orientation only).

**Further limits and notes.**

- The plotted curve is the {{PFSelfRuns}}-run mean. Earlier drafts plotted the seed-42 production run, whose largest density gap at τ = {{PFSelfTauRep}} is {{PFXSelfMaxGapProdPct}}% of the peak, against {{PFXSelfMaxGapMeanPct}}% for the mean. The light band has a half-width of at most {{PFSelfBandSdPct}}% of the peak and the dark band of at most {{PFXSelfBandSePct}}%.
- Model definition (the caption's "the local-volatility network trained with it through the Dupire equation"): the network η is trained jointly with the price network, the Dupire equation entering the training loss as a residual penalty (a soft loss, not an exact constraint, so the residual is small but not zero after training; `docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`, Section 7.2). The simulated terminal law is that of the local-volatility model derived from η, discretised by an Euler scheme (Δt = {{PFSelfDt}}) with {{PFSelfPaths}} antithetic paths per run.
- Reading of the strip (the conclusion the caption states): the difference between the NN density and the {{PFSelfRuns}}-run mean of the simulation is at most {{PFXSelfMaxGapMeanPct}}% of the peak; it leaves the dark band (±2 s.e. of the {{PFSelfRuns}}-run mean, the Monte Carlo error of the plotted mean) over {{PFSelfFracOutsidePct}}% of the plotted strikes, so the {{PFSelfRuns}}-run mean resolves it, but it stays inside the light band (±2 s.d. of a single run, the sampling variability of one run) over the whole window, so it is within single-run variability. The strip legend names both bands, and neither is a confidence interval.
- Run means against reference means (the Welch t is indicative only, because the run statistics and the leave-one-out reference are computed from the same runs): τ = {{PFTauA}}, {{PFSelfKsMeanOne}} against {{PFSelfRefMeanA}} (Welch t = {{PFSelfWelchA}}); τ = {{PFTauB}}, {{PFSelfKsMeanTwo}} against {{PFSelfRefMeanB}} (t = {{PFSelfWelchB}}), so τ = {{PFTauB}} is also resolved, less strongly than τ = {{PFTauA}} (Welch t {{PFSelfWelchB}}; {{PFSelfAboveRefTwo}} of {{PFSelfRuns}} runs above the 95th percentile, against {{PFSelfAboveRefOne}} of {{PFSelfRuns}}); at τ ≥ {{PFTauC}}, t = {{PFSelfWelchC}}, {{PFSelfWelchD}} and {{PFSelfWelchE}}, so no difference of the means is clearly resolved there. The runs above the reference's largest value number {{PFSelfAboveMaxA}}, {{PFSelfAboveMaxB}}, {{PFSelfAboveMaxC}}, {{PFSelfAboveMaxD}} and {{PFSelfAboveMaxE}} of {{PFSelfRuns}} at the five maturities; chance alone would put about one run there. The reference's 95th percentile interpolates between its two largest values, so chance alone puts one to two runs of {{PFSelfRuns}} above it (against {{PFSelfAboveRefThree}}, {{PFSelfAboveRefFour}} and {{PFSelfAboveRefFive}} at τ ≥ {{PFTauC}}). The count of {{PFSelfAboveRefThree}} at τ = {{PFTauC}} comes closest to a signal, but with a chance probability of about 0.10 per run, {{PFSelfAboveRefThree}} or more of {{PFSelfRuns}} has a probability of about 0.07: single runs do not clearly resolve a difference there, and no significance is claimed from them at τ ≥ {{PFTauC}}.
- Reference construction: each run against the pool of the other {{PFXSelfOtherRuns}} (leave-one-out), rescaled to the one-run scale; the box spans its median to 95th percentile, the tick its mean. The i.i.d. Kolmogorov reference for {{PFSelfPaths}} paths (median {{PFXSelfIidMedian}}, 95th percentile {{PFXSelfIidQNinetyFive}}) would put every run mean below its 95th percentile, including τ = {{PFTauA}} ({{PFSelfKsMeanOne}}); the exceedances at τ = {{PFTauA}} and {{PFTauB}} therefore rest on the empirical reference, which reflects the antithetic sampling actually used (section 7).
- The "scaled reference" (of this file, not of the caption) is the reference's 95th percentile times 1/√{{PFSelfRuns}}, the scale a noise-only KS distance would have for a {{PFSelfRuns}}-run pool if KS noise scaled as 1/√n; the pooled KS is {{PFSelfPooledRatioMin}}-{{PFSelfPooledRatioMax}} times it. This is for orientation only, because KS noise need not scale as 1/√n, which is why the caption says "suggests", not "resolves".
- Clipping: route A is clipped at zero and renormalised before the KS. Where the simulated paths live its distribution function lies above the price-implied one by (Z − 1)(1 − F<sub>A</sub>) ≤ {{PFSelfClipShiftMax}}; over the whole grid the shift is at most {{PFSelfClipShiftGridMax}} (mass the network puts below K = {{PFKGridLo}}). Replacing F<sub>A</sub> by the price-implied distribution function lowers the seed-42 grid KS by {{PFSelfClipKsDropMin}} to {{PFSelfClipKsDropMax}}, so clipping can only inflate the reported distances; it accounts for {{PFSelfClipShareLoPct}}-{{PFSelfClipShareHiPct}}% of the pooled KS at τ ≥ {{PFTauC}} ({{PFXSelfClipShareA}}% and {{PFXSelfClipShareB}}% at τ = {{PFTauA}} and {{PFTauB}}).
- Route A is clipped, renormalised and smoothed (bandwidth h = {{PFSelfBandwidth}} index points at τ = {{PFSelfTauRep}}), so its peak differs from that of the NN density of Figure {{PFnumDax}}.
- The coupled test of Δt against Δt/2 exists only at τ = {{PFSelfTauRep}}: the mean change of the KS distance is {{PFSelfDtCheckChange}} with standard error {{PFSelfDtCheckChangeSe}}, and the largest per-run gap between the two empirical CDFs is {{PFSelfDtCheckRunGapMax}}. The refinement ladder at τ = {{PFSelfLadderTau}} ({{PFSelfLadderStepsOne}}, {{PFSelfLadderStepsTwo}}, {{PFSelfLadderStepsThree}} and {{PFSelfLadderStepsFour}} steps; KS {{PFSelfLadderKsOne}}, {{PFSelfLadderKsTwo}}, {{PFSelfLadderKsThree}}, {{PFSelfLadderKsFour}}) is one seed and uncoupled; its lowest value is {{PFSelfLadderMarginMinSd}} s.d. above the reference's 95th percentile.
- {{PFSelfOutsideTrainedPct}}% of the NN probability mass at τ = {{PFSelfTauRep}} lies outside the trained strike range [{{PFSelfTrainedLo}}, {{PFSelfTrainedHi}}] (the shaded part of panel (a)).

**Left out of the caption for length (70-225 words).** Δt = {{PFSelfDt}} and the smoothing bandwidth (h = {{PFSelfBandwidth}} at τ = {{PFSelfTauRep}}); the details of the {{PFSelfLadderFactor}}-fold step refinement (a single uncoupled run at τ = {{PFTauA}}, its lowest KS value {{PFSelfLadderMarginMinSd}} s.d. above the reference's 95th percentile); the counts above the 95th percentile at τ ≥ {{PFTauC}} ({{PFSelfAboveRefThree}}, {{PFSelfAboveRefFour}} and {{PFSelfAboveRefFive}} of {{PFSelfRuns}}); the comparison of the pooled KS with the reference scaled by 1/√{{PFSelfRuns}} (ratio {{PFSelfPooledRatioMin}}-{{PFSelfPooledRatioMax}}, for orientation only) and the clipping effect (at most {{PFSelfClipShiftMax}}; it can only inflate the distances); the band half-widths (at most {{PFSelfBandSdPct}}% and {{PFXSelfBandSePct}}% of the peak); and the table of exceedance counts, Welch statistics and reference means above.

### Figure {{PFnumIvs}}: density-reconstructed implied volatilities against the market smile

{{files:Ivs}}

**Caption (final).**

> {{caption:Ivs}}

**Claim supported.** Calls reconstructed by integrating the NN density reproduce the NN call surface to the network's float32 evaluation noise (at most {{PFIvsMaxCfCnn}} index points), so the NN-minus-market differences in implied volatility (RMSE {{PFIvsRmseAll}} vol points over {{PFIvsNDefinedAll}} of {{PFIvsNQuotesAll}} prices) are those of the original calibration, not of the density extraction.

**Limitation.** The comparison with the market is in-sample; the NN genuinely under-prices the deep-in-the-money calls at τ = {{PFTauA}}, falls {{PFIvsShortRelMinC}}-{{PFIvsShortRelMaxC}}% short of the market price from K = {{PFIvsShortKC}} at τ = {{PFTauC}}, and violates static no-arbitrage in the far left tail (implied distribution function down to {{PFIvsArbQminA}}).

{{table:ivs}}

**Proposed manuscript sentences.**

1. Figure {{PFnumIvs}} converts the calls reconstructed from the NN density (by integrating it back to prices) into implied volatilities and compares them with the market smile at τ = {{PFTauA}}, {{PFTauC}} and {{PFTauE}}.
2. The reconstruction reproduces the NN call surface to at most {{PFIvsMaxCfCnn}} index points, the float32 evaluation-noise floor of the network; in volatility terms the difference is at most {{PFIvsMaxDensNnRest}} vol points for τ ≥ {{PFTauB}} and {{PFIvsMaxDensNn}} vol points at τ = {{PFTauA}} (K = {{PFIvsItmKFirst}}, where vega is lowest).
3. The remaining differences from the market belong to the calibration and are in-sample, since the same {{PFIvsNQuotesAll}} prices calibrated the surface; the overall RMSE is {{PFIvsRmseAll}} vol points over the {{PFIvsNDefinedAll}} prices with a defined implied volatility.
4. At τ = {{PFTauA}} the network genuinely underprices several deep-in-the-money calls (K = {{PFIvsItmKFirst}}-{{PFIvsItmKLast}}): price errors of {{PFIvsItmPxAbsMin}}-{{PFIvsItmPxAbsMax}} index points are amplified into implied-volatility errors of {{PFIvsItmErrAbsMin}}-{{PFIvsItmErrAbsMax}} vol points by the very low vega ({{PFIvsItmVegaFirst}}-{{PFIvsItmVegaLast}} index points per vol point, against {{PFIvsVegaAtm}} at the money), and {{PFIvsNUndefinedAll}} reconstructed prices fall slightly below discounted intrinsic value, which violates static no-arbitrage and leaves them without an implied volatility; the upside shortfall (τ = {{PFTauC}}: from K = {{PFIvsShortKC}}, {{PFIvsShortRelMinC}}-{{PFIvsShortRelMaxC}}% below the market; τ = {{PFTauE}}: from K = {{PFIvsShortKE}}) is a calibration misfit inherited by the density.

**Establishes:** that the density extraction preserves the NN call surface, and hence the smile it implies, and where that surface departs from the market smile.

**Does not establish:** an out-of-sample fit, that the upside is under-priced at every maturity (the τ = {{PFTauA}} upside error has the opposite sign, mean {{PFIvsUpMeanA}} vol points), that the τ = {{PFTauA}} deep-in-the-money errors are a tiny price miss at near-zero vega (the price miss of {{PFIvsItmPxAbsMin}}-{{PFIvsItmPxAbsMax}} index points is genuine, thousands of times the {{PFDaxEpsCons}} reporting step), or that the NN distribution function is a valid one in the far tails (it is slightly negative there).

**Further limits and notes.**

- Units: reconstructed minus NN is at most {{PFIvsMaxDensNn}} vol points (τ = {{PFTauA}}, K = {{PFIvsItmKFirst}}) and at most {{PFIvsMaxDensNnRest}} vol points for τ ≥ {{PFTauB}}; in price it is at most {{PFIvsMaxCfCnn}} index points, the network's float32 evaluation-noise floor.
- Static no-arbitrage. With Q(S ≤ K) = 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K (a central difference of the cached prices, step 10), C − (S<sub>0</sub> − K e<sup>−rτ</sup>) = e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk, so a region with Q < 0 can pull the price below its lower bound. Q is below −10<sup>−5</sup> in the far left tail at every maturity and most negative at τ = {{PFTauA}}, where it falls to {{PFIvsArbQminAll}} ({{PFIvsArbQminAllHtwenty}} with the step 20) below K ≈ {{PFIvsArbKhiA}} (Q < 0 up to K ≈ {{PFIvsArbKhiZeroA}}); at τ = {{PFTauC}} it is below the threshold over K = {{PFIvsArbKloC}}-{{PFIvsArbKhiC}}. The threshold of −10<sup>−5</sup> is only {{PFIvsArbThresholdSigma}} s.d. of the float32 noise of the difference (it marks the region, not significance); the minima are at least {{PFIvsArbQminOverNoiseMin}} s.d.
- Why the three prices fall below the bound (the "because" of the caption). The exp_k ansatz fixes C<sub>NN</sub>(0, τ) = S<sub>0</sub> at every maturity (`docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`), so the gap C(K) − (S<sub>0</sub> − K e<sup>−rτ</sup>) is zero at K = 0 and, by the identity above, equals e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk; the caption's "the price minus discounted intrinsic value is the discounted integral of that function up to the strike" is exactly this identity (the price minus the bound is negative exactly when the integral is). A price below the bound at K = {{PFXIvsUndefKLo}}-{{PFXIvsUndefKHi}} therefore requires Q < 0 somewhere below K, and the data locate it below K ≈ {{PFIvsArbKhiA}}. A referee's numerical check confirms it (supporting table below): integrating the raw density from K = {{PFKGridLo}}, with the mass the network puts below K = {{PFKGridLo}} added, gives the gaps of the three prices up to a constant, the contribution of [0, {{PFKGridLo}}].
- Upside shortfall from the first strike with an NN price at least 30% below the market: τ = {{PFTauC}}, from K = {{PFIvsShortKC}} (x ≈ {{PFIvsShortXC}}, {{PFIvsShortNC}} prices, NN {{PFIvsShortRelMinC}}-{{PFIvsShortRelMaxC}}% below the market, {{PFIvsShortIvLoC}} to {{PFIvsShortIvHiC}} vol points); τ = {{PFTauE}}, from K = {{PFIvsShortKE}} (x ≈ {{PFIvsShortXE}}, {{PFIvsShortNE}} prices, {{PFIvsShortRelMinE}}-{{PFIvsShortRelMaxE}}% below, {{PFIvsShortIvLoE}} to {{PFIvsShortIvHiE}} vol points). It is not a tiny-price effect: the market price at K = {{PFIvsShortKC}} is {{PFXIvsShortPmaxC}} index points.
- Far upside at τ = {{PFTauC}}: the {{PFIvsFarN}} prices from K = {{PFIvsFarK}} have NN-minus-market errors of {{PFIvsFarLo}} to {{PFIvsFarHi}} vol points, which are {{PFIvsFarPxMin}} to {{PFIvsFarPxMax}} index points in price; their highest market price is {{PFXIvsFarPMax}} index points and their highest vega {{PFIvsFarVegaMax}} index points per vol point.
- Far upside at τ = {{PFTauA}} (x > 0.2, from K = {{PFIvsFarUpKfromA}}, {{PFIvsFarUpNA}} prices): the NN is {{PFIvsFarUpRelMinA}}-{{PFIvsFarUpRelMaxA}}% above the market price ({{PFIvsFarUpIvLoA}} to {{PFIvsFarUpIvHiA}} vol points) on market prices of at most {{PFIvsFarUpPmaxA}} index points. The market prices there are themselves piecewise linear (collinear to rounding over K = 7100-7400 and 7500-7800).
- The {{PFIvsNUndefinedAll}} undefined prices (τ = {{PFTauA}}, K = {{PFXIvsUndefKLo}}-{{PFXIvsUndefKHi}}) lie {{PFIvsGapMin}}-{{PFIvsGapMax}} index points below discounted intrinsic value.

**Supporting table.** Numerical check of the argument above at τ = {{PFTauA}} (e<sup>−rτ</sup> times the integral of the price-implied distribution function from K = {{PFKGridLo}} up to K, against the observed gap C<sub>NN</sub>(K) − (S<sub>0</sub> − K e<sup>−rτ</sup>) of each of the three undefined prices; the last column is the part of the identity that lies in [0, {{PFKGridLo}}]):

{{table:arb}}

**Left out of the caption for length (70-225 words).** The list of the three maturities (it is in the panel titles); the position and size of the shortfall at τ = {{PFTauE}} beyond what the caption gives (x ≈ {{PFIvsShortXE}}, {{PFIvsShortRelMinE}}-{{PFIvsShortRelMaxE}}% below the market); the units of reconstructed minus NN in vol points ({{PFIvsMaxDensNn}} at τ = {{PFTauA}}, {{PFIvsMaxDensNnRest}} otherwise); the formula behind the static no-arbitrage statement and its noise margin; the far-upside errors at τ = {{PFTauC}} from K = {{PFIvsFarK}}; and the relative excess of the NN price over the market at τ = {{PFTauA}} ({{PFIvsFarUpRelMinA}}-{{PFIvsFarUpRelMaxA}}%).

### Figure {{PFnumBsb}}: NN density against the Black-Scholes benchmark

{{files:Bsb}}

**Caption (final).**

> {{caption:Bsb}}

**Claim supported.** At τ = {{PFTauC}} the NN density (unclipped) has a heavier left tail (below x ≈ {{PFXBsbCrossX}}) than the lognormal density at the market at-the-money-forward implied volatility ({{PFBsbSigmaC}}%), and the probability of a fall below {{PFXBsbAlpha}} F<sub>T</sub>, read from the digital identity, exceeds the Black-Scholes value at every accepted maturity ({{PFXBsbQrecC}}% against {{PFXBsbQbsC}}% at τ = {{PFTauC}}), clearest, among the accepted maturities whose threshold lies inside the quotes, at the intermediate ones; for those the first differences of the quotes alone, without the network, bracket the probability above the Black-Scholes value ({{PFBsbBrLoC}}-{{PFBsbBrHiC}}% against {{PFXBsbQbsC}}% at τ = {{PFTauC}}, {{PFBsbBrLoD}}-{{PFBsbBrHiD}}% against {{PFXBsbQbsD}}% at τ = {{PFTauD}}), and the NN lies within {{PFBsbNnOutMaxPp}} percentage points of the brackets.

**Limitation.** This is an interpretation of the smile in probability terms and not a validation: τ = {{PFTauA}} is excluded by the {{PFBsbTolFit}}-vol-point fit criterion, nothing is claimed about the right tail (the network prices calls {{PFIvsShortRelMinC}}-{{PFIvsShortRelMaxC}}% below the market from x ≈ {{PFBsbXdotC}} on, Figure {{PFnumIvs}}), the quote brackets are first differences over one or two strike intervals and not confidence intervals (they assume a monotone distribution function between adjacent midpoints and collapse to a point where the prices are collinear, as at τ = {{PFTauC}}), and at τ = {{PFXBsbFootTau}} the probability rests on extrapolation (the threshold lies {{PFBsbGapB}} points below the lowest quoted strike).

{{table:bsb}}

**Proposed manuscript sentences.**

1. Figure {{PFnumBsb}} interprets the smile in probability terms: at T = τ = {{PFTauC}} the NN density (unclipped) of x = log(S<sub>T</sub>/F<sub>T</sub>) is compared with the lognormal density of Black-Scholes at the market at-the-money-forward implied volatility ({{PFBsbSigmaC}}%); the NN density has the heavier left tail below x ≈ {{PFXBsbCrossX}}, and the right tail is not interpreted because the network prices calls {{PFIvsShortRelMinC}}-{{PFIvsShortRelMaxC}}% below the market from x ≈ {{PFBsbXdotC}} on (hatched in panel (a)).
2. The probability that S<sub>T</sub> falls below {{PFXBsbAlpha}} F<sub>T</sub> is read directly from the call surface as the digital price 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K at K = {{PFXBsbAlpha}} F<sub>T</sub> (a central difference, without integrating or renormalising the density); it exceeds the Black-Scholes value at every accepted maturity: {{PFXBsbQrecB}}/{{PFXBsbQrecC}}/{{PFXBsbQrecD}}/{{PFXBsbQrecE}}% against {{PFXBsbQbsB}}/{{PFXBsbQbsC}}/{{PFXBsbQbsD}}/{{PFXBsbQbsE}}% for τ = {{PFTauB}}, {{PFTauC}}, {{PFTauD}} and {{PFTauE}}, clearly so at τ = {{PFTauC}} and {{PFTauD}}; at τ = {{PFTauE}} the excess equals the effect of a {{PFBsbExcessVolE}}-vol-point change in the at-the-money volatility, and at τ = {{PFXBsbFootTau}} it rests on extrapolation. The first differences of the quotes bracket the same probability without the network: the lower end of the bracket exceeds the Black-Scholes value at τ = {{PFTauC}}, {{PFTauD}} and {{PFTauE}} ({{PFBsbBrLoC}}/{{PFBsbBrLoD}}/{{PFBsbBrLoE}}% against {{PFXBsbQbsC}}/{{PFXBsbQbsD}}/{{PFXBsbQbsE}}%), at τ = {{PFXBsbFootTau}} the quotes give only an upper bound (at most {{PFBsbBrUbB}}%), and the NN lies within {{PFBsbNnOutMaxPp}} percentage points of the brackets.
3. The 5/50/95% quantile skewness of S<sub>T</sub> is negative for the NN density ({{PFBsbQskewRecAccMin}} to {{PFBsbQskewRecAccMax}} at τ ≥ {{PFXBsbFootTau}}) and positive for Black-Scholes ({{PFBsbQskewBsAccMin}} to {{PFBsbQskewBsAccMax}}); the first differences of the quotes themselves confirm the negative sign at every accepted maturity ({{PFBsbQskewQuoteC}} and {{PFBsbQskewQuoteD}} where it is defined, at τ = {{PFTauC}} and {{PFTauD}}; upper bounds of {{PFBsbQskewQuoteHiUbB}} at τ = {{PFXBsbFootTau}} and {{PFBsbQskewQuoteHiUbE}} at τ = {{PFTauE}}).
4. Maturity τ = {{PFTauA}} is excluded because the implied-volatility error at the nearest quote ({{PFXBsbAbsErrA}} vol points) exceeds the {{PFBsbTolFit}}-vol-point fit tolerance, and every tolerance from {{PFBsbTolRobustLo}} up to (not including) {{PFBsbTolRobustHi}} vol points gives the same exclusion; consistently, the NN value there ({{PFXBsbNnPctFineA}}%) lies below the bracket of the quotes ({{PFXBsbBrLoFineA}}-{{PFXBsbBrHiFineA}}%); no statement is made about the right tail, where the smile is misfit (Figure {{PFnumIvs}}).

**Establishes:** that, where the threshold {{PFXBsbAlpha}} F<sub>T</sub> lies inside the quoted strikes (τ ≥ {{PFTauC}}), the calibrated surface puts more probability on a fall of {{PFXBsbAlpha}} F<sub>T</sub> or more than a lognormal density at the market at-the-money-forward volatility, as the first-difference brackets of the quotes alone also show, and a negatively rather than positively skewed S<sub>T</sub>.

**Does not establish:** that the model is validated by this comparison, any statement about the right tail, a probability at τ = {{PFTauE}} that is distinguishable from a {{PFBsbExcessVolE}}-vol-point change of the volatility (the quote bracket there clears Black-Scholes by only {{PFXBsbBrMarginE}} percentage points), a confidence interval for the probability (the quote brackets are not one), the ratio at τ = {{PFTauA}} (excluded, not quoted), or a probability free of extrapolation at τ = {{PFXBsbFootTau}}, where {{PFXBsbAlpha}} F<sub>T</sub> = {{PFBsbKstarB}} lies {{PFBsbGapB}} points below the lowest quoted strike K = {{PFBsbLowB}}, inside the {{PFBsbMargin}}-point support margin.

**Further limits, deviations and notes.**

- Benchmark volatility: the Black-Scholes density uses the market at-the-money-forward implied volatility (two-point interpolation in log-moneyness), not the network's, which is {{PFBsbSigmaGapMin}}-{{PFBsbSigmaGapMax}} vol points higher. With the network's own volatility at τ = {{PFTauE}} the Black-Scholes probability is {{PFBsbQbsNnE}}% and the excess {{PFBsbDiffPpNnE}} percentage points, against {{PFBsbDiffPpE}} with the market volatility. The sensitivity of the benchmark at every maturity is in the first supporting table below.
- Quote brackets. Rule: Q<sub>j</sub> = 1 + e<sup>rτ</sup>(P<sub>j+1</sub> − P<sub>j</sub>)/(K<sub>j+1</sub> − K<sub>j</sub>) at the strike midpoints; with K* = {{PFXBsbAlpha}} F<sub>T</sub> between two adjacent midpoints m<sub>a</sub> ≤ K* ≤ m<sub>b</sub> the bracket is [Q(m<sub>a</sub>), Q(m<sub>b</sub>)] (the smaller value is its lower end), which assumes a monotone distribution function between the midpoints; with K* below the first midpoint the quotes give only the upper bound Q(m<sub>first</sub>). Rounding the prices (ε = {{PFDaxEpsRound}}) moves one Q by at most {{PFBsbBrRoundMax}} (a probability), far below every margin below. The brackets use the quotes only, but they are first differences over one or two strike intervals, not confidence intervals.
- What the brackets show (third supporting table below). The quotes alone put Q above Black-Scholes at τ = {{PFTauC}}, {{PFTauD}} and {{PFTauE}} (outcome used: true), by {{PFXBsbBrMarginC}}, {{PFXBsbBrMarginD}} and {{PFXBsbBrMarginE}} percentage points (the lower end of the bracket minus the Black-Scholes value); at τ = {{PFTauE}} the margin is only {{PFXBsbBrMarginE}}, in line with the {{PFBsbExcessVolE}}-vol-point equivalent, so the caption's "the brackets alone show it" refers to the intermediate maturities, where the margins are {{PFXBsbBrMarginC}} and {{PFXBsbBrMarginD}}. The NN lies outside its bracket at τ = {{PFTauC}} ({{PFXBsbNnOutC}} percentage points above it) and at τ = {{PFTauD}} ({{PFXBsbNnOutD}} below its lower end) and inside it at τ = {{PFTauE}}; the largest of these distances is the caption's "within {{PFBsbNnOutMaxPp}} percentage points" (rounded up). At τ = {{PFTauA}} (excluded) the NN value ({{PFXBsbNnPctFineA}}%) lies {{PFXBsbNnOutA}} percentage points below its bracket ({{PFXBsbBrLoFineA}}-{{PFXBsbBrHiFineA}}%), consistent with the exclusion. At τ = {{PFXBsbFootTau}} the quotes give only Q ≤ {{PFBsbBrUbB}}% (rounded up): the NN and Black-Scholes values both lie below that bound, so the quotes neither confirm nor refute the excess there.
- Degenerate bracket at τ = {{PFTauC}}: both neighbouring first differences give {{PFXBsbBrPointC}}% because the three prices around K* are collinear to the reporting step, so the bracket collapses to a point (consistent with interpolated or settlement prices, section 4); a zero width signals piecewise-linear prices, not precision, and the NN, a smooth fit to many prices, need not pass through that point ({{PFXBsbNnOutC}} percentage points above it). The same collinearity is the failure mechanism of the raw second differences of Figure {{PFnumDax}}.
- Vol-point equivalents of the excess: {{PFBsbExcessVolB}} (an extrapolation: {{PFXBsbAlpha}} F<sub>T</sub> lies below the lowest quoted strike), {{PFBsbExcessVolC}}, {{PFBsbExcessVolD}} and {{PFBsbExcessVolE}} vol points at τ = {{PFTauB}}, {{PFTauC}}, {{PFTauD}} and {{PFTauE}}. Where the threshold lies inside the quotes (τ ≥ {{PFTauC}}) the excess is clearest at the intermediate maturities, {{PFBsbExcessVolC}} and {{PFBsbExcessVolD}} against {{PFBsbExcessVolE}} vol points at τ = {{PFTauE}}; the caption states the last equivalent and reports τ = {{PFTauB}} as an extrapolation, so the remark is not selective. The Black-Scholes probability moves by {{PFBsbDQdSigmaC}} and {{PFBsbDQdSigmaD}} percentage points per vol point of benchmark volatility at τ = {{PFTauC}} and {{PFTauD}}.
- Far-tail negativity: the network's implied distribution function is slightly negative in the far left tail, by at most {{PFBsbArbBound}} (Figure {{PFnumIvs}}), which bounds its possible effect on the digital probabilities; that bound is about 1/{{PFXBsbArbOverDiff}} of the smallest accepted difference between NN and Black-Scholes probability ({{PFBsbMinDiffAcc}}, that is {{PFBsbDiffPpE}} percentage points at τ = {{PFTauE}}).
- τ = {{PFXBsbFootTau}} is an extrapolation: the first differences of the quotes give Q = {{PFBsbQquoteLowB}}% at K = {{PFBsbKlowMidB}} (the lowest strike midpoint) against the network's {{PFBsbQnnLowB}}%, so the 5% level lies below the quoted range. Since a distribution function is non-decreasing, the quotes bound the extrapolated probability from above, to the accuracy of the one-interval first difference: Q(S<sub>T</sub> < {{PFBsbKstarB}}) ≤ Q<sub>quotes</sub>({{PFBsbKlowMidB}}) = {{PFBsbQquoteLowB}}%; the NN's {{PFXBsbQrecB}}% lies between the Black-Scholes {{PFXBsbQbsB}}% and that bound. The 5% quantile of the NN density (unclipped) is at K = {{PFBsbQfiveB}}, {{PFXBsbQfiveBelowB}} points below the lowest quoted strike; in the clipped density of Figure {{PFnumReal}} the 5% quantile minus the lowest quote is {{PFRealisedQuantileLowMinusLowestQuoteTwo}} points. Both are inside the {{PFBsbMargin}}-point margin.
- Skewness range: the NN density's (unclipped) 5/50/95% quantile skewness runs from {{PFXBsbQskewRecMax}} to {{PFXBsbQskewRecMin}} over the accepted maturities ({{PFXBsbQskewRecMaxFine}} to {{PFXBsbQskewRecMinFine}} before rounding to three decimals); Figure {{PFnumReal}} quotes the clipped, renormalised version ({{PFRealisedQskewImpliedHiTab}} to {{PFRealisedQskewImpliedLoTab}}), which rounds to the same two decimals. The most negative value ({{PFXBsbQskewRecMinFine}}, τ = {{PFTauB}}) belongs to the maturity whose 5% quantile lies below its lowest quote, so that value depends slightly on extrapolation.
- At τ = {{PFTauC}} the NN skewness ({{PFXBsbQskewRecC}}) is more negative than the quote-based value ({{PFBsbQskewQuoteC}}), though it lies inside the quote-based resolution interval [{{PFBsbQskewQuoteRangeLoC}}, {{PFBsbQskewQuoteRangeHiC}}]. This is consistent with the upside shortfall thinning the right tail of the NN density (a smaller 95% quantile makes the skewness more negative); it is a note, not a claim.
- The 95% quantile lies at x = {{PFBsbXqnfC}}, {{PFBsbXqnfD}} and {{PFBsbXqnfE}} at τ = {{PFTauC}}, {{PFTauD}} and {{PFTauE}}, inside the upside wing (x > 0.15) where the mean NN-minus-market error is {{PFIvsUpMeanC}}, {{PFIvsUpMeanD}} and {{PFIvsUpMeanE}} vol points (Figure {{PFnumIvs}}), so the quantile skewness is not free of the upside misfit. The quotes' own first differences are a model-free cross-check (rule: Q<sub>j</sub> = 1 + e<sup>rT</sup>(P<sub>j+1</sub> − P<sub>j</sub>)/(K<sub>j+1</sub> − K<sub>j</sub>) at the strike midpoints; a quantile is the first crossing of its level, with the two bracketing midpoints as its resolution interval; the skewness is defined where the 5% and 95% levels are both bracketed). The caption's sign statement (first differences of the quotes confirm the negative sign at every accepted maturity, as upper bounds at τ = {{PFXBsbFootTau}} and {{PFTauE}}) rests on the point and the upper end of every interval being negative at the defined maturities τ = {{PFTauC}} and {{PFTauD}} and on negative upper bounds at τ = {{PFTauB}} and {{PFTauE}} (second supporting table below).
- Why the quote-based values are upper bounds where the 5% level is not bracketed (τ = {{PFTauB}} and {{PFTauE}}): the skewness S = (q<sub>95</sub> + q<sub>05</sub> − 2 q<sub>50</sub>)/(q<sub>95</sub> − q<sub>05</sub>) is non-decreasing in q<sub>05</sub> and in q<sub>95</sub> and non-increasing in q<sub>50</sub>. The true 5% quantile lies below the lowest strike midpoint, so clamping q<sub>05</sub> there gives a skewness at least as large as the true one ({{PFBsbQskewQuoteUbB}} at τ = {{PFTauB}}, {{PFBsbQskewQuoteUbE}} at τ = {{PFTauE}}). The 50% and 95% quantiles are known only to within their resolution intervals (the two bracketing midpoints), so putting q<sub>50</sub> at the lower and q<sub>95</sub> at the upper end of its interval gives a bound that holds for any values inside the intervals ({{PFBsbQskewQuoteHiUbB}} at τ = {{PFTauB}}, {{PFBsbQskewQuoteHiUbE}} at τ = {{PFTauE}}); the caption relies on these weaker bounds, and both are negative.
- Hatching of panel (a): the quoted strikes from x ≈ {{PFBsbXdotC}} (K = {{PFIvsShortKC}}), the start of the Figure {{PFnumIvs}} upside shortfall, are hatched, because from there on every quoted strike has an NN call price at least {{PFIvsShortRelMinC}}% below the market; the NN line stays solid. In R2 this wing was dotted, which a cold reader took for "not quoted"; dotting now means only "outside the quoted or trained strike range" (section 5). The {{PFBsbTolFit}}-vol-point criterion alone would mark only from x ≈ {{PFBsbXmisfitC}} (K = {{PFBsbKmisfitC}}).
- Exclusion of τ = {{PFTauA}}: the nearest quote is K = {{PFBsbNearA}}, with implied-volatility error {{PFXBsbIvErrA}} vol points, vega {{PFBsbVegaA}} index points per vol point and price error {{PFXBsbPxErrA}} index points. The exclusion is the {{PFBsbTolFit}}-vol-point IV-error criterion; the price miss is genuine, thousands of times the {{PFDaxEpsCons}} reporting step. The {{PFBsbTolFit}}-vol-point tolerance and the {{PFBsbMargin}}-point margin are constants of code that was never committed (section 4).
- Derivative step: the digital price is a central difference of the cached float32 NN call surface; the primary value uses the step h = {{PFXBsbFdPrimary}}. The three steps h = 5, 10, 20 agree to within the {{PFXBsbFdTolBrief}} asked for at four maturities and to {{PFBsbFdSpreadMax}} at τ = {{PFTauD}}. The largest gap is between the two smallest steps (h = 5 against 10, {{PFXBsbFdGapFiveTen}}), that is float32 round-off of the cached surface (evaluation noise {{PFXBsbCnnNoiseMin}}-{{PFXBsbCnnNoiseMax}} index points; the h = 5 difference alone carries noise of up to {{PFXBsbFdNoiseFiveMax}}), not truncation; h = 10 and h = 20 agree to {{PFXBsbFdGapTenTwenty}}.
- The legacy normalised value of the earlier analysis (integral of the raw density from K = {{PFKGridLo}} divided by the total mass) is not used: it omits the mass below K = {{PFKGridLo}} and so lies below the primary value by up to {{PFBsbGapNormMax}}. The quantile skewness uses the mass-normalised CDF of the raw density, as before.

**Supporting tables.** Sensitivity of the Black-Scholes benchmark to its volatility (the excess of the NN over the Black-Scholes probability, in percentage points and as a change of the at-the-money volatility):

{{table:bsbsens}}

Quote-based 5/50/95% quantile skewness (first differences of the quotes) against the network's:

{{table:bsbskew}}

Model-free brackets of Q(S<sub>T</sub> < {{PFXBsbAlpha}} F<sub>T</sub>) from first differences of the quotes, against the NN and Black-Scholes values (percent, nearest rounding; the caption and the macros `PFBsbBr*` use one-decimal bounds rounded outwards):

{{table:bracket}}

**Left out of the caption for length (70-225 words).** The definition g(x) = f(K)K of the plotted density; the higher peak and the mode above the forward (visible in panel (a)); the tolerance-robust interval [{{PFBsbTolRobustLo}}, {{PFBsbTolRobustHi}}) of the exclusion; the vol-point equivalents at τ = {{PFTauB}}, {{PFTauC}} and {{PFTauD}} ({{PFBsbExcessVolB}}, {{PFBsbExcessVolC}}, {{PFBsbExcessVolD}}); the network-against-market volatility gap ({{PFBsbSigmaGapMin}}-{{PFBsbSigmaGapMax}} vol points); the bracket ends at every maturity, the margins and the caveats of the brackets (monotone distribution function, collapse to a point at τ = {{PFTauC}}; third table above); the quote-based skewness values and resolution intervals (second table above); and the bound on the far-tail negativity.

### Figure {{PFnumReal}}: realised DAX against the implied densities (shape comparison)

{{files:Real}}

**Caption (final).**

> {{caption:Real}}

**Claim supported.** The realised distribution of the DAX over {{PFRealisedN}} daily closes and the five option-implied NN densities of {{PFQuoteDate}} are both negatively asymmetric (5/50/95% quantile skewness {{PFRealisedQskew}} realised against {{PFRealisedQskewImpliedLo}} to {{PFRealisedQskewImpliedHi}} implied, the latter clipped and renormalised), and the sign is all they share.

**Limitation.** One strongly autocorrelated path under the physical measure (lag-1 {{PFRealisedLagOneAutocorr}}; AR(1) effective sample size {{PFRealisedNeff}}) is compared qualitatively, after standardisation, with single-maturity risk-neutral densities; the realised window runs {{PFRealisedMonthsPast}} months past the longest expiry, so its left tail lies after every implied horizon, and the standardisation hides the realised {{PFRealisedFallPct}}% fall.

{{table:real}}

At τ = {{PFTauA}} the moment skewness changes sign with the clipping: +{{PFRealisedMomRawA}} on the raw density, {{PFRealisedMomFullA}} on the clipped one (full support).

**Proposed manuscript sentences.**

1. Figure {{PFnumReal}} sets the realised distribution of the DAX, a kernel density estimate of the {{PFRealisedN}} daily closes from {{PFXRealisedStart}} to {{PFXRealisedEnd}} (discounted at {{PFRealisedRatePct}}% and standardised: the occupation distribution of a single path under the physical measure), beside the five risk-neutral terminal NN densities of {{PFQuoteDate}}, each standardised by its own mean and standard deviation and clipped at zero and renormalised.
2. Both are negatively asymmetric: the 5/50/95% quantile skewness is {{PFRealisedQskew}} for the realised path and {{PFRealisedQskewImpliedLo}} to {{PFRealisedQskewImpliedHi}} for the implied densities; but the realised window runs {{PFRealisedMonthsPast}} months past the longest expiry ({{PFXRealisedExpiry}}), every close more than one standard deviation below the mean falls after it, and the {{PFRealisedAlignedN}} closes up to that expiry give {{PFRealisedAlignedQskew}}.
3. We use the comparison only as a shape comparison, not as a forecast or goodness-of-fit test: the standardisation removes location and scale and with them the realised {{PFRealisedFallPct}}% fall, and successive closes are so strongly autocorrelated (lag-1 {{PFRealisedLagOneAutocorr}}) that the path is effectively a single observation.

**Establishes:** that the realised and the option-implied distributions share the sign of their asymmetry, as a shape comparison only.

**Does not establish:** a forecast, a goodness of fit, or any statistical comparison (one path, lag-1 autocorrelation {{PFRealisedLagOneAutocorr}}, different measures P and Q, standardised variables), that the implied densities anticipated the 2002 fall (they did not, as far as this figure can show: every realised close more than one standard deviation below the mean falls after the longest expiry), or that the moment skewness is robust (it depends on the extrapolated lower tail at every maturity).

**Further limits and notes.**

- Role of the figure (the caption's lead question): do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? A shape comparison only, not a forecast or goodness-of-fit test. "Implied" always means the NN densities e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² of the five maturities, clipped at zero and renormalised.
- τ = {{PFTauA}} is shown although Figure {{PFnumBsb}} excludes it (it fails the {{PFBsbTolFit}}-vol-point fit criterion there); the caption says so ("shown for completeness"). The five standardised NN densities nearly coincide: over the plotted window the largest pairwise gap between two of them is at most {{calc:real_coincide_pct_ub}}% of their common peak, whereas the closest of them to N(0,1) is at least {{calc:real_gauss_pct_lb}}% of that peak away (computed from `data/realised.npz`; `tests/test_numbers_captions.py` pins both).
- Horizon: the realised window ({{PFXRealisedStart}} to {{PFXRealisedEnd}}, {{PFRealisedWindowYears}} years) runs {{PFRealisedMonthsPast}} months past the longest expiry, τ = {{PFTauE}} ({{PFXRealisedExpiry}}, a Friday). The {{PFRealisedAlignedN}} closes up to that expiry give a 5/50/95% quantile skewness of {{PFRealisedAlignedQskew}} ({{PFRealisedAlignedQskewRFour}} at the model's {{PFRealisedModelRatePct}}% rate; computed with trading-day discounting, like the committed procedure) but a quartile skewness of only {{PFRealisedAlignedQuartile}} ({{PFXRealisedQuartileFull}} over the full window): over the option horizon the realised asymmetry is a tail effect, not a body effect. The same window has lag-1 autocorrelation {{PFRealisedAlignedLagOne}} and AR(1) effective sample size {{PFRealisedAlignedNEff}}; the fall in that window is {{PFRealisedAlignedFallPct}}% peak to trough and {{PFRealisedAlignedEndFallPct}}% start to end. All {{PFRealisedZlowN}} closes more than one standard deviation below the mean fall after the expiry, which {{PFRealisedNAfter}} closes follow. A horizon-aligned figure would be a one-line change of `extract/realised.py`; it is the user's decision (section 7).
- Discount rate: the realised series is discounted at {{PFRealisedRatePct}}% and the model uses {{PFRealisedModelRatePct}}%; at {{PFRealisedModelRatePct}}% the full-window quantile skewness is {{PFXRealisedQskewRFourTab}} (against {{PFRealisedQskewTab}}).
- τ = {{PFTauA}}: the negative sign of the implied curve ({{PFRealisedQskewImpliedOne}}, clipped) is not confirmed by the quotes: their first differences give {{PFBsbQskewQuoteA}} with a resolution interval [{{PFBsbQskewQuoteRangeLoA}}, {{PFBsbQskewQuoteRangeHiA}}] that spans zero, and Figure {{PFnumBsb}} excludes that maturity.
- τ = {{PFTauB}}: its 5% quantile lies below its lowest quote (5% quantile minus lowest quote: {{PFRealisedQuantileLowMinusLowestQuoteTwo}} points, inside the {{PFBsbMargin}}-point margin), so its quantile skewness depends slightly on extrapolation. Its value ({{PFRealisedQskewImpliedTwo}}) is the most negative of the five. Figure {{PFnumBsb}} gives {{PFXBsbQfiveBelowB}} points for the unclipped density; this figure's density is clipped and renormalised.
- The longest maturity (τ = {{PFTauE}}) has three different moment skewnesses, one per integration domain: {{PFRealisedMomentSkewImpliedFive}} on the full support (K = {{PFXRealisedKGridLo}}-{{PFXRealisedKGridHi}}), {{PFRealisedTruncTrainedFive}} truncated to the trained box ({{PFKTrainLo}} ≤ K ≤ {{PFKTrainHi}}), and {{PFRealisedTruncQuotedFive}} truncated to its own quoted range ({{PFXRealisedKLoFive}}-{{PFXRealisedKHiFive}}). The −0.04 of the earlier notes is the trained-box value. At every maturity the clipped full-support and own-range values differ by at least {{PFXRealisedMomGapMin}}, so the dependence on the extrapolated tail is not a feature of the longest maturity alone; the raw (unclipped) column of the table is not uniformly negative: at τ = {{PFTauA}} the moment skewness flips sign with the clipping, +{{PFRealisedMomRawA}} on the raw density against {{PFRealisedMomFullA}} on the clipped one (full support).
- "Implied" is the plotted density: clipped at zero and renormalised. The clipped mass is at most {{PFRealisedClipMassMax}} and changes the quantile skewness by at most {{PFXRealisedClipEffectMax}}; the largest difference between the raw density's quantile skewness and the value of Figure {{PFnumBsb}} is {{PFRealisedFigFourGridDiffMax}} (grid effect only).
- The headline statistic is the 5/50/95% quantile skewness, the statistic of Figure {{PFnumBsb}}; the moment skewness is not used (realised: {{PFRealisedMomentSkewTab}} with the {{PFRealisedRatePct}}% discount rate applied, {{PFRealisedMomentSkewRFour}} at the model's {{PFRealisedModelRatePct}}%, {{PFRealisedMomentSkewUndisc}} undiscounted).
- Mixture and bandwidth: the natural risk-neutral counterpart of an occupation distribution is a time-mixture of terminal densities (section 7). The kernel density estimate uses Scott's bandwidth ({{PFRealisedKdeBandwidth}} in standardised units), which assumes i.i.d. data, while the AR(1) effective sample size is {{PFRealisedNeff}}.
- The dotted parts of the implied curves lie outside each maturity's quoted strike range, not outside the global trained box; they are not near-zero density (τ = {{PFTauE}} at its lowest quote: {{PFRealisedGAtLowestQuoteLongest}}).
- The realised points have lag-1 autocorrelation {{PFRealisedLagOneAutocorr}}, so no statistical comparison is implied.

**Left out of the caption for length (70-225 words).** The horizon-aligned quartile skewness ({{PFRealisedAlignedQuartile}}), the aligned falls ({{PFRealisedAlignedFallPct}}% and {{PFRealisedAlignedEndFallPct}}%) and the 4% discount-rate variants ({{PFXRealisedQskewRFourTab}} full window, {{PFRealisedAlignedQskewRFour}} aligned); the quartile skewness of the full window ({{PFXRealisedQuartileFull}}); the moment-skewness table for the other maturities and the trained-box value; the Scott bandwidth and the mixture caveat; the clipped-mass effect on the skewness; and the size of the largest pairwise gap between the five NN densities (at most {{calc:real_coincide_pct_ub}}% of the peak).

### Figure {{PFnumSynth}}: synthetic benchmark with a known density

{{files:Synth}}

**Caption (final).**

> {{caption:Synth}}

**Claim supported.** With a known density, the NN density's median relative L¹ error stays at {{PFXSynthNNMedLo}}-{{PFXSynthNNMedHi}}% (worst case {{PFXSynthNNMaxHigh}}%) at every noise level from none to {{PFSynthNoiseHigh}} vol pt, whereas the raw second difference degrades from {{PFSynthFDMedZero}}% on exact prices to {{PFSynthFDMedHigh}}% at {{PFSynthNoiseHigh}} vol pt.

**Limitation.** The NN calibration acts as a robust regulariser and is not an intrinsically better differentiation method (the raw second difference is more accurate on exact data), its density is not guaranteed non-negative (up to {{PFXSynthNNNegFracMax}}% of the dense points at τ = {{PFSynthNNNegTau}}), and the noise here is i.i.d. whereas the DAX prices fail through piecewise-linear structure (Figure {{PFnumDax}}).

{{table:synth}}

**Proposed manuscript sentences.**

1. Figure {{PFnumSynth}} repeats the density extraction where the density is known: the local volatility of eq. 4.1 on the DAX 7 August strike ladder, with prices from a Dupire PDE solve (within {{PFXSynthPriceDevUb}} index points of the fine-grid truth) perturbed by independent Gaussian implied-volatility noise, unrounded, of {{PFSynthNoiseLow}}, {{PFSynthNoiseMid}} and {{PFSynthNoiseHigh}} vol pt ({{PFSynthNMaturities}} maturities × {{PFSynthNSeeds}} seeds per level).
2. On exact data the raw second difference is the more accurate estimator (median relative L¹ error {{PFSynthFDMedZero}}% against {{PFXSynthNNMedZero}}% for the NN density, the former being the truncation error of the stencil), but its error rises to {{PFSynthFDMedLow}}%, {{PFSynthFDMedMid}}% and {{PFSynthFDMedHigh}}% with noise, with {{PFSynthFDNegLow}}, {{PFSynthFDNegMid}} and {{PFSynthFDNegHigh}} of {{PFSynthFDNegTotal}} values negative.
3. The NN density stays between {{PFXSynthNNMedLo}}% and {{PFXSynthNNMedHi}}% (median; worst case {{PFXSynthNNMaxHigh}}%), so the calibration acts as a robust regulariser of noisy prices and not as an intrinsically better differentiation method; its density is not guaranteed non-negative (up to {{PFXSynthNNNegFracMax}}% of the dense points at τ = {{PFSynthNNNegTau}}, negative mass up to {{PFSynthNNNegMassMax}}).

**Establishes:** that calibrating a smooth network to noisy prices recovers a known density to a few percent where raw differencing of the same prices fails.

**Does not establish:** that the NN is the more accurate differentiation method on clean data (it is not), that a typical finite-difference error at {{PFSynthNoisyNoise}} vol pt is as large as the {{PFSynthNoisyFD}}% of panel (b) (the median is {{PFSynthNoisyFDPoolMed}}%; panel (b) is the largest of the {{PFSynthNCases}} cases), that noise improves the NN (its median error is roughly flat at {{PFXSynthNNMedLo}}-{{PFXSynthNNMedHi}}% and the differences between levels are seed scatter), that the NN density is non-negative, or that the DAX failure mechanism is i.i.d. noise.

**Further limits and notes.**

- Noise model: Gaussian, additive in implied volatility, with a standard deviation equal to the stated level, unrounded, and {{PFSynthNSeeds}} seeds per level; the injected noise in price has a median RMS of {{PFSynthNoiseRMSLow}}, {{PFSynthNoiseRMSMid}} and {{PFSynthNoiseRMSHigh}} index points at the three levels.
- Panel (b) is one realisation (seed {{PFXSynthNoisySeed}}, fixed in advance): the largest finite-difference error of the {{PFSynthNCases}} cases at this noise level, with {{PFSynthNoisyOffscale}} off-scale values ({{PFSynthNoisyOffscaleUp}} above, {{PFSynthNoisyOffscaleDown}} below the axis); {{PFSynthNoisyFDNeg}} of its {{PFSynthNInterior}} second differences are negative. Its NN error is {{PFSynthNoisyNN}}%, against a median of {{PFXSynthNNMedMid}}% over the {{PFSynthNCases}} cases at this level: typical.
- The noise-free prices are PDE prices that differ from the fine-grid truth by up to {{PFXSynthPriceDevUb}} index points, about {{PFXSynthPriceDevOverEps}} times the DAX rounding bound ε = {{PFDaxEpsRound}}; the stencil's own truncation error on the PDE truth at τ = {{PFSynthTau}} is {{PFSynthFDFloor}}%, and the truth changes by {{PFSynthTruthRefine}} (relative L¹, largest over maturities) when the strike grid is coarsened.
- The NN density is negative only at τ = {{PFSynthNNNegTau}}: in the worst of the 40 runs {{PFXSynthNNNegFracMax}}% of the dense points, with a deepest dip of {{PFSynthNNNegDepthMax}}% of the exact peak and a negative mass of up to {{PFSynthNNNegMassMax}}.
- No scenario with piecewise-linear, rounded synthetic prices (the failure mechanism of the DAX prices) is run: it needs new training (section 7).

**Left out of the caption for length (70-225 words).** The injected-noise RMS in price units; the NN error at the other noise levels (the table gives it); the deepest dip of the NN density ({{PFSynthNNNegDepthMax}}% of the peak); and the comparison of the PDE-price error with the DAX rounding bound ({{PFXSynthPriceDevOverEps}}×).

### Figure {{PFnumExt}}: derivative extraction, automatic differentiation against finite differences

{{files:Ext}}

**Caption (final).**

> {{caption:Ext}}

**Claim supported.** For the trained network, central finite differences of the price converge to the automatic second derivative with fitted log-log slopes {{PFExtSlopeRound}} (h ≤ {{PFXExtRoundHHi}}) and {{PFExtSlopeTrunc}} (h ≥ {{PFXExtTruncHLo}}), consistent with float32 round-off ∝ h⁻² and truncation ∝ h², and the smallest mean difference on the step grid (the grid minimum), {{PFExtBestErr}} of the peak, at h = {{PFExtHStar}}, the at-the-money strike spacing of the quotes ({{PFExtAtmSpacing}}).

**Limitation.** It is an implementation check of the derivative extraction only: the two slopes rest on {{PFExtNRound}} and {{PFExtNTrunc}} points, and the check says nothing about the calibration or the density.

**Proposed manuscript sentences.**

1. Figure {{PFnumExt}} checks the extraction of ∂²C<sub>NN</sub>/∂K² from the trained network: for the same network, the mean over strikes of |FD<sub>h</sub> − AD|/max AD, between a central difference of step h and the nested automatic second derivative, is plotted against h for the {{PFExtNTau}} maturities (mean line, range band).
2. The difference falls as h⁻² for small steps and rises as h² for large steps (fitted slopes {{PFExtSlopeRound}} on {{PFExtNRound}} points and {{PFExtSlopeTrunc}} on {{PFExtNTrunc}} points), the signatures of float32 round-off and truncation error, with the smallest difference on the step grid, {{PFExtBestErr}}, at h = {{PFExtHStar}} (the grid minimum), the at-the-money strike spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation, so the spikes of Figure {{PFnumDax}}(b) come from the prices, not from finite differencing as such.
3. This validates the implementation of the extraction only; the reported densities use automatic differentiation, and the digital probability of Figure {{PFnumBsb}} uses a first difference of the network prices.

**Establishes:** that automatic differentiation and finite differences of the same network agree where both are accurate and fail in the expected, understood ways elsewhere, and that finite differencing the smooth network at the quote spacing is harmless.

**Does not establish:** that the calibration or the density is correct (the validation evidence is Figure {{PFnumSelf}} and Figure {{PFnumSynth}}), that the grid minimum at h = {{PFExtHStar}} is an optimum (it is the smallest value on the step grid, not a fitted minimum of the difference curve) or that h = {{PFExtHStar}} is numerically optimal for anything but this finite-difference cross-check, that finite differencing is harmless for the reported probabilities in general (Figure {{PFnumBsb}} uses one), or that the slopes are precise (fitted on only {{PFExtNRound}} points for h ≤ {{PFXExtRoundHHi}} and {{PFExtNTrunc}} points for h ≥ {{PFXExtTruncHLo}}).

**Further limits and notes.**

- Mean difference, in units of the density peak: {{PFExtMeanAtHMin}} at the smallest step (h = {{PFExtHMin}}) and {{PFExtMeanAtHMax}} at the largest (h = {{PFExtHMax}}); at h = {{PFExtHStar}} the largest single value over maturities and strikes is {{PFExtMaxAtStar}} and the per-maturity means span {{PFExtBandLoAtStar}}-{{PFExtBandHiAtStar}}.
- The comparison grid is K = {{PFExtKLo}}-{{PFExtKHi}}; the retained mass of the unclipped density on it is {{PFExtMassMin}}-{{PFExtMassMax}}.
- The grid minimum at h = {{PFExtHStar}} is the smallest value on the step grid, where float32 round-off and truncation error roughly balance for the smooth network; it is not a fitted optimum (the difference curve may dip lower between neighbouring grid steps). It is not a recommendation for differencing quotes, and it says nothing about the {{PFDaxEpsCons}} reporting precision of the prices, which limits the second differences of Figure {{PFnumDax}} separately.
- The grid minimum sits at h = {{PFExtHStar}}, which equals the at-the-money strike spacing of the quotes ({{PFExtAtmSpacing}} index points); this link to Figure {{PFnumDax}} is what lets the caption say that the spikes of Figure {{PFnumDax}}(b) come from the prices.

**Left out of the caption for length (70-225 words).** The per-maturity spread of the minimum ({{PFExtBandLoAtStar}}-{{PFExtBandHiAtStar}}) and its largest single value ({{PFExtMaxAtStar}}); the mean difference at the two ends of the step range; the comparison grid and its retained mass.

## 3. Regeneration

```
cd Synthetic_Data_Tensorflow_Advanced
python -m paper_figures.build_all             # renders the 7 figures from data/, numbers, booklet, gray proofs, this file
python -m paper_figures.build_all --check     # builds twice into temp copies and compares sha256 (pdf, png, data, booklet)
python -m paper_figures.build_all --extract   # also re-runs the stage-1 extractors (frozen models needed, see below)
python -m pytest -q paper_figures/tests
```

Models are needed **only** for `--extract`: the frozen DAX network `nbexpk7` through `FWD_MODELS` (folder that contains `nbexpk7/`), and the synthetic runs of Figure {{PFnumSynth}} through `FIG1_RUNS`, restored from the HPC folder `~/LocalVolatility-experiments/density_sweep_20260924/runs` (NTU HPC) and verified against the hashes in `provenance/model_integrity_fig1_hpc.json`. `build_all.py --extract` refuses, with the missing path, if either is absent or altered. Rendering, the numbers, the booklet and the proofs need only `data/`.

Environment (provenance/build_env.json):

{{table:env}}

Outputs: `out/pdf`, `out/png` (figures), `out/gray` (150 dpi grayscale proofs), `out/paper_numbers.tex` and `.json`, `out/forward_density_figures.pdf`, and this file.

## 4. Provenance

**Sources.** The figures use (i) the merge of the realised-skew branch (`pubfig_realised_*`) into this paper-figure branch, (ii) unmodified snapshots of the two uncommitted worktrees that hold the self-consistency inputs (Figure {{PFnumSelf}}) and the implied-volatility and Black-Scholes inputs (Figures {{PFnumIvs}} and {{PFnumBsb}}), copied under `provenance/snapshots` with sha256 hashes in `provenance/PROVENANCE.json` (copy, never move; working-tree bytes authoritative; staged and unstaged patches saved), and (iii) the pinned caches of this branch.

{{table:sources}}

**Deviations from the plan** (`provenance/PROVENANCE_ADDENDUM.json`):

{{table:deviations}}

**Deviations and disclosures (R2).**

- **Figure {{PFnumSelf}}(a) now plots the {{PFSelfRuns}}-run mean with two bands:** the light band is ±2 s.d., the sampling variability of a single run (the empirical sampling-variability band), and the dark band is ±2 s.e., the sampling error of the mean. Earlier drafts plotted the seed-42 production run, whose largest gap from the NN density is {{PFXSelfMaxGapProdPct}}% of the peak at τ = {{PFSelfTauRep}}; the {{PFSelfRuns}}-run mean's is at most {{PFXSelfMaxGapMeanPct}}%, the value the caption quotes.
- **Benchmark volatility.** The Black-Scholes benchmark of Figure {{PFnumBsb}} uses the market at-the-money-forward implied volatility (two-point interpolation in log-moneyness), not the network's; the network's is {{PFBsbSigmaGapMin}}-{{PFBsbSigmaGapMax}} vol points higher.
- **Digital probability by finite difference.** The probability Q(S<sub>T</sub> < {{PFXBsbAlpha}} F<sub>T</sub>) of Figure {{PFnumBsb}} is a central difference (step h = {{PFXBsbFdPrimary}} index points) of the cached float32 network prices, not automatic differentiation; the steps h = 5, 10, 20 agree to {{PFBsbFdSpreadMax}}.
- **Discount rate.** The realised series of Figure {{PFnumReal}} is discounted at {{PFRealisedRatePct}}%; the model uses {{PFRealisedModelRatePct}}%, and at {{PFRealisedModelRatePct}}% the full-window quantile skewness is {{PFXRealisedQskewRFourTab}} (against {{PFRealisedQskewTab}} at {{PFRealisedRatePct}}%).
- **Horizon.** The realised window runs {{PFRealisedMonthsPast}} months past the longest expiry; the {{PFRealisedAlignedN}} closes up to the expiry give {{PFRealisedAlignedQskew}}, and every close more than one standard deviation below the mean falls after it (see section 7).
- **Clipping.** Route A, the NN density, is clipped at zero and renormalised in Figures {{PFnumSelf}} and {{PFnumReal}}; Figures {{PFnumDax}}, {{PFnumIvs}} and {{PFnumBsb}} use the raw, unclipped density.
- **Figure {{PFnumBsb}}(b) connector.** The dotted connector between the excluded τ = {{PFTauA}} point and the τ = {{PFTauB}} point was removed.
- **Figure {{PFnumBsb}}(a) hatching and the quote-based cross-checks.** In R2 panel (a) was dotted beyond x ≈ {{PFBsbXdotC}}; since R3 that wing, the start of the Figure {{PFnumIvs}} upside shortfall, is hatched and the NN line is solid throughout, so that dotting means only "outside the quoted or trained strike range" (section 5). The caption adds the model-free brackets of the probability from first differences of the quotes (panel (b)) and the skewness from first differences of the quotes (defined at τ = {{PFTauA}}, {{PFTauC}} and {{PFTauD}}; only an upper bound at τ = {{PFTauB}} and {{PFTauE}}).
- **Notation.** τ labels maturities; T appears only in S<sub>T</sub>, F<sub>T</sub> and e<sup>rT</sup>, and "T = τ" is stated once, in the Figure {{PFnumBsb}} caption.
- **Static no-arbitrage.** The network violates static no-arbitrage in the far extrapolated left tail: its implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is slightly negative (down to {{PFIvsArbQminAll}}, at strikes below the quoted strikes). Because C − (S<sub>0</sub> − K e<sup>−rτ</sup>) = e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk, this puts {{PFIvsNUndefinedAll}} τ = {{PFTauA}} prices (K = {{PFXIvsUndefKLo}}-{{PFXIvsUndefKHi}}) below the lower bound S<sub>0</sub> − K e<sup>−rτ</sup>, by {{PFIvsGapMin}}-{{PFIvsGapMax}} index points; those prices have no implied volatility (Figure {{PFnumIvs}}).
- **The {{PFNCalls}} prices are reported prices, not quotes in the tick sense.** They are reported to {{PFDaxEpsCons}} index points (prices as small as 0.001 occur; 6 of the {{PFNCalls}} are 0.01 or less). Long runs are collinear to within that reporting step: {{PFDaxRunQuotes}} consecutive prices at the money at τ = {{PFTauC}} (K = {{PFDaxRunLo}}-{{PFDaxRunHi}}, whose increments alternate between 21.724 and 21.725), and shorter runs on the far upside at τ = {{PFTauA}}. This is consistent with interpolated or settlement prices. The rounding bound ε = {{PFDaxEpsRound}} therefore covers rounding only and is a lower bound on the price uncertainty.
- **Thresholds.** The {{PFBsbMargin}}-point support margin (line {{PFXBsbMarginLine}}) and the {{PFBsbTolFit}}-vol-point fit tolerance (line {{PFXBsbTolLine}}) are constants of the W2 analysis code `pub_ivbs_analysis.py`. That code was never committed (it is staged-added in the W2 worktree), and it already listed τ = {{PFTauA}} as an expected failure (`expected_failed_taus`), so "predefined" cannot be verified from git history. The user's footnote wording ("predefined") is retained verbatim; this is flagged for the user.
- **Revision R3, appearance (after the second cold reader).** Figure {{PFnumBsb}}(a): the upside-shortfall wing is hatched and the NN line is solid throughout. Figure {{PFnumBsb}}(b): a bracket shows the model-free quote bracket of the probability at every maturity (black, grey for the excluded τ = {{PFTauA}}; a bar with caps, a short tick where it collapses to a point, an arrow where only an upper bound exists). Figure {{PFnumSelf}}: the strip legend labels both bands. Figure {{PFnumIvs}}: the legend says "reconstructed" for the calls and for the difference to the NN. Figure {{PFnumDax}}: the legend names the NN density. Figure {{PFnumExt}}: the vertical line is the "grid minimum".
- **Naming (R3).** One name for e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K²: "NN density", in the captions, the legends and this file. "Recovered density" and "price-curvature density" are no longer used, except in the quoted old text of sections 6 and 8; "implied" in Figure {{PFnumReal}} refers to the NN densities.
- **Figure {{PFnumSelf}} model (R3).** The caption now defines the model: the local-volatility network η is trained jointly with the price network through the Dupire-equation residual (a soft loss).

**No retraining.** Nothing in the package trains, compiles or saves a model; the extractors load frozen weights and evaluate them.

{{table:noretrain}}

## 5. Role table and style deviations

{{table:roles}}

- **S1:** the N(0,1) reference is grey dash-dot, not dashed, so that it is not read as the Black-Scholes benchmark (grey dashed).
- **S2:** the local-volatility simulation is black dashed (the plan said dark grey), for grayscale separation from the blue NN line.
- **S3:** Figure {{PFnumSelf}} is 7.0 × 3.2 in (the manifest value), taller than the 2.6-2.7 in of Figures {{PFnumDax}}, {{PFnumBsb}} and {{PFnumSynth}}, because the difference strip below panel (a) needs the height.
- **Dotted** means one thing only: "outside the quoted or trained strike range" (the NN density in Figures {{PFnumDax}} and {{PFnumSelf}} outside the quoted or trained strikes, the implied curves of Figure {{PFnumReal}} outside each maturity's quoted strikes); the light shading marks the same region. Style note S4, which let dotted also mean the calibration-misfit wing of Figure {{PFnumBsb}}(a), is retired: that wing is hatched since R3, with the NN line solid. Maturities in Figure {{PFnumReal}} use the Blues ramp of `style.tau_colors`.
- **Hatching** has two meanings in two figures, with two different patterns (read from `render/ivsmile.py` and `render/bsbench.py`):

{{table:hatch}}

- **Naming convention:** the density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² is the "NN density" everywhere (captions, legends, this file); the digital probability is "NN" or "NN digital"; calls obtained by integrating the NN density back to prices are "reconstructed".

## 6. Old claims, captions and deck text that must be revised

Copied from the integration brief, organised by source file. **[open]** marks items the docs agent found that are not yet edited; **[fixed]** marks items it has corrected. Check the file before editing: the documentation files are being revised in parallel.

### Canonical deck (`presentation/journal_forward_density.tex` at main 9a679cb)

- Fig 2 caption: "prices are rounded to the nearest 0.01" → reported to {{PFDaxEpsCons}} (a reporting step, not a quotation grid). "the second difference is dominated by where the rounding happens to put a kink" → the kinks come from piecewise-linear quotes. "goes negative at 36 of 207 … a negative probability density" → none exceeds the precision bound.
- Figs 3-4 and the closing bullet "It survives the checks that matter: extraction correct to … with both theoretical error exponents recovered" → an implementation check only (now Figure {{PFnumExt}}); the validation evidence is Figure {{PFnumSelf}} plus Figure {{PFnumSynth}}.
- Fig 4: "licenses reading the minimum at h = 50 as numerically optimal rather than tuned" → only for the finite-difference cross-check.
- The Fig 6 self-consistency caveat ("2.5% wider; refining 8× closes only 35%") and any "KS ≤ 0.0047 across all five maturities" / within-noise wording → replaced by the multi-seed result (Figure {{PFnumSelf}}).
- L150 "active call quotes" → all {{PFNCalls}} calls were used (no Active filter).
- Fig 5 realised: skewness −0.75 (quantile-sample) conflicts with −0.77 (quadrature) → now the 5/50/95% quantile skewness; "same direction" → sign only.
- The appendix "51%" claim (a whole-grid out_of_2sd statistic) → drop.
- The old evolution figure (deck Fig 1) is no longer part of the paper set.

### W2 extended deck and `FORWARD_DENSITY_IV_BS.md` (snapshots in `provenance/`; never edit them)

- Fig 7 "upside systematically under-priced" → the τ = {{PFTauA}} upside error has the opposite sign.
- "a tiny price miss at near-zero vega" → genuine under-pricing, amplified in implied volatility by low vega.
- The Fig 8 caption overflows its slide.
- "Bowley" → 5/50/95% quantile skewness.
- Deck Fig 7/8 → paper Figure {{PFnumIvs}}/{{PFnumBsb}}.
- The ±{{PFBsbMargin}} support margin must be stated explicitly.

### `PUBFIG_REALISED.md`

- "quoted strike range" was the global trained box.
- The dotted parts are not near-zero density (τ = {{PFTauE}} at K = {{PFXRealisedKLoFive}}: g ≈ {{PFRealisedGAtLowestQuoteLongest}}).
- Docstrings say "RAW f / linear interpolation", but the plotted g is clipped and renormalised.
- "Figure X" → Figure {{PFnumReal}}.
- Moment against quantile skewness.
- The negative excursions span K = 137.5-1995 over all maturities.
- **[open]** `pubfig_realised_compute.py`: the module docstring still says the Q curve uses the "RAW (unclipped) density"; the new corrections header of `PUBFIG_REALISED.md` notes the error.

### `docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`

- "approximately 200 quotes" → {{PFNCalls}} call quotes.
- "rounded to the nearest 0.01" → quoted to {{PFDaxEpsCons}} index point.
- "6-25% negative" → {{PFDaxNegRaw}} of {{PFDaxInterior}} interior raw-FD estimates are slightly negative, but none exceeds the bound induced by the reporting precision of the prices.
- Old figure references → the final numbering.
- **[open]** The roadmap (about line 28) and Section 7 are still built around the old deck's three checks (extraction, self-consistency, realised); they do not cover Figures {{PFnumIvs}}, {{PFnumBsb}} or {{PFnumSynth}}.
- **[open]** Section 7.1, "Away from the money the residual sits at the roundoff floor…", describes the old deck Fig 3 residual strip, which is not in the final Figure {{PFnumExt}}.
- **[open]** Section 7.2: "Their disagreement is a direct, quantitative readout of how close f<sub>dup</sub> actually got to zero — which is precisely what the Kolmogorov–Smirnov distance between the two densities … is measuring" contradicts the Figure {{PFnumSelf}} caption ("KS is not a direct measure of the Dupire-equation residual": the KS distance also carries Euler time-discretisation error and Monte Carlo noise). Left unedited: the second half of that paragraph ("close agreement at every maturity, with a small residual at τ = {{PFTauA}} resolved above the Monte Carlo sampling reference") is dictated by the user, so the contradiction is listed here for the user's decision.
- **[open]** Section 7.3's hypothetical "left-skewed by a similar order of magnitude" conflicts with the final Figure {{PFnumReal}}: realised quantile skewness {{PFRealisedQskewTab}} against {{PFRealisedQskewImpliedHiTab}} to {{PFRealisedQskewImpliedLoTab}} implied, a factor of about {{PFRealisedQskewRatio}} (itself an artefact of the window, and not used in Figure {{PFnumReal}}).
- **[open]** "the deck it supports" (about line 114).

### `docs/DAX_ANALYSIS.md`

- "11-slide result"; table rows pointing to old figure files; "KS ≤ 0.0047".
- **[fixed]** Figure {{PFnumReal}} now reads "negatively asymmetric — the sign is the only thing shared"; Figure {{PFnumExt}} now reads "1.5e-4 of peak on average (2.2e-3 at worst) at h = 50; exponents −1.97/+1.90".

### `density_validation/README.md`

- Old numbering (synthetic = Figure 1, DAX = Figure 2, extraction = Figure 3), and "primary evidence, main text" for the synthetic figure → Appendix Figure {{PFnumSynth}}.
- **[open]** Relabelled to the final numbering but keeps its section order (A1, 1, A2).

### `pub_captions.py`

- `\FDoursSkewLo` = −0.75 against −0.77.

### Development scripts

- **[open]** `pub_evolution.py`, `pub_extraction.py`, `pub_quotes.py` and `pub_consistency.py` still carry "(deck numbering)" figure numbers in their docstrings.

### Earlier drafts of this figure set (captions, `FIGURES.md`, deck)

Each entry names where the claim appeared and its replacement.

- "τ = {{PFTauB}} is borderline" (earlier Figure {{PFnumSelf}} caption and `FIGURES.md`: "sits at the reference's upper edge") → per run it exceeds the reference: {{PFSelfAboveRefTwo}} of {{PFSelfRuns}} runs above the 95th percentile, run mean {{PFSelfKsMeanTwo}} against reference mean {{PFSelfRefMeanB}}.
- "the two curves differ by at most 0.8%" (earlier Figure {{PFnumSelf}} caption) → true for the 16-run mean (at most {{PFXSelfMaxGapMeanPct}}%), not for the plotted seed-42 curve ({{PFXSelfMaxGapProdPct}}%); fixed by plotting the mean.
- "beyond K = 8200, at tiny prices" (earlier Figure {{PFnumIvs}} caption and `FIGURES.md`) → the shortfall starts well below K = 8200: from K = {{PFIvsShortKC}} at τ = {{PFTauC}}, with NN prices {{PFIvsShortRelMinC}} to {{PFIvsShortRelMaxC}}% below the market.
- "matched ATM volatility" (earlier Figure {{PFnumBsb}} caption: "matched at-the-money-forward implied volatility") → it is the market at-the-money-forward implied volatility (two-point interpolation), not the network's.
- "wherever the smile is fitted" (earlier `FIGURES.md`, Figure {{PFnumBsb}} "Establishes") → τ = {{PFXBsbFootTau}} is an extrapolation and the 95% quantile lies in the misfit wing.
- "about 3.4 times smaller in magnitude" (earlier `FIGURES.md`, Figure {{PFnumReal}}) → an artefact of the window; deleted.
- "the longest-maturity moment skewness depends partly on the extrapolated lower tail" (earlier Figure {{PFnumReal}} caption) → it depends on it at every maturity (see the table of Figure {{PFnumReal}}).
- "the step h matters only for this cross-check" (earlier Figure {{PFnumExt}} caption) → Figure {{PFnumBsb}}'s digital probability also uses a finite difference (step h = {{PFXBsbFdPrimary}}).
- "quoted to 0.001" / "quotation step" (earlier captions, `FIGURES.md` and the derivation document) → the prices are reported to {{PFDaxEpsCons}}; the rounding bound is a lower bound on the uncertainty. The derivation-document replacement "quoted to 0.001 index point" was dictated by the user, so it is kept; the suggestion "reported to 0.001 index points" is listed for the user's decision.
- "Ground-truth accuracy: Figure {{PFnumSynth}}" (earlier Figure {{PFnumDax}} caption) → Figure {{PFnumSynth}} tests i.i.d. implied-volatility noise, not piecewise-linear prices.
- "NN density: nowhere negative inside the quoted strikes", with nothing about the extrapolated tail (earlier Figure {{PFnumDax}} caption) → the static-arbitrage disclosure of section 4 is now added.
- "the grey band, ±2 standard deviations across the runs" (earlier `FIGURES.md`, Figure {{PFnumSelf}} sentence 2) → two bands: the light band ±2 s.d. of a single run, the dark band ±2 s.e. of the {{PFSelfRuns}}-run mean.
- "lies inside the Monte Carlo sampling reference at τ = {{PFTauC}}, {{PFTauD}} and {{PFTauE}}, at its upper edge at τ = {{PFTauB}}" (earlier `FIGURES.md`, Figure {{PFnumSelf}} sentence 3) → per-run statements: {{PFSelfAboveRefOne}} of {{PFSelfRuns}} runs above the 95th percentile at τ = {{PFTauA}}, {{PFSelfAboveRefTwo}} at τ = {{PFTauB}}, and at τ ≥ {{PFTauC}} no difference clearly resolved in single runs.
- "median NN error 0.9-1.6%" (earlier Figure {{PFnumSynth}} caption and `FIGURES.md`, one decimal) → {{PFXSynthNNMedLo}}-{{PFXSynthNNMedHi}}%: one decimal understates the upper end of the range.
- "exact Dupire-PDE prices" (earlier Figure {{PFnumSynth}} caption) → PDE prices within {{PFXSynthPriceDevUb}} index points of the fine-grid truth, about {{PFXSynthPriceDevOverEps}} times the DAX rounding bound; the noise-free case is exact only to that level.
- "exceeds the predefined {{PFBsbTolFit}}-vol-point tolerance" (earlier Figure {{PFnumBsb}} caption and `FIGURES.md`) → "above the {{PFBsbTolFit}}-vol-point tolerance"; "predefined" stays only in the user's verbatim footnote and is flagged in section 4.

## 7. Limitations and out-of-scope follow-ups

Not done (no retraining and no model evaluation in this round):

- Seed or ensemble bands for the network: every figure uses one trained network.
- An SVI or spline price-surface baseline against the NN.
- The local-volatility surface σ<sub>loc</sub> itself, which these figures never show.
- An A1 scenario with piecewise-linear, rounded synthetic prices (the failure mechanism of the DAX prices); it needs new training, so it is out of scope.
- A DAX-like synthetic density.
- Moving Figure {{PFnumReal}} to the appendix, or choosing its window otherwise (the cold reader found its role unclear; the caption now leads with its question and states its limits): a user decision.
- A hollow marker for the extrapolated τ = {{PFXBsbFootTau}} point of Figure {{PFnumBsb}}(b): rejected by a user decision (the filled marker with the † footnote stays).
- A horizon-aligned Figure {{PFnumReal}}: closes up to the last expiry, n = {{PFRealisedAlignedN}}, quantile skewness {{PFRealisedAlignedQskew}}. This is a one-line change in `extract/realised.py` if the user prefers it; it is the user's decision.
- A resampling-based KS reference for Figure {{PFnumSelf}}: random 40,000-path subsets. The i.i.d. Kolmogorov reference for 40,000 paths (median {{PFXSelfIidMedian}}, 95th percentile {{PFXSelfIidQNinetyFive}}; `reference_iid` in `data/selfconsistency.json`) would put every run mean below its 95th percentile. The empirical leave-one-out reference is used because it reflects the antithetic sampling actually used.
- An extrapolation constraint that enforces static no-arbitrage in the network's far tails.
- The natural risk-neutral counterpart of an occupation distribution: a time-mixture of terminal densities.
- Scott's KDE bandwidth for the realised density assumes i.i.d. data, while the AR(1) effective sample size is {{PFRealisedNeff}} for {{PFRealisedN}} closes.

## 8. Referee findings: closure table (R2)

One row per finding of the hostile referee (1-25) and per main item of the two cold readers (R2 and R3). Where a resolution depended on a boolean of a figure agent, the outcome actually used is stated in the row. Numbers are macros, resolved from `data/*.json`; the retired wordings are quoted here on purpose.

### Hostile referee

| # | Severity | Finding | Resolution | Where |
|---|---|---|---|---|
| 1 | critical | F5 realised window runs past every implied horizon | Committed window kept: the brief forbids changing results. The caption says the window runs {{PFRealisedMonthsPast}} months past the longest expiry ({{PFXRealisedExpiry}}), that every close more than one s.d. below the mean falls after it (outcome used: true, all {{PFRealisedZlowAfterN}} of {{PFRealisedZlowN}}), and that closes up to the expiry give {{PFRealisedAlignedQskew}}. "About 3.4 times" is deleted. The horizon-aligned variant is a user decision (section 7). | F5 caption; FIGURES F5; section 4; section 7; `PFRealisedAligned*`, `PFRealisedMonthsPast`, `PFRealisedZlow*` |
| 2 | major | F2(a) plots seed 42 but the caption quotes the 16-run mean | Plots the {{PFSelfRuns}}-run mean, with two empirical sampling-variability bands: ±2 s.d. of single runs (light) and ±2 s.e. of the mean (dark). The caption states the largest difference (at most {{PFXSelfMaxGapMeanPct}}% of the peak) and the share of the window outside the dark band (over {{PFSelfFracOutsidePct}}%). | `render/selfconsistency.py`; F2 caption; `PFSelfBandSePct`, `PFXSelfBandSePct`, `PFSelfFracOutsidePct` |
| 3 | major | F2(b) inference mixes the mean with single-run reference values; "τ = 0.2 borderline" | Per-run statements: τ = {{PFTauA}} ({{PFSelfAboveRefOne}} of {{PFSelfRuns}} above the 95th percentile); τ = {{PFTauB}} ({{PFSelfAboveRefTwo}} of {{PFSelfRuns}}; run mean {{PFSelfKsMeanTwo}} against reference mean {{PFSelfRefMeanB}}); τ ≥ {{PFTauC}} not clearly resolved per run (outcome used: {{PFSelfAboveRefThree}}, {{PFSelfAboveRefFour}} and {{PFSelfAboveRefFive}} of {{PFSelfRuns}} runs above the 95th percentile, Welch t = {{PFSelfWelchC}}, {{PFSelfWelchD}}, {{PFSelfWelchE}}; {{PFSelfAboveMaxC}}, {{PFSelfAboveMaxD}} and {{PFSelfAboveMaxE}} runs above the reference maximum; no significance is claimed). Pooled differences are suggested ("suggests a small systematic difference"), not "resolved", at every τ, because the comparison with the 1/√{{PFSelfRuns}}-scaled reference ({{PFSelfPooledRatioMin}}-{{PFSelfPooledRatioMax}} times) is orientation-only. The clipping contribution is quantified (at most {{PFSelfClipShiftMax}}). "borderline" is forbidden. | F2 caption; FIGURES F2; `PFSelfRefMean*`, `PFSelfWelch*`, `PFSelfPooledRatio*`, `PFSelfClipShiftMax` |
| 4 | major | F2(b) reference undefined; verdict depends on its construction | The caption defines the reference: each run against the pool of the other {{PFXSelfOtherRuns}}, antithetic paths; boxes span median to 95th percentile, ticks mark means. FIGURES reports the runs above the reference maximum ({{PFSelfAboveMaxA}}/{{PFSelfAboveMaxB}}/{{PFSelfAboveMaxC}}/{{PFSelfAboveMaxD}}/{{PFSelfAboveMaxE}}) and the i.i.d. Kolmogorov-reference sensitivity (every run mean below {{PFXSelfIidQNinetyFive}}). A resampling reference is listed in section 7. | F2 caption; FIGURES F2; section 7; `PFSelfAboveMax*` |
| 5 | major | NN violates static no-arbitrage in the extrapolated tail; undisclosed | F1 caption: the implied distribution function dips below zero outside the quotes. F3 caption: the three prices violate static no-arbitrage; Q falls as low as {{PFIvsArbQminA}} below K ≈ {{PFIvsArbKhiA}}. FIGURES F3 gives the mechanism formula. Also disclosed in section 4. F4 states an effect bound ({{PFBsbArbBound}}, about 1/{{PFXBsbArbOverDiff}} of the smallest accepted difference). | F1, F3 captions; FIGURES F3; section 4; `PFIvsArb*`, `PFBsbArbBound` |
| 6 | major | Price data mis-described ("quoted to 0.001", "quotation step") | Captions now say "reporting step" and "rounding bound ... covers rounding only". Collinearity is disclosed (F1 caption, section 4): "collinear to rounding", largest deviation {{PFDaxRunDev}}, no exactly zero second difference. "quotation step" is forbidden. The derivation document keeps the user-dictated "quoted to 0.001 index point"; "reported to 0.001" is listed as a suggestion in section 6. | F1 caption; section 4; section 6 |
| 7 | major | F3 upside misfit understated | F3 caption covers three cases: τ = {{PFTauC}}, from K = {{PFIvsShortKC}} (x ≈ {{PFIvsShortXC}}), {{PFIvsShortRelMinC}}-{{PFIvsShortRelMaxC}}% below the market; τ = {{PFTauE}}, from K = {{PFIvsShortKE}}; τ = {{PFTauA}}, opposite sign on market prices of at most {{PFIvsFarUpPmaxA}}. | F3 caption; `PFIvsShort*`, `PFIvsFarUp*` |
| 8 | major | F4 quantile skewness not free of the misfit wing | Adds a quote-based first-difference skewness cross-check (outcome used: all three booleans true, for the defined maturities at τ ≥ {{PFTauC}}, with upper bounds at τ ≥ {{PFTauC}}, and with upper bounds at every accepted maturity, so the caption says the same negative sign at every accepted maturity, as upper bounds at τ = {{PFXBsbFootTau}} and {{PFTauE}}). FIGURES gives the logic of the upper bounds. FIGURES gives the x95 positions ({{PFBsbXqnfC}}/{{PFBsbXqnfD}}/{{PFBsbXqnfE}}) and the table of the quote-based skewness. Panel (a) marks the wing from x ≈ {{PFBsbXdotC}} (dotted in R2, hatched since R3). | F4 caption; FIGURES F4; `PFBsbQskewQuote*`, `PFBsbXqnf*`, `PFBsbXdotC` |
| 9 | major | τ = 0.200 point is pure extrapolation | Caption: "at τ = 0.2† it rests on extrapolation". The footnote stays verbatim and the filled marker is kept (user decision). FIGURES gives the quotes' first-difference Q at K = {{PFBsbKlowMidB}} ({{PFBsbQquoteLowB}}%) against the network ({{PFBsbQnnLowB}}%) and the 5% quantile K = {{PFBsbQfiveB}}. | F4 caption; FIGURES F4 |
| 10 | major | Black-Scholes uses the market ATM vol; τ = 0.871 claim | Caption says "market at-the-money-forward implied volatility" and gives the τ = {{PFTauE}} excess as a {{PFBsbExcessVolE}}-vol-point equivalent. FIGURES gives the vol-point equivalents at every accepted τ ({{PFBsbExcessVolB}}, {{PFBsbExcessVolC}}, {{PFBsbExcessVolD}}, {{PFBsbExcessVolE}}) and the network-vs-market ATM gap ({{PFBsbSigmaGapMin}}-{{PFBsbSigmaGapMax}}). | F4 caption; FIGURES F4; section 4; `PFBsbExcessVol*`, `PFBsbSigmaGap*` |
| 11 | major | F5 moment-skew sentence wrong scope; nonexistent "supporting table" | Caption: moment skewness (not used) depends on the extrapolated lower tail at every maturity (outcome used: true, the smallest full-minus-quoted gap is {{PFXRealisedMomGapMin}}, above the 0.1 threshold). FIGURES has the per-τ table (clipped full support, trained box, quoted range; raw), labelled "clipped". | F5 caption; FIGURES F5; `PFRealisedMom*` |
| 12 | major | F1 "Ground-truth accuracy: Figure A1" overreaches | Caption: "Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices". Section 7 lists the piecewise-linear A1 scenario (needs training; out of scope). | F1 caption; section 7 |
| 13 | minor | F1 pooled within-bound count hides maturity dependence | Caption gives per-τ counts ({{PFDaxWithinRep}} of {{PFDaxInteriorRep}} here; {{PFDaxWithinA}} of {{PFDaxInteriorA}} to {{PFDaxWithinE}} of {{PFDaxInteriorE}}). Wording changed to "unresolved sign". ε in index points. Choice of τ explained: widest range, lowest RMS misfit (outcome used: both booleans true). | F1 caption; `PFDaxWithin*`, `PFDaxInterior*` |
| 14 | minor | F4 digital is a finite difference; A2 says the step matters only for its cross-check | F4 caption says "(central difference)". The A2 caption notes the F4 digital. FIGURES uses h = {{PFXBsbFdPrimary}}, with h = 5-20 agreeing to {{PFBsbFdSpreadMax}}. | F4, A2 captions; FIGURES F4 |
| 15 | minor | BS skew range includes the excluded τ | Ranges now cover accepted τ only ({{PFBsbQskewRecAccMin}} to {{PFBsbQskewRecAccMax}}; {{PFBsbQskewBsAccMin}} to {{PFBsbQskewBsAccMax}}). | F4 caption; `PFBsbQskewBsAcc*`, `PFBsbQskewRecAcc*` |
| 16 | minor | F4 and F5 skew ranges differ | F4 is labelled "unclipped" and F5 "clipped"; FIGURES explains the difference ({{PFXBsbQskewRecMaxFine}} to {{PFXBsbQskewRecMinFine}} against {{PFRealisedQskewImpliedHiTab}} to {{PFRealisedQskewImpliedLoTab}}, the same two decimals). | F4, F5 captions; FIGURES |
| 17 | minor | F4(b) connector, y-axis units, mixed notation | Connector removed; y axis in %; τ for labels, T only in S<sub>T</sub>, F<sub>T</sub> and e<sup>rT</sup>, with "T = τ" stated once. | `render/bsbench.py`; F4 caption |
| 18 | minor | F5 discount rate, mixture design, KDE bandwidth | Caption: "discounted at {{PFRealisedRatePct}}%". FIGURES: at {{PFRealisedModelRatePct}}% the full-window quantile skewness is {{PFXRealisedQskewRFourTab}}. Mixture and Scott-bandwidth caveats go in section 7. | F5 caption; FIGURES F5; section 7 |
| 19 | minor | F3 panel letters, legend glyphs, "intrinsic" wording | Panel labels carry τ; legend split by row with distinct glyphs; "discounted intrinsic value" used in both legend and caption. | `render/ivsmile.py`; F3 caption |
| 20 | minor | A1 range rounding understates the upper bound | NN median range shown with 2 decimals ({{PFXSynthNNMedLo}}-{{PFXSynthNNMedHi}}%). | A1 caption; `caption_extras.py` (`PFXSynthNNMed*`) |
| 21 | minor | A1 description (noise model, price deviation, (b) NN typicality, NN negativity, seeds) | Caption covers PDE prices within {{PFXSynthPriceDevUb}} of the truth (rounded up: the largest gap is {{PFXSynthPriceDevFine}}, which exceeds the nearest-rounded {{PFSynthPriceDev}}, so "within" that value would be false), independent unrounded Gaussian implied-vol noise, (b) NN {{PFSynthNoisyNN}}% (median {{PFXSynthNNMedMid}}%), NN negativity at τ = {{PFSynthNNNegTau}} (up to {{PFXSynthNNNegFracMax}}% of points), and seed {{PFXSynthNoisySeed}}. | A1 caption; FIGURES A1 |
| 22 | minor | F2 wording (clipping, kernel, ladder) | Caption: "clipped at zero, renormalised"; "same Gaussian smoothing"; single runs. FIGURES gives the bandwidth ({{PFSelfBandwidth}}) and the ladder margin ({{PFSelfLadderMarginMinSd}} s.d.). | F2 caption; FIGURES F2 |
| 23 | minor | "predefined" unverifiable | Removed from the tolerance. Kept in the user's verbatim footnote and flagged (section 4, final report). Tolerance-robust interval [{{PFBsbTolRobustLo}}, {{PFBsbTolRobustHi}}) added to FIGURES. | F4 caption; section 4; `PFBsbTolRobust*` |
| 24 | minor | FIGURES.md internal inconsistencies | Fixed, in the figure sections of this file: (a) the Figure {{PFnumSelf}} "left out" list no longer names the reference definition, the antithetic paths and the single-run ladder, which the caption now carries; (b) the 5% quantile at τ = {{PFXBsbFootTau}} is given as {{PFXBsbQfiveBelowB}} points below the lowest quote (unclipped, Figure {{PFnumBsb}}) and {{PFRealisedQuantileLowMinusLowestQuoteTwo}} points (clipped, Figure {{PFnumReal}}), each labelled; (c) the Figure {{PFnumSelf}} sentences about one grey band and a mean KS "inside" the reference are replaced by two bands and per-run statements; (d) Figure {{PFnumBsb}} "wherever the smile is fitted" is replaced by "where the threshold lies inside the quoted strikes" and the market volatility; (e) the F4 and F5 skewness ranges are labelled unclipped and clipped; (f) "at most 0.8%" is replaced by the upper bound {{PFXSelfMaxGapMeanPct}}%; (g) "quoted prices", "quote-precision bound" and "ground truth" in Figure {{PFnumDax}} are replaced by "reported prices", "rounding bound" and "known truth"; (h) "beyond K = 8200, at tiny prices" in Figure {{PFnumIvs}} is replaced by the shortfall from K = {{PFIvsShortKC}}, where the market price is {{PFXIvsShortPmaxC}}; (i) the table the Figure {{PFnumReal}} caption called "supporting" is now the per-maturity table above it, and the caption no longer refers to it; (j) "inside the predefined 250-point support margin" no longer appears in the prose, only in the user's footnote; (k) the caption-budget sentence and the "left out" headings state the current word budget. | FIGURES sections 2 and 4 |
| 25 | minor | Sections 4 and 6 incomplete | Extended: section 4 gains the R2 disclosures; section 6 gains the "Earlier drafts" list and the open items of the docs agent; section 7 is new; section 8 is this table. | FIGURES sections 4, 6, 7, 8 |

### Cold reader

| Item | Resolution |
|---|---|
| F2 legend inside the shaded block; reference construction unclear; "residual"/"uncoupled" jargon; network not named | Legend moved; reference defined; "difference" and "single runs" used; "learned local-volatility model" named |
| F3 glyph collisions; hatch label; RMSE scope | Distinct glyphs; hatch label added; RMSE "pooled over all five maturities" |
| F4 tail misfit, connector, dagger, legend label, skew range, notation | Dotted tail (hatched since R3); connector removed; dagger moved; "Recovered (digital identity)" (now "NN (digital identity)"); τ ≥ {{PFXBsbFootTau}} ranges; notation |
| F5 framing | Leads with "A shape comparison only"; horizon disclosed; no "supporting table" |
| F1 framing | NN described as one smooth estimate consistent with the prices; ε units; h<sub>1</sub>, h<sub>2</sub> defined; A1 mechanism note |
| A1 (b) wording | "pre-specified realisation (seed {{PFXSynthNoisySeed}}), which happens to give the largest ..." |
| A2 | h* line (h = {{PFExtHStar}} = the at-the-money strike spacing, outcome used: true); link to Figure {{PFnumDax}}(b) |
| Booklet | Filename and scaling notes removed; retitled "Figures and captions in paper order" |

### Cold reader 2 (final booklet)

| Finding | Resolution |
|---|---|
| F4(a) dotting read as "not quoted" | The wing is hatched (patterns in section 5) and the NN line is solid throughout; dotted now means only "outside the quoted or trained strike range" (style note S4 retired). The legend reads "quoted strikes, NN ≥ {{PFIvsShortRelMinC}}% below market". |
| F2 read as "agrees within noise" | The caption states the conclusion: the difference (at most {{PFXSelfMaxGapMeanPct}}% of the peak) is resolved by the {{PFSelfRuns}}-run mean over {{PFSelfFracOutsidePct}}% of the plotted strikes, though within single-run variability (outcome used: it never leaves the ±2 s.d. band of a single run); the strip legend labels both bands. |
| No uncertainty shown in F4(b) | Model-free quote brackets of the probability from first differences of the quotes (outcome used: the brackets lie above Black-Scholes at τ = {{PFTauC}}, {{PFTauD}} and {{PFTauE}}, and the NN lies within {{PFBsbNnOutMaxPp}} percentage points of them); caveats in the F4 notes. |
| Five names for the density | One name, "NN density", in captions, legends and this file (section 5). |
| F2 model undefined | The caption defines it: the local-volatility network is trained with the price network through the Dupire equation; FIGURES F2 adds "jointly, a soft loss". |
| F1 cross-reference switches maturity | The F1 caption gives the τ = {{PFDaxTau}} range of the negative implied distribution function (K ≈ {{PFIvsArbKloC}}-{{PFIvsArbKhiC}}); the F3 caption states the violation for every maturity (outcome used: true at all five maturities). |
| A2 "h*" read as an optimum | The line is the "grid minimum", the smallest value on the step grid (h = {{PFExtHStar}}), in legend, caption and FIGURES. |
| F5 role unclear | The caption leads with its question and says "a shape comparison only"; "implied" means the NN densities. |
| τ = {{PFTauA}} shown in F5 although Figure {{PFnumBsb}} excludes it | The caption says it is excluded from Figure {{PFnumBsb}} and shown for completeness. |
| "Indicates" vague | "Suggests a small systematic difference" (caption, FIGURES F2, closure rows). |
| F3 legend and caption used different terms | "Reconstructed" in legend, caption and FIGURES. |

### Not done in R3: out of scope or a user decision

- Ensemble or seed bands for the network (section 7).
- An A1 scenario with piecewise-linear, rounded synthetic prices (section 7).
- The Figure {{PFnumReal}} window, or a move of Figure {{PFnumReal}} to the appendix (section 7).
- A hollow marker for the extrapolated τ = {{PFXBsbFootTau}} point of Figure {{PFnumBsb}}(b): rejected by a user decision (section 7).
