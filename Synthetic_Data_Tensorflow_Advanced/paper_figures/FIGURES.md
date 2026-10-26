# Figure manifest: forward-density figure set

Main Figures 1-5 and Appendix Figures A1-A2, DAX call quotes of 7 August 2001 (spot 5752.51, rate 0.04, 217 call quotes at the five maturities τ = 0.123, 0.200, 0.373, 0.603, 0.871; trained strike range 3600-10000).

> **Generated file.** `python -m paper_figures.make_figures_md` (step `figures_md` of `build_all.py`) writes this file from
> `FIGURES.template.md`, `captions.tex`, `out/paper_numbers.json` and `provenance/*.json`. Edit the template, not this file.
> Every number is the value of a macro of `out/paper_numbers.tex` (resolved from `data/*.json`); the captions are the final captions of
> `captions.tex` with the macros resolved. A booklet of all seven figures with these captions is `out/forward_density_figures.pdf`.

## 1. Manifest

| No. | Files (PDF / PNG / grayscale proof) | Placement | Size | Purpose |
| --- | --- | --- | --- | --- |
| Figure 1 | `out/pdf/F1_dax_rawfd.pdf`<br>`out/png/F1_dax_rawfd.png`<br>`out/gray/F1_dax_rawfd.png` | main | 7.0 x 2.7 in (double column) | Shows that second differences of the DAX call quotes are unresolved spikes while the NN density is smooth and non-negative inside the quoted strikes. |
| Figure 2 | `out/pdf/F2_selfconsistency.pdf`<br>`out/png/F2_selfconsistency.png`<br>`out/gray/F2_selfconsistency.png` | main | 7.0 x 3.2 in (double column) | Checks that the NN density (read from the learned price surface) agrees with the terminal law of the learned local-volatility model. |
| Figure 3 | `out/pdf/F3_ivsmile.pdf`<br>`out/png/F3_ivsmile.png`<br>`out/gray/F3_ivsmile.png` | main | 7.0 x 3.4 in (double column) | Shows that calls integrated from the NN density reproduce the NN surface, and where that surface departs from the market smile. |
| Figure 4 | `out/pdf/F4_bsbench.pdf`<br>`out/png/F4_bsbench.png`<br>`out/gray/F4_bsbench.png` | main | 7.0 x 2.6 in (double column) | Interprets the smile: NN density and downside probability (with model-free quote brackets) against a lognormal Black-Scholes benchmark. |
| Figure 5 | `out/pdf/F5_realised.pdf`<br>`out/png/F5_realised.png`<br>`out/gray/F5_realised.png` | main | 3.4 x 2.6 in (single column) | Qualitative comparison of the realised DAX distribution with the five implied densities (sign of the asymmetry only). |
| Figure A1 | `out/pdf/A1_synth_benchmark.pdf`<br>`out/png/A1_synth_benchmark.png`<br>`out/gray/A1_synth_benchmark.png` | appendix | 7.0 x 2.6 in (double column) | Controlled test with a known density: NN density against raw second differences under quote noise. |
| Figure A2 | `out/pdf/A2_extraction_check.pdf`<br>`out/png/A2_extraction_check.png`<br>`out/gray/A2_extraction_check.png` | appendix | 3.4 x 2.6 in (single column) | Implementation check of the derivative extraction: automatic differentiation against finite differences as a function of the step. |

Labels used by the captions and the deck: `fig:dax`, `fig:self`, `fig:ivs`, `fig:bsb`, `fig:real`, `fig:synth`, `fig:ext` (Figures 1, 2, 3, 4, 5, A1, A2).
Double-column figures are 7.0 in wide and single-column figures 3.4 in wide; the booklet scales the double-column ones to the 6.77 in text width of its A4 pages (0.97×) and shows the single-column ones at natural size.

**How the numbers are written.** `\PFxxx{}` macros are `\ensuremath{...}` (true minus sign, `a\times10^{b}`, `40{,}000`); a macro followed by a space needs `{}`; a percentage is `\PFxxx\%`. Macros whose value a caption or this file uses as a bound ("at most", "up to", "within", "down to", "at least", "over") are rounded so the bound stays literally true (`make_numbers.py` fails otherwise; `out/paper_numbers.json` records for every numeric macro whether the shown number is a true upper bound, `displayed_ge_value`, or lower bound, `displayed_le_value`, of the stored value); `PFX...` macros are caption-precision variants or numbers no per-figure registry carries (`caption_extras.py`).

**Caption budget.** Each caption has 70 to 225 words. Counted on the resolved text:

| figure | caption macro | whitespace tokens | words (tokens with a letter or digit) |
| --- | --- | --- | --- |
| Figure 1 | `\PFcapDax` | 210 | 200 |
| Figure 2 | `\PFcapSelf` | 225 | 216 |
| Figure 3 | `\PFcapIvs` | 218 | 204 |
| Figure 4 | `\PFcapBsb` | 225 | 198 |
| Figure 5 | `\PFcapReal` | 212 | 208 |
| Figure A1 | `\PFcapSynth` | 174 | 169 |
| Figure A2 | `\PFcapExt` | 151 | 146 |

## 2. The figures

### Figure 1: DAX prices, raw second differences against the NN density

- figure: `out/pdf/F1_dax_rawfd.pdf`, `out/png/F1_dax_rawfd.png` (600 dpi), `out/gray/F1_dax_rawfd.png` (150 dpi proof)
- data and metrics: `data/dax_rawfd.npz` (arrays), `data/dax_rawfd.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/dax_rawfd.py` (macros `PFDax...`; 70 macros of `out/paper_numbers.json` come from `data/dax_rawfd.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/dax_rawfd.py` (stage 1), `render/dax_rawfd.py` (stage 2), `tests/test_dax_rawfd.py`

**Caption (final).**

> DAX calls, 7 August 2001, τ = 0.373 (widest quoted strike range and lowest price misfit of the five maturities). (a) The 62 prices and the NN price surface. (b) NN density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² (automatic differentiation) against three-point second differences of the prices; faded markers lie within the rounding bound e<sup>rτ</sup>4ε/(h₁h₂) of zero (h₁, h₂: adjacent strike spacings; ε = 0.0005, half the 0.001 reporting step), which covers rounding only. Raw estimates are isolated spikes (largest 5.5× the NN peak; 2.7–6.9× across maturities) between values within the bound (30 of 60 here; 33 of 56 at τ = 0.123 to 6 of 31 at τ = 0.871). Over all maturities 36 of 207 are negative, none beyond the bound: their sign is unresolved, not a negative probability. The prices are piecewise linear (8 collinear to rounding, K = 5850–6200), so curvature collects at the kinks and the prices alone do not determine the density at this spacing. The NN density is one smooth estimate fitting them to 2.1 index points RMS. It is non-negative inside the quoted strikes (outside: dotted, shaded), but far below them (K ≈ 540–1990) its implied distribution function dips slightly below zero, a static-arbitrage violation (Figure 3). Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices.

**Claim supported.** On the 7 August 2001 DAX call prices, three-point second differences are isolated spikes (the largest 5.5× the peak of the NN density at τ = 0.373, the maturity with the widest quoted strike range and the lowest RMS misfit; 2.7-6.9× over the five maturities) between values within the rounding bound, whereas the NN density is one smooth estimate that is non-negative inside the quoted strikes.

**Limitation.** Nothing in this figure measures the accuracy of the NN density (the DAX has no known density, and Figure A1 tests i.i.d. noise, not piecewise-linear prices), its implied distribution function dips slightly below zero outside the quoted strikes (Figure 3), and the one-point sensitivity example holds at τ = 0.373 only.

| tau | quotes | width of the quoted strike range | interior strikes | raw second differences within the rounding bound (eps = 0.0005) | negative raw second differences | largest spike / NN peak | RMS price misfit of the NN (index points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 58 | 4600 | 56 | 33 | 9 (0 beyond the bound) | 5.2 | 3.2 |
| 0.200 | 31 | 2200 | 29 | 17 | 7 (0 beyond the bound) | 6.9 | 3.0 |
| 0.373 (plotted) | 62 | 6400 | 60 | 30 | 15 (0 beyond the bound) | 5.5 | 2.1 |
| 0.603 | 33 | 4400 | 31 | 11 | 2 (0 beyond the bound) | 2.7 | 2.2 |
| 0.871 | 33 | 5400 | 31 | 6 | 3 (0 beyond the bound) | 2.8 | 2.4 |
| all | 217 | - | 207 | 97 | 36 (0 beyond the bound) | - | - |

**Proposed manuscript sentences.**

1. Figure 1 contrasts two density estimates for the DAX call prices of 7 August 2001 at τ = 0.373: the NN density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K², obtained by automatic differentiation of the calibrated price surface, and the three-point second differences of the 62 reported prices on their non-uniform strike ladder.
2. The second differences are isolated spikes, the largest 5.5 times the NN peak at this maturity (2.7-6.9 across the five), separated by values within the rounding bound of zero (30 of 60 interior strikes at this maturity, from 33 of 56 at τ = 0.123 to 6 of 31 at τ = 0.871); 36 of the 207 interior strikes over all maturities are negative, but none exceeds the bound, so their sign is unresolved and they are not evidence of a negative probability.
3. The prices are piecewise linear over long stretches (8 consecutive prices collinear to rounding between K = 5850 and 6200 at this maturity), so the curvature collects at the kinks and the prices alone do not determine the density at this spacing; moving one at-the-money price by 1 index point shifts the raw estimate by 8.12×10⁻⁴, 1.41 times the NN peak at this maturity.
4. The NN density is one smooth estimate fitting these prices to 2.1 index points RMS and non-negative inside the quoted strikes; far below them (K ≈ 540-1990 at this maturity) its implied distribution function dips slightly below zero (Figure 3), and Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices.

**Establishes:** that raw second differences of these prices cannot serve as a density at this strike spacing, and that the NN density is a smooth alternative that is non-negative inside the quoted strikes.

**Does not establish:** that the NN density is accurate (there is no known truth here), that a negative raw second difference is a negative probability, that the NN density is non-negative outside the quoted strikes, or that the sensitivity ratio of 1.41 holds at other maturities (it is 0.46-1.02 there; never generalise it).

**Further limits and notes.**

- Choice of maturity: the plotted maturity, τ = 0.373, is the most favourable of the five (the widest quoted strike range and the lowest RMS misfit: 2.1 index points, against 3.2 at the worst maturity); the per-maturity counts in the caption (33 of 56 at τ = 0.123 to 6 of 31 at τ = 0.871) and the table cover the rest.
- The precision bound uses ε = 0.0005, half the 0.001 reporting step. With the full step (ε = 0.001) 98 values are within the bound and 0 negative values lie beyond it. The prices are reported to 0.001 index points and long runs are collinear to within that step (section 4), so ε covers rounding only and is a lower bound on the price uncertainty.
- The longest collinear run at this maturity (8 prices, K = 5850-6200) has no second difference that is exactly zero: its largest deviation from the straight line is 0.0003 index points, below ε.
- Outside the quoted strike range the NN density does take small negative values: 9-13% of the extrapolated grid points, the most negative −1.97×10⁻⁶; its implied distribution function is slightly negative there (section 4, Figure 3). Inside the quoted ranges and inside the trained box it has 0 negative grid points (all maturities).
- Static no-arbitrage at this maturity: the NN's implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is below −10<sup>−5</sup> over K = 540-1990 at τ = 0.373, all of it far below the lowest quoted strike (3600); Figure 3 states the violation for every maturity (its minimum, −3.0×10⁻⁴, is at τ = 0.123), and the caption of this figure gives the range for the maturity it plots.
- One inference-only evaluation: the price curve of the frozen network nbexpk7 at τ = 0.373 on 1281 strikes, reproducing the cached prices at the quote strikes to a relative tolerance of 1.0×10⁻⁶.

**Left out of the caption for length (70-225 words).** The non-uniform strike ladder; the within-bound counts at τ = 0.200 and 0.603 (17 of 29 and 11 of 31; see the table); the one-point sensitivity example (1.41× at this maturity, 0.46-1.02× at the others); the RMS misfit range 2.1-3.2 across maturities; the ε = 0.001 full-step counts; and the extrapolated negative fractions of the NN density (9-13%).

### Figure 2: self-consistency, NN density against the simulated terminal law

- figure: `out/pdf/F2_selfconsistency.pdf`, `out/png/F2_selfconsistency.png` (600 dpi), `out/gray/F2_selfconsistency.png` (150 dpi proof)
- data and metrics: `data/selfconsistency.npz` (arrays), `data/selfconsistency.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/selfconsistency.py` (macros `PFSelf...`; 139 macros of `out/paper_numbers.json` come from `data/selfconsistency.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/selfconsistency.py` (stage 1), `render/selfconsistency.py` (stage 2), `tests/test_selfconsistency.py`

**Caption (final).**

> (a) τ = 0.373. Upper: NN density (clipped at zero, renormalised) against the terminal law simulated from the local-volatility network trained with it through the Dupire equation (mean of 16 runs of 40,000 antithetic Euler paths), both smoothed with the same Gaussian kernel. Light band: ±2 s.d. of a single run (empirical sampling variability, not a confidence interval). Shading: outside the trained range. Lower: their difference (% of the peak) with ±2 s.e. of the 16-run mean (dark: Monte Carlo error of the plotted mean). The difference is at most 0.79% of the peak; it is resolved over 25% of the plotted strikes, though within single-run variability. (b) Kolmogorov–Smirnov distance between each run's paths and the NN density's distribution function (dots; diamonds: means), against a Monte Carlo reference, each run's distance from the other 15 pooled (boxes: median to 95th percentile; ticks: means), which cannot detect bias shared by all runs. Distances are small (run means 0.0034–0.0057) but exceed the reference at τ = 0.123 (15 of 16 above its 95th percentile, also with an 8-fold smaller step) and less strongly at τ = 0.200 (7 of 16). Single runs do not clearly resolve a difference at τ ≥ 0.373; pooling all 640,000 paths suggests a small systematic difference at every maturity (pooled KS 1.6×10⁻³–3.5×10⁻³). KS is not a direct measure of the Dupire-equation residual.

**Claim supported.** At τ = 0.373 the NN density (read from the curvature of the learned price surface) and the terminal distribution of the learned local-volatility model (simulated: 16 independent runs of 40,000 antithetic Euler paths) differ by at most 0.79% of the peak (mean of the runs); the 16-run mean resolves that difference over 25% of the plotted strikes, but it stays within single-run variability, and the Kolmogorov-Smirnov distances are small at every maturity (run means 0.0034-0.0057).

**Limitation.** A difference is resolved at τ = 0.123 (15 of 16 runs above the reference's 95th percentile, surviving 8× step refinement in single runs) and, less strongly, at τ = 0.200 (7 of 16), single runs do not clearly resolve one at τ ≥ 0.373 (4, 1 and 3 of 16 runs above the 95th percentile), at τ = 0.373 the 16-run mean leaves its ±2 s.e. band over 25% of the window but the difference stays inside the ±2 s.d. band of a single run, and the KS distance mixes the network's Dupire-equation residual with Euler and sampling error, so it is not a direct measure of the Dupire residual.

| tau | KS, mean of runs | reference mean | Welch t (run mean against reference mean) | s.d. over runs | KS, pooled paths | sampling reference, median to 95th pct. | runs above the 95th pct. | runs above the reference maximum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 0.0057 | 0.0034 | 7.3 | 0.0011 | 0.0035 | 0.0035 to 0.0043 | 15 of 16 | 11 of 16 |
| 0.200 | 0.0045 | 0.0031 | 5.4 | 0.0006 | 0.0027 | 0.0030 to 0.0045 | 7 of 16 | 1 of 16 |
| 0.373 | 0.0038 | 0.0032 | 1.8 | 0.0010 | 0.0016 | 0.0031 to 0.0045 | 4 of 16 | 1 of 16 |
| 0.603 | 0.0038 | 0.0034 | 1.0 | 0.0011 | 0.0016 | 0.0032 to 0.0054 | 1 of 16 | 1 of 16 |
| 0.871 | 0.0034 | 0.0031 | 0.9 | 0.0010 | 0.0016 | 0.0028 to 0.0046 | 3 of 16 | 2 of 16 |

**Proposed manuscript sentences.**

1. Figure 2 tests the internal consistency of the calibrated model, whose price network and local-volatility network η are trained jointly, η through the Dupire-equation residual (a soft loss, not an exact constraint): the NN density, obtained from the curvature of the learned call-price surface (clipped at zero and renormalised), is compared with the terminal distribution of the local-volatility model, simulated by an Euler scheme with Δt = 0.001 (16 independent runs of 40,000 antithetic paths); both curves are smoothed with the same Gaussian kernel (h = 109 at τ = 0.373).
2. At τ = 0.373 the two curves differ by at most 0.79% of the peak (mean of the runs). The lower strip shows the difference with two bands: it leaves the dark band (±2 standard errors of the 16-run mean, the Monte Carlo error of the plotted mean) over 25% of the plotted strikes, so the 16-run mean resolves it there, but it stays inside the light band (±2 standard deviations of a single run, the sampling variability of one run, not a confidence interval) throughout, so it is within single-run variability.
3. The Kolmogorov-Smirnov distances are small at every maturity (run means 0.0034-0.0057) but exceed the Monte Carlo sampling reference at τ = 0.123 (15 of 16 runs above its 95th percentile, also in single runs with an 8-fold smaller time step) and, less strongly, at τ = 0.200 (7 of 16); at τ ≥ 0.373 single runs do not clearly resolve a difference (4 of 16 runs above the 95th percentile at τ = 0.373, 1 at 0.603 and 3 at 0.871), and no significance is claimed there.
4. Pooling all 640,000 paths suggests a small systematic difference at every maturity (pooled KS 1.55×10⁻³ to 3.51×10⁻³, which is 1.2 to 3.2 times the 95th percentile of the reference scaled by 1/√16 (the "scaled reference" below), a comparison for orientation only, against a clipping effect of at most 3.5×10⁻⁴); the KS distance combines the network's Dupire-equation residual, the Euler time-discretisation error and Monte Carlo noise, and is not a direct measure of the Dupire residual.

**Establishes:** that the learned price surface and the learned local-volatility dynamics are close at every maturity, with a resolved difference at τ = 0.123 and, less strongly, at τ = 0.200, and, from the pooled paths, a small systematic difference suggested at every maturity.

**Does not establish:** exact agreement, either a difference or its absence at τ ≥ 0.373 (single runs do not clearly resolve one), that the sampling reference captures any bias shared by all runs (it cannot), that either band is a confidence interval, or that the comparison of the pooled distance with the scaled reference (ratio 1.2-3.2) is a significance test (it is for orientation only).

**Further limits and notes.**

- The plotted curve is the 16-run mean. Earlier drafts plotted the seed-42 production run, whose largest density gap at τ = 0.373 is 2.48% of the peak, against 0.79% for the mean. The light band has a half-width of at most 2.22% of the peak and the dark band of at most 0.56%.
- Model definition (the caption's "the local-volatility network trained with it through the Dupire equation"): the network η is trained jointly with the price network, the Dupire equation entering the training loss as a residual penalty (a soft loss, not an exact constraint, so the residual is small but not zero after training; `docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`, Section 7.2). The simulated terminal law is that of the local-volatility model derived from η, discretised by an Euler scheme (Δt = 0.001) with 40,000 antithetic paths per run.
- Reading of the strip (the conclusion the caption states): the difference between the NN density and the 16-run mean of the simulation is at most 0.79% of the peak; it leaves the dark band (±2 s.e. of the 16-run mean, the Monte Carlo error of the plotted mean) over 25% of the plotted strikes, so the 16-run mean resolves it, but it stays inside the light band (±2 s.d. of a single run, the sampling variability of one run) over the whole window, so it is within single-run variability. The strip legend names both bands, and neither is a confidence interval.
- Run means against reference means (the Welch t is indicative only, because the run statistics and the leave-one-out reference are computed from the same runs): τ = 0.123, 0.0057 against 0.0034 (Welch t = 7.3); τ = 0.200, 0.0045 against 0.0031 (t = 5.4), so τ = 0.200 is also resolved, less strongly than τ = 0.123 (Welch t 5.4; 7 of 16 runs above the 95th percentile, against 15 of 16); at τ ≥ 0.373, t = 1.8, 1.0 and 0.9, so no difference of the means is clearly resolved there. The runs above the reference's largest value number 11, 1, 1, 1 and 2 of 16 at the five maturities; chance alone would put about one run there. The reference's 95th percentile interpolates between its two largest values, so chance alone puts one to two runs of 16 above it (against 4, 1 and 3 at τ ≥ 0.373). The count of 4 at τ = 0.373 comes closest to a signal, but with a chance probability of about 0.10 per run, 4 or more of 16 has a probability of about 0.07: single runs do not clearly resolve a difference there, and no significance is claimed from them at τ ≥ 0.373.
- Reference construction: each run against the pool of the other 15 (leave-one-out), rescaled to the one-run scale; the box spans its median to 95th percentile, the tick its mean. The i.i.d. Kolmogorov reference for 40,000 paths (median 0.0041, 95th percentile 0.0068) would put every run mean below its 95th percentile, including τ = 0.123 (0.0057); the exceedances at τ = 0.123 and 0.200 therefore rest on the empirical reference, which reflects the antithetic sampling actually used (section 7).
- The "scaled reference" (of this file, not of the caption) is the reference's 95th percentile times 1/√16, the scale a noise-only KS distance would have for a 16-run pool if KS noise scaled as 1/√n; the pooled KS is 1.2-3.2 times it. This is for orientation only, because KS noise need not scale as 1/√n, which is why the caption says "suggests", not "resolves".
- Clipping: route A is clipped at zero and renormalised before the KS. Where the simulated paths live its distribution function lies above the price-implied one by (Z − 1)(1 − F<sub>A</sub>) ≤ 3.5×10⁻⁴; over the whole grid the shift is at most 4.7×10⁻⁴ (mass the network puts below K = 100). Replacing F<sub>A</sub> by the price-implied distribution function lowers the seed-42 grid KS by 6.2×10⁻⁵ to 2.5×10⁻⁴, so clipping can only inflate the reported distances; it accounts for 18-21% of the pooled KS at τ ≥ 0.373 (8.1% and 9.3% at τ = 0.123 and 0.200).
- Route A is clipped, renormalised and smoothed (bandwidth h = 109 index points at τ = 0.373), so its peak differs from that of the NN density of Figure 1.
- The coupled test of Δt against Δt/2 exists only at τ = 0.373: the mean change of the KS distance is 0.000026 with standard error 0.000037, and the largest per-run gap between the two empirical CDFs is 0.0012. The refinement ladder at τ = 0.123 (123, 246, 492 and 984 steps; KS 0.00484, 0.00503, 0.00581, 0.00500) is one seed and uncoupled; its lowest value is 0.5 s.d. above the reference's 95th percentile.
- 1.0% of the NN probability mass at τ = 0.373 lies outside the trained strike range [3,600, 10,000] (the shaded part of panel (a)).

**Left out of the caption for length (70-225 words).** Δt = 0.001 and the smoothing bandwidth (h = 109 at τ = 0.373); the details of the 8-fold step refinement (a single uncoupled run at τ = 0.123, its lowest KS value 0.5 s.d. above the reference's 95th percentile); the counts above the 95th percentile at τ ≥ 0.373 (4, 1 and 3 of 16); the comparison of the pooled KS with the reference scaled by 1/√16 (ratio 1.2-3.2, for orientation only) and the clipping effect (at most 3.5×10⁻⁴; it can only inflate the distances); the band half-widths (at most 2.22% and 0.56% of the peak); and the table of exceedance counts, Welch statistics and reference means above.

### Figure 3: density-reconstructed implied volatilities against the market smile

- figure: `out/pdf/F3_ivsmile.pdf`, `out/png/F3_ivsmile.png` (600 dpi), `out/gray/F3_ivsmile.png` (150 dpi proof)
- data and metrics: `data/ivsmile.npz` (arrays), `data/ivsmile.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/ivsmile.py` (macros `PFIvs...`; 104 macros of `out/paper_numbers.json` come from `data/ivsmile.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/ivsmile.py` (stage 1), `render/ivsmile.py` (stage 2), `tests/test_ivsmile.py`

**Caption (final).**

> (a)–(c) τ = 0.123, 0.373, 0.871. Top: market implied volatilities (dots) and those of calls reconstructed from the NN density (line). Bottom, in vol points: reconstructed minus NN (line), within float32 noise (at most 6.3×10⁻⁴ index points in price), and NN minus market (crosses), in-sample (RMSE 1.77 vol points pooled over all five maturities; 214 of 217 defined). At τ = 0.123, the network genuinely underprices several deep-in-the-money calls. Their unusually large implied-volatility errors are amplified by the very low vega in this region; three reconstructed prices fall slightly below discounted intrinsic value and therefore have no defined implied volatility. Hatching marks them. Such prices violate static no-arbitrage: at every maturity the network's implied distribution function 1+e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is slightly negative below the quoted strikes (down to −3.0×10⁻⁴; here below K ≈ 3400), and the price minus discounted intrinsic value is the discounted integral of that function up to the strike. The upside shortfall (τ = 0.373: from K = 7200, x ≈ 0.21, NN prices 33–99% below the market, −1.1 to −3.9 vol points; τ = 0.871: from K = 8400, −0.9 to −2.4 vol points) is a calibration misfit inherited by the density, not an extraction error; at τ = 0.123 the far-upside error, on market prices of at most 0.24 index points, has the opposite sign.

**Claim supported.** Calls reconstructed by integrating the NN density reproduce the NN call surface to the network's float32 evaluation noise (at most 6.3×10⁻⁴ index points), so the NN-minus-market differences in implied volatility (RMSE 1.77 vol points over 214 of 217 prices) are those of the original calibration, not of the density extraction.

**Limitation.** The comparison with the market is in-sample; the NN genuinely under-prices the deep-in-the-money calls at τ = 0.123, falls 33-99% short of the market price from K = 7200 at τ = 0.373, and violates static no-arbitrage in the far left tail (implied distribution function down to −3.0×10⁻⁴).

| tau | RMSE, NN minus market (vol pts) | mean error, upside wing x > 0.15 (vol pts) | mean error, downside wing x < -0.15 (vol pts) |
| --- | --- | --- | --- |
| 0.123 | 2.86 | 1.27 (n = 15) | −5.73 (n = 9) |
| 0.200 | 0.50 | −0.90 (n = 3) | −0.62 (n = 2) |
| 0.373 | 1.70 | −2.55 (n = 22) | −0.29 (n = 13) |
| 0.603 | 0.64 | −0.18 (n = 8) | 0.49 (n = 8) |
| 0.871 | 0.69 | −0.64 (n = 11) | 0.19 (n = 8) |
| all | 1.77 | −0.82 (n = 59) | −1.28 (n = 40) |

**Proposed manuscript sentences.**

1. Figure 3 converts the calls reconstructed from the NN density (by integrating it back to prices) into implied volatilities and compares them with the market smile at τ = 0.123, 0.373 and 0.871.
2. The reconstruction reproduces the NN call surface to at most 6.3×10⁻⁴ index points, the float32 evaluation-noise floor of the network; in volatility terms the difference is at most 2.3×10⁻⁴ vol points for τ ≥ 0.200 and 0.044 vol points at τ = 0.123 (K = 4100, where vega is lowest).
3. The remaining differences from the market belong to the calibration and are in-sample, since the same 217 prices calibrated the surface; the overall RMSE is 1.77 vol points over the 214 prices with a defined implied volatility.
4. At τ = 0.123 the network genuinely underprices several deep-in-the-money calls (K = 4100-4600): price errors of 2.1-3.7 index points are amplified into implied-volatility errors of 4.1-13.5 vol points by the very low vega (0.41-1.14 index points per vol point, against 8.0 at the money), and 3 reconstructed prices fall slightly below discounted intrinsic value, which violates static no-arbitrage and leaves them without an implied volatility; the upside shortfall (τ = 0.373: from K = 7200, 33-99% below the market; τ = 0.871: from K = 8400) is a calibration misfit inherited by the density.

**Establishes:** that the density extraction preserves the NN call surface, and hence the smile it implies, and where that surface departs from the market smile.

**Does not establish:** an out-of-sample fit, that the upside is under-priced at every maturity (the τ = 0.123 upside error has the opposite sign, mean 1.27 vol points), that the τ = 0.123 deep-in-the-money errors are a tiny price miss at near-zero vega (the price miss of 2.1-3.7 index points is genuine, thousands of times the 0.001 reporting step), or that the NN distribution function is a valid one in the far tails (it is slightly negative there).

**Further limits and notes.**

- Units: reconstructed minus NN is at most 0.044 vol points (τ = 0.123, K = 4100) and at most 2.3×10⁻⁴ vol points for τ ≥ 0.200; in price it is at most 6.3×10⁻⁴ index points, the network's float32 evaluation-noise floor.
- Static no-arbitrage. With Q(S ≤ K) = 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K (a central difference of the cached prices, step 10), C − (S<sub>0</sub> − K e<sup>−rτ</sup>) = e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk, so a region with Q < 0 can pull the price below its lower bound. Q is below −10<sup>−5</sup> in the far left tail at every maturity and most negative at τ = 0.123, where it falls to −3.0×10⁻⁴ (−2.8×10⁻⁴ with the step 20) below K ≈ 3400 (Q < 0 up to K ≈ 3500); at τ = 0.373 it is below the threshold over K = 540-1990. The threshold of −10<sup>−5</sup> is only 0.7 s.d. of the float32 noise of the difference (it marks the region, not significance); the minima are at least 16 s.d.
- Why the three prices fall below the bound (the "because" of the caption). The exp_k ansatz fixes C<sub>NN</sub>(0, τ) = S<sub>0</sub> at every maturity (`docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`), so the gap C(K) − (S<sub>0</sub> − K e<sup>−rτ</sup>) is zero at K = 0 and, by the identity above, equals e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk; the caption's "the price minus discounted intrinsic value is the discounted integral of that function up to the strike" is exactly this identity (the price minus the bound is negative exactly when the integral is). A price below the bound at K = 3800-4000 therefore requires Q < 0 somewhere below K, and the data locate it below K ≈ 3400. A referee's numerical check confirms it (supporting table below): integrating the raw density from K = 100, with the mass the network puts below K = 100 added, gives the gaps of the three prices up to a constant, the contribution of [0, 100].
- Upside shortfall from the first strike with an NN price at least 30% below the market: τ = 0.373, from K = 7200 (x ≈ 0.21, 18 prices, NN 33-99% below the market, −1.1 to −3.9 vol points); τ = 0.871, from K = 8400 (x ≈ 0.34, 4 prices, 32-75% below, −0.9 to −2.4 vol points). It is not a tiny-price effect: the market price at K = 7200 is 7.6 index points.
- Far upside at τ = 0.373: the 9 prices from K = 8200 have NN-minus-market errors of −3.86 to −3.47 vol points, which are −0.45 to −0.005 index points in price; their highest market price is 0.485 index points and their highest vega 0.27 index points per vol point.
- Far upside at τ = 0.123 (x > 0.2, from K = 7100, 12 prices): the NN is 32-656% above the market price (+0.5 to +2.7 vol points) on market prices of at most 0.24 index points. The market prices there are themselves piecewise linear (collinear to rounding over K = 7100-7400 and 7500-7800).
- The 3 undefined prices (τ = 0.123, K = 3800-4000) lie 0.13-0.30 index points below discounted intrinsic value.

**Supporting table.** Numerical check of the argument above at τ = 0.123 (e<sup>−rτ</sup> times the integral of the price-implied distribution function from K = 100 up to K, against the observed gap C<sub>NN</sub>(K) − (S<sub>0</sub> − K e<sup>−rτ</sup>) of each of the three undefined prices; the last column is the part of the identity that lies in [0, 100]):

| K (tau = 0.123) | e^{-r tau} int from K = 100 of the price-implied distribution function | observed gap C_NN(K) - (S0 - K e^{-r tau}) | difference: the [0, 100] part |
| --- | --- | --- | --- |
| 3800 | −0.334 | −0.304 | 0.030 |
| 3900 | −0.266 | −0.236 | 0.030 |
| 4000 | −0.161 | −0.131 | 0.030 |

**Left out of the caption for length (70-225 words).** The list of the three maturities (it is in the panel titles); the position and size of the shortfall at τ = 0.871 beyond what the caption gives (x ≈ 0.34, 32-75% below the market); the units of reconstructed minus NN in vol points (0.044 at τ = 0.123, 2.3×10⁻⁴ otherwise); the formula behind the static no-arbitrage statement and its noise margin; the far-upside errors at τ = 0.373 from K = 8200; and the relative excess of the NN price over the market at τ = 0.123 (32-656%).

### Figure 4: NN density against the Black-Scholes benchmark

- figure: `out/pdf/F4_bsbench.pdf`, `out/png/F4_bsbench.png` (600 dpi), `out/gray/F4_bsbench.png` (150 dpi proof)
- data and metrics: `data/bsbench.npz` (arrays), `data/bsbench.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/bsbench.py` (macros `PFBsb...`; 175 macros of `out/paper_numbers.json` come from `data/bsbench.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/bsbench.py` (stage 1), `render/bsbench.py` (stage 2), `tests/test_bsbench.py`

**Caption (final).**

> (a) T = τ = 0.373: density of x = log(S<sub>T</sub>/F<sub>T</sub>), NN (unclipped) against Black–Scholes at the market at-the-money-forward implied volatility (21.0%): heavier left tail below x ≈ −0.26; hatching: quoted strikes where the network prices calls 33–99% below the market (Figure 3). (b) Q(S<sub>T</sub> < 0.8F<sub>T</sub>): NN digital 1+e<sup>rτ</sup>∂C<sub>NN</sub>/∂K at K = 0.8F<sub>T</sub> (central difference) against Black–Scholes N(−d₂); black bars: model-free brackets from first differences of the quotes (at τ = 0.2 an upper bound; grey: the excluded τ = 0.123). Among accepted maturities whose threshold lies inside the quotes, the excess is clearest at intermediate ones: 7.7% against 4.7% (τ = 0.373) and 12.3% against 10.4% (τ = 0.603). The brackets alone show it; the NN lies within 0.2 percentage points of them. At τ = 0.871 (16.5% against 16.0%) the excess equals the effect of a 0.4-vol-point change in at-the-money volatility; at τ = 0.2† it rests on extrapolation (3.5% against 0.8%). Open marker: τ = 0.123, excluded (nearest-quote implied-volatility error 4.12 vol points, above the 3-vol-point tolerance). Quantile skewness of S<sub>T</sub> (5/50/95%, τ ≥ 0.2): NN −0.17 to −0.15, Black–Scholes +0.07 to +0.17; first differences of the quotes confirm the negative sign at every accepted maturity. †At τ = 0.2, 0.8F<sub>T</sub> = 4639, which is 161 points below the lowest quoted strike K = 4800, within the predefined 250-point support margin.

**Claim supported.** At τ = 0.373 the NN density (unclipped) has a heavier left tail (below x ≈ −0.26) than the lognormal density at the market at-the-money-forward implied volatility (21.0%), and the probability of a fall below 0.8 F<sub>T</sub>, read from the digital identity, exceeds the Black-Scholes value at every accepted maturity (7.7% against 4.7% at τ = 0.373), clearest, among the accepted maturities whose threshold lies inside the quotes, at the intermediate ones; for those the first differences of the quotes alone, without the network, bracket the probability above the Black-Scholes value (7.5-7.6% against 4.7% at τ = 0.373, 12.4-15.5% against 10.4% at τ = 0.603), and the NN lies within 0.2 percentage points of the brackets.

**Limitation.** This is an interpretation of the smile in probability terms and not a validation: τ = 0.123 is excluded by the 3-vol-point fit criterion, nothing is claimed about the right tail (the network prices calls 33-99% below the market from x ≈ 0.21 on, Figure 3), the quote brackets are first differences over one or two strike intervals and not confidence intervals (they assume a monotone distribution function between adjacent midpoints and collapse to a point where the prices are collinear, as at τ = 0.373), and at τ = 0.2 the probability rests on extrapolation (the threshold lies 161 points below the lowest quoted strike).

| tau | NN Q (%) | Black-Scholes Q (%) | ratio | IV error at nearest quote (vol pts) | quantile skewness, NN density (unclipped) | quantile skewness, Black-Scholes | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 1.29 | 0.06 | not quoted | −4.1 | −0.159 | 0.056 | excluded (fit criterion) |
| 0.200 | 3.54 | 0.76 | 4.6 | −0.5 | −0.169 | 0.074 | accepted |
| 0.373 | 7.71 | 4.73 | 1.6 | −0.4 | −0.164 | 0.105 | accepted |
| 0.603 | 12.27 | 10.44 | 1.2 | −0.2 | −0.157 | 0.136 | accepted |
| 0.871 | 16.53 | 16.03 | 1.0 | −0.3 | −0.146 | 0.166 | accepted |

**Proposed manuscript sentences.**

1. Figure 4 interprets the smile in probability terms: at T = τ = 0.373 the NN density (unclipped) of x = log(S<sub>T</sub>/F<sub>T</sub>) is compared with the lognormal density of Black-Scholes at the market at-the-money-forward implied volatility (21.0%); the NN density has the heavier left tail below x ≈ −0.26, and the right tail is not interpreted because the network prices calls 33-99% below the market from x ≈ 0.21 on (hatched in panel (a)).
2. The probability that S<sub>T</sub> falls below 0.8 F<sub>T</sub> is read directly from the call surface as the digital price 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K at K = 0.8 F<sub>T</sub> (a central difference, without integrating or renormalising the density); it exceeds the Black-Scholes value at every accepted maturity: 3.5/7.7/12.3/16.5% against 0.8/4.7/10.4/16.0% for τ = 0.200, 0.373, 0.603 and 0.871, clearly so at τ = 0.373 and 0.603; at τ = 0.871 the excess equals the effect of a 0.4-vol-point change in the at-the-money volatility, and at τ = 0.2 it rests on extrapolation. The first differences of the quotes bracket the same probability without the network: the lower end of the bracket exceeds the Black-Scholes value at τ = 0.373, 0.603 and 0.871 (7.5/12.4/16.1% against 4.7/10.4/16.0%), at τ = 0.2 the quotes give only an upper bound (at most 7.1%), and the NN lies within 0.2 percentage points of the brackets.
3. The 5/50/95% quantile skewness of S<sub>T</sub> is negative for the NN density (−0.17 to −0.15 at τ ≥ 0.2) and positive for Black-Scholes (0.07 to 0.17); the first differences of the quotes themselves confirm the negative sign at every accepted maturity (−0.13 and −0.15 where it is defined, at τ = 0.373 and 0.603; upper bounds of −0.02 at τ = 0.2 and −0.12 at τ = 0.871).
4. Maturity τ = 0.123 is excluded because the implied-volatility error at the nearest quote (4.12 vol points) exceeds the 3-vol-point fit tolerance, and every tolerance from 0.6 up to (not including) 4.1 vol points gives the same exclusion; consistently, the NN value there (1.29%) lies below the bracket of the quotes (1.57-1.66%); no statement is made about the right tail, where the smile is misfit (Figure 3).

**Establishes:** that, where the threshold 0.8 F<sub>T</sub> lies inside the quoted strikes (τ ≥ 0.373), the calibrated surface puts more probability on a fall of 0.8 F<sub>T</sub> or more than a lognormal density at the market at-the-money-forward volatility, as the first-difference brackets of the quotes alone also show, and a negatively rather than positively skewed S<sub>T</sub>.

**Does not establish:** that the model is validated by this comparison, any statement about the right tail, a probability at τ = 0.871 that is distinguishable from a 0.4-vol-point change of the volatility (the quote bracket there clears Black-Scholes by only 0.10 percentage points), a confidence interval for the probability (the quote brackets are not one), the ratio at τ = 0.123 (excluded, not quoted), or a probability free of extrapolation at τ = 0.2, where 0.8 F<sub>T</sub> = 4639 lies 161 points below the lowest quoted strike K = 4800, inside the 250-point support margin.

**Further limits, deviations and notes.**

- Benchmark volatility: the Black-Scholes density uses the market at-the-money-forward implied volatility (two-point interpolation in log-moneyness), not the network's, which is 0.06-0.84 vol points higher. With the network's own volatility at τ = 0.871 the Black-Scholes probability is 16.13% and the excess 0.4 percentage points, against 0.5 with the market volatility. The sensitivity of the benchmark at every maturity is in the first supporting table below.
- Quote brackets. Rule: Q<sub>j</sub> = 1 + e<sup>rτ</sup>(P<sub>j+1</sub> − P<sub>j</sub>)/(K<sub>j+1</sub> − K<sub>j</sub>) at the strike midpoints; with K* = 0.8 F<sub>T</sub> between two adjacent midpoints m<sub>a</sub> ≤ K* ≤ m<sub>b</sub> the bracket is [Q(m<sub>a</sub>), Q(m<sub>b</sub>)] (the smaller value is its lower end), which assumes a monotone distribution function between the midpoints; with K* below the first midpoint the quotes give only the upper bound Q(m<sub>first</sub>). Rounding the prices (ε = 0.0005) moves one Q by at most 1.1×10⁻⁵ (a probability), far below every margin below. The brackets use the quotes only, but they are first differences over one or two strike intervals, not confidence intervals.
- What the brackets show (third supporting table below). The quotes alone put Q above Black-Scholes at τ = 0.373, 0.603 and 0.871 (outcome used: true), by 2.86, 2.00 and 0.10 percentage points (the lower end of the bracket minus the Black-Scholes value); at τ = 0.871 the margin is only 0.10, in line with the 0.4-vol-point equivalent, so the caption's "the brackets alone show it" refers to the intermediate maturities, where the margins are 2.86 and 2.00. The NN lies outside its bracket at τ = 0.373 (0.13 percentage points above it) and at τ = 0.603 (0.17 below its lower end) and inside it at τ = 0.871; the largest of these distances is the caption's "within 0.2 percentage points" (rounded up). At τ = 0.123 (excluded) the NN value (1.29%) lies 0.28 percentage points below its bracket (1.57-1.66%), consistent with the exclusion. At τ = 0.2 the quotes give only Q ≤ 7.1% (rounded up): the NN and Black-Scholes values both lie below that bound, so the quotes neither confirm nor refute the excess there.
- Degenerate bracket at τ = 0.373: both neighbouring first differences give 7.59% because the three prices around K* are collinear to the reporting step, so the bracket collapses to a point (consistent with interpolated or settlement prices, section 4); a zero width signals piecewise-linear prices, not precision, and the NN, a smooth fit to many prices, need not pass through that point (0.13 percentage points above it). The same collinearity is the failure mechanism of the raw second differences of Figure 1.
- Vol-point equivalents of the excess: 10.6 (an extrapolation: 0.8 F<sub>T</sub> lies below the lowest quoted strike), 3.5, 1.5 and 0.4 vol points at τ = 0.200, 0.373, 0.603 and 0.871. Where the threshold lies inside the quotes (τ ≥ 0.373) the excess is clearest at the intermediate maturities, 3.5 and 1.5 against 0.4 vol points at τ = 0.871; the caption states the last equivalent and reports τ = 0.200 as an extrapolation, so the remark is not selective. The Black-Scholes probability moves by 0.84 and 1.20 percentage points per vol point of benchmark volatility at τ = 0.373 and 0.603.
- Far-tail negativity: the network's implied distribution function is slightly negative in the far left tail, by at most 3.0×10⁻⁴ (Figure 3), which bounds its possible effect on the digital probabilities; that bound is about 1/17 of the smallest accepted difference between NN and Black-Scholes probability (5.0×10⁻³, that is 0.5 percentage points at τ = 0.871).
- τ = 0.2 is an extrapolation: the first differences of the quotes give Q = 7.0% at K = 4850 (the lowest strike midpoint) against the network's 5.9%, so the 5% level lies below the quoted range. Since a distribution function is non-decreasing, the quotes bound the extrapolated probability from above, to the accuracy of the one-interval first difference: Q(S<sub>T</sub> < 4639) ≤ Q<sub>quotes</sub>(4850) = 7.0%; the NN's 3.5% lies between the Black-Scholes 0.8% and that bound. The 5% quantile of the NN density (unclipped) is at K = 4785, 15 points below the lowest quoted strike; in the clipped density of Figure 5 the 5% quantile minus the lowest quote is −20 points. Both are inside the 250-point margin.
- Skewness range: the NN density's (unclipped) 5/50/95% quantile skewness runs from −0.146 to −0.169 over the accepted maturities (−0.1463 to −0.1693 before rounding to three decimals); Figure 5 quotes the clipped, renormalised version (−0.148 to −0.171), which rounds to the same two decimals. The most negative value (−0.1693, τ = 0.200) belongs to the maturity whose 5% quantile lies below its lowest quote, so that value depends slightly on extrapolation.
- At τ = 0.373 the NN skewness (−0.164) is more negative than the quote-based value (−0.13), though it lies inside the quote-based resolution interval [−0.21, −0.09]. This is consistent with the upside shortfall thinning the right tail of the NN density (a smaller 95% quantile makes the skewness more negative); it is a note, not a claim.
- The 95% quantile lies at x = 0.18, 0.23 and 0.27 at τ = 0.373, 0.603 and 0.871, inside the upside wing (x > 0.15) where the mean NN-minus-market error is −2.55, −0.18 and −0.64 vol points (Figure 3), so the quantile skewness is not free of the upside misfit. The quotes' own first differences are a model-free cross-check (rule: Q<sub>j</sub> = 1 + e<sup>rT</sup>(P<sub>j+1</sub> − P<sub>j</sub>)/(K<sub>j+1</sub> − K<sub>j</sub>) at the strike midpoints; a quantile is the first crossing of its level, with the two bracketing midpoints as its resolution interval; the skewness is defined where the 5% and 95% levels are both bracketed). The caption's sign statement (first differences of the quotes confirm the negative sign at every accepted maturity, as upper bounds at τ = 0.2 and 0.871) rests on the point and the upper end of every interval being negative at the defined maturities τ = 0.373 and 0.603 and on negative upper bounds at τ = 0.200 and 0.871 (second supporting table below).
- Why the quote-based values are upper bounds where the 5% level is not bracketed (τ = 0.200 and 0.871): the skewness S = (q<sub>95</sub> + q<sub>05</sub> − 2 q<sub>50</sub>)/(q<sub>95</sub> − q<sub>05</sub>) is non-decreasing in q<sub>05</sub> and in q<sub>95</sub> and non-increasing in q<sub>50</sub>. The true 5% quantile lies below the lowest strike midpoint, so clamping q<sub>05</sub> there gives a skewness at least as large as the true one (−0.09 at τ = 0.200, −0.15 at τ = 0.871). The 50% and 95% quantiles are known only to within their resolution intervals (the two bracketing midpoints), so putting q<sub>50</sub> at the lower and q<sub>95</sub> at the upper end of its interval gives a bound that holds for any values inside the intervals (−0.02 at τ = 0.200, −0.12 at τ = 0.871); the caption relies on these weaker bounds, and both are negative.
- Hatching of panel (a): the quoted strikes from x ≈ 0.21 (K = 7200), the start of the Figure 3 upside shortfall, are hatched, because from there on every quoted strike has an NN call price at least 33% below the market; the NN line stays solid. In R2 this wing was dotted, which a cold reader took for "not quoted"; dotting now means only "outside the quoted or trained strike range" (section 5). The 3-vol-point criterion alone would mark only from x ≈ 0.29 (K = 7800).
- Exclusion of τ = 0.123: the nearest quote is K = 4600, with implied-volatility error −4.12 vol points, vega 1.14 index points per vol point and price error −3.69 index points. The exclusion is the 3-vol-point IV-error criterion; the price miss is genuine, thousands of times the 0.001 reporting step. The 3-vol-point tolerance and the 250-point margin are constants of code that was never committed (section 4).
- Derivative step: the digital price is a central difference of the cached float32 NN call surface; the primary value uses the step h = 10. The three steps h = 5, 10, 20 agree to within the 5×10⁻⁵ asked for at four maturities and to 6.2×10⁻⁵ at τ = 0.603. The largest gap is between the two smallest steps (h = 5 against 10, 6.2×10⁻⁵), that is float32 round-off of the cached surface (evaluation noise 1.3×10⁻⁴-1.8×10⁻⁴ index points; the h = 5 difference alone carries noise of up to 2.6×10⁻⁵), not truncation; h = 10 and h = 20 agree to 1×10⁻⁵.
- The legacy normalised value of the earlier analysis (integral of the raw density from K = 100 divided by the total mass) is not used: it omits the mass below K = 100 and so lies below the primary value by up to 4.7×10⁻⁴. The quantile skewness uses the mass-normalised CDF of the raw density, as before.

**Supporting tables.** Sensitivity of the Black-Scholes benchmark to its volatility (the excess of the NN over the Black-Scholes probability, in percentage points and as a change of the at-the-money volatility):

| tau | market ATM-forward vol (%) | network ATM-forward vol (%) | NN Q (%) | Black-Scholes Q at the market vol (%) | excess (percentage points) | dQ_BS/dsigma (points per vol point) | excess as a change of the ATM vol (vol points) | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 19.5 | 20.3 | 1.29 | 0.06 | 1.2 | - | - | excluded (fit criterion) |
| 0.200 | 20.2 | 21.0 | 3.54 | 0.76 | 2.8 | 0.26 | 10.6 | accepted, extrapolation (threshold below the lowest quote) |
| 0.373 | 21.0 | 21.2 | 7.71 | 4.73 | 3.0 | 0.84 | 3.5 | accepted |
| 0.603 | 21.4 | 21.5 | 12.27 | 10.44 | 1.8 | 1.20 | 1.5 | accepted |
| 0.871 | 21.8 | 21.9 | 16.53 | 16.03 | 0.5 | 1.34 | 0.4 | accepted |

Quote-based 5/50/95% quantile skewness (first differences of the quotes) against the network's:

| tau | quote-based skewness | resolution interval | NN density (unclipped) | note |
| --- | --- | --- | --- | --- |
| 0.123 | −0.01 | [−0.09, 0.11] | −0.16 | defined; the interval includes 0 |
| 0.200 | not defined | upper bounds −0.09 (5% quantile clamped at the lowest midpoint) and −0.02 (over the resolution intervals of the 50% and 95% quantiles) | −0.17 | 5% level not bracketed: the distribution function is already 7.0% at K = 4850, the lowest midpoint above the 5% quantile |
| 0.373 | −0.13 | [−0.21, −0.09] | −0.16 | defined |
| 0.603 | −0.15 | [−0.19, −0.02] | −0.16 | defined |
| 0.871 | not defined | upper bounds −0.15 (5% quantile clamped at the lowest midpoint) and −0.12 (over the resolution intervals of the 50% and 95% quantiles) | −0.15 | 5% level not bracketed: the distribution function is already 5.8% at the lowest midpoint |

Model-free brackets of Q(S<sub>T</sub> < 0.8 F<sub>T</sub>) from first differences of the quotes, against the NN and Black-Scholes values (percent, nearest rounding; the caption and the macros `PFBsbBr*` use one-decimal bounds rounded outwards):

| tau | adjacent strike midpoints around 0.8 F_T | quote bracket of Q (%): lower to upper end | NN Q (%) | Black-Scholes Q (%) | lower end minus Black-Scholes (percentage points) | NN outside the bracket (percentage points) | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 4550 and 4650 | 1.57 to 1.66 | 1.29 | 0.06 | 1.51 | 0.28 below the lower end | excluded (fit criterion) |
| 0.200 | below 4850 | at most 7.01 (upper bound only: 0.8 F_T lies below the first midpoint) | 3.54 | 0.76 | - | inside (3.47 below the bound) | accepted, extrapolation (threshold below the lowest quote) |
| 0.373 | 4650 and 4750 | 7.59 to 7.59 (degenerate: the two neighbouring first differences coincide, collinear prices) | 7.71 | 4.73 | 2.86 | 0.13 above the upper end | accepted |
| 0.603 | 4700 and 4900 | 12.44 to 15.44 | 12.27 | 10.44 | 2.00 | 0.17 below the lower end | accepted |
| 0.871 | 4700 and 4900 | 16.13 to 18.56 | 16.53 | 16.03 | 0.10 | inside | accepted |

**Left out of the caption for length (70-225 words).** The definition g(x) = f(K)K of the plotted density; the higher peak and the mode above the forward (visible in panel (a)); the tolerance-robust interval [0.6, 4.1) of the exclusion; the vol-point equivalents at τ = 0.200, 0.373 and 0.603 (10.6, 3.5, 1.5); the network-against-market volatility gap (0.06-0.84 vol points); the bracket ends at every maturity, the margins and the caveats of the brackets (monotone distribution function, collapse to a point at τ = 0.373; third table above); the quote-based skewness values and resolution intervals (second table above); and the bound on the far-tail negativity.

### Figure 5: realised DAX against the implied densities (shape comparison)

- figure: `out/pdf/F5_realised.pdf`, `out/png/F5_realised.png` (600 dpi), `out/gray/F5_realised.png` (150 dpi proof)
- data and metrics: `data/realised.npz` (arrays), `data/realised.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/realised.py` (macros `PFRealised...`; 170 macros of `out/paper_numbers.json` come from `data/realised.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/realised.py` (stage 1), `render/realised.py` (stage 2), `tests/test_realised.py`

**Caption (final).**

> Do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? A shape comparison only, not a forecast or goodness-of-fit test. Realised DAX: kernel density estimate of 316 daily closes (7 Aug 2001 to 1 Nov 2002, discounted at 4.5%, standardised), the occupation distribution (levels visited) of one path under the physical measure P. Implied: the five risk-neutral (Q) terminal NN densities of 7 August 2001, light to dark with maturity (they nearly coincide; τ = 0.123, excluded from Figure 4, is shown for completeness), each standardised by its own mean and s.d., clipped at zero and renormalised (clipped mass at most 7.51×10⁻⁴), dotted outside each maturity's quoted strikes; grey dash-dot: N(0,1). Both are negatively asymmetric (5/50/95% quantile skewness −0.55 realised, −0.17 to −0.15 implied), but the realised window runs 4.4 months past the longest expiry (21 Jun 2002), every close more than one s.d. below the mean falls after it, and closes up to that expiry give −0.27. Standardisation hides the realised 45% fall, and the closes are highly autocorrelated (lag-1 0.993), so the path is effectively one observation. Moment skewness (not used) depends on the extrapolated lower tail at every maturity (τ = 0.871: −0.42 on the full support, −0.08 within its quoted strikes).

**Claim supported.** The realised distribution of the DAX over 316 daily closes and the five option-implied NN densities of 7 August 2001 are both negatively asymmetric (5/50/95% quantile skewness −0.55 realised against −0.17 to −0.15 implied, the latter clipped and renormalised), and the sign is all they share.

**Limitation.** One strongly autocorrelated path under the physical measure (lag-1 0.993; AR(1) effective sample size 1.2) is compared qualitatively, after standardisation, with single-maturity risk-neutral densities; the realised window runs 4.4 months past the longest expiry, so its left tail lies after every implied horizon, and the standardisation hides the realised 45% fall.

| tau | quoted strikes K | 5/50/95% quantile skewness (plotted density, clipped) | moment skewness, clipped, full support K = 100-15000 | moment skewness, clipped, truncated to the trained box 3600 <= K <= 10000 | moment skewness, clipped, truncated to its own quoted range | moment skewness, raw (unclipped), full support | 5% quantile minus lowest quoted strike (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 3800-8400 | −0.161 | −0.766 | −0.589 | −0.566 | 0.82 | 1222 |
| 0.200 | 4800-7000 | −0.171 | −0.754 | −0.562 | −0.097 | −0.21 | −20 |
| 0.373 | 3600-10000 | −0.166 | −0.670 | −0.361 | −0.361 | −0.49 | 823 |
| 0.603 | 3600-8000 | −0.158 | −0.536 | −0.175 | −0.276 | −0.46 | 465 |
| 0.871 | 3600-9000 | −0.148 | −0.420 | −0.039 | −0.084 | −0.38 | 138 |
| realised | - | −0.553 | −0.798 | - | - | - | - |

At τ = 0.123 the moment skewness changes sign with the clipping: +0.82 on the raw density, −0.77 on the clipped one (full support).

**Proposed manuscript sentences.**

1. Figure 5 sets the realised distribution of the DAX, a kernel density estimate of the 316 daily closes from 7 Aug 2001 to 1 Nov 2002 (discounted at 4.5% and standardised: the occupation distribution of a single path under the physical measure), beside the five risk-neutral terminal NN densities of 7 August 2001, each standardised by its own mean and standard deviation and clipped at zero and renormalised.
2. Both are negatively asymmetric: the 5/50/95% quantile skewness is −0.55 for the realised path and −0.17 to −0.15 for the implied densities; but the realised window runs 4.4 months past the longest expiry (21 Jun 2002), every close more than one standard deviation below the mean falls after it, and the 221 closes up to that expiry give −0.27.
3. We use the comparison only as a shape comparison, not as a forecast or goodness-of-fit test: the standardisation removes location and scale and with them the realised 45% fall, and successive closes are so strongly autocorrelated (lag-1 0.993) that the path is effectively a single observation.

**Establishes:** that the realised and the option-implied distributions share the sign of their asymmetry, as a shape comparison only.

**Does not establish:** a forecast, a goodness of fit, or any statistical comparison (one path, lag-1 autocorrelation 0.993, different measures P and Q, standardised variables), that the implied densities anticipated the 2002 fall (they did not, as far as this figure can show: every realised close more than one standard deviation below the mean falls after the longest expiry), or that the moment skewness is robust (it depends on the extrapolated lower tail at every maturity).

**Further limits and notes.**

- Role of the figure (the caption's lead question): do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? A shape comparison only, not a forecast or goodness-of-fit test. "Implied" always means the NN densities e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² of the five maturities, clipped at zero and renormalised.
- τ = 0.123 is shown although Figure 4 excludes it (it fails the 3-vol-point fit criterion there); the caption says so ("shown for completeness"). The five standardised NN densities nearly coincide: over the plotted window the largest pairwise gap between two of them is at most 5.7% of their common peak, whereas the closest of them to N(0,1) is at least 14.5% of that peak away (computed from `data/realised.npz`; `tests/test_numbers_captions.py` pins both).
- Horizon: the realised window (7 Aug 2001 to 1 Nov 2002, 1.25 years) runs 4.4 months past the longest expiry, τ = 0.871 (21 Jun 2002, a Friday). The 221 closes up to that expiry give a 5/50/95% quantile skewness of −0.27 (−0.29 at the model's 4.0% rate; computed with trading-day discounting, like the committed procedure) but a quartile skewness of only −0.02 (−0.48 over the full window): over the option horizon the realised asymmetry is a tail effect, not a body effect. The same window has lag-1 autocorrelation 0.968 and AR(1) effective sample size 3.6; the fall in that window is 34% peak to trough and 26% start to end. All 67 closes more than one standard deviation below the mean fall after the expiry, which 95 closes follow. A horizon-aligned figure would be a one-line change of `extract/realised.py`; it is the user's decision (section 7).
- Discount rate: the realised series is discounted at 4.5% and the model uses 4.0%; at 4.0% the full-window quantile skewness is −0.556 (against −0.553).
- τ = 0.123: the negative sign of the implied curve (−0.161, clipped) is not confirmed by the quotes: their first differences give −0.01 with a resolution interval [−0.09, 0.11] that spans zero, and Figure 4 excludes that maturity.
- τ = 0.200: its 5% quantile lies below its lowest quote (5% quantile minus lowest quote: −20 points, inside the 250-point margin), so its quantile skewness depends slightly on extrapolation. Its value (−0.171) is the most negative of the five. Figure 4 gives 15 points for the unclipped density; this figure's density is clipped and renormalised.
- The longest maturity (τ = 0.871) has three different moment skewnesses, one per integration domain: −0.420 on the full support (K = 100-15000), −0.039 truncated to the trained box (3600 ≤ K ≤ 10000), and −0.084 truncated to its own quoted range (3600-9000). The −0.04 of the earlier notes is the trained-box value. At every maturity the clipped full-support and own-range values differ by at least 0.19, so the dependence on the extrapolated tail is not a feature of the longest maturity alone; the raw (unclipped) column of the table is not uniformly negative: at τ = 0.123 the moment skewness flips sign with the clipping, +0.82 on the raw density against −0.77 on the clipped one (full support).
- "Implied" is the plotted density: clipped at zero and renormalised. The clipped mass is at most 7.51×10⁻⁴ and changes the quantile skewness by at most 2.22×10⁻³; the largest difference between the raw density's quantile skewness and the value of Figure 4 is 2.8×10⁻⁶ (grid effect only).
- The headline statistic is the 5/50/95% quantile skewness, the statistic of Figure 4; the moment skewness is not used (realised: −0.798 with the 4.5% discount rate applied, −0.800 at the model's 4.0%, −0.807 undiscounted).
- Mixture and bandwidth: the natural risk-neutral counterpart of an occupation distribution is a time-mixture of terminal densities (section 7). The kernel density estimate uses Scott's bandwidth (0.316 in standardised units), which assumes i.i.d. data, while the AR(1) effective sample size is 1.2.
- The dotted parts of the implied curves lie outside each maturity's quoted strike range, not outside the global trained box; they are not near-zero density (τ = 0.871 at its lowest quote: 0.07).
- The realised points have lag-1 autocorrelation 0.993, so no statistical comparison is implied.

**Left out of the caption for length (70-225 words).** The horizon-aligned quartile skewness (−0.02), the aligned falls (34% and 26%) and the 4% discount-rate variants (−0.556 full window, −0.29 aligned); the quartile skewness of the full window (−0.48); the moment-skewness table for the other maturities and the trained-box value; the Scott bandwidth and the mixture caveat; the clipped-mass effect on the skewness; and the size of the largest pairwise gap between the five NN densities (at most 5.7% of the peak).

### Figure A1: synthetic benchmark with a known density

- figure: `out/pdf/A1_synth_benchmark.pdf`, `out/png/A1_synth_benchmark.png` (600 dpi), `out/gray/A1_synth_benchmark.png` (150 dpi proof)
- data and metrics: `data/synth_benchmark.npz` (arrays), `data/synth_benchmark.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/synth_benchmark.py` (macros `PFSynth...`; 86 macros of `out/paper_numbers.json` come from `data/synth_benchmark.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/synth_benchmark.py` (stage 1), `render/synth_benchmark.py` (stage 2), `tests/test_synth_benchmark.py`

**Caption (final).**

> Known-density benchmark: the eq. 4.1 local volatility on the 7 August 2001 DAX strike ladder; noise-free prices from a Dupire PDE solve (within 0.037 index points of the fine-grid truth), plus independent Gaussian implied-volatility noise (unrounded). (a) Noise-free and (b) 0.3 vol pt noise, both at τ = 0.373. (b) is the pre-specified realisation (seed 1), which happens to give the largest finite-difference error of the 10 cases at this level (631%; median 269%); NN 0.88% (median 0.93%); triangles: 41 off-scale values. (c) Median relative L¹ error (bars: min–max over 5 maturities × 2 seeds) against noise level, scored on each maturity's quoted range. Raw second differences are more accurate on exact data (0.19% against 1.08%; stencil truncation error) but degrade with noise (111%, 269%, 825%; 77, 138 and 188 of 414 values negative). The NN stays at 0.93–1.63% median (worst 3.55%): the calibration acts as a robust regulariser, not an intrinsically better differentiation method. Its density is not guaranteed non-negative (τ = 0.123: up to 13.2% of points, negative mass up to 1.3×10⁻³).

**Claim supported.** With a known density, the NN density's median relative L¹ error stays at 0.93-1.63% (worst case 3.55%) at every noise level from none to 1.0 vol pt, whereas the raw second difference degrades from 0.19% on exact prices to 825% at 1.0 vol pt.

**Limitation.** The NN calibration acts as a robust regulariser and is not an intrinsically better differentiation method (the raw second difference is more accurate on exact data), its density is not guaranteed non-negative (up to 13.2% of the dense points at τ = 0.123), and the noise here is i.i.d. whereas the DAX prices fail through piecewise-linear structure (Figure 1).

| noise (vol pts) | raw second difference: median % (min-max) | NN density: median % (min-max) | raw second-difference values below zero |
| --- | --- | --- | --- |
| 0 | 0.19 (0.12-0.43) | 1.08 (0.2-1.7) | 0 of 414 |
| 0.1 | 111 (55-210) | 1.01 (0.3-1.4) | 77 of 414 |
| 0.3 | 269 (199-631) | 0.93 (0.4-2.0) | 138 of 414 |
| 1.0 | 825 (530-1738) | 1.63 (0.4-3.6) | 188 of 414 |

**Proposed manuscript sentences.**

1. Figure A1 repeats the density extraction where the density is known: the local volatility of eq. 4.1 on the DAX 7 August strike ladder, with prices from a Dupire PDE solve (within 0.037 index points of the fine-grid truth) perturbed by independent Gaussian implied-volatility noise, unrounded, of 0.1, 0.3 and 1.0 vol pt (5 maturities × 2 seeds per level).
2. On exact data the raw second difference is the more accurate estimator (median relative L¹ error 0.19% against 1.08% for the NN density, the former being the truncation error of the stencil), but its error rises to 111%, 269% and 825% with noise, with 77, 138 and 188 of 414 values negative.
3. The NN density stays between 0.93% and 1.63% (median; worst case 3.55%), so the calibration acts as a robust regulariser of noisy prices and not as an intrinsically better differentiation method; its density is not guaranteed non-negative (up to 13.2% of the dense points at τ = 0.123, negative mass up to 1.3×10⁻³).

**Establishes:** that calibrating a smooth network to noisy prices recovers a known density to a few percent where raw differencing of the same prices fails.

**Does not establish:** that the NN is the more accurate differentiation method on clean data (it is not), that a typical finite-difference error at 0.3 vol pt is as large as the 631% of panel (b) (the median is 269%; panel (b) is the largest of the 10 cases), that noise improves the NN (its median error is roughly flat at 0.93-1.63% and the differences between levels are seed scatter), that the NN density is non-negative, or that the DAX failure mechanism is i.i.d. noise.

**Further limits and notes.**

- Noise model: Gaussian, additive in implied volatility, with a standard deviation equal to the stated level, unrounded, and 2 seeds per level; the injected noise in price has a median RMS of 1.0, 3.0 and 10.2 index points at the three levels.
- Panel (b) is one realisation (seed 1, fixed in advance): the largest finite-difference error of the 10 cases at this noise level, with 41 off-scale values (18 above, 23 below the axis); 29 of its 60 second differences are negative. Its NN error is 0.88%, against a median of 0.93% over the 10 cases at this level: typical.
- The noise-free prices are PDE prices that differ from the fine-grid truth by up to 0.037 index points, about 73 times the DAX rounding bound ε = 0.0005; the stencil's own truncation error on the PDE truth at τ = 0.373 is 0.23%, and the truth changes by 6.2×10⁻⁷ (relative L¹, largest over maturities) when the strike grid is coarsened.
- The NN density is negative only at τ = 0.123: in the worst of the 40 runs 13.2% of the dense points, with a deepest dip of 0.5% of the exact peak and a negative mass of up to 1.3×10⁻³.
- No scenario with piecewise-linear, rounded synthetic prices (the failure mechanism of the DAX prices) is run: it needs new training (section 7).

**Left out of the caption for length (70-225 words).** The injected-noise RMS in price units; the NN error at the other noise levels (the table gives it); the deepest dip of the NN density (0.5% of the peak); and the comparison of the PDE-price error with the DAX rounding bound (73×).

### Figure A2: derivative extraction, automatic differentiation against finite differences

- figure: `out/pdf/A2_extraction_check.pdf`, `out/png/A2_extraction_check.png` (600 dpi), `out/gray/A2_extraction_check.png` (150 dpi proof)
- data and metrics: `data/extraction_check.npz` (arrays), `data/extraction_check.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/extraction_check.py` (macros `PFExt...`; 31 macros of `out/paper_numbers.json` come from `data/extraction_check.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/extraction_check.py` (stage 1), `render/extraction_check.py` (stage 2), `tests/test_extraction_check.py`

**Caption (final).**

> Mean over strikes of |FD<sub>h</sub>−AD|/max AD for the same trained network, where AD is the nested automatic second derivative and FD<sub>h</sub> a central difference of step h. Line: mean over the five maturities; band: their range. Fitted slopes −1.97 (h ≤ 1, 4 points) and +1.90 (h ≥ 200, 3 points) are consistent with float32 round-off ∝ h⁻² and truncation ∝ h² (dashed references). The smallest difference on the step grid, 1.5×10⁻⁴, is at h = 50 (vertical line), which is also the at-the-money strike spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation, so the spikes of Figure 1(b) come from the prices, not from finite differencing as such. This validates only the extraction of ∂²C<sub>NN</sub>/∂K² from the network, not the calibration or the density; the reported densities use automatic differentiation, and Figure 4's digital probability uses a first difference of the network prices.

**Claim supported.** For the trained network, central finite differences of the price converge to the automatic second derivative with fitted log-log slopes −1.97 (h ≤ 1) and +1.90 (h ≥ 200), consistent with float32 round-off ∝ h⁻² and truncation ∝ h², and the smallest mean difference on the step grid (the grid minimum), 1.5×10⁻⁴ of the peak, at h = 50, the at-the-money strike spacing of the quotes (50).

**Limitation.** It is an implementation check of the derivative extraction only: the two slopes rest on 4 and 3 points, and the check says nothing about the calibration or the density.

**Proposed manuscript sentences.**

1. Figure A2 checks the extraction of ∂²C<sub>NN</sub>/∂K² from the trained network: for the same network, the mean over strikes of |FD<sub>h</sub> − AD|/max AD, between a central difference of step h and the nested automatic second derivative, is plotted against h for the 5 maturities (mean line, range band).
2. The difference falls as h⁻² for small steps and rises as h² for large steps (fitted slopes −1.97 on 4 points and +1.90 on 3 points), the signatures of float32 round-off and truncation error, with the smallest difference on the step grid, 1.5×10⁻⁴, at h = 50 (the grid minimum), the at-the-money strike spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation, so the spikes of Figure 1(b) come from the prices, not from finite differencing as such.
3. This validates the implementation of the extraction only; the reported densities use automatic differentiation, and the digital probability of Figure 4 uses a first difference of the network prices.

**Establishes:** that automatic differentiation and finite differences of the same network agree where both are accurate and fail in the expected, understood ways elsewhere, and that finite differencing the smooth network at the quote spacing is harmless.

**Does not establish:** that the calibration or the density is correct (the validation evidence is Figure 2 and Figure A1), that the grid minimum at h = 50 is an optimum (it is the smallest value on the step grid, not a fitted minimum of the difference curve) or that h = 50 is numerically optimal for anything but this finite-difference cross-check, that finite differencing is harmless for the reported probabilities in general (Figure 4 uses one), or that the slopes are precise (fitted on only 4 points for h ≤ 1 and 3 points for h ≥ 200).

**Further limits and notes.**

- Mean difference, in units of the density peak: 25.9 at the smallest step (h = 0.1) and 1.3×10⁻² at the largest (h = 800); at h = 50 the largest single value over maturities and strikes is 2.2×10⁻³ and the per-maturity means span 1.3×10⁻⁴-1.9×10⁻⁴.
- The comparison grid is K = 100-15000; the retained mass of the unclipped density on it is 0.9995-0.9996.
- The grid minimum at h = 50 is the smallest value on the step grid, where float32 round-off and truncation error roughly balance for the smooth network; it is not a fitted optimum (the difference curve may dip lower between neighbouring grid steps). It is not a recommendation for differencing quotes, and it says nothing about the 0.001 reporting precision of the prices, which limits the second differences of Figure 1 separately.
- The grid minimum sits at h = 50, which equals the at-the-money strike spacing of the quotes (50 index points); this link to Figure 1 is what lets the caption say that the spikes of Figure 1(b) come from the prices.

**Left out of the caption for length (70-225 words).** The per-maturity spread of the minimum (1.3×10⁻⁴-1.9×10⁻⁴) and its largest single value (2.2×10⁻³); the mean difference at the two ends of the step range; the comparison grid and its retained mass.

## 3. Regeneration

```
cd Synthetic_Data_Tensorflow_Advanced
python -m paper_figures.build_all             # renders the 7 figures from data/, numbers, booklet, gray proofs, this file
python -m paper_figures.build_all --check     # builds twice into temp copies and compares sha256 (pdf, png, data, booklet)
python -m paper_figures.build_all --extract   # also re-runs the stage-1 extractors (frozen models needed, see below)
python -m pytest -q paper_figures/tests
```

Models are needed **only** for `--extract`: the frozen DAX network `nbexpk7` through `FWD_MODELS` (folder that contains `nbexpk7/`), and the synthetic runs of Figure A1 through `FIG1_RUNS`, restored from the HPC folder `~/LocalVolatility-experiments/density_sweep_20260924/runs` (NTU HPC) and verified against the hashes in `provenance/model_integrity_fig1_hpc.json`. `build_all.py --extract` refuses, with the missing path, if either is absent or altered. Rendering, the numbers, the booklet and the proofs need only `data/`.

Environment (provenance/build_env.json):

| item (provenance/build_env.json) | pinned value |
| --- | --- |
| python | 3.12.7 |
| platform | macOS-15.7.7-arm64-arm-64bit |
| numpy / scipy / matplotlib | 2.4.4 / 1.17.1 / 3.10.8 |
| tensorflow (extraction only) | 2.19.0 |
| pdflatex | pdfTeX 3.141592653-2.6-1.40.27 (TeX Live 2025) |
| matplotlib fonts (sha256 prefix) | DejaVuSans.ttf `3fdf69cabf...`, cmb10.ttf `074497b50c...`, cmex10.ttf `af28f0c170...`, cmmi10.ttf `3092965b88...`, cmr10.ttf `4dd9761b05...`, cmsy10.ttf `bb226ed932...` |

Outputs: `out/pdf`, `out/png` (figures), `out/gray` (150 dpi grayscale proofs), `out/paper_numbers.tex` and `.json`, `out/forward_density_figures.pdf`, and this file.

## 4. Provenance

**Sources.** The figures use (i) the merge of the realised-skew branch (`pubfig_realised_*`) into this paper-figure branch, (ii) unmodified snapshots of the two uncommitted worktrees that hold the self-consistency inputs (Figure 2) and the implied-volatility and Black-Scholes inputs (Figures 3 and 4), copied under `provenance/snapshots` with sha256 hashes in `provenance/PROVENANCE.json` (copy, never move; working-tree bytes authoritative; staged and unstaged patches saved), and (iii) the pinned caches of this branch.

| source | used for | worktree branch @ head | copied unmodified | uncommitted state |
| --- | --- | --- | --- | --- |
| `selfconsistency_W1` | Paper Figure 2 (NN density vs simulated local-vol terminal law) | `claude/nn-d2-diagnostic-redesign-fe4ce1` @ `8b475c6` | 12 files, 4,000,193 bytes | 1 uncommitted path(s); nothing staged; unstaged changes saved as a patch |
| `ivbs_W2` | Paper Figures 3-4 (density-reconstructed IV smile; Black-Scholes benchmark) | `claude/forward-density-analyses-11678e` @ `8b475c6` | 26 files, 4,203,227 bytes | 12 uncommitted path(s); staged changes saved as a patch; unstaged changes saved as a patch |
| pinned caches (this branch) | pub3/fig1_data.npz, fig2_data.npz, fig3_data.npz | branch `claude/forward-density-validation-figs-d4c052` @ `a42b3f5` (head before the snapshot import; includes the realised-skew merge) | 3 files, sha256 pinned | pinned by sha256; re-hashed by prov.check_w0_caches() |

**Deviations from the plan** (`provenance/PROVENANCE_ADDENDUM.json`):

| id | topic (PROVENANCE_ADDENDUM.json) | in plain words |
| --- | --- | --- |
| D1 | shared dependency d2surface.py not hash-identical | A shared helper, d2surface.py, is not hash-identical: the copies in the two snapshots are identical to each other and differ from this branch's copy only in a comment reworded by main commit 54d7de9 ("Make np.trapz calls numpy-2 safe"); the syntax trees are identical.  forward_test.py and pubstyle.py are hash-identical. |
| D2 | W1 git index stat-cache refresh | While the first snapshot was taken, a read-only `git status` (without --no-optional-locks) let git refresh that worktree's index stat cache.  Verified afterwards: index equal to HEAD, nothing staged, status unchanged, working tree untouched; the other worktree's index was not rewritten; snapshot_sources.py now passes --no-optional-locks. |
| D3 | synthetic A1 models were Dropbox online-only placeholders | The synthetic A1 models in the main checkout were Dropbox online-only placeholders (56 empty files), so the first integrity baseline recorded empty-file hashes.  The original HPC training outputs were copied to a session-local cache outside Dropbox, verified file by file against sha256sum run on the HPC, and recorded as `model_integrity_fig1_hpc.json` before any inference; the A1 extractor checks it before and after inference.  The cached figure data (generated 2026-09-25, when those files were real copies) is linked to the HPC-verified weights by the s0.001 reproduction guard, which is bit-identical. |

**Deviations and disclosures (R2).**

- **Figure 2(a) now plots the 16-run mean with two bands:** the light band is ±2 s.d., the sampling variability of a single run (the empirical sampling-variability band), and the dark band is ±2 s.e., the sampling error of the mean. Earlier drafts plotted the seed-42 production run, whose largest gap from the NN density is 2.48% of the peak at τ = 0.373; the 16-run mean's is at most 0.79%, the value the caption quotes.
- **Benchmark volatility.** The Black-Scholes benchmark of Figure 4 uses the market at-the-money-forward implied volatility (two-point interpolation in log-moneyness), not the network's; the network's is 0.06-0.84 vol points higher.
- **Digital probability by finite difference.** The probability Q(S<sub>T</sub> < 0.8 F<sub>T</sub>) of Figure 4 is a central difference (step h = 10 index points) of the cached float32 network prices, not automatic differentiation; the steps h = 5, 10, 20 agree to 6.2×10⁻⁵.
- **Discount rate.** The realised series of Figure 5 is discounted at 4.5%; the model uses 4.0%, and at 4.0% the full-window quantile skewness is −0.556 (against −0.553 at 4.5%).
- **Horizon.** The realised window runs 4.4 months past the longest expiry; the 221 closes up to the expiry give −0.27, and every close more than one standard deviation below the mean falls after it (see section 7).
- **Clipping.** Route A, the NN density, is clipped at zero and renormalised in Figures 2 and 5; Figures 1, 3 and 4 use the raw, unclipped density.
- **Figure 4(b) connector.** The dotted connector between the excluded τ = 0.123 point and the τ = 0.200 point was removed.
- **Figure 4(a) hatching and the quote-based cross-checks.** In R2 panel (a) was dotted beyond x ≈ 0.21; since R3 that wing, the start of the Figure 3 upside shortfall, is hatched and the NN line is solid throughout, so that dotting means only "outside the quoted or trained strike range" (section 5). The caption adds the model-free brackets of the probability from first differences of the quotes (panel (b)) and the skewness from first differences of the quotes (defined at τ = 0.123, 0.373 and 0.603; only an upper bound at τ = 0.200 and 0.871).
- **Notation.** τ labels maturities; T appears only in S<sub>T</sub>, F<sub>T</sub> and e<sup>rT</sup>, and "T = τ" is stated once, in the Figure 4 caption.
- **Static no-arbitrage.** The network violates static no-arbitrage in the far extrapolated left tail: its implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is slightly negative (down to −3.0×10⁻⁴, at strikes below the quoted strikes). Because C − (S<sub>0</sub> − K e<sup>−rτ</sup>) = e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk, this puts 3 τ = 0.123 prices (K = 3800-4000) below the lower bound S<sub>0</sub> − K e<sup>−rτ</sup>, by 0.13-0.30 index points; those prices have no implied volatility (Figure 3).
- **The 217 prices are reported prices, not quotes in the tick sense.** They are reported to 0.001 index points (prices as small as 0.001 occur; 6 of the 217 are 0.01 or less). Long runs are collinear to within that reporting step: 8 consecutive prices at the money at τ = 0.373 (K = 5850-6200, whose increments alternate between 21.724 and 21.725), and shorter runs on the far upside at τ = 0.123. This is consistent with interpolated or settlement prices. The rounding bound ε = 0.0005 therefore covers rounding only and is a lower bound on the price uncertainty.
- **Thresholds.** The 250-point support margin (line 40) and the 3-vol-point fit tolerance (line 43) are constants of the W2 analysis code `pub_ivbs_analysis.py`. That code was never committed (it is staged-added in the W2 worktree), and it already listed τ = 0.123 as an expected failure (`expected_failed_taus`), so "predefined" cannot be verified from git history. The user's footnote wording ("predefined") is retained verbatim; this is flagged for the user.
- **Revision R3, appearance (after the second cold reader).** Figure 4(a): the upside-shortfall wing is hatched and the NN line is solid throughout. Figure 4(b): a bracket shows the model-free quote bracket of the probability at every maturity (black, grey for the excluded τ = 0.123; a bar with caps, a short tick where it collapses to a point, an arrow where only an upper bound exists). Figure 2: the strip legend labels both bands. Figure 3: the legend says "reconstructed" for the calls and for the difference to the NN. Figure 1: the legend names the NN density. Figure A2: the vertical line is the "grid minimum".
- **Naming (R3).** One name for e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K²: "NN density", in the captions, the legends and this file. "Recovered density" and "price-curvature density" are no longer used, except in the quoted old text of sections 6 and 8; "implied" in Figure 5 refers to the NN densities.
- **Figure 2 model (R3).** The caption now defines the model: the local-volatility network η is trained jointly with the price network through the Dupire-equation residual (a soft loss).

**No retraining.** Nothing in the package trains, compiles or saves a model; the extractors load frozen weights and evaluate them.

| check | evidence | result |
| --- | --- | --- |
| nbexpk7 weights and metadata (evaluated for F1; the F2 simulation records the same three hashes) | sha256 recorded before any evaluation (`model_integrity_baseline.json`) and re-checked after the F1 inference (`data/dax_rawfd.json`, status `ok` before and `ok` after): `NN_phi_final.keras` `72f94a0754a2a07e...`, `NN_eta_final.keras` `dad28bf4cce30f9c...`, `metadata.json` `c1d58be9b62f273d...` | unchanged |
| synthetic A1 model tree (56 files, restored HPC copy) | tree sha256 `54c64ae49b2218d7...` equals the baseline `model_integrity_fig1_hpc.json` before (`ok`, 56 files) and after (`ok`, 56 files) the inference | unchanged |
| static no-training guard | `prov.static_no_training_guard()` scans 38 source files of the package (snapshots and tests excluded) for Keras entry points that fit, compile, optimise, apply gradients, or save a model or its weights | no hit |
| inference-only evaluations | F1: 1 (price curve of nbexpk7 at tau = 0.373, 1281 strikes, reproducing the cached quote prices).  A1: 3 (`s0.000_seed1` panel (a), `s0.003_seed1` panel (b), `s0.001_seed1` reproduction guard against the cache: bit-identical, max |difference| 0).  A1's three evaluations were run twice (the initial extraction, and a re-extraction after the baseline file's path field was blanked), both times bit-identical to the cache.  Total: 4 distinct evaluations. | inference only |

## 5. Role table and style deviations

| role | meaning | appearance (style.py) | used in Figure(s) |
| --- | --- | --- | --- |
| `nn` | NN route (automatic differentiation): NN density, NN price surface, curves derived from the network | `#1f4e8c`, solid, 1.3 pt | 1, 2, 3, 4, A1 |
| `nn_halo` | light underlay when the NN curve overlays the exact density | `#a9c1e3`, solid, 3.2 pt | (not used in the final set) |
| `raw_fd` | raw second differences of the quotes (markers) | `#D55E00`, diamond markers | 1, A1 |
| `raw_fd_faded` | the same, faded: within rounding bound of zero | `#D55E00`, diamond markers, alpha 0.3 | 1 |
| `market` | market quotes | black, circle markers | 1, 3 |
| `truth` | exact density / exact reference | black, solid, 0.9 pt | A1 |
| `lv_sim` | simulated local-volatility model (Figure 2); deviation S2 | black, dashed, 1.0 pt | 2 |
| `band` | grey bands: sampling variability (Figure 2: light, +-2 s.d. of a single run; dark, +-2 s.e. of the 16-run mean) or range over maturities (Figure A2) | `#d9d9d9`, filled span | 2, A2 |
| `bs` | Black-Scholes benchmark | `#7f7f7f`, dashed, 1.1 pt | 4, A2 |
| `realised` | realised DAX distribution | black, 1.5 pt | 5 |
| `zero` | zero line | `#9a9a9a`, 0.5 pt | 1, 2, 3, 4, A1 |
| `shade` | shading: outside the quoted / trained strike range | `#efefef`, filled span | 1, 2 |
| `excluded` | excluded maturity (open marker) | open circle markers | 4 |
| `ref_slope` | reference slopes proportional to h^2 and h^-2 | `#9a9a9a`, short dashes, 0.8 pt | A2 |
| `metric` | non-density error metric (Figure 2b, Figure A2) | black, 1.1 pt | 2, A2 |
| `gauss_ref` | N(0,1) reference in standardised coordinates; deviation S1 | `#7f7f7f`, dash-dot, 0.8 pt | 5 |

- **S1:** the N(0,1) reference is grey dash-dot, not dashed, so that it is not read as the Black-Scholes benchmark (grey dashed).
- **S2:** the local-volatility simulation is black dashed (the plan said dark grey), for grayscale separation from the blue NN line.
- **S3:** Figure 2 is 7.0 × 3.2 in (the manifest value), taller than the 2.6-2.7 in of Figures 1, 4 and A1, because the difference strip below panel (a) needs the height.
- **Dotted** means one thing only: "outside the quoted or trained strike range" (the NN density in Figures 1 and 2 outside the quoted or trained strikes, the implied curves of Figure 5 outside each maturity's quoted strikes); the light shading marks the same region. Style note S4, which let dotted also mean the calibration-misfit wing of Figure 4(a), is retired: that wing is hatched since R3, with the NN line solid. Maturities in Figure 5 use the Blues ramp of `style.tau_colors`.
- **Hatching** has two meanings in two figures, with two different patterns (read from `render/ivsmile.py` and `render/bsbench.py`):

| where | hatch (render/*.py) | meaning |
| --- | --- | --- |
| Figure 3, panels at tau = 0.123 (legend: "price below discounted intrinsic value (no implied vol)") | `////` (diagonal lines) | the 3 quotes (K = 3800-4000) whose reconstructed price lies below discounted intrinsic value, so that no implied volatility is defined |
| Figure 4, panel (a) (legend: "quoted strikes, NN >= 33% below market") | `\\\\` (back-diagonal lines) | the quoted strikes from x ≈ 0.21 (K = 7200) on, where the network prices calls 33-99% below the market; the NN line stays solid |

- **Naming convention:** the density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² is the "NN density" everywhere (captions, legends, this file); the digital probability is "NN" or "NN digital"; calls obtained by integrating the NN density back to prices are "reconstructed".

## 6. Old claims, captions and deck text that must be revised

Copied from the integration brief, organised by source file. **[open]** marks items the docs agent found that are not yet edited; **[fixed]** marks items it has corrected. Check the file before editing: the documentation files are being revised in parallel.

### Canonical deck (`presentation/journal_forward_density.tex` at main 9a679cb)

- Fig 2 caption: "prices are rounded to the nearest 0.01" → reported to 0.001 (a reporting step, not a quotation grid). "the second difference is dominated by where the rounding happens to put a kink" → the kinks come from piecewise-linear quotes. "goes negative at 36 of 207 … a negative probability density" → none exceeds the precision bound.
- Figs 3-4 and the closing bullet "It survives the checks that matter: extraction correct to … with both theoretical error exponents recovered" → an implementation check only (now Figure A2); the validation evidence is Figure 2 plus Figure A1.
- Fig 4: "licenses reading the minimum at h = 50 as numerically optimal rather than tuned" → only for the finite-difference cross-check.
- The Fig 6 self-consistency caveat ("2.5% wider; refining 8× closes only 35%") and any "KS ≤ 0.0047 across all five maturities" / within-noise wording → replaced by the multi-seed result (Figure 2).
- L150 "active call quotes" → all 217 calls were used (no Active filter).
- Fig 5 realised: skewness −0.75 (quantile-sample) conflicts with −0.77 (quadrature) → now the 5/50/95% quantile skewness; "same direction" → sign only.
- The appendix "51%" claim (a whole-grid out_of_2sd statistic) → drop.
- The old evolution figure (deck Fig 1) is no longer part of the paper set.

### W2 extended deck and `FORWARD_DENSITY_IV_BS.md` (snapshots in `provenance/`; never edit them)

- Fig 7 "upside systematically under-priced" → the τ = 0.123 upside error has the opposite sign.
- "a tiny price miss at near-zero vega" → genuine under-pricing, amplified in implied volatility by low vega.
- The Fig 8 caption overflows its slide.
- "Bowley" → 5/50/95% quantile skewness.
- Deck Fig 7/8 → paper Figure 3/4.
- The ±250 support margin must be stated explicitly.

### `PUBFIG_REALISED.md`

- "quoted strike range" was the global trained box.
- The dotted parts are not near-zero density (τ = 0.871 at K = 3600: g ≈ 0.07).
- Docstrings say "RAW f / linear interpolation", but the plotted g is clipped and renormalised.
- "Figure X" → Figure 5.
- Moment against quantile skewness.
- The negative excursions span K = 137.5-1995 over all maturities.
- **[open]** `pubfig_realised_compute.py`: the module docstring still says the Q curve uses the "RAW (unclipped) density"; the new corrections header of `PUBFIG_REALISED.md` notes the error.

### `docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`

- "approximately 200 quotes" → 217 call quotes.
- "rounded to the nearest 0.01" → quoted to 0.001 index point.
- "6-25% negative" → 36 of 207 interior raw-FD estimates are slightly negative, but none exceeds the bound induced by the reporting precision of the prices.
- Old figure references → the final numbering.
- **[open]** The roadmap (about line 28) and Section 7 are still built around the old deck's three checks (extraction, self-consistency, realised); they do not cover Figures 3, 4 or A1.
- **[open]** Section 7.1, "Away from the money the residual sits at the roundoff floor…", describes the old deck Fig 3 residual strip, which is not in the final Figure A2.
- **[open]** Section 7.2: "Their disagreement is a direct, quantitative readout of how close f<sub>dup</sub> actually got to zero — which is precisely what the Kolmogorov–Smirnov distance between the two densities … is measuring" contradicts the Figure 2 caption ("KS is not a direct measure of the Dupire-equation residual": the KS distance also carries Euler time-discretisation error and Monte Carlo noise). Left unedited: the second half of that paragraph ("close agreement at every maturity, with a small residual at τ = 0.123 resolved above the Monte Carlo sampling reference") is dictated by the user, so the contradiction is listed here for the user's decision.
- **[open]** Section 7.3's hypothetical "left-skewed by a similar order of magnitude" conflicts with the final Figure 5: realised quantile skewness −0.553 against −0.148 to −0.171 implied, a factor of about 3.4 (itself an artefact of the window, and not used in Figure 5).
- **[open]** "the deck it supports" (about line 114).

### `docs/DAX_ANALYSIS.md`

- "11-slide result"; table rows pointing to old figure files; "KS ≤ 0.0047".
- **[fixed]** Figure 5 now reads "negatively asymmetric — the sign is the only thing shared"; Figure A2 now reads "1.5e-4 of peak on average (2.2e-3 at worst) at h = 50; exponents −1.97/+1.90".

### `density_validation/README.md`

- Old numbering (synthetic = Figure 1, DAX = Figure 2, extraction = Figure 3), and "primary evidence, main text" for the synthetic figure → Appendix Figure A1.
- **[open]** Relabelled to the final numbering but keeps its section order (A1, 1, A2).

### `pub_captions.py`

- `\FDoursSkewLo` = −0.75 against −0.77.

### Development scripts

- **[open]** `pub_evolution.py`, `pub_extraction.py`, `pub_quotes.py` and `pub_consistency.py` still carry "(deck numbering)" figure numbers in their docstrings.

### Earlier drafts of this figure set (captions, `FIGURES.md`, deck)

Each entry names where the claim appeared and its replacement.

- "τ = 0.200 is borderline" (earlier Figure 2 caption and `FIGURES.md`: "sits at the reference's upper edge") → per run it exceeds the reference: 7 of 16 runs above the 95th percentile, run mean 0.0045 against reference mean 0.0031.
- "the two curves differ by at most 0.8%" (earlier Figure 2 caption) → true for the 16-run mean (at most 0.79%), not for the plotted seed-42 curve (2.48%); fixed by plotting the mean.
- "beyond K = 8200, at tiny prices" (earlier Figure 3 caption and `FIGURES.md`) → the shortfall starts well below K = 8200: from K = 7200 at τ = 0.373, with NN prices 33 to 99% below the market.
- "matched ATM volatility" (earlier Figure 4 caption: "matched at-the-money-forward implied volatility") → it is the market at-the-money-forward implied volatility (two-point interpolation), not the network's.
- "wherever the smile is fitted" (earlier `FIGURES.md`, Figure 4 "Establishes") → τ = 0.2 is an extrapolation and the 95% quantile lies in the misfit wing.
- "about 3.4 times smaller in magnitude" (earlier `FIGURES.md`, Figure 5) → an artefact of the window; deleted.
- "the longest-maturity moment skewness depends partly on the extrapolated lower tail" (earlier Figure 5 caption) → it depends on it at every maturity (see the table of Figure 5).
- "the step h matters only for this cross-check" (earlier Figure A2 caption) → Figure 4's digital probability also uses a finite difference (step h = 10).
- "quoted to 0.001" / "quotation step" (earlier captions, `FIGURES.md` and the derivation document) → the prices are reported to 0.001; the rounding bound is a lower bound on the uncertainty. The derivation-document replacement "quoted to 0.001 index point" was dictated by the user, so it is kept; the suggestion "reported to 0.001 index points" is listed for the user's decision.
- "Ground-truth accuracy: Figure A1" (earlier Figure 1 caption) → Figure A1 tests i.i.d. implied-volatility noise, not piecewise-linear prices.
- "NN density: nowhere negative inside the quoted strikes", with nothing about the extrapolated tail (earlier Figure 1 caption) → the static-arbitrage disclosure of section 4 is now added.
- "the grey band, ±2 standard deviations across the runs" (earlier `FIGURES.md`, Figure 2 sentence 2) → two bands: the light band ±2 s.d. of a single run, the dark band ±2 s.e. of the 16-run mean.
- "lies inside the Monte Carlo sampling reference at τ = 0.373, 0.603 and 0.871, at its upper edge at τ = 0.200" (earlier `FIGURES.md`, Figure 2 sentence 3) → per-run statements: 15 of 16 runs above the 95th percentile at τ = 0.123, 7 at τ = 0.200, and at τ ≥ 0.373 no difference clearly resolved in single runs.
- "median NN error 0.9-1.6%" (earlier Figure A1 caption and `FIGURES.md`, one decimal) → 0.93-1.63%: one decimal understates the upper end of the range.
- "exact Dupire-PDE prices" (earlier Figure A1 caption) → PDE prices within 0.037 index points of the fine-grid truth, about 73 times the DAX rounding bound; the noise-free case is exact only to that level.
- "exceeds the predefined 3-vol-point tolerance" (earlier Figure 4 caption and `FIGURES.md`) → "above the 3-vol-point tolerance"; "predefined" stays only in the user's verbatim footnote and is flagged in section 4.

## 7. Limitations and out-of-scope follow-ups

Not done (no retraining and no model evaluation in this round):

- Seed or ensemble bands for the network: every figure uses one trained network.
- An SVI or spline price-surface baseline against the NN.
- The local-volatility surface σ<sub>loc</sub> itself, which these figures never show.
- An A1 scenario with piecewise-linear, rounded synthetic prices (the failure mechanism of the DAX prices); it needs new training, so it is out of scope.
- A DAX-like synthetic density.
- Moving Figure 5 to the appendix, or choosing its window otherwise (the cold reader found its role unclear; the caption now leads with its question and states its limits): a user decision.
- A hollow marker for the extrapolated τ = 0.2 point of Figure 4(b): rejected by a user decision (the filled marker with the † footnote stays).
- A horizon-aligned Figure 5: closes up to the last expiry, n = 221, quantile skewness −0.27. This is a one-line change in `extract/realised.py` if the user prefers it; it is the user's decision.
- A resampling-based KS reference for Figure 2: random 40,000-path subsets. The i.i.d. Kolmogorov reference for 40,000 paths (median 0.0041, 95th percentile 0.0068; `reference_iid` in `data/selfconsistency.json`) would put every run mean below its 95th percentile. The empirical leave-one-out reference is used because it reflects the antithetic sampling actually used.
- An extrapolation constraint that enforces static no-arbitrage in the network's far tails.
- The natural risk-neutral counterpart of an occupation distribution: a time-mixture of terminal densities.
- Scott's KDE bandwidth for the realised density assumes i.i.d. data, while the AR(1) effective sample size is 1.2 for 316 closes.

## 8. Referee findings: closure table (R2)

One row per finding of the hostile referee (1-25) and per main item of the two cold readers (R2 and R3). Where a resolution depended on a boolean of a figure agent, the outcome actually used is stated in the row. Numbers are macros, resolved from `data/*.json`; the retired wordings are quoted here on purpose.

### Hostile referee

| # | Severity | Finding | Resolution | Where |
|---|---|---|---|---|
| 1 | critical | F5 realised window runs past every implied horizon | Committed window kept: the brief forbids changing results. The caption says the window runs 4.4 months past the longest expiry (21 Jun 2002), that every close more than one s.d. below the mean falls after it (outcome used: true, all 67 of 67), and that closes up to the expiry give −0.27. "About 3.4 times" is deleted. The horizon-aligned variant is a user decision (section 7). | F5 caption; FIGURES F5; section 4; section 7; `PFRealisedAligned*`, `PFRealisedMonthsPast`, `PFRealisedZlow*` |
| 2 | major | F2(a) plots seed 42 but the caption quotes the 16-run mean | Plots the 16-run mean, with two empirical sampling-variability bands: ±2 s.d. of single runs (light) and ±2 s.e. of the mean (dark). The caption states the largest difference (at most 0.79% of the peak) and the share of the window outside the dark band (over 25%). | `render/selfconsistency.py`; F2 caption; `PFSelfBandSePct`, `PFXSelfBandSePct`, `PFSelfFracOutsidePct` |
| 3 | major | F2(b) inference mixes the mean with single-run reference values; "τ = 0.2 borderline" | Per-run statements: τ = 0.123 (15 of 16 above the 95th percentile); τ = 0.200 (7 of 16; run mean 0.0045 against reference mean 0.0031); τ ≥ 0.373 not clearly resolved per run (outcome used: 4, 1 and 3 of 16 runs above the 95th percentile, Welch t = 1.8, 1.0, 0.9; 1, 1 and 2 runs above the reference maximum; no significance is claimed). Pooled differences are suggested ("suggests a small systematic difference"), not "resolved", at every τ, because the comparison with the 1/√16-scaled reference (1.2-3.2 times) is orientation-only. The clipping contribution is quantified (at most 3.5×10⁻⁴). "borderline" is forbidden. | F2 caption; FIGURES F2; `PFSelfRefMean*`, `PFSelfWelch*`, `PFSelfPooledRatio*`, `PFSelfClipShiftMax` |
| 4 | major | F2(b) reference undefined; verdict depends on its construction | The caption defines the reference: each run against the pool of the other 15, antithetic paths; boxes span median to 95th percentile, ticks mark means. FIGURES reports the runs above the reference maximum (11/1/1/1/2) and the i.i.d. Kolmogorov-reference sensitivity (every run mean below 0.0068). A resampling reference is listed in section 7. | F2 caption; FIGURES F2; section 7; `PFSelfAboveMax*` |
| 5 | major | NN violates static no-arbitrage in the extrapolated tail; undisclosed | F1 caption: the implied distribution function dips below zero outside the quotes. F3 caption: the three prices violate static no-arbitrage; Q falls as low as −3.0×10⁻⁴ below K ≈ 3400. FIGURES F3 gives the mechanism formula. Also disclosed in section 4. F4 states an effect bound (3.0×10⁻⁴, about 1/17 of the smallest accepted difference). | F1, F3 captions; FIGURES F3; section 4; `PFIvsArb*`, `PFBsbArbBound` |
| 6 | major | Price data mis-described ("quoted to 0.001", "quotation step") | Captions now say "reporting step" and "rounding bound ... covers rounding only". Collinearity is disclosed (F1 caption, section 4): "collinear to rounding", largest deviation 0.0003, no exactly zero second difference. "quotation step" is forbidden. The derivation document keeps the user-dictated "quoted to 0.001 index point"; "reported to 0.001" is listed as a suggestion in section 6. | F1 caption; section 4; section 6 |
| 7 | major | F3 upside misfit understated | F3 caption covers three cases: τ = 0.373, from K = 7200 (x ≈ 0.21), 33-99% below the market; τ = 0.871, from K = 8400; τ = 0.123, opposite sign on market prices of at most 0.24. | F3 caption; `PFIvsShort*`, `PFIvsFarUp*` |
| 8 | major | F4 quantile skewness not free of the misfit wing | Adds a quote-based first-difference skewness cross-check (outcome used: all three booleans true, for the defined maturities at τ ≥ 0.373, with upper bounds at τ ≥ 0.373, and with upper bounds at every accepted maturity, so the caption says the same negative sign at every accepted maturity, as upper bounds at τ = 0.2 and 0.871). FIGURES gives the logic of the upper bounds. FIGURES gives the x95 positions (0.18/0.23/0.27) and the table of the quote-based skewness. Panel (a) marks the wing from x ≈ 0.21 (dotted in R2, hatched since R3). | F4 caption; FIGURES F4; `PFBsbQskewQuote*`, `PFBsbXqnf*`, `PFBsbXdotC` |
| 9 | major | τ = 0.200 point is pure extrapolation | Caption: "at τ = 0.2† it rests on extrapolation". The footnote stays verbatim and the filled marker is kept (user decision). FIGURES gives the quotes' first-difference Q at K = 4850 (7.0%) against the network (5.9%) and the 5% quantile K = 4785. | F4 caption; FIGURES F4 |
| 10 | major | Black-Scholes uses the market ATM vol; τ = 0.871 claim | Caption says "market at-the-money-forward implied volatility" and gives the τ = 0.871 excess as a 0.4-vol-point equivalent. FIGURES gives the vol-point equivalents at every accepted τ (10.6, 3.5, 1.5, 0.4) and the network-vs-market ATM gap (0.06-0.84). | F4 caption; FIGURES F4; section 4; `PFBsbExcessVol*`, `PFBsbSigmaGap*` |
| 11 | major | F5 moment-skew sentence wrong scope; nonexistent "supporting table" | Caption: moment skewness (not used) depends on the extrapolated lower tail at every maturity (outcome used: true, the smallest full-minus-quoted gap is 0.19, above the 0.1 threshold). FIGURES has the per-τ table (clipped full support, trained box, quoted range; raw), labelled "clipped". | F5 caption; FIGURES F5; `PFRealisedMom*` |
| 12 | major | F1 "Ground-truth accuracy: Figure A1" overreaches | Caption: "Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices". Section 7 lists the piecewise-linear A1 scenario (needs training; out of scope). | F1 caption; section 7 |
| 13 | minor | F1 pooled within-bound count hides maturity dependence | Caption gives per-τ counts (30 of 60 here; 33 of 56 to 6 of 31). Wording changed to "unresolved sign". ε in index points. Choice of τ explained: widest range, lowest RMS misfit (outcome used: both booleans true). | F1 caption; `PFDaxWithin*`, `PFDaxInterior*` |
| 14 | minor | F4 digital is a finite difference; A2 says the step matters only for its cross-check | F4 caption says "(central difference)". The A2 caption notes the F4 digital. FIGURES uses h = 10, with h = 5-20 agreeing to 6.2×10⁻⁵. | F4, A2 captions; FIGURES F4 |
| 15 | minor | BS skew range includes the excluded τ | Ranges now cover accepted τ only (−0.17 to −0.15; 0.07 to 0.17). | F4 caption; `PFBsbQskewBsAcc*`, `PFBsbQskewRecAcc*` |
| 16 | minor | F4 and F5 skew ranges differ | F4 is labelled "unclipped" and F5 "clipped"; FIGURES explains the difference (−0.1463 to −0.1693 against −0.148 to −0.171, the same two decimals). | F4, F5 captions; FIGURES |
| 17 | minor | F4(b) connector, y-axis units, mixed notation | Connector removed; y axis in %; τ for labels, T only in S<sub>T</sub>, F<sub>T</sub> and e<sup>rT</sup>, with "T = τ" stated once. | `render/bsbench.py`; F4 caption |
| 18 | minor | F5 discount rate, mixture design, KDE bandwidth | Caption: "discounted at 4.5%". FIGURES: at 4.0% the full-window quantile skewness is −0.556. Mixture and Scott-bandwidth caveats go in section 7. | F5 caption; FIGURES F5; section 7 |
| 19 | minor | F3 panel letters, legend glyphs, "intrinsic" wording | Panel labels carry τ; legend split by row with distinct glyphs; "discounted intrinsic value" used in both legend and caption. | `render/ivsmile.py`; F3 caption |
| 20 | minor | A1 range rounding understates the upper bound | NN median range shown with 2 decimals (0.93-1.63%). | A1 caption; `caption_extras.py` (`PFXSynthNNMed*`) |
| 21 | minor | A1 description (noise model, price deviation, (b) NN typicality, NN negativity, seeds) | Caption covers PDE prices within 0.037 of the truth (rounded up: the largest gap is 0.0363, which exceeds the nearest-rounded 0.036, so "within" that value would be false), independent unrounded Gaussian implied-vol noise, (b) NN 0.88% (median 0.93%), NN negativity at τ = 0.123 (up to 13.2% of points), and seed 1. | A1 caption; FIGURES A1 |
| 22 | minor | F2 wording (clipping, kernel, ladder) | Caption: "clipped at zero, renormalised"; "same Gaussian smoothing"; single runs. FIGURES gives the bandwidth (109) and the ladder margin (0.5 s.d.). | F2 caption; FIGURES F2 |
| 23 | minor | "predefined" unverifiable | Removed from the tolerance. Kept in the user's verbatim footnote and flagged (section 4, final report). Tolerance-robust interval [0.6, 4.1) added to FIGURES. | F4 caption; section 4; `PFBsbTolRobust*` |
| 24 | minor | FIGURES.md internal inconsistencies | Fixed, in the figure sections of this file: (a) the Figure 2 "left out" list no longer names the reference definition, the antithetic paths and the single-run ladder, which the caption now carries; (b) the 5% quantile at τ = 0.2 is given as 15 points below the lowest quote (unclipped, Figure 4) and −20 points (clipped, Figure 5), each labelled; (c) the Figure 2 sentences about one grey band and a mean KS "inside" the reference are replaced by two bands and per-run statements; (d) Figure 4 "wherever the smile is fitted" is replaced by "where the threshold lies inside the quoted strikes" and the market volatility; (e) the F4 and F5 skewness ranges are labelled unclipped and clipped; (f) "at most 0.8%" is replaced by the upper bound 0.79%; (g) "quoted prices", "quote-precision bound" and "ground truth" in Figure 1 are replaced by "reported prices", "rounding bound" and "known truth"; (h) "beyond K = 8200, at tiny prices" in Figure 3 is replaced by the shortfall from K = 7200, where the market price is 7.6; (i) the table the Figure 5 caption called "supporting" is now the per-maturity table above it, and the caption no longer refers to it; (j) "inside the predefined 250-point support margin" no longer appears in the prose, only in the user's footnote; (k) the caption-budget sentence and the "left out" headings state the current word budget. | FIGURES sections 2 and 4 |
| 25 | minor | Sections 4 and 6 incomplete | Extended: section 4 gains the R2 disclosures; section 6 gains the "Earlier drafts" list and the open items of the docs agent; section 7 is new; section 8 is this table. | FIGURES sections 4, 6, 7, 8 |

### Cold reader

| Item | Resolution |
|---|---|
| F2 legend inside the shaded block; reference construction unclear; "residual"/"uncoupled" jargon; network not named | Legend moved; reference defined; "difference" and "single runs" used; "learned local-volatility model" named |
| F3 glyph collisions; hatch label; RMSE scope | Distinct glyphs; hatch label added; RMSE "pooled over all five maturities" |
| F4 tail misfit, connector, dagger, legend label, skew range, notation | Dotted tail (hatched since R3); connector removed; dagger moved; "Recovered (digital identity)" (now "NN (digital identity)"); τ ≥ 0.2 ranges; notation |
| F5 framing | Leads with "A shape comparison only"; horizon disclosed; no "supporting table" |
| F1 framing | NN described as one smooth estimate consistent with the prices; ε units; h<sub>1</sub>, h<sub>2</sub> defined; A1 mechanism note |
| A1 (b) wording | "pre-specified realisation (seed 1), which happens to give the largest ..." |
| A2 | h* line (h = 50 = the at-the-money strike spacing, outcome used: true); link to Figure 1(b) |
| Booklet | Filename and scaling notes removed; retitled "Figures and captions in paper order" |

### Cold reader 2 (final booklet)

| Finding | Resolution |
|---|---|
| F4(a) dotting read as "not quoted" | The wing is hatched (patterns in section 5) and the NN line is solid throughout; dotted now means only "outside the quoted or trained strike range" (style note S4 retired). The legend reads "quoted strikes, NN ≥ 33% below market". |
| F2 read as "agrees within noise" | The caption states the conclusion: the difference (at most 0.79% of the peak) is resolved by the 16-run mean over 25% of the plotted strikes, though within single-run variability (outcome used: it never leaves the ±2 s.d. band of a single run); the strip legend labels both bands. |
| No uncertainty shown in F4(b) | Model-free quote brackets of the probability from first differences of the quotes (outcome used: the brackets lie above Black-Scholes at τ = 0.373, 0.603 and 0.871, and the NN lies within 0.2 percentage points of them); caveats in the F4 notes. |
| Five names for the density | One name, "NN density", in captions, legends and this file (section 5). |
| F2 model undefined | The caption defines it: the local-volatility network is trained with the price network through the Dupire equation; FIGURES F2 adds "jointly, a soft loss". |
| F1 cross-reference switches maturity | The F1 caption gives the τ = 0.373 range of the negative implied distribution function (K ≈ 540-1990); the F3 caption states the violation for every maturity (outcome used: true at all five maturities). |
| A2 "h*" read as an optimum | The line is the "grid minimum", the smallest value on the step grid (h = 50), in legend, caption and FIGURES. |
| F5 role unclear | The caption leads with its question and says "a shape comparison only"; "implied" means the NN densities. |
| τ = 0.123 shown in F5 although Figure 4 excludes it | The caption says it is excluded from Figure 4 and shown for completeness. |
| "Indicates" vague | "Suggests a small systematic difference" (caption, FIGURES F2, closure rows). |
| F3 legend and caption used different terms | "Reconstructed" in legend, caption and FIGURES. |

### Not done in R3: out of scope or a user decision

- Ensemble or seed bands for the network (section 7).
- An A1 scenario with piecewise-linear, rounded synthetic prices (section 7).
- The Figure 5 window, or a move of Figure 5 to the appendix (section 7).
- A hollow marker for the extrapolated τ = 0.2 point of Figure 4(b): rejected by a user decision (section 7).
