# Figure manifest: forward-density figure set

Main Figures 1-5, Appendix Figures A1-A2 and the supplementary Figure S1 (a sensitivity result for Figure 5), DAX call quotes of 7 August 2001 (spot 5752.51, rate 0.04, 217 call quotes at the five maturities τ = 0.123, 0.200, 0.373, 0.603, 0.871; trained strike range 3600-10000).

> **Generated file.** `python -m paper_figures.make_figures_md` (step `figures_md` of `build_all.py`) writes this file from
> `FIGURES.template.md`, `captions.tex`, `out/paper_numbers.json` and `provenance/*.json`. Edit the template, not this file.
> Every number is the value of a macro of `out/paper_numbers.tex` (resolved from `data/*.json`); the captions are the final captions of
> `captions.tex` with the macros resolved. A booklet of the seven figures and the supplementary Figure S1 with these captions, with Table 5 (the values behind Figures 5 and S1) under Figure 5 (five pages), is `out/forward_density_figures.pdf`.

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
| Figure S1 | `out/pdf/F5S_realised_extended_window.pdf`<br>`out/png/F5S_realised_extended_window.png` | supplementary | 3.4 x 2.6 in (single column) | Sensitivity of Figure 5 to the realised window: the committed full 316-close window, discounted at 4.5%, against the same implied densities (supplementary, not the main comparison). |

Labels used by the captions and the deck: `fig:dax`, `fig:self`, `fig:ivs`, `fig:bsb`, `fig:real`, `fig:synth`, `fig:ext`, `fig:realext` (Figures 1, 2, 3, 4, 5, A1, A2, S1) and `tab:real` (Table 5, the values behind Figures 5 and S1).
Double-column figures are 7.0 in wide and single-column figures 3.4 in wide; the booklet scales the double-column ones to the 6.77 in text width of its A4 pages (0.97×) and shows the single-column ones at natural size.

**How the numbers are written.** `\PFxxx{}` macros are `\ensuremath{...}` (true minus sign, `a\times10^{b}`, `40{,}000`); a macro followed by a space needs `{}`; a percentage is `\PFxxx\%`. Macros whose value a caption or this file uses as a bound ("at most", "up to", "within", "down to", "at least", "over") are rounded so the bound stays literally true (`make_numbers.py` fails otherwise; `out/paper_numbers.json` records for every numeric macro whether the shown number is a true upper bound, `displayed_ge_value`, or lower bound, `displayed_le_value`, of the stored value); `PFX...` macros are caption-precision variants or numbers no per-figure registry carries (`caption_extras.py`).

**Caption budget.** Each caption has 70 to 225 words. Counted on the resolved text:

| figure | caption macro | whitespace tokens | words (tokens with a letter or digit) |
| --- | --- | --- | --- |
| Figure 1 | `\PFcapDax` | 225 | 210 |
| Figure 2 | `\PFcapSelf` | 225 | 216 |
| Figure 3 | `\PFcapIvs` | 225 | 206 |
| Figure 4 | `\PFcapBsb` | 225 | 198 |
| Figure 5 | `\PFcapReal` | 211 | 209 |
| Figure A1 | `\PFcapSynth` | 179 | 174 |
| Figure A2 | `\PFcapExt` | 154 | 149 |
| Figure S1 | `\PFcapRealExt` | 115 | 115 |

## 2. The figures

### Figure 1: DAX prices, raw second differences against the NN density

- figure: `out/pdf/F1_dax_rawfd.pdf`, `out/png/F1_dax_rawfd.png` (600 dpi), `out/gray/F1_dax_rawfd.png` (150 dpi proof)
- data and metrics: `data/dax_rawfd.npz` (arrays), `data/dax_rawfd.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/dax_rawfd.py` (macros `PFDax...`; 70 macros of `out/paper_numbers.json` come from `data/dax_rawfd.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/dax_rawfd.py` (stage 1), `render/dax_rawfd.py` (stage 2), `tests/test_dax_rawfd.py`

**Caption (final).**

> DAX calls, 7 August 2001; S₀ = 5752.51, r = 0.04; T = τ, the time to expiry in years; forward F<sub>T</sub> = S₀e<sup>rT</sup>; τ = 0.373 (widest quoted strike range). (a) 62 reported prices (source not documented in the data), NN price surface. (b) NN density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² (Q, the risk-neutral measure; automatic differentiation) against three-point second differences; faded markers lie within the rounding bound e<sup>rτ</sup>4ε/(h₁h₂) of zero (h₁, h₂ adjacent strike spacings; ε = 0.0005, half the reporting step), covering rounding only. Raw estimates are isolated spikes (largest 5.5× the NN peak; 2.7–6.9× across maturities) between within-bound values (30 of 60 here; 33 of 56 at τ = 0.123 to 6 of 31 at 0.871). Over all maturities 36 of 207 are negative, none beyond the bound: unresolved in sign, not a negative probability. The prices are piecewise linear (8 collinear to rounding, K = 5850–6200), so curvature collects at the kinks and prices alone do not determine the density at this spacing. The NN density, one smooth estimate fitting them to 2.1 index points RMS, is non-negative inside the quoted strikes (outside: dotted, shaded); far below them (K ≈ 540–1990 at τ = 0.373; the same sign at every maturity) its implied distribution function dips slightly below zero, a static-arbitrage violation (Figure 3). Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices.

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

- Choice of maturity: the plotted maturity, τ = 0.373, is the most favourable of the five (the widest quoted strike range and the lowest RMS misfit: 2.1 index points, against 3.2 at the worst maturity); the per-maturity counts in the caption (33 of 56 at τ = 0.123 to 6 of 31 at τ = 0.871) and the table cover the rest. The caption names the first reason only ("widest quoted strike range"); the second, the lowest misfit, is stated here since cold read 3, to keep the caption within its 225-token budget.
- The precision bound uses ε = 0.0005, half the 0.001 reporting step. With the full step (ε = 0.001) 98 values are within the bound and 0 negative values lie beyond it. The prices are reported to 0.001 index points and long runs are collinear to within that step (section 4), so ε covers rounding only and is a lower bound on the price uncertainty.
- The longest collinear run at this maturity (8 prices, K = 5850-6200) has no second difference that is exactly zero: its largest deviation from the straight line is 0.0003 index points, below ε.
- Outside the quoted strike range the NN density does take small negative values: 9-13% of the extrapolated grid points, the most negative −1.97×10⁻⁶; its implied distribution function is slightly negative there (section 4, Figure 3). Inside the quoted ranges and inside the trained box it has 0 negative grid points (all maturities).
- Static no-arbitrage at this maturity: the NN's implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is below −10<sup>−5</sup> over K = 540-1990 at τ = 0.373, all of it far below the lowest quoted strike (3600); Figure 3 states the violation for every maturity (its minimum, −3.0×10⁻⁴, is at τ = 0.123), and the caption of this figure gives the range for the maturity it plots. Since cold read 3 the caption also says that the sign is the same at every maturity (outcome used: true; at all five maturities the function is below −10<sup>−5</sup> over some strikes, all of them below the lowest quoted strike and none inside the quoted strikes).
- One inference-only evaluation: the price curve of the frozen network nbexpk7 at τ = 0.373 on 1281 strikes, reproducing the cached prices at the quote strikes to a relative tolerance of 1.0×10⁻⁶.
- Notation and source of the prices (the caption's "S<sub>0</sub> = 5752.51, r = 0.04; T = τ, the time to expiry in years; forward F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>" and "reported prices (source not documented in the data)"): the spot S<sub>0</sub> = 5752.51 and the rate r = 0.04 per year are the document-wide constants of `manifest.py` (`S0`, `R`), which the build checks against `data/dax_rawfd.json`; the forward is the cost-of-carry relation F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>, with T = τ the ACT/365 year fraction of the maturity (section 4). The same r is the factor e<sup>rτ</sup> of the NN density, of the rounding bound and of the digital identity of Figures 3 and 4 (Figure 4 uses F<sub>T</sub> as defined here and restates T = τ). The data files do not document where the 217 prices come from, so the caption says so; "reported prices" is the neutral word (they are reported to 0.001 index points, section 4).
- Conventions (cold read 3): T = τ is the time to expiry in years, F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup> the forward at T and S<sub>T</sub> the index level at T. The Figure 1 caption defines T and F<sub>T</sub> once; Figure 4 uses S<sub>T</sub> and F<sub>T</sub> (and restates T = τ), and the other captions keep τ for maturities. Q is the risk-neutral measure and P the physical one: the Figure 1 caption defines Q next to the NN density, which is the Q-density of S<sub>T</sub>, so that Figure 4(b), which writes Q(S<sub>T</sub> < 0.8 F<sub>T</sub>), and Figure 5 no longer use Q before it is defined; Table 5 states P and Q again. The panel (a) legend entry 'Market quotes' is now 'Reported prices' (R5), like the caption's "reported prices", so that the legend no longer implies a source that the data files do not document.

**Left out of the caption for length (70-225 words).** The non-uniform strike ladder; the lowest RMS misfit of the plotted maturity (cold read 3; see the choice-of-maturity note); the within-bound counts at τ = 0.200 and 0.603 (17 of 29 and 11 of 31; see the table); the one-point sensitivity example (1.41× at this maturity, 0.46-1.02× at the others); the RMS misfit range 2.1-3.2 across maturities; the ε = 0.001 full-step counts; and the extrapolated negative fractions of the NN density (9-13%).

### Figure 2: self-consistency, NN density against the simulated terminal law

- figure: `out/pdf/F2_selfconsistency.pdf`, `out/png/F2_selfconsistency.png` (600 dpi), `out/gray/F2_selfconsistency.png` (150 dpi proof)
- data and metrics: `data/selfconsistency.npz` (arrays), `data/selfconsistency.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/selfconsistency.py` (macros `PFSelf...`; 139 macros of `out/paper_numbers.json` come from `data/selfconsistency.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/selfconsistency.py` (stage 1), `render/selfconsistency.py` (stage 2), `tests/test_selfconsistency.py`

**Caption (final).**

> (a) τ = 0.373. Upper: NN density (price-curvature density; clipped at zero, renormalised) against the terminal law simulated from the local-volatility network trained with it through the Dupire equation (16-run mean, 40,000 antithetic Euler paths each), both smoothed with the same Gaussian kernel. Light band: ±2 s.d. of a single run (empirical sampling variability, not a confidence interval). Shading: outside the trained range. Lower: their difference (% of the peak) with ±2 s.e. of the 16-run mean (dark: Monte Carlo error of the plotted mean). The difference is at most 0.79% of the peak; it is resolved over 25% of the plotted strikes, though within single-run variability. (b) Kolmogorov–Smirnov distance between each run's paths and the NN density's distribution function (dots; diamonds: means), against a Monte Carlo reference, each run's distance from the other 15 pooled (boxes: median to 95th percentile; ticks: means), which cannot detect bias shared by all runs. Distances are small (run means 0.0034–0.0057) but exceed the reference at τ = 0.123 (15 of 16 above its 95th percentile, also with an 8-fold smaller step) and less strongly at τ = 0.200 (7 of 16). Single runs do not clearly resolve a difference at τ ≥ 0.373; pooling all 640,000 paths suggests a small systematic difference at every maturity (pooled KS 1.6×10⁻³–3.5×10⁻³). KS is not a direct measure of the Dupire-equation residual.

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
- Smoothing and legend (panel (a)): both curves are smoothed with the same Gaussian kernel, of bandwidth h = 109 index points at τ = 0.373; the caption says "the same Gaussian kernel" without the number, which is stated here. The region outside the trained strike range [3,600, 10,000] is shaded, and the out-of-range label is in the legend (second cold read, R4) as well as in the caption.
- The coupled test of Δt against Δt/2 exists only at τ = 0.373: the mean change of the KS distance is 0.000026 with standard error 0.000037, and the largest per-run gap between the two empirical CDFs is 0.0012. The refinement ladder at τ = 0.123 (123, 246, 492 and 984 steps; KS 0.00484, 0.00503, 0.00581, 0.00500) is one seed and uncoupled; its lowest value is 0.5 s.d. above the reference's 95th percentile.
- 1.0% of the NN probability mass at τ = 0.373 lies outside the trained strike range [3,600, 10,000] (the shaded part of panel (a)).

**Left out of the caption for length (70-225 words).** Δt = 0.001 and the smoothing bandwidth (h = 109 at τ = 0.373); the details of the 8-fold step refinement (a single uncoupled run at τ = 0.123, its lowest KS value 0.5 s.d. above the reference's 95th percentile); the counts above the 95th percentile at τ ≥ 0.373 (4, 1 and 3 of 16); the comparison of the pooled KS with the reference scaled by 1/√16 (ratio 1.2-3.2, for orientation only) and the clipping effect (at most 3.5×10⁻⁴; it can only inflate the distances); the band half-widths (at most 2.22% and 0.56% of the peak); and the table of exceedance counts, Welch statistics and reference means above.

### Figure 3: density-reconstructed implied volatilities against the market smile

- figure: `out/pdf/F3_ivsmile.pdf`, `out/png/F3_ivsmile.png` (600 dpi), `out/gray/F3_ivsmile.png` (150 dpi proof)
- data and metrics: `data/ivsmile.npz` (arrays), `data/ivsmile.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/ivsmile.py` (macros `PFIvs...`; 104 macros of `out/paper_numbers.json` come from `data/ivsmile.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/ivsmile.py` (stage 1), `render/ivsmile.py` (stage 2), `tests/test_ivsmile.py`

**Caption (final).**

> (a)–(c) τ = 0.123, 0.373, 0.871. Top: market implied volatilities (dots) and those of calls reconstructed from the NN density (line). Bottom (vol points): reconstructed minus NN (line), within float32 noise (at most 6.3×10⁻⁴ index points), and NN minus market (crosses), in-sample (RMSE 1.77 vol points pooled over all five maturities; 214 of 217 defined). At τ = 0.123, the network genuinely underprices several deep-in-the-money calls. Their unusually large implied-volatility errors are amplified by the very low vega in this region; three reconstructed prices fall slightly below discounted intrinsic value and therefore have no defined implied volatility. Hatching marks them. Such prices violate static no-arbitrage: at every maturity the network's implied distribution function 1+e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is slightly negative below the quoted strikes (down to −3.0×10⁻⁴; below K ≈ 3400 at τ = 0.123 (at τ = 0.373, K ≈ 540–1990; Figure 1)), and the price minus discounted intrinsic value is the discounted integral of that function up to the strike. The upside shortfall (τ = 0.373: from K = 7200, x ≈ 0.21, NN prices 33–99% below the market, −1.1 to −3.9 vol points; τ = 0.871: from K = 8400, −0.9 to −2.4 vol points) is a calibration misfit inherited by the density, not an extraction error; at τ = 0.123 the far-upside error, on market prices up to 0.24 index points, has opposite sign.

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
- Rate, forward and the K ranges: the factor e<sup>rτ</sup> of the distribution-function identity below uses the rate r = 0.04 per year, and the forward F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>, with S<sub>0</sub> = 5752.51 and T = τ in years, is the one of the Figure 1 caption. The caption states the maturity of each strike range of the negative region: below K ≈ 3400 at τ = 0.123 and K = 540-1990 at τ = 0.373 (the range of the Figure 1 caption).
- Static no-arbitrage. With Q(S ≤ K) = 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K (a central difference of the cached prices, step 10), C − (S<sub>0</sub> − K e<sup>−rτ</sup>) = e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk, so a region with Q < 0 can pull the price below its lower bound. Q is below −10<sup>−5</sup> in the far left tail at every maturity and most negative at τ = 0.123, where it falls to −3.0×10⁻⁴ (−2.8×10⁻⁴ with the step 20) below K ≈ 3400 (Q < 0 up to K ≈ 3500); at τ = 0.373 it is below the threshold over K = 540-1990. The threshold of −10<sup>−5</sup> is only 0.7 s.d. of the float32 noise of the difference (it marks the region, not significance); the minima are at least 16 s.d.
- Why the three prices fall below the bound (the "because" of the caption). The exp_k ansatz fixes the K = 0 call value and slope, and hence the left-boundary contribution to density normalization, by construction. Unit mass follows when the far-tail call slope vanishes, which the ansatz does not enforce on its own; it also does not enforce C(K) → 0 as K → ∞. On the finite numerical grid, 0.9995–0.9996 of the density mass is retained. (`docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md`, Section 5.) The fixed K = 0 call value gives C<sub>NN</sub>(0, τ) = S<sub>0</sub> at every maturity, so the gap C(K) − (S<sub>0</sub> − K e<sup>−rτ</sup>) is zero at K = 0 and, by the identity above, equals e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk; the caption's "the price minus discounted intrinsic value is the discounted integral of that function up to the strike" is exactly this identity (the price minus the bound is negative exactly when the integral is). A price below the bound at K = 3800-4000 therefore requires Q < 0 somewhere below K, and the data locate it below K ≈ 3400. A referee's numerical check confirms it (supporting table below): integrating the raw density from K = 100, with the mass the network puts below K = 100 added, gives the gaps of the three prices up to a constant, the contribution of [0, 100].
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

> (a) T = τ = 0.373: density of x = log(S<sub>T</sub>/F<sub>T</sub>), NN (unclipped) against Black–Scholes at the market at-the-money-forward implied volatility (21.0%): heavier left tail below x ≈ −0.26; hatching: quoted strikes with NN call prices 33–99% below the market (Figure 3). (b) Q(S<sub>T</sub> < 0.8F<sub>T</sub>): NN digital 1+e<sup>rτ</sup>∂C<sub>NN</sub>/∂K at K = 0.8F<sub>T</sub> (central difference) against Black–Scholes N(−d₂); black bars: model-free brackets from first differences of the quotes (at τ = 0.2 an upper bound). Among accepted maturities whose threshold lies inside the quotes, the excess is clearest at intermediate ones: 7.7% against 4.7% (τ = 0.373) and 12.3% against 10.4% (τ = 0.603). The brackets alone show it; the NN lies within 0.2 percentage points of them, just below the τ = 0.603 bracket. At τ = 0.871 (16.5% against 16.0%) the excess equals the effect of a 0.4-vol-point change in at-the-money volatility; at τ = 0.2† it rests on extrapolation (3.5% against 0.8%). Open marker: τ = 0.123, excluded (nearest-quote implied-volatility error 4.12 vol points, above the 3-vol-point tolerance). Quantile skewness of S<sub>T</sub> (5/50/95%, τ ≥ 0.2): NN −0.17 to −0.15, Black–Scholes +0.07 to +0.17; first differences of the quotes confirm the negative sign at every accepted maturity. †At τ = 0.2, 0.8F<sub>T</sub> = 4639, which is 161 points below the lowest quoted strike K = 4800, within the adopted 250-point support margin.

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
- The grey bracket, the arrow and the NN against the τ = 0.603 bracket (the caption's "just below the τ = 0.603 bracket"): the grey bracket at τ = 0.123 is the excluded maturity (its NN value is the open marker), and the arrow at τ = 0.2 is an upper bound, Q ≤ 7.1%: the quotes give no lower end there. The arrow has its own legend entry, 'upper bound only', since the second cold read (R4). The grey bracket uses the same bar-and-caps glyph as the black brackets; its extent is less than one pen width on the page, so it reads as a tick. It is grey because it is excluded, and since cold read 3 (R5) the legend entry 'excluded (open; grey bracket)' names it together with the open marker of the NN value. The NN lies 0.17 percentage points below the lower end of the τ = 0.603 bracket, the largest of the three distances (0.13 above the degenerate τ = 0.373 bracket, inside the τ = 0.871 bracket), and the caption's "within 0.2 percentage points" is that distance rounded up.
- The support margin of the footnote: the 250-point support margin is the distance, in index points, by which the threshold 0.8 F<sub>T</sub> may lie beyond the quoted strike range (below the lowest or above the highest quoted strike) for a maturity to be accepted, that is, K* ∈ [max(3600, lowest quote − 250), min(10000, highest quote + 250)] with K* = 0.8 F<sub>T</sub>. At τ = 0.2 the threshold, 4639, is 161 points below the lowest quoted strike, 4800, which is inside the margin; this is the distance that the footnote's "adopted 250-point support margin" refers to, and the footnote itself stays verbatim.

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
- numbers: `pfnumbers/realised.py` (macros `PFRealised...`; 177 macros of `out/paper_numbers.json` come from `data/realised.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/realised.py` (stage 1), `render/realised.py` (stage 2), `tests/test_realised.py`

The realised curve of this figure is the kernel density of the horizon-aligned window (`data/realised_aligned.npz`, `data/realised_aligned.json`, made by `extract/realised.py`); the implied curves and the full-window reference of Figure S1 are `data/realised.npz` and `data/realised.json`.

**Caption (final).**

> Do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? Realised: kernel density of the 221 daily closes from 7 Aug 2001 to 21 Jun 2002, discounted at 4.0% and standardised; the occupation distribution of one serially dependent path under the physical measure P. Implied: the five NN terminal densities of 7 August 2001 under Q, light to dark with maturity (they nearly coincide; τ = 0.123, excluded from Figure 4, is shown for completeness), each standardised by its own mean and s.d., clipped at zero and renormalised (clipped mass at most 7.51×10⁻⁴), dotted outside each maturity's quoted strikes; grey dash-dot: N(0,1). Both are negatively asymmetric on the 5/50/95% quantile measure: realised −0.29, implied −0.17 to −0.15. The 25/50/75 quartile form is near zero for the realised curve and larger in magnitude for the implied curves; its values are in Table 5. The window ends at the longest expiry; the full 316-close window (Figure S1) runs 4.4 months further. A shape comparison only: P and Q differ; the realised curve is one path with lag-1 autocorrelation 0.97, the effective sample size is 3.6 (Table 5) and no sampling interval is given; standardisation hides its 34% peak-to-trough fall; and no forecast or goodness-of-fit is implied.

**Claim supported.** The realised distribution of the DAX over the 221 daily closes from 7 Aug 2001 to the longest option expiry (21 Jun 2002; discounted at 4.0% and standardised) and the five option-implied NN densities of 7 August 2001 are both negatively asymmetric on the 5/50/95% quantile measure (−0.29 realised against −0.17 to −0.15 implied, the latter clipped and renormalised); the 25/50/75% quartile form is near zero for the realised curve (−0.02) and larger in magnitude for the implied curves (−0.08 to −0.06), and the sign on the quantile measure is all they share.

**Limitation.** One strongly autocorrelated path under the physical measure (lag-1 0.97 as the pairwise Pearson correlation of consecutive standardised closes, 0.94 with the standard sample autocorrelation; AR(1) effective sample size 3.6 and 6.6 with the two estimators) is compared qualitatively, after standardisation, with single-maturity risk-neutral densities; the window ends at the longest expiry, but the shorter maturities' horizons end earlier, and the standardisation hides the realised 34% peak-to-trough fall.

**Table 5, the supporting table of Figures 5 and S1.** The booklet puts it under Figure 5 (page 3) and the deck shows it in the backup frame after Figure S1; the three are one source (`table5.tex`), and every entry is a number macro. It gives both skewness statistics, the other statistics of the realised path and every value of Figure S1. The 5/50/95% quantile skewness is (q<sub>95</sub> + q<sub>05</sub> − 2 q<sub>50</sub>)/(q<sub>95</sub> − q<sub>05</sub>) and the 25/50/75% quartile skewness is (q<sub>75</sub> + q<sub>25</sub> − 2 q<sub>50</sub>)/(q<sub>75</sub> − q<sub>25</sub>), each computed on the standardised variable; every skewness row names its statistic, and the two are never mixed; the implied rows are the plotted (clipped, renormalised) NN densities:

**Table 5.** Values behind Figures 5 and S1. Skewness is that of the standardised variable: quantile (5/50/95) is (q₉₅+q₀₅−2q₅₀)/(q₉₅−q₀₅), quartile (25/50/75) is (q₇₅+q₂₅−2q₅₀)/(q₇₅−q₂₅). P: physical measure; Q: risk-neutral measure. Implied: the plotted (clipped, renormalised) NN densities of 7 August 2001. Standard estimator: sample autocorrelation with the sample mean and the full-sum denominator (Box–Jenkins form); pairwise Pearson: correlation of consecutive standardised closes.

**Realised path (P), Figure 5: aligned window, to the longest expiry, discounted at 4.0%**

| statistic | value | second value |
| --- | --- | --- |
| closes | 221 |  |
| first close, last close | 7 Aug 2001 | 21 Jun 2002 |
| quantile (5/50/95) skewness | −0.29 |  |
| quartile (25/50/75) skewness | −0.02 |  |
| lag-1 autocorrelation: pairwise Pearson, standard estimator | 0.97 | 0.94 |
| AR(1) effective n: pairwise Pearson, standard estimator | 3.6 | 6.6 |
| fall: peak to trough, start to end | 34% | 26% |

**Implied (Q), Figures 5 and S1: the five NN densities**

| maturity τ (years) | 0.123 | 0.200 | 0.373 | 0.603 | 0.871 |
| --- | --- | --- | --- | --- | --- |
| quantile (5/50/95) skewness | −0.161 | −0.171 | −0.166 | −0.158 | −0.148 |
| quartile (25/50/75) skewness | −0.063 | −0.064 | −0.066 | −0.073 | −0.084 |

**Realised path (P), Figure S1: full window, discounted at 4.5% unless stated**

| statistic | value | second value |
| --- | --- | --- |
| closes | 316 |  |
| first close, last close | 7 Aug 2001 | 1 Nov 2002 |
| months after the longest expiry | 4.4 |  |
| quantile (5/50/95) skewness, 4.5% | −0.55 |  |
| quantile (5/50/95) skewness, 4.0% | −0.56 |  |
| quartile (25/50/75) skewness, 4.5% | −0.48 |  |
| lag-1 autocorrelation, pairwise Pearson, 4.5% | 0.99 |  |
| quantile (5/50/95) skewness, aligned window of Figure 5, 4.5% | −0.27 |  |

The per-maturity table of the implied densities, with the moment skewness on three integration domains (the moment skewness is not used for the claim):

| tau | quoted strikes K | 5/50/95% quantile skewness (plotted density, clipped) | moment skewness, clipped, full support K = 100-15000 | moment skewness, clipped, truncated to the trained box 3600 <= K <= 10000 | moment skewness, clipped, truncated to its own quoted range | moment skewness, raw (unclipped), full support | 5% quantile minus lowest quoted strike (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.123 | 3800-8400 | −0.161 | −0.766 | −0.589 | −0.566 | 0.82 | 1222 |
| 0.200 | 4800-7000 | −0.171 | −0.754 | −0.562 | −0.097 | −0.21 | −20 |
| 0.373 | 3600-10000 | −0.166 | −0.670 | −0.361 | −0.361 | −0.49 | 823 |
| 0.603 | 3600-8000 | −0.158 | −0.536 | −0.175 | −0.276 | −0.46 | 465 |
| 0.871 | 3600-9000 | −0.148 | −0.420 | −0.039 | −0.084 | −0.38 | 138 |
| realised, full window (Figure S1) | - | −0.553 | −0.798 | - | - | - | - |

At τ = 0.123 the moment skewness changes sign with the clipping: +0.82 on the raw density, −0.77 on the clipped one (full support).

**Proposed manuscript sentences.**

1. Figure 5 sets the realised distribution of the DAX, a kernel density estimate of the 221 daily closes from 7 Aug 2001 to 21 Jun 2002, the longest option expiry (discounted at 4.0% and standardised: the occupation distribution of a single path under the physical measure), beside the five risk-neutral terminal NN densities of 7 August 2001, each standardised by its own mean and standard deviation and clipped at zero and renormalised.
2. Both are negatively asymmetric on the 5/50/95% quantile measure (−0.29 for the realised path, −0.17 to −0.15 for the implied densities); the 25/50/75% quartile form is near zero for the realised curve and larger in magnitude for the implied curves (−0.02 realised, −0.08 to −0.06 implied), so the sign on the quantile measure is the only thing the two share, and the realised value depends on the observation window (the full 316-close window of Figure S1 gives −0.55 at the original 4.5% rate).
3. We use the comparison only as a shape comparison, not as a forecast or goodness-of-fit test: the standardisation removes location and scale and with them the realised 34% fall, and successive closes are so strongly autocorrelated (lag-1 0.97; effective sample size 3.6 by the pairwise Pearson estimator, 6.6 by the standard sample autocorrelation) that the path carries only a few effective observations.

**Establishes:** that the realised and the option-implied distributions share the sign of their asymmetry on the 5/50/95% quantile measure, as a shape comparison only.

**Does not establish:** a forecast, a goodness of fit, or any statistical comparison (one path, lag-1 autocorrelation 0.97, different measures P and Q, standardised variables), a matching body asymmetry (the realised quartile skewness is close to zero), that the implied densities anticipated the 2002 fall (they did not, as far as Figure S1 can show: every close more than one standard deviation below the mean of the full window falls after the longest expiry), or that the moment skewness is robust (it depends on the extrapolated lower tail at every maturity).

**Further limits and notes.**

- Role of the figure (the caption's lead question): do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? A shape comparison only, not a forecast or goodness-of-fit test. "Implied" always means the NN densities e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² of the five maturities, clipped at zero and renormalised.
- τ = 0.123 is shown although Figure 4 excludes it (it fails the 3-vol-point fit criterion there); the caption says so ("shown for completeness"). The five standardised NN densities nearly coincide: over the plotted window the largest pairwise gap between two of them is at most 5.7% of their common peak, whereas the closest of them to N(0,1) is at least 14.5% of that peak away (computed from `data/realised.npz`; `tests/test_numbers_captions.py` pins both).
- Window: the realised window is the 221 closes dated on or before the longest option expiry, 21 Jun 2002 (τ = 0.871, 318 calendar days after 7 Aug 2001, a Friday and the third Friday of its month). The expiry is derived, not read from the quote files: τ is ACT/365 (calendar days divided by 365), and the 365.25-day rule of `extract/realised.py` gives the same longest expiry (the extract checks both and the third-Friday rule); the 365.25 rule would not reproduce τ = 0.373 or 0.603, which ACT/365 does. The CSV files that hold the maturity dates are 0-byte placeholders in this checkout, so the date is not confirmed against the source (section 4). The full 316-close window (7 Aug 2001 to 1 Nov 2002) runs 4.4 months past the expiry and is Figure S1.
- Discount rate: the main figure uses the model's 4.0%; the 4.5% of the original analysis gives −0.27 for the same aligned window (−0.29 at 4.0%), and Figure S1 keeps 4.5% so that it reproduces the original 316-close result (−0.55; −0.56 at 4.0%). Discounting is by the trading-day index divided by 252, as in the committed procedure.
- Rate choice, in words: the realised curve of this figure is discounted at 4.0%, the rate of the calibrated model (the r of the implied densities); Figure S1 is discounted at 4.5%, the rate of the original analysis, so that it reproduces that analysis' −0.55. The choice does not move the result: −0.29 against −0.27 for the aligned window and −0.56 against −0.55 for the full window (Table 5 lists every value with its rate).
- No interval is reported for the realised skewness: it comes from one serially dependent path (lag-1 autocorrelation 0.97; AR(1) effective sample size 3.6 by the pairwise Pearson estimator, 6.6 by the standard one), so the figure compares signs and shapes only. A block-bootstrap or rolling-start interval for the realised skewness is a follow-up, not done (section 7). Since cold read 3 the caption says so ("no sampling interval is given") and gives the effective sample size by the Pearson estimator, 3.6 (Table 5).
- Quartile statistic: the caption says since cold read 3 that the 25/50/75% quartile form is near zero for the realised curve and larger in magnitude for the implied curves (the earlier wording is withdrawn, section 6): the realised value, −0.02 (−0.02 at 4.0%), is close to zero, whereas the implied values, −0.08 to −0.06, are larger in magnitude. The caption's quartile sentence therefore cannot be read as a matching body asymmetry: over the option horizon the realised asymmetry is a tail effect rather than a body effect (−0.29 on the quantile measure, −0.02 on the quartile measure), and it is the quantile measure that the caption's claim rests on. In the full window the quartile skewness is −0.48 (4.5%).
- Lag-1 autocorrelation and effective sample size: the lag-1 autocorrelation 0.97 is the pairwise Pearson correlation of consecutive standardised closes (`np.corrcoef(z[:-1], z[1:])`), the value the caption quotes. The standard sample autocorrelation (Box–Jenkins form, biased denominator) gives 0.94 for the same window at 4.0%. The AR(1) effective sample size n(1 − ρ)/(1 + ρ) is 3.6 with the Pearson value and 6.6 with the standard estimator. Both are far below the 221 closes, so the independence assumption fails with either estimator; both values are shown so that the reader can judge it.
- Standardisation: each window is standardised on its own mean and standard deviation (ddof 1). This is why the full-window count of closes below z = −1 (67, all 67 of them after the expiry) is not the aligned count (36 of 221): the two windows have different means and standard deviations. The aligned window falls 34% peak to trough and 26% start to end, which the standardisation hides.
- τ = 0.123: the negative sign of the implied curve (−0.161, clipped) is not confirmed by the quotes: their first differences give −0.01 with a resolution interval [−0.09, 0.11] that spans zero, and Figure 4 excludes that maturity.
- τ = 0.200: its 5% quantile lies below its lowest quote (5% quantile minus lowest quote: −20 points, inside the 250-point margin), so its quantile skewness depends slightly on extrapolation. Its value (−0.171) is the most negative of the five. Figure 4 gives 15 points for the unclipped density; this figure's density is clipped and renormalised.
- The longest maturity (τ = 0.871) has three different moment skewnesses, one per integration domain: −0.420 on the full support (K = 100-15000), −0.039 truncated to the trained box (3600 ≤ K ≤ 10000), and −0.084 truncated to its own quoted range (3600-9000). The −0.04 of the earlier notes is the trained-box value. At every maturity the clipped full-support and own-range values differ by at least 0.19, so the dependence on the extrapolated tail is not a feature of the longest maturity alone; the raw (unclipped) column of the table is not uniformly negative: at τ = 0.123 the moment skewness flips sign with the clipping, +0.82 on the raw density against −0.77 on the clipped one (full support).
- "Implied" is the plotted density: clipped at zero and renormalised. The clipped mass is at most 7.51×10⁻⁴ and changes the quantile skewness by at most 2.22×10⁻³; the largest difference between the raw density's quantile skewness and the value of Figure 4 is 2.8×10⁻⁶ (grid effect only).
- The headline statistic is the 5/50/95% quantile skewness, the statistic of Figure 4; the moment skewness is not used (realised, full 316-close window: −0.798 with the 4.5% discount rate applied, −0.800 at the model's 4.0%, −0.807 undiscounted).
- Mixture and bandwidth: the natural risk-neutral counterpart of an occupation distribution is a time-mixture of terminal densities (section 7). The kernel density estimate uses Scott's bandwidth for the 221 closes (the standardised data pre-shrunk as in the committed procedure), which assumes i.i.d. data, while the effective sample size is 3.6 (Pearson) or 6.6 (standard estimator).
- The dotted parts of the implied curves lie outside each maturity's quoted strike range, not outside the global trained box; they are not near-zero density (τ = 0.871 at its lowest quote: 0.07).
- The realised points have lag-1 autocorrelation 0.97, so no statistical comparison is implied.

**Left out of the caption for length (70-225 words).** The quartile values (realised −0.02, implied −0.08 to −0.06; Table 5); the estimator comparison for the lag-1 autocorrelation (0.97 Pearson, 0.94 standard) and the effective sample size by the standard estimator (6.6; the caption gives the Pearson one, 3.6); the 4.5% variant of the aligned skew (−0.27); the start-to-end fall (26%) and the closes below z = −1 (36, against 67 in the full window); the moment-skewness table and the trained-box value; the Scott bandwidth and the mixture caveat; the clipped-mass effect on the skewness; and the size of the largest pairwise gap between the five NN densities (at most 5.7% of the peak).

### Figure A1: synthetic benchmark with a known density

- figure: `out/pdf/A1_synth_benchmark.pdf`, `out/png/A1_synth_benchmark.png` (600 dpi), `out/gray/A1_synth_benchmark.png` (150 dpi proof)
- data and metrics: `data/synth_benchmark.npz` (arrays), `data/synth_benchmark.json` (metrics, `sources` with sha256, `derived`)
- numbers: `pfnumbers/synth_benchmark.py` (macros `PFSynth...`; 86 macros of `out/paper_numbers.json` come from `data/synth_benchmark.json`, some through the `PFX...` entries of `caption_extras.py`)
- code: `extract/synth_benchmark.py` (stage 1), `render/synth_benchmark.py` (stage 2), `tests/test_synth_benchmark.py`

**Caption (final).**

> Known-density benchmark: the paper's synthetic local volatility, eq. 4.1, on the 7 August 2001 DAX strike ladder; noise-free prices from a Dupire PDE solve (within 0.037 index points of the fine-grid truth), plus independent Gaussian implied-volatility noise (unrounded). (a) Noise-free and (b) 0.3 vol pt noise, both at τ = 0.373. (b) is the pre-specified realisation (seed 1), which happens to give the largest finite-difference error of the 10 cases at this level (631%; median 269%); NN 0.88% (median 0.93%); triangles: 41 off-scale values. (c) Median relative L¹ error (bars: min–max over 5 maturities × 2 seeds) against noise level, scored on each maturity's quoted range. Raw second differences are more accurate on exact data (0.19% against 1.08%; truncation error of the three-point stencil) but degrade with noise (111%, 269%, 825%; 77, 138 and 188 of 414 values negative). The NN stays at 0.93–1.63% median (worst 3.55%): the calibration acts as a robust regulariser, not an intrinsically better differentiation method. Its density is not guaranteed non-negative (τ = 0.123: up to 13.2% of points, negative mass up to 1.3×10⁻³).

**Claim supported.** With a known density, the NN density's median relative L¹ error stays at 0.93-1.63% (worst case 3.55%) at every noise level from none to 1.0 vol pt, whereas the raw second difference degrades from 0.19% on exact prices to 825% at 1.0 vol pt.

**Limitation.** The NN calibration acts as a robust regulariser and is not an intrinsically better differentiation method (the raw second difference is more accurate on exact data), its density is not guaranteed non-negative (up to 13.2% of the dense points at τ = 0.123), and the noise here is i.i.d. whereas the DAX prices fail through piecewise-linear structure (Figure 1).

| noise (vol pts) | raw second difference: median % (min-max) | NN density: median % (min-max) | raw second-difference values below zero |
| --- | --- | --- | --- |
| 0 | 0.19 (0.12-0.43) | 1.08 (0.2-1.7) | 0 of 414 |
| 0.1 | 111 (55-210) | 1.01 (0.3-1.4) | 77 of 414 |
| 0.3 | 269 (199-631) | 0.93 (0.4-2.0) | 138 of 414 |
| 1.0 | 825 (530-1738) | 1.63 (0.4-3.6) | 188 of 414 |

**Proposed manuscript sentences.**

1. Figure A1 repeats the density extraction where the density is known: the paper's synthetic local volatility (eq. 4.1) on the DAX 7 August strike ladder, with prices from a Dupire PDE solve (within 0.037 index points of the fine-grid truth) perturbed by independent Gaussian implied-volatility noise, unrounded, of 0.1, 0.3 and 1.0 vol pt (5 maturities × 2 seeds per level).
2. On exact data the raw second difference is the more accurate estimator (median relative L¹ error 0.19% against 1.08% for the NN density, the former being the truncation error of the three-point stencil), but its error rises to 111%, 269% and 825% with noise, with 77, 138 and 188 of 414 values negative.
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

> Mean over strikes of |FD<sub>h</sub>−AD|/max AD for the DAX price network of Figure 1, where AD is the nested automatic second derivative and FD<sub>h</sub> a central difference of step h. Line: mean over the five maturities; band: their range. Fitted slopes −1.97 (h ≤ 1, 4 points) and +1.90 (h ≥ 200, 3 points) are consistent with float32 round-off ∝ h⁻² and truncation ∝ h² (dashed references). The smallest difference on the step grid, 1.5×10⁻⁴, is at h = 50 (vertical line), which is also the at-the-money strike spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation, so the spikes of Figure 1(b) come from the prices, not from finite differencing as such. This validates only the extraction of ∂²C<sub>NN</sub>/∂K² from the network, not the calibration or the density; the reported densities use automatic differentiation, and Figure 4's digital probability uses a first difference of the network prices.

**Claim supported.** For the trained network, central finite differences of the price converge to the automatic second derivative with fitted log-log slopes −1.97 (h ≤ 1) and +1.90 (h ≥ 200), consistent with float32 round-off ∝ h⁻² and truncation ∝ h², and the smallest mean difference on the step grid (the grid minimum), 1.5×10⁻⁴ of the peak, at h = 50, the at-the-money strike spacing of the quotes (50).

**Limitation.** It is an implementation check of the derivative extraction only: the two slopes rest on 4 and 3 points, and the check says nothing about the calibration or the density.

**Proposed manuscript sentences.**

1. Figure A2 checks the extraction of ∂²C<sub>NN</sub>/∂K² from the trained network: for the DAX price network of Figure 1, the mean over strikes of |FD<sub>h</sub> − AD|/max AD, between a central difference of step h and the nested automatic second derivative, is plotted against h for the 5 maturities (mean line, range band).
2. The difference falls as h⁻² for small steps and rises as h² for large steps (fitted slopes −1.97 on 4 points and +1.90 on 3 points), the signatures of float32 round-off and truncation error, with the smallest difference on the step grid, 1.5×10⁻⁴, at h = 50 (the grid minimum), the at-the-money strike spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation, so the spikes of Figure 1(b) come from the prices, not from finite differencing as such.
3. This validates the implementation of the extraction only; the reported densities use automatic differentiation, and the digital probability of Figure 4 uses a first difference of the network prices.

**Establishes:** that automatic differentiation and finite differences of the same network agree where both are accurate and fail in the expected, understood ways elsewhere, and that finite differencing the smooth network at the quote spacing is harmless.

**Does not establish:** that the calibration or the density is correct (the validation evidence is Figure 2 and Figure A1), that the grid minimum at h = 50 is an optimum (it is the smallest value on the step grid, not a fitted minimum of the difference curve) or that h = 50 is numerically optimal for anything but this finite-difference cross-check, that finite differencing is harmless for the reported probabilities in general (Figure 4 uses one), or that the slopes are precise (fitted on only 4 points for h ≤ 1 and 3 points for h ≥ 200).

**Further limits and notes.**

- Mean difference, in units of the density peak: 25.9 at the smallest step (h = 0.1) and 1.3×10⁻² at the largest (h = 800); at h = 50 the largest single value over maturities and strikes is 2.2×10⁻³ and the per-maturity means span 1.3×10⁻⁴-1.9×10⁻⁴.
- The comparison grid is K = 100-15000; the retained mass of the unclipped density on it is 0.9995-0.9996.
- The grid minimum at h = 50 is the smallest value on the step grid, where float32 round-off and truncation error roughly balance for the smooth network; it is not a fitted optimum (the difference curve may dip lower between neighbouring grid steps). It is not a recommendation for differencing quotes, and it says nothing about the 0.001 reporting precision of the prices, which limits the second differences of Figure 1 separately.
- The grid minimum sits at h = 50, which equals the at-the-money strike spacing of the quotes (50 index points); this link to Figure 1 is what lets the caption say that the spikes of Figure 1(b) come from the prices.
- Network: the caption's "the DAX price network of Figure 1" names the network that the sweep of Figure A2 uses, the model of the 7 August 2001 quotes (`nbexpk7`, the model that Figure 1 evaluates; the sweep is cached in `provenance/w0_caches/fig3_data.npz`). The earlier wording "the same trained price network" did not say which network it was.

**Left out of the caption for length (70-225 words).** The per-maturity spread of the minimum (1.3×10⁻⁴-1.9×10⁻⁴) and its largest single value (2.2×10⁻³); the mean difference at the two ends of the step range; the comparison grid and its retained mass.

### Figure S1: realised DAX over the full window (sensitivity of Figure 5 to the window)

- figure: `out/pdf/F5S_realised_extended_window.pdf`, `out/png/F5S_realised_extended_window.png`; supplementary, outside the numbered sequence
- data and metrics: `data/realised.npz` (arrays), `data/realised.json` (the committed 316-close analysis, discounted at 4.5%); the aligned-window reference is `data/realised_aligned.json`
- numbers: `pfnumbers/realised.py` (macros `PFRealisedExt...`, read from `data/realised_aligned.json`)
- code: `render/realised.py` (`render_extended`), `extract/realised.py`, `tests/test_realised.py`

**Caption (final).**

> Sensitivity to the realised window. Same construction as Figure 5, but the realised window runs from 7 Aug 2001 to 1 Nov 2002 (316 closes), which extends 4.4 months beyond the longest expiry. Discounted at 4.5%, the rate of the earlier version of this figure; Figure 5 uses the model rate, 4.0%. The additional observations strengthen the negative realised skew: 5/50/95% quantile skewness −0.55 here, against −0.27 for the aligned window at the same 4.5% rate (−0.29 in Figure 5 at 4.0%); at 4.0% the full-window value is −0.56 (Table 5). The realised curve's shape also departs from the implied curves, with a shoulder on its left flank. A sensitivity result, not the main comparison.

**Claim supported.** Over the full 316-close window (7 Aug 2001 to 1 Nov 2002), discounted at 4.5% as in the original analysis, the realised 5/50/95% quantile skewness is −0.55 (−0.56 at 4.0%; the 25/50/75% quartile form is −0.48 at 4.5%), more negative than the −0.27 of the aligned window at the same rate and the −0.29 of the main Figure 5 at 4.0%, so the 95 closes after the longest expiry strengthen the negative realised skew; this is a sensitivity result, not the main comparison.

**Limitation.** The window runs 4.4 months past the longest expiry, so its left tail lies after every implied horizon (all 67 closes more than one standard deviation below the mean fall after the expiry); its lag-1 autocorrelation, 0.99, is the pairwise Pearson correlation of consecutive standardised closes; the comparison with the implied densities is qualitative only, and no forecast or goodness of fit is implied.

**Further limits and notes.**

- Rate: Figure S1 is discounted at 4.5%, the rate of the original analysis, so that it reproduces that analysis' −0.55; the main Figure 5 uses the calibrated model's 4.0%. Figure S1 therefore differs from Figure 5 in the window and in the rate. The caption states the rate and gives both same-rate comparisons: −0.55 against −0.27 at 4.5%, and −0.56 against −0.29 at 4.0%. Figure S1 is not recomputed at 4.0%, because it must reproduce the original 4.5% result.
- Table 5 (in the Figure 5 section above; the booklet and the deck show it) gives every value of Figure S1, and the aligned-window values it is compared with, each with its discount rate. No interval is reported for the realised skewness; a block-bootstrap or rolling-start interval is a follow-up, not done (section 7).
- Wording of the rate (cold read 3): the caption calls the 4.5% "the rate of the earlier version of this figure", not "the rate of the original analysis", which names a document that a reader of the paper does not have; the earlier version is the 316-close figure of the original analysis, whose −0.55 this figure reproduces. The 4.0% value (−0.56) stays in the caption and in Table 5.
- Shape of the realised curve (cold read 3): the caption says that the realised curve's shape also departs from the implied curves, with a shoulder on its left flank. Read from the plotted curve (the full-window kernel density of `data/realised.npz`): its slope falls from 0.15 at z = −2 to 0.05 at z = −1.5, the density stays at 0.16-0.17 from z ≈ −1.5 to z ≈ −0.8 (a weak local maximum at z = −1.0), and it then rises steeply to the peak at z = 0.65, whereas the slope of each of the five implied curves stays above 0.11 over z = −1.6 to −0.4. The caption gives no z value, because a position read from a plot is not a data value and the captions carry no number that is not a macro; the test suite recomputes the feature from the array.

## 3. Regeneration

```
cd Synthetic_Data_Tensorflow_Advanced
python -m paper_figures.build_all             # renders the 7 figures and the supplementary Figure S1 from data/, numbers, booklet, gray proofs, this file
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

Outputs: `out/pdf`, `out/png` (figures; the supplementary Figure S1 is `F5S_realised_extended_window.pdf` and `.png`), `out/gray` (150 dpi grayscale proofs), `out/paper_numbers.tex` and `.json`, `out/forward_density_figures.pdf` (five pages), and this file.

## 4. Provenance

**Sources.** The figures use (i) the merge of the realised-skew branch (`pubfig_realised_*`) into this paper-figure branch, (ii) unmodified snapshots of the two uncommitted worktrees that hold the self-consistency inputs (Figure 2) and the implied-volatility and Black-Scholes inputs (Figures 3 and 4), copied under `provenance/snapshots` with sha256 hashes in `provenance/PROVENANCE.json` (copy, never move; working-tree bytes authoritative; staged and unstaged patches saved), and (iii) the pinned caches of this branch; since correction pass v2 the inputs that used to be read from elsewhere in the repository also have byte-identical copies inside the package (below).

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
- **Discount rate.** The main Figure 5 is discounted at the model's 4.0% (aligned window: −0.29, against −0.27 at the original 4.5%); the supplementary Figure S1 keeps the original 4.5% (full window: −0.55); at 4.0% the full-window quantile skewness is −0.556, against −0.553 at 4.5%.
- **Horizon.** The window of the main Figure 5 ends at the longest expiry (221 closes, −0.29); the full window of Figure S1 runs 4.4 months past the longest expiry, and every close more than one standard deviation below the mean of the full window falls after it (see sections 6 and 7).
- **Clipping.** Route A, the NN density, is clipped at zero and renormalised in Figures 2 and 5; Figures 1, 3 and 4 use the raw, unclipped density.
- **Figure 4(b) connector.** The dotted connector between the excluded τ = 0.123 point and the τ = 0.200 point was removed.
- **Figure 4(a) hatching and the quote-based cross-checks.** In R2 panel (a) was dotted beyond x ≈ 0.21; since R3 that wing, the start of the Figure 3 upside shortfall, is hatched and the NN line is solid throughout, so that dotting means only "outside the quoted or trained strike range" (section 5). The caption adds the model-free brackets of the probability from first differences of the quotes (panel (b)) and the skewness from first differences of the quotes (defined at τ = 0.123, 0.373 and 0.603; only an upper bound at τ = 0.200 and 0.871).
- **Notation.** τ labels maturities; T appears only in S<sub>T</sub>, F<sub>T</sub> and e<sup>rT</sup>; "T = τ" is defined in the Figure 1 caption (T, the time to expiry in years, and the forward F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>) and restated in the Figure 4 caption; Q, the risk-neutral measure, is defined in the Figure 1 caption.
- **Static no-arbitrage.** The network violates static no-arbitrage in the far extrapolated left tail: its implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is slightly negative (down to −3.0×10⁻⁴, at strikes below the quoted strikes). Because C − (S<sub>0</sub> − K e<sup>−rτ</sup>) = e<sup>−rτ</sup>∫<sub>0</sub><sup>K</sup> Q(S ≤ k) dk, this puts 3 τ = 0.123 prices (K = 3800-4000) below the lower bound S<sub>0</sub> − K e<sup>−rτ</sup>, by 0.13-0.30 index points; those prices have no implied volatility (Figure 3).
- **The 217 prices are reported prices, not quotes in the tick sense.** They are reported to 0.001 index points (prices as small as 0.001 occur; 6 of the 217 are 0.01 or less). Long runs are collinear to within that reporting step: 8 consecutive prices at the money at τ = 0.373 (K = 5850-6200, whose increments alternate between 21.724 and 21.725), and shorter runs on the far upside at τ = 0.123. This is consistent with interpolated or settlement prices. The rounding bound ε = 0.0005 therefore covers rounding only and is a lower bound on the price uncertainty.
- **Thresholds.** The 250-point support margin (line 40) and the 3-vol-point fit tolerance (line 43) are constants of the W2 analysis code `pub_ivbs_analysis.py`. That code was never committed (it is staged-added in the W2 worktree), and it already listed τ = 0.123 as an expected failure (`expected_failed_taus`), so "predefined" cannot be verified from git history. The Figure 4 footnote therefore says "within the adopted 250-point support margin" (correction pass v2); "predefined" was the earlier wording and is mentioned only here and in the quoted old text of sections 6 and 8. This is flagged for the user.
- **Revision R3, appearance (after the second cold reader).** Figure 4(a): the upside-shortfall wing is hatched and the NN line is solid throughout. Figure 4(b): a bracket shows the model-free quote bracket of the probability at every maturity (black, grey for the excluded τ = 0.123; a bar with caps, a short tick where it collapses to a point, an arrow where only an upper bound exists). Figure 2: the strip legend labels both bands. Figure 3: the legend says "reconstructed" for the calls and for the difference to the NN. Figure 1: the legend names the NN density. Figure A2: the vertical line is the "grid minimum".
- **Naming (R3).** One name for e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K²: "NN density", in the captions, the legends and this file. "Recovered density" and the other earlier names are no longer used, except in the quoted old text of sections 6 and 8 and in the one parenthetical gloss at the first mention in the Figure 2 caption, where the name is introduced (correction pass v2; Section 7.2 of the derivation note does the same); "implied" in Figure 5 refers to the NN densities.
- **Figure 2 model (R3).** The caption now defines the model: the local-volatility network η is trained jointly with the price network through the Dupire-equation residual (a soft loss).

**No retraining.** Nothing in the package trains, compiles or saves a model; the extractors load frozen weights and evaluate them.

| check | evidence | result |
| --- | --- | --- |
| nbexpk7 weights and metadata (evaluated for F1; the F2 simulation records the same three hashes) | sha256 recorded before any evaluation (`model_integrity_baseline.json`) and re-checked after the F1 inference (`data/dax_rawfd.json`, status `ok` before and `ok` after): `NN_phi_final.keras` `72f94a0754a2a07e...`, `NN_eta_final.keras` `dad28bf4cce30f9c...`, `metadata.json` `c1d58be9b62f273d...` | unchanged |
| synthetic A1 model tree (56 files, restored HPC copy) | tree sha256 `54c64ae49b2218d7...` equals the baseline `model_integrity_fig1_hpc.json` before (`ok`, 56 files) and after (`ok`, 56 files) the inference | unchanged |
| static no-training guard | `prov.static_no_training_guard()` scans 38 source files of the package (snapshots and tests excluded) for Keras entry points that fit, compile, optimise, apply gradients, or save a model or its weights | no hit |
| inference-only evaluations | F1: 1 (price curve of nbexpk7 at tau = 0.373, 1281 strikes, reproducing the cached quote prices).  A1: 3 (`s0.000_seed1` panel (a), `s0.003_seed1` panel (b), `s0.001_seed1` reproduction guard against the cache: bit-identical, max |difference| 0).  A1's three evaluations were run twice (the initial extraction, and a re-extraction after the baseline file's path field was blanked), both times bit-identical to the cache.  Total: 4 distinct evaluations. | inference only |

**Correction pass v2: inputs, paths and the realised window.**

- **In-package inputs.** The extracts that can run from the package read byte-identical copies kept inside it: `provenance/snapshots/realised_W3/` (the five tracked files of the realised-figure branch that `extract/realised.py` reads) and `provenance/w0_caches/` (`fig1_data.npz`, `fig2_data.npz`, `fig3_data.npz`, the pinned `pub3/` caches). The original and the new paths are recorded in `provenance/PROVENANCE.json` (`realised_W3`, `w0_caches`); the earlier snapshots (`selfconsistency_W1`, `ivbs_W2`) are not touched.
- **Path strings.** Re-pointing changes the source-path strings of the regenerated data JSON only; the sha256 values of the `data/*.npz` files do not change (the PDFs, PNGs and the booklet are rebuilt and are not covered by this statement). `data/synth_benchmark.json` keeps the historical repository paths of its inputs (`presentation/figures/forward_density/pub3/`): the full extract of Figure A1 needs the frozen models and was not re-run, and its code now reads the in-package copy of `fig1_data.npz`.
- **Aligned window.** The main Figure 5 uses the 221 closes dated on or before the longest option expiry, 21 Jun 2002 (`data/realised_aligned.npz` and `.json`). The committed 316-close data are the reference of Figure S1: `data/realised.npz` is unchanged and `data/realised.json` differs only in its source-path strings.
- **Rates.** The main Figure 5 is discounted at the model's 4.0%; Figure S1 keeps the original 4.5% so that it reproduces the original 316-close result. Discounting is by the trading-day index divided by 252 in both.
- **Day count and expiry.** τ is ACT/365 (calendar days divided by 365). The 365.25-day rule of `extract/realised.py` gives the same longest expiry, 21 Jun 2002 (318 days, the third Friday of June 2002), but not τ = 0.373 or 0.603, which ACT/365 does. The expiry is derived from τ, not read from the quote files: the CSV files that hold the maturity dates are 0-byte placeholders in this checkout, so the date is not confirmed against the source. If it differs, n changes and Figure 5 is regenerated.
- **Frozen models.** The frozen `nbexpk7` files and the Figure A1 training runs are online-only placeholders in this checkout (the baseline file records their state), so no network was trained or evaluated in this pass; the extracts that were re-run read cached arrays only.

## 5. Role table and style deviations

| role | meaning | appearance (style.py) | used in Figure(s) |
| --- | --- | --- | --- |
| `nn` | NN route (automatic differentiation): NN density, NN price surface, curves derived from the network | `#1f4e8c`, solid, 1.3 pt | 1, 2, 3, 4, A1 |
| `nn_halo` | light underlay when the NN curve overlays the exact density | `#a9c1e3`, solid, 3.2 pt | (not used in the final set) |
| `raw_fd` | raw second differences of the quotes (markers) | `#D55E00`, diamond markers | 1, A1 |
| `raw_fd_faded` | the same, faded: within rounding bound of zero | `#D55E00`, diamond markers, alpha 0.3 | 1 |
| `market` | reported prices (Figure 1); market implied volatilities (Figure 3) | black, circle markers | 1, 3 |
| `truth` | exact density / exact reference | black, solid, 0.9 pt | A1 |
| `lv_sim` | simulated local-volatility model (Figure 2); deviation S2 | black, dashed, 1.0 pt | 2 |
| `band` | grey bands: sampling variability (Figure 2: light, +-2 s.d. of a single run; dark, +-2 s.e. of the 16-run mean) or range over maturities (Figure A2) | `#d9d9d9`, filled span | 2, A2 |
| `bs` | Black-Scholes benchmark | `#7f7f7f`, dashed, 1.1 pt | 4, A2 |
| `realised` | realised DAX distribution | black, 1.5 pt | 5 |
| `zero` | zero line | `#9a9a9a`, 0.5 pt | 1, 2, 3, 4, A1 |
| `shade` | shading: outside the quoted / trained strike range | `#efefef`, filled span | 1, 2, 2 |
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

- **Naming convention:** the density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² is the "NN density" everywhere (captions, legends, this file; the Figure 2 caption adds a one-time gloss at its first mention, section 4); the digital probability is "NN" or "NN digital"; calls obtained by integrating the NN density back to prices are "reconstructed".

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
- "rounded to the nearest 0.01" → reported to 0.001 index point.
- "6-25% negative" → 36 of 207 interior raw-FD estimates are slightly negative, but none exceeds the bound induced by the reporting precision of the prices.
- Old figure references → the final numbering.
- **[fixed]** The roadmap (about line 28) and Section 7 were built around the old deck's three checks (extraction, self-consistency, realised) and did not cover Figures 3, 4 or A1. Correction pass v2: both now state the evidence structure of Figures 1-5, A1 and A2 (no check is called independent, and "three independent checks" is gone), and Section 8 follows it.
- **[open]** Section 7.1, "Away from the money the residual sits at the roundoff floor…", describes the old deck Fig 3 residual strip, which is not in the final Figure A2.
- **[fixed]** Section 7.2: "Their disagreement is a direct, quantitative readout of how close f<sub>dup</sub> actually got to zero — which is precisely what the Kolmogorov–Smirnov distance between the two densities … is measuring" contradicted the Figure 2 caption ("KS is not a direct measure of the Dupire-equation residual": the KS distance also carries Euler time-discretisation error and Monte Carlo noise). Correction pass v2: the paragraph now says that the discrepancy between the NN density and the simulated local-volatility law measures their aggregate numerical disagreement (residual price–volatility inconsistency, Monte Carlo sampling error, time-discretization error and density-processing effects) and is not a direct measurement of the Dupire residual alone; its second half ("close agreement at every maturity, with a small residual at τ = 0.123 resolved above the Monte Carlo sampling reference") is dictated by the user and is kept, with the time-step check added.
- **[fixed]** Section 7.3's hypothetical "left-skewed by a similar order of magnitude" conflicted with the Figure 5 of round R3 (realised quantile skewness −0.553 against −0.148 to −0.171 implied, a factor of about 3.4, itself an artefact of the window). Correction pass v2: "Both distributions exhibit negative asymmetry, but their detailed shapes and skewness magnitudes differ and depend on the realised observation window. The comparison is qualitative only." The note names Figure 5 (horizon-aligned) as the main comparison and Figure S1 as a sensitivity result, and quotes none of their numbers.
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
- "quoted to 0.001" / "quotation step" (earlier captions, `FIGURES.md` and the derivation document) → the prices are reported to 0.001; the rounding bound is a lower bound on the uncertainty. The derivation-document wording "quoted to 0.001 index point", dictated by the user in R2, is replaced in correction pass v2 by "reported to 0.001 index point" (the suggestion listed here in R3 was adopted).
- "Ground-truth accuracy: Figure A1" (earlier Figure 1 caption) → Figure A1 tests i.i.d. implied-volatility noise, not piecewise-linear prices.
- "NN density: nowhere negative inside the quoted strikes", with nothing about the extrapolated tail (earlier Figure 1 caption) → the static-arbitrage disclosure of section 4 is now added.
- "the grey band, ±2 standard deviations across the runs" (earlier `FIGURES.md`, Figure 2 sentence 2) → two bands: the light band ±2 s.d. of a single run, the dark band ±2 s.e. of the 16-run mean.
- "lies inside the Monte Carlo sampling reference at τ = 0.373, 0.603 and 0.871, at its upper edge at τ = 0.200" (earlier `FIGURES.md`, Figure 2 sentence 3) → per-run statements: 15 of 16 runs above the 95th percentile at τ = 0.123, 7 at τ = 0.200, and at τ ≥ 0.373 no difference clearly resolved in single runs.
- "median NN error 0.9-1.6%" (earlier Figure A1 caption and `FIGURES.md`, one decimal) → 0.93-1.63%: one decimal understates the upper end of the range.
- "exact Dupire-PDE prices" (earlier Figure A1 caption) → PDE prices within 0.037 index points of the fine-grid truth, about 73 times the DAX rounding bound; the noise-free case is exact only to that level.
- "exceeds the predefined 3-vol-point tolerance" (earlier Figure 4 caption and `FIGURES.md`) → "above the 3-vol-point tolerance"; "predefined" stayed in the user's verbatim footnote through R3 and was flagged in section 4; correction pass v2 replaces it there too, with "adopted".

### Correction pass v2

Each entry names the old claim, where it appeared and its replacement. **[v2]** marks the entries of this pass; Section 7.1 of the derivation document is not touched.

- **[v2]** Unit mass "by construction": "This makes C(T,0)=S_0 and unit mass hold by construction, not as a fitted property" (deck, mechanism frame); "The exp_k ansatz fixes C<sub>NN</sub>(0, τ) = S<sub>0</sub> at every maturity" (this file, the Figure 3 notes); "fixes C(0) = S0 and unit mass" (`density_validation/README.md`, two places); "Unit mass is a corollary of the slope fix" and "the slope fix from Section 3 is exactly what makes that density integrate to 1" (derivation document, roadmap, Section 5 and Section 8) → the one canonical sentence, verbatim in each place (see the Figure 3 notes). The ansatz fixes the K = 0 call value and slope only; the far-tail slope and C(K) → 0 are not enforced, and nothing here claims them.
- **[v2]** "within the predefined 250-point support margin" (the Figure 4 footnote: `captions.tex`, `extract/bsbench.py`, `data/bsbench.json`, and the deck through the macro) → "within the adopted 250-point support margin". The margin and the 3-vol-point tolerance were never committed, so "predefined" cannot be verified (section 4). The filled τ = 0.2 marker with †, the open τ = 0.123 marker and the 161-point distance are unchanged.
- **[v2]** "calls reconstructed from NN density" (the Figure 3 legend, `render/ivsmile.py`) → "implied volatility from density-reconstructed calls": the plotted line is an implied volatility, as the caption says. Only the legend text changed.
- **[v2]** "NN density (clipped at zero, renormalised)" (first mention in the Figure 2 caption) → the same parenthesis with a one-phrase gloss of the name added at the front, the one gloss of the name in any caption (section 4). To stay within the 225-token budget "mean of 16 runs of 40,000 antithetic Euler paths" now reads "16-run mean, 40,000 antithetic Euler paths each" (two function words fewer; no qualifier removed); "both smoothed with the same Gaussian kernel" is unchanged.
- **[v2]** Derivation document, Section 3: the three bare "(3.9)" cites of WSPG25's ansatz now read "WSPG25's (3.9)", so that none is read as an equation of the document itself (its own exp_k equations are (D.8)-(D.10)). The file has no "(3.9)-(3.10)" cite of its own equations and no "Appendix D"; the "D" of "(D.n)" is the document's own equation prefix. The closing sentence of Section 3 no longer calls the K = 0 boundary "exactly the boundary that matters".
- **[v2]** Derivation document, Section 6: "quoted to 0.001 index point" → "reported to 0.001 index point"; the "36 of 207 … quoted-price precision" sentence is unchanged.
- **[v2]** "Three independent checks" (derivation document, Section 7) and "checked for internal consistency three independent ways" (Section 8) → an "Evidence structure" paragraph for Figures 1-5, A1 and A2; no check is called independent, and Sections 7.2, 7.3 and 8 follow it.
- **[v2]** Day count: Section 7 of the derivation document states τ as ACT/365 (calendar days divided by 365) and notes that the 365.25 rule of the realised-path code gives the same longest expiry, 21 June 2002.
- **[v2]** Figure 5 window and statistic: "the realised window runs 4.4 months past the longest expiry" with the full 316-close window at 4.5% as the main figure (caption, deck, FIGURES, derivation document) → the main figure uses the 221 closes to the longest expiry (21 Jun 2002), discounted at 4.0%: realised −0.29 against −0.17 to −0.15 implied, on the same 5/50/95% quantile statistic. The full window is the supplementary Figure S1 (4.5%, −0.55).
- **[v2]** Figure 5 quartile and autocorrelation wording: the caption says that the 25/50/75 quartile form is also negative for both curves but with magnitudes that differ, and quotes no quartile number; FIGURES gives the labelled supporting table (realised −0.02, implied −0.08 to −0.06). "lag-1 0.993" and "effective sample size 1.2" of the full window are replaced by the aligned window's 0.97 (pairwise Pearson, the caption's value) and 0.94 (standard sample autocorrelation), with effective sample sizes 3.6 and 6.6. The quartile wording is superseded in cold read 3 (below): the caption now says that the quartile form is near zero for the realised curve and larger in magnitude for the implied curves.

### Cold read 3 (the correction round)

Each entry names the old wording, where it appeared and its replacement. **[cr3]** marks the entries of this round.

- **[cr3]** "Market quotes" (the panel (a) legend of Figure 1, the label shared with Figure 3) → "Reported prices" (R5), like the caption's "reported prices (source not documented in the data)": the legend no longer claims a source that the data files do not document.
- **[cr3]** "The 25/50/75 quartile form is also negative for both curves, but with magnitudes that differ" (the Figure 5 caption) → "near zero for the realised curve and larger in magnitude for the implied curves; its values are in Table 5": the realised value (−0.02) is near zero and is no longer called negative, and the caption quotes no quartile number.
- **[cr3]** "Discounted at 4.5%, the rate of the original analysis" (the Figure S1 caption) → "the rate of the earlier version of this figure": the original analysis is not a document that a reader of the paper has; the 4.0% value stays in the caption and in Table 5.
- **[cr3]** "forward F<sub>τ</sub> = S<sub>0</sub>e<sup>rτ</sup>, τ in years" (the Figure 1 caption) → "T = τ, the time to expiry in years; forward F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>", with Q, the risk-neutral measure, defined next to the NN density; "(widest quoted strike range and lowest price misfit of the five maturities)" → "(widest quoted strike range)" and "half the 0.001 reporting step" → "half the reporting step", for the 225-token budget.
- **[cr3]** "(540–1990 at τ = 0.373; Figure 1)" (the Figure 3 caption) → "(at τ = 0.373, K ≈ 540–1990; Figure 1)".
- **[cr3]** "for the same trained price network" (the Figure A2 caption) → "for the DAX price network of Figure 1".

## 7. Limitations and out-of-scope follow-ups

Not done (no retraining and no model evaluation in this round):

- Seed or ensemble bands for the network: every figure uses one trained network.
- An SVI or spline price-surface baseline against the NN.
- The local-volatility surface σ<sub>loc</sub> itself, which these figures never show.
- An A1 scenario with piecewise-linear, rounded synthetic prices (the failure mechanism of the DAX prices); it needs new training, so it is out of scope.
- A DAX-like synthetic density.
- Moving Figure 5 to the appendix (the cold reader found its role unclear; the caption leads with its question and states its limits): a user decision. The window question is settled in correction pass v2: the main figure uses the horizon-aligned window and the full window is the supplementary Figure S1.
- A hollow marker for the extrapolated τ = 0.2 point of Figure 4(b): rejected by a user decision (the filled marker with the † footnote stays).
- Confirming the longest expiry (21 Jun 2002) against the source: it is derived from τ and the third-Friday rule (section 4), not read from the quote files; if the source differs, n changes and Figure 5 is regenerated.
- The far-tail check of the exp_k ansatz (the call price and slope of the frozen `nbexpk7` network at strikes up to 10<sup>6</sup>) was not run in this pass: the frozen model files are 0-byte placeholders in this checkout, so the far-tail statement of Section 5 of the derivation document rests on the structure of the ansatz and is not re-checked numerically.
- A resampling-based KS reference for Figure 2: random 40,000-path subsets. The i.i.d. Kolmogorov reference for 40,000 paths (median 0.0041, 95th percentile 0.0068; `reference_iid` in `data/selfconsistency.json`) would put every run mean below its 95th percentile. The empirical leave-one-out reference is used because it reflects the antithetic sampling actually used.
- An extrapolation constraint that enforces static no-arbitrage in the network's far tails.
- The natural risk-neutral counterpart of an occupation distribution: a time-mixture of terminal densities.
- Scott's KDE bandwidth for the realised density assumes i.i.d. data, while the AR(1) effective sample size is 3.6 (pairwise Pearson) or 6.6 (standard estimator) for 221 closes.
- A block-bootstrap or rolling-start interval for the realised quantile skewness of Figures 5 and S1: the realised value rests on one autocorrelated path (AR(1) effective sample size 3.6 or 6.6). Not done: the scope of Figure 5 is qualitative (the shared sign), so no interval is reported; it is a follow-up (second cold read, finding 4).
- The Figure 2 palette and the dark ±2 s.e. band are the approved design and are not changed (second cold read, finding 7); only the out-of-range region is now labelled in the legend.

Not done after cold read 3 (the correction round):

- (a) A bootstrap interval for the realised quantile skewness (block-bootstrap or rolling-start; the AR(1) effective sample size is 3.6): not done. It is a new analysis outside the qualitative scope of Figure 5, whose caption now says that no sampling interval is given.
- (b) A Q-implied occupation comparison: the realised curve is the occupation density of one path under P, whereas the implied curves are terminal laws under Q, and a time-mixture of the terminal densities would be the like-for-like object. Not done; Figure 5 states that it is a shape comparison only.
- (c) A piecewise-linear, rounded case for Figure A1 and a noise level of 2 vol points (the levels run are 0, 0.1, 0.3 and 1.0 vol points): not done. Both need new training or new noise runs.
- (d) The null distribution of the pooled KS statistic of Figure 2 (all 640,000 paths against the NN density's distribution function): not done. The comparison with the reference scaled by 1/√16 (1.2-3.2 times) is for orientation only, which is why the caption says "suggests", not "resolves".

## 8. Referee findings: closure table (R2)

One row per finding of the hostile referee (1-25) and per main item of the two cold readers (R2 and R3). Where a resolution depended on a boolean of a figure agent, the outcome actually used is stated in the row. Numbers are macros, resolved from `data/*.json`; the retired wordings are quoted here on purpose.

### Hostile referee

| # | Severity | Finding | Resolution | Where |
|---|---|---|---|---|
| 1 | critical | F5 realised window runs past every implied horizon | Committed window kept: the brief forbids changing results. The caption says the window runs 4.4 months past the longest expiry (21 Jun 2002), that every close more than one s.d. below the mean falls after it (outcome used: true, all 67 of 67), and that closes up to the expiry give −0.27. "About 3.4 times" is deleted. The horizon-aligned variant was a user decision (section 7); superseded in correction pass v2: the main Figure 5 now uses the 221 closes to the longest expiry and the full window is the supplementary Figure S1 (rows v2-15 and v2-16). | F5 caption; FIGURES F5; section 4; section 7; `PFRealisedAligned*`, `PFRealisedMonthsPast`, `PFRealisedZlow*` |
| 2 | major | F2(a) plots seed 42 but the caption quotes the 16-run mean | Plots the 16-run mean, with two empirical sampling-variability bands: ±2 s.d. of single runs (light) and ±2 s.e. of the mean (dark). The caption states the largest difference (at most 0.79% of the peak) and the share of the window outside the dark band (over 25%). | `render/selfconsistency.py`; F2 caption; `PFSelfBandSePct`, `PFXSelfBandSePct`, `PFSelfFracOutsidePct` |
| 3 | major | F2(b) inference mixes the mean with single-run reference values; "τ = 0.2 borderline" | Per-run statements: τ = 0.123 (15 of 16 above the 95th percentile); τ = 0.200 (7 of 16; run mean 0.0045 against reference mean 0.0031); τ ≥ 0.373 not clearly resolved per run (outcome used: 4, 1 and 3 of 16 runs above the 95th percentile, Welch t = 1.8, 1.0, 0.9; 1, 1 and 2 runs above the reference maximum; no significance is claimed). Pooled differences are suggested ("suggests a small systematic difference"), not "resolved", at every τ, because the comparison with the 1/√16-scaled reference (1.2-3.2 times) is orientation-only. The clipping contribution is quantified (at most 3.5×10⁻⁴). "borderline" is forbidden. | F2 caption; FIGURES F2; `PFSelfRefMean*`, `PFSelfWelch*`, `PFSelfPooledRatio*`, `PFSelfClipShiftMax` |
| 4 | major | F2(b) reference undefined; verdict depends on its construction | The caption defines the reference: each run against the pool of the other 15, antithetic paths; boxes span median to 95th percentile, ticks mark means. FIGURES reports the runs above the reference maximum (11/1/1/1/2) and the i.i.d. Kolmogorov-reference sensitivity (every run mean below 0.0068). A resampling reference is listed in section 7. | F2 caption; FIGURES F2; section 7; `PFSelfAboveMax*` |
| 5 | major | NN violates static no-arbitrage in the extrapolated tail; undisclosed | F1 caption: the implied distribution function dips below zero outside the quotes. F3 caption: the three prices violate static no-arbitrage; Q falls as low as −3.0×10⁻⁴ below K ≈ 3400. FIGURES F3 gives the mechanism formula. Also disclosed in section 4. F4 states an effect bound (3.0×10⁻⁴, about 1/17 of the smallest accepted difference). | F1, F3 captions; FIGURES F3; section 4; `PFIvsArb*`, `PFBsbArbBound` |
| 6 | major | Price data mis-described ("quoted to 0.001", "quotation step") | Captions now say "reporting step" and "rounding bound ... covers rounding only". Collinearity is disclosed (F1 caption, section 4): "collinear to rounding", largest deviation 0.0003, no exactly zero second difference. "quotation step" is forbidden. The derivation document's user-dictated "quoted to 0.001 index point" was replaced by "reported to 0.001 index point" in correction pass v2 (section 6). | F1 caption; section 4; section 6 |
| 7 | major | F3 upside misfit understated | F3 caption covers three cases: τ = 0.373, from K = 7200 (x ≈ 0.21), 33-99% below the market; τ = 0.871, from K = 8400; τ = 0.123, opposite sign on market prices of at most 0.24. | F3 caption; `PFIvsShort*`, `PFIvsFarUp*` |
| 8 | major | F4 quantile skewness not free of the misfit wing | Adds a quote-based first-difference skewness cross-check (outcome used: all three booleans true, for the defined maturities at τ ≥ 0.373, with upper bounds at τ ≥ 0.373, and with upper bounds at every accepted maturity, so the caption says the same negative sign at every accepted maturity, as upper bounds at τ = 0.2 and 0.871). FIGURES gives the logic of the upper bounds. FIGURES gives the x95 positions (0.18/0.23/0.27) and the table of the quote-based skewness. Panel (a) marks the wing from x ≈ 0.21 (dotted in R2, hatched since R3). | F4 caption; FIGURES F4; `PFBsbQskewQuote*`, `PFBsbXqnf*`, `PFBsbXdotC` |
| 9 | major | τ = 0.200 point is pure extrapolation | Caption: "at τ = 0.2† it rests on extrapolation". The footnote stays verbatim and the filled marker is kept (user decision). FIGURES gives the quotes' first-difference Q at K = 4850 (7.0%) against the network (5.9%) and the 5% quantile K = 4785. | F4 caption; FIGURES F4 |
| 10 | major | Black-Scholes uses the market ATM vol; τ = 0.871 claim | Caption says "market at-the-money-forward implied volatility" and gives the τ = 0.871 excess as a 0.4-vol-point equivalent. FIGURES gives the vol-point equivalents at every accepted τ (10.6, 3.5, 1.5, 0.4) and the network-vs-market ATM gap (0.06-0.84). | F4 caption; FIGURES F4; section 4; `PFBsbExcessVol*`, `PFBsbSigmaGap*` |
| 11 | major | F5 moment-skew sentence wrong scope; nonexistent "supporting table" | Caption: moment skewness (not used) depends on the extrapolated lower tail at every maturity (outcome used: true, the smallest full-minus-quoted gap is 0.19, above the 0.1 threshold). FIGURES has the per-τ table (clipped full support, trained box, quoted range; raw), labelled "clipped". | F5 caption; FIGURES F5; `PFRealisedMom*` |
| 12 | major | F1 "Ground-truth accuracy: Figure A1" overreaches | Caption: "Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices". Section 7 lists the piecewise-linear A1 scenario (needs training; out of scope). | F1 caption; section 7 |
| 13 | minor | F1 pooled within-bound count hides maturity dependence | Caption gives per-τ counts (30 of 60 here; 33 of 56 to 6 of 31). Wording changed to "unresolved sign". ε in index points. Choice of τ explained: widest range, lowest RMS misfit (outcome used: both booleans true); since cold read 3 the caption keeps the widest range and the lowest misfit is stated in the F1 notes (token budget). | F1 caption; `PFDaxWithin*`, `PFDaxInterior*` |
| 14 | minor | F4 digital is a finite difference; A2 says the step matters only for its cross-check | F4 caption says "(central difference)". The A2 caption notes the F4 digital. FIGURES uses h = 10, with h = 5-20 agreeing to 6.2×10⁻⁵. | F4, A2 captions; FIGURES F4 |
| 15 | minor | BS skew range includes the excluded τ | Ranges now cover accepted τ only (−0.17 to −0.15; 0.07 to 0.17). | F4 caption; `PFBsbQskewBsAcc*`, `PFBsbQskewRecAcc*` |
| 16 | minor | F4 and F5 skew ranges differ | F4 is labelled "unclipped" and F5 "clipped"; FIGURES explains the difference (−0.1463 to −0.1693 against −0.148 to −0.171, the same two decimals). | F4, F5 captions; FIGURES |
| 17 | minor | F4(b) connector, y-axis units, mixed notation | Connector removed; y axis in %; τ for labels, T only in S<sub>T</sub>, F<sub>T</sub> and e<sup>rT</sup>, with "T = τ" stated once. | `render/bsbench.py`; F4 caption |
| 18 | minor | F5 discount rate, mixture design, KDE bandwidth | Caption: "discounted at 4.5%". FIGURES: at 4.0% the full-window quantile skewness is −0.556. Mixture and Scott-bandwidth caveats go in section 7. Correction pass v2: the main figure is discounted at the model's 4.0% and Figure S1 keeps 4.5% (section 4). | F5 caption; FIGURES F5; section 7 |
| 19 | minor | F3 panel letters, legend glyphs, "intrinsic" wording | Panel labels carry τ; legend split by row with distinct glyphs; "discounted intrinsic value" used in both legend and caption. | `render/ivsmile.py`; F3 caption |
| 20 | minor | A1 range rounding understates the upper bound | NN median range shown with 2 decimals (0.93-1.63%). | A1 caption; `caption_extras.py` (`PFXSynthNNMed*`) |
| 21 | minor | A1 description (noise model, price deviation, (b) NN typicality, NN negativity, seeds) | Caption covers PDE prices within 0.037 of the truth (rounded up: the largest gap is 0.0363, which exceeds the nearest-rounded 0.036, so "within" that value would be false), independent unrounded Gaussian implied-vol noise, (b) NN 0.88% (median 0.93%), NN negativity at τ = 0.123 (up to 13.2% of points), and seed 1. | A1 caption; FIGURES A1 |
| 22 | minor | F2 wording (clipping, kernel, ladder) | Caption: "clipped at zero, renormalised"; "same Gaussian smoothing"; single runs. FIGURES gives the bandwidth (109) and the ladder margin (0.5 s.d.). | F2 caption; FIGURES F2 |
| 23 | minor | "predefined" unverifiable | Removed from the tolerance. Kept in the user's verbatim footnote through R3 and flagged (section 4, final report); replaced there by "adopted" in correction pass v2 (rows v2-2 and section 6). Tolerance-robust interval [0.6, 4.1) added to FIGURES. | F4 caption; section 4; `PFBsbTolRobust*` |
| 24 | minor | FIGURES.md internal inconsistencies | Fixed, in the figure sections of this file: (a) the Figure 2 "left out" list no longer names the reference definition, the antithetic paths and the single-run ladder, which the caption now carries; (b) the 5% quantile at τ = 0.2 is given as 15 points below the lowest quote (unclipped, Figure 4) and −20 points (clipped, Figure 5), each labelled; (c) the Figure 2 sentences about one grey band and a mean KS "inside" the reference are replaced by two bands and per-run statements; (d) Figure 4 "wherever the smile is fitted" is replaced by "where the threshold lies inside the quoted strikes" and the market volatility; (e) the F4 and F5 skewness ranges are labelled unclipped and clipped; (f) "at most 0.8%" is replaced by the upper bound 0.79%; (g) "quoted prices", "quote-precision bound" and "ground truth" in Figure 1 are replaced by "reported prices", "rounding bound" and "known truth"; (h) "beyond K = 8200, at tiny prices" in Figure 3 is replaced by the shortfall from K = 7200, where the market price is 7.6; (i) the table the Figure 5 caption called "supporting" is now the per-maturity table above it, and the caption no longer refers to it; (j) "inside the predefined 250-point support margin" no longer appears in the prose, only in the user's footnote (which says "adopted" since correction pass v2); (k) the caption-budget sentence and the "left out" headings state the current word budget. | FIGURES sections 2 and 4 |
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

### Correction pass v2

One row per change of the pass. "Where" names the file or section.

| # | Finding | Resolution | Where |
|---|---|---|---|
| v2-1 | The deck, this file, the derivation document and the density README said the exp_k ansatz makes unit mass hold "by construction" | The canonical sentence, verbatim: the ansatz fixes the K = 0 call value and slope, hence the left-boundary contribution to normalization; unit mass needs the far-tail call slope to vanish, which is not enforced (nor is C(K) → 0); 0.9995–0.9996 of the mass is retained on the grid. Nothing is claimed by construction beyond the K = 0 value and slope. | deck mechanism frame; FIGURES Figure 3 notes; derivation document (roadmap, Section 5, Section 8); `density_validation/README.md` (two places) |
| v2-2 | Figure 4 footnote: "predefined" cannot be verified from git history (section 4) | "within the adopted 250-point support margin"; the filled τ = 0.2 marker with †, the open τ = 0.123 marker and the 161-point distance are unchanged; "predefined" remains only in the section 4 disclosure and in the quoted old text | `captions.tex`; `extract/bsbench.py`; `data/bsbench.json`; section 4 |
| v2-3 | The Figure 3 legend named the plotted line "calls reconstructed from NN density" | "implied volatility from density-reconstructed calls" (legend text only; `data/ivsmile.npz` and `data/ivsmile.json` are unchanged) | `render/ivsmile.py` |
| v2-4 | The Figure 2 caption used "NN density" without saying what it is | One parenthetical gloss of the name at its first mention, the only one in any caption (section 4); the caption stays within its 225-token budget | `captions.tex`; section 4 |
| v2-5 | Derivation document, Section 3: bare "(3.9)" cites could be read as the document's own equations | "WSPG25's (3.9)" (three cites); the file has no "(3.9)-(3.10)" cite of its own equations and no "Appendix D" | derivation document, Section 3 |
| v2-6 | Derivation document, Section 5: "unit mass is a corollary of the slope fix" | New heading "Unit mass: the left-boundary slope is fixed; the far-tail slope is not enforced by the ansatz"; the identity (D.14) is kept; the canonical sentence replaces the paragraphs and (D.15) | derivation document, Section 5 |
| v2-7 | Derivation document, Section 6: "quoted to 0.001 index point" | "reported to 0.001 index point"; the 36-of-207 sentence is unchanged | derivation document, Section 6 |
| v2-8 | Derivation document, Section 7.2: the KS distance as "a direct, quantitative readout" of the Dupire residual | The discrepancy between the NN density and the simulated local-volatility law is an aggregate numerical disagreement (residual price–volatility inconsistency, Monte Carlo sampling error, time-discretization error, density-processing effects), not a direct measurement of the Dupire residual alone; the empirical conclusions are kept, with the time-step check | derivation document, Section 7.2 |
| v2-9 | Derivation document, Section 7.3: "left-skewed by a similar order of magnitude" | "Both distributions exhibit negative asymmetry, but their detailed shapes and skewness magnitudes differ and depend on the realised observation window. The comparison is qualitative only."; Figure 5 (horizon-aligned) is the main comparison and Figure S1 a sensitivity result; the note quotes no Figure 5 numbers | derivation document, Section 7.3 |
| v2-10 | "Three independent checks", "independent validations" | An "Evidence structure" paragraph (Figures 1-5, A1, A2); no check is called independent; Section 8 rewritten to match | derivation document, Sections 7 and 8 |
| v2-11 | The day count of τ was not stated | ACT/365 (calendar days divided by 365); the 365.25 rule of the realised-path code gives the same longest expiry, 21 June 2002 | derivation document, Section 7 |
| v2-12 | Figure numbering in the derivation document | Checked: every figure reference already uses the final numbering (Figures 1-5, A1, A2); S1 is named only as the planned supplementary figure | derivation document |
| v2-13 | "quoted to 0.001" wording in this file's section 6 and in closure row 6 | "reported to 0.001 index point"; the quoted old wording is kept where it names the retired claim | this file, sections 6 and 8 |
| v2-14 | `docs/DAX_ANALYSIS.md` and `density_validation/README.md` | The DAX Figure 4 row had neither "predefined" nor unit-mass wording; its Figure 2 and 4 rows now use "NN density" and "suggests a small systematic difference", and its Figure 5 row is updated to the aligned window at 4.0%, naming both skewness measures (v2-15). The README had no "quoted to 0.001"; its unit-mass sentences are replaced (v2-1) and "two independent readings" now reads "two readings". | `docs/DAX_ANALYSIS.md`; `density_validation/README.md` |
| v2-15 | The main Figure 5 window ran 4.4 months past the longest expiry, so the realised statistic (−0.55) was set against implied curves that end earlier | The main figure uses the 221 closes from 7 Aug 2001 to the longest expiry, 21 Jun 2002, discounted at 4.0%: realised −0.29 against −0.17 to −0.15 implied on the same 5/50/95% quantile statistic; the caption states the window and points to Figure S1 | F5 caption; deck; booklet; FIGURES F5; `extract/realised.py`; `data/realised_aligned.*` |
| v2-16 | The full 316-close window | Kept as the supplementary Figure S1 (4.5%, reproducing the original −0.55) with its own caption, a backup deck frame after A2 and a booklet page after A2; the main sequence stays Figures 1-5, A1-A2 | `captions.tex` (`\PFcapRealExt`); deck; booklet; FIGURES S1 |
| v2-17 | The Figure 5 quartile statement could be read as a matching body asymmetry | The caption says that the 25/50/75 quartile form is also negative for both curves but with magnitudes that differ, and quotes no quartile number; FIGURES gives the supporting table and says that the realised value (−0.02) is close to zero and the implied values (−0.08 to −0.06) are larger in magnitude; the caption wording is superseded in cold read 3 (near zero for the realised curve, section 6) | F5 caption; FIGURES F5 table and notes |
| v2-18 | The lag-1 autocorrelation estimator was not stated, and the value depends on it | The caption keeps the pairwise Pearson value (0.97); FIGURES names both estimators (Pearson 0.97, standard sample autocorrelation 0.94) and both effective sample sizes (3.6, 6.6); the Figure S1 notes give the Pearson lag-1 only (0.99) and no effective sample size | FIGURES F5 notes and S1 |
| v2-19 | Each window is standardised on its own mean and standard deviation, so the counts below z = −1 differ between windows | Stated: 67 in the full window (all after the expiry), 36 in the aligned window | FIGURES F5 notes |
| v2-20 | The expiry date of the aligned window is derived from τ, not read from the quote files | Derived under both day counts and the third-Friday rule; flagged as not confirmed against the source in section 4, section 7 and the Figure 5 notes | section 4; section 7; FIGURES F5 notes |
| v2-21 | Inputs read from outside the package (the realised-figure files, the `pub3/` caches) | Byte-identical in-package copies (the provenance snapshots `realised_W3` and `w0_caches`); source-path strings re-pointed; the sha256 values of the `data/*.npz` files unchanged (the rebuilt PDFs, PNGs and booklet are not covered); `data/synth_benchmark.json` keeps its historical paths | section 4; `provenance/` |
| v2-22 | The registry macros of the implied quartile skewness carry the name of a statistic that the captions and FIGURES prose must not use | Aliases `PFXRealisedQuartileImpliedLo`, `PFXRealisedQuartileImpliedHi` and `PFXRealisedQuartileImplied` with the maturity words One to Five (`caption_extras.py`) read the same data path in the same format; only the aliases are used in the captions and the template | `caption_extras.py` |
| v2-23 | The far-tail condition of the exp_k ansatz is not enforced | Not re-checked numerically in this pass: the frozen model files are placeholders (section 7); the unit-mass text claims only what the ansatz fixes | section 7; derivation document, Section 5 |

### Second cold read (final booklet)

A second cold read of the final booklet, after correction pass v2 (the earlier ones are "Cold reader" and "Cold reader 2 (final booklet)" above). One row per finding, with its outcome: fixed, or not adopted with the reason. R4 is the revision that changed the Figure 2 and Figure 4 renders.

| # | Finding | Resolution | Where |
|---|---|---|---|
| scr-1 | Figure 1: the source of the "market quotes" is not stated | Fixed: the caption calls them "reported prices (source not documented in the data)"; the data files do not name a source | F1 caption; F1 notes |
| scr-2 | Figure 5 cites "the FIGURES.md supporting table", a file a reader of the paper does not have | Fixed: the caption cites Table 5, which the booklet prints under Figure 5 and the deck shows in a backup frame; one source, `table5.tex`, also generated into this file | F5 caption; `table5.tex`; booklet; deck; F5 section |
| scr-3 | Figure 4(b): the grey bracket and the arrow are not in the legend | Fixed in part (R4): the arrow has the legend entry 'upper bound only'. The grey bracket already used the bar-and-caps glyph and is not in the legend; it is shown as a tick at this scale, and the notes say so (the excluded τ = 0.123; an upper bound at τ = 0.2) | `render/bsbench.py` (R4); F4 notes |
| scr-4 | Figures 5 and S1: the sign of the realised skewness rests on one autocorrelated path | Not adopted: no block-bootstrap or rolling-start interval, because the scope of Figure 5 is qualitative; it is a follow-up | section 7; F5 notes |
| scr-5 | Figure S1 changes the window and the rate together | Not adopted, with the reason: S1 is not recomputed at 4.0%, because it must reproduce the original 4.5% result (−0.55). What changed: the caption now states the rate (4.5%, the original analysis; Figure 5 uses 4.0%), and Table 5 gives the 4.0% value (−0.56) | S1 caption; Table 5; S1 notes |
| scr-6 | Figure 4: the NN lies below the τ = 0.603 bracket, which the caption did not say | Fixed: the caption says "just below the τ = 0.603 bracket" (0.17 percentage points below its lower end; within 0.2) | F4 caption; F4 notes |
| scr-7 | Figure 2: the shading and the palette are hard to read | Fixed (R4): the out-of-range region is labelled in the legend. Not adopted: the palette and the dark band are the approved design | `render/selfconsistency.py` (R4); section 7 |
| scr-8 | Figure 1 and Figure A1 do not test the defect of the data: A1 tests i.i.d. noise only | Not adopted in this pass: a linearised-price (piecewise-linear, rounded) A1 case needs new training; the F1 caption says that A1 tests i.i.d. noise, not piecewise-linear prices | section 7; F1 caption |
| scr-9 | Figure 3: "below K ≈ 3400" does not say at which maturity | Fixed: the caption states "below K ≈ 3400 at τ = 0.123 (540-1990 at τ = 0.373; Figure 1)" | F3 caption; F3 notes |
| scr-10 | Notation: r, F<sub>τ</sub> and Q are not defined | Fixed: the Figure 1 caption defines S<sub>0</sub> = 5752.51, r = 0.04 and the forward F<sub>τ</sub> = S<sub>0</sub>e<sup>rτ</sup> (τ in years); Table 5 defines P and Q (physical and risk-neutral measure); the forward is written F<sub>T</sub> with T = τ since cold read 3 (row cr3-10) | F1 caption; Table 5 |

### Cold read 3 (final booklet, after the correction round)

A third cold read, of the final booklet after the correction round (the earlier ones are "Cold reader", "Cold reader 2 (final booklet)" and "Second cold read (final booklet)" above). One row per finding of the second cold read, with its outcome: fixed, fixed in part, or not adopted with the reason. R5 is the revision that changed the Figure 1 and Figure 4 legends.

| # | Finding | Resolution | Where |
|---|---|---|---|
| cr3-1 | Figure 1: the legend says "Market quotes" while the caption says "reported prices" and that the source is not documented | Fixed: the legend reads "Reported prices" (R5) and the caption says "reported prices (source not documented in the data)" | Figure 1 legend (R5); F1 caption |
| cr3-2 | Figure 5: the caption calls the realised quartile skewness (−0.02) "also negative" | Fixed: the caption says that the quartile form is near zero for the realised curve and larger in magnitude for the implied curves, and that its values are in Table 5; no quartile number is quoted and the realised value is not called negative | F5 caption; Table 5 |
| cr3-3 | Figure 5: no interval is given, and the effective sample size is only in Table 5 | Fixed in part: the caption gives the effective sample size (3.6, Table 5) and says "no sampling interval is given". Not adopted: a bootstrap interval, which is a new analysis outside the qualitative scope of Figure 5 (section 7) | F5 caption; section 7 |
| cr3-4 | Figure 2: the single-run band invites the reading "agrees within noise" | Not adopted: the band is the approved design. The caption states the conclusion: resolved over 25% of the plotted strikes, within single-run variability | F2 caption; section 7 |
| cr3-5 | Figure 4(b): the grey bracket and the arrow are not explained | Fixed: the legend entries 'excluded (open; grey bracket)' and 'upper bound only' (R5) | `render/bsbench.py` (R5); F4 notes |
| cr3-6 | Figure 4(b): the extrapolated τ = 0.2 point is drawn like the accepted points; a hollow marker is proposed | Not adopted: the filled marker with † is the user's decision, and the footnote stays verbatim | F4 caption; section 7 |
| cr3-7 | Figure 5: the occupation density of one path is set against terminal Q laws | Not adopted as a change: the caption says "a shape comparison only". A Q-implied occupation comparison is listed in section 7 | F5 caption; section 7 |
| cr3-8 | Figure S1: the window and the rate change at once | Fixed in part: the caption states the rate as the rate of the earlier version of this figure (4.5%), gives the 4.0% value (−0.56, Table 5) and names the shape difference (a shoulder on the left flank). Not adopted: S1 is not recomputed at 4.0%, because it must reproduce the original 4.5% result (−0.55) | S1 caption; Table 5; S1 notes |
| cr3-9 | Figures 1 and 3: the sign of the implied distribution function, and at which maturity | Fixed: the Figure 1 caption says that the sign is the same at every maturity (outcome used: true at all five), and the Figure 3 caption states the maturity of each strike range ("at τ = 0.373, K ≈ 540-1990") | F1 and F3 captions; F1 and F3 notes |
| cr3-10 | Notation: F<sub>τ</sub> against F<sub>T</sub>, T defined late, Q before its definition, x | Fixed in part: the Figure 1 caption defines T = τ and F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup> and writes F<sub>T</sub> throughout, and defines Q, the risk-neutral measure, before its use in Figures 4 and 5. Not changed: x = log(S<sub>T</sub>/F<sub>T</sub>) is defined in the Figure 4 caption, and the Figure 3 caption, which comes first, still writes x ≈ 0.21 | F1 caption; F1 notes; F3 and F4 captions |
| cr3-11 | Figure A1: no piecewise-linear case and no 2 vol-pt noise level | Not adopted in this pass: both need new training or new noise runs; listed in section 7 | section 7 |
| cr3-12 | Figure A2: "the same trained price network" does not say which network | Fixed: "the DAX price network of Figure 1" | A2 caption |
