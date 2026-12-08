# DAX PDF Analysis Scripts

December 2025 workflows for validating legacy DAX call-option models (Aug 7–9, 2001) with the Advanced pipeline’s PDF machinery.

## Two paths

| Path | Scripts | Output prefix | Mechanism |
|------|---------|---------------|-----------|
| **Pipeline** | `run_dax_{7,8,9}aug.py` | `pdf_analysis_<timestamp>` | `DupirePipeline` + `DupirePipelineConfig.analysis_only()` → `stage3_pdf_analysis()` |
| **Direct** | `run_dax_{7,8,9}aug_direct.py` | `pdf_analysis_direct_<timestamp>` | `load_trained_models()` + `PDFAnalyzer` directly; no pipeline orchestration |

Batch entry: `run_dax_market_data.py` (`--pipeline`, `--direct`, or both).

**IBP comparison (legacy vs corrected φ̃):** `examples/run_dax_ibp_comparison_plots.py` → `plots/ibp_comparison_dax/{7aug,8aug,9aug}/{pre_correction,pretrained}/` (retrained deferred).

Shared logic: [`examples/dax_analysis_common.py`](../Synthetic_Data_Tensorflow_Advanced/examples/dax_analysis_common.py).

## Forward-looking density result (7 Aug 2001)

[`presentation/journal_forward_density.tex`](../Synthetic_Data_Tensorflow_Advanced/presentation/journal_forward_density.tex) / `.pdf` — a finished,
self-contained result, distinct from the pipeline/direct validation
scripts above: recovers the full risk-neutral density of the DAX at every
horizon from a single day's option quotes (7 Aug 2001, 217 calls, 5
maturities) via Breeden–Litzenberger applied to the self-consistent
exp_k-ansatz Dupire PINN calibration `nbexpk7` — no historical prices, no
forecasting model.

The evidence is the final seven-figure paper set (five main figures, two appendix figures), built in
[`paper_figures/`](../Synthetic_Data_Tensorflow_Advanced/paper_figures/) (2026-10-25).
[`paper_figures/FIGURES.md`](../Synthetic_Data_Tensorflow_Advanced/paper_figures/FIGURES.md) is the manifest of this set.
The files are under `Synthetic_Data_Tensorflow_Advanced/paper_figures/out/pdf/` (vector PDF) and `.../out/png/` (PNG).
The rows below summarise the final captions (`paper_figures/captions.tex`, numbers resolved in `paper_figures/out/paper_numbers.tex`); if they ever differ, the captions and FIGURES.md are authoritative.

| Figure | Placement | Check | Result | File |
|---|---|---|---|---|
| Figure 1 | main | Real DAX: NN density vs raw finite differences of quotes | raw second differences of the prices are isolated spikes (2.7–6.9× the NN density peak) between values within the rounding bound of zero (97 of 207 interior values; the bound uses ε = 0.0005, half the 0.001 reporting step, and covers rounding only); 36 of 207 are negative, none beyond the bound, so their sign is unresolved, not a negative probability; the prices are piecewise linear (8 collinear to rounding at τ = 0.373, K = 5850–6200), so curvature collects at the kinks; the NN density is one smooth estimate, non-negative inside the quoted strikes, but its implied distribution function 1 + e^(rτ)∂C_NN/∂K is slightly negative far below the quotes (down to −3×10⁻⁴), a static-arbitrage violation (Figure 3) | `F1_dax_rawfd.pdf` |
| Figure 2 | main | NN density vs simulated local-vol model (internal consistency): terminal law of the learned local-volatility model, mean of 16 runs of 40,000 antithetic paths | the 16-run mean is plotted with a residual strip and two sampling bands (±2 s.d. of a single run; ±2 s.e. of the 16-run mean), the difference being at most 0.79% of the peak at τ = 0.373; KS distances are small at every maturity (run means 0.0034–0.0057); the difference is resolved at τ = 0.123 (15 of 16 runs above the Monte Carlo reference's 95th percentile) and, less strongly, at τ = 0.200 (7 of 16); single runs do not clearly resolve a difference at τ ≥ 0.373; pooling all 640,000 paths suggests a small systematic difference at every maturity; KS is not a direct measure of the Dupire residual | `F2_selfconsistency.pdf` |
| Figure 3 | main | Density-reconstructed vs market implied-vol smile | in-sample (RMSE 1.77 vol points pooled over the 5 maturities; 214 of 217 prices have a defined implied vol); the upside shortfall starts at K = 7200 at τ = 0.373, with NN prices 33–99% below the market (at τ = 0.871 from K = 8400); at τ = 0.123 the network genuinely underprices several deep-in-the-money calls, and the three prices below discounted intrinsic value (no defined implied vol) are a static-arbitrage violation, caused by the implied distribution function being slightly negative (down to −3.0×10⁻⁴) below K ≈ 3400, beyond the quotes | `F3_ivsmile.pdf` |
| Figure 4 | main | NN density vs Black–Scholes; downside probability Q(S<0.8F) | Black–Scholes is evaluated at the market at-the-money-forward implied volatility; among the accepted maturities whose threshold lies inside the quotes, the excess of the NN Q(S<0.8F) is clearest at the intermediate ones (7.7% vs 4.7% at τ = 0.373; 12.3% vs 10.4% at τ = 0.603); at τ = 0.871 (16.5% vs 16.0%) it equals the effect of a 0.4-vol-point change in the at-the-money volatility; τ = 0.2 rests on extrapolation (3.5% vs 0.8%); τ = 0.123 is excluded (nearest-quote implied-vol error 4.12 vol points, above the 3-vol-point tolerance); NN 5/50/95% quantile skewness is −0.17 to −0.15 (τ ≥ 0.2) against +0.07 to +0.17 for Black–Scholes, and the quotes' own first differences give the same negative sign at every accepted maturity (as upper bounds at τ = 0.2 and 0.871) | `F4_bsbench.pdf` |
| Figure 5 | main | Option-implied densities vs realised DAX path (qualitative; Nicolas's discounted-DAX method), horizon-aligned window | a shape comparison only, not a forecast or goodness-of-fit test: the realised path is the 221 closes from 7 Aug 2001 to the longest expiry (21 Jun 2002), discounted at 4.0%; both are negatively asymmetric on the 5/50/95% quantile measure (realised −0.29, implied −0.17 to −0.15) and the 25/50/75% quartile form is also negative for both curves, but the realised value is close to zero and the implied ones are larger in magnitude (the values are in the FIGURES.md supporting table), so the sign is the only thing shared and shapes and magnitudes differ; the full 316-close window, which runs 4.4 months past the longest expiry, is the supplementary Figure S1 (5/50/95% quantile skewness −0.55 at 4.5%); one autocorrelated ℙ-path occupation distribution (lag-1 0.97, pairwise Pearson) vs. ℚ terminal densities | `F5_realised.pdf`; Figure S1: `F5S_realised_extended_window.pdf` |
| Figure A1 | appendix | Synthetic NN vs finite-difference benchmark under noise | known-density benchmark with independent Gaussian implied-volatility noise, unrounded (0 to 1.0 vol pt per quote); the NN density's median relative L¹ error stays at 0.93–1.63% (worst 3.55%) at every noise level, a robust regulariser rather than an intrinsically better differentiation method; raw second differences are more accurate on exact data (median 0.19% vs 1.08%) but degrade with noise (111%, 269%, 825%); the NN density is not guaranteed non-negative (τ = 0.123: up to 13.2% of points) | `A1_synth_benchmark.pdf` |
| Figure A2 | appendix | Autodiff extraction check (h-sweep: autodiff vs. central difference on the network's own output) | at the minimum, h = 50 (the at-the-money strike spacing of the quotes), the two agree to 1.5e-4 of the peak on average (2.2e-3 at worst), so the spikes of Figure 1(b) come from the prices, not from finite differencing as such; fitted error exponents −1.97 (round-off) and +1.90 (truncation) — an extraction/implementation check only; it says nothing about density accuracy; the reported densities use automatic differentiation, and Figure 4's digital probability uses a first difference of the network prices | `A2_extraction_check.pdf` |

The earlier deck figures (`fig1_evolution`, `fig2_quotes`, `fig3_extraction`, `fig4_stepsize`, `fig5_realised`, `fig6_selfconsistency`, `figA1_residual` in `presentation/figures/forward_density/`) and the three-figure `pub3/` set remain in the repository as development artifacts; they are not the paper figures.

**Publication-figure revision (2026-09-25; superseded 2026-10-25).**
Superseded for publication by the final seven-figure set in [`paper_figures/`](../Synthetic_Data_Tensorflow_Advanced/paper_figures/) (2026-10-25; see the table above and [`paper_figures/FIGURES.md`](../Synthetic_Data_Tensorflow_Advanced/paper_figures/FIGURES.md)). The earlier note is kept as history:
[`density_validation/`](../Synthetic_Data_Tensorflow_Advanced/density_validation/README.md) reorganises this evidence into three journal figures under `presentation/figures/forward_density/pub3/` (now development artifacts; the final figure number of each is given in parentheses):
1. A synthetic known-density benchmark: raw-quote FD vs NN + autodiff from the same noisy quotes (now Appendix Figure A1).
2. DAX raw quotes vs the calibration (now Figure 1).
3. The h-sweep extraction check, as an appendix figure (now Appendix Figure A2).

The README there lists deck claims that should be revised. In particular, the DAX raw-FD "36/207 negative" values all lie within the 0.001 price-rounding bound: the quoted prices are piecewise-linear in K. The 11-panel `forward_test/d2C_dK2_nn_vs_fd_7aug.png` is a development artifact, not a paper figure.

Explicit scope, per the deck's own closing slide: this is the market's
risk-neutral view on that one day, not a ℙ-measure forecast.

## Model and data sources

| Date | S₀ | Legacy model dir | CSV |
|------|-----|------------------|-----|
| 7 Aug 2001 | 5752.51 | `DAX_Tensorflow/7aug_3resblock_2024_11_14_17_37/` | `dataTrain_7_August_2001.csv` |
| 8 Aug 2001 | 5614.51 | `DAX_Tensorflow/8aug_3resblock_2024_11_15_12_49/` | `dataTrain_8_August_2001.csv` |
| 9 Aug 2001 | 5512.28 | `DAX_Tensorflow/9aug_3resblock_2024_11_15_02_22/` | `dataTrain_9_August_2001.csv` |

Analysis outputs go under `Synthetic_Data_Tensorflow_Advanced/models/runs/`:

- `dax_7aug_pdf_analysis` / `dax_7aug_pdf_analysis_direct`
- `dax_8aug_pdf_analysis` / `dax_8aug_pdf_analysis_direct`
- `dax_9aug_pdf_analysis` / `dax_9aug_pdf_analysis_direct`

## Pipeline path details

1. Copies `NN_phi.keras` / `NN_eta.keras` from the legacy folder into the run output dir (as `*_final.keras` for the loader).
2. Builds market-scaled metadata from the CSV (`T_min`/`T_max`, `K_min`/`K_max`, `S₀`, `r=0.04`).
3. Sets `reuse_training_mc=False` (no synthetic `training_data.npz` for DAX).
4. Runs MC with NN-predicted volatility, then saves 3-panel PDF plots via `DupirePipeline`.

## Direct path details

1. Loads models in place from `DAX_Tensorflow/...` (no copy).
2. Builds a minimal `metadata['scaling']` dict for `PDFAnalyzer`.
3. Calls `simulate_paths_with_nn_volatility` and `create_enhanced_pdf_analysis` explicitly.
4. Writes `pdf_analysis_direct_*` plus `analysis_summary_<timestamp>.json`.

## Usage

```bash
cd Synthetic_Data_Tensorflow_Advanced
source .venv/bin/activate   # Python 3.12 + TensorFlow 2.16

python examples/run_dax_7aug.py
python examples/run_dax_7aug_direct.py
python examples/run_dax_market_data.py --all
```

**Prerequisite:** DAX `NN_phi.keras` / `NN_eta.keras` must be non-empty (Dropbox offline). If placeholders are 0 bytes, sync `DAX_Tensorflow/*aug_3resblock_*` first.

## Historical runs (Dec 2025)

Existing artifacts (when synced from Dropbox):

- `dax_7aug_pdf_analysis/pdf_analysis_20251212_230526.*`
- `dax_7aug_pdf_analysis_direct/pdf_analysis_direct_20251212_235509.*`
- Similar timestamps for 8 Aug and 9 Aug (9 Aug has two pipeline runs: Dec 11 and Dec 12).
