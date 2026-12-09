# Forward-density figures for Nicolas

1. **NN vs finite difference:** the smooth NN estimate is compared with raw second differences of the same 7 August 2001 DAX call quotes at T=0.373 years.
2. **Synthetic GBM:** the frozen constant-volatility NN is compared with the exact lognormal density and 200,000 independently simulated GBM paths at T=0.5 years.
3. **Market vs lognormal:** the risk-neutral market shape differs from the benchmark with the same forward and ATM-forward volatility at T=0.373 years.
4. **Price vs volatility networks:** the raw price-derived estimate overlaps closely with the mean of 16 existing local-volatility simulation runs at T=0.373 years.
5. **Realised DAX:** Nicolas's exact 316-date series and the longest-maturity option-implied distribution are standardized separately for a qualitative shape comparison.

Each figure has a 400-dpi PNG, vector PDF and frozen NPZ arrays; `Nicolas_forward_density_figures.pdf` contains all five pages in that order.

The mean table is `06_mean_identity_check.csv`. All level means are in DAX index points, maturities in years, and relative differences are fractions. No model was retrained and no frozen weights were changed.

| Maturity | Density mean | Boundary value | Simulated mean | Forward | Retained signed mass |
|---|---:|---:|---:|---:|---:|
| 0.123 | 5780.8827 | 5780.8819 | 5781.1167 | 5780.8821 | 1.000000056 |
| 0.200 | 5798.7146 | 5798.7144 | 5798.7662 | 5798.7147 | 0.999999954 |
| 0.373 | 5838.9806 | 5838.9807 | 5839.0176 | 5838.9809 | 0.999999922 |
| 0.603 | 5892.9471 | 5892.9472 | 5892.8768 | 5892.9474 | 0.999999928 |
| 0.871 | 5956.4596 | 5956.4594 | 5956.2509 | 5956.4596 | 0.999999970 |

The exp_k correction closes the structural mean/boundary deficit on the common [0,15000] integration support. These are **signed raw density moments**: this identity does not establish that the estimate is everywhere nonnegative.

The GBM plot shows central agreement, with maximum error 0.80% of the analytical peak inside the training strike interval [500,3000]. Its NN estimate retains **0.7483% negative mass** on [0,200000], mainly in extrapolated tails. Global probability-density recovery therefore remains FAIL. The full signed arrays are preserved, without clipping or normalization. The figure displays [0,5000]; full-support values and truncation are documented in the verification report.

For the realised comparison only, a valid normalized option distribution is needed for its own mean and standard deviation. Its negative tail was explicitly clipped and its positive mass divided out. Both the raw and transformed arrays are saved. The realised series uses the inherited 4.5% discount over i/252 trading years; the option calibration uses 4%. Its 2001-08-07 to 2002-11-01 occupation distribution extends beyond the option expiry and is not a forecast-validation sample.

## Regenerate

Render the figures from their saved arrays (no TensorFlow needed):

```sh
python render_figures.py --data . --output regenerated
```

To reproduce the numerical extraction, first unpack `frozen_sources.zip` into this same directory, then run:

```sh
python prepare_data.py --output rebuilt
python render_figures.py --data rebuilt --output rebuilt
python verify_package.py --data rebuilt --source-root .
```

The source archive contains the verified input handoff, original model bytes, quote CSV, publication caches, parameter recipe (read only), source manifest, complete run logs and rejected preflights. Do not execute any of the archived training recipes. `prepare_data.py` imports only the inference adapter. The active implementation is the four top-level calculation/rendering/checking scripts.

Tested software versions and all hashes are recorded in `provenance.json`, `verification_report.md` and `SHA256SUMS.json`. The email draft is unsent.
