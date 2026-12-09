# Source map

## Primary repository

LocalVolatility repository, including:

- `Synthetic_Data_Tensorflow_Advanced/`
- frozen `nbexpk7` calibration;
- DAX 7 August 2001 quotes;
- forward-density publication caches;
- Nicolas realised-DAX scripts/data;
- earlier constant-volatility synthetic runs.

## Existing frozen publication archive

`LocalVolatility_forward_density_figures_2026-10-26_v2.zip`

Useful arrays already present there include:

- raw DAX finite-difference data;
- market-implied and matched Black–Scholes densities;
- price-network and volatility-network density comparison;
- realised-DAX standardized arrays;
- mean-identity values.

## Existing simplified package

`Nicolas_simple_forward_density_figures_with_FD.zip`

This is only a draft visual package. It is not the final scientific source.

Known issue:

Its “synthetic check” uses the non-constant local-volatility synthetic benchmark and a histogram sampled from the known density. It does not satisfy Nicolas’s requested GBM three-way test.

## Historical GBM assets to locate

Search the repository, branches, worktrees and archived outputs for:

- constant-volatility model;
- `comparison_nn_vs_bs_20251102_161008.pdf`;
- `pdf_analysis_20251209_210351.png`;
- constant-\(\sigma\) trained price network;
- corresponding quotes/configuration;
- analytical Black–Scholes density;
- Monte Carlo terminal samples or scripts.

Do not retrain if these assets are missing. Report the exact missing dependency.

## Nicolas exchange

The full exchange establishes that Nicolas asked for:

- the second-strike derivative as a density;
- a GBM setting where analytic, NN and Monte Carlo curves agree;
- market data that need not be lognormal;
- inclusion rather than hiding of negative values;
- comparison of density mean, boundary value and simulated mean;
- a 316-day realised DAX histogram comparison.
