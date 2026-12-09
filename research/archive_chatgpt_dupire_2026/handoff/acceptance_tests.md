# Acceptance tests

## General

- No model weight changed.
- No training function was called.
- Every plotted array is saved.
- Every figure regenerates deterministically.
- PDF and PNG versions exist.
- Legends contain at most three entries.
- No explanatory paragraph appears inside a figure.

## Figure 1

- Raw finite differences are computed from actual quotes.
- Nonuniform strike spacing is handled correctly.
- NN density comes from the same date and maturity.
- Negative FD values are retained.

## Figure 2

- The model is genuine constant-volatility GBM.
- Analytical density integrates to one.
- Monte Carlo comes from SDE paths, not inverse-CDF draws from the analytic density.
- NN density uses the same \(S_0,r,\sigma,T\).
- All three densities have compatible mass and mean.
- If the frozen constant-volatility NN cannot be found, the figure is not accepted.

## Figure 3

- Both curves use the same forward and maturity.
- Coordinate conversion to \(S_T/F_T\) includes the correct Jacobian.
- Both densities integrate to their reported mass.
- Benchmark volatility selection is recorded.

## Figure 4

- Same date, maturity and initial conditions.
- Simulation curve uses the frozen volatility network.
- Price curve uses the frozen price network.
- Mean and normalization differences are reported outside the plot.

## Figure 5

- Uses exactly Nicolas’s 316-day series.
- Date window and discount rate are recorded.
- Each curve is standardized using its own mean and standard deviation.
- Axis label explicitly explains the standardization.
- No claim of forecast accuracy or equality of measures.

## Mean table

- Includes all maturities.
- Reports retained density mass.
- Reports the four means and relative differences.
- Confirms whether the exp_k boundary correction closes the old deficit.

## Visual review

A reader should identify the point of each figure within five seconds:

1. NN is smoother than raw finite differences.
2. NN agrees with known GBM truth and Monte Carlo.
3. Market distribution differs from lognormal.
4. Price and volatility networks agree closely.
5. Realised and option-implied shapes are compared qualitatively.
