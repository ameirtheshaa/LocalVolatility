# Scientific constraints

## Density formula

Use

\[
f_T(K)=e^{rT}\frac{\partial^2 C}{\partial K^2}(K,T).
\]

When differentiating in the rescaled coordinate \(k\), include the complete Jacobian.

## No silent clipping

Preserve negative density estimates in diagnostics.

If a probability, mean or transformation requires a valid normalized density:

- report raw mass;
- report negative mass;
- state any truncation;
- state any renormalization explicitly.

## Finite differences

For uneven strike spacing, use the correct nonuniform-grid second-derivative formula.

The real-data finite-difference curve must be computed from the raw quotes, not from the NN.

## Synthetic GBM

The GBM figure is valid only if:

- the analytic lognormal density is computed from the stated GBM parameters;
- the NN was trained for that same constant-volatility experiment;
- Monte Carlo paths are generated independently from the GBM SDE;
- all three use the same maturity and support.

## Market versus lognormal

The market-implied curve is a risk-neutral density recovered from the calibrated option surface.

The lognormal curve is a matched Black–Scholes benchmark, preferably using the same forward and the ATM-forward implied volatility.

Use a common variable and transform both densities with the correct Jacobian.

## Price versus volatility networks

The price-derived density and volatility-simulation density must use:

- the same calibration date;
- the same maturity;
- the same \(S_0\), \(r\) and support;
- the existing frozen networks.

Small differences contain model inconsistency plus numerical and Monte Carlo effects. Do not describe them as only the Dupire residual.

## Realised DAX comparison

The realised curve is a multi-date occupation distribution under the physical measure.

The option-implied curve is a single-maturity terminal density under the risk-neutral measure.

The comparison is qualitative only.

## Boundary/mean identities

Under the model assumptions, check:

\[
e^{rT}\int K C_{KK}\,dK
\approx e^{rT}C(0,T)
\approx E[S_T]
\approx S_0e^{rT}.
\]

Report finite-grid truncation and retained mass.

## Language

Use:

- `NN`
- `Finite difference`
- `Analytical`
- `Monte Carlo`
- `Market-implied`
- `Lognormal`
- `From prices`
- `From volatility`
- `Realised DAX`
- `Option-implied`

Avoid unexplained terms such as:

- digital identity;
- curvature;
- KS reference;
- noise floor;
- bracket;
- support margin;
- density-reconstructed calls.
