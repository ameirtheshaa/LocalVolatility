# Figure brief

## Figure 1 — Why use the NN?

### Plot

Compare:

- `NN`
- `Finite difference`

using the same real DAX option quotes at a representative maturity, preferably \(\tau=0.373\).

### Axes

- x: `Strike K`
- y: `Density`

### Title

`Density from DAX option prices`

### Meaning

Directly differentiating sparse market quotes produces a noisy, spiky estimate. The smooth NN surface gives a usable density.

### Design

- NN: solid line.
- Finite difference: discrete markers.
- Include the zero line.
- Do not add rounding-bound categories or explanatory annotations to the plot.

---

## Figure 2 — Synthetic GBM check

### Plot

Compare:

- `Analytical`
- `NN`
- `Monte Carlo`

for a constant-volatility geometric Brownian motion.

### Axes

- x: `Terminal asset price S_T`
- y: `Density`

### Title

`Synthetic geometric Brownian motion`

### Meaning

In a simple case where the correct density is known, the analytic result, NN result and independently simulated terminal prices should agree.

### Required construction

- Analytical curve: exact GBM/lognormal density.
- NN curve: second derivative of the frozen constant-volatility price network with the correct Breeden–Litzenberger scaling.
- Monte Carlo: histogram or KDE of independent GBM SDE paths.
- Use the same \(S_0,r,\sigma,T\) in all three.

Do not label the x-axis “Future DAX level.” This is synthetic data.

---

## Figure 3 — Is the market distribution lognormal?

### Plot

Compare:

- `Market-implied`
- `Lognormal`

at \(\tau=0.373\).

### Preferred coordinate

Use the future level relative to the forward:

\[
m=\frac{S_T}{F_T}.
\]

Transform both densities correctly to a density in \(m\).

### Axes

- x: `Future level / forward`
- y: `Density`

### Title

`Market-implied distribution vs lognormal`

### Meaning

The full option smile implies a future distribution that differs from the one-volatility Black–Scholes lognormal benchmark.

This plot is about non-lognormal shape, not realised forecasting.

---

## Figure 4 — Do the price and volatility networks agree?

### Plot

Compare:

- `From prices`
- `From volatility`

at \(\tau=0.373\).

### Axes

- x: `Terminal DAX level`
- y: `Density`

### Title

`Price and volatility networks`

### Meaning

One density comes from differentiating the learned price surface. The other comes from simulating the learned local-volatility model. Their overlap checks internal consistency.

Use the mean over the existing independent simulation runs. Do not add the KS-distance panel.

---

## Figure 5 — Subsequent realised DAX comparison

### Plot

Compare:

- `Realised DAX`
- `Option-implied`

using exactly Nicolas’s 316-day realised DAX series and the longest-maturity option-implied density.

### Standardisation

Standardise each distribution separately:

\[
z=\frac{X-\text{its own mean}}{\text{its own standard deviation}}.
\]

Use the plain-English x-axis:

`Distance from each distribution's own average (standard deviations)`

### Axes

- x: as above
- y: `Density`

### Title

`Distribution shapes: realised DAX vs option-implied`

### Meaning

This compares shape only. It asks whether both distributions show similar broad asymmetry.

It does not compare actual DAX levels and is not a forecast-validation test.

Do not include the Gaussian reference or multiple maturities.

---

## Table — Nicolas’s mean check

Compare, for every maturity:

\[
e^{rT}\int K C_{KK}\,dK,\qquad
e^{rT}C(0,T),\qquad
E[S_T],\qquad
S_0e^{rT}.
\]

Purpose:

Show that the corrected boundary ansatz removes the earlier mean inconsistency.
