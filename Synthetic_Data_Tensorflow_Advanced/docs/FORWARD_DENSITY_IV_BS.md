# Figures 7 and 8: market reconstruction and Black-Scholes benchmark

Two additional figures for the forward-density deck (`journal_forward_density.tex`),
built entirely from the frozen 7 Aug 2001 exp_k calibration (`nbexpk7`) — no
retraining. Pipeline: `pub_compute_ivbs.py` (the one TensorFlow step) →
`pub_ivbs_analysis.py` (deterministic, TF-free) → `pub_ivsmile.py` / `pub_bsbench.py`
(render). All numbers below are pulled from `data/ivbs_metrics.json`, the same file
`pub_captions.py` reads to emit the deck's `\FD*` macros.

## Quote set — checked, not assumed

The 7 Aug 2001 CSV carries an `Active` column (411/421 rows overall, 207/217 among
the calls). **Neither the training loader**
(`dupire_pipeline.PDFAnalyzer.from_market_csv`) **nor** `forward_test.load_quotes`
**filters on it** — both keep every row of the requested option type and nothing
else. So the calibration was fit to **all 217 calls**, not the 207 Active ones. That
makes all 217 calls the primary quote set here, matching the training loader
exactly; the 207 Active-only calls are a supporting subset only. The
`pub_captions.py` comment that used to claim "the calibration consumes the active
calls only" was wrong and has been corrected alongside this work.

## Figure 7 — density-reconstructed calls vs. the market smile

**What it shows.** The recovered density `f(K) = e^{rT} d²C_NN/dK²` is integrated
back into call prices — `C_f(K) = e^{-rT}∫_K^U (S-K) f(S) dS` by trapezoid on
`K∈[100,15000]`, **never from `C_NN` directly** — and those reconstructed prices are
inverted to Black-Scholes implied vol via the same Brent solver used everywhere else
in this study. Three of the five quoted maturities (τ = 0.123, 0.373, 0.871) are
shown as compact panels in x = log(K/F_T): market quotes as open circles, the
density-reconstructed curve solid, small filled markers at the actual quote strikes.

**Numbers (IV space).** Overall implied-vol RMSE 1.77 vol points (MAE 0.91, worst
13.41) across 214 invertible quotes of 217. Per maturity:

| τ | n | RMSE | MAE | max | central RMSE | wing RMSE | up mean (n) | down mean (n) |
|---|---|------|-----|-----|---------------|-----------|-------------|-----------------|
| 0.123 | 55 | 2.86 | 1.68 | 13.41 | 0.70 | 3.21 | +1.27 (15) | **−5.73 (9)** |
| 0.200 | 31 | 0.50 | 0.41 | 1.13  | 0.37 | 0.56 | −0.90 (3)  | −0.62 (2) |
| 0.373 | 62 | 1.70 | 1.07 | 3.86  | 0.21 | 1.88 | **−2.55 (22)** | −0.29 (13) |
| 0.603 | 33 | 0.64 | 0.31 | 2.97  | 0.16 | 0.69 | −0.18 (8)  | +0.49 (8) |
| 0.871 | 33 | 0.69 | 0.39 | 2.42  | 0.06 | 0.77 | −0.64 (11) | +0.19 (8) |

"up"/"down" = signed mean IV error (density-reconstructed − market, vol points) on
the upside wing x>0.15 / downside wing x<−0.15. Pooled across all maturities: upside
mean **−0.82** vol points (n=59), downside mean **−1.28** (n=40, dominated by the
τ=0.123 outlier below).

**The upside wing is systematically under-priced at every maturity τ≥0.2 (at τ=0.123 it is slightly over-priced, +1.3 vol points), and this is
the calibrated surface's own doing, not an integration artefact of Figure 7's
reconstruction.** `C_f≈C_NN` to ≤6×10⁻⁴ currency units everywhere (see the
self-check below), so the reconstructed calls are, to that precision, exactly what
the calibrated network itself prices — the IV shortfall for x≳0.2 (visible in Fig 7
panels b/c at τ=0.373, 0.871) reflects the network under-pricing OTM calls, not a
reconstruction error. **Consequence for Figure 8: the thinner right tail of the
recovered density relative to BS cannot be attributed to a market feature** — it is
downstream of this same under-fit. `Q(S_T>1.2F_T)` is reported in
`moments_quantiles_tails.csv` for completeness but is not used as an economic
result anywhere in this study.

**The downside wing is good from τ≥0.2 on** (signed mean error within ±0.9 vol
points, no systematic sign), which is what licenses reading Figure 8's
`Q(S_T<0.8F_T)` comparison economically at those maturities. **At τ=0.123 the
downside fit is poor** (mean −5.73 vol points over 9 quotes): these are deep-ITM
calls at short maturity, and 0.8·F_T≈4625 there sits at x≈−0.22, inside that
badly-fit region (nearest quote K=4600, IV error −4.12 vol points) — see the
resolution flag on the τ=0.123 tail ratio below.

**Price-space metrics** (index points; the vol-point view above is vega-blind and
blows up on tiny-vega deep-ITM/short-maturity quotes — e.g. K=4100 at τ=0.123 has a
price error of ~1.9 index points but a 13.4-vol-point IV error): overall RMSE 2.64,
MAE 2.03, max 8.80 (70.1% relative RMSE, driven by the deep-OTM quotes where the
market price itself is small). Per-maturity price RMSE ranges 2.09–3.24, roughly flat
across maturities — unlike the IV-space RMSE, which is τ=0.123-dominated. BS vega at
each quote (using the market IV) is reported in `iv_reconstruction_by_quote.csv`.

**Excluded quotes (3, all τ=0.123): reconstructed IV is undefined** because `C_f_raw`
sits at or below the discounted intrinsic value, so the Brent bracket has no root:

| τ | K | market price | C_f_raw | price error | discounted intrinsic |
|---|---|---------------|---------|--------------|------------------------|
| 0.123 | 3800 | 1972.486 | 1970.856 | −1.63 | 1971.160 |
| 0.123 | 3900 | 1873.137 | 1871.415 | −1.72 | 1871.651 |
| 0.123 | 4000 | 1773.828 | 1772.011 | −1.82 | 1772.142 |

All three are ≤2 index points off — this is the same deep-ITM/near-zero-vega
conditioning as the large IV errors above, not a distinct failure mode; `n_excluded`
is reported per maturity and overall in `ivbs_metrics.json`.

**Self-check.** `C_f ≠ C_NN`: max|C_f − C_NN| is nonzero at every maturity
(3.2e-4 to 6.3e-4 currency units) but tiny — the truncation and quadrature error the
reconstruction carries, not a bug that would make the two identical.

**Round-trip.** Repricing the recovered implied vols with `bs_call` reproduces
`C_f` to at most 2.6e-8 (< 1e-8·S0 = 5.75e-5) at every maturity.

## Figure 8 — against a Black-Scholes economic benchmark

**What it shows.** Panel (a): the recovered density against a lognormal at the
ATM-forward vol, τ=0.373 (widest quote range), plotted as g(x)=f(K)K in
x=log(S_T/F_T), x-axis restricted to the reliable support
`[log(3600/F_T), log(10000/F_T)]`, so the Jacobian from K to log-moneyness is
explicit and neither curve is shown where it isn't evaluated on trained ground.
Panel (b): Q(S_T<0.8F_T) against τ for both densities, **downside only** (see the
upside-confound note above) — included because the two curves visibly diverge as τ
grows, which panel (a) alone (one τ) cannot show. The τ=0.123 point is drawn as an
open marker because it is not well resolved (see below).

**ATM vol** (linear interpolation of the market IV in x=log(K/F_T) between the two
quoted strikes bracketing x=0; none of the five maturities needed the
outside-the-quoted-range fallback):

| τ | F_T | σ_ATM | bracket K |
|---|-----|-------|-----------|
| 0.123 | 5780.88 | 19.47% | 5750 / 5800 |
| 0.200 | 5798.71 | 20.19% | 5750 / 5800 |
| 0.373 | 5838.98 | 21.05% | 5800 / 5850 |
| 0.603 | 5892.95 | 21.44% | 5800 / 5900 |
| 0.871 | 5956.46 | 21.83% | 5900 / 6000 |

### Moments are contaminated by extrapolation on the full support — fixed

Checking directly from `ivbs_arrays.npz`: the full-support ([100,15000])
central-moment skew at τ=0.123 is **+0.82**, but restricted to the trained band
[3600,10000] (renormalised) it is **−0.59**. The flip is caused by K≈135–2000, where
f<0 (neg. mass ≈ −7×10⁻⁴) plus a compensating positive lobe near K→0 — both
entirely extrapolated, no quotes anywhere near there. Reporting the naive
full-support skew as "the" shape statistic would have been reading extrapolation
noise as signal. Four changes were made in response:

1. **The headline shape statistic is now quantile (Bowley) skew**,
   `(q95+q05−2·q50)/(q95−q05)`, computed from the same three quantiles already
   reported. It is bounded, insensitive to a small amount of mass sitting anywhere
   outside the quantile window, and does not flip sign from a compensating
   far-tail dipole the way a central moment does.
2. **Trained-band-conditional moments** (renormalised on [3600,10000] only) are
   reported alongside the full-support ones, labelled `_cond`.
3. **Full-support mean is kept** for the forward check (mean is far less
   extrapolation-sensitive than the third moment — see below); full-support
   variance and central-moment skew are explicitly labelled
   extrapolation-sensitive.
4. **`skew_frac_below_3600`** reports what fraction of the full-support third
   central moment comes from K<3600, so the contamination is quantified, not just
   asserted.

**Bowley (quantile) skew, market vs BS** (full support / trained-band conditional):

| τ | mkt full | mkt cond | bs full | bs cond | central skew (full) | % from K<3600 |
|---|----------|----------|---------|---------|----------------------|-----------------|
| 0.123 | −0.159 | −0.160 | +0.056 | +0.056 | +0.821 | **+186%** |
| 0.200 | −0.169 | −0.164 | +0.074 | +0.074 | −0.211 | −164% |
| 0.373 | −0.164 | −0.138 | +0.105 | +0.106 | −0.494 | +55% |
| 0.603 | −0.157 | −0.103 | +0.136 | +0.138 | −0.460 | +106% |
| 0.871 | −0.146 | −0.067 | +0.166 | +0.170 | −0.377 | +154% |

Bowley skew is **consistently negative for the market density and consistently
positive for BS at every maturity** — a robust finding the contaminated
full-support central skew obscured at the shortest maturity (where it read
+0.82, the opposite sign). This, not the central-moment skew, is now the
figure's and the deck's headline shape statistic.

**Moments/quantiles/tails (market vs BS)**, from `moments_quantiles_tails.csv`
(full-support values shown; mean is the forward check, sd/skew are
extrapolation-sensitive — see Bowley table above for the robust statistic):

| τ | side | mean | sd | q05 | q50 | q95 | Q(S<0.8F) |
|---|------|------|----|-----|-----|-----|-----------|
| 0.123 | market | 5783.6 | 404 | 5027 | 5820 | 6396 | 0.0125 |
| 0.123 | bs | 5780.9 | 395 | 5155 | 5767 | 6453 | 0.0006 |
| 0.373 | market | 5841.2 | 772 | 4430 | 5915 | 6981 | 0.0768 |
| 0.373 | bs | 5839.0 | 754 | 4687 | 5791 | 7154 | 0.0473 |
| 0.871 | market | 5958.8 | 1221 | 3749 | 6070 | 7799 | 0.1650 |
| 0.871 | bs | 5956.4 | 1226 | 4173 | 5834 | 8157 | 0.1603 |

(Full five-maturity table, plus the `_cond` rows, in `moments_quantiles_tails.csv`.)

### Q(S<0.8F) ratio — resolved flags, and why τ=0.123 is not headlined

Every α·F_T for α∈{0.8,1.2} sits inside the reliable support
`[3600,10000]∩[quote range ± 250]` at every maturity (`reliable=True`
throughout) — but "reliable" only checks the *support*, not the *fit quality*
there. A second, independent flag, `resolved = reliable AND fit_ok`, checks the
reconstruction's own IV error at the nearest quote to α·F_T against a 3-vol-point
tolerance:

| τ | ratio Q(S<0.8F) | nearest quote K | IV error there (vol pts) | resolved? |
|---|-------------------|-------------------|-----------------------------|-----------|
| 0.123 | **20.4** | 4600 | **−4.12** | **NO** |
| 0.200 | 4.58  | 4800 | −0.52 | yes |
| 0.373 | 1.62  | 4700 | −0.40 | yes |
| 0.603 | 1.17  | 4800 | −0.25 | yes |
| 0.871 | 1.03  | 4800 | −0.34 | yes |

**τ=0.123's ratio of 20× is driven by a poorly-fit deep-ITM downside quote (K=4600,
x≈−0.22, 4.1 vol points off) and is not well resolved — it is not headlined, and
is marked with an open marker in Figure 8(b).** From τ=0.200 on, the nearest-quote
IV error is under 0.6 vol points and the ratio is read as an economically
meaningful, if still support-limited, comparison. `Q(S<0.8F)` itself is small under
either model at short maturity (0.0006–0.0125), so even the resolved ratios at
τ≥0.2 are ratios of small numbers and are reported with that caveat, not smoothed
into a single headline number.

## Density diagnostics (never clipped, never silently renormalised)

| τ | mass | neg_mass | neg_frac | missing upper tail | missing lower tail |
|---|------|----------|----------|---------------------|----------------------|
| 0.123 | 0.99953 | −0.00075 | 5.4% | 3.3e-17 | 4.5e-4 |
| 0.200 | 0.99957 | −0.00068 | 7.2% | 4.3e-17 | 4.1e-4 |
| 0.373 | 0.99961 | −0.00067 | 6.5% | 7.6e-17 | 3.7e-4 |
| 0.603 | 0.99964 | −0.00065 | 5.7% | 1.6e-16 | 3.5e-4 |
| 0.871 | 0.99961 | −0.00073 | 5.8% | 3.8e-16 | 3.8e-4 |

The missing-upper-tail contribution (beyond K=15000) is negligible at every
maturity (≤4e-16). The "missing lower tail" (below K=100) assumes the true density
integrates to 1 over all of (0,∞), which is only exact for the analytic lognormal
fixture in the unit tests — for the NN density, evaluated deep outside its trained
band `[3600,10000]`, this number should be read as an order-of-magnitude diagnostic,
not a precise mass accounting. Negative density touches 5–7% of grid points at
every maturity, all consistent with the extrapolated region outside the quoted
strikes documented already in Fig 4's caveat; it is reported here as-is, per the
project's hard rule against clipping or renormalising primary results.

## Grid convergence

`C_f` at the ATM strike, evaluated on three step sizes dK = 2.5, 1.25, 0.625
(n = 5961, 11921, 23841 points on `K∈[100,15000]`):

| dK | τ=0.123 | τ=0.200 | τ=0.373 | τ=0.603 | τ=0.871 |
|----|---------|---------|---------|---------|---------|
| 2.5   | 163.274004 | 215.804885 | 297.624513 | 382.700597 | 468.337874 |
| 1.25  | 163.274390 | 215.805177 | 297.624725 | 382.700764 | 468.337996 |
| 0.625 | 163.274484 | 215.805248 | 297.624779 | 382.700807 | 468.338027 |

Each halving of dK shrinks the change by roughly 4x (e.g. τ=0.123:
Δ(2.5→1.25)=3.9e-4, Δ(1.25→0.625)=9.4e-5, ratio ≈4.1), consistent with the
trapezoid rule's second-order convergence (also unit-tested against an analytic BS
reference in `tests/test_ivbs_core.py`). dK=0.625 was used throughout as the
primary grid; the full three-level compute took under 2 seconds wall time (well
inside the 60s local-run budget — see `data/ivbs_provenance.json`).

## Compute provenance

No retraining anywhere on this path: only `load_weights()` is called on
`NN_phi_final.keras` / `NN_eta_final.keras`, verified two ways — (1) a static
source-text check that `.fit(`/`.compile(` do not appear on the functions actually
called, and (2) SHA-256 file hashes taken before load, after load, and after the
full compute pass, all identical. Jacobian cross-check (autodiff ∂²C/∂K² vs. central
finite difference of `call_nn`, 20 points per maturity in the trained band): max
relative disagreement 1.5e-3.

## Evidentiary structure (manuscript numbering)

Manuscript figures map to deck figures as follows: **MS-1** raw differentiation test
(deck Figs 2–4), **MS-2** internal self-consistency against the learned-LV SDE (deck
Fig 6, A1), **MS-3** realised-DAX sanity check (deck Fig 5), **MS-4** market
reconstruction (deck Fig 7, this note), **MS-5** economic benchmark (deck Fig 8, this
note).

- MS-1, MS-2 and MS-4 are validation/fidelity checks of different kinds.
- MS-3 is a qualitative external sanity check (P-measure vs Q-measure).
- MS-5 is an economic interpretation against a benchmark, **not** an independent
  validation experiment.
- The five should not be described collectively as "independent validations".

## Proposed captions

**Figure 4 (deck Fig 7).** *Implied-volatility smile reconstructed from the recovered
risk-neutral density.* The density f_T(K)=e^{rT}∂²C_NN/∂K² is integrated numerically
back into call prices, C_f(K)=e^{−rT}∫_K^U (S−K) f_T(S) dS, and inverted to
Black–Scholes implied volatility (S0 = 5752.51, r = 4%, q = 0); circles show market
quotes, inverted with the same solver. Panels: τ = 0.123, 0.373 and 0.871 years;
x = log(K/F_T), F_T = S0e^{rT}. Across all 217 calls, the IV RMSE is 1.8 vol points
(MAE 0.9) and the price RMSE is 2.6 index points. Three deep in-the-money quotes at
τ = 0.123 (ticks) have reconstructed prices ≤2 points below the discounted intrinsic
value, so their implied volatility is undefined. The quotes shown also entered the
calibration.

**Figure 5 (deck Fig 8).** *Recovered risk-neutral density against a matched
Black–Scholes lognormal.* (a) τ = 0.373: the recovered density (solid) and the
lognormal with the same S0, r, T, q = 0 and σ equal to the ATM-forward implied
volatility (21.0%; dashed), shown as densities of x = log(S_T/F_T) on the calibrated
strike band. (b) Q(S_T < 0.8F_T) against maturity. The open marker (τ = 0.123) lies
in a poorly fitted part of the smile and is not considered resolved.

## Manuscript sentences

**Figure 4.** Integrating the recovered risk-neutral density back into option
prices reproduces the market implied-volatility smile to an RMSE of 1.8 vol points
(0.5–1.7 at τ ≥ 0.2) and 2.6 index points in price across all 217 calibration calls.
In the central band the agreement is within 0.1–0.7 vol points. The larger
discrepancies are confined to two places:
- the deep in-the-money wing at the shortest maturity, where vega is small and price
  errors of ≈2 index points translate into IV errors of up to 13 vol points;
- the upside wing at τ ≥ 0.373, where the calibrated surface itself under-prices
  out-of-the-money calls by up to ≈4 vol points.

Because C_f agrees with C_NN to 6×10⁻⁴ index points, the density retains the
option-price information of the calibrated surface. It carries its misfits as well.

**Figure 5.** Relative to a constant-volatility lognormal at the ATM-forward vol, the
recovered density is negatively skewed at every maturity (quantile skewness −0.15 to
−0.17, against +0.06 to +0.17 for the lognormal). Probability mass moves from the
central-left region towards both the mode just above the forward and the downside
tail. The downside probability Q(S_T < 0.8F_T) is 4.6 times the lognormal value at
τ = 0.2 and 1.6 times at τ = 0.373. The excess shrinks to near parity (1.03) at
τ = 0.871. Both densities reproduce the forward to within 0.05%, as risk-neutrality
requires.

## Limitations

**Figure 4.**
- This is an in-sample reconstruction, not predictive validation, because the same
  quotes calibrated the network.
- The dataset carries a single price per quote, with no bid/ask, so no within-spread
  fraction can be reported.
- The reconstruction is only as good as C_NN. Its residual misfits (the short-τ deep
  ITM wing and the upside wing at τ ≥ 0.373) are inherited, not introduced, by the
  density.

**Figure 5.**
- This is a benchmark and interpretation, not a validation.
- Its numbers depend on the pre-specified ATM-forward rule: two-point linear
  interpolation in log-moneyness.
- The recovered density's thinner right tail is confounded by the calibration's
  under-pricing of OTM calls, so it is not claimed as a market feature.
- Full-support central moments are contaminated by extrapolation below K = 3600, so
  quantile-based skewness and band-conditional moments are the reported shape
  statistics.
- Tail probabilities are reported only for thresholds inside the calibrated band
  that are also locally well fitted.

## Files

- `ivbs_core.py` — pure numpy/scipy core (no TensorFlow), unit-tested in
  `tests/test_ivbs_core.py` against a synthetic Black-Scholes ground truth.
- `pub_compute_ivbs.py` — the one TF step; writes `data/ivbs_arrays.npz` and
  `data/ivbs_provenance.json`.
- `pub_ivbs_analysis.py` — deterministic, TF-free; writes `data/ivbs_metrics.json`
  and the CSVs `iv_reconstruction_by_quote.csv` (now also carries `price_error`,
  `price_error_pct`, `bs_vega`, `iv_undefined`), `iv_metrics_by_maturity.csv` (now
  also `mean_err_upside`/`mean_err_downside`, `price_rmse`/`price_mae`/
  `price_max_abs`, `n_excluded`), `density_diagnostics.csv`,
  `bs_benchmark_params.csv`, `moments_quantiles_tails.csv` (now also `bowley_skew`,
  the `_cond` trained-band rows, `skew_frac_below_3600`, and `resolved_0p8`/
  `resolved_1p2`), `grid_convergence.csv`, and `excluded_quotes.csv`.
- `pub_ivsmile.py` → `fig7_ivsmile.{pdf,png}`.
- `pub_bsbench.py` → `fig8_bsbench.{pdf,png}`.
- Registered in `pub_all.py` (compute gated behind `--recompute`, analysis and
  render always run) and captioned via new `\FD*` macros in `pub_captions.py`.
- Deck slides: `presentation/journal_forward_density.tex`, "Turning the density
  back into calls" (Figure 7) and "Against a textbook lognormal" (Figure 8),
  inserted after the self-consistency slide (Figure 6) and before "The claim".
