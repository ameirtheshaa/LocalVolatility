> **Corrections (2026-10-25).** The final publication version of this figure is
> paper_figures Figure 5 (`F5_realised`; manifest in `paper_figures/FIGURES.md`, output
> `paper_figures/out/pdf/F5_realised.pdf`). It is a main-text figure, so the "Placement
> recommendation" at the end of this note (B: appendix/supplement) was not adopted. The body
> below is kept as written; where it disagrees with the points below, the points below are correct.
>
> - (a) What this document calls the "quoted strike range" (also the "calibrated quote domain")
>   is the global trained box [3600, 10000]. The final figure dots each maturity outside ITS OWN
>   quoted range: tau = 0.123: [3800, 8400]; tau = 0.200: [4800, 7000]; tau = 0.373: [3600, 10000];
>   tau = 0.603: [3600, 8000]; tau = 0.871: [3600, 9000]. The "truncated to [3600, 10000]" skews
>   below are therefore truncations to the trained box, not to a maturity's own quoted range (for
>   tau = 0.871, truncated to its own range [3600, 9000], the moment skew is -0.08, not -0.04).
> - (b) The dotted parts are not near-zero density (e.g. tau = 0.871 at K = 3600, g is about 0.07).
> - (c) The docstrings and text saying the Q curve uses the RAW density by linear interpolation
>   (for example the module docstring of `pubfig_realised_compute.py`, and the "linear
>   interpolation of the network's own autodiff density" wording under "Per-tau skew (Q side)"
>   below) are wrong: the plotted g is the density clipped at zero and renormalised, on each
>   maturity's own grid. The clipped mass is at most about 7.5e-4 (largest 7.51e-4, at tau = 0.123)
>   and changes the 5/50/95% quantile skewness by at most about 0.002 (largest 2.2e-3).
> - (d) The final caption reports the 5/50/95% quantile skewness (realised -0.55; implied -0.15
>   to -0.17). Moment skewness is supporting-table material only.
> - (e) "Figure X" is Figure 5.
> - (f) Negative density excursions span K = 137.5 to 1995 over all maturities, not only
>   [137.5, 932.5] (which is the tau = 0.123 range alone).
> - (g) Horizon. The realised window (2001-08-07 to 2002-11-01) runs 4.4 months past the
>   longest expiry (tau = 0.871, 21 Jun 2002). Every close more than one s.d. below the mean
>   (z < -1) falls after that expiry (67 of 67), and the 221 closes up to the expiry give a
>   5/50/95% quantile skewness of -0.27 (quartile skewness -0.02), against -0.55 over the full
>   window.
> - (h) Discounting. The realised series is discounted at 4.5%, the model uses 4%; at 4% the
>   full-window 5/50/95% quantile skewness is -0.56 (-0.556, against -0.553 at 4.5%).
> - (i) Moment skewness depends on the extrapolated lower tail at EVERY maturity, not only the
>   longest: the clipped moment skewness on the full support differs from its value within the
>   maturity's own quoted strikes by at least 0.19 at every maturity (tau = 0.871: -0.42 on the
>   full support, -0.08 within its quoted strikes). The body's "Sensitivity worth stating in the
>   methods" is therefore too narrow.
> - (j) The "about 3.4 times" ratio of the realised to the implied quantile skewness is
>   withdrawn: it is an artefact of the window (see (g)).

# Publication figure: realised DAX vs option-implied densities (qualitative skew check)

This is a single, modest claim: the realised DAX path (2001-08-07 -> 2002-11-01) and
the 7 August 2001 option-implied risk-neutral densities are BOTH negatively skewed.
It is **not** a validation, not a hypothesis test, and not a claim that the realised
(P-measure) path should look like any one option-implied (Q-measure) density. Two
mismatches stay explicit throughout this note and the figure caption:

1. **P vs Q.** The realised curve is the physical-measure outcome; the five model
   curves are risk-neutral densities extracted from 7 August 2001 option quotes.
   Nothing here claims they should coincide.
2. **A multi-time occupation sample vs a single-maturity terminal density.** The
   realised curve is built from 316 *consecutive daily closes along one path*
   (an occupation sample, not i.i.d. draws — its lag-1 autocorrelation is 0.993).
   Each Q curve is the terminal density of the underlying at one option maturity.
   These are different objects; the comparison is qualitative (same *sign* of
   skew), not a claim of statistical equivalence.

## Regeneration

```
cd Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/forward_test
FWD_MODELS=<main checkout>/Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/dax_expk/models \
FWD_DATA=<main checkout>/Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/dax_expk/data \
MAIN_CHECKOUT=<main checkout> \
    /opt/anaconda3/bin/python pubfig_realised_compute.py     # writes the .npz/.json bundle

/opt/anaconda3/bin/python pubfig_realised_render.py          # no TensorFlow; writes the figure
# PUBFIG_SUPPLEMENT=1 additionally writes the internal normal-quantile diagnostic
```

`pubfig_realised_compute.py` needs TensorFlow (to load `nbexpk7`'s weights) and the
main checkout's untracked model/data files (see `FWD_MODELS`/`FWD_DATA` above, which
`forward_test.py` already honours). It runs 5 autodiff density evaluations on a
5961-point grid with **no Monte Carlo** and completed in under 2 seconds of compute
(under 10s wall including TensorFlow import). `pubfig_realised_render.py` imports no
TensorFlow at all and reads only the bundle it writes.

## Window, dates, n

- Window: **2001-08-07 -> 2002-11-01**, n = **316** trading-day closes, no NaNs.
- 7 Aug 2001 close = 5752.509765625, matching the quoted spot S0 = 5752.51 to
  <0.01 (checked against `dax_expk`'s option file).
- Series: `^GDAXI` Close from the tracked `data/dax_gdaxi_close.csv` snapshot.
- The realised sample is stored as ONE ordered path (dates included in the bundle),
  not i.i.d. draws. Its lag-1 autocorrelation is **0.993** — a concrete number for
  how far this occupation sample is from an i.i.d. sample of the same size.

## Realised skew and sensitivities

Primary convention: sample skew (`scipy.stats.skew`) of the discounted series
`S_i * exp(-0.045 * i / 252)`, standardised by its own sample mean/sd (ddof=1).

| variant | skew |
|---|---|
| **primary (discounted at 0.045, Nicolas's convention)** | **-0.798** |
| undiscounted | -0.807 |
| discounted at r = 0.04 (the model's own rate) | -0.800 |

All three sit within 0.01 of each other — the time-varying discount factor is not
what is driving the negative skew.

## Per-tau skew (Q side)

Standardisation is location/scale only: mu, sigma come from quadrature of
max(f, 0), renormalised (`d2surface.exact_moments`); g(z) = sigma * f(mu + sigma*z)
is analytic (linear interpolation of the network's own autodiff density onto each
maturity's *native* z-grid z = (K - mu)/sigma — an exact affine relabelling of the
K-grid, not a resampling, so this reproduces `exact_moments`' own skew to float
precision). No MC, no KDE anywhere on the model side; the 20k Blom quantile sample
is kept only as a historical cross-check.

| tau (yr) | quadrature | quantile (20k, cross-check) | truncated to [3600,10000] | K_lo=1000 |
|---|---|---|---|---|
| 0.123 | -0.766 | -0.743 | -0.589 | -0.718 |
| 0.200 | -0.754 | -0.745 | -0.562 | -0.728 |
| 0.373 | -0.671 | -0.670 | -0.361 | -0.654 |
| 0.603 | -0.536 | -0.534 | -0.175 | -0.524 |
| 0.871 | -0.420 | -0.419 | -0.039 | -0.410 |

The quadrature and quantile-sample columns agree to ~0.02 at worst (shortest
maturity), exactly the spread `d2surface.quantile_sample`'s own docstring flags for
a sharply peaked short-maturity density. Truncating to the calibrated quote domain
[3600, 10000] and renormalising pulls skew sharply toward zero at long maturities
(mass outside that domain grows with tau — see below) — that column is a sensitivity
check on the calibrated range, not a preferred estimate.

**Figure legend column** (the number actually printed beside each curve) uses the
**quadrature** column: -0.80 (realised), -0.77, -0.75, -0.67, -0.54, -0.42
(tau = 0.12 ... 0.87 yr), all rounded to 2 dp. The render script asserts these
canvas values equal the JSON to a max abs difference of 5.7e-15.

## Negative mass, mass outside the calibrated domain, integral of g

| tau | negative mass (mass_clip - mass) | mass outside [3600,10000] | integral of g over its own grid |
|---|---|---|---|
| 0.123 | 7.51e-04 | 0.044% | 1.00000 |
| 0.200 | 6.83e-04 | 0.237% | 1.00000 |
| 0.373 | 6.69e-04 | 1.040% | 1.00000 |
| 0.603 | 6.53e-04 | 2.366% | 1.00000 |
| 0.871 | 7.31e-04 | 4.132% | 1.00000 |

Worst negative mass across maturities: **7.51e-4**, well under the 1e-3 stop
threshold (the run does not proceed past that assert if this is ever exceeded). The
negative excursions live in the far left tail (K in [137.5, 932.5], i.e. below the
comparison grid's own low edge in a physically meaningless region for a strike), a
well-documented float32 artifact of the exp_k ansatz — the plotted curve uses the
same clipped, renormalised density that mu/sigma themselves come from, so this
artifact never reaches the canvas.

Mass outside the calibrated quote domain grows with maturity (0.04% -> 4.1%): for
tau in {0.373, 0.603, 0.871} (>= the 1% threshold), the figure draws that tau's
out-of-domain z-stretch **dotted**; tau in {0.123, 0.200} stay solid. This is a
statement about how far outside the range the 5961-point comparison grid extends
relative to the option book's own calibrated strikes, not about accuracy.

## Martingale-mean check

`d2surface.mass_table`'s own E[K] under f, compared to the forward S0*exp(r*tau):

| tau | E[K] under f | S0*exp(r*tau) | relative diff |
|---|---|---|---|
| 0.123 | 5779.52 | 5780.88 | -0.023% |
| 0.200 | 5797.51 | 5798.71 | -0.021% |
| 0.373 | 5837.67 | 5838.98 | -0.023% |
| 0.603 | 5891.57 | 5892.95 | -0.023% |
| 0.871 | 5954.84 | 5956.46 | -0.027% |

E[K] increases monotonically with tau and tracks the forward to within 0.03% at
every maturity, confirming the tau <-> density pairing is the right one.

## Autodiff vs finite-difference

Core-region (|d2C/dK2| >= 1% of that maturity's peak) max relative difference
between the pipeline's nested-tape autodiff density and a central-difference
check on the network's own call output (h = 50, the tuned step size):

| tau | max rel diff (core) |
|---|---|
| 0.123 | 2.96e-2 |
| 0.200 | 4.66e-2 |
| 0.373 | 6.80e-2 |
| 0.603 | 8.72e-2 |
| 0.871 | 1.42e-1 |

These reproduce the main checkout's own `f1_err` table exactly (same core-region
definition, same H_FD), confirming this script reads `d2surface` the same way the
original pipeline audit did.

## Standardisation checks

Both sides independently confirm mean ~ 0, sd ~ 1 (computed by direct quadrature,
not read off the same numbers that built them):

- Realised z_his: mean = 7.2e-16, sd = 1.0 (exact by construction: `(x-mean)/std`).
- Per-tau g(z): mean in [-2e-15, 2e-15], sd = 1.0 to 15 decimal places for all five
  maturities (using the native-grid construction, this is essentially an identity
  check, not just a tolerance pass).

## KDE and histogram robustness (realised curve)

KDE at Scott x {0.5, 1, 2} and at Silverman bandwidth (via the `kde_fixed`
pre-shrink copied from `pub_realised.py`), skew and mode read off the drawn curve
by quadrature:

| bandwidth | skew | mode (z) |
|---|---|---|
| 0.5 x Scott | -0.768 | +0.756 |
| Scott | -0.682 | +0.646 |
| 2 x Scott | -0.409 | +0.435 |
| Silverman | -0.669 | +0.636 |

Histogram skew (binned, weighted by bin counts) at 20/30/42/60 bins:

| bins | skew |
|---|---|
| 20 | -0.784 |
| 30 | -0.789 |
| 42 | -0.795 |
| 60 | -0.793 |

Every variant stays negatively skewed with mode > 0: the qualitative claim
(left-skewed, mode shifted right of the mean) is not an artifact of one bandwidth
or one bin count choice.

## Regression against the old `pub_stats.json`

The main checkout's `pub_compute.py` (untracked, PR #2/#6 lineage) computed
"ours" skew off the same 20k discounted Blom quantile sample this script keeps as
a cross-check — not off the quadrature skew, which is a different (closely
agreeing) estimator. Comparing like for like:

- Realised: old -0.79816, new -0.79816, diff = 0.0 (exact — same convention,
  same window, same rate).
- Q quantile-sample skew, old vs new, all five maturities: max diff = 8.3e-16
  (floating-point noise only).

Both comparisons are far inside the 0.01 tolerance; the run's regression assert
passed.

## Determinism

`pubfig_realised_render.py` was run twice from the same bundle. Both outputs were byte-identical across the two runs:

- `pubfig_realised_skew.pdf`: `a7714c9250a0209cb1d0bb2587976687336980e73abb11c10b06d7443b2b35dd`
- `pubfig_realised_skew.png`: `e73b9663236a0202f986c200bcbe75334f4bc80dc11b7437e6626ee856d3c2dc`

(PDF `CreationDate` and PNG `Software` metadata fields are explicitly cleared at
save time so re-rendering cannot introduce timestamp/version churn.)

## Gaussian reference: kept

Rendered with and without the standard-Gaussian dashed reference and inspected
both (`PUBFIG_NO_GAUSSIAN=1`). **Decision: keep it.** Without it, the reader has no
symmetric yardstick to see at a glance that the realised curve's peak sits to the
right of zero and that the mass leans to the right of a symmetric shape (with the
longer tail on the left); the panel reads as "five similar blue curves and a black
curve" rather than "all curves are asymmetric the same way." With it, that comparison is
immediate and the panel is not noticeably more cluttered — the Gaussian is thin,
grey and dashed and sits behind everything else (zorder 2).

## Supplementary normal-quantile figure: evaluated, NOT proposed for the manuscript

It can be regenerated with `PUBFIG_SUPPLEMENT=1` as `pubfigS_realised_nq.{pdf,png}`. It is not committed.

The plot uses level space, x = standardised value and y = Phi^-1(F). The realised curve uses empirical Blom positions; each Q curve uses the analytic CDF of its own g.

**What it shows:**
- **Upper tail:** the realised path and the Q densities share one feature. Both sit above the 45-degree line for z > 1, so both have a compressed upper tail.
- **Lower tail:** they differ.
  - The Q curves sit *above* the line for z < -2, which means a heavy, long left tail.
  - The realised curve drops *below* the line near z ~ -2.4, which means a light, truncated left tail. A single 316-day path has a hard minimum.
- **Middle:** the realised curve also has an S-shaped bulge in the middle (z in [-2, 1]). That is the plateau and shoulder the density panel shows around z ~ -1.5 to -1: the 2002 decline occupying the lower range for a sustained stretch.

**Decision.** The plot does not show a *shared* left-tail structure. It shows that the common negative skew comes about differently on the two sides:
- **Q:** a heavy left tail.
- **Realised:** mass piled at the upper end of a bounded range, plus a low-level plateau.

That is useful internal knowledge and is reflected in the limitation statement below. The brief's criterion was to include the plot only if it shows shared non-Gaussian asymmetry that is hard to see in the density panel. It does not meet that criterion, so it is omitted from the publication set.

## Grayscale check

A PIL-converted grayscale copy of `pubfig_realised_skew.png` was inspected
(saved to the session scratch directory). The single-hue Blues ramp (0.35 to 0.95
lightness) keeps the five tau curves visually ordered short-to-long exactly as in
colour; the realised curve (solid black) and Gaussian (dashed mid-grey) remain
unambiguous against them.

## Internal-string grep

Grepped `pubfig_realised_compute.py`, `pubfig_realised_render.py`, the JSON bundle,
and `strings` on the output PDF for `code_discounted`, `READ THIS`, and `kurt`
(kurtosis is deliberately never computed or plotted anywhere in this figure).
**None found** in any of the four locations.

## Sensitivity worth stating in the methods

The option-implied skew at the longer maturities depends on density mass *below the lowest quoted strike* (3600).

Mass outside [3600, 10000] rises from 0.04% (tau = 0.12) to 4.1% (tau = 0.87). Truncating to that domain and renormalising moves the skew as follows:

| tau | skew, full grid | skew, truncated to [3600, 10000] |
|---|---|---|
| 0.12 | -0.77 | -0.59 |
| 0.87 | -0.42 | -0.04 |

The truncation is crude: by construction it deletes the left tail, so it is a bound on sensitivity, not an alternative estimate.

In the figure, the out-of-domain stretch is drawn dotted for tau = 0.37, 0.60 and 0.87. It lies at near-zero density and is barely visible at print size.

The methods text should say plainly that the long-maturity skew partly reflects the ansatz's extrapolation below the quoted strike range. Moving the grid edge within the fully-retained region (K_lo = 100 vs 1000) changes the skew by at most 0.05.

## Final caption

> **Figure X.** Qualitative comparison of option-implied risk-neutral densities with the subsequently realised DAX path.
>
> - **Blue curves:** risk-neutral terminal densities recovered from the 7 August 2001 DAX call surface, f_T(K) = e^{rT} d^2C/dK^2. There are five maturities, light to dark tau = 0.12 to 0.87 yr. The dotted portions lie outside the quoted strike range.
> - **Black curve:** occupation distribution of the realised DAX daily closes from 7 August 2001 to 1 November 2002 (n = 316), shown as a kernel density estimate over a histogram.
> - **Dashed curve:** standard Gaussian.
>
> Each distribution is standardised by its own mean and standard deviation.
>
> Both exhibit negative skewness. The realised skewness is -0.80; the option-implied skewness ranges from -0.77 (tau = 0.12) to -0.42 (tau = 0.87).
>
> The comparison is qualitative only. The realised series is a multi-time occupation sample of a single path under the physical measure P, whereas each option-implied curve is a single-maturity terminal density under the risk-neutral measure Q.

## Manuscript text

As an external, qualitative sanity check, Figure X compares the risk-neutral densities recovered from the 7 August 2001 call surface with the distribution of DAX closing levels actually visited over the following 316 trading days (7 August 2001 to 1 November 2002), each standardised by its own mean and standard deviation.

Both are negatively skewed. The realised occupation distribution has skewness -0.80. The option-implied densities have skewness between -0.77 and -0.42, with magnitude decreasing with maturity.

The realised sign is unchanged across the discounting convention, the kernel bandwidth and the histogram binning. The option-implied values at the longer maturities partly reflect density mass below the lowest quoted strike.

Because the realised curve is a time-occupation distribution of one path under P, whereas each option-implied curve is a terminal distribution at a single maturity under Q, we interpret the shared sign of skewness only as consistency in shape, not as a test of the calibrated surface.

**Limitation (one sentence).** The two objects differ in measure (P vs Q) and in kind (a serially dependent single-path occupation sample vs a single-maturity terminal density), and the normal-quantile diagnostic shows that the shared negative skew arises differently on the two sides:
- **realised:** a compressed upper range with a truncated lower tail;
- **option-implied:** a heavy left tail.

The agreement is therefore in the sign of the asymmetry only.

## Placement recommendation

**B: appendix/supplement**, if the main text already carries the quantitative validation figures: the synthetic ground-truth NN-vs-raw-FD benchmark and the internal price-vs-local-volatility self-consistency test. Those are quantitatively interpretable. This figure is not, and placing it among them would give it unearned evidentiary weight.

If the Results section is short on figures, **A** is acceptable: place it at the very end of Results, under a heading that labels it a qualitative sanity check, with the limitation sentence in the running text.
