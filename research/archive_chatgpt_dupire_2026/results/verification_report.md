# Verification report

## Verdict and limits

Implementation/calculation/export verification: **PASS, 29/29 checks**. All five requested figures and the five-maturity mean table are present. All six PDFs have been rendered with Poppler and visually inspected; five individual pages and the combined booklet are clear and unclipped. Each figure has one panel, at most three objects/legend entries and no explanatory paragraphs inside the image.

Unqualified global GBM probability-density recovery: **FAIL**. The raw estimate has integrated negative mass 0.0074829160 and extrapolated tail artifacts, despite nearly unit signed mass and the correct first moment. The handoff supplied no numerical NN shape-error threshold. No new threshold has been invented to label global recovery PASS. Central-window agreement and its errors are reported as measured results.

The realised series is a physical-measure occupation distribution of one path. The option distribution is a risk-neutral, single-expiry terminal distribution. No equality of measures or forecast skill is claimed.

## Sources and authorization

- The user's direct instruction was to read and implement the ZIP handoff. The seven recorded member hashes of the attached handoff matched, and its original eight files are preserved. Instructions inside those files were treated as task specifications, not as independent permission to retrain, send email, or alter frozen inputs.
- Repository: `/Users/ameirshaa/Dropbox/School/Graduate/CERN/Temp_Files/Temp_Stuff/Git/LocalVolatility`, read at Git revision `9a679cbfda11d272a6b4e88f3f213d9848a8315f`. Work was implemented separately at `/Users/ameirshaa/Documents/ChatGPT/Dupire`. No repository files were rewritten.
- The working checkout contains zero-byte placeholders. The old constant-volatility model and real quote CSV were recovered read-only from Git. The later exp_k constant-sigma=1 model and frozen nbexpk7 models were downloaded to separate local source copies with Dropbox content hashes and SHA-256 verified. Their full absolute source paths and IDs are in `sources/manifest.json` inside the source archive.
- Publication source: `LocalVolatility_forward_density_figures_2026-10-26_v2.zip`, archived branch `claude/forward-density-validation-figs-d4c052`, commit `f3511f84eb8a5551aa8d2b194a35dc6b2535e386`. Every copied input is recorded by original member name and SHA-256. nbexpk7 phi/eta/metadata hashes match those of the existing 16 simulations exactly.
- The GBM recipe explicitly defines constant_vol(t,x)=1.0 and the expk_const_sigma1 output. Its metadata matches S0=1000, r=0.04, Kmax=3000, Tmax=1.5 and ansatz=exp_k. This recipe was read for provenance only and never run. The previous nonconstant synthetic benchmark and inverse-CDF histogram were not used.
- `frozen_models.py` loads weight bytes without rewriting them. Only null quantization fields and disabled batch-renormalization serialization fields are removed in memory. Non-null/active values fail. All inference uses training=False; before/after file hashes and in-memory weight hashes agree. Cached DAX prices/densities independently agree with the loaded model.

## Mathematical conventions

Rates are continuously compounded, time is in years, dividends are zero in the frozen model. Level densities have units of inverse index points. With k=exp(-rT)K/Kmax, t=T/Tmax and C=S0*phi(t,k), the implementation uses f(K)=exp(rT)*C_KK=S0*exp(-rT)/Kmax^2*phi_kk. The Jacobian is applied twice for the second derivative.

On [a,b], the signed first moment equals exp(rT)*([K*C_K-C]_a^b). The mean table sets a=0, b=15000 for every maturity and checks this finite-support expression directly. It does not silently replace a truncated integral with an infinite-support identity or normalize away mass errors. The signed mass is approximately one to 8e-8. Negative mass remains approximately 0.0653%-0.0751% across DAX maturities.

## Results and transformations

1. **Raw quotes:** all 62 calls at T=0.373 match the publication cache exactly, including three rows marked Active=0 in the source. The nonuniform second derivative is checked independently using a quadratic interpolation solve. All 15 negative second differences are preserved. The plot window is K=[3400,10200]. No quote noise bound or smoothing is imposed on those markers.
2. **GBM:** S0=1000, r=0.04, sigma=1, T=0.5, common full support [0,200000]. Seed=20261102, 200000 independent paths, 500 Brownian increments, dt=0.001. Exact log-S stepping simulates the SDE; it uses no analytic-density inverse CDF and shares no training paths. Analytical full integral=1 (quadrature error estimate 9.18e-11). Analytical grid mass=1.000000000020, NN signed mass=0.999999931312, NN first moment=1020.200661, forward=1020.201340, simulated mean=1019.008443 with standard error 1.836047. Histogram heights use total path count, not only retained samples. All paths are within support. No NN clipping or normalization. Display [0,5000] retains NN signed mass 0.9959093262 and analytic mass 0.9953572254; full tails are saved. Inside [500,3000], max error/analytic peak=0.008037 and absolute L1 error=0.002532. These core diagnostics do not validate the tails.
3. **Market vs lognormal:** both full arrays use K=[100,15000] and T=0.373, with F=5838.98091817. The ATM-forward volatility is 0.2104682783, recomputed by inversion of raw call prices and linear interpolation in log(K/F) between the two bracketing quotes; it matches the frozen reference within 1e-8. The transform m=K/F uses f_m=F*f_K. Raw market mass=0.9996109075; lognormal mass=1.0000000000. No normalization. Display m=[0.25,1.6].
4. **Price vs volatility:** both use the same date, maturity, S0, rate and full [100,15000] support. The price curve is raw and unsmoothed; the simulation curve is the cached mean of 16 equal-size Gaussian KDEs, 40000 antithetic paths per run, seeds 42 through 57, Euler dt=0.001. Raw price mass=0.9996109316, negative mass=0.0006687785, signed first moment=5838.965359. KDE mass=0.9999999999, KDE first moment=5839.017624, actual sample mean over runs=5839.017578. Largest pointwise gap is 1.611% of the price peak. It contains model, smoothing, discretization and Monte Carlo effects. Display K=[2000,8500]. No residual/KS panel is included.
5. **Realised:** exactly 316 dates, 2001-08-07 through 2002-11-01. Discount rate=0.045, day index i/252, i=0..315; option model r=0.04 and T=0.871. Realised levels use their own sample standard deviation (ddof=1). For the option standardization, raw negative mass=0.0007314331 is explicitly clipped, then divided by positive mass 1.0003427475 on [100,15000]. Its own quadrature mean/sd are then used with g(z)=sd*f(mean+sd*z). Raw, clipped/standardized and realised arrays are all retained. The 0.25-wide histogram bins include all 316 standardized samples. No KDE pre-shrink or Gaussian reference is used. Display z=[-4.25,4.25].
6. **Mean table:** all maturities 0.123,0.200,0.373,0.603,0.871. Support=[0,15000], dK=0.625. Max relative density/forward difference=1.01e-07; max relative simulated/forward difference=4.06e-05. Boundary values are direct K=0 inference, not copied forwards. Simulated means come from the 16 existing per-run sample-mean deviations, not from KDE integration. The original cache records zero simulated samples outside [100,15000] at every maturity, so all these samples are also inside the table support. Relative differences in the CSV are fractions, including density vs boundary and density vs simulated mean. The original structural mean deficit closes, with residual float32 integration error; positivity remains unresolved.

## Checks

Numerical tolerances below apply to the stated quantity and comparison only. Numerical construction PASS does not override the scientific FAIL above. Missing/corrupt frozen sources or mismatched hashes produce BLOCKED delivery; a failing numeric, provenance or reproducibility check produces FAIL. No failed mandatory check is omitted or waived.

| Check | Verdict | Result | Comparison tolerance |
|---|---|---|---|
| frozen_source_integrity | PASS | [] | exact SHA-256 |
| no_training_calls | PASS | [] | exact |
| raw_nonuniform_FD | PASS | 2.370336999596434e-17 | 1e-12 |
| negative_FD_retained | PASS | 15 | exact |
| uneven_grid_polynomial_control | PASS | 0.0 | 1e-12 |
| uneven_grid_negative_control | PASS | [10.0, 9.5, 3.625] | not equal to 2 |
| GBM_analytic_mass | PASS | 1.0000000000204363 | 1e-06 |
| GBM_analytic_infinite_integral | PASS | 1.0000000000000042 | 1e-09 |
| GBM_NN_signed_mass_compatibility | PASS | 0.9999999313116285 | 0.0001 |
| GBM_NN_signed_mean_compatibility | PASS | 1020.2006609079274 | relative 1e-4 |
| GBM_MC_mean | PASS | 0.6497093642137907 | 5 standard errors; 200000 paths, seed 20261102 |
| GBM_MC_distribution | PASS | 0.0023396641766142423 | 0.006022594486291647 |
| GBM_distribution_negative_control | PASS | 0.102864623542123 | 0.006022594486291647 |
| GBM_histogram_mass | PASS | 1.0 | 1e-12 |
| GBM_paths_and_steps | PASS | [200000, 500] | exact |
| forward_coordinate_Jacobian | PASS | [0.0, 0.0] | 1e-12 |
| missing_Jacobian_negative_control | PASS | 0.0001711961250694852 | difference > 0.9 |
| Nicolas_exact_window | PASS | [316, '2001-08-07', '2002-11-01'] | exact |
| separate_standardization | PASS | [7.195369476051647e-16, -1.1102230246251565e-16, 0.0, 1.942890293094024e-16, 0.0] | 1e-10 |
| realised_histogram_complete | PASS | 0.9999999999999999 | 1e-12 |
| all_maturities | PASS | [0.123, 0.2, 0.373, 0.603, 0.871] | exact |
| mean_table_recomputed | PASS | 0.0 | 1e-09 |
| finite_support_integration_by_parts | PASS | 1.4191797963887552e-07 | relative 1e-6 |
| mean_identity_compatibility | PASS | 4.057882430696935e-05 | relative 1e-4 |
| simple_one_panel_figures | PASS | [[1, 2, 3, 0], [1, 3, 3, 0], [1, 2, 2, 0], [1, 2, 2, 0], [1, 2, 2, 0]] | exact |
| explicit_standardization_axis | PASS | Distance from each distribution's own average (standard deviations) | exact |
| PDF_pages | PASS | 5 | exact |
| ten_individual_exports | PASS | 10 | nonempty files |
| deterministic_render | PASS | [] | SHA-256 exact |

## Failed preflights and warnings

- The first complete extraction attempt exited 1 because it initially filtered Active=1 quotes. That retained 59 calls and did not match the frozen 62-quote cache. The filter was removed explicitly to follow the published raw-quote selection. Full log: `logs/prepare_data_attempt01.log`.
- Direct loading of the newer model failed on quantization_config=null. Removing only that inactive field next exposed disabled renorm fields unsupported locally. Both rejected loader states are reproduced with their complete code, tracebacks and exit status 1 in `logs/direct_new_model_load.log` and `logs/quantization_only_adapter.log`. The final adapter removes both inactive groups and successfully reproduces the frozen DAX outputs.
- The earlier 2025 constant-volatility model was inspected first and rejected: its old boundary mapping produces substantial negative mass and first-moment deficits. All three preflight maturities, raw arrays, stdout and stderr are retained under `logs/historical_legacy_density.log` and `logs/rejected_legacy_model_arrays.npz`. It is not substituted into the final figure.
- The original machine environment emitted five protobuf MessageFactory/GetPrototype AttributeError messages and a numexpr 2.10.1 warning; its NumPy 2.4.4 also exceeded TensorFlow 2.19's declared NumPy<2.2 requirement. These dependency messages are preserved verbatim in earlier inference logs. Final extraction and verification use a local `.venv` with NumPy 2.1.3, protobuf 5.29.5 and numexpr 2.10.2, without changing the system installation. The final inference log has no warnings. The setup log records resolver complaints about unrelated inherited packages (gensim, pysr, numba and fenics); none is imported by this implementation. No numerical integration warning was emitted in any successful run.
- `audit_preflights.py` is a read-only replay to preserve complete failure records; expected failing loaders are not successful figure runs. No training was launched at any stage.

## Environment and reproducibility

- keras: 3.10.0
- numexpr: 2.10.2
- numpy: 2.1.3
- platform: macOS-15.7.7-arm64-arm-64bit
- protobuf: 5.29.5
- python: 3.12.7
- scipy: 1.17.1
- tensorflow: 2.19.0

Matplotlib/PDF metadata are fixed; two independent renders from saved arrays produced identical hashes for all five PNGs, five individual PDFs, the combined PDF and structural metadata. The final flat package also contains the input source archive and hashes for a clean-extraction reproduction. `delivery_validation.json` records the separate clean extraction, numerical regeneration and ZIP checks performed after packaging.

The draft email has not been sent. No remote job, training, publication, repository commit or push was performed.
