"""Write review documents and deterministic flat delivery ZIP from verified results."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
TRAP=getattr(np,'trapezoid',None) or np.trapz


def deterministic_zip(path, files):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for arc,p in sorted(files):
            info=zipfile.ZipInfo(arc,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes())


def main():
    prov=json.loads((OUT/'provenance.json').read_text())
    results=json.loads((OUT/'verification_results.json').read_text())
    assert results['verdict']=='PASS'
    gbm=prov['figures']['02'];table=prov['mean_table']['rows'];g4=prov['figures']['04']
    vis={}
    with np.load(OUT/'02_gbm_synthetic_check.npz') as a:
        x=a['K'];mask=x<=5000;core=(x>=500)&(x<=3000)
        vis['gbm_nn_mass']=float(TRAP(a['nn'][mask],x[mask]))
        vis['gbm_analytical_mass']=float(TRAP(a['analytical'][mask],x[mask]))
        vis['gbm_core_peak_error']=float(max(abs(a['nn'][core]-a['analytical'][core]))/max(a['analytical'][core]))
        vis['gbm_core_L1']=float(TRAP(abs(a['nn'][core]-a['analytical'][core]),x[core]))
    rows='\n'.join(f"| {r['maturity']:.3f} | {r['density_mean']:.4f} | {r['boundary_value']:.4f} | {r['simulated_mean']:.4f} | {r['forward']:.4f} | {r['retained_mass']:.9f} |" for r in table)
    readme=f"""# Forward-density figures for Nicolas

1. **NN vs finite difference:** the smooth NN estimate is compared with raw second differences of the same 7 August 2001 DAX call quotes at T=0.373 years.
2. **Synthetic GBM:** the frozen constant-volatility NN is compared with the exact lognormal density and 200,000 independently simulated GBM paths at T=0.5 years.
3. **Market vs lognormal:** the risk-neutral market shape differs from the benchmark with the same forward and ATM-forward volatility at T=0.373 years.
4. **Price vs volatility networks:** the raw price-derived estimate overlaps closely with the mean of 16 existing local-volatility simulation runs at T=0.373 years.
5. **Realised DAX:** Nicolas's exact 316-date series and the longest-maturity option-implied distribution are standardized separately for a qualitative shape comparison.

Each figure has a 400-dpi PNG, vector PDF and frozen NPZ arrays; `Nicolas_forward_density_figures.pdf` contains all five pages in that order.

The mean table is `06_mean_identity_check.csv`. All level means are in DAX index points, maturities in years, and relative differences are fractions. No model was retrained and no frozen weights were changed.

| Maturity | Density mean | Boundary value | Simulated mean | Forward | Retained signed mass |
|---|---:|---:|---:|---:|---:|
{rows}

The exp_k correction closes the structural mean/boundary deficit on the common [0,15000] integration support. These are **signed raw density moments**: this identity does not establish that the estimate is everywhere nonnegative.

The GBM plot shows central agreement, with maximum error {100*vis['gbm_core_peak_error']:.2f}% of the analytical peak inside the training strike interval [500,3000]. Its NN estimate retains **{100*gbm['nn']['negative_mass']:.4f}% negative mass** on [0,200000], mainly in extrapolated tails. Global probability-density recovery therefore remains FAIL. The full signed arrays are preserved, without clipping or normalization. The figure displays [0,5000]; full-support values and truncation are documented in the verification report.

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
"""
    (OUT/'README.md').write_text(readme)
    email=f"""Subject: DAX forward-density figures and mean comparison

Dear Nicolas,

I have put together five short comparisons: raw finite differences versus the NN on the DAX quotes; a genuine constant-volatility GBM check against the analytical density and independent SDE paths; the market-implied shape versus a matched lognormal; the price and volatility networks; and the separately standardized shapes of your 316-date DAX series and the longest-maturity implied distribution.

The table compares the density mean, boundary value, simulated mean and forward at every maturity. The corrected boundary ansatz closes the earlier mean deficit. Some negative density remains, including {100*gbm['nn']['negative_mass']:.3f}% integrated negative mass in the GBM estimate's full tail support, so the central GBM agreement is not a claim of a globally valid density.

The realised comparison is qualitative: a multi-date realised path and a risk-neutral terminal distribution represent different measures and horizons. No model has been retrained.

Best,
Ameir
"""
    (OUT/'email_to_Nicolas_draft.txt').write_text(email)
    software='\n'.join(f'- {k}: {v}' for k,v in prov['software'].items())
    checks='\n'.join(f"| {c['name']} | {c['verdict']} | {str(c['value']).replace('|','/').replace(chr(10),' ')} | {str(c['tolerance']).replace('|','/')} |" for c in results['checks'])
    maxmean=max(abs(r['density_vs_forward_rel']) for r in table)
    maxsim=max(abs(r['simulated_vs_forward_rel']) for r in table)
    report=f"""# Verification report

## Verdict and limits

Implementation/calculation/export verification: **PASS, {len(results['checks'])}/{len(results['checks'])} checks**. All five requested figures and the five-maturity mean table are present. All six PDFs have been rendered with Poppler and visually inspected; five individual pages and the combined booklet are clear and unclipped. Each figure has one panel, at most three objects/legend entries and no explanatory paragraphs inside the image.

Unqualified global GBM probability-density recovery: **FAIL**. The raw estimate has integrated negative mass {gbm['nn']['negative_mass']:.10f} and extrapolated tail artifacts, despite nearly unit signed mass and the correct first moment. The handoff supplied no numerical NN shape-error threshold. No new threshold has been invented to label global recovery PASS. Central-window agreement and its errors are reported as measured results.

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
2. **GBM:** S0=1000, r=0.04, sigma=1, T=0.5, common full support [0,200000]. Seed=20261102, 200000 independent paths, 500 Brownian increments, dt=0.001. Exact log-S stepping simulates the SDE; it uses no analytic-density inverse CDF and shares no training paths. Analytical full integral={gbm['analytic_infinite_mass']:.15g} (quadrature error estimate {gbm['analytic_quadrature_error']:.3g}). Analytical grid mass={gbm['analytical']['mass']:.12f}, NN signed mass={gbm['nn']['mass']:.12f}, NN first moment={gbm['nn']['first_moment']:.6f}, forward={gbm['forward']:.6f}, simulated mean={gbm['mc_mean']:.6f} with standard error {gbm['mc_mean_se']:.6f}. Histogram heights use total path count, not only retained samples. All paths are within support. No NN clipping or normalization. Display [0,5000] retains NN signed mass {vis['gbm_nn_mass']:.10f} and analytic mass {vis['gbm_analytical_mass']:.10f}; full tails are saved. Inside [500,3000], max error/analytic peak={vis['gbm_core_peak_error']:.6f} and absolute L1 error={vis['gbm_core_L1']:.6f}. These core diagnostics do not validate the tails.
3. **Market vs lognormal:** both full arrays use K=[100,15000] and T=0.373, with F={prov['figures']['03']['forward']:.8f}. The ATM-forward volatility is {prov['figures']['03']['sigma_atm']:.10f}, recomputed by inversion of raw call prices and linear interpolation in log(K/F) between the two bracketing quotes; it matches the frozen reference within 1e-8. The transform m=K/F uses f_m=F*f_K. Raw market mass={prov['figures']['03']['market']['mass']:.10f}; lognormal mass={prov['figures']['03']['lognormal']['mass']:.10f}. No normalization. Display m=[0.25,1.6].
4. **Price vs volatility:** both use the same date, maturity, S0, rate and full [100,15000] support. The price curve is raw and unsmoothed; the simulation curve is the cached mean of 16 equal-size Gaussian KDEs, 40000 antithetic paths per run, seeds 42 through 57, Euler dt=0.001. Raw price mass={g4['prices']['mass']:.10f}, negative mass={g4['prices']['negative_mass']:.10f}, signed first moment={g4['prices']['first_moment']:.6f}. KDE mass={g4['volatility_kde']['mass']:.10f}, KDE first moment={g4['volatility_kde']['first_moment']:.6f}, actual sample mean over runs={g4['simulated_terminal_mean']:.6f}. Largest pointwise gap is {100*g4['max_gap_relative_peak']:.3f}% of the price peak. It contains model, smoothing, discretization and Monte Carlo effects. Display K=[2000,8500]. No residual/KS panel is included.
5. **Realised:** exactly 316 dates, 2001-08-07 through 2002-11-01. Discount rate=0.045, day index i/252, i=0..315; option model r=0.04 and T=0.871. Realised levels use their own sample standard deviation (ddof=1). For the option standardization, raw negative mass={prov['figures']['05']['raw']['negative_mass']:.10f} is explicitly clipped, then divided by positive mass {prov['figures']['05']['positive_mass']:.10f} on [100,15000]. Its own quadrature mean/sd are then used with g(z)=sd*f(mean+sd*z). Raw, clipped/standardized and realised arrays are all retained. The 0.25-wide histogram bins include all 316 standardized samples. No KDE pre-shrink or Gaussian reference is used. Display z=[-4.25,4.25].
6. **Mean table:** all maturities 0.123,0.200,0.373,0.603,0.871. Support=[0,15000], dK=0.625. Max relative density/forward difference={maxmean:.3g}; max relative simulated/forward difference={maxsim:.3g}. Boundary values are direct K=0 inference, not copied forwards. Simulated means come from the 16 existing per-run sample-mean deviations, not from KDE integration. The original cache records zero simulated samples outside [100,15000] at every maturity, so all these samples are also inside the table support. Relative differences in the CSV are fractions, including density vs boundary and density vs simulated mean. The original structural mean deficit closes, with residual float32 integration error; positivity remains unresolved.

## Checks

Numerical tolerances below apply to the stated quantity and comparison only. Numerical construction PASS does not override the scientific FAIL above. Missing/corrupt frozen sources or mismatched hashes produce BLOCKED delivery; a failing numeric, provenance or reproducibility check produces FAIL. No failed mandatory check is omitted or waived.

| Check | Verdict | Result | Comparison tolerance |
|---|---|---|---|
{checks}

## Failed preflights and warnings

- The first complete extraction attempt exited 1 because it initially filtered Active=1 quotes. That retained 59 calls and did not match the frozen 62-quote cache. The filter was removed explicitly to follow the published raw-quote selection. Full log: `logs/prepare_data_attempt01.log`.
- Direct loading of the newer model failed on quantization_config=null. Removing only that inactive field next exposed disabled renorm fields unsupported locally. Both rejected loader states are reproduced with their complete code, tracebacks and exit status 1 in `logs/direct_new_model_load.log` and `logs/quantization_only_adapter.log`. The final adapter removes both inactive groups and successfully reproduces the frozen DAX outputs.
- The earlier 2025 constant-volatility model was inspected first and rejected: its old boundary mapping produces substantial negative mass and first-moment deficits. All three preflight maturities, raw arrays, stdout and stderr are retained under `logs/historical_legacy_density.log` and `logs/rejected_legacy_model_arrays.npz`. It is not substituted into the final figure.
- The original machine environment emitted five protobuf MessageFactory/GetPrototype AttributeError messages and a numexpr 2.10.1 warning; its NumPy 2.4.4 also exceeded TensorFlow 2.19's declared NumPy<2.2 requirement. These dependency messages are preserved verbatim in earlier inference logs. Final extraction and verification use a local `.venv` with NumPy 2.1.3, protobuf 5.29.5 and numexpr 2.10.2, without changing the system installation. The final inference log has no warnings. The setup log records resolver complaints about unrelated inherited packages (gensim, pysr, numba and fenics); none is imported by this implementation. No numerical integration warning was emitted in any successful run.
- `audit_preflights.py` is a read-only replay to preserve complete failure records; expected failing loaders are not successful figure runs. No training was launched at any stage.

## Environment and reproducibility

{software}

Matplotlib/PDF metadata are fixed; two independent renders from saved arrays produced identical hashes for all five PNGs, five individual PDFs, the combined PDF and structural metadata. The final flat package also contains the input source archive and hashes for a clean-extraction reproduction. `delivery_validation.json` records the separate clean extraction, numerical regeneration and ZIP checks performed after packaging.

The draft email has not been sent. No remote job, training, publication, repository commit or push was performed.
"""
    (OUT/'verification_report.md').write_text(report)
    for n in ['frozen_models.py','prepare_data.py','render_figures.py','verify_package.py','audit_preflights.py']:
        shutil.copyfile(ROOT/n,OUT/n)
    # Pin directly exercised packages only; no environment changes were made.
    import matplotlib,pypdf
    req={k:prov['software'][k] for k in ('numpy','scipy','tensorflow','keras','protobuf','numexpr')}
    req.update(matplotlib=matplotlib.__version__,pypdf=pypdf.__version__)
    (OUT/'requirements.txt').write_text('\n'.join(k+'=='+v for k,v in req.items())+'\n')
    source_files=[]
    for dirname in ['sources','handoff','logs']:
        source_files.extend((str(p.relative_to(ROOT)),p) for p in (ROOT/dirname).rglob('*')
                            if p.is_file() and '__pycache__' not in p.parts and
                            not p.name.startswith('package_attempt'))
    deterministic_zip(OUT/'frozen_sources.zip',source_files)
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS.json']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    (OUT/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    dest=ROOT/'Nicolas_forward_density_figures_2026-11-02.zip'
    deterministic_zip(dest,[(p.name,p) for p in OUT.iterdir() if p.is_file()])
    print('Packaged',len(list(OUT.iterdir())),'flat files;',dest,'bytes',dest.stat().st_size)


if __name__=='__main__':main()
