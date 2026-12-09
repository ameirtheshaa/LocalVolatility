"""Build the Nicolas arrays from frozen sources. No training modules are imported.

Usage: python prepare_data.py --output output
Source configuration is explicit in the main function and saved in provenance.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from frozen_models import evaluate, file_hash, load_frozen, weight_hash

ROOT = Path(__file__).resolve().parent
TRAP = getattr(np, 'trapezoid', None) or np.trapz
TAUS = np.array([.123, .2, .373, .603, .871])
SEED, PATHS, STEPS, GBM_T, GBM_SIGMA = 20261102, 200000, 500, .5, 1.


def save_npz(path, **arrays):
    # NumPy's ZIP writer uses fixed member dates; no pickle/object arrays.
    np.savez_compressed(path, **arrays)


def lognormal(K, forward, sigma, T):
    K = np.asarray(K, float)
    f = np.zeros_like(K)
    good = K > 0
    w = sigma * np.sqrt(T)
    f[good] = norm.pdf((np.log(K[good]/forward)+w*w/2)/w)/(K[good]*w)
    return f


def raw_fd(K, C):
    K, C = np.asarray(K, float), np.asarray(C, float)
    assert np.all(np.diff(K) > 0)
    hm, hp = np.diff(K)[:-1], np.diff(K)[1:]
    return 2*((C[2:]-C[1:-1])/hp - (C[1:-1]-C[:-2])/hm)/(hm+hp)


def summary(K, f):
    return dict(mass=float(TRAP(f, K)),
                negative_mass=float(-TRAP(np.minimum(f, 0), K)),
                first_moment=float(TRAP(K*f, K)), minimum=float(np.min(f)))


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def main(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    pub = ROOT/'sources/publication'
    ft = 'Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/forward_test'
    w1 = pub/'provenance/snapshots/selfconsistency_W1'/ft
    w2 = pub/'provenance/snapshots/ivbs_W2'/ft
    metas = {k: json.loads((ROOT/'sources/models'/k/'metadata.json').read_text())
             for k in ('gbm_exp_k', 'nbexpk7')}
    sources = json.loads((ROOT/'sources/manifest.json').read_text())
    for rec in sources:
        p = ROOT/rec['path']
        if not Path(rec['path']).is_absolute():
            assert file_hash(p) == rec['sha256'], p
    dax, dax_load = load_frozen(ROOT/'sources/models/nbexpk7/NN_phi_final.keras')
    gbm, gbm_load = load_frozen(ROOT/'sources/models/gbm_exp_k/NN_phi_final.keras')
    meta = metas['nbexpk7']
    S0, r = meta['scaling']['S0'], meta['scaling']['r']
    provenance = dict(S0=S0, r=r, quote_date='2001-08-07', taus=TAUS.tolist(),
                      no_training=True, models=dict(dax=dax_load, gbm=gbm_load),
                      software=dict(python=platform.python_version(), numpy=np.__version__,
                                    platform=platform.platform()), figures={})

    # Actual raw quotes recovered from Git, checked against the publication copy.
    with (ROOT/'sources/dax_quotes_2001-08-07.csv').open(newline='') as f:
        quotes = [{k.replace('\n', ' '):v for k,v in row.items()}
                  for row in csv.DictReader(f)]
    qs = sorted([q for q in quotes if int(q['Option type']) == 1 and
                 float(q['Maturity']) == .373],
                key=lambda q:float(q['Strike']))
    Kq = np.array([float(q['Strike']) for q in qs])
    Cq = np.array([float(q['Option price']) for q in qs])
    with np.load(pub/'data/dax_rawfd.npz') as a:
        assert np.array_equal(Kq, a['Kq']) and np.array_equal(Cq, a['Cq'])
        K1 = a['K_f'].copy()
        f1_ref = a['f_nn'].copy()
        fd_ref = a['fA'].copy()
    _, _, f1 = evaluate(dax, meta, K1, .373)
    fd = np.exp(r*.373)*raw_fd(Kq, Cq)
    assert np.allclose(fd, fd_ref, rtol=0, atol=1e-13)
    assert np.max(np.abs(f1-f1_ref))/np.max(f1_ref) < 5e-5
    save_npz(out/'01_nn_vs_finite_difference.npz', K=K1, nn=f1, quote_K=Kq,
             quote_C=Cq, quote_active=np.array([int(q['Active']) for q in qs]),
             fd_K=Kq[1:-1], fd=fd, T=.373, r=r)
    provenance['figures']['01'] = dict(T=.373, source='raw Git quotes, matched exactly to publication cache',
        fd_negative_count=int((fd<0).sum()), nn=summary(K1, f1),
        quote_selection='all 62 calls, including three source Active=0 rows, as in frozen publication cache',
        fd_formula='2*((C_next-C)/h_next-(C-C_prev)/h_prev)/(h_prev+h_next)')

    # Fixed GBM experiment. Brownian paths are independent of the training paths.
    # Exact log-S stepping integrates the GBM SDE, not a terminal inverse-CDF draw.
    gm = metas['gbm_exp_k']; gs = gm['scaling']; GS0, gr = gs['S0'], gs['r']
    GF = GS0*np.exp(gr*GBM_T)
    Kg = np.unique(np.r_[np.arange(0., 15001.), np.geomspace(15000., 200000., 5001)])
    _, _, fg = evaluate(gbm, gm, Kg, GBM_T)
    analytic = lognormal(Kg, GF, GBM_SIGMA, GBM_T)
    rng = np.random.default_rng(SEED)
    logS = np.full(PATHS, np.log(GS0))
    dt = GBM_T/STEPS
    for _ in range(STEPS):
        dW = np.sqrt(dt)*rng.standard_normal(PATHS)
        logS += (gr-.5*GBM_SIGMA**2)*dt + GBM_SIGMA*dW
    terminal = np.exp(logS)
    # Histogram divided by TOTAL paths, including any out-of-support draws.
    edges = np.r_[np.arange(0., 5000.1, 100.), np.geomspace(5100., 200000., 55)]
    counts, edges = np.histogram(terminal, edges)
    hist = counts / (PATHS*np.diff(edges))
    analytic_mass = quad(lambda x: float(lognormal(np.array([x]), GF, GBM_SIGMA, GBM_T)[0]),
                         0, np.inf, epsabs=1e-10, epsrel=1e-10)
    save_npz(out/'02_gbm_synthetic_check.npz', K=Kg, nn=fg, analytical=analytic,
             hist_edges=edges, hist=hist, counts=counts, terminal=terminal,
             S0=GS0, r=gr, sigma=GBM_SIGMA, T=GBM_T, seed=SEED, steps=STEPS)
    provenance['figures']['02'] = dict(S0=GS0, r=gr, sigma=GBM_SIGMA, T=GBM_T,
        forward=float(GF), support=[0,200000], displayed_window=[0,5000],
        nn=summary(Kg, fg), analytical=summary(Kg, analytic),
        analytic_infinite_mass=float(analytic_mass[0]), analytic_quadrature_error=float(analytic_mass[1]),
        paths=PATHS, steps=STEPS, seed=SEED, dt=dt,
        simulation='independent exact log-S Brownian SDE stepping, 500 increments per path',
        mc_mass=float(counts.sum()/PATHS), mc_mean=float(terminal.mean()),
        mc_mean_se=float(terminal.std(ddof=1)/np.sqrt(PATHS)),
        note='Raw NN curve has negative regions and extrapolated tail artifacts. Global density recovery is not established.')

    # Market and lognormal on the same FULL cache support, in m=S_T/F.
    with np.load(w2/'data/ivbs_arrays.npz') as a:
        K = a['K'].copy(); f_ref = a['f'][2].copy(); C_ref = a['C_nn'][2].copy()
    C, _, market = evaluate(dax, meta, K, .373)
    assert np.max(np.abs(market-f_ref))/np.max(f_ref) < 5e-5
    assert np.max(np.abs(C-C_ref)) < .003
    F = S0*np.exp(r*.373)
    iv = []
    for k, c in zip(Kq,Cq):
        def bs(sig):
            w=sig*np.sqrt(.373); d1=(np.log(F/k)+.5*w*w)/w
            return np.exp(-r*.373)*(F*norm.cdf(d1)-k*norm.cdf(d1-w))
        iv.append(brentq(lambda sig:bs(sig)-c, 1e-5, 5.))
    sigma_atm=float(np.interp(0, np.log(Kq/F), iv))
    sigma_ref=json.loads((pub/'data/bsbench.json').read_text())['panel_a']['sigma_atm']
    assert abs(sigma_atm-sigma_ref) < 1e-8
    bench=lognormal(K,F,sigma_atm,.373)
    save_npz(out/'03_market_vs_lognormal.npz', m=K/F, market=F*market,
             lognormal=F*bench, K=K, raw_density=market, F=F, T=.373,
             sigma_atm=sigma_atm, quote_K=Kq, quote_iv=np.asarray(iv))
    provenance['figures']['03']=dict(T=.373,forward=float(F),sigma_atm=sigma_atm,
        benchmark_selection='ATM-forward call IV, interpolated linearly in log(K/F) between bracketing raw quotes',
        jacobian='f_m(m)=F*f_S(F*m)', market=summary(K,market),lognormal=summary(K,bench),
        support= [float(K[0]),float(K[-1])],normalization='none')

    # Price density stays RAW. The volatility KDE is the existing 16-run mean.
    sc=np.genfromtxt(w1/'selfconsistency_curves.csv',delimiter=',',names=True)
    data=json.loads((w1/'selfconsistency_data.json').read_text())
    simprov=data['provenance']
    assert all(row['frac_MC_outside_grid']==0 for row in data['rows'])
    for name in ['NN_phi_final.keras','NN_eta_final.keras','metadata.json']:
        assert file_hash(ROOT/'sources/models/nbexpk7'/name)==simprov['model_sha256'][name]
    rep=sc[np.isclose(sc['tau'],.373,rtol=0,atol=1e-12)]
    K4=rep['K']; _,_,f4=evaluate(dax,meta,K4,.373)
    assert np.max(np.abs(f4-rep['fA_raw']))/np.max(f4)<5e-5
    g4=rep['gB_mean']
    save_npz(out/'04_price_vs_volatility.npz',K=K4,prices=f4,volatility=g4,
             per_run_sd=rep['gB_sd'],T=.373)
    sim_means=np.array([row['fwd']*(1+np.asarray(row['mart_err_pct'])/100)
                        for row in data['rows']])
    provenance['figures']['04']=dict(T=.373,prices=summary(K4,f4),volatility_kde=summary(K4,g4),
        simulated_terminal_mean=float(sim_means[2].mean()),simulation=simprov,
        max_gap_relative_peak=float(np.max(np.abs(f4-g4))/np.max(f4)),
        note='Price curve is raw and unsmoothed; volatility curve is the existing Gaussian KDE mean. No extra clipping or renormalization.')

    # Exactly the 316 closes in Nicolas's full window. Preserve the inherited
    # 4.5% trading-day discount; the option model uses 4%.
    with np.load(pub/'data/realised.npz') as a:
        closes=a['realised_closes'].copy();dates=a['realised_dates'].copy()
        K5=a['K'].copy();raw5=a['raw_f'][-1].copy();cached_z=a['z_his'].copy()
    assert len(closes)==316
    disc=closes*np.exp(-.045*np.arange(316)/252)
    zh=(disc-disc.mean())/disc.std(ddof=1)
    assert np.max(np.abs(zh-cached_z))<1e-12
    positive=np.maximum(raw5,0)
    pos_mass=float(TRAP(positive,K5)); pdf=positive/pos_mass
    mu=float(TRAP(K5*pdf,K5));sd=float(np.sqrt(TRAP((K5-mu)**2*pdf,K5)))
    z=(K5-mu)/sd; g=sd*pdf
    ed=np.arange(-4.25,4.251,.25);cnt,ed=np.histogram(zh,ed)
    assert cnt.sum()==316
    save_npz(out/'05_realised_dax_comparison.npz',z=z,option_implied=g,
             raw_K=K5,raw_option_density=raw5,realised_z=zh,realised_closes=closes,
             realised_dates=dates,discounted_closes=disc,hist_edges=ed,
             hist=cnt/(316*np.diff(ed)),T=TAUS[-1],option_mean=mu,option_sd=sd,
             realised_mean=disc.mean(),realised_sd=disc.std(ddof=1))
    provenance['figures']['05']=dict(T=float(TAUS[-1]),n=316,start=str(dates[0]),end=str(dates[-1]),
        realised_discount_rate=.045,option_rate=r,discount_day_count='i/252, i=0..315',
        realised_sd_convention='sample ddof=1',raw=summary(K5,raw5),positive_mass=pos_mass,
        transformation='explicitly clip negative option density and divide by positive mass on [100,15000]; z=(K-own_mean)/own_sd; g=own_sd*f',
        comparison='qualitative P occupation distribution versus Q terminal density; the full series extends beyond option expiry')

    # One common support for EVERY maturity. Include K=0 to close the boundary
    # integral rather than silently renormalizing the archived [100,15000] grid.
    Kt=np.arange(0,15000.625,.625)
    rows=[];densities=[];boundaries=[]
    for i,T in enumerate(TAUS):
        C,d,f=evaluate(dax,meta,Kt,float(T));densities.append(f);boundaries.append(C[0])
        stat=summary(Kt,f);forward=S0*np.exp(r*T);boundary=np.exp(r*T)*C[0]
        sim=float(sim_means[i].mean())
        # Exact finite-support integration-by-parts reference.
        ibp=np.exp(r*T)*(Kt[-1]*d[-1]-C[-1]+C[0])
        rows.append(dict(maturity=float(T),density_mean=stat['first_moment'],
            boundary_value=float(boundary),simulated_mean=sim,forward=float(forward),
            retained_mass=stat['mass'],negative_mass=stat['negative_mass'],
            density_vs_forward_rel=stat['first_moment']/forward-1,
            boundary_vs_forward_rel=boundary/forward-1,simulated_vs_forward_rel=sim/forward-1,
            density_vs_boundary_rel=stat['first_moment']/boundary-1,
            density_vs_simulated_rel=stat['first_moment']/sim-1,
            simulated_mean_se=float(sim_means[i].std(ddof=1)/4),
            support_min=0.,support_max=15000.,finite_support_ibp=float(ibp),
            integration_error_rel=float((stat['first_moment']-ibp)/forward)))
    with (out/'06_mean_identity_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_npz(out/'06_mean_identity_arrays.npz',K=Kt,density=np.array(densities),taus=TAUS,
             simulated_means_by_run=sim_means,boundary_C0=np.array(boundaries))
    provenance['mean_table']=dict(support=[0,15000],step=.625,normalization='none, signed raw density',
        simulated_means='existing 16 equal-size runs, recovered from cached per-run mart_err_pct; not the KDE means',
        boundary='direct frozen price-network evaluation at K=0, multiplied by exp(rT)',
        exp_k_boundary_correction='Structural boundary deficit closes; signed density moments match the forward. Negative density regions remain.',rows=rows)
    assert weight_hash(dax)==dax_load['weights_sha256']
    assert weight_hash(gbm)==gbm_load['weights_sha256']
    for rec in sources:
        if not Path(rec['path']).is_absolute():assert file_hash(ROOT/rec['path'])==rec['sha256']
    import tensorflow as tf
    import keras, scipy
    from importlib.metadata import version
    provenance['software'].update(tensorflow=tf.__version__,keras=keras.__version__,scipy=scipy.__version__)
    provenance['software'].update(protobuf=version('protobuf'),numexpr=version('numexpr'))
    json_write(out/'provenance.json',provenance)
    print('Prepared five figure arrays and five-maturity table; frozen hashes unchanged.')
    print('GBM raw-density limitation:',provenance['figures']['02']['nn'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default=str(ROOT/'output'))
    main(p.parse_args().output)
