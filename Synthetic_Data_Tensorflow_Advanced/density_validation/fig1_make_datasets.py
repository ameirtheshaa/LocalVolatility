#!/usr/bin/env python3
r"""Fig 1 synthetic benchmark: generate the controlled quote sets and the ground truth.

World: the paper's eq. 4.1 local vol, sigma(t, x) = s_b + y e^{-y}, y = (t + 0.1) sqrt(x + 0.1),
x = S/S0, with s_b = 0.1 so implied vols sit in the DAX 7-Aug range; S0, r, the call strike
ladder and the maturities are those of the 7 Aug 2001 DAX calls (non-uniform strikes).

Observations: exact Dupire-PDE call prices at the quoted (T, K) points, perturbed by
independent per-quote implied-vol noise eps ~ N(0, s^2), s in NOISE_LEVELS:
    0      -- discretisation only;
    0.001  -- low noise (raw-FD negativity below the DAX 7-Aug rate of 36/207);
    0.003  -- ~ robust (1.4826*MAD) scale of the DAX file's "market - calibrated vol" residual;
    0.010  -- ~ its 90th percentile.
Ground truth: e^{rT} C_KK from the same PDE on a fine grid.  It is the data-GENERATOR, so it
is independent of both estimators (raw-quote FD and NN+autodiff), which only ever see the
noisy quotes written here.

Default run recomputes ONLY truth.npz: the quote files below are the fixed observations the
eight Fig 1 networks were trained on and are committed to git.  `--regenerate-quotes` rewrites
them too (their hashes would then no longer match the trained runs).

Outputs (OUT = $FIG1_DIR or density_validation/fig1_data/):
    quotes_s{level}_seed{k}.npz   T, K, C_obs, C_exact, iv_exact, iv_obs, meta(json)
    truth.npz                     K_fine, f_T{i}, T, C_fine_T{i}, convergence check
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from truth import dupire_pde_calls, sigma_eq41, density_truth   # noqa: E402

ASSETS = os.environ.get("LV_ASSETS", "/Users/ameirshaa/Dropbox/School/Graduate/CERN/Temp_Files/"
                        "Temp_Stuff/Git/LocalVolatility/Synthetic_Data_Tensorflow_Advanced")
CSV = os.path.join(ASSETS, "nn_boundary_deficit_results", "dax_expk", "data",
                   "dataTrain_7_August_2001.csv")
OUT = os.environ.get("FIG1_DIR", os.path.join(HERE, "fig1_data"))

S0, R = 5752.51, 0.04
SIGMA = dict(sigma_base=0.1, t_shift=0.1, x_shift=0.1)
NOISE_LEVELS = (0.0, 0.001, 0.003, 0.010)
SEEDS = (1, 2)
DK, DT = 2.0, 1e-4           # PDE grid (fine read-off grid is DK/4); DT hits every 3-dp maturity
KMAX_GRID = 6.0 * S0


def sigma_loc(T, K):
    return sigma_eq41(T, K / S0, **SIGMA)


def bs_call(S, K, T, r, v):
    d1 = (np.log(S / K) + (r + 0.5 * v * v) * T) / (v * np.sqrt(T))
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - v * np.sqrt(T))


def implied_vol(C, K, T):
    lo = max(S0 - K * np.exp(-R * T), 0.0)
    if C <= lo + 1e-10:
        return np.nan
    return brentq(lambda v: bs_call(S0, K, T, R, v) - C, 1e-4, 5.0, xtol=1e-12)


def dax_ladder():
    d = pd.read_csv(CSV)
    d.columns = [c.replace("\n", " ") for c in d.columns]
    c = d[d["Option type"] == 1]
    return {float(T): np.sort(g["Strike"].to_numpy(float)) for T, g in c.groupby("Maturity")}


TRUTH_ONLY = "--regenerate-quotes" not in sys.argv


def main():
    os.makedirs(OUT, exist_ok=True)
    ladder = dax_ladder()
    taus = sorted(ladder)
    t0 = time.time()
    n_steps = int(round(max(taus) / DT))
    Kg, Cd = dupire_pde_calls(sigma_loc, S0, R, taus, KMAX_GRID, DK / 4, n_steps)
    # Truth-accuracy floor, measured in BOTH directions: a coarser strike grid (same dT) and a
    # halved time step (same dK).  The reported floor is the larger of the two.
    Kg2, Cd2 = dupire_pde_calls(sigma_loc, S0, R, taus, KMAX_GRID, DK / 2, n_steps)
    Kg3, Cd3 = dupire_pde_calls(sigma_loc, S0, R, taus, KMAX_GRID, DK / 4, 2 * n_steps)
    print(f"PDE solves {time.time()-t0:.1f}s")
    from derivs import second_diff_nonuniform, density_from_d2
    truth, conv, conv_t = {}, [], []
    for i, T in enumerate(taus):
        assert abs(round(T / DT) * DT - T) < 1e-9, "maturity must fall on the PDE time grid"
        Ki, d2 = second_diff_nonuniform(Kg, Cd[T])
        f = density_from_d2(d2, R, T)
        Ki2, d22 = second_diff_nonuniform(Kg2, Cd2[T])
        f2 = np.interp(Ki, Ki2, density_from_d2(d22, R, T))
        m = (Ki > 1000) & (Ki < 15000)
        conv.append(float(np.trapezoid(abs(f - f2)[m], Ki[m]) / np.trapezoid(f[m], Ki[m])))
        f3 = density_from_d2(second_diff_nonuniform(Kg3, Cd3[T])[1], R, T)
        conv_t.append(float(np.trapezoid(abs(f - f3)[m], Ki[m]) / np.trapezoid(f[m], Ki[m])))
        truth[f"f_T{i}"] = f
        truth[f"C_fine_T{i}"] = Cd[T]
        # K < 50 is excluded from the sanity integrals only (the kinked initial condition leaves
        # a small near-K=0 transient); every quoted strike is >= 3600.
        w = Ki >= 50.0
        print(f"  T={T:.3f} mass[K>=50]={np.trapezoid(f[w], Ki[w]):.6f} "
              f"mean/F={np.trapezoid(Ki[w]*f[w], Ki[w])/(S0*np.exp(R*T)):.6f} "
              f"refine-dK={conv[-1]:.1e} refine-dT={conv_t[-1]:.1e} ATM sigma_loc={sigma_loc(T, S0):.3f}")
    np.savez(os.path.join(OUT, "truth.npz"), K_fine=Ki, K_grid=Kg, T=np.array(taus),
             refine_relL1=np.array(conv), refine_dT_relL1=np.array(conv_t), **truth)
    if TRUTH_ONLY:
        # The quote files are the fixed observations the 8 networks were trained on (committed
        # to git); regenerating them would change their hashes.  Report how far their exact
        # prices sit from the current solver instead.
        from scipy.interpolate import CubicSpline
        q = np.load(os.path.join(OUT, "quotes_s0.000_seed1.npz"))
        dev = [abs(float(CubicSpline(Kg, Cd[float(T)])(K)) - c)
               for T, K, c in zip(q["T"], q["K"], q["C_exact"])]
        print(f"max |C_exact(stored quotes) - C(current solver)| = {max(dev):.2e}")
        np.savez(os.path.join(OUT, "truth.npz"), K_fine=Ki, K_grid=Kg, T=np.array(taus),
                 refine_relL1=np.array(conv), refine_dT_relL1=np.array(conv_t),
                 quote_price_dev_max=max(dev), **truth)
        return

    # exact quotes at the DAX ladder (cubic interpolation of the fine-grid price is ~exact)
    from scipy.interpolate import CubicSpline
    T_all, K_all, C_ex, iv_ex = [], [], [], []
    for T in taus:
        cs = CubicSpline(Kg, Cd[T])
        for K in ladder[T]:
            c = float(cs(K))
            T_all.append(T); K_all.append(K); C_ex.append(c); iv_ex.append(implied_vol(c, K, T))
    T_all, K_all, C_ex, iv_ex = map(np.array, (T_all, K_all, C_ex, iv_ex))
    print(f"exact-quote IV range {np.nanmin(iv_ex):.3f}-{np.nanmax(iv_ex):.3f}, "
          f"{np.isnan(iv_ex).sum()} quotes at intrinsic (noise-free)")

    meta_base = dict(S0=S0, r=R, sigma=SIGMA, K_min=float(K_all.min()), K_max=float(K_all.max()),
                     T_max=float(max(taus)), taus=taus, source_ladder=os.path.basename(CSV))
    for s in NOISE_LEVELS:
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * seed + int(round(s * 1e4)))
            eps = rng.normal(0.0, s, size=C_ex.size) if s > 0 else np.zeros(C_ex.size)
            iv_obs = iv_ex + eps
            C_obs = np.where(np.isnan(iv_ex), C_ex,
                             bs_call(S0, K_all, T_all, R, np.maximum(np.nan_to_num(iv_obs, nan=0.2), 1e-3)))
            meta = dict(meta_base, noise_iv=s, seed=seed,
                        sha_C_obs=hashlib.sha256(C_obs.astype(np.float64).tobytes()).hexdigest())
            fn = os.path.join(OUT, f"quotes_s{s:.3f}_seed{seed}.npz")
            np.savez(fn, T=T_all, K=K_all, C_obs=C_obs, C_exact=C_ex, iv_exact=iv_ex,
                     iv_obs=iv_obs, meta=json.dumps(meta))
            print(f"  wrote {os.path.basename(fn)}  price-noise RMS={np.sqrt(np.mean((C_obs-C_ex)**2)):.3f}")


if __name__ == "__main__":
    main()
