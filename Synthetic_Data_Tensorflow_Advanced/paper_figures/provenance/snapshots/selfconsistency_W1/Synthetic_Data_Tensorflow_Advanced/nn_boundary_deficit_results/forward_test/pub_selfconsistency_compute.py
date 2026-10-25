#!/usr/bin/env python3
r"""Compute stage for fig_selfconsistency: price curvature vs the local-vol SDE (7 Aug 2001).

Two routes from ONE calibration (nbexpk7):
    A  f_A(K, tau) = e^{r tau} d2C_NN/dK2        nested-tape autodiff of the phi network
    B  S_tau from dS = r S dt + sigma_NN(S,t) S dW, Euler-Maruyama (forward_test.mc_paths)

Everything the figure shows, and every number its caption quotes, is written here to
    selfconsistency_data.json    scalars, per-seed KS, noise floor, dt check, masses, provenance
    selfconsistency_curves.csv   per-tau curves on the strike grid
and pub_selfconsistency.py only plots those two files.

Monte Carlo design.  R = 16 independent seeds (42 = production seed, as in the original
dashboard; 43..57 added) at the production M = 40000 and dt = 1e-3.  The spread across seeds
is the MC uncertainty of one run; leave-one-out pooling gives the KS noise floor
(selfconsistency_stats.loo_noise_floor).  Half-splits of one run are NOT used: the sampler is
antithetic, so the halves are mirrors of each other.

dt check.  At the representative maturity, dt and dt/2 are run on COUPLED Brownian paths (the
coarse increment is the sum of two fine ones), for all 16 seeds.  The coupled gap isolates
discretisation from sampling noise.  The shortest-maturity step ladder of the original
diagnostic is kept for continuity.

Heavy (~8-10 min of CPU TensorFlow): run on an offload backend with FWD_MODELS / FWD_DATA
pointing at the staged model and quote directories.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import d2surface as D2                 # noqa: E402
import forward_test as FT              # noqa: E402
import selfconsistency_stats as SC     # noqa: E402

M_PATHS = 40000
SEEDS = list(range(FT.SEED, FT.SEED + 16))       # 42 .. 57; SEEDS[0] is the production seed
K_TRAIN = (3600.0, 10000.0)                       # strike range of the 7 Aug training quotes
TAU_REP_INDEX = 2                                 # middle of the five quoted maturities
LADDER_STEPS = (123, 246, 492, 984)               # original shortest-maturity ladder
OUT_JSON = os.path.join(HERE, "selfconsistency_data.json")
OUT_CSV = os.path.join(HERE, "selfconsistency_curves.csv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_sha():
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--M", type=int, default=M_PATHS)
    ap.add_argument("--n-seeds", type=int, default=len(SEEDS))
    args = ap.parse_args()
    seeds = SEEDS[:args.n_seeds]
    assert args.M % 2 == 0 and len(seeds) >= 3
    t_start = time.time()

    # ------------------------------------------------------------ model and grid --
    phi, eta, S0, Tmax, taus = D2.load()        # phi AND eta from the same nbexpk7 dir
    K = D2.grid()
    mdir = os.path.join(FT.MODELS, FT.DAYS[D2.DAY]["model"])
    prov = dict(
        day=D2.DAY, model=FT.DAYS[D2.DAY]["model"], S0=S0, r=FT.R, K_max=FT.KMAX, T_max=Tmax,
        taus=taus, K_grid=dict(lo=float(K[0]), hi=float(K[-1]), n=int(K.size)),
        K_train=list(K_TRAIN), M=args.M, dt=FT.DT, seeds=seeds, production_seed=seeds[0],
        antithetic=True, scheme="Euler-Maruyama in S, float32",
        git_sha=git_sha(),
        model_sha256={f: sha256(os.path.join(mdir, f))
                      for f in ("NN_phi_final.keras", "NN_eta_final.keras", "metadata.json")})
    print(f"model {prov['model']}  S0={S0}  Tmax={Tmax}  taus={taus}")

    # ---------------------------------------------- route A: construction checks --
    # (1) _analyzer (called inside D2.density) asserts the exp_k mapping and that S0, r,
    #     K_max, T_max agree between the pipeline and forward_test.
    # (2) the autodiff second derivative is cross-checked against a central difference of
    #     the network's own call prices -- an independent path to d2C/dK2.
    routeA = []
    for T in taus:
        Kc = np.linspace(K_TRAIN[0], K_TRAIN[1], 257)
        ad = D2.d2_autodiff(phi, S0, Tmax, T, Kc)
        fd = D2.d2_fd(phi, S0, Tmax, T, Kc)
        routeA.append(dict(tau=T, ad_vs_fd_max_abs=float(np.max(np.abs(ad - fd))),
                           ad_peak=float(np.max(ad)),
                           ad_vs_fd_rel=float(np.max(np.abs(ad - fd)) / np.max(ad))))
        print(f"  tau={T:.3f}  |d2C autodiff - FD(h={D2.H_FD:g})|/peak = "
              f"{routeA[-1]['ad_vs_fd_rel']:.2e}")

    # --------------------------------------------------- route B: 16 seeds x M --
    # (3) mc_paths steps S + R S dt + sigma_of(eta, ...) S dW: drift is FT.R, the same r the
    #     analyzer asserted for route A, and sigma_of reads the eta network loaded above.
    runs, mart = [], []
    for s in seeds:
        out, diag = FT.mc_paths(eta, Tmax, S0, 0.0, taus, args.M, seed=s)
        runs.append({T: out[T].astype(float) for T in taus})
        mart.append(diag["martingale"])
        print(f"  seed {s}: {diag['n_steps']} steps, {diag['wall_s']:.1f}s")
    prov["n_steps"] = int(diag["n_steps"])

    rows, curves = [], []
    for i, T in enumerate(taus):
        f_raw = D2.density(phi, S0, Tmax, T, K)
        mass = SC.retained_mass(f_raw, K, *K_TRAIN)
        FA = SC.cdf_from_density(f_raw, K)
        fA = np.maximum(f_raw, 0.0) / mass["mass_clip"]
        mA = float(SC._trapz(K * fA, K))
        sdA = float(np.sqrt(SC._trapz((K - mA) ** 2 * fA, K)))
        samples = [r[T] for r in runs]
        S = samples[0]

        # (4) MC normalisation: every path is counted; report any outside the grid
        out_grid = [float(np.mean((x < K[0]) | (x > K[-1]))) for x in samples]
        out_train = float(np.mean((S < K_TRAIN[0]) | (S > K_TRAIN[1])))
        mass_A_out_train = float(1.0 - (np.interp(K_TRAIN[1], K, FA) - np.interp(K_TRAIN[0], K, FA)))

        # (6-7) exact one-sample KS against the normalised route-A CDF, full support and
        #       restricted to the trained strike range
        ks = [SC.ks_curve_vs_sample(K, FA, x) for x in samples]
        ks_in = [SC.ks_curve_vs_sample(K, FA, x, *K_TRAIN) for x in samples]
        floor = SC.loo_noise_floor(samples)
        iid = SC.kolmogorov_iid(args.M)
        pooled = np.concatenate(samples)
        ks_pool = SC.ks_curve_vs_sample(K, FA, pooled)

        # (8) density curves on a common kernel; MC band from the across-seed spread
        h = SC.bandwidth(S)
        gA = SC.smooth_curve(fA, K, h)
        gB_all = np.array([SC.kde_fixed(x, K, h) for x in samples])
        gB_mean, gB_sd = SC.seed_spread(gB_all)
        FB = SC.empirical_cdf(S, K)

        rows.append(dict(
            tau=T, h=h, mass=mass, mass_A_outside_train=mass_A_out_train,
            frac_MC_outside_grid=max(out_grid), frac_MC_outside_train=out_train,
            ks=ks[0][0], ks_at=ks[0][1], ks_in_train=ks_in[0][0], ks_in_train_at=ks_in[0][1],
            ks_at_in_train=bool(K_TRAIN[0] <= ks[0][1] <= K_TRAIN[1]),
            ks_seeds=[k[0] for k in ks], ks_seeds_at=[k[1] for k in ks],
            ks_seed_mean=float(np.mean([k[0] for k in ks])),
            ks_seed_sd=float(np.std([k[0] for k in ks], ddof=1)),
            ks_pooled=ks_pool[0], ks_pooled_at=ks_pool[1], M_pooled=int(pooled.size),
            floor=floor.tolist(), floor_median=float(np.median(floor)),
            floor_q95=float(np.quantile(floor, 0.95)), floor_max=float(floor.max()),
            ks_iid=iid,
            meanA=mA, sdA=sdA, meanB=float(S.mean()), sdB=float(S.std(ddof=1)),
            fwd=float(S0 * np.exp(FT.R * T)),
            mart_err_pct=[m[round(float(T), 6)]["mart_err_pct"] for m in mart],
            band_rel_max=float(np.max(gB_sd) / np.max(gB_mean)),
            dens_l1=float(SC._trapz(np.abs(gA - gB_all[0]), K)),
            out_of_2sd=float(np.mean(np.abs(gA - gB_all[0]) > 2 * gB_sd)),
            **{f"routeA_{k}": v for k, v in routeA[i].items() if k != "tau"}))
        curves.append(np.column_stack([np.full(K.size, T), K, f_raw, FA, gA, gB_all[0],
                                       gB_mean, gB_sd, FB]))
        r_ = rows[-1]
        print(f"  tau={T:.3f}  KS={r_['ks']:.5f} @K={r_['ks_at']:.0f}  "
              f"in-train {r_['ks_in_train']:.5f}  seeds {r_['ks_seed_mean']:.5f}"
              f"+-{r_['ks_seed_sd']:.5f}  floor med {r_['floor_median']:.5f} "
              f"q95 {r_['floor_q95']:.5f}  pooled {r_['ks_pooled']:.5f}  "
              f"mass {mass['mass']:.5f} neg {mass['neg_mass']:.2e}")

    # ---------------------------------- (9) dt vs dt/2 at the representative tau --
    T_rep = taus[TAU_REP_INDEX]
    FA_rep = SC.cdf_from_density(D2.density(phi, S0, Tmax, T_rep, K), K)
    n_c = int(round(T_rep / FT.DT))
    n_f = int(round(T_rep / (FT.DT / 2)))
    coupled = n_f == 2 * n_c
    dt_rows, coarse_all, fine_all = [], [], []
    for s in seeds:
        dWf = FT._dW(args.M, n_f, s, FT.DT / 2)
        if coupled:
            dWc = (dWf[0::2] + dWf[1::2]).astype(np.float32)
        else:
            dWc = FT._dW(args.M, n_c, s, FT.DT)
        oc, _ = FT.mc_paths(eta, Tmax, S0, 0.0, [T_rep], args.M, dt=FT.DT, dW=dWc)
        of, _ = FT.mc_paths(eta, Tmax, S0, 0.0, [T_rep], args.M, dt=FT.DT / 2, dW=dWf)
        c, f = oc[T_rep].astype(float), of[T_rep].astype(float)
        coarse_all.append(c)
        fine_all.append(f)
        dt_rows.append(dict(seed=s, ks_dt=SC.ks_curve_vs_sample(K, FA_rep, c)[0],
                            ks_dt2=SC.ks_curve_vs_sample(K, FA_rep, f)[0],
                            ks_dt_vs_dt2=SC.ks_two_sample(c, f)[0],
                            sd_dt=float(c.std(ddof=1)), sd_dt2=float(f.std(ddof=1)),
                            mean_abs_path_gap=float(np.mean(np.abs(c - f)))))
        print(f"  dt check seed {s}: KS dt {dt_rows[-1]['ks_dt']:.5f}  dt/2 "
              f"{dt_rows[-1]['ks_dt2']:.5f}  sup|F_dt-F_dt/2| {dt_rows[-1]['ks_dt_vs_dt2']:.5f}")
    pc, pf = np.concatenate(coarse_all), np.concatenate(fine_all)
    d_ks = np.array([r["ks_dt2"] - r["ks_dt"] for r in dt_rows])
    dt_check = dict(
        tau=T_rep, dt=FT.DT, dt2=FT.DT / 2, n_steps=[n_c, n_f], coupled=coupled,
        per_seed=dt_rows,
        ks_dt_mean=float(np.mean([r["ks_dt"] for r in dt_rows])),
        ks_dt2_mean=float(np.mean([r["ks_dt2"] for r in dt_rows])),
        dks_mean=float(d_ks.mean()), dks_se=float(d_ks.std(ddof=1) / np.sqrt(d_ks.size)),
        pooled_ks_dt=SC.ks_curve_vs_sample(K, FA_rep, pc)[0],
        pooled_ks_dt2=SC.ks_curve_vs_sample(K, FA_rep, pf)[0],
        pooled_dt_vs_dt2=SC.ks_two_sample(pc, pf)[0],
        per_run_dt_vs_dt2_max=float(max(r["ks_dt_vs_dt2"] for r in dt_rows)),
        floor_median_rep=rows[TAU_REP_INDEX]["floor_median"],
        M_pooled=int(pc.size))
    print(f"  dt check: mean KS {dt_check['ks_dt_mean']:.5f} -> {dt_check['ks_dt2_mean']:.5f} "
          f"(diff {dt_check['dks_mean']:+.5f} +- {dt_check['dks_se']:.5f}); pooled "
          f"sup|F_dt - F_dt/2| = {dt_check['pooled_dt_vs_dt2']:.5f}")

    # shortest-maturity step ladder (production seed), as in the original diagnostic
    T0 = taus[0]
    FA0 = SC.cdf_from_density(D2.density(phi, S0, Tmax, T0, K), K)
    ladder = []
    for n_st in LADDER_STEPS:
        o, _ = FT.mc_paths(eta, Tmax, S0, 0.0, [T0], args.M, seed=seeds[0], dt=T0 / n_st)
        x = o[T0].astype(float)
        ladder.append(dict(n=n_st, dt=T0 / n_st, ks=SC.ks_curve_vs_sample(K, FA0, x)[0],
                           sdB=float(x.std(ddof=1))))
        print(f"  ladder tau={T0:.3f} n={n_st}: KS {ladder[-1]['ks']:.5f} sd {ladder[-1]['sdB']:.2f}")

    prov["wall_s"] = time.time() - t_start
    with open(OUT_JSON, "w") as fh:
        json.dump(dict(provenance=prov, rows=rows, dt_check=dt_check,
                       ladder=dict(tau=T0, sdA=rows[0]["sdA"], steps=ladder)), fh, indent=1)
    hdr = "tau,K,fA_raw,FA,gA,gB,gB_mean,gB_sd,FB"
    np.savetxt(OUT_CSV, np.vstack(curves), delimiter=",", header=hdr, comments="", fmt="%.8g")
    print(f"-> {OUT_JSON}\n-> {OUT_CSV}\ntotal wall {prov['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
