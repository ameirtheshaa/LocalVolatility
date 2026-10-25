#!/usr/bin/env python3
r"""The ONE TensorFlow step for Figures 7 (market reconstruction) and 8 (BS benchmark).

Loads the frozen 7 Aug 2001 exp_k calibration (nbexpk7) with FWD_MODELS / FWD_DATA
pointed at the main checkout (see forward_test.py:105-106 for the exact env-var
semantics), evaluates the density/price surface on the comparison grid at three step
sizes for the grid-convergence check, and writes:

    data/ivbs_arrays.npz          -- K grids, f, C_NN, boundary derivatives, per dK
    data/ivbs_provenance.json     -- model file hashes/mtimes (before & after,
                                      asserted unchanged), versions, grid, timing

NO retraining: only load_weights() is ever called on the two networks (identical to
forward_test.load_models). There is no .fit(/.compile( anywhere in the loaded call
path, verified below by asserting on the source text of the functions actually
called -- so a future edit that quietly added one would fail this script loudly.

Run (from this directory):
    FWD_MODELS=.../dax_expk/models FWD_DATA=.../dax_expk/data \
        /opt/anaconda3/bin/python3 pub_compute_ivbs.py
Defaults to the main checkout M's dax_expk/{models,data} if the env vars are unset.
"""
import hashlib
import inspect
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ADV = os.path.dirname(os.path.dirname(HERE))                 # Synthetic_Data_Tensorflow_Advanced
WORKTREE = os.path.dirname(ADV)                               # this worktree's root

# The frozen models/data live in the MAIN checkout, not this worktree -- resolve M by
# walking up from the worktree root
# (.../LocalVolatility/.claude/worktrees/<name> -> .../LocalVolatility) if
# FWD_MODELS/FWD_DATA are not already set by the caller.
_MAIN_CANDIDATES = [
    os.path.normpath(os.path.join(WORKTREE, "..", "..", "..")),   # .../LocalVolatility (main)
]


def _default_main_dax_expk():
    for cand in _MAIN_CANDIDATES:
        p = os.path.join(cand, "Synthetic_Data_Tensorflow_Advanced",
                          "nn_boundary_deficit_results", "dax_expk")
        if os.path.isdir(p):
            return p
    raise SystemExit("could not locate the main checkout's dax_expk/ directory; "
                      "set FWD_MODELS and FWD_DATA explicitly")


if "FWD_MODELS" not in os.environ or "FWD_DATA" not in os.environ:
    _dax = _default_main_dax_expk()
    os.environ.setdefault("FWD_MODELS", os.path.join(_dax, "models"))
    os.environ.setdefault("FWD_DATA", os.path.join(_dax, "data"))

import numpy as np                      # noqa: E402

sys.path.insert(0, HERE)
import d2surface as D2                  # noqa: E402
import forward_test as FT               # noqa: E402

DAY = D2.DAY
MODEL_DIR = os.path.join(FT.MODELS, FT.DAYS[DAY]["model"])
MODEL_FILES = ["NN_phi_final.keras", "NN_eta_final.keras", "metadata.json"]

K_LO, K_HI = 100.0, 15000.0
DKS = [2.5, 1.25, 0.625]
H_FD = D2.H_FD             # 50.0 -- the module's own validated central-difference step
TIME_BUDGET_S = 60.0


def _hash_state():
    out = {}
    for fn in MODEL_FILES:
        p = os.path.join(MODEL_DIR, fn)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        out[fn] = dict(sha256=h, mtime=os.path.getmtime(p), size=os.path.getsize(p))
    return out


def _assert_no_training_calls():
    """Static guard: the source of the functions on the model-loading path must not
    call .fit( or .compile( anywhere. Loud failure here means a future edit put a
    training call on this path, not that one silently ran."""
    for fn in (FT.load_models, FT._build_arch, D2.load, D2.call_nn, D2.d2_autodiff):
        src = inspect.getsource(fn)
        for bad in (".fit(", ".compile("):
            assert bad not in src, f"{fn.__name__} source contains {bad!r} -- retraining risk"


def dCdK_fd(phi, S0, Tmax, T, K, h=H_FD):
    """Central finite difference of call_nn -- the boundary slope used for the
    upper/lower tail diagnostics. K must stay >= 2h above zero (K_LO=100 > 2*50)."""
    Cp = D2.call_nn(phi, S0, Tmax, T, np.asarray(K, float) + h)
    Cm = D2.call_nn(phi, S0, Tmax, T, np.asarray(K, float) - h)
    return (Cp - Cm) / (2.0 * h)


def main():
    t_start = time.time()
    print(f"FWD_MODELS = {FT.MODELS}")
    print(f"FWD_DATA   = {FT.DATA}")
    print(f"model dir  = {MODEL_DIR}")

    _assert_no_training_calls()
    print("static check: no .fit(/.compile( on the model-loading path -- OK")

    hash_before = _hash_state()

    phi, eta, S0, Tmax, taus = D2.load()
    quotes = FT.load_quotes(DAY)
    print(f"nbexpk7  S0={S0}  Tmax={Tmax}  r={FT.R}  taus={taus}")
    print(f"quotes file rows (calls, option_type==1): {len(quotes)}")

    hash_after_load = _hash_state()
    for fn in MODEL_FILES:
        assert hash_before[fn]["sha256"] == hash_after_load[fn]["sha256"], (
            f"{fn} hash changed after load_weights() -- retraining suspected")
    print("model file hashes unchanged after load() -- OK")

    grids = {}
    timings = {}
    for dK in DKS:
        n = int(round((K_HI - K_LO) / dK)) + 1
        K = np.linspace(K_LO, K_HI, n)
        t0 = time.time()
        f_by_tau, C_by_tau = [], []
        for T in taus:
            f_by_tau.append(D2.density(phi, S0, Tmax, T, K, clip=False))
            C_by_tau.append(D2.call_nn(phi, S0, Tmax, T, K))
        wall = time.time() - t0
        timings[dK] = wall
        grids[dK] = dict(K=K, f=np.array(f_by_tau), C=np.array(C_by_tau))
        print(f"  dK={dK:<6g} n={n:<6d} wall={wall:.2f}s"
              f"  ({'OK' if wall < TIME_BUDGET_S else 'OVER BUDGET'})")
        if wall > TIME_BUDGET_S:
            print(f"COMPUTE BUDGET EXCEEDED at dK={dK} ({wall:.1f}s > {TIME_BUDGET_S}s) "
                  f"-- stopping per the 60s local-run hard rule; not attempting a finer grid.")
            break

    dK_primary = min(grids.keys())   # finest grid actually computed
    K_fine = grids[dK_primary]["K"]

    # boundary derivatives (FD) at the top and bottom of the primary grid, per tau,
    # for the upper/lower tail diagnostics computed downstream in the analysis script.
    dCdK_hi = np.array([float(np.asarray(dCdK_fd(phi, S0, Tmax, T, K_HI)).reshape(-1)[0])
                        for T in taus])
    dCdK_lo = np.array([float(np.asarray(dCdK_fd(phi, S0, Tmax, T, K_LO)).reshape(-1)[0])
                        for T in taus])

    # call price exactly at the quoted strikes (for the C_f-vs-C_NN self-check and
    # for the market-quote IV; NEVER used to build the density itself).
    C_nn_at_quotes = []
    for T in taus:
        g = quotes[np.isclose(quotes["T"], T)].sort_values("K")
        C_nn_at_quotes.append(D2.call_nn(phi, S0, Tmax, T, g["K"].to_numpy(float)))

    # Jacobian cross-check: autodiff d2C/dK2 vs central-FD d2C/dK2 of call_nn, at
    # ~20 points per tau spanning the reliable band.
    n_jac = 20
    Kj = np.linspace(3600.0, 10000.0, n_jac)
    jac_an = np.array([D2.d2_autodiff(phi, S0, Tmax, T, Kj) for T in taus])
    jac_fd = np.array([D2.d2_fd(phi, S0, Tmax, T, Kj) for T in taus])

    hash_after = _hash_state()
    for fn in MODEL_FILES:
        assert hash_before[fn]["sha256"] == hash_after[fn]["sha256"], (
            f"{fn} hash changed during the compute pass -- retraining suspected")
    print("model file hashes unchanged after the full compute pass -- OK")

    jac_rel = np.abs(jac_an - jac_fd) / np.maximum(np.abs(jac_an).max(axis=1, keepdims=True), 1e-12)
    print(f"Jacobian cross-check: max relative |autodiff-FD| = {jac_rel.max():.3e}")

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    npz_path = os.path.join(HERE, "data", "ivbs_arrays.npz")
    save_kwargs = dict(
        taus=np.array(taus), S0=S0, Tmax=Tmax, r=FT.R,
        K=K_fine, f=grids[dK_primary]["f"], C_nn=grids[dK_primary]["C"],
        dK_primary=dK_primary,
        dCdK_hi=dCdK_hi, dCdK_lo=dCdK_lo,
        K_hi=K_HI, K_lo=K_LO,
        Kj=Kj, jac_autodiff=jac_an, jac_fd=jac_fd,
    )
    for i, dK in enumerate(sorted(grids)):
        save_kwargs[f"conv_K_{i}"] = grids[dK]["K"]
        save_kwargs[f"conv_f_{i}"] = grids[dK]["f"]
        save_kwargs[f"conv_dK_{i}"] = dK
    for i, T in enumerate(taus):
        save_kwargs[f"quotes_K_{i}"] = quotes[np.isclose(quotes["T"], T)].sort_values("K")["K"].to_numpy(float)
        save_kwargs[f"quotes_P_{i}"] = quotes[np.isclose(quotes["T"], T)].sort_values("K")["P"].to_numpy(float)
        save_kwargs[f"C_nn_at_quotes_{i}"] = C_nn_at_quotes[i]
    np.savez_compressed(npz_path, **save_kwargs)
    print(f"-> {npz_path}  ({os.path.getsize(npz_path)/1024:.0f} KB)")

    prov = dict(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        model_dir=MODEL_DIR,
        hash_before=hash_before, hash_after=hash_after,
        hashes_unchanged=True,
        numpy_version=np.__version__,
        DKS_attempted=list(timings.keys()), timings_s=timings,
        dK_primary=dK_primary,
        grid=dict(K_lo=K_LO, K_hi=K_HI),
        n_jacobian_points=n_jac,
        jac_max_relative_diff=float(jac_rel.max()),
        total_wall_s=time.time() - t_start,
        taus=[float(t) for t in taus],
        n_quotes_total=int(len(quotes)),
    )
    prov_path = os.path.join(HERE, "data", "ivbs_provenance.json")
    with open(prov_path, "w") as fh:
        json.dump(prov, fh, indent=2)
    print(f"-> {prov_path}")
    print(f"total wall {time.time()-t_start:.2f}s")


if __name__ == "__main__":
    main()
