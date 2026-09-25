#!/usr/bin/env python3
r"""Fig 1: synthetic ground-truth density benchmark -- raw-quote FD vs NN+autodiff.

Two estimators, kept strictly apart (see derivs.py's module docstring):
    (A) raw-quote FD   -- Breeden-Litzenberger applied to derivs.second_diff_nonuniform on the
                          quote file's OWN C_obs array (must read the on-disk quotes).
    (B) NN + autodiff  -- model.density(T, K) = e^{rT} d^2 C_NN/dK^2 (nn_synth.SynthModel).

Ground truth is truth.npz's f_T{i} = e^{rT} C_KK from an independent Dupire-PDE solve
(fig1_make_datasets.py), restricted to the trained strike range [K_min, K_max] wherever it
enters a metric -- the truth grid's spurious K<5 boundary layer never enters.

Both estimators are checked to have seen the SAME observations: the quote file's C_obs is
hashed against its own meta.sha_C_obs, the run's quotes_source.npz's C_obs is hashed against
ITS meta.sha_C_obs, and the two hashes are cross-checked against each other.

Usage:
    python fig1_eval.py                      # stats only, default runs dir ($FIG1_RUNS)
    python fig1_eval.py --plot               # stats + the two-panel figure
    python fig1_eval.py --runs-dir DIR --runs-glob "s{level:.3f}_seed{seed}"
    python fig1_eval.py --runs-dir DIR --runs-glob "smoke_case" --levels 0.003 --seeds 1 --plot

Outputs (OUTDIR = density_validation/../presentation/figures/forward_density/pub3/):
    fig1_stats.json, fig1_data.npz   -- cached numbers (assertions, metrics, arrays for panel a)
    fig1_density.pdf/.png            -- the two-panel figure (only with --plot)

Plotting reads ONLY fig1_stats.json / fig1_data.npz (never recomputes), so the numbers on the
page are always exactly what's on record.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import derivs as DV   # noqa: E402

OUTDIR = os.path.join(os.path.dirname(HERE), "presentation", "figures",
                      "forward_density", "pub3")
STATS_JSON = os.path.join(OUTDIR, "fig1_stats.json")
DATA_NPZ = os.path.join(OUTDIR, "fig1_data.npz")

FIG1_DATA = os.environ.get("FIG1_DIR", os.path.join(HERE, "fig1_data"))
TRUTH_NPZ = os.path.join(FIG1_DATA, "truth.npz")

DEFAULT_RUNS = os.environ.get(
    "FIG1_RUNS",
    os.path.expanduser("~/mnt/hpc-zsq-gh002/LocalVolatility-experiments/"
                        "density_sweep_20260924/runs"))

NOISE_LEVELS = (0.0, 0.001, 0.003, 0.010)
SEEDS = (1, 2)
N_DENSE = 2000
# Panel (a) shows the LOWEST non-zero noise level (0.1 vol pt): the smallest perturbation at
# which raw FD already fails, and the one with fewest off-scale FD points.
PLOT_LEVEL, PLOT_SEED, PLOT_TAU = 0.001, 1, 0.373

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def quote_path(level, seed):
    return os.path.join(FIG1_DATA, f"quotes_s{level:.3f}_seed{seed}.npz")


def find_run_dir(runs_dir, runs_glob, level, seed):
    pattern = os.path.join(runs_dir, runs_glob.format(level=level, seed=seed))
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


# --------------------------------------------------------------------------------- loading --
def load_quote_file(level, seed, assertions):
    path = quote_path(level, seed)
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    sha = _sha(d["C_obs"])
    ok = sha == meta["sha_C_obs"]
    assertions.append(dict(
        check="quote_file_sha_C_obs", level=level, seed=seed,
        expected=meta["sha_C_obs"], actual=sha, passed=bool(ok)))
    assert ok, f"{path}: sha256(C_obs) != meta.sha_C_obs"
    return dict(T=d["T"], K=d["K"], C_obs=d["C_obs"], C_exact=d["C_exact"], meta=meta,
                sha_C_obs=sha)


def load_run(run_dir, quote_sha, level, seed, assertions):
    """Load the trained model plus its quotes_source.npz, cross-hashed against the quote file."""
    import nn_synth  # local import: heavy (imports TensorFlow); only needed when a run exists

    src_path = os.path.join(run_dir, "quotes_source.npz")
    ds = np.load(src_path, allow_pickle=True)
    src_meta = json.loads(str(ds["meta"]))
    src_sha = _sha(ds["C_obs"])
    ok_self = src_sha == src_meta["sha_C_obs"]
    assertions.append(dict(
        check="run_quotes_source_sha_C_obs", level=level, seed=seed, run_dir=run_dir,
        expected=src_meta["sha_C_obs"], actual=src_sha, passed=bool(ok_self)))
    assert ok_self, f"{src_path}: sha256(C_obs) != its own meta.sha_C_obs"

    ok_cross = src_sha == quote_sha
    assertions.append(dict(
        check="run_and_quote_file_same_observations", level=level, seed=seed, run_dir=run_dir,
        quote_file_sha=quote_sha, run_quotes_source_sha=src_sha, passed=bool(ok_cross)))
    assert ok_cross, (
        f"{run_dir}: quotes_source.npz C_obs hash != fig1_data quote file C_obs hash "
        f"-- estimators A and B would be reading different observations")

    model = nn_synth.load_synth(run_dir)
    return model


# --------------------------------------------------------------------------------- metrics --
def _pooled(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if values.size == 0:
        return None
    return dict(median=float(np.median(values)), min=float(values.min()),
                max=float(values.max()), n=int(values.size))


def estimator_A_metrics(K_sorted, C_sorted, r, T, K_lo, K_hi, f_true_fn):
    """(i) raw-quote FD at the (masked) interior quote strikes."""
    Ki, d2 = DV.second_diff_nonuniform(K_sorted, C_sorted)
    f = DV.density_from_d2(d2, r, T)
    mask = DV.in_domain_mask(Ki, K_lo, K_hi)
    f_true = f_true_fn(Ki)
    # Synthetic quotes are unrounded, so no rounding-aware count applies (cf. fig2_dax.py).
    return dict(
        K_interior=Ki, f=f, mask=mask,
        rel_L1=DV.rel_L1(f, f_true, Ki, mask),
        neg_count=DV.neg_count(f, mask)[0], n_pts=int(mask.sum()),
        neg_mass=DV.neg_mass(f, Ki, mask),
    )


def estimator_B_at_points_metrics(f_B, K, f_true, K_lo, K_hi):
    mask = DV.in_domain_mask(K, K_lo, K_hi)
    return dict(
        rel_L1=DV.rel_L1(f_B, f_true, K, mask),
        neg_count=DV.neg_count(f_B, mask)[0], n_pts=int(mask.sum()),
        neg_mass=DV.neg_mass(f_B, K, mask),
    )


def estimator_B_dense_metrics(K_dense, f_B_dense, f_true_dense, true_in_domain_mass):
    mask = np.ones_like(K_dense, dtype=bool)  # K_dense is already confined to [K_lo, K_hi]
    rel_L1 = DV.rel_L1(f_B_dense, f_true_dense, K_dense, mask)
    neg_frac = DV.neg_point_frac(f_B_dense, mask)
    retained = DV.retained_mass(f_B_dense, K_dense, mask)
    return dict(rel_L1=rel_L1, neg_frac=neg_frac, retained_mass=retained,
                neg_mass=DV.neg_mass(f_B_dense, K_dense, mask),
                min_f_over_true_peak=float(f_B_dense.min() / f_true_dense.max()),
                K_neg=([float(K_dense[f_B_dense < 0].min()), float(K_dense[f_B_dense < 0].max())]
                       if (f_B_dense < 0).any() else None),
                true_in_domain_mass=true_in_domain_mass,
                retained_mass_ratio=retained / true_in_domain_mass)


# --------------------------------------------------------------------------------- compute --
def compute(runs_dir, runs_glob, levels, seeds):
    truth = np.load(TRUTH_NPZ)
    K_fine = truth["K_fine"]
    taus_truth = truth["T"]

    assertions = []
    missing_runs = []
    per_level = {}
    arr = dict(K_fine=K_fine, taus_truth=taus_truth)

    for level in levels:
        per_seed = {}
        for seed in seeds:
            q = load_quote_file(level, seed, assertions)
            meta = q["meta"]
            K_lo, K_hi, r = meta["K_min"], meta["K_max"], meta["r"]
            taus = meta["taus"]

            run_dir = find_run_dir(runs_dir, runs_glob, level, seed)
            model = None
            if run_dir is None:
                warnings.warn(f"no run found for level={level} seed={seed} under "
                              f"{runs_dir!r} (glob {runs_glob!r}) -- estimator B skipped "
                              f"for this (level, seed)")
                missing_runs.append(dict(level=level, seed=seed, runs_dir=runs_dir,
                                         glob=runs_glob))
            else:
                try:
                    model = load_run(run_dir, q["sha_C_obs"], level, seed, assertions)
                except Exception as exc:  # noqa: BLE001 -- report and continue, don't kill the sweep
                    warnings.warn(f"failed to load run {run_dir!r} for level={level} "
                                  f"seed={seed}: {exc!r} -- estimator B skipped")
                    missing_runs.append(dict(level=level, seed=seed, run_dir=run_dir,
                                             error=repr(exc)))
                    model = None

            per_mat = []
            for i, T in enumerate(taus):
                j = int(np.argmin(np.abs(taus_truth - T)))
                assert abs(taus_truth[j] - T) < 1e-6, (
                    f"quote maturity {T} has no matching truth.npz maturity "
                    f"(closest {taus_truth[j]}, diff {abs(taus_truth[j]-T):.2e})")
                f_true_full = truth[f"f_T{j}"]

                def f_true_fn(K, _ft=f_true_full):
                    return np.interp(K, K_fine, _ft)

                m = np.isclose(q["T"], T)
                order = np.argsort(q["K"][m])
                K_sorted = q["K"][m][order]
                C_sorted = q["C_obs"][m][order]

                rec = dict(tau=float(T), n_quotes=int(m.sum()))

                A = estimator_A_metrics(K_sorted, C_sorted, r, T, K_lo, K_hi, f_true_fn)
                rec["A"] = dict(rel_L1=A["rel_L1"], neg_count=A["neg_count"],
                                n_pts=A["n_pts"], neg_mass=A["neg_mass"])

                # B is scored on THIS maturity's quoted strike range, the same interval the
                # raw-FD estimator covers -- not on the global training box [K_min, K_max],
                # which at several maturities extends well past the quotes.
                Kq_lo, Kq_hi = float(K_sorted[0]), float(K_sorted[-1])
                rec["quoted_range"] = [Kq_lo, Kq_hi]
                dom_fine = DV.in_domain_mask(K_fine, Kq_lo, Kq_hi)
                true_in_domain_mass = DV.retained_mass(f_true_full, K_fine, dom_fine)
                mass_ge_50 = DV.retained_mass(f_true_full, K_fine, K_fine >= 50.0)
                rec["truth_sanity"] = dict(in_domain_mass=true_in_domain_mass,
                                           mass_K_ge_50=mass_ge_50)

                if model is not None:
                    K_i = A["K_interior"]
                    f_B_at_quotes = model.density(T, K_i)
                    f_true_at_quotes = f_true_fn(K_i)
                    B_at = estimator_B_at_points_metrics(f_B_at_quotes, K_i, f_true_at_quotes,
                                                         K_lo, K_hi)
                    rec["B_at_quote_strikes"] = B_at

                    K_dense = np.linspace(Kq_lo, Kq_hi, N_DENSE)
                    C_ex_sorted = q["C_exact"][m][order]
                    C_nn_q = model.call(T, K_sorted)
                    rec["B_price_rmse"] = dict(
                        vs_observed=float(np.sqrt(np.mean((C_nn_q - C_sorted) ** 2))),
                        vs_exact=float(np.sqrt(np.mean((C_nn_q - C_ex_sorted) ** 2))),
                        injected_noise=float(np.sqrt(np.mean((C_sorted - C_ex_sorted) ** 2))))
                    f_B_dense = model.density(T, K_dense)
                    f_true_dense = f_true_fn(K_dense)
                    B_dense = estimator_B_dense_metrics(K_dense, f_B_dense, f_true_dense,
                                                        true_in_domain_mass)
                    rec["B_dense"] = B_dense
                else:
                    rec["B_at_quote_strikes"] = None
                    rec["B_dense"] = None

                per_mat.append(rec)

                if abs(level - PLOT_LEVEL) < 1e-9 and seed == PLOT_SEED and abs(T - PLOT_TAU) < 1e-6:
                    arr["plot_K_fine_dom"] = K_fine[dom_fine]
                    arr["plot_f_true_dom"] = f_true_full[dom_fine]
                    arr["plot_K_quote_interior"] = A["K_interior"]
                    arr["plot_f_A"] = A["f"]
                    arr["plot_K_lo"], arr["plot_K_hi"] = Kq_lo, Kq_hi
                    if model is not None:
                        K_dense_plot = np.linspace(Kq_lo, Kq_hi, N_DENSE)
                        arr["plot_K_dense"] = K_dense_plot
                        arr["plot_f_NN"] = model.density(T, K_dense_plot)

            level_key = f"{level:.3f}"
            per_seed[str(seed)] = dict(K_min=K_lo, K_max=K_hi, r=r,
                                       run_dir=run_dir, per_maturity=per_mat)

        # pooled over maturities AND seeds for this noise level
        A_rel, A_negfrac, B_at_rel, B_dense_rel, B_dense_negfrac, B_dense_massratio = (
            [], [], [], [], [], [])
        rmse_obs, rmse_ex, noise_rms = [], [], []
        for seed_rec in per_seed.values():
            for rec in seed_rec["per_maturity"]:
                A_rel.append(rec["A"]["rel_L1"])
                A_negfrac.append(rec["A"]["neg_count"] / rec["A"]["n_pts"])
                if rec["B_at_quote_strikes"] is not None:
                    B_at_rel.append(rec["B_at_quote_strikes"]["rel_L1"])
                if rec["B_dense"] is not None:
                    B_dense_rel.append(rec["B_dense"]["rel_L1"])
                    B_dense_negfrac.append(rec["B_dense"]["neg_frac"])
                    B_dense_massratio.append(rec["B_dense"]["retained_mass_ratio"])
                if rec.get("B_price_rmse") is not None:
                    rmse_obs.append(rec["B_price_rmse"]["vs_observed"])
                    rmse_ex.append(rec["B_price_rmse"]["vs_exact"])
                    noise_rms.append(rec["B_price_rmse"]["injected_noise"])

        per_level[level_key] = dict(
            per_seed=per_seed,
            pooled=dict(
                A_rel_L1=_pooled(A_rel), A_neg_frac=_pooled(A_negfrac),
                B_at_quotes_rel_L1=_pooled(B_at_rel),
                B_dense_rel_L1=_pooled(B_dense_rel),
                B_dense_neg_frac=_pooled(B_dense_negfrac),
                B_dense_mass_ratio=_pooled(B_dense_massratio),
                B_price_rmse_vs_observed=_pooled(rmse_obs),
                B_price_rmse_vs_exact=_pooled(rmse_ex),
                injected_price_noise_rms=_pooled(noise_rms),
            ))

    stats = dict(
        runs_dir=runs_dir, runs_glob=runs_glob,
        levels=list(levels), seeds=list(seeds),
        plot_level=PLOT_LEVEL, plot_seed=PLOT_SEED, plot_tau=PLOT_TAU,
        missing_runs=missing_runs,
        assertions=assertions,
        per_level=per_level,
    )

    os.makedirs(OUTDIR, exist_ok=True)
    with open(STATS_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    np.savez(DATA_NPZ, **arr)
    print(f"wrote {STATS_JSON}")
    print(f"wrote {DATA_NPZ}")
    return stats, arr


# ----------------------------------------------------------------------------------- plot --
def plot():
    """Build the two-panel figure. Reads ONLY the cached fig1_stats.json / fig1_data.npz."""
    import journal_style as JS

    with open(STATS_JSON) as f:
        stats = json.load(f)
    arr = np.load(DATA_NPZ)

    JS.use()
    import matplotlib.pyplot as plt

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(JS.DOUBLE_COL_WIDTH, 2.6))

    # -------------------------------------------------- panel (a): representative maturity --
    sc = 1e4
    K_dom, f_true_dom = arr["plot_K_fine_dom"], arr["plot_f_true_dom"]
    K_lo, K_hi = float(arr["plot_K_lo"]), float(arr["plot_K_hi"])
    axa.axhline(0.0, color="grey", lw=0.6, zorder=1)
    axa.plot(K_dom, sc * f_true_dom, color=JS.TRUTH_COLOR, lw=1.1, label=r"$f_{\rm true}$",
             zorder=2)
    has_nn = "plot_K_dense" in arr.files
    if has_nn:
        axa.plot(arr["plot_K_dense"], sc * arr["plot_f_NN"], color=JS.NN_COLOR, lw=1.2,
                 label=r"$f_{\rm NN}$", zorder=3)

    Kq, fA = arr["plot_K_quote_interior"], arr["plot_f_A"]
    # y-clip: keep the true density shape visible; drive off-scale FD points to triangles
    ylo_ref = sc * min(0.0, f_true_dom.min())
    yhi_ref = sc * f_true_dom.max()
    pad = 0.15 * (yhi_ref - ylo_ref)
    ylo, yhi = ylo_ref - pad, yhi_ref + pad * 1.6
    fA_sc = sc * fA
    in_range = (fA_sc >= ylo) & (fA_sc <= yhi)
    below = fA_sc < ylo
    above = fA_sc > yhi
    axa.plot(Kq[in_range], fA_sc[in_range], ls="none", marker="o", ms=3.2, mew=0,
             color=JS.RAW_FD_COLOR, label="raw-quote FD", zorder=4)
    n_offscale = int(below.sum() + above.sum())
    if below.any():
        axa.plot(Kq[below], np.full(below.sum(), ylo), ls="none", marker="v", ms=4.5,
                 mew=0, color=JS.RAW_FD_COLOR, zorder=5, clip_on=False)
    if above.any():
        axa.plot(Kq[above], np.full(above.sum(), yhi), ls="none", marker="^", ms=4.5,
                 mew=0, color=JS.RAW_FD_COLOR, zorder=5, clip_on=False)
    axa.set_ylim(ylo, yhi)
    axa.set_xlim(K_lo, K_hi)
    axa.set_xlabel(r"Strike $K$")
    axa.set_ylabel(r"Density $f(K)$ ($\times 10^{-4}$)")
    axa.legend(loc="upper right")
    JS.panel_label(axa, "(a)")

    # -------------------------------------------------- panel (b): rel L1 vs noise level --
    levels = stats["levels"]
    x = np.arange(len(levels))
    xticklabels = [f"{100*lv:.1f}".rstrip("0").rstrip(".") if lv > 0 else "0" for lv in levels]

    def series(key_path):
        med, lo, hi, negfrac = [], [], [], []
        for lv in levels:
            p = stats["per_level"][f"{lv:.3f}"]["pooled"]
            node = p
            for k in key_path:
                node = node[k] if node is not None else None
            if node is None:
                med.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            else:
                med.append(node["median"]); lo.append(node["min"]); hi.append(node["max"])
            nf = p.get("A_neg_frac") if key_path[0] == "A_rel_L1" else None
            negfrac.append(nf["median"] if nf else None)
        return np.array(med), np.array(lo), np.array(hi), negfrac

    A_med, A_lo, A_hi, A_negfrac = series(["A_rel_L1"])
    B_med, B_lo, B_hi, _ = series(["B_dense_rel_L1"])

    axb.set_yscale("log")
    axb.errorbar(x - 0.06, A_med, yerr=[A_med - A_lo, A_hi - A_med], fmt="o", ms=4,
                capsize=2.5, color=JS.RAW_FD_COLOR, label="raw-quote FD", zorder=3)
    axb.errorbar(x + 0.06, B_med, yerr=[B_med - B_lo, B_hi - B_med], fmt="s", ms=4,
                capsize=2.5, color=JS.NN_COLOR, label="NN + autodiff", zorder=3)

    # negative-point fraction of FD as small text above each point, only if uncluttered
    # The FD negative-point fractions go in the caption (macros), not on the axes: in-panel
    # labels collided with the error bars.
    uncluttered = False
    if uncluttered:
        for xi, ymed, nf in zip(x - 0.06, A_med, A_negfrac):
            if nf is not None and np.isfinite(ymed):
                axb.annotate(f"{100*nf:.0f}% neg", (xi, ymed), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=5.5, color=JS.RAW_FD_COLOR)

    axb.set_xticks(x)
    axb.set_xticklabels(xticklabels)
    axb.set_xlabel(r"IV noise $s$ (vol pts)")
    axb.set_ylabel(r"Relative $L^1$ density error")
    axb.legend(loc="upper left")
    JS.panel_label(axb, "(b)")

    fig.tight_layout()
    paths = JS.save(fig, "fig1_density", OUTDIR)

    stats["plot_n_offscale_fd_points"] = n_offscale
    stats["plot_uncluttered_negfrac_annotation"] = uncluttered
    with open(STATS_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS,
                    help="base directory holding one subdir per (level, seed) run")
    ap.add_argument("--runs-glob", default="s{level:.3f}_seed{seed}",
                    help="glob pattern (relative to --runs-dir) for a run's directory name; "
                         "format fields {level} and {seed} are substituted first")
    ap.add_argument("--levels", type=float, nargs="+", default=list(NOISE_LEVELS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--plot", action="store_true", help="also render fig1_density.pdf/.png")
    args = ap.parse_args()

    compute(args.runs_dir, args.runs_glob, args.levels, args.seeds)
    if args.plot:
        plot()


if __name__ == "__main__":
    main()
