"""Stage 1 of Main Figure 2 (key "selfconsistency"): price-curvature density vs simulated law.

The figure asks whether the density read from the curvature of the learned call-price surface
(route A) agrees with the terminal distribution of the learned local-volatility model, obtained
by simulation (route B).  Nothing is simulated, trained or evaluated here.  This module reads the
frozen snapshot of the run that produced both routes (provenance/snapshots/selfconsistency_W1;
every file is hash-checked against provenance/PROVENANCE.json first), recomputes what can be
recomputed from the cached values, and writes data/selfconsistency.{npz,json} for render/.

Definitions (pub_selfconsistency_compute.py, selfconsistency_stats.py, pub_selfconsistency.py):

* route A    f_A(K) = exp(r tau) d2C_NN/dK2 on a 2.5-point strike grid, negatives clipped and
             renormalised, then convolved with the SAME Gaussian kernel (bandwidth
             h = sd * (M/2)^(-1/5)) that the route-B KDE uses.  The curve drawn as "NN density"
             is this smoothed curve (gA).
* route B    Euler-Maruyama in S, dt = 1e-3, M = 40,000 antithetic paths per run, 16 independent
             runs (seeds 42..57); seed 42 is the production run.  gB = KDE of the seed-42
             terminal values, gB_sd = across-seed s.d. of the 16 KDEs (the sampling variability
             of ONE run), gB_mean = their mean.
* KS         exact one-sample Kolmogorov-Smirnov distance between the UNSMOOTHED route-A CDF
             and the empirical CDF of one run, evaluated at the jump points of the sample.
* reference  empirical leave-one-out "noise floor": each run against the pool of the other 15,
             rescaled to the one-run scale.  Any bias common to all runs cancels in it.
* pooled KS  the same KS with all 16 runs pooled (640,000 paths).

The cached out-of-band count of the source JSON is deliberately never read into the data
files: it is dominated by the tails of the whole grid and is not a caption fact.

Run:  python -m paper_figures.extract.selfconsistency   (from Synthetic_Data_Tensorflow_Advanced)
"""
import json
import os

import numpy as np

if __package__:
    from .. import data_io as D
    from .. import manifest as M
else:                                   # run as a script: python paper_figures/extract/selfconsistency.py
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from paper_figures import data_io as D
    from paper_figures import manifest as M

KEY = "selfconsistency"
SNAP_NAME = "selfconsistency_W1"

FT_DIR = os.path.join(M.SNAP_W1, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                      "forward_test")
DATA_JSON = os.path.join(FT_DIR, "selfconsistency_data.json")
CURVES_CSV = os.path.join(FT_DIR, "selfconsistency_curves.csv")
PROVENANCE_JSON = os.path.join(M.PF, "provenance", "PROVENANCE.json")

# (file name inside forward_test/, role).  "data" files are read; "definition" files are only
# the code whose definitions this module follows (they are hash-checked and listed, not run).
SOURCE_FILES = (("selfconsistency_data.json", "data"),
                ("selfconsistency_curves.csv", "data"),
                ("selfconsistency_stats.py", "definition"),
                ("pub_selfconsistency_compute.py", "definition"),
                ("pub_selfconsistency.py", "definition"))

# Panel (a) window, as in pub_selfconsistency.xwindow: route-A CDF quantiles, padded.
WINDOW_QUANTILES = (1e-3, 1.0 - 1e-3)
WINDOW_PAD = 0.04
TAU_REP_INDEX = 2                       # pub_selfconsistency_compute.TAU_REP_INDEX
LADDER_STEPS = (123, 246, 492, 984)     # shortest-maturity step ladder of the source run
_RTOL = 1e-12                           # recomputed-vs-cached comparison (JSON round-trips exactly)
_CSV_RTOL = 1e-6                        # CSV columns are written with %.8g: compare to 8 digits

_DEFINITIONS = {
    "route_a": "NN density from the curvature of the call-price surface, exp(r tau) d2C/dK2, "
               "negatives clipped and renormalised, convolved with the Gaussian kernel of the "
               "route-B KDE.",
    "route_b": "KDE of the terminal values of the Euler-simulated local-vol model "
               "(dt = 0.001, 40,000 antithetic paths per run), same kernel as route A.",
    "band": "gB +- 2 gB_sd; gB_sd is the across-seed s.d. of the 16 route-B KDEs, i.e. the "
            "empirical sampling variability of a single run.",
    "ks": "exact one-sample KS distance between the unsmoothed route-A CDF and the empirical CDF "
          "of one run.",
    "reference": "leave-one-out noise floor: each run against the pool of the other 15, rescaled "
                 "to the one-run scale; box = median to 95th percentile over the 16 runs.",
    "pooled_ks": "the same KS with all 16 runs pooled (640,000 paths).",
    "derived_gaps": "max_gap_rel_peak = max over the 5961-point grid of |gA - gB_mean| / max gA; "
                    "l1_rel_trained = trapezoid integral of |gA - gB_mean| over K in [3600, 10000] "
                    "divided by that of gA; the *_seed42 values use gB (the plotted seed-42 run) "
                    "instead of gB_mean; band_halfwidth_pct_peak = 200 max(gB_sd) / max(gB_mean).",
    "pooled_noise": "orientation only: reference median (95th percentile) divided by sqrt(16), the "
                    "noise-only KS scale of a 16-run pool if KS noise scales as 1/sqrt(n).",
    "dt_check": "dt vs dt/2 on coupled Brownian paths, all 16 seeds, tau = 0.373 only; a separate "
                "simulation from the 16 production runs, so its mean KS at dt differs slightly from "
                "the panel (b) seed mean at tau = 0.373.",
    "ladder": "single seed (42), uncoupled runs, tau = 0.123 only, 123 to 984 steps.",
}

_CAVEATS = [
    "The KS distance mixes the network's Dupire-equation residual, Euler time-discretisation "
    "error and Monte Carlo noise; it is not a direct measure of the Dupire residual.",
    "The sampling reference compares one run with the others pooled, so it cannot represent a "
    "bias shared by all runs (model bias).",
    "The grey band in panel (a) is empirical sampling variability of one run, not a confidence "
    "interval for the true density.",
    "The drawn NN and simulation curves are both smoothed with the same Gaussian kernel; the KS "
    "distance uses the unsmoothed route-A CDF.",
    "The step-refinement ladder is one seed and uncoupled; the coupled dt vs dt/2 test exists "
    "only at tau = 0.373.",
]


# ------------------------------------------------------------------------ helpers ----
def _trapz(y, x):
    return float((getattr(np, "trapezoid", None) or np.trapz)(y, x))


def _close(a, b, what, rtol=_RTOL):
    """Raise unless a == b to `rtol` (default: the JSON round-trip precision; a, b scalars)."""
    if not np.isclose(a, b, rtol=rtol, atol=0.0):
        raise ValueError(f"{what}: recomputed {a!r} != cached {b!r}")


def _rel_w0(path):
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def checked_sources():
    """[{path (relative to the worktree), sha256, role}] after verifying the recorded hashes."""
    with open(PROVENANCE_JSON, "r", encoding="utf-8") as fh:
        rec = json.load(fh)["sources"][SNAP_NAME]
    by_copy = {f["copy"]: f for f in rec["files"]}
    out = []
    for name, role in SOURCE_FILES:
        path = os.path.join(FT_DIR, name)
        copy = os.path.relpath(path, M.PF).replace(os.sep, "/")
        if copy not in by_copy:
            raise RuntimeError(f"{copy} is not listed in provenance/PROVENANCE.json")
        want = by_copy[copy]
        got = D.sha256(path)
        if got != want["sha256"] or os.path.getsize(path) != want["size"]:
            raise RuntimeError(f"snapshot file {copy} differs from PROVENANCE.json "
                               f"(sha256 {got[:12]}.. vs {want['sha256'][:12]}..)")
        out.append({"path": _rel_w0(path), "sha256": got, "role": role})
    return out


def _load_curves(taus, n_grid):
    """{tau: structured-array slice} of the per-tau curves, with grid and CDF sanity checks."""
    raw = np.genfromtxt(CURVES_CSV, delimiter=",", names=True)
    cur = []
    for T in taus:
        c = raw[np.isclose(raw["tau"], T, rtol=0.0, atol=1e-9)]
        if c.size != n_grid:
            raise ValueError(f"tau={T}: {c.size} CSV rows, expected {n_grid}")
        if not np.all(np.diff(c["FA"]) >= 0):
            raise ValueError(f"tau={T}: route-A CDF is not non-decreasing")
        cur.append(c)
    if sum(c.size for c in cur) != raw.size:
        raise ValueError("CSV holds rows for maturities other than the five in the JSON")
    for c in cur[1:]:
        if not np.array_equal(c["K"], cur[0]["K"]):
            raise ValueError("strike grids differ between maturities")
    return cur


def window(K, FA, quantiles=WINDOW_QUANTILES, pad=WINDOW_PAD):
    """Strike window holding the central 99.8% of route A, padded 4% (pub_selfconsistency.xwindow)."""
    lo = float(np.interp(quantiles[0], FA, K))
    hi = float(np.interp(quantiles[1], FA, K))
    w = hi - lo
    return lo - pad * w, hi + pad * w


def _check_structure(st, taus):
    prov, rows = st["provenance"], st["rows"]
    if tuple(prov["taus"]) != tuple(taus) or tuple(taus) != M.TAUS:
        raise ValueError(f"maturities {prov['taus']} differ from manifest.TAUS {M.TAUS}")
    if tuple(prov["K_train"]) != M.TRAINED_RANGE:
        raise ValueError(f"K_train {prov['K_train']} != manifest.TRAINED_RANGE")
    if taus[TAU_REP_INDEX] != M.REP_TAU:
        raise ValueError("representative maturity differs from manifest.REP_TAU")
    if (prov["S0"], prov["r"]) != (M.S0, M.R):
        raise ValueError("S0 / r differ from the manifest")
    if len(rows) != len(taus) or [r["tau"] for r in rows] != list(taus):
        raise ValueError("rows are not one per manifest maturity, in order")
    n_runs = len(prov["seeds"])
    if n_runs != 16 or prov["production_seed"] != prov["seeds"][0]:
        raise ValueError("expected 16 seeds with the production seed first")
    for r in rows:
        if len(r["ks_seeds"]) != n_runs or len(r["floor"]) != n_runs:
            raise ValueError(f"tau={r['tau']}: per-run arrays are not of length {n_runs}")
        if r["M_pooled"] != n_runs * prov["M"]:
            raise ValueError(f"tau={r['tau']}: pooled size {r['M_pooled']} != {n_runs} x M")
    return n_runs


# -------------------------------------------------------------------------- build ----
def build():
    """Compute ``(arrays, meta)`` for data/selfconsistency from the verified snapshot."""
    sources = checked_sources()
    with open(DATA_JSON, "r", encoding="utf-8") as fh:
        st = json.load(fh)
    prov, rows = st["provenance"], st["rows"]
    taus = list(prov["taus"])
    n_runs = _check_structure(st, taus)
    cur = _load_curves(taus, prov["K_grid"]["n"])
    lo_tr, hi_tr = M.TRAINED_RANGE

    # ---- per-maturity statistics, recomputed from the per-run values and checked ----
    ks_seeds = np.array([r["ks_seeds"] for r in rows], dtype=float)         # (5, 16)
    floor = np.array([r["floor"] for r in rows], dtype=float)               # (5, 16)
    per_tau, derived_tau = [], []
    for i, r in enumerate(rows):
        ks, fl = ks_seeds[i], floor[i]
        mean, sd = float(np.mean(ks)), float(np.std(ks, ddof=1))
        med, q95, mx = float(np.median(fl)), float(np.quantile(fl, 0.95)), float(np.max(fl))
        _close(mean, r["ks_seed_mean"], f"tau={r['tau']} seed-mean KS")
        _close(sd, r["ks_seed_sd"], f"tau={r['tau']} seed s.d. of KS")
        _close(med, r["floor_median"], f"tau={r['tau']} reference median")
        _close(q95, r["floor_q95"], f"tau={r['tau']} reference 95th percentile")
        _close(mx, r["floor_max"], f"tau={r['tau']} reference maximum")
        _close(ks[0], r["ks"], f"tau={r['tau']} production-seed KS")
        n_above = int(np.sum(ks > q95))
        c = cur[i]
        K, gA, gB, gBm, gBsd, FA, FB = (c[k] for k in ("K", "gA", "gB", "gB_mean", "gB_sd", "FA", "FB"))
        tr = (K >= lo_tr) & (K <= hi_tr)
        peak = float(np.max(gA))
        gap, gap42 = np.abs(gA - gBm), np.abs(gA - gB)
        j = int(np.argmax(gap))
        l1 = _trapz(gap[tr], K[tr]) / _trapz(gA[tr], K[tr])
        l1_42 = _trapz(gap42[tr], K[tr]) / _trapz(gA[tr], K[tr])
        sd_over_peak = float(np.max(gBsd) / np.max(gBm))
        _close(sd_over_peak, r["band_rel_max"], f"tau={r['tau']} band height over peak", _CSV_RTOL)
        grid_ks = float(np.max(np.abs(FA - FB)))
        if grid_ks > r["ks"] + 1e-7:      # the grid is a subset of the exact supremum
            raise ValueError(f"tau={r['tau']}: CDF difference on the grid {grid_ks} exceeds the "
                             f"cached exact KS {r['ks']}")
        per_tau.append(dict(
            tau=r["tau"], h=r["h"], n_runs=n_runs,
            ks_prod=float(ks[0]), ks_mean=mean, ks_sd=sd, ks_se=sd / np.sqrt(n_runs),
            ks_min=float(ks.min()), ks_max=float(ks.max()),
            ks_pooled=r["ks_pooled"], M_pooled=r["M_pooled"],
            floor_median=med, floor_q95=q95, floor_max=mx,
            n_above_q95=n_above, mean_minus_q95=mean - q95,
            mass_A_outside_trained=r["mass_A_outside_train"],
            frac_MC_outside_trained=r["frac_MC_outside_train"]))
        derived_tau.append(dict(
            tau=r["tau"],
            max_gap_rel_peak=float(gap[j] / peak), max_gap_rel_peak_pct=float(100.0 * gap[j] / peak),
            max_gap_at_K=float(K[j]),
            l1_rel_trained=float(l1), l1_rel_trained_pct=float(100.0 * l1),
            max_gap_rel_peak_seed42=float(np.max(gap42) / peak),
            max_gap_rel_peak_seed42_pct=float(100.0 * np.max(gap42) / peak),
            l1_rel_trained_seed42=float(l1_42), l1_rel_trained_seed42_pct=float(100.0 * l1_42),
            sd_over_peak=sd_over_peak, band_halfwidth_pct_peak=float(200.0 * sd_over_peak),
            peak_density=peak, peak_K=float(K[int(np.argmax(gA))]),
            grid_ks_seed42=grid_ks,
            pooled_noise_median=med / np.sqrt(n_runs), pooled_noise_q95=q95 / np.sqrt(n_runs),
            pooled_ks_over_noise_median=float(r["ks_pooled"] / (med / np.sqrt(n_runs)))))

    # ---- panel (a): tau = 0.373, inside the original plot window (+1 grid point each side) ----
    ca = cur[TAU_REP_INDEX]
    xlim = window(ca["K"], ca["FA"])
    dK = float(ca["K"][1] - ca["K"][0])
    sel = (ca["K"] >= xlim[0] - dK) & (ca["K"] <= xlim[1] + dK)
    arrays = {
        "taus": np.array(taus),
        "ks_seeds": ks_seeds, "floor": floor,
        "ks_seed_mean": np.array([p["ks_mean"] for p in per_tau]),
        "ks_seed_sd": np.array([p["ks_sd"] for p in per_tau]),
        "ks_prod": np.array([p["ks_prod"] for p in per_tau]),
        "ks_pooled": np.array([p["ks_pooled"] for p in per_tau]),
        "floor_median": np.array([p["floor_median"] for p in per_tau]),
        "floor_q95": np.array([p["floor_q95"] for p in per_tau]),
        "floor_max": np.array([p["floor_max"] for p in per_tau]),
        "n_above_q95": np.array([p["n_above_q95"] for p in per_tau], dtype=np.int64),
        "bandwidth": np.array([p["h"] for p in per_tau]),
        "a_K": ca["K"][sel], "a_gA": ca["gA"][sel], "a_gB": ca["gB"][sel],
        "a_gB_sd": ca["gB_sd"][sel], "a_gB_mean": ca["gB_mean"][sel],
    }

    # ---- dt vs dt/2 (coupled, tau = 0.373) ----
    dtc = st["dt_check"]
    seeds_dt = [p["seed"] for p in dtc["per_seed"]]
    if seeds_dt != list(prov["seeds"]) or not dtc["coupled"] or dtc["tau"] != M.REP_TAU:
        raise ValueError("dt check is not the coupled 16-seed run at the representative maturity")
    ks_dt = np.array([p["ks_dt"] for p in dtc["per_seed"]])
    ks_dt2 = np.array([p["ks_dt2"] for p in dtc["per_seed"]])
    gap_dt = np.array([p["ks_dt_vs_dt2"] for p in dtc["per_seed"]])
    _close(ks_dt.mean(), dtc["ks_dt_mean"], "dt-check mean KS at dt")
    _close(ks_dt2.mean(), dtc["ks_dt2_mean"], "dt-check mean KS at dt/2")
    _close(gap_dt.max(), dtc["per_run_dt_vs_dt2_max"], "dt-check largest per-run gap")
    d = ks_dt2 - ks_dt
    _close(d.mean(), dtc["dks_mean"], "dt-check mean KS change")
    _close(d.std(ddof=1) / np.sqrt(d.size), dtc["dks_se"], "dt-check s.e. of the KS change")
    arrays.update(dtc_seed=np.array(seeds_dt, dtype=np.int64), dtc_ks_dt=ks_dt, dtc_ks_dt2=ks_dt2,
                  dtc_gap=gap_dt)
    dt_check = dict(tau=dtc["tau"], dt=dtc["dt"], dt2=dtc["dt2"], n_steps=dtc["n_steps"],
                    coupled=True, n_runs=len(seeds_dt),
                    ks_dt_mean=dtc["ks_dt_mean"], ks_dt2_mean=dtc["ks_dt2_mean"],
                    ks_change_mean=dtc["dks_mean"], ks_change_se=dtc["dks_se"],
                    pooled_ks_dt=dtc["pooled_ks_dt"], pooled_ks_dt2=dtc["pooled_ks_dt2"],
                    pooled_gap=dtc["pooled_dt_vs_dt2"], per_run_gap_max=dtc["per_run_dt_vs_dt2_max"],
                    M_pooled=dtc["M_pooled"])

    # ---- step ladder (tau = 0.123, seed 42, uncoupled) ----
    lad = st["ladder"]
    steps = [s["n"] for s in lad["steps"]]
    if tuple(steps) != LADDER_STEPS or lad["tau"] != taus[0]:
        raise ValueError(f"unexpected step ladder {steps} at tau={lad['tau']}")
    _close(lad["steps"][0]["ks"], rows[0]["ks"], "ladder entry at dt = 0.001 vs production KS")
    arrays.update(ladder_n=np.array(steps, dtype=np.int64),
                  ladder_dt=np.array([s["dt"] for s in lad["steps"]]),
                  ladder_ks=np.array([s["ks"] for s in lad["steps"]]),
                  ladder_sdB=np.array([s["sdB"] for s in lad["steps"]]))
    ladder = dict(tau=lad["tau"], seed=prov["production_seed"], coupled=False, n_steps=steps,
                  dt=[s["dt"] for s in lad["steps"]], ks=[s["ks"] for s in lad["steps"]],
                  refinement_factor=steps[-1] // steps[0], sdA=lad["sdA"],
                  sdB=[s["sdB"] for s in lad["steps"]])

    # ---- aggregates over the five maturities ----
    def pk(key):
        return [p[key] for p in per_tau]

    i_max = int(np.argmax(pk("ks_mean")))
    aggregate = dict(
        ks_prod_min=min(pk("ks_prod")), ks_prod_max=max(pk("ks_prod")),
        ks_mean_min=min(pk("ks_mean")), ks_mean_max=max(pk("ks_mean")), ks_mean_max_tau=taus[i_max],
        pooled_ks_min=min(pk("ks_pooled")), pooled_ks_max=max(pk("ks_pooled")),
        floor_median_min=min(pk("floor_median")), floor_median_max=max(pk("floor_median")),
        floor_q95_min=min(pk("floor_q95")), floor_q95_max=max(pk("floor_q95")),
        max_gap_rel_peak_pct_max=max(t["max_gap_rel_peak_pct"] for t in derived_tau),
        l1_rel_trained_pct_max=max(t["l1_rel_trained_pct"] for t in derived_tau))

    fig = M.figure(KEY)
    meta = {
        "key": KEY,
        "figure": dict(number=fig["number"], out_stem=fig["out_stem"],
                       width_in=M.size(KEY)[0], height_in=M.size(KEY)[1]),
        "sources": sources,
        "snapshot": dict(name=SNAP_NAME, producer_git_sha=prov["git_sha"]),
        "taus": taus, "tau_rep": M.REP_TAU, "tau_rep_index": TAU_REP_INDEX,
        "trained_range": list(M.TRAINED_RANGE),
        "provenance": dict(
            model=prov["model"], day=prov["day"], S0=prov["S0"], r=prov["r"],
            M=prov["M"], n_runs=n_runs, M_pooled=n_runs * prov["M"], seeds=prov["seeds"],
            production_seed=prov["production_seed"], dt=prov["dt"], n_steps=prov["n_steps"],
            antithetic=prov["antithetic"], scheme=prov["scheme"],
            bandwidth=pk("h"), bandwidth_rep=per_tau[TAU_REP_INDEX]["h"],
            K_grid=dict(prov["K_grid"], dK=dK), model_sha256=prov["model_sha256"]),
        "panel_a": dict(tau=M.REP_TAU, xlim=list(xlim), window_quantiles=list(WINDOW_QUANTILES),
                        window_pad=WINDOW_PAD, n_points=int(sel.sum()),
                        mass_outside_trained=per_tau[TAU_REP_INDEX]["mass_A_outside_trained"],
                        mass_outside_trained_pct=100.0 * per_tau[TAU_REP_INDEX]["mass_A_outside_trained"]),
        "per_tau": per_tau,
        "dt_check": dt_check,
        "ladder": ladder,
        "derived": dict(per_tau=derived_tau, aggregate=aggregate),
        "reference_iid": dict(M=prov["M"], **rows[0]["ks_iid"]),
        "definitions": _DEFINITIONS,
        "caveats": _CAVEATS,
    }
    return arrays, meta


def run(data_dir=None):
    """Build and write data/selfconsistency.{npz,json}; return the two paths."""
    arrays, meta = build()
    return D.save_data(KEY, arrays, meta, data_dir=data_dir)


def main():
    npz, js = run()
    _, meta = D.load_data(KEY)
    print(f"selfconsistency: wrote {npz}\n                 and   {js}")
    for p in meta["per_tau"]:
        print(f"  tau={p['tau']:.3f}  KS mean {p['ks_mean']:.5f}  pooled {p['ks_pooled']:.5f}  "
              f"reference {p['floor_median']:.5f}..{p['floor_q95']:.5f}  above q95 "
              f"{p['n_above_q95']}/{p['n_runs']}")


if __name__ == "__main__":
    main()
