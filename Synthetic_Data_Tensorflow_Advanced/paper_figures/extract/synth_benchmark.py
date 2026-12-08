"""Stage 1 for Appendix Figure A1 (``synth_benchmark``): the controlled synthetic benchmark.

Panels (all on the DAX 7-Aug-2001 strike ladder, quoted range [3600, 10000]):
    (a) noise-free quotes and (b) quotes with 0.3 vol pt of implied-vol noise, both at
        tau = 0.373: the exact density (independent PDE solve), the NN density (autodiff of the
        calibrated price surface) and the raw second difference of the quotes;
    (c) relative L1 density error against the noise level, pooled over 5 maturities x 2 seeds
        (read from the cached pub3/fig1_stats.json, which is cross-checked here).

What this module evaluates
    * Three forward evaluations of frozen, HPC-trained exp_k models (listed one by one in
      meta.inference.evaluations):
        1. s0.000_seed1 on K_dense = linspace(3600, 10000, 2000)         -> panel (a)
        2. s0.003_seed1 on K_dense                                      -> panel (b)
        3. s0.001_seed1 on the cached plot_K_dense                      -> REPRODUCTION GUARD
           against the cached plot_f_NN of pub3/fig1_data.npz (tolerance 5e-4 of the peak; this
           environment is expected to match to ~1e-7, and anything above 1e-5 stops the run).
      Nothing is trained, rebuilt for training or saved here, and nothing is written into the
      model directory: it is verified byte for byte against
      provenance/model_integrity_fig1_hpc.json BEFORE and AFTER the evaluations and both
      summaries are stored.
    * The raw second difference of the quote arrays (estimator A of density_validation/derivs.py);
      it reads the quotes only, never the NN.
    * Per-case metrics (A rel L1, B dense rel L1, negative counts) recomputed and checked
      against fig1_stats.json for tau = 0.373, seed 1, s = 0 and s = 0.003.

The model directory comes ONLY from the FIG1_RUNS environment variable (manifest.FIG1_RUNS).  The
copies in the main checkout are Dropbox online-only placeholders, so the directory must be a
restored copy of the HPC training outputs.  If it is missing, empty or altered the run fails
closed.  No machine-specific path is written into the output: meta.inference records the sha256
of the model files, not their location.

Run (from Synthetic_Data_Tensorflow_Advanced; takes a few seconds):
    FIG1_RUNS=<restored runs dir> PYTHONDONTWRITEBYTECODE=1 python -m paper_figures.extract.synth_benchmark

Output: paper_figures/data/synth_benchmark.npz and .json (see data_io.save_data).
"""
import hashlib
import json
import os
import sys

import numpy as np

_ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ADV not in sys.path:                  # running as a script: make `paper_figures` importable
    sys.path.insert(0, _ADV)

from paper_figures import data_io as D    # noqa: E402
from paper_figures import manifest as M   # noqa: E402
from paper_figures import prov as P       # noqa: E402

KEY = "synth_benchmark"
_trapz = getattr(np, "trapezoid", None) or np.trapz

# ------------------------------------------------------------------ constants ----
TAU = M.REP_TAU                           # 0.373: the representative maturity of panels (a), (b)
Q_LO, Q_HI = M.QUOTED_RANGE[TAU]          # quoted strike range: both methods are scored on it
N_DENSE = 2000                            # dense NN grid, as in density_validation/fig1_eval.py
R_RATE = M.R
LEVELS = (0.0, 0.001, 0.003, 0.010)       # implied-vol noise s (absolute); x100 = vol points
SEEDS = (1, 2)
N_CASES = len(M.TAUS) * len(SEEDS)        # maturities x seeds pooled per noise level
CASES = {"clean": (0.0, 1), "noisy": (0.003, 1)}   # name -> (level, seed): panels (a), (b)
GUARD = (0.001, 1)                        # (level, seed) of the reproduction guard
DENSITY_SCALE = 1e4                       # the plotted density is f x 1e4
YLIM_FRAC = (-0.3, 1.35)                  # panel (a)/(b) y-limits in units of the truth peak
GUARD_TOL_REL = 5e-4                      # binding tolerance, in units of the cached NN peak
GUARD_STOP_REL = 1e-5                     # beyond this the environment is not the cache's: stop
TOL_STATS_A = 1e-9                        # raw FD is pure numpy: recomputation is exact
TOL_STATS_B = 1e-6                        # NN metrics (same environment as the cache)
N_STATS_ASSERTIONS = 24                   # checks stored in fig1_stats.json (all must pass)

FIG1_DATA = os.path.join(M.ADV, "density_validation", "fig1_data")
STATS_JSON = os.path.join(M.PUB3, "fig1_stats.json")           # repository read (no copy in the package)
CACHE_NPZ = os.path.join(M.W0_CACHES, "fig1_data.npz")         # byte-identical copy of pub3/fig1_data.npz
TRUTH_NPZ = os.path.join(FIG1_DATA, "truth.npz")
BASELINE_JSON = os.path.join(M.PF, "provenance", "model_integrity_fig1_hpc.json")
MODEL_DIR_NAME = "fig1_noise_sweep"       # key of the model dir in the integrity baseline
MODEL_FILES = ("NN_phi_final.keras", "NN_eta_final.keras", "metadata.json", "quotes_source.npz")
CODE_FILES = ("derivs.py", "nn_synth.py", "fig1_eval.py")     # density_validation/ scoring code


# -------------------------------------------------------------------- helpers ----
class ModelsUnavailable(RuntimeError):
    """The frozen synthetic-benchmark models are absent, empty or altered."""


def run_name(level, seed):
    return f"s{level:.3f}_seed{seed}"


def quote_path(level, seed):
    return os.path.join(FIG1_DATA, f"quotes_s{level:.3f}_seed{seed}.npz")


def vol_pts(level):
    """Noise level in vol points (0.003 -> 0.3), free of binary-float noise."""
    return round(100.0 * level, 9)


def sha256_array(a):
    """sha256 of an array as C-contiguous float64 bytes (the hash stored in each quote file)."""
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def tree_sha256(listing, ignored=()):
    """One hash for a whole model directory: sha256 over sorted 'rel TAB size TAB sha256' lines.

    `listing` is prov.model_dir_listing() output (or the baseline's file list); `ignored` are
    the OS-cruft names that the integrity check does not count.
    """
    skip = set(ignored)
    lines = [f"{r['rel']}\t{r['size']}\t{r['sha256']}\n"
             for r in sorted(listing, key=lambda r: r["rel"]) if r["rel"] not in skip]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _rel(path):
    """Worktree-relative posix path (the output must not depend on where the checkout lives)."""
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def _src(path):
    return {"path": _rel(path), "sha256": D.sha256(path)}


def _load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _restore_hint(baseline):
    src = baseline.get("source", {})
    where = "; ".join(f"{k}: {src[k]}" for k in ("host", "path", "training_job") if k in src)
    return ("The synthetic-benchmark models must be restored from the HPC copy recorded in "
            "paper_figures/provenance/model_integrity_fig1_hpc.json"
            + (f" ({where})" if where else "")
            + ", checked file by file against that baseline, and FIG1_RUNS must point at the "
              "restored runs directory.  The main-checkout copies are Dropbox online-only "
              "placeholders (0 bytes) and cannot be used.")


# ------------------------------------------------------------- model integrity ----
def check_models(baseline=None):
    """Fail-closed integrity gate for the model directory M.FIG1_RUNS; returns a summary.

    Passes only if the directory exists, holds no empty / placeholder file, and
    prov.check_model_dirs(baseline_json=...) reports status "ok" for exactly that directory
    (same file set, sizes and sha256 as the HPC baseline, no new files).  The returned summary
    contains no path: {"status", "n_files", "tree_sha256", "ignored"}.
    """
    baseline = _load_json(BASELINE_JSON) if baseline is None else baseline
    rec = baseline["dirs"][MODEL_DIR_NAME]
    runs_dir = M.FIG1_RUNS
    hint = _restore_hint(baseline)
    env = "set" if os.environ.get("FIG1_RUNS") else "NOT set"
    if not os.path.isdir(runs_dir):
        raise ModelsUnavailable(f"model directory FIG1_RUNS ({env}) is missing: {runs_dir}\n{hint}")
    bad = [r["rel"] for r in rec["files"]
           if not os.path.isfile(os.path.join(runs_dir, r["rel"]))
           or os.path.getsize(os.path.join(runs_dir, r["rel"])) == 0]
    if bad:
        raise ModelsUnavailable(
            f"model directory FIG1_RUNS ({env}) = {runs_dir} has {len(bad)} of {len(rec['files'])} "
            f"files missing or empty (e.g. {', '.join(bad[:3])})\n{hint}")
    try:
        summary = P.check_model_dirs(baseline_json=BASELINE_JSON)
    except AssertionError as exc:
        raise ModelsUnavailable(f"model integrity check failed for FIG1_RUNS ({env}):\n{exc}\n"
                                f"{hint}") from exc
    entry = summary.get(MODEL_DIR_NAME)
    if entry is None or entry.get("status") != "ok":
        raise ModelsUnavailable(f"model directory {MODEL_DIR_NAME!r} was not verified (status "
                                f"{None if entry is None else entry.get('status')!r})\n{hint}")
    if os.path.realpath(entry["path"]) != os.path.realpath(runs_dir):
        raise ModelsUnavailable("the integrity check verified a different directory than "
                                "FIG1_RUNS; refusing to evaluate models from an unverified one")
    ignored = sorted(entry.get("ignored", []))
    tree = tree_sha256(P.model_dir_listing(runs_dir), ignored)
    want = tree_sha256(rec["files"])
    if tree != want:
        raise ModelsUnavailable("model directory tree hash differs from the baseline although "
                                f"every file matched: {tree[:16]}.. != {want[:16]}..")
    return {"status": "ok", "n_files": int(entry["n_files"]), "tree_sha256": tree,
            "ignored": ignored}


# ------------------------------------------------------------------- the data ----
def load_quotes(level, seed):
    """(arrays, meta) of a committed quote file; checks sha256(C_obs) against its own meta."""
    path = quote_path(level, seed)
    with np.load(path, allow_pickle=False) as z:
        q = {k: np.array(z[k]) for k in ("T", "K", "C_obs", "C_exact", "iv_exact", "iv_obs")}
        meta = json.loads(str(z["meta"]))
    got = sha256_array(q["C_obs"])
    if got != meta["sha_C_obs"]:
        raise AssertionError(f"{path}: sha256(C_obs) {got} != meta.sha_C_obs {meta['sha_C_obs']}")
    return q, meta


def maturity_slice(q, tau):
    """Strike-sorted (K, C_obs, C_exact) of one maturity of a quote file."""
    m = np.isclose(q["T"], tau)
    order = np.argsort(q["K"][m])
    return q["K"][m][order], q["C_obs"][m][order], q["C_exact"][m][order]


def raw_fd_density(DV, K, C, tau, r=R_RATE):
    """Estimator A: e^{r tau} x three-point non-uniform second difference of the QUOTES."""
    Ki, d2 = DV.second_diff_nonuniform(K, C)
    return Ki, DV.density_from_d2(d2, r, tau)


def score_fd(DV, Ki, f, K_fine, f_true_full, k_lo, k_hi):
    """fig1_eval.estimator_A_metrics: truth interpolated to the quote strikes, masked box."""
    mask = DV.in_domain_mask(Ki, k_lo, k_hi)
    f_true = np.interp(Ki, K_fine, f_true_full)
    return {"rel_L1": DV.rel_L1(f, f_true, Ki, mask),
            "neg_count": int(DV.neg_count(f, mask)[0]), "n_pts": int(mask.sum()),
            "neg_mass": DV.neg_mass(f, Ki, mask)}


def score_nn_dense(DV, K_dense, f_nn, K_fine, f_true_full):
    """fig1_eval.estimator_B_dense_metrics on the dense grid (already inside the quoted range)."""
    mask = np.ones_like(K_dense, dtype=bool)
    f_true = np.interp(K_dense, K_fine, f_true_full)
    return {"rel_L1": DV.rel_L1(f_nn, f_true, K_dense, mask),
            "neg_frac": DV.neg_point_frac(f_nn, mask), "neg_count": int(np.sum(f_nn < 0)),
            "neg_mass": DV.neg_mass(f_nn, K_dense, mask)}


def stats_case(stats, level, seed, tau):
    """The per-maturity record of fig1_stats.json for (level, seed, tau)."""
    per_mat = stats["per_level"][f"{level:.3f}"]["per_seed"][str(seed)]["per_maturity"]
    hits = [r for r in per_mat if abs(r["tau"] - tau) < 1e-9]
    if len(hits) != 1:
        raise AssertionError(f"fig1_stats.json: {len(hits)} records for tau={tau} "
                             f"(level {level}, seed {seed})")
    return hits[0]


def _close(a, b, tol):
    return abs(a - b) <= tol * max(abs(b), 1e-300)


def _check_against_stats(name, mine, theirs, tol, keys):
    """Compare recomputed metrics with fig1_stats.json; returns the record for the meta."""
    rec = {}
    for k in keys:
        a, b = mine[k], theirs[k]
        ok = (a == b) if isinstance(b, int) else _close(float(a), float(b), tol)
        rec[k] = {"recomputed": a, "fig1_stats": b, "ok": bool(ok)}
        if not ok:
            raise AssertionError(f"{name}: recomputed {k} = {a!r} but fig1_stats.json has {b!r} "
                                 f"(tolerance {tol:g})")
    return rec


def _pooled(values):
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "n": int(v.size)}


def pooled_from_cases(stats, level, getter):
    """median/min/max/n of `getter(case_record)` over the level's seeds x maturities."""
    per_seed = stats["per_level"][f"{level:.3f}"]["per_seed"]
    return _pooled([getter(rec) for seed in sorted(per_seed) for rec in per_seed[seed]["per_maturity"]])


_SERIES = {                               # panel (c) series: pooled key and per-case getter
    "fd": ("A_rel_L1", lambda r: r["A"]["rel_L1"]),
    "nn": ("B_dense_rel_L1", lambda r: r["B_dense"]["rel_L1"]),
    "rmse_exact": ("B_price_rmse_vs_exact", lambda r: r["B_price_rmse"]["vs_exact"]),
    "noise_rms": ("injected_price_noise_rms", lambda r: r["B_price_rmse"]["injected_noise"]),
}


def panel_c(stats):
    """Panel (c) arrays from the cached pooled statistics, cross-checked against their cases.

    Returns (arrays, nn_neg): `nn_neg` summarises where the NN density is negative at all.
    """
    if [float(x) for x in stats["levels"]] != list(LEVELS) or \
            [int(s) for s in stats["seeds"]] != list(SEEDS):
        raise AssertionError("fig1_stats.json levels / seeds differ from the A1 design")
    if stats.get("missing_runs"):
        raise AssertionError(f"fig1_stats.json has missing runs: {stats['missing_runs']}")
    asserts = stats["assertions"]
    if len(asserts) != N_STATS_ASSERTIONS or not all(a["passed"] for a in asserts):
        raise AssertionError("fig1_stats.json provenance assertions are not all passing")
    series = {k: [] for k in _SERIES}
    neg, npts, nn_frac, nn_depth, nn_mass, nn_taus = [], [], [], [], [], set()
    for level in LEVELS:
        lv = stats["per_level"][f"{level:.3f}"]
        for key, (pool_key, getter) in _SERIES.items():
            pooled = lv["pooled"][pool_key]
            again = pooled_from_cases(stats, level, getter)
            if pooled["n"] != N_CASES or again["n"] != N_CASES:
                raise AssertionError(f"level {level}: pooled {pool_key} is not over {N_CASES} cases")
            for stat in ("median", "min", "max"):
                if not _close(again[stat], pooled[stat], 1e-12):
                    raise AssertionError(f"level {level}: pooled {pool_key}.{stat} "
                                         f"{pooled[stat]!r} != recomputed {again[stat]!r}")
            series[key].append(pooled)
        recs = [r for s in sorted(lv["per_seed"]) for r in lv["per_seed"][s]["per_maturity"]]
        neg.append(sum(r["A"]["neg_count"] for r in recs))
        npts.append(sum(r["A"]["n_pts"] for r in recs))
        nn_frac.append(max(r["B_dense"]["neg_frac"] for r in recs))
        nn_depth.append(-min(r["B_dense"]["min_f_over_true_peak"] for r in recs))
        nn_mass.append(max(r["B_dense"]["neg_mass"] for r in recs))
        nn_taus |= {r["tau"] for r in recs if r["B_dense"]["neg_frac"] > 0}
    if len(set(npts)) != 1:
        raise AssertionError(f"FD point counts differ between noise levels: {npts}")

    def col(key, stat):
        return np.array([p[stat] for p in series[key]])

    arrays = {"c_noise_vol_pts": np.array([vol_pts(x) for x in LEVELS]),
              "c_fd_neg_count": np.array(neg, dtype=np.int64),
              "c_fd_n_points": np.array(npts, dtype=np.int64)}
    for key, name in (("fd", "fd"), ("nn", "nn"), ("rmse_exact", "nn_rmse_exact"),
                      ("noise_rms", "noise_rms")):
        for stat in ("median", "min", "max"):
            arrays[f"c_{name}_{stat}"] = col(key, stat)
    nn_neg = {"frac_max": float(max(nn_frac)), "depth_max": float(max(nn_depth)),
              "mass_max": float(max(nn_mass)), "taus": sorted(nn_taus)}
    return arrays, nn_neg


def guard_check(f_new, f_cached):
    """Compare a fresh evaluation with the cached one (both in density units).

    Returns the record stored in meta.inference.guard.  Raises AssertionError if the maximum
    absolute difference exceeds GUARD_TOL_REL of the cached peak (the binding tolerance) or, in
    this environment where the cache is expected to be reproduced to ~1e-7, GUARD_STOP_REL: a
    reproduction that is merely "within tolerance" is not accepted.
    """
    f_new, f_cached = np.asarray(f_new, dtype=float), np.asarray(f_cached, dtype=float)
    if f_new.shape != f_cached.shape:
        raise AssertionError(f"guard: shapes {f_new.shape} != {f_cached.shape}")
    peak_ref = float(np.max(np.abs(f_cached)))
    max_abs = float(np.max(np.abs(f_new - f_cached)))
    rel = max_abs / peak_ref
    rec = {"peak_ref": peak_ref, "max_abs_diff": max_abs, "max_rel_to_peak": rel,
           "bit_identical": bool(np.array_equal(f_new, f_cached)),
           "tol_rel": GUARD_TOL_REL, "stop_rel": GUARD_STOP_REL,
           "passed": bool(rel <= GUARD_TOL_REL), "within_stop_rel": bool(rel <= GUARD_STOP_REL)}
    if not rec["passed"]:
        raise AssertionError(f"GUARD FAILED: s0.001_seed1 differs from the cached plot_f_NN by "
                             f"{rel:.3g} of the peak (tolerance {GUARD_TOL_REL:g})")
    if not rec["within_stop_rel"]:
        raise AssertionError(f"GUARD STOP: s0.001_seed1 reproduces the cached plot_f_NN only to "
                             f"{rel:.3g} of the peak; this environment is expected to match to "
                             f"~1e-7 (stop above {GUARD_STOP_REL:g}).  Not accepted -- report it.")
    return rec


# ------------------------------------------------------------------ inference ----
def run_inference(plan):
    """Evaluate the frozen models.  plan: [(run, K)] -> ([density arrays], model info, versions).

    TensorFlow is imported here and nowhere else.  Each network is rebuilt and its saved
    weights loaded (density_validation/nn_synth.py); only forward evaluations are made.
    """
    sys.dont_write_bytecode = True        # density_validation/ is read-only for this package
    import tensorflow as tf               # noqa: E402
    from density_validation import nn_synth   # noqa: E402

    out, info = [], {}
    for run, K in plan:
        model = nn_synth.load_synth(os.path.join(M.FIG1_RUNS, run))
        out.append(np.asarray(model.density(TAU, K), dtype=float))
        info[run] = {"ansatz": str(model.metadata.get("ansatz")), "S0": float(model.S0),
                     "r": float(model.r), "K_min": float(model.K_min), "K_max": float(model.K_max),
                     "T_max": float(model.T_max)}
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "tensorflow": tf.__version__, "keras": getattr(tf.keras, "__version__", "unknown")}
    return out, info, versions


# ----------------------------------------------------------------- extraction ----
def extract(data_dir=None, verbose=True):
    """Run the whole stage; write data/synth_benchmark.{npz,json}; return (arrays, meta)."""
    sys.dont_write_bytecode = True        # density_validation/ is read-only for this package
    from density_validation import derivs as DV      # numpy only

    def log(*a):
        if verbose:
            print(*a, flush=True)

    # ---- 0. inputs: committed files must be real bytes (a placeholder hashes "correctly") ----
    levels_seeds = [(lv, s) for lv in LEVELS for s in SEEDS]
    code_paths = {f: os.path.join(M.ADV, "density_validation", f) for f in CODE_FILES}
    P.check_no_placeholders([TRUTH_NPZ, STATS_JSON, CACHE_NPZ, BASELINE_JSON]
                            + [quote_path(*ls) for ls in levels_seeds] + list(code_paths.values()))

    # ---- 1. model gate BEFORE any evaluation --------------------------------------------------
    baseline = _load_json(BASELINE_JSON)
    before = check_models(baseline)
    log(f"models verified before inference: {before['n_files']} files, "
        f"tree {before['tree_sha256'][:12]}..")

    # ---- 2. truth, quotes, cached statistics ---------------------------------------------------
    stats = _load_json(STATS_JSON)
    arr_c, nn_neg = panel_c(stats)
    with np.load(TRUTH_NPZ) as z:
        taus_truth = np.array(z["T"])
        j = int(np.argmin(np.abs(taus_truth - TAU)))
        if abs(taus_truth[j] - TAU) >= 1e-6:
            raise AssertionError(f"truth.npz has no maturity within 1e-6 of {TAU}: {taus_truth}")
        K_fine = np.array(z["K_fine"])
        f_true_full = np.array(z[f"f_T{j}"])
        K_grid, C_true_full = np.array(z["K_grid"]), np.array(z[f"C_fine_T{j}"])
        truth_diag = {"refine_relL1_max": float(np.max(z["refine_relL1"])),
                      "refine_dT_relL1_max": float(np.max(z["refine_dT_relL1"])),
                      "quote_price_dev_max_builder": float(z["quote_price_dev_max"])}
    sl = (K_fine >= Q_LO) & (K_fine <= Q_HI)
    K_truth, f_truth = K_fine[sl], f_true_full[sl]
    peak = float(f_truth.max())
    ylim = [DENSITY_SCALE * YLIM_FRAC[0] * peak, DENSITY_SCALE * YLIM_FRAC[1] * peak]
    K_dense = np.linspace(Q_LO, Q_HI, N_DENSE)
    f_true_dense = np.interp(K_dense, K_fine, f_true_full)

    fd, qmeta = {}, {}
    for name, (level, seed) in CASES.items():
        q, qm = load_quotes(level, seed)
        qmeta[name] = qm
        K, C_obs, C_ex = maturity_slice(q, TAU)
        if not (K[0] == Q_LO and K[-1] == Q_HI):
            raise AssertionError(f"{name}: quoted range {K[0]}..{K[-1]} != manifest {Q_LO}..{Q_HI}")
        if not np.isclose(qm["r"], R_RATE) or not np.isclose(qm["S0"], M.S0):
            raise AssertionError(f"{name}: quote file S0 / r differ from the manifest")
        Ki, f_fd = raw_fd_density(DV, K, C_obs, TAU, qm["r"])
        fd[name] = {"K": K, "C_obs": C_obs, "C_exact": C_ex, "Ki": Ki, "f": f_fd,
                    "score": score_fd(DV, Ki, f_fd, K_fine, f_true_full, qm["K_min"], qm["K_max"])}
    if not np.array_equal(fd["clean"]["K"], fd["noisy"]["K"]) or \
            not np.array_equal(fd["clean"]["C_exact"], fd["noisy"]["C_exact"]):
        raise AssertionError("the two cases do not share one strike ladder / exact prices")

    # Why raw FD is not exact even on exact quotes: the three-point stencil's own truncation
    # error.  Applying it to the PDE truth's own prices at the same strikes isolates that error
    # from the (tiny) mismatch between the quote files' "exact" prices and the corrected truth.
    C_true_q = np.interp(fd["clean"]["K"], K_grid, C_true_full)
    Ki_fl, f_floor = raw_fd_density(DV, fd["clean"]["K"], C_true_q, TAU, qmeta["clean"]["r"])
    floor = score_fd(DV, Ki_fl, f_floor, K_fine, f_true_full,
                     qmeta["clean"]["K_min"], qmeta["clean"]["K_max"])
    truth_consistency = {
        **truth_diag,
        "quote_exact_vs_truth_price_dev_max": float(np.max(np.abs(C_true_q - fd["clean"]["C_exact"]))),
        "fd_rel_L1_pct_on_quote_exact_prices": 100.0 * fd["clean"]["score"]["rel_L1"],
        "fd_rel_L1_pct_on_truth_prices": 100.0 * floor["rel_L1"]}

    with np.load(CACHE_NPZ) as z:
        K_guard, f_cached = np.array(z["plot_K_dense"]), np.array(z["plot_f_NN"])

    # ---- 3. the three forward evaluations -----------------------------------------------------
    plan = [(run_name(*CASES["clean"]), K_dense), (run_name(*CASES["noisy"]), K_dense),
            (run_name(*GUARD), K_guard)]
    (f_nn_clean, f_nn_noisy, f_guard), model_info, versions = run_inference(plan)
    log("forward evaluations done: " + ", ".join(run for run, _ in plan))

    # ---- 4. model gate AFTER the evaluations --------------------------------------------------
    after = check_models(baseline)
    if after != before:
        raise ModelsUnavailable(f"model directory summary changed during inference: "
                                f"{before} -> {after}")
    log("models verified after inference: identical")

    # ---- 5. reproduction guard -----------------------------------------------------------------
    guard = guard_check(f_guard, f_cached)       # raises beyond 5e-4 (tolerance) / 1e-5 (stop)
    guard.update({"run": run_name(*GUARD), "tau": TAU, "n_points": int(K_guard.size),
                  "grid_equals_K_dense": bool(np.array_equal(K_guard, K_dense)),
                  "cache": _rel(CACHE_NPZ), "cache_sha256": D.sha256(CACHE_NPZ)})
    log(f"guard: max |diff| = {guard['max_abs_diff']:.3g} = {guard['max_rel_to_peak']:.3g} of peak "
        f"(bit-identical: {guard['bit_identical']})")

    # ---- 6. per-case metrics, checked against fig1_stats.json ---------------------------------
    nn = {"clean": f_nn_clean, "noisy": f_nn_noisy}
    on_fd_all = DV.in_domain_mask(K_dense, fd["clean"]["Ki"].min(), fd["clean"]["Ki"].max())
    per_case, case_meta = {}, {}
    for name, (level, seed) in CASES.items():
        rec = stats_case(stats, level, seed, TAU)
        sa = fd[name]["score"]
        sb = score_nn_dense(DV, K_dense, nn[name], K_fine, f_true_full)
        if tuple(rec["quoted_range"]) != (Q_LO, Q_HI):
            raise AssertionError(f"{name}: fig1_stats quoted_range {rec['quoted_range']}")
        per_case[name] = {
            "run": run_name(level, seed), "level": level, "seed": seed,
            "fd": _check_against_stats(f"{name} raw FD", sa, rec["A"], TOL_STATS_A,
                                       ("rel_L1", "neg_count", "n_pts", "neg_mass")),
            "nn": _check_against_stats(f"{name} NN dense", sb, rec["B_dense"], TOL_STATS_B,
                                       ("rel_L1", "neg_frac", "neg_mass"))}
        y = DENSITY_SCALE * fd[name]["f"]
        up, down = int(np.sum(y > ylim[1])), int(np.sum(y < ylim[0]))
        on_fd = DV.in_domain_mask(K_dense, fd[name]["Ki"].min(), fd[name]["Ki"].max())
        pool = pooled_from_cases(stats, level, _SERIES["fd"][1])
        cases_fd = [r["A"]["rel_L1"] for s in stats["per_level"][f"{level:.3f}"]["per_seed"].values()
                    for r in s["per_maturity"]]
        case_meta[name] = {
            "noise_vol_pts": vol_pts(level), "seed": seed, "tau": TAU,
            "fd_rel_L1_pct": 100.0 * sa["rel_L1"], "nn_rel_L1_pct": 100.0 * sb["rel_L1"],
            "fd_neg_count": sa["neg_count"], "fd_n": sa["n_pts"],
            "nn_neg_count": sb["neg_count"], "nn_n": int(K_dense.size),
            "n_offscale": up + down, "n_offscale_up": up, "n_offscale_down": down,
            # 1 = smallest FD error of the 10 pooled cases at this level, 10 = largest
            "fd_rank_in_pool": 1 + sum(v < rec["A"]["rel_L1"] for v in cases_fd),
            "fd_pool_median_pct": 100.0 * pool["median"], "fd_pool_max_pct": 100.0 * pool["max"],
            "nn_price_rmse_exact": rec["B_price_rmse"]["vs_exact"],
            "injected_noise_rms": rec["B_price_rmse"]["injected_noise"],
            # the NN error restricted to the interval on which the raw FD exists (see "scoring")
            "nn_rel_L1_pct_on_fd_interval": 100.0 * DV.rel_L1(nn[name], f_true_dense, K_dense, on_fd)}

    # ---- 7. quote integrity: committed quote file == the run's quotes_source.npz --------------
    integrity_all = []
    for level, seed in levels_seeds:
        run = run_name(level, seed)
        qpath = quote_path(level, seed)
        spath = os.path.join(M.FIG1_RUNS, run, "quotes_source.npz")
        with np.load(spath, allow_pickle=False) as z:
            src_meta, src_sha = json.loads(str(z["meta"])), sha256_array(z["C_obs"])
        with np.load(qpath, allow_pickle=False) as z:
            file_meta, file_sha = json.loads(str(z["meta"])), sha256_array(z["C_obs"])
        rec = {"run": run, "quote_file_sha256": D.sha256(qpath),
               "run_quotes_source_sha256": D.sha256(spath), "sha_C_obs": file_sha,
               "meta_sha_C_obs": file_meta["sha_C_obs"], "run_meta_sha_C_obs": src_meta["sha_C_obs"]}
        rec["files_byte_identical"] = rec["quote_file_sha256"] == rec["run_quotes_source_sha256"]
        rec["C_obs_hash_ok"] = (file_sha == file_meta["sha_C_obs"] == src_sha == src_meta["sha_C_obs"])
        if not (rec["files_byte_identical"] and rec["C_obs_hash_ok"]):
            raise AssertionError(f"quote integrity failed for {run}: {rec}")
        integrity_all.append(rec)
    used = {name: next(r for r in integrity_all if r["run"] == run_name(*ls))
            for name, ls in {**CASES, "guard": GUARD}.items()}

    # ---- 8. model file hashes (not paths) -----------------------------------------------------
    models = {}
    for run in sorted({run for run, _ in plan}):
        info = model_info[run]
        if info["ansatz"] != "exp_k" or not np.isclose(info["r"], R_RATE) \
                or not np.isclose(info["S0"], M.S0):
            raise AssertionError(f"{run}: unexpected model metadata {info}")
        models[run] = {"sha256": {f: D.sha256(os.path.join(M.FIG1_RUNS, run, f))
                                  for f in MODEL_FILES}, "metadata": info}
    purpose = {run_name(*CASES["clean"]): "panel (a): NN density, noise-free quotes",
               run_name(*CASES["noisy"]): "panel (b): NN density, 0.3 vol pt noise",
               run_name(*GUARD): "reproduction guard against the cached plot_f_NN"}
    grid_dense = f"K_dense = linspace({Q_LO:g}, {Q_HI:g}, {N_DENSE})"
    evaluations = [{"index": i + 1, "run": run, "quantity": "density e^{rT} d2C_NN/dK2 (autodiff)",
                    "tau": TAU, "n_points": int(K.size),
                    "grid": grid_dense if i < 2 else "cached plot_K_dense (pub3/fig1_data.npz)",
                    "purpose": purpose[run]} for i, (run, K) in enumerate(plan)]

    # ---- 9. arrays and metadata ---------------------------------------------------------------
    arrays = {
        "K_dense": K_dense, "f_true_dense": f_true_dense,
        "f_nn_clean": f_nn_clean, "f_nn_noisy": f_nn_noisy,
        "K_truth": K_truth, "f_truth": f_truth,
        "K_fd": fd["clean"]["Ki"], "f_fd_clean": fd["clean"]["f"], "f_fd_noisy": fd["noisy"]["f"],
        "f_true_fd": np.interp(fd["clean"]["Ki"], K_fine, f_true_full),
        "K_quotes": fd["clean"]["K"], "C_obs_clean": fd["clean"]["C_obs"],
        "C_obs_noisy": fd["noisy"]["C_obs"], "C_exact": fd["clean"]["C_exact"],
        "guard_K": K_guard, "guard_f_new": f_guard, "guard_f_cached": f_cached,
        **arr_c,
    }
    nn_med = arr_c["c_nn_median"]
    caption = {
        "tau": TAU, "n_maturities": len(M.TAUS), "n_seeds": len(SEEDS), "n_cases": N_CASES,
        "n_quotes": int(fd["clean"]["K"].size), "n_interior": int(fd["clean"]["Ki"].size),
        "noise_vol_pts": [vol_pts(x) for x in LEVELS],
        "fd_median_pct": (100.0 * arr_c["c_fd_median"]).tolist(),
        "fd_min_pct": (100.0 * arr_c["c_fd_min"]).tolist(),
        "fd_max_pct": (100.0 * arr_c["c_fd_max"]).tolist(),
        "nn_median_pct": (100.0 * nn_med).tolist(),
        "nn_min_pct": (100.0 * arr_c["c_nn_min"]).tolist(),
        "nn_max_pct": (100.0 * arr_c["c_nn_max"]).tolist(),
        "nn_median_lo_pct": 100.0 * float(nn_med.min()),
        "nn_median_hi_pct": 100.0 * float(nn_med.max()),
        "fd_neg_count": arr_c["c_fd_neg_count"].tolist(),
        "fd_neg_total": int(arr_c["c_fd_n_points"][0]),
        "fd_neg_pct": (100.0 * arr_c["c_fd_neg_count"] / arr_c["c_fd_n_points"]).tolist(),
        "nn_price_rmse_exact_median": arr_c["c_nn_rmse_exact_median"].tolist(),
        "injected_noise_rms_median": arr_c["c_noise_rms_median"].tolist(),
        "nn_neg_frac_max_pct": 100.0 * nn_neg["frac_max"],
        "nn_neg_depth_max_pct": 100.0 * nn_neg["depth_max"],
        "nn_neg_mass_max": nn_neg["mass_max"], "nn_neg_taus": nn_neg["taus"],
        "fd_stencil_floor_pct": truth_consistency["fd_rel_L1_pct_on_truth_prices"],
        "quote_exact_vs_truth_price_dev": truth_consistency["quote_exact_vs_truth_price_dev_max"],
        "clean": case_meta["clean"], "noisy": case_meta["noisy"],
    }
    derived = {
        "density_scale": DENSITY_SCALE, "ylim_fraction": list(YLIM_FRAC), "ylim_scaled": ylim,
        "peak_density": peak, "quoted_range": [Q_LO, Q_HI], "n_dense": N_DENSE,
        "truth": {"tau_index": j, "tau": float(taus_truth[j]),
                  "tau_abs_diff": float(abs(taus_truth[j] - TAU)), "n_fine_slice": int(K_truth.size),
                  "mass_in_range": float(_trapz(f_truth, K_truth)),
                  "consistency": truth_consistency},
        "offscale": {n: {"up": case_meta[n]["n_offscale_up"], "down": case_meta[n]["n_offscale_down"],
                         "total": case_meta[n]["n_offscale"], "n_points": int(fd[n]["Ki"].size)}
                     for n in CASES},
        # The raw second difference exists at the interior quotes only (a three-point stencil
        # needs both neighbours), the NN density on the whole quoted range: both cover the quoted
        # range up to its two end strikes.  Restricting the NN to the FD interval changes its
        # error by < 0.1 percentage point (nn_rel_L1_pct_on_fd_interval in caption.clean/noisy).
        "scoring": {"fd_interval": [float(fd["clean"]["Ki"].min()), float(fd["clean"]["Ki"].max())],
                    "nn_interval": [Q_LO, Q_HI],
                    "truth_mass_outside_fd_interval_pct": 100.0 * (1.0 - float(
                        _trapz(f_true_dense[on_fd_all], K_dense[on_fd_all]) / _trapz(f_true_dense, K_dense)))},
        "per_case_vs_fig1_stats": per_case,
        "panel_c_source": "fig1_stats.json per_level.*.pooled: A_rel_L1 (FD), B_dense_rel_L1 (NN), "
                          "B_price_rmse_vs_exact, injected_price_noise_rms; FD negatives summed "
                          "over per_seed.per_maturity",
        "stats_assertions_passed": len(stats["assertions"]),
    }
    sources = {"fig1_stats": _src(STATS_JSON), "fig1_cache": _src(CACHE_NPZ),
               "truth": _src(TRUTH_NPZ), "model_baseline": _src(BASELINE_JSON)}
    for level, seed in levels_seeds:
        sources[f"quotes_{run_name(level, seed)}"] = _src(quote_path(level, seed))
    for fname, path in code_paths.items():
        sources[fname] = _src(path)
    inference = {
        "runs_dir_env": "FIG1_RUNS", "baseline": _rel(BASELINE_JSON),
        "baseline_tree_sha256": tree_sha256(baseline["dirs"][MODEL_DIR_NAME]["files"]),
        "before": before, "after": after, "unchanged": before == after,
        "models": models, "evaluations": evaluations, "n_evaluations": len(evaluations),
        "guard": guard, "software": versions,
    }
    fig = M.figure(KEY)
    meta = {"key": KEY, "figure": fig["number"], "out_stem": fig["out_stem"],
            "caption": caption, "derived": derived, "inference": inference,
            "quote_integrity": {"used": used, "all_runs": integrity_all}, "sources": sources}
    D.save_data(KEY, arrays, meta, data_dir=data_dir)
    return arrays, meta


def main():
    import time
    t0 = time.time()
    try:
        _, meta = extract()
    except ModelsUnavailable as exc:                  # fail closed: say why, write nothing
        print(f"REFUSED, nothing written: {exc}", file=sys.stderr)
        sys.exit(2)
    c, d, g = meta["caption"], meta["derived"], meta["inference"]["guard"]
    print(f"wrote paper_figures/data/{KEY}.npz + .json in {time.time() - t0:.1f} s")
    print("FD median error %    :", [round(x, 2) for x in c["fd_median_pct"]])
    print("NN median error %    :", [round(x, 2) for x in c["nn_median_pct"]])
    print("FD negatives         :", c["fd_neg_count"], "of", c["fd_neg_total"])
    print("off-scale FD points  :", {k: v["total"] for k, v in d["offscale"].items()})
    print(f"guard max rel diff   : {g['max_rel_to_peak']:.3g} (bit-identical {g['bit_identical']})")


if __name__ == "__main__":
    main()
