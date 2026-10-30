"""Stage 1 for Main Figure 1 (key ``dax_rawfd``): DAX, 7 August 2001, raw second differences of the
call quotes against the NN density.

What this module does
---------------------
* reads the pinned pub3 caches: ``fig2_data.npz`` from its byte-identical copy in provenance/w0_caches/
  (manifest.W0_CACHES), ``fig2_stats.json`` from the repository (manifest.PUB3);
* recomputes every count and ratio a caption may quote (second differences of the quotes, rounding
  bounds for both quote-precision levels, spike ratios, NN price RMSE, NN negativity in three
  separate regions, the one-index-point sensitivity) and asserts each against the cache;
* evaluates the frozen network ``nbexpk7`` once -- a forward pass at tau = 0.373 on K = 3600..10000
  (step 5), because the cache holds no dense price curve -- and checks that the price at the 62
  quote strikes reproduces the cached ``C_nn_at_quotes_2``;
* writes ``data/dax_rawfd.npz`` + ``data/dax_rawfd.json`` (arrays for the render stage, every number
  the caption may quote, a ``sources`` block with sha256 hashes and a ``derived`` block).

TensorFlow is imported lazily inside :func:`run_inference`; the rest is plain numpy so that
:func:`analyse` can be unit-tested.  Nothing here trains, compiles or saves a model: the frozen
weights are read, evaluated and left untouched (``prov.check_model_dirs`` brackets the evaluation).

Two ways to run it (from Synthetic_Data_Tensorflow_Advanced):

* ``python -m paper_figures.extract.dax_rawfd``              full run: evaluates the frozen network
  (needs TensorFlow and the model directory; this is what ``build_all --extract`` calls);
* ``python -m paper_figures.extract.dax_rawfd --cache-only`` no TensorFlow, no model evaluation: every
  number is re-derived from the pinned caches, and the arrays + record of the earlier evaluation are
  kept from data/dax_rawfd.* after being re-checked (:func:`reuse_inference`).  The result is what a
  full run writes from the same inputs.
"""
import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
import warnings

import numpy as np

_ADV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ADV not in sys.path:                     # also allow ``python extract/dax_rawfd.py``
    sys.path.insert(0, _ADV)

from paper_figures import data_io, manifest as M, prov      # noqa: E402

KEY = "dax_rawfd"
CSV_NAME = "dataTrain_7_August_2001.csv"     # forward_test.DAYS["7aug"]["csv"] (asserted at run time)
MODEL_NAME = "nbexpk7"

FIG2_DATA = os.path.join(M.W0_CACHES, "fig2_data.npz")      # byte-identical copy of pub3/fig2_data.npz
FIG2_STATS = os.path.join(M.PUB3, "fig2_stats.json")        # repository read (no copy in the package)
DERIVS_PY = os.path.join(M.ADV, "density_validation", "derivs.py")
FIG2_SCRIPT = os.path.join(M.ADV, "density_validation", "fig2_dax.py")
D2SURFACE_PY = os.path.join(M.FT, "d2surface.py")
FORWARD_TEST_PY = os.path.join(M.FT, "forward_test.py")

# The two quote-precision levels: EPS_ROUND is half the 0.001 quotation step (the figure's
# reference level), EPS_ROUND_CONSERVATIVE the full step.
LEVELS = (("round", M.EPS_ROUND), ("conservative", M.EPS_ROUND_CONSERVATIVE))

TAU = M.REP_TAU                              # the plotted maturity
CURVE_K = (3600.0, 10000.0, 5.0)             # NN price curve: first strike, last strike, step
F_WINDOW = (3400.0, 10200.0)                 # NN density window shown in panel (b)
RTOL_RECOMPUTE = 1e-10                       # recomputed second differences vs the cache
RTOL_INFERENCE = 1e-6                        # C_NN at the quote strikes vs the cache
ATOL_CURVE = 1e-8                            # index points: curve vs 62-point evaluation (float32)
FD_STEP = 50.0                               # step of the curve-vs-density cross-check (A2's optimum)
TOL_FD_MEAN, TOL_FD_MAX = 1e-3, 1e-2         # ... mean / max |difference| as a fraction of the NN peak
RTOL_STATS = 1e-9                            # recomputed ratios / RMSE vs fig2_stats.json
DELTA_INDEX_POINTS = 1.0                     # size of the single-quote error in the sensitivity
# inputs of the model evaluation: a kept evaluation (--cache-only) is valid only while these are unchanged
INFERENCE_SOURCES = ("model_phi", "model_metadata", "quotes_csv", "d2surface", "forward_test")


# ------------------------------------------------------------------ small helpers ----
def _rel(path):
    """`path` relative to the worktree root (W0), with forward slashes."""
    return os.path.relpath(path, M.W0).replace(os.sep, "/")


def _source(path, role):
    return {"path": _rel(path), "sha256": data_io.sha256(path), "role": role}


def _load_derivs():
    """derivs.py (numpy only) loaded by file path: no sys.path edit, no package import."""
    spec = importlib.util.spec_from_file_location("pf_derivs", DERIVS_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_cache():
    """(arrays, stats) of the pinned pub3 caches: ``fig2_data.npz`` as a dict, fig2_stats.json."""
    with np.load(FIG2_DATA, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    with open(FIG2_STATS, "r", encoding="utf-8") as fh:
        stats = json.load(fh)
    return arrays, stats


def longest_true_run(mask):
    """(length, first index, last index) of the longest run of True in a 1-D boolean array."""
    best = (0, -1, -1)
    start = None
    for j, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = j
        elif not v and start is not None:
            if j - start > best[0]:
                best = (j - start, start, j - 1)
            start = None
    return best


def _assert_close(got, want, rtol, what):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    if got.shape != want.shape or not np.allclose(got, want, rtol=rtol, atol=0.0):
        worst = (np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-300))
                 if got.shape == want.shape else float("nan"))
        raise AssertionError(f"{what}: recomputed value differs from the cache "
                             f"(max relative difference {worst:.3e}, rtol {rtol:g})")


def _assert_equal(got, want, what):
    if got != want:
        raise AssertionError(f"{what}: recomputed {got!r} != cached {want!r}")


def _region_neg(f, mask):
    """{n_neg, n_pts, frac, pct, min_f} of the unclipped density f over the grid points in `mask`."""
    x = f[mask]
    n_neg = int(np.sum(x < 0))
    return {"n_neg": n_neg, "n_pts": int(x.size), "frac": float(n_neg / x.size),
            "pct": float(100.0 * n_neg / x.size), "min_f": float(x.min())}


# --------------------------------------------------------------- recomputation ----
def sensitivity(Kq, Ki, tau, f_grid, K_grid, DV):
    """One-index-point sensitivity of the raw second difference at the strike nearest the forward.

    Perturbing the single quote at the interior strike K_j by `DELTA_INDEX_POINTS` moves the
    three-point second difference there by 2 * delta / (h1 * h2) (h1, h2: the two strike gaps),
    i.e. by ``shift = e^{r tau} * 2 * delta / (h1 * h2)`` in density units.  `peak` is the maximum
    of the NN density over the quoted strike range, `ratio = shift / peak`.  This is a
    sensitivity, not a measured noise level.
    """
    fwd = M.S0 * np.exp(M.R * tau)
    j = int(np.argmin(np.abs(Ki - fwd)))              # interior index <-> quotes j, j+1, j+2
    h1 = float(Kq[j + 1] - Kq[j])
    h2 = float(Kq[j + 2] - Kq[j + 1])
    assert Ki[j] == Kq[j + 1]
    shift = float(np.exp(M.R * tau) * 2.0 * DELTA_INDEX_POINTS / (h1 * h2))
    lo, hi = M.QUOTED_RANGE[M.tau_key(tau)]
    peak = float(f_grid[(K_grid >= lo) & (K_grid <= hi)].max())
    out = {"tau": float(tau), "forward": float(fwd), "K_atm": float(Ki[j]), "h1": h1, "h2": h2,
           "shift": shift, "peak": peak, "ratio": float(shift / peak)}
    for name, eps in LEVELS:
        b = float(DV.rounding_bound(Kq, eps)[j] * np.exp(M.R * tau))
        out[f"bound_{name}"] = b
        out[f"bound_{name}_over_peak"] = float(b / peak)
    return out


def analyse(cache, stats, DV):
    """Recompute everything from the cached arrays and assert it against ``fig2_stats.json``.

    Pure numpy.  Returns ``{"per_tau": [...], "pooled": {...}, "ranges": {...}, "rep": {...},
    "sensitivity": {...}, "i_rep": int, "rmse_rep_is_lowest": bool, "rep_is_widest_quoted_range": bool}``;
    raises AssertionError on any disagreement with the cache (second differences rtol 1e-10, counts
    exact, ratios / RMSE rtol 1e-9).
    """
    K_grid = np.asarray(cache["K_grid"], dtype=float)
    taus = [float(t) for t in cache["taus"]]
    _assert_equal(tuple(taus), tuple(M.TAUS), "maturities")
    i_rep = taus.index(TAU)
    lo_t, hi_t = M.TRAINED_RANGE
    trained = (K_grid >= lo_t) & (K_grid <= hi_t)
    extrap = ~trained
    per_tau, sens = [], []
    for i, tau in enumerate(taus):
        cs = stats["per_maturity"][i]
        _assert_close(tau, cs["tau"], 1e-12, "tau")
        Kq, Cq = cache[f"Kq_{i}"], cache[f"Cq_{i}"]
        Cnn_q = cache[f"C_nn_at_quotes_{i}"]
        f_nn = cache[f"fB_grid_{i}"]

        # raw second differences of the quotes, e^{r tau} D^2 C  (derivs.py, as in fig2_dax.py)
        Ki, d2 = DV.second_diff_nonuniform(Kq, Cq)
        fA = DV.density_from_d2(d2, M.R, tau)
        _assert_close(Ki, cache[f"Kq_int_{i}"], 0.0, f"tau={tau}: interior strikes")
        _assert_close(fA, cache[f"fA_{i}"], RTOL_RECOMPUTE, f"tau={tau}: raw second differences")
        rec = {"tau": tau, "n_quotes": int(Kq.size), "n_interior": int(fA.size),
               "n_neg_raw": int(np.sum(fA < 0)), "n_exact_zero": int(np.sum(fA == 0.0)),
               "max_fA": float(fA.max()), "K_max_fA": float(Ki[int(np.argmax(fA))])}
        _assert_equal(rec["n_quotes"], cs["n_quotes"], f"tau={tau}: n_quotes")
        _assert_equal(rec["n_interior"], cs["n_interior"], f"tau={tau}: n_interior")
        _assert_equal(rec["n_neg_raw"], cs["raw_fd_n_neg_raw"], f"tau={tau}: negative raw values")
        _assert_equal(hash_prices(Cq), cs["quote_price_hash"], f"tau={tau}: quote price hash")

        # rounding bounds e^{r tau} * 4 eps / (h1 h2) for both precision levels
        for name, eps in LEVELS:
            bound = DV.rounding_bound(Kq, eps) * np.exp(M.R * tau)
            if name == "round":
                _assert_close(bound, cache[f"bound_{i}"], RTOL_RECOMPUTE, f"tau={tau}: bound")
            within = np.abs(fA) <= bound
            rec[name] = {"eps": float(eps),
                         "n_within": int(within.sum()),
                         "n_neg_beyond": int(np.sum(fA < -bound)),
                         "n_pos_beyond": int(np.sum(fA > bound))}
            assert rec[name]["n_within"] + rec[name]["n_neg_beyond"] + rec[name]["n_pos_beyond"] \
                == rec["n_interior"]
            if name == "round":
                n_run, j0, j1 = longest_true_run(within)
                # how straight the quotes of the run really are: the largest distance of any of them from
                # the least-squares line through them (collinear to within rounding, not exactly: none of
                # the second differences in the run is zero)
                kk, cc = Kq[j0:j1 + 3], Cq[j0:j1 + 3]
                line = np.polyval(np.polyfit(kk, cc, 1), kk)
                rec["longest_run_within"] = {
                    "n_interior": int(n_run),
                    "K_first": float(Ki[j0]), "K_last": float(Ki[j1]),
                    # the quotes entering these stencils: Kq[j0] .. Kq[j1 + 2]
                    "n_quotes_collinear": int(n_run + 2),
                    "K_quote_lo": float(Kq[j0]), "K_quote_hi": float(Kq[j1 + 2]),
                    "span": float(Kq[j1 + 2] - Kq[j0]),
                    "max_dev_from_line": float(np.abs(cc - line).max()),
                    "n_exact_zero": int(np.sum(fA[j0:j1 + 1] == 0.0))}
                _assert_equal(rec[name]["n_within"], cs["raw_fd_n_indistinct_from_zero"],
                              f"tau={tau}: values within quote precision")
                _assert_equal(rec[name]["n_neg_beyond"], cs["raw_fd_n_neg_beyond_rounding"],
                              f"tau={tau}: negative values beyond the bound")
                _assert_equal(rec[name]["n_pos_beyond"], cs["raw_fd_n_pos_beyond_rounding"],
                              f"tau={tau}: positive values beyond the bound")
                _assert_equal(int(n_run), cs["max_run_zero"], f"tau={tau}: longest zero run")

        # spike ratio: max raw value / max NN density, both inside the trained strike range
        in_train_q = (Ki >= lo_t) & (Ki <= hi_t)
        max_f_trained = float(f_nn[trained].max())
        rec["max_f_nn_trained"] = max_f_trained
        rec["K_max_f_nn"] = float(K_grid[trained][int(np.argmax(f_nn[trained]))])
        rec["spike_ratio"] = float(fA[in_train_q].max() / max_f_trained)
        _assert_close(rec["spike_ratio"], cs["spike_ratio"], RTOL_STATS, f"tau={tau}: spike ratio")

        # NN price versus the quotes (index points)
        rec["nn_price_rmse"] = float(np.sqrt(np.mean((Cnn_q - Cq) ** 2)))
        _assert_close(rec["nn_price_rmse"], cs["nn_price_rmse"], RTOL_STATS, f"tau={tau}: RMSE")

        # NN negativity, counted separately: quoted strike range / trained box / extrapolated
        q_lo, q_hi = M.QUOTED_RANGE[M.tau_key(tau)]
        # the manifest's quoted strike range is the range of the quotes in the cache; its width is what
        # the caption's "widest quoted strike range" compares
        _assert_equal((float(Kq.min()), float(Kq.max())), (float(q_lo), float(q_hi)),
                      f"tau={tau}: quoted strike range")
        rec["quoted_width"] = float(q_hi - q_lo)
        rec["nn_neg"] = {
            "quoted": dict(_region_neg(f_nn, (K_grid >= q_lo) & (K_grid <= q_hi)),
                           K_lo=q_lo, K_hi=q_hi),
            "trained": dict(_region_neg(f_nn, trained), K_lo=lo_t, K_hi=hi_t),
            "extrapolated": _region_neg(f_nn, extrap)}
        for region, key in (("trained", "nn_neg_in_domain"), ("extrapolated", "nn_neg_extrapolated")):
            _assert_equal(rec["nn_neg"][region]["n_neg"], cs[key]["n_neg"],
                          f"tau={tau}: NN negative points, {region}")
            _assert_equal(rec["nn_neg"][region]["n_pts"], cs[key]["n_pts"],
                          f"tau={tau}: NN grid points, {region}")
        per_tau.append(rec)
        sens.append(sensitivity(Kq, Ki, tau, f_nn, K_grid, DV))

    # ---- pooled counts over the five maturities (all of them, not only the plotted one) ----
    pooled = {"n_interior": sum(r["n_interior"] for r in per_tau),
              "n_neg_raw": sum(r["n_neg_raw"] for r in per_tau),
              "n_exact_zero": sum(r["n_exact_zero"] for r in per_tau)}
    for name, eps in LEVELS:
        pooled[name] = {"eps": float(eps)}
        for k in ("n_within", "n_neg_beyond", "n_pos_beyond"):
            pooled[name][k] = sum(r[name][k] for r in per_tau)
    for region in ("quoted", "trained", "extrapolated"):
        pooled[f"nn_neg_{region}"] = sum(r["nn_neg"][region]["n_neg"] for r in per_tau)
        pooled[f"nn_pts_{region}"] = sum(r["nn_neg"][region]["n_pts"] for r in per_tau)
    cp = stats["pooled"]
    _assert_equal(pooled["n_interior"], cp["raw_fd_n_interior"], "pooled interior count")
    _assert_equal(pooled["n_neg_raw"], cp["raw_fd_n_neg"], "pooled raw negatives")
    _assert_equal(pooled["round"]["n_neg_beyond"], cp["raw_fd_n_neg_beyond_rounding"],
                  "pooled negatives beyond the bound")
    _assert_equal(pooled["round"]["n_within"], cp["raw_fd_n_indistinct_from_zero"],
                  "pooled values within precision")
    _assert_equal(pooled["round"]["n_pos_beyond"], cp["raw_fd_n_pos_beyond_rounding"],
                  "pooled positives beyond the bound")

    spike = [r["spike_ratio"] for r in per_tau]
    rmse = [r["nn_price_rmse"] for r in per_tau]
    fr_ex = [r["nn_neg"]["extrapolated"]["frac"] for r in per_tau]
    ranges = {"spike_ratio_min": min(spike), "spike_ratio_max": max(spike),
              "nn_price_rmse_min": min(rmse), "nn_price_rmse_max": max(rmse),
              "nn_neg_extrap_frac_min": min(fr_ex), "nn_neg_extrap_frac_max": max(fr_ex),
              "nn_neg_extrap_pct_min": 100.0 * min(fr_ex), "nn_neg_extrap_pct_max": 100.0 * max(fr_ex),
              "nn_min_f_extrap_min": min(r["nn_neg"]["extrapolated"]["min_f"] for r in per_tau),
              "nn_min_f_extrap_max": max(r["nn_neg"]["extrapolated"]["min_f"] for r in per_tau)}
    # why this maturity is the one plotted: the lowest price misfit and the widest quoted strike range
    others = [k for k in range(len(per_tau)) if k != i_rep]
    rmse_rep_is_lowest = all(per_tau[i_rep]["nn_price_rmse"] < per_tau[k]["nn_price_rmse"] for k in others)
    rep_is_widest = all(per_tau[i_rep]["quoted_width"] > per_tau[k]["quoted_width"] for k in others)
    return {"i_rep": i_rep, "per_tau": per_tau, "pooled": pooled, "ranges": ranges,
            "rep": per_tau[i_rep], "sensitivity": {"rep": sens[i_rep], "per_tau": sens},
            "rmse_rep_is_lowest": bool(rmse_rep_is_lowest), "rep_is_widest_quoted_range": bool(rep_is_widest)}


def hash_prices(C):
    """Short sha256 of the price array's float64 bytes (the same fingerprint as fig2_dax.py)."""
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(C, dtype=float).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------ model integrity ----
def _brief(summary):
    """prov.check_model_dirs() summary with paths relative to W0 and the long messages dropped."""
    out = {}
    for name, rec in summary.items():
        row = {"status": rec["status"]}
        if rec.get("path"):
            row["path"] = _rel(rec["path"])
        if "n_files" in rec:
            row["n_files"] = int(rec["n_files"])
        out[name] = row
    return out


def model_integrity():
    """prov.check_model_dirs(); the DAX model nbexpk7 must verify as 'ok'.

    The other directory in the baseline (the synthetic noise-sweep models used by Appendix A1) is
    not an input of this figure; its status is recorded but does not gate anything here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = prov.check_model_dirs()
    status = summary.get(MODEL_NAME, {}).get("status")
    if status != "ok":
        raise AssertionError(f"frozen model {MODEL_NAME!r} did not verify against the baseline "
                             f"(status {status!r}): {summary.get(MODEL_NAME)}")
    return _brief(summary)


# ------------------------------------------------------------------- inference ----
def _same_numbers(got, want, where="record"):
    """Recursive comparison of an inference record against a recomputation (floats to 1e-9 relative)."""
    if isinstance(want, dict):
        _assert_equal(sorted(got), sorted(want), f"{where}: keys")
        for k in want:
            _same_numbers(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, float):
        if not math.isclose(got, want, rel_tol=1e-9, abs_tol=0.0):
            raise AssertionError(f"{where}: kept value {got!r} != recomputed {want!r}")
    else:
        _assert_equal(got, want, where)


def check_inference_arrays(cache, i_rep, K_curve, C_curve, C_q):
    """TensorFlow-free checks of the inferred price arrays; returns the numbers of the inference record.

    * C_NN at the quote strikes reproduces the cached ``C_nn_at_quotes_<i>`` to RTOL_INFERENCE (relative);
    * the dense curve and the quote-strike evaluation are the same function, so they agree at the quote
      strikes: bitwise for every price above 0.01; a different batch size moves the float32 rounding of
      the deepest out-of-the-money prices (C ~ 1e-4) by ~1e-9 index points, hence the absolute floor
      ATOL_CURVE (this secondary check is not the 1e-6 requirement);
    * panel (a) and panel (b) are one surface: the central second difference of the plotted price curve
      with step FD_STEP (50, the optimum of the Appendix A2 sweep; at the 5-point grid step float32
      round-off dominates) reproduces the plotted autodiff density, mean and max |difference| as
      fractions of the NN peak within TOL_FD_MEAN / TOL_FD_MAX.

    Pure numpy, so the same function judges a fresh evaluation and the arrays kept from an earlier one.
    """
    tau = float(M.TAUS[i_rep])
    Kq = cache[f"Kq_{i_rep}"]
    want = cache[f"C_nn_at_quotes_{i_rep}"]
    max_rel = float((np.abs(C_q - want) / np.abs(want)).max())
    if not max_rel <= RTOL_INFERENCE:
        raise AssertionError(f"C_NN at the quote strikes differs from the cache: max relative "
                             f"difference {max_rel:.3e} > {RTOL_INFERENCE:g}")

    k_lo, k_hi, k_step = CURVE_K
    n = int(round((k_hi - k_lo) / k_step)) + 1
    _assert_equal(bool(np.array_equal(K_curve, k_lo + k_step * np.arange(n))), True, "price-curve strikes")
    _assert_equal(int(C_curve.size), n, "price-curve length")
    on_grid = np.isin(Kq, K_curve)                     # quote strikes that sit on the 5-point grid
    idx = np.searchsorted(K_curve, Kq[on_grid])
    d_grid = np.abs(C_curve[idx] - C_q[on_grid])
    abs_grid = float(d_grid.max())
    rel_grid = float(np.max(d_grid / np.abs(C_q[on_grid])))
    if not np.allclose(C_curve[idx], C_q[on_grid], rtol=RTOL_INFERENCE, atol=ATOL_CURVE):
        raise AssertionError(f"curve vs quote-strike evaluation differ: max abs {abs_grid:.3e}, "
                             f"max rel {rel_grid:.3e}")

    n_fd = int(round(FD_STEP / k_step))                 # curve steps per finite-difference step
    fd = (np.exp(M.R * tau) * (C_curve[2 * n_fd:] - 2.0 * C_curve[n_fd:-n_fd] + C_curve[:-2 * n_fd])
          / FD_STEP ** 2)
    K_mid = K_curve[n_fd:-n_fd]
    K_grid, f_grid = cache["K_grid"], cache[f"fB_grid_{i_rep}"]
    j = np.searchsorted(K_grid, K_mid)
    _assert_equal(bool(np.array_equal(K_grid[j], K_mid)), True, "curve strikes on the density grid")
    peak = float(f_grid[(K_grid >= M.TRAINED_RANGE[0]) & (K_grid <= M.TRAINED_RANGE[1])].max())
    dfd = np.abs(fd - f_grid[j]) / peak
    fd_mean, fd_max = float(dfd.mean()), float(dfd.max())
    if not (fd_mean <= TOL_FD_MEAN and fd_max <= TOL_FD_MAX):
        raise AssertionError(f"second difference of the NN price curve (step {FD_STEP:g}) differs from "
                             f"the autodiff density: mean {fd_mean:.2e}, max {fd_max:.2e} of the peak")
    return {"K_first": k_lo, "K_last": k_hi, "K_step": k_step, "n_points": int(n),
            "n_quotes_checked": int(Kq.size),
            "max_rel_diff_at_quotes": max_rel, "tolerance_rel": RTOL_INFERENCE,
            "max_rel_diff_curve_vs_quotes": rel_grid, "max_abs_diff_curve_vs_quotes": abs_grid,
            "tolerance_abs_curve_vs_quotes": ATOL_CURVE,
            "n_quote_strikes_on_curve_grid": int(on_grid.sum()),
            "curve_vs_density": {
                "what": "e^{r tau} * central second difference of the NN price curve, step h, "
                        "against the autodiff density, |difference| as a fraction of the NN peak",
                "h": FD_STEP, "n_points": int(dfd.size), "mean": fd_mean, "max": fd_max,
                "tolerance_mean": TOL_FD_MEAN, "tolerance_max": TOL_FD_MAX}}


def source_files():
    """{name: (path, role)} of every file recorded in the ``sources`` block."""
    model = os.path.join(M.FWD_MODELS, MODEL_NAME)
    return {
        "fig2_data": (FIG2_DATA, "pinned cache: quotes, raw second differences, bounds, "
                                 "NN price at the quotes, NN density on the K grid"),
        "fig2_stats": (FIG2_STATS, "pinned cache: statistics asserted against"),
        "fig2_script": (FIG2_SCRIPT, "script that generated the pinned fig2 cache (reference)"),
        "derivs": (DERIVS_PY, "second differences and rounding bound used for the recomputation"),
        "d2surface": (D2SURFACE_PY, "forward evaluation of the frozen network"),
        "forward_test": (FORWARD_TEST_PY, "model loading and quote reading used by d2surface"),
        "model_phi": (os.path.join(model, "NN_phi_final.keras"), "frozen price network (read only)"),
        "model_metadata": (os.path.join(model, "metadata.json"), "frozen model metadata"),
        "quotes_csv": (os.path.join(M.FWD_DATA, CSV_NAME), "DAX quotes, 7 August 2001")}


def run_inference(cache, i_rep):
    """Forward evaluation of the frozen network at tau = 0.373 (no fitting, no saving).

    Returns ``(K_curve, C_curve, C_q, record)``.  `C_q` is the NN price at the quote strikes, which
    must reproduce the cached ``C_nn_at_quotes_<i>`` to 1e-6 relative.
    """
    os.environ["FWD_MODELS"] = M.FWD_MODELS          # read by forward_test at import time
    os.environ["FWD_DATA"] = M.FWD_DATA
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    model_dir = os.path.join(M.FWD_MODELS, MODEL_NAME)
    inputs = [os.path.join(model_dir, f) for f in
              ("NN_phi_final.keras", "NN_eta_final.keras", "metadata.json")]
    inputs.append(os.path.join(M.FWD_DATA, CSV_NAME))
    screened = prov.check_no_placeholders(inputs)

    sys.dont_write_bytecode = True                     # no .pyc files next to the frozen scripts
    sys.path.insert(0, M.FT)
    import d2surface as D2                             # noqa: E402  (imports tensorflow)
    import forward_test as FT                          # noqa: E402
    import tensorflow as tf                            # noqa: E402

    _assert_equal(FT.DAYS[D2.DAY]["csv"], CSV_NAME, "csv file name")
    _assert_equal(FT.DAYS[D2.DAY]["model"], MODEL_NAME, "model name")
    phi, _eta, S0, Tmax, taus = D2.load()
    _assert_equal(float(S0), M.S0, "S0")
    _assert_equal(tuple(float(t) for t in taus), tuple(M.TAUS), "maturities of the model data")
    tau = float(taus[i_rep])

    # the cached quotes are the quotes of the CSV (strikes and prices, bit for bit)
    q = FT.load_quotes(D2.DAY)
    sq = q[np.isclose(q["T"], tau)].sort_values("K")
    Kq, Cq = cache[f"Kq_{i_rep}"], cache[f"Cq_{i_rep}"]
    csv_match = bool(np.array_equal(sq["K"].to_numpy(float), Kq)
                     and np.array_equal(sq["P"].to_numpy(float), Cq))
    if not csv_match:
        raise AssertionError("the cached quotes differ from the quotes in the CSV file")

    C_q = D2.call_nn(phi, S0, Tmax, tau, Kq)
    k_lo, k_hi, k_step = CURVE_K
    n = int(round((k_hi - k_lo) / k_step)) + 1
    K_curve = k_lo + k_step * np.arange(n)
    C_curve = D2.call_nn(phi, S0, Tmax, tau, K_curve)
    numbers = check_inference_arrays(cache, i_rep, K_curve, C_curve, C_q)

    record = {"performed": True, "model": MODEL_NAME, "tau": tau,
              "call": "d2surface.call_nn(phi, S0, Tmax, tau, K)  (forward pass of the frozen network)",
              **numbers,
              "cached_quotes_equal_csv_quotes": csv_match,
              "inputs_screened_for_placeholders": int(screened["files"]),
              "tensorflow_version": tf.__version__, "passed": True,
              "training": "none: weights are loaded and evaluated, never fitted, compiled or saved"}
    return K_curve, C_curve, C_q, record


def reuse_inference(cache, i_rep, files):
    """The model evaluation of an earlier run, re-checked WITHOUT TensorFlow (``--cache-only``).

    Returns ``(K_curve, C_curve, C_q, record, sources)`` taken from the saved data/dax_rawfd.{npz,json}.
    The saved arrays are accepted only if

    * the record says the evaluation was performed and passed, for this model and maturity;
    * every file the record names as an input of the evaluation (model weights, model metadata, quotes
      CSV, d2surface.py, forward_test.py) still has the recorded sha256 -- a file that is not on this
      machine cannot be compared and is taken from the record, the two scripts must be present;
    * the TensorFlow-free checks of check_inference_arrays() reproduce the numbers of the record.

    The record (model-integrity summaries before / after the evaluation included) is carried over
    unchanged, so the refreshed files are exactly what a full run would write from the same inputs.
    """
    npz_path, json_path = data_io.data_paths(KEY)
    if not (os.path.isfile(npz_path) and os.path.isfile(json_path)):
        raise RuntimeError(f"--cache-only needs {npz_path} and {json_path} from an earlier full "
                           f"extraction (run without --cache-only once, with the frozen model present)")
    arrays0, meta0 = data_io.load_data(KEY)
    rec = meta0.get("inference", {})
    if not (rec.get("performed") is True and rec.get("passed") is True and rec.get("model") == MODEL_NAME
            and rec.get("tau") == float(M.TAUS[i_rep])):
        raise AssertionError("the saved inference record is missing, failed, or for another model / maturity")
    kept = {name: meta0["sources"][name] for name in INFERENCE_SOURCES}
    for name in INFERENCE_SOURCES:
        path = files[name][0]
        if os.path.isfile(path):
            if data_io.sha256(path) != kept[name]["sha256"]:
                raise AssertionError(f"{name} ({_rel(path)}) changed since the model was evaluated: the "
                                     f"saved evaluation is stale; re-run without --cache-only")
        elif name in ("d2surface", "forward_test"):
            raise AssertionError(f"{_rel(path)} is missing")
    K_curve, C_curve, C_q = arrays0["K_curve"], arrays0["Cnn_curve"], arrays0["Cnn_q"]
    numbers = check_inference_arrays(cache, i_rep, K_curve, C_curve, C_q)
    _same_numbers({k: rec[k] for k in numbers}, numbers, "kept inference record")
    return K_curve, C_curve, C_q, copy.deepcopy(rec), kept


# ----------------------------------------------------------------------- build ----
def build(cache_only=False):
    """Run every step; return ``(arrays, meta)`` ready for data_io.save_data.

    The default evaluates the frozen network once (TensorFlow, the model directory must be present and
    verified).  ``cache_only=True`` imports no TensorFlow and evaluates no model: it re-derives every
    number from the pinned caches and re-uses the arrays and record of the earlier evaluation kept in
    data/dax_rawfd.* (see reuse_inference).
    """
    pinned = prov.check_w0_caches()
    screened = prov.check_no_placeholders([FIG2_DATA, FIG2_STATS])
    cache, stats = load_cache()
    DV = _load_derivs()
    res = analyse(cache, stats, DV)
    i = res["i_rep"]
    files = source_files()

    if cache_only:
        K_curve, C_curve, C_q, inference, kept_sources = reuse_inference(cache, i, files)
        if os.path.isdir(os.path.join(M.FWD_MODELS, MODEL_NAME)):
            model_integrity()                            # still byte-identical to the baseline
    else:
        before = model_integrity()
        K_curve, C_curve, C_q, inference = run_inference(cache, i)
        after = model_integrity()
        if before != after:
            raise AssertionError(f"model integrity summary changed during inference: {before} -> {after}")
        kept_sources = {}
        inference["model_integrity_before"] = before
        inference["model_integrity_after"] = after
        inference["model_integrity_note"] = (
            "prov.check_model_dirs() summaries (paths relative to the worktree root, free-text messages "
            "dropped).  Only 'nbexpk7' (the DAX network evaluated here) gates the extraction; "
            "'fig1_noise_sweep' belongs to Appendix A1 and reports 'superseded' because the default "
            "baseline for it records Dropbox placeholders (PROVENANCE_ADDENDUM D3).")
        inference["pinned_caches_verified"] = int(pinned["files"])
        inference["cache_inputs_screened_for_placeholders"] = int(screened["files"])

    # ---- arrays for the render stage (tau = 0.373) ----
    K_grid = cache["K_grid"]
    win = (K_grid >= F_WINDOW[0]) & (K_grid <= F_WINDOW[1])
    fA, bound = cache[f"fA_{i}"], cache[f"bound_{i}"]
    arrays = {
        "Kq": cache[f"Kq_{i}"], "Cq": cache[f"Cq_{i}"], "Cnn_q": C_q,
        "K_curve": K_curve, "Cnn_curve": C_curve,
        "K_f": K_grid[win], "f_nn": cache[f"fB_grid_{i}"][win],
        "Kq_int": cache[f"Kq_int_{i}"], "fA": fA, "bound": bound,
        "within": (np.abs(fA) <= bound).astype(np.int8)}
    assert int(arrays["within"].sum()) == res["rep"]["round"]["n_within"]

    sources = {name: kept_sources[name] if name in kept_sources else _source(path, role)
               for name, (path, role) in files.items()}

    derived = {
        "K_curve, Cnn_curve": "not in the upstream caches: forward evaluation of the frozen network "
                              "nbexpk7 at tau = 0.373 on K = 3600..10000 step 5 (inference only)",
        "Cnn_q": "the same evaluation at the 62 quote strikes; equals the cached C_nn_at_quotes_2",
        "inference.curve_vs_density": "consistency of panel (a) with panel (b): step-50 second difference "
                                      "of the inferred price curve against the cached autodiff density",
        "within": "flag |fA| <= bound at the reference precision (eps = 5e-4), recomputed",
        "conservative.*": "counts at eps = 1e-3 are not in fig2_stats.json",
        "per_tau[].nn_neg.quoted": "NN negativity inside the quoted strike range is not in the caches",
        "per_tau[].nn_neg.*.min_f": "minimum NN density per region, from the cached density grid",
        "per_tau[].longest_run_within": "extent of the longest run of consecutive interior strikes "
                                        "within quote precision of zero (quotes collinear there); "
                                        "max_dev_from_line = largest distance of those quotes from their "
                                        "least-squares line, n_exact_zero = exactly zero second differences",
        "per_tau[].K_max_fA, K_max_f_nn, max_fA, max_f_nn_trained": "locations / heights of the "
                                        "largest raw value and of the NN peak",
        "per_tau[].n_exact_zero": "raw second differences that are exactly zero",
        "per_tau[].quoted_width": "highest minus lowest quoted strike (equal to the manifest range, "
                                  "asserted against the strike ladders of the cache)",
        "rmse_rep_is_lowest, rep_is_widest_quoted_range": "why tau = 0.373 is the plotted maturity: "
                                  "strictly the lowest NN price RMSE and strictly the widest quoted "
                                  "strike range of the five maturities (recomputed from the cache)",
        "sensitivity.*": "one-index-point sensitivity at the interior strike nearest the forward; "
                         "shift = e^{r tau} * 2 * 1 / (h1 h2), peak = max NN density in the quoted "
                         "range, ratio = shift / peak (a sensitivity, not a measured noise level)",
        "ranges.*, pooled.*": "min / max / sums over the five maturities of the quantities above"}
    verified = ["fA (rtol 1e-10)", "bound at eps = 5e-4 (rtol 1e-10)", "n_interior", "n_neg_raw",
                "round.n_within", "round.n_neg_beyond", "round.n_pos_beyond",
                "longest_run_within.n_interior (max_run_zero)", "spike_ratio", "nn_price_rmse",
                "nn_neg.trained / nn_neg.extrapolated (n_neg, n_pts)", "quote price hashes",
                "pooled counts"]

    meta = {
        "key": KEY, "figure": M.figure(KEY),
        "quote_date": M.QUOTE_DATE, "S0": M.S0, "r": M.R,
        "tau_rep": TAU, "i_rep": int(i), "n_tau": len(M.TAUS),
        "forward_rep": float(M.S0 * np.exp(M.R * TAU)),
        "eps": {name: float(eps) for name, eps in LEVELS},
        "quoted_range": list(M.QUOTED_RANGE[TAU]), "trained_range": list(M.TRAINED_RANGE),
        "f_window": list(F_WINDOW), "curve_range": [CURVE_K[0], CURVE_K[1]],
        "n_calls": M.N_CALLS, "n_interior_total": M.N_INTERIOR,
        "per_tau": res["per_tau"], "pooled": res["pooled"], "ranges": res["ranges"],
        "rep": res["rep"], "sensitivity": res["sensitivity"],
        "rmse_rep_is_lowest": res["rmse_rep_is_lowest"],
        "rep_is_widest_quoted_range": res["rep_is_widest_quoted_range"],
        "sensitivity_delta_index_points": DELTA_INDEX_POINTS,
        "inference": inference, "sources": sources, "derived": derived,
        "verified_against_cache": verified,
        "arrays": {"Kq": "quote strikes", "Cq": "quoted call prices (index points)",
                   "Cnn_q": "NN price at the quote strikes", "K_curve": "strikes of the NN price curve",
                   "Cnn_curve": "NN price curve", "K_f": "strikes of the NN density (2.5 apart)",
                   "f_nn": "NN density, autodiff (density units, not scaled)",
                   "Kq_int": "interior quote strikes", "fA": "raw second difference of the quotes "
                   "e^{r tau} D2C (density units)", "bound": "rounding bound at eps = 5e-4",
                   "within": "1 if |fA| <= bound else 0"}}
    return arrays, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 1 for Main Figure 1 (dax_rawfd).")
    ap.add_argument("--cache-only", action="store_true",
                    help="no TensorFlow, no model evaluation: re-derive everything from the pinned caches and "
                         "re-use the (re-checked) model evaluation kept in data/dax_rawfd.*")
    args = ap.parse_args(argv)
    t0 = time.time()
    arrays, meta = build(cache_only=args.cache_only)
    npz, js = data_io.save_data(KEY, arrays, meta)
    p = meta["pooled"]
    print(f"wrote {npz}\nwrote {js}")
    print(f"pooled: {p['n_neg_raw']}/{p['n_interior']} raw negatives, "
          f"{p['round']['n_neg_beyond']} beyond the bound, {p['round']['n_within']}/{p['n_interior']} "
          f"within precision (eps {p['round']['eps']:g}); conservative eps {p['conservative']['eps']:g}: "
          f"{p['conservative']['n_within']} within")
    print(f"sensitivity ratio at tau={TAU}: {meta['sensitivity']['rep']['ratio']:.3f}; "
          f"rmse_rep_is_lowest: {meta['rmse_rep_is_lowest']}; "
          f"rep_is_widest_quoted_range: {meta['rep_is_widest_quoted_range']}; "
          f"inference max rel diff {meta['inference']['max_rel_diff_at_quotes']:.2e}"
          f"{' (kept from the earlier evaluation, no TensorFlow)' if args.cache_only else ''}; "
          f"{time.time() - t0:.1f} s")
    return arrays, meta


if __name__ == "__main__":
    main()
