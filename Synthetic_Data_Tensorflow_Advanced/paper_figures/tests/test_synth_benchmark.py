"""Appendix Figure A1 (synth_benchmark): saved data, provenance, registry and render tests.

Everything that checks the saved data/synth_benchmark.{npz,json} reads that file and the committed
inputs only (numpy; no TensorFlow, no model).  The two tests that need the frozen models skip
cleanly when the FIG1_RUNS environment variable is unset or points at nothing usable; the
fail-closed tests build their own (missing / empty) model directories in a temporary folder.
"""
import json
import os
import re
import sys

import numpy as np
import pytest

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import prov as P
from paper_figures import style as S
from paper_figures.extract import synth_benchmark as X
from paper_figures.pfnumbers import synth_benchmark as NUM
from paper_figures.render import synth_benchmark as R


# Archive split: the data tests (data/synth_benchmark.*, the byte-identical copy of the fig1 cache in
# provenance/w0_caches, provenance/model_integrity_fig1_hpc.json) and the render tests carry
# @pytest.mark.archive; the four of them that name a constant of extract.synth_benchmark (X.CACHE_NPZ,
# X.N_DENSE, X.MODEL_FILES, ...) call none of its functions.  Every test that calls the extract (guard_check,
# check_models, tree_sha256, quote_path, stats_case), reads its source, needs FIG1_RUNS or reads
# the repository (density_validation quotes / truth / derivs.py, pub3 stats) stays unmarked.

KEY = "synth_benchmark"
LEVEL_NAMES = {0.0: "s0.000", 0.001: "s0.001", 0.003: "s0.003", 0.010: "s0.010"}
# the session cache of the restored models, and any home directory, must never be written into
# a committed file (the patterns are split so that this file does not contain them itself)
_BANNED = ("/private/" + "tmp", "scratch" + "pad", "/Us" + "ers/")


def _derivs():
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True        # density_validation/ is read-only for this package
    try:
        from density_validation import derivs
    finally:
        sys.dont_write_bytecode = old
    return derivs


def _resolve(meta, path):
    node = meta
    for part in path.split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def _walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(k)
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_strings(v)


def _models_usable():
    env = os.environ.get("FIG1_RUNS")
    if not env or not os.path.isdir(env):
        return False
    with open(X.BASELINE_JSON, encoding="utf-8") as fh:
        base = json.load(fh)["dirs"][X.MODEL_DIR_NAME]["files"]
    return all(os.path.isfile(os.path.join(env, r["rel"])) and
               os.path.getsize(os.path.join(env, r["rel"])) > 0 for r in base)


needs_models = pytest.mark.skipif(not _models_usable(),
                                  reason="FIG1_RUNS unset, absent or holding placeholder files "
                                         "(restore the HPC copy, see model_integrity_fig1_hpc.json)")


# ------------------------------------------------------------------ fixtures ----
@pytest.fixture(scope="module")
def saved():
    npz, js = D.data_paths(KEY)
    if not (os.path.isfile(npz) and os.path.isfile(js)):
        pytest.fail("data/synth_benchmark.{npz,json} missing: run "
                    "`python -m paper_figures.extract.synth_benchmark` (needs FIG1_RUNS)")
    return D.load_data(KEY)


@pytest.fixture(scope="module")
def arrays(saved):
    return saved[0]


@pytest.fixture(scope="module")
def meta(saved):
    return saved[1]


@pytest.fixture(scope="module")
def stats():
    with open(X.STATS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def DV():
    return _derivs()


@pytest.fixture(scope="module")
def truth():
    with np.load(X.TRUTH_NPZ) as z:
        return {k: np.array(z[k]) for k in z.files if k in ("K_fine", "T") or k.startswith("f_T")}


def _quote_case(level, seed, tau=M.REP_TAU):
    """Strike-sorted (K, C_obs) of one maturity of a committed quote file, plus its meta."""
    with np.load(X.quote_path(level, seed), allow_pickle=False) as z:
        qm = json.loads(str(z["meta"]))
        m = np.isclose(z["T"], tau)
        order = np.argsort(z["K"][m])
        return z["K"][m][order], z["C_obs"][m][order], qm


# ==================================================================== guard ====
@pytest.mark.archive
def test_reproduction_guard_was_recorded_and_passed(arrays, meta):
    inf = meta["inference"]
    g = inf["guard"]
    assert g["run"] == "s0.001_seed1" and g["tau"] == M.REP_TAU
    assert g["tol_rel"] == 5e-4 and g["passed"] is True and g["max_rel_to_peak"] <= g["tol_rel"]
    assert g["within_stop_rel"] is True and g["max_rel_to_peak"] <= g["stop_rel"] == 1e-5
    new, cached = arrays["guard_f_new"], arrays["guard_f_cached"]       # the recorded numbers follow
    assert g["peak_ref"] == float(np.max(np.abs(cached)))               # from the stored arrays (a selection)
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(g["max_abs_diff"], float(np.max(np.abs(new - cached))), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(g["max_rel_to_peak"], g["max_abs_diff"] / g["peak_ref"], rtol=1e-14, atol=1e-15)
    assert g["bit_identical"] == bool(np.array_equal(new, cached))
    with np.load(X.CACHE_NPZ) as z:                                    # the pinned pub3 cache
        np.testing.assert_array_equal(arrays["guard_K"], z["plot_K_dense"])
        np.testing.assert_array_equal(cached, z["plot_f_NN"])
    assert g["cache_sha256"] == D.sha256(X.CACHE_NPZ)
    assert g["grid_equals_K_dense"] is True
    np.testing.assert_array_equal(arrays["guard_K"], arrays["K_dense"])


def test_guard_check_accepts_only_a_near_exact_reproduction():
    f = np.linspace(1.0, 4.0, 50) * 1e-4
    rec = X.guard_check(f, f)
    assert rec["bit_identical"] and rec["max_abs_diff"] == 0.0
    assert rec["passed"] and rec["within_stop_rel"]
    rec = X.guard_check(f * (1 + 3e-6), f)                    # ~1e-6 of the peak: accepted
    assert 0 < rec["max_rel_to_peak"] < X.GUARD_STOP_REL and not rec["bit_identical"]
    with pytest.raises(AssertionError, match="GUARD STOP"):   # clears 5e-4 but not 1e-5: stop
        X.guard_check(f * (1 + 1e-4), f)
    with pytest.raises(AssertionError, match="GUARD FAILED"):  # beyond the binding tolerance
        X.guard_check(f * (1 + 2e-3), f)
    with pytest.raises(AssertionError, match="shapes"):
        X.guard_check(f[:-1], f)
    assert (X.GUARD_TOL_REL, X.GUARD_STOP_REL) == (5e-4, 1e-5)


@pytest.mark.archive
def test_every_model_evaluation_is_listed(meta):
    ev = meta["inference"]["evaluations"]
    assert meta["inference"]["n_evaluations"] == len(ev) == 3
    assert [e["index"] for e in ev] == [1, 2, 3]
    assert [e["run"] for e in ev] == ["s0.000_seed1", "s0.003_seed1", "s0.001_seed1"]
    assert all(e["tau"] == M.REP_TAU and e["n_points"] == X.N_DENSE for e in ev)
    assert "guard" in ev[2]["purpose"] and "panel (a)" in ev[0]["purpose"] \
        and "panel (b)" in ev[1]["purpose"]
    assert set(meta["inference"]["models"]) == {e["run"] for e in ev}


# =============================================================== provenance ====
def test_quote_sha_equalities(meta):
    qi = meta["quote_integrity"]
    assert set(qi["used"]) == {"clean", "noisy", "guard"}
    for name, rec in qi["used"].items():
        assert rec["quote_file_sha256"] == rec["run_quotes_source_sha256"], name
        assert rec["files_byte_identical"] is True and rec["C_obs_hash_ok"] is True
        assert rec["sha_C_obs"] == rec["meta_sha_C_obs"] == rec["run_meta_sha_C_obs"], name
        level = next(lv for lv, tag in LEVEL_NAMES.items() if f"{tag}_seed1" == rec["run"])
        path = X.quote_path(level, 1)                                  # recompute from disk
        assert D.sha256(path) == rec["quote_file_sha256"]
        with np.load(path, allow_pickle=False) as z:
            assert X.sha256_array(z["C_obs"]) == rec["sha_C_obs"] \
                == json.loads(str(z["meta"]))["sha_C_obs"]
        assert meta["sources"][f"quotes_{rec['run']}"]["sha256"] == rec["quote_file_sha256"]
    runs = [r["run"] for r in qi["all_runs"]]
    assert runs == sorted(f"{LEVEL_NAMES[lv]}_seed{s}" for lv in LEVEL_NAMES for s in (1, 2))
    assert all(r["files_byte_identical"] and r["C_obs_hash_ok"] for r in qi["all_runs"])


def _current_path(rel):
    """Where a source of the stored (frozen) meta lives now.  The stored JSON predates the move of the W0 caches
    into provenance/w0_caches/ and still names the old pub3 path; PROVENANCE.json records old -> new."""
    with open(P.PROVENANCE_JSON, encoding="utf-8") as fh:
        moved = json.load(fh)["synth_benchmark"]["historical_source_paths"]
    return os.path.join(M.W0, moved.get(rel, rel))


def test_source_hashes_are_current_and_real_files(meta):
    assert {"fig1_stats", "fig1_cache", "truth", "model_baseline", "derivs.py", "nn_synth.py",
            "fig1_eval.py"} <= set(meta["sources"])
    assert len([k for k in meta["sources"] if k.startswith("quotes_")]) == 8
    for name, src in meta["sources"].items():
        path = _current_path(src["path"])
        assert os.path.isfile(path) and os.path.getsize(path) > 0, name   # not a placeholder
        assert D.sha256(path) == src["sha256"], name
    paths = [_current_path(s["path"]) for s in meta["sources"].values()]
    assert P.check_no_placeholders(paths)


@pytest.mark.archive
def test_stored_data_is_frozen_and_the_moved_cache_is_recorded(meta):
    """The stored data/synth_benchmark.* cannot be regenerated here (the models are placeholders): their bytes are
    pinned, the old path of the moved cache is recorded in PROVENANCE.json, and the code reads the identical copy."""
    npz, js = D.data_paths(KEY)
    assert D.sha256(npz) == "d24374045645cd7761936e4c50f246fef380c40d3f6ec3c434f09e71f7ccd771"
    assert D.sha256(js) == "9ee73634ab023211ffceb1c8358a6b9c2cb432def69888dcb3fa0e617c26885e"
    with open(P.PROVENANCE_JSON, encoding="utf-8") as fh:
        rec = json.load(fh)["synth_benchmark"]
    assert rec["stored_data_frozen"] is True
    assert (rec["stored_npz_sha256"], rec["stored_json_sha256"]) == (D.sha256(npz), D.sha256(js))
    ((old, new),) = rec["historical_source_paths"].items()
    assert old.endswith("/pub3/fig1_data.npz") and new.endswith("/provenance/w0_caches/fig1_data.npz")
    assert meta["sources"]["fig1_cache"]["path"] == meta["inference"]["guard"]["cache"] == old   # the stored text
    assert [_resolve(meta, k) for k in rec["stored_json_keys_with_the_old_path"]] == [old, old]
    assert os.path.normpath(os.path.join(M.W0, new)) == os.path.normpath(X.CACHE_NPZ)          # the code reads the copy
    assert D.sha256(X.CACHE_NPZ) == meta["sources"]["fig1_cache"]["sha256"] == meta["inference"]["guard"]["cache_sha256"]
    assert os.path.dirname(X.CACHE_NPZ) == M.W0_CACHES and os.path.dirname(X.STATS_JSON) == M.PUB3


def test_model_check_passed_before_and_after_inference(meta):
    inf = meta["inference"]
    with open(X.BASELINE_JSON, encoding="utf-8") as fh:
        base = json.load(fh)["dirs"][X.MODEL_DIR_NAME]["files"]
    want = X.tree_sha256(base)
    assert inf["baseline_tree_sha256"] == want
    for when in ("before", "after"):
        rec = inf[when]
        assert rec["status"] == "ok" and rec["n_files"] == len(base) == 56, when
        assert rec["tree_sha256"] == want and rec["ignored"] == [], when
        assert "path" not in rec
    assert inf["before"] == inf["after"] and inf["unchanged"] is True
    assert inf["runs_dir_env"] == "FIG1_RUNS"


@pytest.mark.archive
def test_model_file_hashes_recorded_equal_the_hpc_baseline(meta):
    with open(X.BASELINE_JSON, encoding="utf-8") as fh:
        want = {r["rel"]: r["sha256"] for r in json.load(fh)["dirs"][X.MODEL_DIR_NAME]["files"]}
    for run, rec in meta["inference"]["models"].items():
        assert set(rec["sha256"]) == set(X.MODEL_FILES)
        for fname, sha in rec["sha256"].items():
            assert sha == want[f"{run}/{fname}"], (run, fname)
        assert rec["metadata"]["ansatz"] == "exp_k" and rec["metadata"]["r"] == M.R
    assert meta["inference"]["software"]["tensorflow"]


@pytest.mark.archive
def test_no_machine_specific_path_is_stored(meta):
    for s in _walk_strings(meta):
        assert not s.startswith("/") and ":\\" not in s, s
        assert not any(b in s for b in _BANNED), s
    for path in D.data_paths(KEY)[1:]:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        assert not any(b in text for b in _BANNED), path


def test_sources_of_the_code_name_no_scratch_path():
    here = os.path.join(M.PF, "extract", "synth_benchmark.py")
    for path in (here, os.path.join(M.PF, "render", "synth_benchmark.py"),
                 os.path.join(M.PF, "pfnumbers", "synth_benchmark.py"), __file__):
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        assert not any(b in text for b in _BANNED), path
    with open(here, encoding="utf-8") as fh:
        src = fh.read()
    assert "M.FIG1_RUNS" in src and "MODEL_DIRS" not in src       # the runs directory: FIG1_RUNS only


def test_extractor_imports_tensorflow_lazily_and_never_trains():
    with open(os.path.join(M.PF, "extract", "synth_benchmark.py"), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert not [ln for ln in lines if re.match(r"(import|from)\s+(tensorflow|keras)\b", ln)]
    assert [h for h in P.static_no_training_guard() if "synth_benchmark" in h] == []


# ================================================================ fail closed ====
def _fake_runs(tmp_path, empty):
    """A directory with the baseline's file set: empty placeholders, or simply absent."""
    with open(X.BASELINE_JSON, encoding="utf-8") as fh:
        files = json.load(fh)["dirs"][X.MODEL_DIR_NAME]["files"]
    root = tmp_path / "runs"
    if empty:
        for r in files:
            p = root / r["rel"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
    return str(root)


@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty-placeholders"])
def test_check_models_fails_closed_with_restore_instructions(tmp_path, monkeypatch, empty):
    monkeypatch.setattr(M, "FIG1_RUNS", _fake_runs(tmp_path, empty))
    with pytest.raises(X.ModelsUnavailable) as err:
        X.check_models()
    text = str(err.value)
    assert "model_integrity_fig1_hpc.json" in text and "FIG1_RUNS" in text
    assert "restored" in text and "HPC" in text


@needs_models
def test_frozen_models_pass_the_integrity_gate_now(meta):
    now = X.check_models()
    assert now == meta["inference"]["before"] == meta["inference"]["after"]


@needs_models
def test_run_quote_sources_equal_the_committed_quote_files(meta):
    for rec in meta["quote_integrity"]["all_runs"]:
        src = os.path.join(M.FIG1_RUNS, rec["run"], "quotes_source.npz")
        assert D.sha256(src) == rec["run_quotes_source_sha256"] == rec["quote_file_sha256"]


# ================================================= raw FD against fig1_stats ====
@pytest.mark.parametrize("name", ["clean", "noisy"])
def test_raw_fd_recomputation_matches_data_and_fig1_stats(name, arrays, meta, stats, DV, truth):
    level, seed = X.CASES[name]
    K, C, qm = _quote_case(level, seed)
    Ki, d2 = DV.second_diff_nonuniform(K, C)                     # reads the quotes, never the NN
    f = DV.density_from_d2(d2, qm["r"], M.REP_TAU)
    assert qm["r"] == 0.04 and Ki.size == 60 and K.size == 62
    np.testing.assert_array_equal(arrays["K_fd"], Ki)
    np.testing.assert_allclose(arrays[f"f_fd_{name}"], f, rtol=1e-12, atol=0)
    j = int(np.argmin(np.abs(truth["T"] - M.REP_TAU)))
    assert abs(truth["T"][j] - M.REP_TAU) < 1e-6 and j == meta["derived"]["truth"]["tau_index"]
    mask = DV.in_domain_mask(Ki, qm["K_min"], qm["K_max"])
    f_true = np.interp(Ki, truth["K_fine"], truth[f"f_T{j}"])
    rel, neg = DV.rel_L1(f, f_true, Ki, mask), DV.neg_count(f, mask)[0]
    rec = X.stats_case(stats, level, seed, M.REP_TAU)["A"]
    assert rel == pytest.approx(rec["rel_L1"], rel=1e-9) and neg == rec["neg_count"]
    assert int(mask.sum()) == rec["n_pts"] == 60
    cap = meta["caption"][name]
    assert cap["fd_rel_L1_pct"] == pytest.approx(100 * rel, rel=1e-12)
    assert cap["fd_neg_count"] == neg and cap["fd_n"] == 60
    np.testing.assert_allclose(arrays["f_true_fd"], f_true, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", ["clean", "noisy"])
def test_stored_nn_density_scores_as_in_fig1_stats(name, arrays, meta, stats, DV, truth):
    level, seed = X.CASES[name]
    j = int(np.argmin(np.abs(truth["T"] - M.REP_TAU)))
    K = np.linspace(3600.0, 10000.0, 2000)
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(arrays["K_dense"], K, rtol=1e-14, atol=1e-15)
    f_true = np.interp(K, truth["K_fine"], truth[f"f_T{j}"])
    np.testing.assert_allclose(arrays["f_true_dense"], f_true, rtol=1e-14, atol=1e-15)
    f_nn = arrays[f"f_nn_{name}"]
    mask = np.ones_like(K, dtype=bool)
    rec = X.stats_case(stats, level, seed, M.REP_TAU)["B_dense"]
    assert DV.rel_L1(f_nn, f_true, K, mask) == pytest.approx(rec["rel_L1"], rel=1e-6)
    assert DV.neg_point_frac(f_nn, mask) == rec["neg_frac"] == 0.0
    assert meta["caption"][name]["nn_rel_L1_pct"] == pytest.approx(100 * rec["rel_L1"], rel=1e-6)
    chk = meta["derived"]["per_case_vs_fig1_stats"][name]
    assert all(v["ok"] for grp in ("fd", "nn") for v in chk[grp].values())
    # the exact density is the independent PDE truth sliced to the quoted range
    sl = (truth["K_fine"] >= 3600.0) & (truth["K_fine"] <= 10000.0)
    np.testing.assert_array_equal(arrays["K_truth"], truth["K_fine"][sl])
    np.testing.assert_array_equal(arrays["f_truth"], truth[f"f_T{j}"][sl])


def test_truth_is_consistent_with_the_quotes_and_explains_the_clean_fd_error(meta, DV, truth):
    """The 0.19% raw-FD error on exact quotes is the stencil's truncation error, not the truth's."""
    cons = meta["derived"]["truth"]["consistency"]
    assert cons["refine_relL1_max"] < 1e-6 and cons["refine_dT_relL1_max"] < 1e-6   # truth accuracy
    j = int(np.argmin(np.abs(truth["T"] - M.REP_TAU)))
    with np.load(X.TRUTH_NPZ) as z:
        K_grid, C_true = np.array(z["K_grid"]), np.array(z[f"C_fine_T{j}"])
        assert cons["quote_price_dev_max_builder"] == float(z["quote_price_dev_max"])
    K, C, qm = _quote_case(0.0, 1)
    C_true_q = np.interp(K, K_grid, C_true)
    Ki, d2 = DV.second_diff_nonuniform(K, C_true_q)
    f = DV.density_from_d2(d2, qm["r"], M.REP_TAU)
    f_true = np.interp(Ki, truth["K_fine"], truth[f"f_T{j}"])
    mask = DV.in_domain_mask(Ki, qm["K_min"], qm["K_max"])
    floor = 100 * DV.rel_L1(f, f_true, Ki, mask)
    assert cons["fd_rel_L1_pct_on_truth_prices"] == pytest.approx(floor, rel=1e-9)
    assert meta["caption"]["fd_stencil_floor_pct"] == cons["fd_rel_L1_pct_on_truth_prices"]
    assert cons["quote_exact_vs_truth_price_dev_max"] <= 1.0001 * cons["quote_price_dev_max_builder"] < 0.04
    # the price mismatch (<= 0.04 index points) moves the clean FD error by < 0.01 percentage points
    assert abs(cons["fd_rel_L1_pct_on_quote_exact_prices"] - floor) < 0.01
    assert cons["fd_rel_L1_pct_on_quote_exact_prices"] == meta["caption"]["clean"]["fd_rel_L1_pct"]


def test_scoring_interval_nuance_is_recorded_and_immaterial(arrays, meta, DV):
    """Raw FD exists at the 60 interior quotes, the NN is scored on the whole quoted range."""
    sc = meta["derived"]["scoring"]
    assert sc["fd_interval"] == [arrays["K_fd"].min(), arrays["K_fd"].max()] == [3800.0, 9600.0]
    assert sc["nn_interval"] == [3600.0, 10000.0] == [arrays["K_dense"].min(), arrays["K_dense"].max()]
    K, f_true = arrays["K_dense"], arrays["f_true_dense"]
    sub = DV.in_domain_mask(K, *sc["fd_interval"])
    trapz = getattr(np, "trapezoid", None) or np.trapz
    assert sc["truth_mass_outside_fd_interval_pct"] == pytest.approx(
        100 * (1 - trapz(f_true[sub], K[sub]) / trapz(f_true, K)), rel=1e-9)
    for name in ("clean", "noisy"):
        part = 100 * DV.rel_L1(arrays[f"f_nn_{name}"], f_true, K, sub)
        cap = meta["caption"][name]
        assert cap["nn_rel_L1_pct_on_fd_interval"] == pytest.approx(part, rel=1e-9)
        assert abs(part - cap["nn_rel_L1_pct"]) < 0.1             # < 0.1 percentage point


# ===================================================================== panel (c) ====
def test_panel_c_arrays_equal_fig1_stats_pooled_values(arrays, stats):
    assert [round(100 * lv, 6) for lv in stats["levels"]] == arrays["c_noise_vol_pts"].tolist() \
        == [0.0, 0.1, 0.3, 1.0]
    pairs = {"fd": "A_rel_L1", "nn": "B_dense_rel_L1", "nn_rmse_exact": "B_price_rmse_vs_exact",
             "noise_rms": "injected_price_noise_rms"}
    for i, lv in enumerate(stats["levels"]):
        lvl = stats["per_level"][f"{lv:.3f}"]
        for short, long in pairs.items():
            for stat in ("median", "min", "max"):
                assert arrays[f"c_{short}_{stat}"][i] == lvl["pooled"][long][stat], (short, stat, lv)
        recs = [r for s in sorted(lvl["per_seed"]) for r in lvl["per_seed"][s]["per_maturity"]]
        assert arrays["c_fd_neg_count"][i] == sum(r["A"]["neg_count"] for r in recs)
        assert arrays["c_fd_n_points"][i] == sum(r["A"]["n_pts"] for r in recs) == 414
        assert lvl["pooled"]["A_rel_L1"]["n"] == lvl["pooled"]["B_dense_rel_L1"]["n"] == 10
    assert all(a["passed"] for a in stats["assertions"]) and len(stats["assertions"]) == 24


def test_panel_c_raw_fd_series_is_reproduced_from_the_quotes(arrays, DV, truth):
    """Independent of the cached statistics: all 40 raw-FD cases recomputed from the quote files."""
    for i, level in enumerate(X.LEVELS):
        rel, neg, npts = [], 0, 0
        for seed in X.SEEDS:
            for tau in M.TAUS:
                K, C, qm = _quote_case(level, seed, tau)
                Ki, d2 = DV.second_diff_nonuniform(K, C)
                f = DV.density_from_d2(d2, qm["r"], tau)
                mask = DV.in_domain_mask(Ki, qm["K_min"], qm["K_max"])
                j = int(np.argmin(np.abs(truth["T"] - tau)))
                f_true = np.interp(Ki, truth["K_fine"], truth[f"f_T{j}"])
                rel.append(DV.rel_L1(f, f_true, Ki, mask))
                neg += DV.neg_count(f, mask)[0]
                npts += int(mask.sum())
        assert np.median(rel) == pytest.approx(arrays["c_fd_median"][i], rel=1e-9)
        assert min(rel) == pytest.approx(arrays["c_fd_min"][i], rel=1e-9)
        assert max(rel) == pytest.approx(arrays["c_fd_max"][i], rel=1e-9)
        assert (neg, npts) == (arrays["c_fd_neg_count"][i], arrays["c_fd_n_points"][i])


@pytest.mark.archive
def test_caption_facts_hold(arrays, meta):
    cap = meta["caption"]
    # finite differences win on exact data, the NN wins as soon as there is noise
    assert [round(v, d) for v, d in zip(cap["fd_median_pct"], (2, 0, 0, 0))] == [0.19, 111, 269, 825]
    assert [round(v, 1) for v in cap["nn_median_pct"]] == [1.1, 1.0, 0.9, 1.6]
    assert cap["fd_median_pct"][0] < cap["nn_median_pct"][0]
    assert all(f > 50 * n for f, n in zip(cap["fd_median_pct"][1:], cap["nn_median_pct"][1:]))
    assert cap["fd_neg_count"] == [0, 77, 138, 188] and cap["fd_neg_total"] == 414
    assert round(cap["nn_median_lo_pct"], 1) == 0.9 and round(cap["nn_median_hi_pct"], 1) == 1.6
    assert max(cap["nn_max_pct"]) < 4.0                                     # worst NN case: 3.6%
    assert cap["noise_vol_pts"] == [0.0, 0.1, 0.3, 1.0]
    assert cap["n_cases"] == cap["n_maturities"] * cap["n_seeds"] == 10
    assert cap["nn_neg_taus"] == [0.123]                  # the only maturity with a negative NN dip
    # the case drawn in panel (b) is the pool's worst raw-FD case: the caption must say "one realisation"
    assert cap["noisy"]["fd_rank_in_pool"] == 10 and cap["noisy"]["noise_vol_pts"] == 0.3
    assert cap["clean"]["noise_vol_pts"] == 0.0 and cap["noisy"]["tau"] == M.REP_TAU


@pytest.mark.archive
def test_panel_scale_and_offscale_counts_follow_from_the_arrays(arrays, meta):
    der = meta["derived"]
    peak = float(arrays["f_truth"].max())
    assert der["peak_density"] == peak and der["density_scale"] == 1e4
    assert der["ylim_fraction"] == [-0.3, 1.35]
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(der["ylim_scaled"], [1e4 * -0.3 * peak, 1e4 * 1.35 * peak], rtol=1e-14, atol=1e-15)
    lo, hi = der["ylim_scaled"]
    for name in ("clean", "noisy"):
        y = 1e4 * arrays[f"f_fd_{name}"]
        rec = der["offscale"][name]
        assert (rec["up"], rec["down"], rec["total"], rec["n_points"]) == \
            (int(np.sum(y > hi)), int(np.sum(y < lo)), int(np.sum((y > hi) | (y < lo))), 60)
        assert meta["caption"][name]["n_offscale"] == rec["total"]
    assert der["offscale"]["clean"]["total"] == 0 < der["offscale"]["noisy"]["total"]
    assert der["quoted_range"] == [3600.0, 10000.0] == list(M.QUOTED_RANGE[M.REP_TAU])
    assert der["truth"]["tau_abs_diff"] < 1e-6


# ======================================================================= registry ====
def _format(entry, value):
    if entry["fmt"] in ("sci1", "sci2"):
        return f"{value:.{int(entry['fmt'][-1])}e}"
    return entry["fmt"].format(value)


@pytest.mark.archive
def test_registry_entries_resolve_in_the_meta_and_format(meta):
    assert NUM.ENTRIES
    seen = set()
    for e in NUM.ENTRIES:
        assert {"macro", "path", "fmt", "desc"} <= set(e) and e["desc"].strip()
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e["macro"]       # letters only
        assert e["macro"] not in seen, e["macro"]
        seen.add(e["macro"])
        v = _resolve(meta, e["path"])
        assert isinstance(v, (int, float)) and not isinstance(v, bool), e["macro"]
        assert _format(e, v).strip(), e["macro"]


@pytest.mark.archive
def test_registry_carries_the_binding_caption_numbers(meta):
    val = {e["macro"]: _format(e, _resolve(meta, e["path"])) for e in NUM.ENTRIES}
    assert [val[f"PFSynthFDMed{lv}"] for lv in ("Zero", "Low", "Mid", "High")] == \
        ["0.19", "111", "269", "825"]
    assert [val[f"PFSynthNNMed{lv}"] for lv in ("Zero", "Low", "Mid", "High")] == \
        ["1.1", "1.0", "0.9", "1.6"]
    assert [val[f"PFSynthFDNeg{lv}"] for lv in ("Zero", "Low", "Mid", "High")] == \
        ["0", "77", "138", "188"]
    assert val["PFSynthFDNegTotal"] == "414" and val["PFSynthNoiseLow"] == "0.1"
    assert (val["PFSynthNNMedLo"], val["PFSynthNNMedHi"]) == ("0.9", "1.6")
    assert (val["PFSynthFDStrikeLo"], val["PFSynthFDStrikeHi"]) == ("3800", "9600")
    assert val["PFSynthTau"] == "0.373" and val["PFSynthNoisyNoise"] == "0.3"
    assert val["PFSynthNoisyOffscale"] == str(meta["derived"]["offscale"]["noisy"]["total"])
    assert val["PFSynthNNNegTau"] == "0.123"


# ========================================================================= render ====
@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    out = tmp_path_factory.mktemp("a1_out")
    before = {p: D.sha256(p) for p in D.data_paths(KEY)}
    info = R.render(out_root=str(out), close=False)
    yield info, out, before
    import matplotlib.pyplot as plt
    plt.close(info["fig"])


@pytest.mark.archive
def test_render_writes_exact_size_pdf_and_png_and_leaves_data_alone(drawn, meta):
    info, out, before = drawn
    pdf, png = info["paths"]
    assert pdf == str(out / "pdf" / "A1_synth_benchmark.pdf")
    assert png == str(out / "png" / "A1_synth_benchmark.png")
    assert meta["out_stem"] == M.figure(KEY)["out_stem"] == "A1_synth_benchmark"
    w, h = S._pdf_page_size_in(pdf)
    assert (round(w, 4), round(h, 4)) == M.size(KEY) == (7.0, 2.6)
    assert S._png_size_px(png) == (4200, 1560)
    assert info["offscale"] == {n: meta["derived"]["offscale"][n]["total"] for n in ("clean", "noisy")}
    assert {p: D.sha256(p) for p in D.data_paths(KEY)} == before          # render only reads data/


@pytest.mark.archive
def test_render_panel_geometry_limits_and_labels(drawn, arrays, meta):
    fig = drawn[0]["fig"]
    ax_a, ax_b, ax_c = fig.axes[:3]
    pa, pb, pc = (ax.get_position() for ax in (ax_a, ax_b, ax_c))
    assert pa.width == pytest.approx(pb.width) and pc.width / pa.width == pytest.approx(1.15)
    assert pa.y0 == pb.y0 == pc.y0 and pa.height == pb.height == pc.height
    ylim = tuple(meta["derived"]["ylim_scaled"])
    assert ax_a.get_ylim() == ax_b.get_ylim() == ylim
    assert ax_a.get_xlim() == ax_b.get_xlim() == (3600.0, 10000.0)
    assert (ax_a.get_xlabel(), ax_b.get_xlabel()) == (r"Strike $K$",) * 2
    assert ax_a.get_ylabel() == r"Density $f(K)$ ($\times 10^{-4}$)" and ax_b.get_ylabel() == ""
    assert ax_c.get_yscale() == "log" and ax_c.get_xlabel() == "Implied-vol noise (vol pts)"
    assert ax_c.get_ylabel() == r"Relative $L^1$ density error"
    assert [t.get_text() for t in ax_c.get_xticklabels()] == ["0", "0.1", "0.3", "1.0"]
    texts = {tag: {t.get_text() for t in ax.texts} for tag, ax in zip("abc", (ax_a, ax_b, ax_c))}
    assert texts["a"] == {"(a)", "noise-free"} and texts["b"] == {"(b)", "0.3 vol pt noise"}
    assert texts["c"] == {"(c)"}
    # legends: one shared by (a) and (b) in the figure, one for the two methods in (c); no titles
    assert [t.get_text() for t in fig.legends[0].get_texts()] == \
        [S.LABELS["truth"], S.LABELS["nn_density"], S.LABELS["raw_fd"]]
    assert ax_a.get_legend() is None and ax_b.get_legend() is None
    assert [t.get_text() for t in ax_c.get_legend().get_texts()] == \
        [S.LABELS["raw_fd"], S.LABELS["nn_density"]]
    assert all(ax.get_title() == "" for ax in fig.axes) and fig.get_suptitle() == ""


@pytest.mark.archive
def test_render_draws_the_stored_data_with_the_role_styles(drawn, arrays):
    fig = drawn[0]["fig"]
    ax_a, ax_b, ax_c = fig.axes[:3]
    for ax, name in ((ax_a, "clean"), (ax_b, "noisy")):
        nn = [ln for ln in ax.lines if ln.get_color() == S.ROLE["nn"]["color"] and ln.get_linewidth() == R.NN_LW]
        tr = [ln for ln in ax.lines if ln.get_color() == S.ROLE["truth"]["color"] and ln.get_linestyle() == "-"
              and ln.get_linewidth() == S.ROLE["truth"]["lw"] and len(ln.get_xdata()) > 100]
        assert len(nn) == 1 and len(tr) == 1
        assert nn[0].get_zorder() < tr[0].get_zorder()                 # exact curve on top of the NN
        np.testing.assert_allclose(nn[0].get_ydata(), 1e4 * arrays[f"f_nn_{name}"])
        np.testing.assert_allclose(tr[0].get_ydata(), 1e4 * arrays["f_truth"])
        diamonds = [ln for ln in ax.lines if ln.get_marker() == "D"]
        assert len(diamonds) == 1 and diamonds[0].get_markersize() == S.ROLE["raw_fd"]["ms"]
        zero = [ln for ln in ax.lines if list(ln.get_ydata()) == [0, 0]]
        assert zero and zero[0].get_color() == S.ROLE["zero"]["color"]
    n_in = [len(next(ln for ln in ax.lines if ln.get_marker() == "D").get_xdata()) for ax in (ax_a, ax_b)]
    assert n_in[0] == 60 and n_in[1] == 60 - 41
    fd, nn = ax_c.containers
    for cont, prefix, dx in ((fd, "fd", -R.X_OFFSET), (nn, "nn", R.X_OFFSET)):
        np.testing.assert_allclose(cont.lines[0].get_xdata(), np.arange(4) + dx)
        np.testing.assert_allclose(cont.lines[0].get_ydata(), arrays[f"c_{prefix}_median"])
        seg = np.array(cont.lines[2][0].get_segments())                  # min-max bars
        np.testing.assert_allclose(seg[:, 0, 1], arrays[f"c_{prefix}_min"])
        np.testing.assert_allclose(seg[:, 1, 1], arrays[f"c_{prefix}_max"])
    assert fd.lines[0].get_marker() == "D" and nn.lines[0].get_marker() == "s"
    assert fd.lines[0].get_color() == S.ROLE["raw_fd"]["color"]
    assert nn.lines[0].get_color() == S.ROLE["nn"]["color"]


@pytest.mark.archive
def test_render_uses_only_colours_of_the_style_roles(drawn):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D
    fig = drawn[0]["fig"]
    allowed = {"#000000", "#ffffff"}
    for role in S.ROLE.values():
        for key in ("color", "mec", "mfc", "facecolor", "edgecolor"):
            if isinstance(role.get(key), str) and role[key] != "none":
                allowed.add(to_hex(role[key]))
    used = set()
    for ln in fig.findobj(Line2D):
        if not ln.get_visible():                    # e.g. the (switched-off) grid lines
            continue
        for c in (ln.get_color(), ln.get_markeredgecolor(), ln.get_markerfacecolor()):
            if isinstance(c, str) and c.lower() in ("none", "auto"):
                continue
            used.add(to_hex(c))
    for coll in fig.findobj(LineCollection):
        used |= {to_hex(c) for c in coll.get_colors()}
    assert used and used <= allowed, sorted(used - allowed)
    assert {to_hex(S.ROLE["raw_fd"]["color"]), to_hex(S.ROLE["nn"]["color"])} <= used


@pytest.mark.archive
def test_render_source_is_self_contained_and_free_of_colour_literals():
    path = os.path.join(M.PF, "render", "synth_benchmark.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    code = "\n".join(ln.split("#")[0] for ln in src.splitlines())
    assert not re.search(r"""\b(color|ecolor|facecolor|edgecolor|mec|mfc|c|ec|fc)\s*=\s*["']""", code)
    assert not re.search(r"#[0-9a-fA-F]{6}\b", code)
    for banned in ("tensorflow", "keras", "density_validation", "fig1_stats", "quotes_s", "pub3"):
        assert banned not in code, banned
    assert [ln for ln in src.splitlines() if re.match(r"\s*(import|from)\s+(tensorflow|keras)\b", ln)] == []
