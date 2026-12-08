"""Main Figure 1 (dax_rawfd): cached-vs-recomputed equalities, the headline counts, the inference
record, the numbers registry, and the rendered figure's visual-language rules.

No TensorFlow here: the extraction (which evaluates the frozen network once) is NOT re-run; these
tests check what it wrote against the pinned pub3 caches and recompute everything numpy-only.  The
extractor's ``--cache-only`` refresh (no TensorFlow, the earlier evaluation kept and re-checked) is
exercised too: it must reproduce the saved files byte for byte and refuse a stale or tampered evaluation.
"""
import json
import os
import re
import shutil
import subprocess
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.collections import Collection                       # noqa: E402
from matplotlib.colors import to_hex, to_rgba                       # noqa: E402
from matplotlib.lines import Line2D                                 # noqa: E402
from matplotlib.patches import Patch                                # noqa: E402
from PIL import Image                                               # noqa: E402

from paper_figures import data_io as D                              # noqa: E402
from paper_figures import manifest as M                             # noqa: E402
from paper_figures import style as S                                # noqa: E402
from paper_figures.extract import dax_rawfd as X                    # noqa: E402
from paper_figures.pfnumbers import dax_rawfd as N                  # noqa: E402
from paper_figures.render import dax_rawfd as R                     # noqa: E402


# Archive split: the data tests (they read data/dax_rawfd.* only) and the render tests carry
# @pytest.mark.archive.  Every test that calls the extract (load_cache, analyse, _load_derivs, build,
# run_inference), reads its source or reads the repository (pub3 stats, density_validation,
# forward_test, the model directory) stays unmarked: dax_rawfd is not an archive command.

KEY = "dax_rawfd"
I_REP = M.TAUS.index(M.REP_TAU)


@pytest.fixture(scope="module")
def saved():
    return D.load_data(KEY)


@pytest.fixture(scope="module")
def cache():
    return X.load_cache()


@pytest.fixture(scope="module")
def recomputed(cache):
    arrays, stats = cache
    return X.analyse(arrays, stats, X._load_derivs())      # asserts against the cache internally


@pytest.fixture(autouse=True)
def _style():
    S.use()
    yield
    plt.close("all")


def _same(got, want, where="meta"):
    """Recursive equality: exact for ints / strings, rel 1e-12 for floats."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), f"{where}: keys differ"
        for k in want:
            _same(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, (list, tuple)):
        assert len(got) == len(want), f"{where}: length differs"
        for i, (g, w) in enumerate(zip(got, want)):
            _same(g, w, f"{where}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=1e-12, abs=0), where
    else:
        assert got == want, where


def _resolve(meta, path):
    cur = meta
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


# ------------------------------------------------------- cached vs recomputed ----
def test_saved_numbers_equal_the_recomputation_from_the_pinned_cache(saved, recomputed):
    _, meta = saved
    for block in ("per_tau", "pooled", "ranges", "rep", "sensitivity"):
        _same(meta[block], recomputed[block], block)
    assert meta["i_rep"] == recomputed["i_rep"] == I_REP


def test_saved_arrays_are_the_cached_arrays(saved, cache):
    arrays, meta = saved
    z, _stats = cache
    i = I_REP
    for name, key in (("Kq", f"Kq_{i}"), ("Cq", f"Cq_{i}"), ("Kq_int", f"Kq_int_{i}"),
                      ("fA", f"fA_{i}"), ("bound", f"bound_{i}")):
        assert np.array_equal(arrays[name], z[key]), name
    assert arrays["within"].dtype == np.int8
    assert np.array_equal(arrays["within"].astype(bool), np.abs(z[f"fA_{i}"]) <= z[f"bound_{i}"])
    # the density window [3400, 10200] of the cached grid, unscaled
    Kg, fB = z["K_grid"], z[f"fB_grid_{i}"]
    win = (Kg >= 3400.0) & (Kg <= 10200.0)
    assert arrays["K_f"].size == 2721 and arrays["K_f"][0] == 3400.0 and arrays["K_f"][-1] == 10200.0
    assert np.array_equal(arrays["K_f"], Kg[win]) and np.array_equal(arrays["f_nn"], fB[win])
    # the NN price at the quotes reproduces the cache; the dense curve is the 5-point grid
    assert np.allclose(arrays["Cnn_q"], z[f"C_nn_at_quotes_{i}"], rtol=1e-6, atol=0)
    assert arrays["K_curve"].size == 1281
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(arrays["K_curve"], 3600.0 + 5.0 * np.arange(1281), rtol=1e-14, atol=1e-15)
    idx = np.searchsorted(arrays["K_curve"], arrays["Kq"])
    assert np.array_equal(arrays["K_curve"][idx], arrays["Kq"])
    assert np.allclose(arrays["Cnn_curve"][idx], arrays["Cnn_q"], rtol=1e-6, atol=1e-8)
    assert np.all(np.diff(arrays["Cnn_curve"]) < 1e-9)             # call price falls with strike
    assert meta["curve_range"] == [3600.0, 10000.0]


@pytest.mark.archive
def test_price_curve_and_density_are_one_surface(saved):
    arrays, meta = saved
    K, C = arrays["K_curve"], arrays["Cnn_curve"]
    n = 10                                                          # step 50 = 10 curve steps of 5
    fd = np.exp(M.R * M.REP_TAU) * (C[2 * n:] - 2.0 * C[n:-n] + C[:-2 * n]) / 50.0 ** 2
    idx = np.searchsorted(arrays["K_f"], K[n:-n])
    assert np.array_equal(arrays["K_f"][idx], K[n:-n])
    in_box = (arrays["K_f"] >= 3600.0) & (arrays["K_f"] <= 10000.0)
    diff = np.abs(fd - arrays["f_nn"][idx]) / arrays["f_nn"][in_box].max()
    rec = meta["inference"]["curve_vs_density"]
    assert rec["h"] == 50.0 and rec["n_points"] == diff.size
    assert diff.mean() == pytest.approx(rec["mean"], rel=1e-9) and diff.max() == pytest.approx(rec["max"], rel=1e-9)
    assert rec["mean"] < 1e-3 <= rec["tolerance_mean"] and rec["max"] < 1e-2 <= rec["tolerance_max"]


def test_raw_second_differences_and_bounds_recomputed_from_the_quotes(saved):
    arrays, _ = saved
    DV = X._load_derivs()
    Ki, d2 = DV.second_diff_nonuniform(arrays["Kq"], arrays["Cq"])
    fA = DV.density_from_d2(d2, M.R, M.REP_TAU)
    assert np.array_equal(Ki, arrays["Kq_int"])
    assert np.allclose(fA, arrays["fA"], rtol=1e-10, atol=0)
    for eps in (M.EPS_ROUND, M.EPS_ROUND_CONSERVATIVE):
        b = DV.rounding_bound(arrays["Kq"], eps) * np.exp(M.R * M.REP_TAU)
        if eps == M.EPS_ROUND:
            assert np.allclose(b, arrays["bound"], rtol=1e-10, atol=0)
        assert np.sum(np.abs(fA) <= b) + np.sum(fA > b) + np.sum(fA < -b) == fA.size


# ---------------------------------------------------------------- the counts ----
@pytest.mark.archive
def test_headline_counts(saved):
    _, meta = saved
    p = meta["pooled"]
    assert (p["n_neg_raw"], p["n_interior"]) == (36, 207) and p["n_interior"] == M.N_INTERIOR
    assert p["round"]["n_neg_beyond"] == 0 and p["conservative"]["n_neg_beyond"] == 0
    assert (p["round"]["n_within"], p["conservative"]["n_within"]) == (97, 98)
    assert p["round"]["n_pos_beyond"] == 110 and p["conservative"]["n_pos_beyond"] == 109
    assert meta["eps"] == {"round": M.EPS_ROUND, "conservative": M.EPS_ROUND_CONSERVATIVE}
    for name in ("round", "conservative"):
        assert (p[name]["n_within"] + p[name]["n_neg_beyond"] + p[name]["n_pos_beyond"]
                == p["n_interior"])
    # the per-maturity entries add up to the pooled counts, and every negative value is within precision
    for key in ("n_interior", "n_neg_raw"):
        assert sum(t[key] for t in meta["per_tau"]) == p[key]
    for t in meta["per_tau"]:
        assert t["round"]["n_neg_beyond"] == 0 and t["n_neg_raw"] <= t["round"]["n_within"]


@pytest.mark.archive
def test_spike_ratios_and_price_fit_ranges(saved):
    _, meta = saved
    r = meta["ranges"]
    assert 2.7 <= r["spike_ratio_min"] < 2.8 and 6.8 < r["spike_ratio_max"] <= 6.9
    assert 2.0 < r["nn_price_rmse_min"] < 2.2 and 3.2 < r["nn_price_rmse_max"] < 3.3
    rep = meta["rep"]
    assert rep["tau"] == M.REP_TAU and (rep["n_quotes"], rep["n_interior"]) == (62, 60)
    assert rep["spike_ratio"] == pytest.approx(rep["max_fA"] / rep["max_f_nn_trained"], rel=1e-12)
    assert (rep["n_neg_raw"], rep["round"]["n_within"], rep["round"]["n_pos_beyond"]) == (15, 30, 30)


@pytest.mark.archive
def test_nn_negativity_is_counted_per_region(saved):
    _, meta = saved
    for t in meta["per_tau"]:
        nn = t["nn_neg"]
        assert nn["quoted"]["n_neg"] == 0 and nn["trained"]["n_neg"] == 0     # inside the box: none
        assert nn["quoted"]["min_f"] > 0 and nn["trained"]["min_f"] > 0
        assert (nn["quoted"]["K_lo"], nn["quoted"]["K_hi"]) == M.QUOTED_RANGE[t["tau"]]
        assert (nn["trained"]["K_lo"], nn["trained"]["K_hi"]) == M.TRAINED_RANGE
        assert nn["extrapolated"]["n_neg"] > 0 and nn["extrapolated"]["min_f"] < 0
        assert nn["trained"]["n_pts"] + nn["extrapolated"]["n_pts"] == 5961
    assert 9.0 < meta["ranges"]["nn_neg_extrap_pct_min"] < 9.5
    assert 12.5 < meta["ranges"]["nn_neg_extrap_pct_max"] < 13.0


@pytest.mark.archive
def test_sensitivity_block_at_the_plotted_maturity(saved):
    _, meta = saved
    s = meta["sensitivity"]["rep"]
    assert s["tau"] == M.REP_TAU and (s["h1"], s["h2"]) == (50.0, 50.0)
    assert abs(s["K_atm"] - s["forward"]) <= 25.0                 # the interior strike nearest F
    assert s["shift"] == pytest.approx(np.exp(M.R * M.REP_TAU) * 2.0 / (50.0 * 50.0), rel=1e-12)
    assert 8.0e-4 < s["shift"] < 8.2e-4 and 5.7e-4 < s["peak"] < 5.8e-4
    assert s["ratio"] == pytest.approx(s["shift"] / s["peak"], rel=1e-12)
    assert 1.40 < s["ratio"] < 1.42
    per = meta["sensitivity"]["per_tau"]
    assert [p["tau"] for p in per] == list(M.TAUS) and per[I_REP] == s
    assert all(p["ratio"] > 0 for p in per)
    assert min(p["ratio"] for p in per) < 1.0 < max(p["ratio"] for p in per)   # so: tau = 0.373 only
    assert meta["sensitivity_delta_index_points"] == 1.0


@pytest.mark.archive
def test_longest_collinear_stretch_of_quotes(saved):
    arrays, meta = saved
    run = meta["rep"]["longest_run_within"]
    assert run["n_interior"] == 6 and run["n_quotes_collinear"] == 8 and run["span"] == 350.0
    Kq, Cq = arrays["Kq"], arrays["Cq"]
    m = (Kq >= run["K_quote_lo"]) & (Kq <= run["K_quote_hi"])
    assert m.sum() == run["n_quotes_collinear"]
    slope = np.polyfit(Kq[m], Cq[m], 1)                           # quotes lie on a straight line
    dev = float(np.max(np.abs(np.polyval(slope, Kq[m]) - Cq[m])))
    assert dev == pytest.approx(run["max_dev_from_line"], rel=1e-9) and dev < 4 * M.EPS_ROUND * 2
    assert run["n_exact_zero"] == 0 and meta["rep"]["longest_run_within"] == meta["per_tau"][I_REP]["longest_run_within"]


def test_collinear_runs_are_straight_to_within_the_reporting_resolution_not_exactly(saved, cache):
    """R2 wording: "collinear to within rounding" -- no second difference in a run is exactly zero, and
    every quote stays within the half reporting step of the least-squares line through the run."""
    _, meta = saved
    z, _ = cache
    for i, t in enumerate(meta["per_tau"]):
        run = t["longest_run_within"]
        Kq, Cq = z[f"Kq_{i}"], z[f"Cq_{i}"]
        m = (Kq >= run["K_quote_lo"]) & (Kq <= run["K_quote_hi"])
        assert m.sum() == run["n_quotes_collinear"] == run["n_interior"] + 2
        dev = float(np.max(np.abs(np.polyval(np.polyfit(Kq[m], Cq[m], 1), Kq[m]) - Cq[m])))
        assert dev == pytest.approx(run["max_dev_from_line"], rel=1e-9)
        assert 0.0 < dev < M.EPS_ROUND                          # below the half reporting step, but not zero
        assert run["n_exact_zero"] == 0
    assert dict((e["macro"], e["fmt"]) for e in N.ENTRIES)["PFDaxRunDev"] == "{:.4f}"
    assert _resolve(meta, "rep.longest_run_within.max_dev_from_line") == meta["per_tau"][I_REP]["longest_run_within"]["max_dev_from_line"]


# --------------------------------------------------------- provenance / record ----
@pytest.mark.archive
def test_inference_record_exists_and_passed(saved):
    _, meta = saved
    inf = meta["inference"]
    assert inf["performed"] is True and inf["passed"] is True
    assert inf["model"] == "nbexpk7" and inf["tau"] == M.REP_TAU
    assert (inf["K_first"], inf["K_last"], inf["K_step"], inf["n_points"]) == (3600.0, 10000.0, 5.0, 1281)
    assert inf["n_quotes_checked"] == 62
    assert inf["tolerance_rel"] == 1e-6 and inf["max_rel_diff_at_quotes"] <= 1e-6
    assert inf["cached_quotes_equal_csv_quotes"] is True
    assert inf["model_integrity_before"]["nbexpk7"]["status"] == "ok"
    assert inf["model_integrity_after"]["nbexpk7"]["status"] == "ok"
    assert inf["model_integrity_before"] == inf["model_integrity_after"]
    assert inf["pinned_caches_verified"] >= 3 and inf["tensorflow_version"]
    assert "never fitted" in inf["training"]


def test_sources_block_is_complete_and_hashes_match_the_files(saved):
    _, meta = saved
    src = meta["sources"]
    assert {"fig2_data", "fig2_stats", "derivs", "d2surface", "model_phi", "quotes_csv"} <= set(src)
    n_checked = 0
    for name, rec in src.items():
        assert set(rec) >= {"path", "sha256", "role"} and re.fullmatch(r"[0-9a-f]{64}", rec["sha256"])
        path = os.path.normpath(os.path.join(M.W0, rec["path"]))
        assert not os.path.isabs(rec["path"])
        if os.path.isfile(path):                                  # model / csv live in the main checkout
            assert D.sha256(path) == rec["sha256"], name
            n_checked += 1
    assert n_checked >= 6                                          # every in-worktree source, at least
    assert meta["derived"] and "K_curve, Cnn_curve" in meta["derived"]
    assert meta["verified_against_cache"]


def test_extract_module_never_trains_and_imports_tensorflow_lazily():
    src = open(X.__file__, encoding="utf-8").read()
    assert not re.search(r"^(?:import|from)\s+(?:tensorflow|keras)\b", src, re.M)   # not at module level


# ------------------------------------------------------------ numbers registry ----
@pytest.mark.archive
def test_numbers_registry_resolves_against_the_saved_meta(saved):
    _, meta = saved
    macros = [e["macro"] for e in N.ENTRIES]
    assert len(macros) == len(set(macros)) > 30
    for e in N.ENTRIES:
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e["macro"]
        assert e["desc"] and set(e) == {"macro", "path", "fmt", "desc"}
        value = _resolve(meta, e["path"])
        if e["fmt"].startswith("sci"):
            assert isinstance(value, float) and value != 0
        else:
            e["fmt"].format(value)                                  # raises on a bad spec / wrong type
    by = {e["macro"]: _resolve(meta, e["path"]) for e in N.ENTRIES}
    assert (by["PFDaxNegRaw"], by["PFDaxInterior"], by["PFDaxNegBeyond"], by["PFDaxWithin"]) \
        == (36, 207, 0, 97)


# -------------------------------------------------------------------- render ----
@pytest.fixture(scope="module")
def figure(saved):
    S.use()
    arrays, meta = saved
    fig = R.draw(arrays, meta)
    yield fig
    plt.close(fig)


@pytest.mark.archive
def test_axes_labels_vocabulary_and_no_titles(figure, saved):
    _, meta = saved
    axa, axb = figure.axes
    assert (axa.get_xlabel(), axa.get_ylabel()) == (r"Strike $K$", r"Call price $C(K)$")
    assert (axb.get_xlabel(), axb.get_ylabel()) == (r"Strike $K$", r"Density $f(K)$ ($\times 10^{-4}$)")
    assert axa.get_title() == "" and axb.get_title() == "" and not figure._suptitle
    texts = {t.get_text() for t in figure.findobj(plt.Text)}
    assert {"(a)", "(b)", S.tau_label(M.REP_TAU)} <= texts
    assert axa.get_legend() is not None and axb.get_legend() is not None
    # redesign 2026-11-02: two short legends, one name per drawn object; the strings are constants of the renderer, not style.LABELS entries
    legend_a = [t.get_text() for t in axa.get_legend().get_texts()]
    assert legend_a == ["Market", "NN fit"] and (R.LABEL_MARKET, R.LABEL_NN_FIT) == tuple(legend_a)    # redesign 2026-11-02: was "Reported prices" and the NN price label
    legend_b = [t.get_text() for t in axb.get_legend().get_texts()]
    assert legend_b == ["NN", "Finite difference"] and (R.LABEL_NN, R.LABEL_FD) == tuple(legend_b)    # redesign 2026-11-02: was three entries, the third a faded sub-entry
    shown = " ".join(legend_b + [t.get_text() for t in axa.get_legend().get_texts()])
    assert "autodiff" not in shown and "precision" not in shown and "automatic" not in shown
    assert all("\n" not in t for t in legend_b)                                   # every entry fits on one line
    assert S.tau_label(M.REP_TAU) == r"$\tau = 0.373$" and meta["tau_rep"] == M.REP_TAU


def _legend_hits(fig, ax, pad_px=2.0):
    """What the VISIBLE parts of the legend (its texts and its handle samples, each padded by pad_px; the
    frame is off) touch: lines (segments / markers), filled areas, free texts of the axes."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    leg = ax.get_legend()
    boxes = []
    for el in list(leg.get_texts()) + list(leg.legend_handles):
        eb = el.get_window_extent(rend)
        boxes.append(Bbox.from_extents(eb.x0 - pad_px, eb.y0 - pad_px, eb.x1 + pad_px, eb.y1 + pad_px))
    px_per_pt = fig.dpi / 72.0
    hits = []
    for ln in ax.lines:
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if not ln.get_visible() or x.size == 0:
            continue
        xy = ln.get_transform().transform(np.column_stack([x, y]))
        if ln.get_linestyle() == "None":                               # markers: a disc around every point
            r = (ln.get_markersize() + ln.get_markeredgewidth()) / 2.0 * px_per_pt
            touching = False
            for box in boxes:
                dx = np.maximum(np.maximum(box.x0 - xy[:, 0], xy[:, 0] - box.x1), 0.0)
                dy = np.maximum(np.maximum(box.y0 - xy[:, 1], xy[:, 1] - box.y1), 0.0)
                touching = touching or bool((np.hypot(dx, dy) <= r).any())
        else:                                                         # lines: 25 samples per segment
            dense = np.vstack([np.linspace(a, b, 25) for a, b in zip(xy[:-1], xy[1:])]) if len(xy) > 1 else xy
            touching = any(bool(((dense[:, 0] >= b.x0) & (dense[:, 0] <= b.x1)
                                 & (dense[:, 1] >= b.y0) & (dense[:, 1] <= b.y1)).any()) for b in boxes)
        if touching:
            hits.append(ln.get_label())
    for coll in ax.collections:
        if any(coll.get_transform().transform_path(p).intersects_bbox(box, filled=True)
               for p in coll.get_paths() for box in boxes):
            hits.append("filled area")
    hits += [t.get_text() for t in ax.texts if any(t.get_window_extent(rend).overlaps(b) for b in boxes)]
    return hits


@pytest.mark.archive
def test_each_legend_overlaps_nothing_and_stays_inside_the_quoted_range(figure):
    axa, axb = figure.axes
    assert _legend_hits(figure, axa) == [] and _legend_hits(figure, axb) == []
    inv = axb.transData.inverted()
    for ax in (axa, axb):                                              # redesign 2026-11-02: the box ends at the last quoted strike (the shaded strip is gone)
        bb = ax.get_legend().get_window_extent(figure.canvas.get_renderer())
        assert inv.transform([[bb.x1, bb.y1]])[0][0] <= M.QUOTED_RANGE[M.REP_TAU][1] + 1e-9


@pytest.mark.archive
def test_panel_b_shows_the_full_spikes_on_a_linear_axis(figure, saved):
    arrays, _ = saved
    axa, axb = figure.axes
    assert axb.get_yscale() == "linear" and axb.get_xscale() == "linear"
    assert axb.get_xlim() == (3400.0, 10200.0) and axa.get_xlim() == (3400.0, 10200.0)
    ymin, ymax = axb.get_ylim()
    assert ymax > 1e4 * arrays["fA"].max() and ymin < 0 < 1e4 * arrays["f_nn"].max() < ymax
    # redesign 2026-11-02: no shaded span outside the quoted strikes any more
    spans = [p for p in axb.patches if p.get_zorder() == 0]
    assert spans == []                                                           # redesign 2026-11-02: was exactly [(3400, 3600), (10000, 10200)]
    n_markers = sum(len(ln.get_xdata()) for ln in axb.lines
                    if ln.get_marker() == "D" and ln.get_linestyle() == "None")
    assert n_markers == arrays["Kq_int"].size == 60


@pytest.mark.archive                                                                 # redesign 2026-11-02: archive test like the other render tests
def test_one_question_two_short_legends_and_no_explanatory_text(figure, saved):    # redesign 2026-11-02: new test, pins the brief
    arrays, meta = saved                                                           # redesign 2026-11-02: the saved data
    q_lo, q_hi = meta["quoted_range"]                                              # redesign 2026-11-02: the quoted strikes at tau = 0.373
    axa, axb = figure.axes                                                         # redesign 2026-11-02: panels (a) and (b)
    drawn = " ".join(t.get_text() for t in figure.findobj(plt.Text)).lower()       # redesign 2026-11-02: every string drawn in the figure
    assert not any(w in drawn for w in ("round", "bound", "within"))               # redesign 2026-11-02: no rounding-bound wording in the plot
    free = sorted(t.get_text() for ax in figure.axes for t in ax.texts)            # redesign 2026-11-02: free texts of both axes
    assert free == sorted(["(a)", "(b)", S.tau_label(M.REP_TAU)])                  # redesign 2026-11-02: the panel labels and the tau tag, nothing else
    assert not any(ax.patches or ax.collections for ax in figure.axes)             # redesign 2026-11-02: no shaded regions or other filled areas
    assert axa.get_legend_handles_labels()[1] == ["Market", "NN fit"]              # redesign 2026-11-02: the only labelled artists of (a)
    assert axb.get_legend_handles_labels()[1] == ["NN", "Finite difference"]       # redesign 2026-11-02: the only labelled artists of (b)
    figure.canvas.draw()                                                           # redesign 2026-11-02: lay out the legends
    for ax in (axa, axb):                                                          # redesign 2026-11-02: each legend sits inside its axes
        lb, ab = ax.get_legend().get_window_extent(figure.canvas.get_renderer()), ax.get_window_extent()    # redesign 2026-11-02: legend box, axes box
        assert ab.x0 <= lb.x0 and lb.x1 <= ab.x1 and ab.y0 <= lb.y0 and lb.y1 <= ab.y1                      # redesign 2026-11-02: inside on all four sides
    diamonds = [ln for ln in axb.lines if ln.get_marker() == "D"]                  # redesign 2026-11-02: both diamond lines of (b)
    lighter = [ln for ln in diamonds if ln.get_alpha() is not None]                # redesign 2026-11-02: the lighter one
    assert len(diamonds) == 2 and len(lighter) == 1 and lighter[0].get_alpha() < 1.0    # redesign 2026-11-02: one lighter line, the other in full colour
    assert lighter[0].get_label().startswith("_")                                  # redesign 2026-11-02: the lighter diamonds have no legend entry
    within = arrays["within"].astype(bool)                                         # redesign 2026-11-02: second differences within the rounding bound of zero
    assert np.array_equal(lighter[0].get_xdata(), arrays["Kq_int"][within])        # redesign 2026-11-02: they stay drawn, at exactly those strikes
    nn = [ln for ln in axb.lines if to_hex(ln.get_color()) == to_hex(S.ROLE["nn"]["color"])]    # redesign 2026-11-02: the solid piece and the two ends of the NN density
    ends = sorted((ln for ln in nn if ln.get_label().startswith("_")), key=lambda ln: ln.get_xdata()[0])    # redesign 2026-11-02: the ends have no legend entry
    assert len(nn) == 3 and len(ends) == 2 and all(ln.get_linestyle() != "-" for ln in ends)    # redesign 2026-11-02: two dotted ends
    assert (ends[0].get_xdata()[-1], ends[1].get_xdata()[0]) == (q_lo, q_hi)       # redesign 2026-11-02: they run outside the quoted strikes


@pytest.mark.archive
def test_only_role_colours_and_no_open_markers(figure):
    keys = ("color", "mec", "mfc", "facecolor", "edgecolor")
    allowed = {"#000000", "#ffffff"}
    for spec in S.ROLE.values():
        allowed |= {to_hex(spec[k]) for k in keys if isinstance(spec.get(k), str) and spec[k] != "none"}
    used = set()
    for ln in figure.findobj(Line2D):
        if not ln.get_visible():                                    # e.g. the (switched-off) grid lines
            continue
        for c in (ln.get_color(), ln.get_markerfacecolor(), ln.get_markeredgecolor()):
            if isinstance(c, str) and c.lower() in ("none", "auto"):
                continue
            rgba = to_rgba(c)
            if rgba[3] > 0:
                used.add(to_hex(rgba[:3]))
        if ln.get_marker() not in (None, "None", "", " ") and not isinstance(ln.get_marker(), int):
            assert to_hex(ln.get_markerfacecolor()) != "#ffffff"       # open markers are for A1 only
    frames = {id(ax.get_legend().get_frame()) for ax in figure.axes if ax.get_legend()}   # not drawn
    for art in figure.findobj(Patch) + figure.findobj(Collection):
        if id(art) in frames or not art.get_visible():
            continue
        for c in np.atleast_2d(art.get_facecolor()).tolist() + np.atleast_2d(art.get_edgecolor()).tolist():
            if len(c) >= 4 and c[3] > 0:
                used.add(to_hex(c[:3]))
    assert used <= allowed, sorted(used - allowed)


@pytest.mark.archive
def test_render_writes_pdf_and_png_at_the_manifest_size(tmp_path):
    pdf, png = R.render(out_root=tmp_path)
    assert os.path.basename(pdf) == "F1_dax_rawfd.pdf" and os.path.basename(png) == "F1_dax_rawfd.png"
    assert os.path.isfile(pdf) and os.path.getsize(pdf) > 5000
    w, h = M.size(KEY)
    assert (w, h) == (7.0, 2.7)
    assert Image.open(png).size == (round(w * S.PNG_DPI), round(h * S.PNG_DPI)) == (4200, 1620)
    pdf2, png2 = R.render(out_root=tmp_path / "again")              # byte-identical re-render
    assert open(pdf, "rb").read() == open(pdf2, "rb").read()
    assert open(png, "rb").read() == open(png2, "rb").read()


@pytest.mark.archive
def test_render_module_does_not_load_tensorflow():
    code = ("import sys; sys.path.insert(0, %r); import paper_figures.render.dax_rawfd as r; "
            "sys.exit(7 if 'tensorflow' in sys.modules else 0)" % M.ADV)
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-800:] or "TensorFlow was imported"
    src = open(R.__file__, encoding="utf-8").read()
    assert not re.search(r"^\s*(?:import|from)\s+(?:tensorflow|keras)\b", src, re.M)
    assert "load_data" in src and "np.load" not in src               # reads data/ through data_io only


# ===================================================================== revision round R2 ====
@pytest.mark.archive
def test_per_maturity_counts_for_the_caption(saved):
    """33 of 56 at tau = 0.123 ... 6 of 31 at tau = 0.871, and the macros that quote them."""
    _, meta = saved
    got = [(t["round"]["n_within"], t["n_interior"]) for t in meta["per_tau"]]
    assert got == [(33, 56), (17, 29), (30, 60), (11, 31), (6, 31)]
    assert sum(w for w, _ in got) == meta["pooled"]["round"]["n_within"] == 97
    assert sum(n for _, n in got) == meta["pooled"]["n_interior"] == M.N_INTERIOR
    by = {e["macro"]: _resolve(meta, e["path"]) for e in N.ENTRIES}
    fmt = {e["macro"]: e["fmt"] for e in N.ENTRIES}
    assert [by[f"PFDaxWithin{L}"] for L in "ABDE"] == [33, 17, 11, 6]
    assert [by[f"PFDaxInterior{L}"] for L in "ABDE"] == [56, 29, 31, 31]
    assert (by["PFDaxWithinRep"], by["PFDaxInteriorRep"]) == (30, 60)         # tau = 0.373 already existed
    assert all(fmt[f"PFDaxWithin{L}"] == fmt[f"PFDaxInterior{L}"] == "{:d}" for L in "ABDE")
    assert not any(m in by for m in ("PFDaxWithinC", "PFDaxInteriorC"))       # C is the Rep macros


def test_plotted_maturity_has_the_lowest_price_misfit_and_the_widest_range(saved, cache, recomputed):
    """The caption says "the lowest of the five maturities" and "the widest quoted strike range"."""
    _, meta = saved
    z, _ = cache
    rmse = [float(np.sqrt(np.mean((z[f"C_nn_at_quotes_{i}"] - z[f"Cq_{i}"]) ** 2))) for i in range(5)]
    width = [float(z[f"Kq_{i}"].max() - z[f"Kq_{i}"].min()) for i in range(5)]
    assert rmse[I_REP] == min(rmse) and sorted(rmse)[0] < sorted(rmse)[1]                  # strictly lowest
    assert width[I_REP] == max(width) and sorted(width)[-1] > sorted(width)[-2]            # strictly widest
    assert meta["rmse_rep_is_lowest"] is True and recomputed["rmse_rep_is_lowest"] is True
    assert meta["rep_is_widest_quoted_range"] is True and recomputed["rep_is_widest_quoted_range"] is True
    assert [t["nn_price_rmse"] for t in meta["per_tau"]] == pytest.approx(rmse, rel=1e-12)
    assert [t["quoted_width"] for t in meta["per_tau"]] == width == [4600.0, 2200.0, 6400.0, 4400.0, 5400.0]
    assert width == [M.QUOTED_RANGE[t][1] - M.QUOTED_RANGE[t][0] for t in M.TAUS]         # the manifest agrees
    assert meta["rep"]["quoted_width"] == 6400.0 and meta["rep"]["nn_price_rmse"] == pytest.approx(2.0851, abs=5e-5)


def test_the_rmse_flag_is_computed_not_asserted(cache):
    """Make the plotted maturity's price fit much worse (cache and statistics changed consistently):
    the flag flips, so it is a computed fact about the five RMSEs."""
    arrays, stats = cache
    mutated, stats2 = dict(arrays), json.loads(json.dumps(stats))
    mutated[f"C_nn_at_quotes_{I_REP}"] = arrays[f"C_nn_at_quotes_{I_REP}"] + 50.0
    stats2["per_maturity"][I_REP]["nn_price_rmse"] = float(
        np.sqrt(np.mean((mutated[f"C_nn_at_quotes_{I_REP}"] - arrays[f"Cq_{I_REP}"]) ** 2)))
    res = X.analyse(mutated, stats2, X._load_derivs())
    assert res["rmse_rep_is_lowest"] is False and res["rep"]["nn_price_rmse"] > 40.0
    assert res["rep_is_widest_quoted_range"] is True                          # the width does not depend on the fit


@pytest.fixture()
def saved_copy(tmp_path):
    """A private copy of data/dax_rawfd.{npz,json} that the test may damage; DATA_DIR points at it."""
    arrays, meta = D.load_data(KEY)
    return tmp_path, arrays, meta


def test_cache_only_refresh_writes_the_saved_files_byte_for_byte(tmp_path):
    arrays, meta = X.build(cache_only=True)
    D.save_data(KEY, arrays, meta, data_dir=tmp_path)
    for ext in ("npz", "json"):
        assert open(tmp_path / f"{KEY}.{ext}", "rb").read() == open(os.path.join(M.DATA_DIR, f"{KEY}.{ext}"), "rb").read(), ext


def test_cache_only_refresh_never_imports_tensorflow():
    code = ("import sys; sys.path.insert(0, %r); import paper_figures.extract.dax_rawfd as X; "
            "X.build(cache_only=True); "
            "sys.exit(7 if ('tensorflow' in sys.modules or 'keras' in sys.modules) else 0)" % M.ADV)
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-800:] or "TensorFlow was imported by the cache-only refresh"


@pytest.mark.parametrize("what", ["model_hash", "script_hash", "not_passed", "other_model", "curve", "density_check"])
def test_cache_only_refuses_a_stale_or_tampered_evaluation(what, saved_copy, monkeypatch):
    tmp_path, arrays, meta = saved_copy
    flip = lambda h: ("0" if h[0] != "0" else "1") + h[1:]                      # noqa: E731
    if what == "model_hash":
        meta["sources"]["model_phi"]["sha256"] = flip(meta["sources"]["model_phi"]["sha256"])
    elif what == "script_hash":
        meta["sources"]["d2surface"]["sha256"] = flip(meta["sources"]["d2surface"]["sha256"])
    elif what == "not_passed":
        meta["inference"]["passed"] = False
    elif what == "other_model":
        meta["inference"]["model"] = "nbexpk8"
    elif what == "curve":
        arrays["Cnn_curve"] = arrays["Cnn_curve"] * 1.01                          # no longer the quote-strike prices
    else:
        meta["inference"]["curve_vs_density"]["mean"] = 0.5 * meta["inference"]["curve_vs_density"]["mean"]
    D.save_data(KEY, arrays, meta, data_dir=tmp_path)
    monkeypatch.setattr(M, "DATA_DIR", str(tmp_path))
    with pytest.raises(AssertionError):
        X.build(cache_only=True)


def test_cache_only_needs_an_earlier_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DATA_DIR", str(tmp_path))                              # an empty data directory
    with pytest.raises(RuntimeError, match="earlier full extraction"):
        X.build(cache_only=True)


@pytest.mark.filterwarnings("ignore:Pandas requires version")
def test_full_run_path_agrees_with_the_kept_record_when_the_network_is_a_stub(monkeypatch, saved, cache):
    """The full (TensorFlow) path cannot run in the test suite, so exercise its code with a stub network that
    returns the saved prices: the record it builds must equal the one kept in the data file, which is what
    --cache-only carries over (so a full re-run writes the same inference record)."""
    import types
    import pandas as pd
    arrays, meta = saved
    z, _ = cache
    if not os.path.isdir(os.path.join(M.FWD_MODELS, "nbexpk7")):
        pytest.skip("the frozen model directory is not on this machine")
    d2, ft, tf = (types.ModuleType(n) for n in ("d2surface", "forward_test", "tensorflow"))
    d2.DAY, tf.__version__ = "7aug", "stub"
    ft.DAYS = {"7aug": {"csv": X.CSV_NAME, "model": X.MODEL_NAME}}
    d2.load = lambda: ("phi", "eta", M.S0, 0.871, list(M.TAUS))
    d2.call_nn = lambda phi, S0, Tmax, T, K: (arrays["Cnn_curve"] if np.size(K) == arrays["Cnn_curve"].size
                                              else arrays["Cnn_q"]).copy()
    quotes = pd.DataFrame({"T": [M.REP_TAU] * arrays["Kq"].size, "K": arrays["Kq"], "P": arrays["Cq"]})
    ft.load_quotes = lambda day: quotes
    for name, mod in (("d2surface", d2), ("forward_test", ft), ("tensorflow", tf)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sys, "path", list(sys.path))                       # undo the sys.path.insert
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    for var in ("FWD_MODELS", "FWD_DATA", "TF_CPP_MIN_LOG_LEVEL"):
        monkeypatch.setenv(var, os.environ.get(var, "3" if var.startswith("TF") else ""))
    K_curve, C_curve, C_q, record = X.run_inference(z, I_REP)
    assert np.array_equal(K_curve, arrays["K_curve"]) and np.array_equal(C_curve, arrays["Cnn_curve"])
    kept = meta["inference"]
    assert record["tensorflow_version"] == "stub" and record["passed"] is True
    for key, value in record.items():
        if key != "tensorflow_version":
            _same(value, kept[key], f"inference.{key}")
    assert set(kept) - set(record) == {"model_integrity_before", "model_integrity_after", "model_integrity_note",
                                       "pinned_caches_verified", "cache_inputs_screened_for_placeholders"}
