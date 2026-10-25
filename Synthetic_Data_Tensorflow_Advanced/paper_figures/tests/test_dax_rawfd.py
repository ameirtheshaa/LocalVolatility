"""Main Figure 1 (dax_rawfd): cached-vs-recomputed equalities, the headline counts, the inference
record, the numbers registry, and the rendered figure's visual-language rules.

No TensorFlow here: the extraction (which evaluates the frozen network once) is NOT re-run; these
tests check what it wrote against the pinned pub3 caches and recompute everything numpy-only.
"""
import os
import re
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
    assert np.array_equal(arrays["K_curve"], 3600.0 + 5.0 * np.arange(1281))
    idx = np.searchsorted(arrays["K_curve"], arrays["Kq"])
    assert np.array_equal(arrays["K_curve"][idx], arrays["Kq"])
    assert np.allclose(arrays["Cnn_curve"][idx], arrays["Cnn_q"], rtol=1e-6, atol=1e-8)
    assert np.all(np.diff(arrays["Cnn_curve"]) < 1e-9)             # call price falls with strike
    assert meta["curve_range"] == [3600.0, 10000.0]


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


def test_spike_ratios_and_price_fit_ranges(saved):
    _, meta = saved
    r = meta["ranges"]
    assert 2.7 <= r["spike_ratio_min"] < 2.8 and 6.8 < r["spike_ratio_max"] <= 6.9
    assert 2.0 < r["nn_price_rmse_min"] < 2.2 and 3.2 < r["nn_price_rmse_max"] < 3.3
    rep = meta["rep"]
    assert rep["tau"] == M.REP_TAU and (rep["n_quotes"], rep["n_interior"]) == (62, 60)
    assert rep["spike_ratio"] == pytest.approx(rep["max_fA"] / rep["max_f_nn_trained"], rel=1e-12)
    assert (rep["n_neg_raw"], rep["round"]["n_within"], rep["round"]["n_pos_beyond"]) == (15, 30, 30)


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


def test_longest_collinear_stretch_of_quotes(saved):
    arrays, meta = saved
    run = meta["rep"]["longest_run_within"]
    assert run["n_interior"] == 6 and run["n_quotes_collinear"] == 8 and run["span"] == 350.0
    Kq, Cq = arrays["Kq"], arrays["Cq"]
    m = (Kq >= run["K_quote_lo"]) & (Kq <= run["K_quote_hi"])
    assert m.sum() == run["n_quotes_collinear"]
    slope = np.polyfit(Kq[m], Cq[m], 1)                           # quotes lie on a straight line
    assert np.max(np.abs(np.polyval(slope, Kq[m]) - Cq[m])) < 4 * M.EPS_ROUND * 2


# --------------------------------------------------------- provenance / record ----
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


def test_axes_labels_vocabulary_and_no_titles(figure, saved):
    _, meta = saved
    axa, axb = figure.axes
    assert (axa.get_xlabel(), axa.get_ylabel()) == (r"Strike $K$", r"Call price $C(K)$")
    assert (axb.get_xlabel(), axb.get_ylabel()) == (r"Strike $K$", r"Density $f(K)$ ($\times 10^{-4}$)")
    assert axa.get_title() == "" and axb.get_title() == "" and not figure._suptitle
    texts = {t.get_text() for t in figure.findobj(plt.Text)}
    assert {"(a)", "(b)", S.tau_label(M.REP_TAU)} <= texts
    vocab = set(S.LABELS.values())
    for ax in (axa, axb):
        leg = ax.get_legend()
        assert leg is not None
        assert {t.get_text() for t in leg.get_texts()} <= vocab
    assert {t.get_text() for t in axb.get_legend().get_texts()} == {
        S.LABELS["nn_density"], S.LABELS["raw_fd"], S.LABELS["raw_fd_faded"]}
    assert {t.get_text() for t in axa.get_legend().get_texts()} == {
        S.LABELS["market"], S.LABELS["nn_price"]}
    assert S.tau_label(M.REP_TAU) == r"$\tau = 0.373$" and meta["tau_rep"] == M.REP_TAU


def test_panel_b_shows_the_full_spikes_on_a_linear_axis(figure, saved):
    arrays, _ = saved
    axa, axb = figure.axes
    assert axb.get_yscale() == "linear" and axb.get_xscale() == "linear"
    assert axb.get_xlim() == (3400.0, 10200.0) and axa.get_xlim() == (3400.0, 10200.0)
    ymin, ymax = axb.get_ylim()
    assert ymax > 1e4 * arrays["fA"].max() and ymin < 0 < 1e4 * arrays["f_nn"].max() < ymax
    # the shaded spans are exactly the strikes outside the quoted range
    spans = [p for p in axb.patches if p.get_zorder() == 0]
    assert sorted((round(p.get_x()), round(p.get_x() + p.get_width())) for p in spans) \
        == [(3400, 3600), (10000, 10200)]
    n_markers = sum(len(ln.get_xdata()) for ln in axb.lines
                    if ln.get_marker() == "D" and ln.get_linestyle() == "None")
    assert n_markers == arrays["Kq_int"].size == 60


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


def test_render_module_does_not_load_tensorflow():
    code = ("import sys; sys.path.insert(0, %r); import paper_figures.render.dax_rawfd as r; "
            "sys.exit(7 if 'tensorflow' in sys.modules else 0)" % M.ADV)
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-800:] or "TensorFlow was imported"
    src = open(R.__file__, encoding="utf-8").read()
    assert not re.search(r"^\s*(?:import|from)\s+(?:tensorflow|keras)\b", src, re.M)
    assert "load_data" in src and "np.load" not in src               # reads data/ through data_io only
