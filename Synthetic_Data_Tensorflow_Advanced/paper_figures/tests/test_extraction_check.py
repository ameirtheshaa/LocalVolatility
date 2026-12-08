"""Appendix A2 (extraction_check): slopes refit with numpy, h*, the band, the diagnostics table, the
numbers registry, and the rendered figure's rules.  Pure numpy: no TensorFlow, nothing is re-evaluated.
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
from paper_figures.extract import extraction_check as X             # noqa: E402
from paper_figures.pfnumbers import extraction_check as N           # noqa: E402
from paper_figures.render import extraction_check as R              # noqa: E402


# Archive split: the data tests (data/extraction_check.* only) and the render tests carry
# @pytest.mark.archive.  Every test that calls the extract (load_cache, analyse, fit_loglog_slope,
# atm_quote_spacing), reads its source or hashes repository files stays unmarked: extraction_check
# is not an archive command.

KEY = "extraction_check"


@pytest.fixture(scope="module")
def saved():
    return D.load_data(KEY)


@pytest.fixture(scope="module")
def cache():
    return X.load_cache()


@pytest.fixture(autouse=True)
def _style():
    S.use()
    yield
    plt.close("all")


def _same(got, want, where="meta"):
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


# --------------------------------------------------- slopes, h*, band, table ----
def test_slopes_refit_with_numpy_equal_the_cached_ones(saved, cache):
    z, stats = cache
    hs, mean = z["hs"], z["overall_mean"]
    s_round, n_round = X.fit_loglog_slope(hs, mean, 0.1, 1.0)
    s_trunc, n_trunc = X.fit_loglog_slope(hs, mean, 200.0, hs[-1])
    assert abs(s_round - stats["slope_round"]) <= 1e-9 and abs(s_trunc - stats["slope_trunc"]) <= 1e-9
    assert (n_round, n_trunc) == (4, 3)
    # an independent least-squares formula (covariance / variance of the log-log points)
    for lo, hi, want in ((0.1, 1.0, s_round), (200.0, 800.0, s_trunc)):
        m = (hs >= lo) & (hs <= hi)
        x, y = np.log(hs[m]), np.log(mean[m])
        assert np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2) \
            == pytest.approx(want, abs=1e-12)
    _, meta = saved
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose([meta["slopes"]["round"]["slope"], meta["slopes"]["trunc"]["slope"]],
                               [s_round, s_trunc], rtol=1e-14, atol=1e-15)
    assert (f"{s_round:.2f}", f"{s_trunc:+.2f}") == ("-1.97", "+1.90")
    assert meta["slopes"]["round"]["abs_diff"] <= 1e-9 and meta["slopes"]["trunc"]["abs_diff"] <= 1e-9


@pytest.mark.archive
def test_h_star_is_the_minimiser_of_the_mean(saved):
    arrays, meta = saved
    hs, mean = arrays["hs"], arrays["overall_mean"]
    assert meta["h_star"] == hs[int(np.argmin(mean))] == 50.0 and meta["i_star"] == 8
    assert meta["best_err"] == mean.min() == pytest.approx(1.5113e-4, rel=1e-4)
    assert np.all(np.diff(mean[:meta["i_star"] + 1]) < 0) and np.all(np.diff(mean[meta["i_star"]:]) > 0)
    assert (meta["h_min"], meta["h_max"], meta["n_h"]) == (0.1, 800.0, 13)


@pytest.mark.archive
def test_mean_is_the_mean_over_maturities_and_band_is_min_max(saved):
    arrays, meta = saved
    pt = arrays["per_tau"]
    assert pt.shape == (5, 13) and list(arrays["taus"]) == list(M.TAUS) and meta["n_tau"] == 5
    assert np.allclose(pt.mean(axis=0), arrays["overall_mean"], rtol=1e-12, atol=0)
    assert np.array_equal(arrays["band_lo"], pt.min(axis=0))
    assert np.array_equal(arrays["band_hi"], pt.max(axis=0))
    assert np.all(arrays["band_lo"] <= arrays["overall_mean"]) and np.all(arrays["overall_mean"] <= arrays["band_hi"])
    assert np.all(arrays["overall_max"] >= arrays["overall_mean"])


def test_saved_numbers_equal_the_recomputation_from_the_pinned_cache(saved, cache, assert_arrays_close):
    z, stats = cache
    new_arrays, info = X.analyse(z, stats)
    arrays, meta = saved
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close({k: arrays[k] for k in new_arrays}, new_arrays)
    for k, v in info.items():
        _same(meta[k], v, k)


@pytest.mark.archive
def test_mass_and_negativity_table(saved):
    _, meta = saved
    d = meta["diagnostics"]
    assert [row["tau"] for row in d] == list(M.TAUS)
    assert all(0.9995 <= row["retained_mass"] <= 0.9997 for row in d)
    assert meta["worst_retained_mass"] == min(row["retained_mass"] for row in d)
    assert all(row["neg_frac_in_domain"] == 0.0 and row["min_f_in_domain"] > 0 for row in d)
    assert all(0.09 < row["neg_frac_extrapolated"] < 0.13 and row["min_f_extrapolated"] < 0 for row in d)
    r = meta["ranges"]
    assert r["neg_pct_in_domain_max"] == 0.0
    assert 9.0 < r["neg_pct_extrap_min"] < 9.5 and 12.5 < r["neg_pct_extrap_max"] < 13.0
    assert 0.9995 <= r["retained_mass_min"] < r["retained_mass_max"] <= 0.9997
    assert meta["K_range"] == [100.0, 15000.0] and meta["trained_range"] == [3600.0, 10000.0]


def test_sources_block_and_provenance(saved):
    _, meta = saved
    src = meta["sources"]
    assert {"fig3_data", "fig3_stats", "d2surface"} <= set(src)
    for name, rec in src.items():
        assert re.fullmatch(r"[0-9a-f]{64}", rec["sha256"]) and not os.path.isabs(rec["path"])
        assert D.sha256(os.path.normpath(os.path.join(M.W0, rec["path"]))) == rec["sha256"], name
    assert meta["derived"] and meta["verified_against_cache"]
    assert meta["reference_checks"]["pinned_caches_verified"] >= 3
    assert "FD_h" in meta["metric"]["definition"] and "max_K |AD|" in meta["metric"]["definition"]


def test_extract_is_pure_numpy_and_never_imports_d2surface():
    src = open(X.__file__, encoding="utf-8").read()
    assert not re.search(r"^\s*(?:import|from)\s+(?:tensorflow|keras|d2surface)\b", src, re.M)
    assert "polyfit" in src


# ----------------------------------------------- link to Figure 1: the at-the-money spacing ----
def test_atm_spacing_equals_h_star(saved):
    """h* = 50 is the strike spacing of the tau = 0.373 quotes at the money (R2): recorded, never forced."""
    arrays, meta = saved
    atm = meta["atm"]
    assert meta["atm_spacing"] == atm["spacing"] == 50.0
    assert meta["atm_spacing"] == meta["h_star"] and meta["atm_spacing_equals_h_star"] is True
    # recomputed from the quotes Figure 1 plots (its own data file) ...
    f1_arrays, f1_meta = D.load_data("dax_rawfd")
    Kq = f1_arrays["Kq"]
    fwd = M.S0 * np.exp(M.R * M.REP_TAU)
    j = int(np.searchsorted(Kq, fwd, side="right")) - 1
    assert Kq[j] <= fwd < Kq[j + 1]
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(Kq[j + 1] - Kq[j], meta["atm_spacing"], rtol=1e-14, atol=1e-15)
    assert (atm["K_below"], atm["K_above"]) == (Kq[j], Kq[j + 1]) == (5800.0, 5850.0)
    assert atm["tau"] == M.REP_TAU and atm["forward"] == pytest.approx(f1_meta["forward_rep"], abs=1e-9)
    assert atm["gaps_nearby"] == [50.0, 50.0, 50.0] and atm["n_quotes"] == Kq.size == f1_meta["rep"]["n_quotes"]
    # ... and from the pinned cache that Figure 1 reads (its byte-identical copy in provenance/w0_caches)
    assert os.path.dirname(X.FIG2_DATA) == M.W0_CACHES
    with np.load(X.FIG2_DATA) as z:
        assert np.array_equal(z["Kq_2"], Kq)
    assert X.atm_quote_spacing(Kq)["spacing"] == 50.0
    assert "fig2_data" in meta["sources"] and "atm_spacing" in " ".join(meta["derived"])


def test_atm_spacing_is_computed_from_the_ladder_not_assumed():
    ladder = np.array([5000.0, 5100.0, 5150.0, 5200.0, 5400.0])
    fwd = M.S0 * np.exp(M.R * 0.373)                                   # 5838.98: pick a ladder around it
    shifted = ladder + 700.0                                           # 5700 5800 5850 5900 6100
    assert X.atm_quote_spacing(shifted)["spacing"] == 50.0 and X.atm_quote_spacing(shifted)["K_below"] == 5800.0
    wide = np.array([5000.0, 5500.0, 6500.0, 7000.0])                  # forward between 5500 and 6500
    out = X.atm_quote_spacing(wide)
    assert (out["K_below"], out["K_above"], out["spacing"]) == (5500.0, 6500.0, 1000.0)
    assert out["spacing"] != 50.0 and fwd > 5500.0
    with pytest.raises(AssertionError):
        X.atm_quote_spacing(np.array([3600.0, 3700.0, 3800.0]))        # the forward is not bracketed
    with pytest.raises(AssertionError):
        X.atm_quote_spacing(np.array([5800.0, 5800.0, 5900.0]))        # not strictly increasing


# ------------------------------------------------------------ numbers registry ----
@pytest.mark.archive
def test_numbers_registry_resolves_against_the_saved_meta(saved):
    _, meta = saved
    macros = [e["macro"] for e in N.ENTRIES]
    assert len(macros) == len(set(macros)) > 20
    for e in N.ENTRIES:
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e["macro"]
        assert e["desc"] and set(e) == {"macro", "path", "fmt", "desc"}
        value = _resolve(meta, e["path"])
        if e["fmt"].startswith("sci"):
            assert isinstance(value, float) and value != 0
        else:
            e["fmt"].format(value)
    by = {e["macro"]: e["fmt"].format(_resolve(meta, e["path"])) for e in N.ENTRIES
          if not e["fmt"].startswith("sci")}
    assert (by["PFExtSlopeRound"], by["PFExtSlopeTrunc"], by["PFExtHStar"]) == ("-1.97", "+1.90", "50")
    assert (by["PFExtKLo"], by["PFExtKHi"], by["PFExtMassMin"], by["PFExtMassMax"]) \
        == ("100", "15000", "0.9995", "0.9996")
    assert (by["PFExtNegInDomain"], by["PFExtNegExtrapMin"], by["PFExtNegExtrapMax"]) == ("0", "9", "13")
    assert by["PFExtAtmSpacing"] == "50" and by["PFExtAtmSpacing"] == by["PFExtHStar"]


# -------------------------------------------------------------------- render ----
@pytest.fixture(scope="module")
def figure(saved):
    S.use()
    arrays, meta = saved
    fig = R.draw(arrays, meta)
    yield fig
    plt.close(fig)


@pytest.mark.archive
def test_axes_labels_texts_and_legend(figure):
    (ax,) = figure.axes
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert ax.get_xlabel() == "Finite-difference step $h$ (index points)"
    assert ax.get_ylabel() == "Mean difference relative to peak"
    assert ax.get_title() == "" and not figure._suptitle
    texts = [t.get_text() for t in ax.texts]
    # R3: the step 50 is the minimum on the 1-2-5 grid that was evaluated, not an optimum: no "h*"
    assert sorted(texts) == sorted(["slope $-1.97$", "slope $+1.90$", "$h = 50$"])
    leg = ax.get_legend()
    assert [t.get_text() for t in leg.get_texts()] == [
        "Mean over maturities", "Range over maturities", r"$\propto h^{\pm 2}$", "Grid minimum"]
    assert R.LABEL_GRID_MIN == "Grid minimum"
    shown = " ".join(texts + [t.get_text() for t in leg.get_texts()])
    assert "h^{*}" not in shown and "Minimum" not in shown and "optim" not in shown.lower()


@pytest.mark.archive
def test_mean_band_reference_lines_and_h_star_marker(figure, saved):
    arrays, meta = saved
    (ax,) = figure.axes
    hs, mean = arrays["hs"], arrays["overall_mean"]
    ref = S.ROLE["ref_slope"]
    solid = [ln for ln in ax.lines if np.array_equal(ln.get_xdata(), hs)]
    assert len(solid) == 1 and np.array_equal(solid[0].get_ydata(), mean)
    assert solid[0].get_color() == S.ROLE["metric"]["color"] and solid[0].get_marker() == "o"
    assert solid[0].get_markersize() < 3.0                              # small markers
    dashed = [ln for ln in ax.lines if ln.get_linestyle() != "-"]
    assert len(dashed) == 2 and all(ln.get_color() == ref["color"] for ln in dashed)   # the two reference powers
    vertical = [ln for ln in ax.lines if len(set(np.asarray(ln.get_xdata(), float))) == 1]
    assert len(vertical) == 1 and vertical[0].get_xdata()[0] == meta["h_star"] == 50.0
    v = vertical[0]                                                     # R2: thin, solid, mid-grey, behind the data
    assert v.get_linestyle() == "-" and v.get_linewidth() == 0.6 < ref["lw"]
    assert v.get_color() == S.ROLE["bs"]["color"] == "#7f7f7f" and v.get_label() == "Grid minimum"
    assert v.get_zorder() < min(ln.get_zorder() for ln in dashed + solid) and v.get_zorder() < ax.collections[0].get_zorder()
    powers = []
    for ln in dashed:
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        powers.append(round((np.log(y[1]) - np.log(y[0])) / (np.log(x[1]) - np.log(x[0])), 9))
        near = np.interp(np.log(x), np.log(hs), np.log(arrays["band_lo"]))   # anchored near the data
        assert np.all(y < np.exp(near)) and np.all(y > 0.3 * np.exp(near))
    assert sorted(powers) == [-2.0, 2.0]
    bands = [c for c in ax.collections if np.allclose(c.get_facecolor()[0][:3], to_rgba(S.ROLE["band"]["facecolor"])[:3])]
    assert len(bands) == 1
    assert ax.get_xlim()[0] < hs[0] and ax.get_xlim()[1] > hs[-1]
    lo, hi = ax.get_ylim()
    assert lo < arrays["band_lo"].min() and hi > arrays["band_hi"].max()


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
def test_the_legend_overlaps_nothing(figure):
    (ax,) = figure.axes
    assert _legend_hits(figure, ax) == []


@pytest.mark.archive
def test_only_role_colours_and_no_open_markers(figure):
    keys = ("color", "mec", "mfc", "facecolor", "edgecolor")
    allowed = {"#000000", "#ffffff"}
    for spec in S.ROLE.values():
        allowed |= {to_hex(spec[k]) for k in keys if isinstance(spec.get(k), str) and spec[k] != "none"}
    used = set()
    for ln in figure.findobj(Line2D):
        if not ln.get_visible():
            continue
        for c in (ln.get_color(), ln.get_markerfacecolor(), ln.get_markeredgecolor()):
            if isinstance(c, str) and c.lower() in ("none", "auto"):
                continue
            rgba = to_rgba(c)
            if rgba[3] > 0:
                used.add(to_hex(rgba[:3]))
        if ln.get_marker() not in (None, "None", "", " ") and not isinstance(ln.get_marker(), int):
            assert to_hex(ln.get_markerfacecolor()) != "#ffffff"
    frames = {id(ax.get_legend().get_frame()) for ax in figure.axes if ax.get_legend()}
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
    assert os.path.basename(pdf) == "A2_extraction_check.pdf" and os.path.getsize(pdf) > 3000
    w, h = M.size(KEY)
    assert (w, h) == (3.4, 2.6)
    assert Image.open(png).size == (round(w * S.PNG_DPI), round(h * S.PNG_DPI)) == (2040, 1560)
    pdf2, png2 = R.render(out_root=tmp_path / "again")
    assert open(pdf, "rb").read() == open(pdf2, "rb").read()
    assert open(png, "rb").read() == open(png2, "rb").read()


@pytest.mark.archive
def test_render_module_does_not_load_tensorflow():
    code = ("import sys; sys.path.insert(0, %r); import paper_figures.render.extraction_check as r; "
            "sys.exit(7 if 'tensorflow' in sys.modules else 0)" % M.ADV)
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-800:] or "TensorFlow was imported"
    src = open(R.__file__, encoding="utf-8").read()
    assert not re.search(r"^\s*(?:import|from)\s+(?:tensorflow|keras|d2surface)\b", src, re.M)
    assert "load_data" in src and "np.load" not in src
