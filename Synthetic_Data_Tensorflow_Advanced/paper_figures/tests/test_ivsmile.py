"""Main Figure 3 (ivsmile): vendored core, recomputation against the W2 caches, the undefined quotes,
density vs NN surface, wing summaries, figure structure, saved data and the numbers registry."""
import json
import os
import re

import matplotlib.colors as mcolors
import numpy as np
import pytest
from scipy.stats import norm

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import prov
from paper_figures import style as S
from paper_figures.extract import ivsmile as X
from paper_figures.pfnumbers import bsbench as NB
from paper_figures.pfnumbers import ivsmile as N
from paper_figures.render import ivsmile as R
from paper_figures.vendor import ivbs_core as C


@pytest.fixture(scope="module")
def computed():
    return X.compute()


@pytest.fixture(scope="module")
def drawn(computed):
    """The figure drawn once, canvas rendered once (shared by the structure tests)."""
    arrays, meta = computed
    fig = R.draw(arrays, meta)
    fig.canvas.draw()
    yield fig
    R.plt.close(fig)


def _resolve(meta, path):
    cur = meta
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _hex(c):
    return mcolors.to_hex(c, keep_alpha=False)


# -------------------------------------------------------------------- vendored core ----
def test_vendored_core_is_the_w2_file_byte_for_byte():
    snap = os.path.join(X.FT, "ivbs_core.py")
    rec = json.load(open(prov.PROVENANCE_JSON))["sources"]["ivbs_W2"]["files"]
    want = next(f["sha256"] for f in rec if f["rel"].endswith("forward_test/ivbs_core.py"))
    assert D.sha256(X.VENDOR_CORE) == D.sha256(snap) == want
    with open(X.VENDOR_CORE, "rb") as a, open(snap, "rb") as b:
        assert a.read() == b.read()
    assert os.path.dirname(os.path.abspath(C.__file__)) == os.path.join(M.PF, "vendor")
    assert os.path.getsize(os.path.join(M.PF, "vendor", "__init__.py")) == 0


def test_every_source_in_the_meta_exists_and_has_its_recorded_hash(computed):
    _, meta = computed
    assert len(meta["sources"]) >= 6
    for name, rec in meta["sources"].items():
        path = os.path.join(M.PF, rec["path"])
        assert os.path.isfile(path), name
        assert D.sha256(path) == rec["sha256"], name
        assert "\\" not in rec["path"] and not os.path.isabs(rec["path"])
        assert rec["role"] in ("data", "check", "definition", "vendored", "reference")
    assert meta["sources"]["ivbs_arrays"]["role"] == "data"
    assert meta["sources"]["ivbs_core_vendored"]["path"] == "vendor/ivbs_core.py"


# ---------------------------------------------------------- recomputation vs the cache ----
def test_recomputed_ivs_equal_the_w2_cache(computed):
    arrays, meta = computed
    rows = {(round(float(r["tau"]), 3), float(r["K"])): r for r in X.read_csv(X.QUOTE_CSV)}
    assert len(rows) == M.N_CALLS == arrays["q_K"].size
    worst = 0.0
    for tau, K, iv_m, iv_d, cf, cn in zip(arrays["q_tau"], arrays["q_K"], arrays["q_iv_mkt"],
                                           arrays["q_iv_dens"], arrays["q_C_f"], arrays["q_C_nn"]):
        row = rows[(round(float(tau), 3), float(K))]
        for mine, cached in ((iv_m, row["market_iv"]), (iv_d, row["iv_raw"])):
            cached = float("nan") if cached == "" else float(cached)
            assert np.isnan(mine) == np.isnan(cached)            # same defined / undefined pattern
            if not np.isnan(mine):
                worst = max(worst, abs(mine - cached))
        assert abs(cf - float(row["C_f_raw"])) <= 1e-9 and abs(cn - float(row["C_nn"])) <= 1e-9
    assert worst <= 1e-8
    chk = meta["derived"]["checks"]
    assert chk["iv_dens_vs_cache_max_abs"] <= 1e-8 and chk["iv_mkt_vs_cache_max_abs"] <= 1e-8


def test_implied_vols_reprice_their_prices_with_an_independent_black_scholes(computed):
    """The vendored Brent solver is checked against a separately coded Black-Scholes call."""
    arrays, _ = computed

    def bs(K, T, sig):
        v = sig * np.sqrt(T)
        d1 = (np.log(M.S0 / K) + (M.R + 0.5 * sig ** 2) * T) / v
        return M.S0 * norm.cdf(d1) - K * np.exp(-M.R * T) * norm.cdf(d1 - v)

    for iv_name, price_name in (("q_iv_mkt", "q_P"), ("q_iv_nn", "q_C_nn"), ("q_iv_dens", "q_C_f")):
        iv, price = arrays[iv_name], arrays[price_name]
        ok = np.isfinite(iv)
        assert ok.sum() >= 214
        assert np.abs(bs(arrays["q_K"][ok], arrays["q_tau"][ok], iv[ok]) - price[ok]).max() < 1e-6


def test_reconstruct_calls_is_the_discounted_trapezoid_of_the_raw_density(computed):
    """Independent re-derivation of C_f at three strikes straight from the cached density."""
    with np.load(X.ARRAYS_NPZ) as z:
        K, f = z["K"], z["f"]
    arrays, _ = computed
    for tau_idx, strike in ((0, 5800.0), (2, 6000.0), (4, 4000.0)):
        T = M.TAUS[tau_idx]
        m = K > strike
        nodes = np.concatenate([[strike], K[m]])
        vals = np.concatenate([[0.0], (K[m] - strike) * f[tau_idx][m]])
        by_hand = np.exp(-M.R * T) * float(np.sum(0.5 * (vals[1:] + vals[:-1]) * np.diff(nodes)))
        j = np.flatnonzero((arrays["q_tau_idx"] == tau_idx) & (arrays["q_K"] == strike))
        assert j.size == 1
        assert abs(arrays["q_C_f"][j[0]] - by_hand) < 1e-9


# ------------------------------------------------------------------ undefined quotes ----
def test_undefined_quotes_are_exactly_the_three(computed):
    arrays, meta = computed
    und = np.flatnonzero(arrays["q_undefined"])
    assert [(float(arrays["q_tau"][j]), float(arrays["q_K"][j])) for j in und] == [
        (0.123, 3800.0), (0.123, 3900.0), (0.123, 4000.0)]
    # the density prices AND the NN prices are undefined there, nowhere else; market IV everywhere
    assert np.array_equal(np.isnan(arrays["q_iv_dens"]), arrays["q_undefined"])
    assert np.array_equal(np.isnan(arrays["q_iv_nn"]), arrays["q_undefined"])
    assert np.isfinite(arrays["q_iv_mkt"]).all()
    # the reason: C_f ~ C_NN lies 0.13-0.30 index points below discounted intrinsic value
    intrinsic = M.S0 - arrays["q_K"][und] * np.exp(-M.R * arrays["q_tau"][und])
    gap_f, gap_nn = intrinsic - arrays["q_C_f"][und], intrinsic - arrays["q_C_nn"][und]
    assert np.all(gap_f > 0) and np.all(gap_nn > 0)
    assert 0.13 <= min(gap_f.min(), gap_nn.min()) and max(gap_f.max(), gap_nn.max()) <= 0.31
    u = meta["undefined"]
    assert round(u["gap_min"], 2) == 0.13 and round(u["gap_max"], 2) == 0.30
    # nothing else is excluded (the W2 list agrees) and the counts add up
    assert meta["overall"]["n_undefined"] == 3 and meta["overall"]["n_defined"] == 214
    assert [p["n_undefined"] for p in meta["per_tau"]] == [3, 0, 0, 0, 0]
    # the hatched span covers exactly these three quotes and not the next one
    x123 = arrays["q_x"][arrays["q_tau_idx"] == 0]
    lo, hi = u["span_x"]
    assert lo < x123[0] and x123[2] < hi < x123[3]


# ----------------------------------------------------- density vs NN, NN vs market ----
def test_density_reprices_the_nn_surface(computed):
    arrays, meta = computed
    o = meta["overall"]
    assert o["max_abs_Cf_minus_Cnn"] <= 6.3e-4
    assert all(p["max_abs_Cf_minus_Cnn"] <= 6.3e-4 for p in meta["per_tau"])
    assert np.nanmax(np.abs(arrays["q_res_dens_nn_vp"])) == o["max_abs_dens_nn_vp"] < 0.05
    assert o["max_abs_dens_nn_vp_ex_tau123"] < 3e-4          # elsewhere vega is large
    # density - NN is orders of magnitude below the NN - market misfit it is plotted against
    assert o["max_abs_dens_nn_vp"] < 1e-2 * o["max_abs"]


def test_overall_and_per_maturity_summaries(computed):
    arrays, meta = computed
    o = meta["overall"]
    assert (o["n_quotes"], o["n_defined"]) == (217, 214)
    assert round(o["rmse"], 2) == 1.77 and round(o["mae"], 2) == 0.91
    assert abs(o["price_rmse_nn"] - 2.64) < 0.01
    # sign convention is model minus market: the NN is BELOW the market at the deep ITM quotes
    assert o["down"]["min"] < -13.0 and o["down"]["min_K"] == 4100.0
    # agreement with W2's own per-maturity table (density - market) to well under 0.01 vol points
    for p in meta["per_tau"]:
        w2 = next(r for r in X.read_csv(X.METRICS_CSV) if abs(float(r["tau"]) - p["tau"]) < 1e-9)
        assert p["n_defined"] == int(w2["n"])
        assert abs(p["rmse_nn_mkt_vp"] - float(w2["rmse"])) < 0.01
        assert p["up"]["n"] == int(w2["n_upside"]) and p["down"]["n"] == int(w2["n_downside"])
        assert abs(p["up"]["mean"] - float(w2["mean_err_upside"])) < 0.01
        assert abs(p["down"]["mean"] - float(w2["mean_err_downside"])) < 0.01
    up = [p["up"]["mean"] for p in meta["per_tau"]]
    assert up[0] > 0 and all(u < 0 for u in up[1:])          # tau = 0.123: the upside error flips sign


def test_the_points_the_caption_singles_out(computed):
    _, meta = computed
    p = meta["per_tau"]
    assert p[2]["up"]["min_K"] == 10000.0 and round(p[2]["up"]["min"], 2) == -3.86
    assert p[4]["up"]["min_K"] == 9000.0 and round(p[4]["up"]["min"], 2) == -2.42
    far = meta["upside_far_0373"]
    assert far["K_from"] == 8200.0 and far["n"] == 9 and min(far["K"]) >= 8200.0
    assert -3.9 < far["min"] <= far["max"] < -3.4            # "about -3.5 to -3.9" vol points
    itm = meta["deep_itm_0123"]
    assert [d["K"] for d in itm] == [4100.0, 4200.0, 4300.0, 4400.0, 4500.0, 4600.0]
    assert round(itm[0]["res_nn_mkt_vp"], 1) == -13.5 and round(itm[-1]["res_nn_mkt_vp"], 1) == -4.1
    assert all(d["price_err"] < -2.0 for d in itm)           # the network genuinely underprices them
    assert all(d["vega_per_volpt"] < 1.2 for d in itm)       # ... and vega is tiny there
    assert meta["itm_summary"]["vega_atm_per_volpt"] > 5 * max(d["vega_per_volpt"] for d in itm)
    # |IV error| shrinks as the quote moves towards the money while |price error| does not
    assert abs(itm[0]["res_nn_mkt_vp"]) > 3 * abs(itm[-1]["res_nn_mkt_vp"])


def test_pooled_numbers_agree_with_the_w2_metrics_json_and_the_wing_definition(computed):
    _, meta = computed
    w2 = json.load(open(X.METRICS_JSON))
    o, chk = meta["overall"], meta["derived"]["checks"]
    assert (w2["overall_iv"]["n"], w2["quote_counts"]["n_calls_total"], w2["n_excluded_total"]) == (214, 217, 3)
    assert abs(w2["overall_iv"]["rmse"] - o["rmse"]) < 0.01 and chk["pooled_rmse_vs_w2_gap_vp"] < 0.01
    assert chk["wing_means_vs_w2_gap_vp"] < 0.01
    assert w2["wing_summary"]["n_upside"] == o["up"]["n"] == 59 and w2["wing_summary"]["n_downside"] == o["down"]["n"] == 40
    assert chk["wing_x_vs_w2"] == [0.15, 41]               # WING_X = 0.15 at line 41 of W2's analysis script


def test_claims_block(computed):
    _, meta = computed
    assert all(meta["claims"].values()) and meta["claims"]["in_sample"] is True
    itm = meta["itm_summary"]
    assert itm["all_underpriced"] and itm["price_err_abs_min_over_density_gap"] > 1e3
    assert itm["vega_max_over_atm"] < 0.15                    # "very low vega in this region"


# --------------------------------------------------------------- figure structure ----
def _lines(ax):
    return [ln for ln in ax.lines if len(ln.get_xdata()) > 2]


def test_grid_sizes_ranges_and_labels(drawn, computed):
    arrays, meta = computed
    fig = drawn
    assert tuple(fig.get_size_inches()) == (7.0, 3.4) == M.size("ivsmile")
    axes = fig.axes
    assert len(axes) == 6
    top, bot = axes[:3], axes[3:]
    h_top, h_bot = top[0].get_position().height, bot[0].get_position().height
    assert abs(h_top / h_bot - 2.2) < 0.05
    for t, b in zip(top, bot):
        assert t.get_xlim() == b.get_xlim()
        assert abs(t.get_position().width - b.get_position().width) < 1e-9
    # shared y-limits on the bottom row, big enough for every plotted difference
    assert bot[0].get_ylim() == bot[1].get_ylim() == bot[2].get_ylim()
    lo, hi = bot[0].get_ylim()
    for ax in bot:
        for ln in ax.lines:
            y = np.asarray(ln.get_ydata(), float)
            y = y[np.isfinite(y)]
            assert y.size == 0 or (lo < y.min() and y.max() < hi)
    # labels: y labels on the first column only, x labels on the bottom row only
    assert top[0].get_ylabel() == "Implied vol. (%)" and bot[0].get_ylabel() == "Difference (vol pts)"
    assert all(ax.get_ylabel() == "" for ax in (top[1], top[2], bot[1], bot[2]))
    assert all(ax.get_xlabel() == r"$x = \log(K/F_\tau)$" for ax in bot)
    assert all(ax.get_xlabel() == "" for ax in top)
    assert all(ax.get_title() == "" for ax in axes)
    for ax, tau, tag in zip(top, meta["panel_taus"], "abc"):
        texts = [t.get_text() for t in ax.texts]
        assert S.tau_label(tau) in texts and f"({tag})" in texts
    # x ranges are the quoted ranges plus a small margin
    for ax, tau in zip(top, meta["panel_taus"]):
        i = M.TAUS.index(tau)
        x0, x1 = ax.get_xlim()
        assert x0 < meta["per_tau"][i]["x_lo"] < meta["per_tau"][i]["x_hi"] < x1


def test_top_row_content_and_bottom_row_content(drawn, computed):
    arrays, meta = computed
    fig = drawn
    top, bot = fig.axes[:3], fig.axes[3:]
    blue, grey = _hex(S.ROLE["nn"]["color"]), _hex(S.ROLE["zero"]["color"])
    for c, tau in enumerate(meta["panel_taus"]):
        i = M.TAUS.index(tau)
        sel = arrays["q_tau_idx"] == i
        # top: a 121-point blue line (NaN where undefined) and the black market dots
        line, dots = top[c].lines
        assert _hex(line.get_color()) == blue and line.get_linestyle() == "-"
        assert len(line.get_xdata()) == 121
        assert dots.get_linestyle() == "None" and dots.get_marker() == "o"
        assert np.allclose(dots.get_ydata(), 100 * arrays["q_iv_mkt"][sel])
        np.testing.assert_array_equal(np.isnan(line.get_ydata()), np.isnan(arrays["d_iv_dens"][i]))
        # bottom: zero line, density - NN (blue line), NN - market (black dots)
        zero, dn, nm = bot[c].lines
        assert _hex(zero.get_color()) == grey and list(zero.get_ydata()) == [0.0, 0.0]
        assert _hex(dn.get_color()) == blue and np.allclose(
            dn.get_ydata(), arrays["q_res_dens_nn_vp"][sel], equal_nan=True)
        assert nm.get_linestyle() == "None" and np.allclose(
            nm.get_ydata(), arrays["q_res_nn_mkt_vp"][sel], equal_nan=True)
    # the density line sits on the zero line to better than 0.05 vol points
    assert max(np.nanmax(np.abs(ln.get_ydata())) for ln in (a.lines[1] for a in bot)) < 0.05


def test_hatched_span_only_where_the_iv_is_undefined(drawn, computed):
    arrays, meta = computed
    fig = drawn
    x123 = arrays["q_x"][arrays["q_tau_idx"] == 0]
    und_x = x123[:3]
    hatched = {k: [p for p in ax.patches if p.get_hatch()] for k, ax in enumerate(fig.axes)}
    assert [k for k, v in hatched.items() if v] == [0, 3]               # column (a), both rows
    for k in (0, 3):
        (p,) = hatched[k]
        assert p.get_hatch() == "////" and p.get_fill() is False
        assert _hex(p.get_edgecolor()) == _hex(S.ROLE["zero"]["color"])
        assert p.get_x() < und_x.min() and und_x.max() < p.get_x() + p.get_width()
        assert p.get_x() + p.get_width() < x123[3]                      # the 4th quote is outside


def test_one_legend_that_overlaps_nothing(drawn):
    fig = drawn
    assert len(fig.legends) == 1 and all(ax.get_legend() is None for ax in fig.axes)
    leg = fig.legends[0]
    assert [t.get_text() for t in leg.get_texts()] == [
        "Market quotes", "Recovered density", r"Density $-$ NN", r"NN $-$ market",
        "No implied vol (price below intrinsic)"]
    renderer = fig.canvas.get_renderer()
    lb = leg.get_window_extent(renderer)
    assert fig.bbox.x0 <= lb.x0 and lb.x1 <= fig.bbox.x1 and fig.bbox.y0 <= lb.y0 and lb.y1 <= fig.bbox.y1
    for ax in fig.axes:
        assert not lb.overlaps(ax.get_tightbbox(renderer)), "legend overlaps an axes (or its labels)"
    for t in (t for ax in fig.axes for t in ax.texts):
        assert not lb.overlaps(t.get_window_extent(renderer))


def test_colours_only_from_the_roles(drawn):
    allowed = {_hex(v) for role in S.ROLE.values() for k, v in role.items()
               if k in ("color", "mec", "mfc", "facecolor", "edgecolor") and v not in ("none", "white")}
    allowed |= {"#000000", "#ffffff"}
    for ax in drawn.axes:
        for ln in ax.lines:
            assert _hex(ln.get_color()) in allowed
        for p in ax.patches:
            assert _hex(p.get_edgecolor()) in allowed


def test_saves_with_the_exact_page_size(computed, tmp_path):
    arrays, meta = computed
    fig = R.draw(arrays, meta)
    try:
        pdf, png = S.save(fig, M.figure("ivsmile")["out_stem"], out_root=tmp_path)    # raises on bad text
    finally:
        R.plt.close(fig)
    assert os.path.basename(pdf) == "F3_ivsmile.pdf" and os.path.basename(png) == "F3_ivsmile.png"
    w, h = S._pdf_page_size_in(pdf)
    assert abs(w - 7.0) < 1e-3 and abs(h - 3.4) < 1e-3
    assert S._png_size_px(png) == (4200, 2040)


# ------------------------------------------------------------------ data + registry ----
def test_saved_data_is_current(computed):
    arrays, meta = computed
    disk_arrays, disk_meta = D.load_data("ivsmile")
    assert set(disk_arrays) == set(arrays)
    for name, v in arrays.items():
        np.testing.assert_array_equal(disk_arrays[name], v, err_msg=name)
    assert disk_meta == json.loads(D._json_text(meta))


def test_numbers_registry_resolves_and_formats(computed):
    _, meta = computed
    meta = json.loads(D._json_text(meta))                  # as the render / make_numbers stage sees it
    seen = set()
    for e in N.ENTRIES + NB.ENTRIES:
        assert set(e) == {"macro", "path", "fmt", "desc"} and e["desc"].isascii()
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]) and e["macro"] not in seen
        seen.add(e["macro"])
    for e in N.ENTRIES:
        v = _resolve(meta, e["path"])
        assert isinstance(v, (int, float)) and not isinstance(v, bool), e["macro"]
        if e["fmt"] in ("sci1", "sci2"):
            assert v != 0
        else:
            assert e["fmt"].format(v)
    assert {e["macro"] for e in N.ENTRIES} >= {"PFIvsRmseAll", "PFIvsMaxCfCnn", "PFIvsGapMin"}
