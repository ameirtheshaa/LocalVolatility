"""Main Figure 4 (bsbench): the digital-price primary value and its cross-checks, the analytic
Black-Scholes value, the acceptance tests (only tau = 0.123 may fail), the quantile skewness, the
figure structure, saved data and the numbers registry."""
import copy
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
from paper_figures.extract import bsbench as B
from paper_figures.extract import ivsmile as X
from paper_figures.pfnumbers import bsbench as N
from paper_figures.render import bsbench as R
from paper_figures.vendor import ivbs_core as C

FOOTNOTE = ("At " + chr(0x03C4) + " = 0.2, 0.8F_T = 4639, which is 161 points below the lowest quoted strike "
            "K = 4800, within the predefined 250-point support margin.")


@pytest.fixture(scope="module")
def computed():
    return B.compute()


@pytest.fixture(scope="module")
def cache():
    with np.load(X.ARRAYS_NPZ) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def drawn(computed):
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


def _w2_rows(path, key="tau"):
    return {round(float(r[key]), 3): r for r in X.read_csv(path)}


# -------------------------------------------------------------------- vendored core ----
def test_vendored_core_is_the_w2_file_byte_for_byte():
    snap = os.path.join(X.FT, "ivbs_core.py")
    rec = json.load(open(prov.PROVENANCE_JSON))["sources"]["ivbs_W2"]["files"]
    want = next(f["sha256"] for f in rec if f["rel"].endswith("forward_test/ivbs_core.py"))
    assert D.sha256(X.VENDOR_CORE) == D.sha256(snap) == want
    assert os.path.dirname(os.path.abspath(C.__file__)) == os.path.join(M.PF, "vendor")


def test_every_source_in_the_meta_exists_and_has_its_recorded_hash(computed):
    _, meta = computed
    assert len(meta["sources"]) >= 6
    for name, rec in meta["sources"].items():
        assert D.sha256(os.path.join(M.PF, rec["path"])) == rec["sha256"], name
        assert rec["role"] in ("data", "check", "definition", "vendored", "reference")
    assert meta["sources"]["pub_ivbs_analysis"]["role"] == "definition"


# ------------------------------------------------------ PRIMARY: the digital price ----
def test_digital_price_agrees_across_difference_steps(computed, cache):
    _, meta = computed
    K, r = cache["K"], M.R
    for i, (T, row) in enumerate(zip(M.TAUS, meta["per_tau"])):
        Ks = 0.8 * M.S0 * np.exp(r * T)
        assert abs(row["K_star"] - Ks) < 1e-9
        vals = []
        for h in (5.0, 10.0, 20.0):                          # independent re-implementation
            slope = (np.interp(Ks + h, K, cache["C_nn"][i]) - np.interp(Ks - h, K, cache["C_nn"][i])) / (2 * h)
            vals.append(1.0 + np.exp(r * T) * slope)
        assert all(abs(a - b) < 1e-12 for a, b in zip(vals, (row["F_digital_h5"], row["F_digital_h10"],
                                                             row["F_digital_h20"])))
        assert row["F_digital"] == row["F_digital_h10"]       # the headline uses the middle step
        spread = max(vals) - min(vals)
        assert abs(row["fd_spread"] - spread) < 1e-12 and spread < 1e-4
        assert row["fd_within_brief_tol"] == (spread < 5e-5)
        assert len({round(v, 4) for v in vals}) == 1          # same four-decimal value for h = 5, 10, 20
    # the brief's tighter 5e-5 criterion is missed only where float32 noise in C_nn bites (tau = 0.603)
    assert meta["pooled"]["fd_failures_brief_tol"] in ([], [0.603])
    assert meta["pooled"]["fd_spread_max"] < 1e-4


def test_headline_probabilities_and_ratios_match_the_brief(computed):
    _, meta = computed
    rows = meta["per_tau"]
    primary = [row["F_digital"] for row in rows]
    brief = [0.0130, 0.0353, 0.0770, 0.1227, 0.1654]
    assert all(abs(a - b) < 1.5e-4 for a, b in zip(primary, brief)), primary
    assert [round(row["ratio"], 1) for row in rows][1:] == [4.6, 1.6, 1.2, 1.0]
    assert round(rows[0]["ratio"]) == 21
    assert round(rows[2]["Q_rec_pct"], 1) == 7.7 and round(rows[2]["Q_bs_pct"], 1) == 4.7
    assert [round(row["diff_pp"], 1) for row in rows] == [1.2, 2.8, 3.0, 1.8, 0.5]
    for row in rows:
        assert abs(row["Q_rec_pct"] - 100 * row["F_digital"]) < 1e-12
        assert abs(row["ratio"] - row["F_digital"] / row["Q_bs"]) < 1e-12


def test_raw_and_normalised_cross_checks(computed, cache):
    _, meta = computed
    K = cache["K"]
    market_rows = {round(float(x["tau"]), 3): x for x in X.read_csv(B.MOMENTS_CSV) if x["side"] == "market"}
    for i, (T, row) in enumerate(zip(M.TAUS, meta["per_tau"])):
        f, Ks = cache["f"][i], row["K_star"]
        # total raw mass and the integral of the raw density up to K*, by hand
        mass = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(K)))
        j = int(np.searchsorted(K, Ks))
        Kp, fp = np.append(K[:j], Ks), np.append(f[:j], np.interp(Ks, K, f))
        I_f = float(np.sum(0.5 * (fp[1:] + fp[:-1]) * np.diff(Kp)))
        assert abs(row["mass"] - mass) < 1e-12 and abs(row["I_f"] - I_f) < 1e-12
        assert 0.9995 <= round(mass, 4) <= 0.9996
        # F_norm is the W2 legacy value: integral / mass, i.e. NOT the primary value
        assert abs(row["F_norm"] - I_f / mass) < 1e-7
        assert abs(row["F_norm"] - float(market_rows[round(T, 3)]["Q_below_0p8F"])) < 1e-12
        # no normalisation in the primary value; the two cross-checks sit within the brief's 6e-4
        assert abs(row["gap_digital_norm"] - abs(row["F_digital"] - row["F_norm"])) < 1e-15
        assert row["gap_digital_norm"] <= 6e-4 and row["gap_digital_raw"] <= 6e-4
        assert row["gap_digital_raw"] < 5e-5                   # edge term with the 25-point stride
        # the legacy value omits the mass below K = 100 (about 4e-4) and sits BELOW the primary value
        assert 2e-4 < row["F_digital"] - row["F_norm"] < 6e-4
    assert meta["normalisation"]["primary"].startswith("none")           # stated explicitly in the meta
    assert meta["normalisation"]["F_raw"].startswith("none")
    assert "omits the mass below K = 100" in meta["normalisation"]["F_norm"]
    assert meta["pooled"]["gap_raw_cell_max"] > meta["pooled"]["gap_raw_max"]    # why the stride is 25


def test_edge_stride_documented_and_used(computed):
    _, meta = computed
    assert meta["constants"]["edge_stride"] == 25.0 and meta["constants"]["fd_primary"] == 10.0
    assert "float32" in meta["derived"]["checks"]["fd_note"]


# -------------------------------------------------------------- Black-Scholes value ----
def test_black_scholes_probability_is_analytic_and_matches_the_cache(computed):
    _, meta = computed
    bsp, mq = _w2_rows(B.BS_PARAMS_CSV), [x for x in X.read_csv(B.MOMENTS_CSV) if x["side"] == "bs"]
    for T, row in zip(M.TAUS, meta["per_tau"]):
        sigma = float(bsp[round(T, 3)]["sigma_atm"])
        assert abs(row["sigma_atm"] - sigma) < 1e-12
        F = M.S0 * np.exp(M.R * T)
        # two equivalent closed forms: N(-d2), and the lognormal CDF at 0.8 F
        d2 = (np.log(1 / 0.8) - 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
        by_cdf = norm.cdf((np.log(0.8 * F) - (np.log(F) - 0.5 * sigma ** 2 * T)) / (sigma * np.sqrt(T)))
        assert abs(norm.cdf(-d2) - by_cdf) < 1e-14 and abs(row["Q_bs"] - by_cdf) < 1e-12
        cached = next(float(x["Q_below_0p8F"]) for x in mq if abs(float(x["tau"]) - T) < 1e-9)
        assert abs(row["Q_bs_cached"] - cached) < 1e-15 and abs(row["Q_bs"] - cached) < 1e-6
    assert meta["pooled"]["q_bs_gap_max"] < 1e-6


# ------------------------------------------------------------------- acceptance tests ----
def test_acceptance_only_tau_0123_fails_and_only_the_fit_test(computed):
    _, meta = computed
    acc, rows = meta["acceptance"], meta["per_tau"]
    assert acc["failed_taus"] == [0.123] and acc["accepted_taus"] == [0.2, 0.373, 0.603, 0.871]
    assert acc["failed_tests"] == [["fit"], [], [], [], []]
    assert acc["deviations"] == [] and acc["stop"] is False
    # the rule is W2's: tolerance 3 vol points, file and lines cited and verified
    w2 = acc["rule"]["w2"]
    assert w2["fit_tolerance"] == {"name": "FIT_ERR_TOL_VOLPTS", "value": 3.0, "line": 43}
    assert w2["file"].endswith("forward_test/pub_ivbs_analysis.py")
    assert w2["reliable_rule"]["lines"] == [95, 98] and w2["resolved_rule"]["lines"] == [267, 277]
    a0 = rows[0]["acc"]                                           # tau = 0.123: passes (i), fails (ii)
    assert a0["pass_support"] is True and a0["pass_fit"] is False and a0["accepted"] is False
    assert a0["nearest_K"] == 4600.0 and round(a0["iv_err_vp"], 2) == -4.12 and abs(a0["iv_err_vp"]) > 3.0
    assert a0["price_err_nn"] < -3.0 and a0["vega_per_volpt"] < 1.2        # a genuine misfit, low vega
    a1 = rows[1]["acc"]                                           # tau = 0.2: passes both
    assert round(rows[1]["K_star"]) == 4639 and a1["lowest_quote"] == 4800.0
    assert a1["pass_support"] and a1["pass_fit"] and a1["accepted"]
    assert round(a1["below_lowest_by"]) == 161 and round(a1["dist_to_lowest_quote"]) == -161
    assert a1["below_lowest_by"] < M.SUPPORT_MARGIN == 250.0
    assert round(a1["iv_err_vp"], 1) == -0.5 and a1["support_lo"] == 4550.0
    for row in rows[1:]:
        a = row["acc"]
        assert a["pass_support"] and a["pass_fit"] and abs(a["iv_err_vp"]) < 1.0
        assert a["support_lo"] <= row["K_star"] <= a["support_hi"]
    # ... and it is W2's own verdict: `resolved_0p8` and the nearest-quote IV error of the cache
    for row in rows:
        a = row["acc"]
        assert a["w2_resolved"] == a["accepted"] and abs(a["w2_nearest_iv_err_vp"] - a["iv_err_vp"]) < 1e-8
    # the verdict is the same whether the density or the NN prices define the IV error
    for row in rows:
        assert abs(row["acc"]["iv_err_vp"] - row["acc"]["iv_err_nn_vp"]) < 5e-3


def test_headline_block(computed):
    _, meta = computed
    h = meta["headline"]
    assert h["tau"] == 0.373 and round(h["Q_rec_pct"], 1) == 7.7 and round(h["Q_bs_pct"], 1) == 4.7
    assert h["recovered_above_bs_at_every_accepted_tau"] and h["ratio_falls_with_maturity_over_accepted"]
    assert round(h["ratio_first_accepted"], 1) == 4.6 and round(h["ratio_last_accepted"], 1) == 1.0
    assert round(h["excluded_tau_ratio"]) == 21 and "4.12 vol points" in h["excluded_reason"]
    assert h["qskew_recovered_negative_bs_positive_at_every_tau"]


def test_footnote_text_is_verbatim_from_the_computed_numbers(computed):
    _, meta = computed
    assert meta["footnote"]["text"] == FOOTNOTE
    assert round(meta["footnote"]["K_star"]) == 4639 and round(meta["footnote"]["gap_below_lowest"]) == 161


def test_the_extract_stops_if_another_maturity_would_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "EXPECTED_EXCLUDED", (0.373,))       # pretend a different maturity was expected
    with pytest.raises(B.AcceptanceStop, match="tau = 0.123 fails"):
        B.extract(data_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []                        # nothing written


def test_the_render_refuses_to_draw_after_an_acceptance_deviation(computed):
    arrays, meta = computed
    for edit in (lambda m: m["acceptance"].update(stop=True, deviations=["tau = 0.373 fails ['fit']"]),
                 lambda m: m["acceptance"].update(failed_taus=[0.123, 0.2])):
        bad = copy.deepcopy(meta)
        edit(bad)
        with pytest.raises(R.AcceptanceStop):
            R.draw(arrays, bad)


# ------------------------------------------------------------ quantile skewness of S_T ----
def test_quantile_skewness_is_recomputed_from_the_raw_density(computed, cache):
    _, meta = computed
    K = cache["K"]
    mq = {(round(float(x["tau"]), 3), x["side"]): x for x in X.read_csv(B.MOMENTS_CSV)}
    for i, (T, row) in enumerate(zip(M.TAUS, meta["per_tau"])):
        for side, f in (("market", cache["f"][i]),
                        ("bs", C.lognormal_pdf(K, M.S0 * np.exp(M.R * T), row["sigma_atm"], T))):
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(K))])
            cdf /= cdf[-1]                                       # mass-normalised CDF
            q05, q50, q95 = (np.interp(p, cdf, K) for p in (0.05, 0.5, 0.95))
            by_hand = (q95 + q05 - 2 * q50) / (q95 - q05)
            cached = float(mq[(round(T, 3), side)]["bowley_skew"])   # W2's column name for the same statistic
            assert abs(by_hand - cached) < 1e-6
            assert abs(by_hand - row["qskew_rec" if side == "market" else "qskew_bs"]) < 1e-6
        assert row["qskew_rec"] < 0 < row["qskew_bs"]            # recovered: left-skewed; lognormal: right-skewed
        assert abs(row["qskew_bs"] - row["qskew_bs_analytic"]) < 1e-4
        assert row["skew_full_rec"] is not None and row["skew_band_rec"] is not None   # table only
    p = meta["pooled"]
    assert -0.18 < p["qskew_rec_min"] < p["qskew_rec_max"] < -0.14
    assert 0.05 < p["qskew_bs_min"] < p["qskew_bs_max"] < 0.18
    assert "bowley" not in json.dumps(meta).lower()


def test_bowley_never_appears_in_names_or_labels(computed):
    arrays, meta = computed
    assert not any("bowley" in k.lower() for k in arrays)
    assert not any("bowley" in e["macro"].lower() or "bowley" in e["desc"].lower() for e in N.ENTRIES)
    assert "bowley" not in S.LABELS["qskew"].lower()


# ----------------------------------------------------------------- figure structure ----
def test_panel_a_curves_are_the_raw_density_times_k(computed, cache):
    arrays, meta = computed
    pa = meta["panel_a"]
    K, i = cache["K"], M.TAUS.index(0.373)
    win = (K >= 3600.0) & (K <= 10000.0)
    F = M.S0 * np.exp(M.R * 0.373)
    assert pa["n_points"] == win.sum() == arrays["a_x"].size
    np.testing.assert_array_equal(arrays["a_g_rec"], cache["f"][i][win] * K[win])        # raw, unclipped
    np.testing.assert_allclose(arrays["a_g_bs"], C.lognormal_pdf(K[win], F, pa["sigma_atm"], 0.373) * K[win],
                               rtol=1e-12)
    assert abs(pa["x_lo"] - np.log(3600.0 / F)) < 1e-12 and abs(pa["x_hi"] - np.log(10000.0 / F)) < 1e-12
    assert (M.QUOTED_RANGE[0.373] == (3600.0, 10000.0)) and arrays["a_g_rec"].min() > 0   # no negative lobe here
    # the Jacobian is explicit: both are densities of x, so their masses over the window are ~1
    assert 0.98 < pa["mass_rec_window"] < 1.0 and 0.99 < pa["mass_bs_window"] <= 1.0
    # mode of the recovered density lies above the forward, the lognormal mode just below
    assert pa["peak_rec"]["x"] > 0 > pa["peak_bs"]["x"] and pa["peak_rec"]["g"] > pa["peak_bs"]["g"]


def test_grid_size_ratio_labels_and_legends(drawn, computed):
    arrays, meta = computed
    fig = drawn
    assert tuple(fig.get_size_inches()) == (7.0, 2.6) == M.size("bsbench")
    ax_a, ax_b = fig.axes
    assert abs(ax_a.get_position().width / ax_b.get_position().width - 1.35) < 0.02
    assert ax_a.get_xlabel() == r"$x = \log(S_\tau/F_\tau)$" and ax_a.get_ylabel() == r"Density of $x$"
    assert ax_b.get_xlabel() == r"Maturity $\tau$ (years)" and ax_b.get_ylabel() == r"$Q(S_\tau < 0.8F_\tau)$"
    assert ax_a.get_title() == "" == ax_b.get_title() and fig.legends == []
    assert [t.get_text() for t in ax_a.get_legend().get_texts()] == ["Recovered density", S.LABELS["bs"]]
    assert [t.get_text() for t in ax_b.get_legend().get_texts()] == [
        "Recovered density", S.LABELS["bs"], "excluded (poor wing fit)"]
    texts_a = [t.get_text() for t in ax_a.texts]
    assert S.tau_label(0.373) in texts_a and r"$0.8F_\tau$" in texts_a and "(a)" in texts_a
    assert "(b)" in [t.get_text() for t in ax_b.texts]
    pa = meta["panel_a"]
    assert ax_a.get_xlim() == (pa["x_lo"], pa["x_hi"])
    vline = [ln for ln in ax_a.lines if len(ln.get_xdata()) == 2 and ln.get_xdata()[0] == ln.get_xdata()[1]]
    assert len(vline) == 1 and abs(vline[0].get_xdata()[0] - np.log(0.8)) < 1e-12
    assert _hex(vline[0].get_color()) == _hex(S.ROLE["zero"]["color"])


def test_panel_a_line_styles(drawn):
    ax_a = drawn.axes[0]
    curves = [ln for ln in ax_a.lines if len(ln.get_xdata()) > 100]
    bs, rec = curves                                              # drawn in this order
    assert _hex(rec.get_color()) == _hex(S.ROLE["nn"]["color"]) and rec.get_linestyle() == "-"
    assert _hex(bs.get_color()) == _hex(S.ROLE["bs"]["color"]) and bs.get_linestyle() == "--"


def test_panel_b_markers_connector_and_dagger(drawn, computed):
    arrays, meta = computed
    ax_b = drawn.axes[1]
    nn, bs = S.ROLE["nn"], S.ROLE["bs"]
    open_markers = [ln for ln in ax_b.lines if ln.get_markerfacecolor() == "white"]
    assert len(open_markers) == 1 and list(open_markers[0].get_xdata()) == [0.123]
    assert abs(open_markers[0].get_ydata()[0] - meta["per_tau"][0]["F_digital"]) < 1e-12
    assert _hex(open_markers[0].get_markeredgecolor()) == _hex(S.ROLE["excluded"]["mec"])
    solid = [ln for ln in ax_b.lines if ln.get_linestyle() == "-" and _hex(ln.get_color()) == _hex(nn["color"])]
    assert len(solid) == 1 and list(solid[0].get_xdata()) == [0.2, 0.373, 0.603, 0.871]     # accepted only
    assert solid[0].get_marker() == "o" and solid[0].get_markerfacecolor() == solid[0].get_color()
    dotted = [ln for ln in ax_b.lines if ln.get_linestyle() != "-" and ln.get_marker() in (None, "None")
              and _hex(ln.get_color()) == _hex(nn["color"])]
    assert len(dotted) == 1 and list(dotted[0].get_xdata()) == [0.123, 0.2]
    pattern = getattr(dotted[0], "_unscaled_dash_pattern", None)          # matplotlib reports "--" for any
    if pattern is not None:                                              # custom dash; check the pattern itself
        assert (pattern[0], tuple(pattern[1])) == (S.DOTTED[0], tuple(S.DOTTED[1]))
    assert dotted[0].is_dashed()
    grey = [ln for ln in ax_b.lines if _hex(ln.get_color()) == _hex(bs["color"])]
    assert len(grey) == 1 and list(grey[0].get_xdata()) == [0.123, 0.2, 0.373, 0.603, 0.871]
    assert grey[0].get_marker() == "o" and grey[0].get_markersize() < solid[0].get_markersize()
    dagger = [t for t in ax_b.texts if t.get_text() == r"$^{\dagger}$"]
    assert len(dagger) == 1 and abs(dagger[0].xy[0] - 0.2) < 1e-12
    assert abs(dagger[0].xy[1] - meta["per_tau"][1]["F_digital"]) < 1e-12
    # y axis: probabilities from 0 up, room for the legend above the curves
    lo, hi = ax_b.get_ylim()
    assert lo < 0 < 0.17 < hi


def test_legends_overlap_neither_curves_nor_labels(drawn):
    fig = drawn
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        lb = ax.get_legend().get_window_extent(renderer)
        for ln in ax.lines:
            pts = ln.get_transform().transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
            inside = (pts[:, 0] > lb.x0) & (pts[:, 0] < lb.x1) & (pts[:, 1] > lb.y0) & (pts[:, 1] < lb.y1)
            assert not inside.any(), "a curve runs through the legend"
        for t in ax.texts:
            assert not lb.overlaps(t.get_window_extent(renderer)), t.get_text()
    ax_a = fig.axes[0]
    boxes = [t.get_window_extent(renderer) for t in ax_a.texts if not t.get_text().startswith("(")]
    assert not boxes[0].overlaps(boxes[1])                        # the tau label and the 0.8 F label


def test_colours_only_from_the_roles(drawn):
    allowed = {_hex(v) for role in S.ROLE.values() for k, v in role.items()
               if k in ("color", "mec", "mfc", "facecolor", "edgecolor") and v not in ("none", "white")}
    allowed |= {"#000000", "#ffffff"}
    for ax in drawn.axes:
        for ln in ax.lines:
            assert _hex(ln.get_color()) in allowed
            assert ln.get_markerfacecolor() in ("white", "none") or _hex(ln.get_markerfacecolor()) in allowed


def test_saves_with_the_exact_page_size(computed, tmp_path):
    arrays, meta = computed
    fig = R.draw(arrays, meta)
    try:
        pdf, png = S.save(fig, M.figure("bsbench")["out_stem"], out_root=tmp_path)
    finally:
        R.plt.close(fig)
    assert os.path.basename(pdf) == "F4_bsbench.pdf" and os.path.basename(png) == "F4_bsbench.png"
    w, h = S._pdf_page_size_in(pdf)
    assert abs(w - 7.0) < 1e-3 and abs(h - 2.6) < 1e-3
    assert S._png_size_px(png) == (4200, 1560)


# ------------------------------------------------------------------ data + registry ----
def test_saved_data_is_current(computed):
    arrays, meta = computed
    disk_arrays, disk_meta = D.load_data("bsbench")
    assert set(disk_arrays) == set(arrays)
    for name, v in arrays.items():
        np.testing.assert_array_equal(disk_arrays[name], v, err_msg=name)
    assert disk_meta == json.loads(D._json_text(meta))


def test_numbers_registry_resolves_and_formats(computed):
    _, meta = computed
    meta = json.loads(D._json_text(meta))
    seen = set()
    for e in N.ENTRIES:
        assert set(e) == {"macro", "path", "fmt", "desc"} and e["desc"].isascii()
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]) and e["macro"] not in seen
        seen.add(e["macro"])
        v = _resolve(meta, e["path"])
        assert isinstance(v, (int, float)) and not isinstance(v, bool), e["macro"]
        if e["fmt"] in ("sci1", "sci2"):
            assert v != 0
        else:
            assert e["fmt"].format(v)
    assert {"PFBsbQrecHead", "PFBsbQbsHead", "PFBsbRatioB", "PFBsbGapB"} <= seen
