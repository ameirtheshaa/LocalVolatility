"""Main Figure 4 (bsbench): the digital-price primary value and its cross-checks, the analytic
Black-Scholes value, the acceptance tests (only tau = 0.123 may fail), the quantile skewness, the
figure structure, saved data and the numbers registry."""
import collections
import copy
import json
import os
import re
import shutil
import subprocess

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib import image as mimage
from matplotlib.lines import Line2D
from matplotlib.offsetbox import DrawingArea, OffsetBox
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from scipy import ndimage as ndi
from scipy.stats import norm

from paper_figures import data_io as D
from paper_figures import make_numbers as MN
from paper_figures import manifest as M
from paper_figures import prov
from paper_figures import style as S
from paper_figures.extract import bsbench as B
from paper_figures.extract import ivsmile as X
from paper_figures.pfnumbers import bsbench as N
from paper_figures.pfnumbers import ivsmile as NI
from paper_figures.render import bsbench as R
from paper_figures.render import ivsmile as RI
from paper_figures.vendor import ivbs_core as C


# archive: every test reads only files inside paper_figures/ (the frozen W1/W2 snapshots, data/, out/)
# and calls only the archive-runnable extracts (ivsmile, bsbench)
pytestmark = pytest.mark.archive

FOOTNOTE = ("At " + chr(0x03C4) + " = 0.2, 0.8F_T = 4639, which is 161 points below the lowest quoted strike "
            "K = 4800, within the adopted 250-point support margin.")


@pytest.fixture(scope="module")
def computed():
    return B.compute()


@pytest.fixture(scope="module")
def ivs():
    """Figure 3's extraction, an independent code path for the residuals, the shortfall and q_min."""
    return X.compute()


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


# ------------------------------------------------------------------ R2 additions ----
def test_x_dotted_from_is_the_start_of_the_figure_3_upside_shortfall(computed, ivs):
    arrays, meta = computed
    _, ivs_meta = ivs
    rows = meta["per_tau"]
    blk = ivs_meta["upside_shortfall"]["per_tau"][0]                       # tau = 0.373 in figure 3
    c = rows[2]
    assert c["K_dotted_from"] == blk["K_s"] == 7200.0 and abs(c["x_dotted_from"] - blk["x_s"]) < 1e-15
    assert round(c["x_dotted_from"], 2) == 0.21 and c["n_dotted_quotes"] == blk["n"] == 18
    pa = meta["panel_a"]
    assert pa["x_dotted_from"] == c["x_dotted_from"] and pa["K_dotted_from"] == 7200.0
    # the 3-vol-point rule is kept alongside (a later start): K = 7800, x = 0.29
    assert c["K_misfit"] == pa["K_misfit"] == 7800.0 and round(c["x_misfit"], 2) == 0.29
    assert c["x_misfit"] > c["x_dotted_from"] and c["n_misfit_quotes"] == 12 < c["n_dotted_quotes"]
    # recompute the 3-vol-point start from figure 3's residuals (an independent code path)
    ivs_arrays = ivs[0]
    for i, row in enumerate(rows):
        sel = ivs_arrays["q_tau_idx"] == i
        K, x, res = ivs_arrays["q_K"][sel], ivs_arrays["q_x"][sel], ivs_arrays["q_res_nn_mkt_vp"][sel]
        F = ivs_arrays["F"][i]
        js = next((j for j in range(K.size) if K[j] > F and np.all(np.abs(res[j:]) > 3.0)), None)
        assert (row["K_misfit"] is None) == (js is None)
        if js is not None:
            assert row["K_misfit"] == K[js] and abs(row["x_misfit"] - x[js]) < 1e-12
    # only tau = 0.373 has a 3-vol-point misfit wing; the shortfall rule also fires for 0.603 (one quote) and 0.871
    assert [r["K_misfit"] for r in rows] == [None, None, 7800.0, None, None]
    assert [r["K_dotted_from"] for r in rows] == [None, None, 7200.0, 8000.0, 8400.0]


def test_x95_is_the_log_moneyness_of_the_95_percent_quantile_of_the_raw_density(computed):
    _, meta = computed
    for row in meta["per_tau"]:
        q05, q50, q95 = row["qskew_quantiles_rec"]
        assert abs(row["x95"] - np.log(q95 / row["F"])) < 1e-12 and abs(row["x05"] - np.log(q05 / row["F"])) < 1e-12
        assert abs(row["x50"] - np.log(q50 / row["F"])) < 1e-12
    assert [round(r["x95"], 2) for r in meta["per_tau"]][2:] == [0.18, 0.23, 0.27]
    # the 95% quantile of every accepted maturity >= 0.373 lies at or beyond 0.17: in the wing where the
    # network smile starts to depart from the market (figure 3); at tau = 0.373 it is just left of the dotted part
    assert meta["per_tau"][2]["x95"] < meta["per_tau"][2]["x_dotted_from"]


def _quote_skew_by_hand(Kq, Pq, T):
    """Independent re-implementation of the first-difference quantile skewness (plain loops)."""
    Q, mid = [], []
    for j in range(len(Kq) - 1):
        mid.append(0.5 * (Kq[j] + Kq[j + 1]))
        Q.append(1.0 + np.exp(M.R * T) * (Pq[j + 1] - Pq[j]) / (Kq[j + 1] - Kq[j]))
    cross = {}
    for p in (0.05, 0.5, 0.95):
        j = next((j for j in range(len(Q)) if Q[j] >= p), None)
        cross[p] = None if (j is None or j == 0) else (
            mid[j - 1] + (p - Q[j - 1]) / (Q[j] - Q[j - 1]) * (mid[j] - mid[j - 1]), (mid[j - 1], mid[j]))
    nonmono = sum(1 for j in range(len(Q) - 1) if Q[j + 1] < Q[j])
    return Q, mid, cross, nonmono


def _skew(a, b, c):
    return (c + a - 2 * b) / (c - a)


def test_quote_based_quantile_skewness_is_recomputed_and_honest_about_what_is_defined(computed, cache):
    _, meta = computed
    for i, (T, row) in enumerate(zip(M.TAUS, meta["per_tau"])):
        Kq, Pq = cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"]
        Q, mid, cross, nonmono = _quote_skew_by_hand(Kq, Pq, T)
        qq = row["quote_qskew"]
        assert qq["n_nonmonotone"] == nonmono and abs(qq["Q_low_pct"] - 100 * Q[0]) < 1e-12
        # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
        np.testing.assert_allclose(qq["K_mid_low"], mid[0], rtol=1e-14, atol=1e-15)
        defined = all(v is not None for v in cross.values())
        assert qq["defined"] is defined
        if defined:
            (q05, i05), (q50, i50), (q95, i95) = cross[0.05], cross[0.5], cross[0.95]
            corners = [_skew(a, b, c) for a in i05 for b in i50 for c in i95]
            assert abs(qq["skew"] - _skew(q05, q50, q95)) < 1e-12
            assert abs(qq["lo"] - min(corners)) < 1e-12 and abs(qq["hi"] - max(corners)) < 1e-12
            assert qq["lo"] <= qq["skew"] <= qq["hi"]
            assert abs(qq["q05"] - q05) < 1e-9 and qq["skew_ub"] is None
            np.testing.assert_allclose(qq["q05_interval"], list(i05), rtol=1e-14, atol=1e-15)       # tolerance as above
        else:
            assert qq["skew"] is None and qq["lo"] is None and qq["hi"] is None
            assert cross[0.05] is None and Q[0] >= 0.05                    # the 5% level is below the lowest midpoint
            (q50, i50), (q95, i95) = cross[0.5], cross[0.95]
            assert abs(qq["skew_ub"] - _skew(mid[0], q50, q95)) < 1e-12     # 5% quantile clamped at that midpoint
            assert abs(qq["hi_ub"] - max(_skew(mid[0], b, c) for b in i50 for c in i95)) < 1e-12
            assert qq["skew_ub"] <= qq["hi_ub"]
    rows = meta["per_tau"]
    # the referee's numbers: tau = 0.123 about -0.01, 0.373 about -0.13, 0.603 about -0.15
    assert [rows[i]["quote_qskew"]["defined"] for i in range(5)] == [True, False, True, True, False]
    assert abs(rows[0]["quote_qskew"]["skew"] + 0.01) < 0.01 and abs(rows[2]["quote_qskew"]["skew"] + 0.13) < 0.01
    assert abs(rows[3]["quote_qskew"]["skew"] + 0.15) < 0.01
    # tau = 0.2: Q at the lowest interval is about 7% > 5% (undefined); tau = 0.871: 5.8% (undefined by the rule)
    assert round(rows[1]["quote_qskew"]["Q_low_pct"], 1) == 7.0 and round(rows[4]["quote_qskew"]["Q_low_pct"], 1) == 5.8
    assert [r["quote_qskew"]["n_nonmonotone"] for r in rows] == [7, 6, 13, 2, 3]
    # resolution is about +-0.1 where defined (the interval is not a statistical interval)
    for i in (0, 2, 3):
        qq = rows[i]["quote_qskew"]
        assert 0.05 < qq["hi"] - qq["lo"] < 0.3


def test_the_quote_skew_sign_booleans_and_what_they_cover(computed):
    _, meta = computed
    qs = meta["quote_qskew"]
    # the required boolean, at the top level of the JSON
    assert meta["quote_qskew_negative_all_defined_ge_0373"] is True
    assert qs["negative_all_defined_ge_0373"] is True
    # ... but it only speaks for the DEFINED maturities >= 0.373 (0.373, 0.603); tau = 0.871 is undefined
    assert qs["defined_taus_ge_0373"] == [0.373, 0.603] and qs["undefined_taus_ge_0373"] == [0.871]
    assert qs["defined_taus"] == [0.123, 0.373, 0.603] and qs["undefined_taus"] == [0.2, 0.871]
    for i in (2, 3):
        q = meta["per_tau"][i]["quote_qskew"]
        assert q["skew"] < 0 and q["hi"] < 0
    # tau = 0.871 only has an upper bound (5% quantile clamped at the lowest midpoint), and it is negative
    q871 = meta["per_tau"][4]["quote_qskew"]
    assert q871["skew_ub"] < 0 and q871["hi_ub"] < 0 and qs["negative_ge_0373_incl_upper_bounds"] is True
    assert round(q871["skew_q05_at_lowest_quote"], 2) == -0.18        # the referee's figure: q05 put at K = 3600
    # tau = 0.123 is not claimed negative: its resolution interval contains zero
    q123 = meta["per_tau"][0]["quote_qskew"]
    assert q123["lo"] < 0 < q123["hi"]


def _bs_prices(Kq, T, sigma):
    """Black-Scholes calls, own formula (q = 0), for the negative control with a lognormal."""
    F = M.S0 * np.exp(M.R * T)
    v = sigma * np.sqrt(T)
    d1 = (np.log(M.S0 / Kq) + (M.R + 0.5 * sigma ** 2) * T) / v
    return M.S0 * norm.cdf(d1) - Kq * np.exp(-M.R * T) * norm.cdf(d1 - v) + 0.0 * F


def test_quote_skew_is_negative_at_every_accepted_maturity_with_upper_bounds_where_needed(computed, cache):
    _, meta = computed
    qs = meta["quote_qskew"]
    accepted = [0.2, 0.373, 0.603, 0.871]
    assert qs["accepted_taus"] == accepted
    by_hand = []
    for T in accepted:
        i = M.TAUS.index(T)
        Kq, Pq = cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"]
        Q, mid, cross, nonmono = _quote_skew_by_hand(Kq, Pq, T)
        row = meta["per_tau"][i]["quote_qskew"]
        # the 50% and 95% levels must be bracketed INSIDE the quoted range, by two consecutive midpoints
        assert cross[0.5] is not None and cross[0.95] is not None, T
        assert row["q50_bracketed"] is True and row["q95_bracketed"] is True
        for p in (0.5, 0.95):
            (a, b), j = cross[p][1], mid.index(cross[p][1][1])
            assert Kq.min() < a < b < Kq.max() and mid[j - 1] == a              # inside the quoted strikes
            assert Q[j - 1] < p <= Q[j]                                          # a genuine bracket of the level
        # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
        np.testing.assert_allclose(row["q50_interval"], list(cross[0.5][1]), rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(row["q95_interval"], list(cross[0.95][1]), rtol=1e-14, atol=1e-15)
        if cross[0.05] is None:                                                  # tau = 0.2, 0.871: undefined
            assert Q[0] > 0.05 and row["q05_bracketed"] is False and row["q05_upper_bounded"] is True
            assert row["defined"] is False and mid[0] == row["K_mid_low"]          # q05 < lowest midpoint
            (a50, _), (_, b95) = cross[0.5][1], cross[0.95][1]
            hi_ub = (b95 + mid[0] - 2 * a50) / (b95 - mid[0])                    # q05 -> mid[0], q95 -> top, q50 -> bottom
            assert abs(row["hi_ub"] - hi_ub) < 1e-12 and hi_ub < 0
            ok = True
        else:                                                                    # tau = 0.373, 0.603: defined
            assert row["defined"] is True and row["q05_bracketed"] is True and row["q05_upper_bounded"] is False
            corners = [_skew(a, b, c) for a in cross[0.05][1] for b in cross[0.5][1] for c in cross[0.95][1]]
            assert abs(row["hi"] - max(corners)) < 1e-12
            ok = bool(max(corners) < 0)
        assert row["negative_incl_upper_bound"] is ok
        by_hand.append(ok)
    # the explicit numbers of the argument: tau = 0.2 and tau = 0.871
    r2, r8 = meta["per_tau"][1]["quote_qskew"], meta["per_tau"][4]["quote_qskew"]
    assert (r2["q95_interval"], r2["q50_interval"], r2["K_mid_low"]) == ([6550.0, 6650.0], [5775.0, 5825.0], 4850.0)
    assert abs(r2["hi_ub"] - (6650 + 4850 - 2 * 5775) / 1800) < 1e-12 and round(r2["hi_ub"], 3) == -0.028
    assert (r8["q95_interval"], r8["q50_interval"], r8["K_mid_low"]) == ([7500.0, 7700.0], [5950.0, 6050.0], 3700.0)
    assert abs(r8["hi_ub"] - (7700 + 3700 - 2 * 5950) / 4000) < 1e-12 and r8["hi_ub"] == -0.125
    assert round(r2["Q_low_pct"], 1) == 7.0 and round(r8["Q_low_pct"], 1) == 5.8
    # the required boolean
    assert qs["negative_incl_upper_bound_by_accepted_tau"] == by_hand == [True, True, True, True]
    assert qs["negative_all_accepted_incl_upper_bounds"] is True
    assert meta["per_tau"][0]["quote_qskew"]["negative_incl_upper_bound"] is False       # tau = 0.123: interval holds 0
    assert [rw["tau"] for rw in meta["per_tau"] if rw["quote_qskew"]["negative_incl_upper_bound"]] == [0.2, 0.373, 0.603, 0.871]


def test_negative_controls_for_the_sign_claim(cache):
    """The condition must FAIL when an ingredient is missing: q95 or q50 unbracketed, or a non-negative bound."""
    T, i = 0.2, 1
    Kq, Pq = cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"]
    full = B.quote_qskew(Kq, Pq, M.R, T)
    assert full["defined"] is False and full["negative_incl_upper_bound"] is True and B.negative_incl_upper_bound(full)
    # (1) q95 unbracketed: drop the strikes above 6300, so Q never reaches 95% inside the quoted range
    n95 = int(np.searchsorted(Kq, 6300.0, side="right"))
    Q95 = 1.0 + np.exp(M.R * T) * np.diff(Pq[:n95]) / np.diff(Kq[:n95])
    assert Q95.max() < 0.95
    c1 = B.quote_qskew(Kq[:n95], Pq[:n95], M.R, T)
    assert c1["q95_bracketed"] is False and c1["q50_bracketed"] is True and c1["q05_upper_bounded"] is True
    assert c1["hi_ub"] is None and c1["negative_incl_upper_bound"] is False and not B.negative_incl_upper_bound(c1)
    # (2) q50 unbracketed as well (only strikes up to 5400): no upper bound either
    n50 = int(np.searchsorted(Kq, 5400.0, side="right"))
    c2 = B.quote_qskew(Kq[:n50], Pq[:n50], M.R, T)
    assert c2["q50_bracketed"] is False and c2["q95_bracketed"] is False and c2["negative_incl_upper_bound"] is False
    # (3) q05 not upper-bounded and the series undefined: tau = 0.373 cut at 6400 (Q starts at 1.4% < 5%)
    i3 = 2
    K3, P3 = cache[f"quotes_K_{i3}"], cache[f"quotes_P_{i3}"]
    n3 = int(np.searchsorted(K3, 6400.0, side="right"))
    c3 = B.quote_qskew(K3[:n3], P3[:n3], M.R, 0.373)
    assert c3["defined"] is False and c3["q05_bracketed"] is True and c3["q05_upper_bounded"] is False
    assert c3["q95_bracketed"] is False and c3["negative_incl_upper_bound"] is False
    # (4) a lognormal has POSITIVE price skewness: the claim fails although everything is bracketed
    i4, T4 = 4, 0.871
    K4 = cache[f"quotes_K_{i4}"]
    c4 = B.quote_qskew(K4, _bs_prices(K4, T4, 0.2183), M.R, T4)
    assert c4["defined"] is True and c4["skew"] > 0.0 and c4["hi"] > 0.0
    assert c4["negative_incl_upper_bound"] is False
    # (5) the aggregate flips when one maturity fails: replace the stored flag of tau = 0.2 by the control's
    flags = [True, True, True, True]
    flags[0] = c1["negative_incl_upper_bound"]
    assert not all(flags)


def test_network_vs_market_atm_vol_and_the_sensitivity_of_the_benchmark(computed, cache):
    _, meta = computed
    K, S0, r = cache["K"], M.S0, M.R
    for i, (T, row) in enumerate(zip(M.TAUS, meta["per_tau"])):
        F = S0 * np.exp(r * T)
        # network ATM vol: BS implied vol of C_nn interpolated at K = F (own bisection, no vendored solver)
        c_f = float(np.interp(F, K, cache["C_nn"][i]))

        def price(sig, F=F, T=T):
            v = sig * np.sqrt(T)
            d1 = (np.log(S0 / F) + (r + 0.5 * sig ** 2) * T) / v
            return S0 * norm.cdf(d1) - F * np.exp(-r * T) * norm.cdf(d1 - v)

        lo, hi = 0.01, 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if price(mid) < c_f else (lo, mid)
        assert abs(row["sigma_atm_nn"] - 0.5 * (lo + hi)) < 1e-8
        assert abs(row["sigma_gap_vp"] - 100 * (row["sigma_atm_nn"] - row["sigma_atm"])) < 1e-12
        # dQ_BS/dsigma, percentage points per vol point: central difference of N(-d2)
        Ks, sg = 0.8 * F, row["sigma_atm"]

        def qbs(sig):
            return norm.cdf((np.log(Ks / F) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T)))

        fd = (qbs(sg + 5e-5) - qbs(sg - 5e-5)) / 1e-4          # +-0.005 vol point
        assert abs(row["dqds_pp_per_volpt"] - fd) / fd < 1e-6
        assert abs(row["excess_equiv_vol_vp"] - row["diff_pp"] / row["dqds_pp_per_volpt"]) < 1e-12
        assert abs(row["Q_bs_nn"] - qbs(row["sigma_atm_nn"])) < 1e-12
        assert abs(row["diff_pp_nn"] - 100 * (row["F_digital"] - row["Q_bs_nn"])) < 1e-12
    gaps = [r["sigma_gap_vp"] for r in meta["per_tau"]]
    assert all(g > 0 for g in gaps)                                      # the network's ATM vol is higher
    assert abs(meta["pooled"]["sigma_gap_min"] - min(gaps)) < 1e-12 and abs(meta["pooled"]["sigma_gap_max"] - max(gaps)) < 1e-12
    assert (round(min(gaps), 2), round(max(gaps), 2)) == (0.06, 0.84)
    # every accepted maturity, not just 0.871: the excess expressed as an ATM-vol change
    eq = {T: r["excess_equiv_vol_vp"] for T, r in zip(M.TAUS, meta["per_tau"])}
    assert [round(eq[T], 1) for T in (0.2, 0.373, 0.603, 0.871)] == [10.6, 3.5, 1.5, 0.4]
    assert round(meta["per_tau"][4]["diff_pp_nn"], 1) == 0.4 and round(meta["per_tau"][4]["diff_pp"], 1) == 0.5
    assert [round(meta["per_tau"][i]["dqds_pp_per_volpt"], 2) for i in (1, 2, 3, 4)] == [0.26, 0.84, 1.20, 1.34]


def test_tau_0p2_is_an_extrapolation(computed, cache):
    _, meta = computed
    row = meta["per_tau"][1]
    Kq, Pq = cache["quotes_K_1"], cache["quotes_P_1"]
    k_mid = 0.5 * (Kq[0] + Kq[1])
    q_quote = 1.0 + np.exp(M.R * 0.2) * (Pq[1] - Pq[0]) / (Kq[1] - Kq[0])
    low = row["quote_low_mid"]
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose([low["K"], k_mid], 4850.0, rtol=1e-14, atol=1e-15)
    assert abs(low["Q_quote_pct"] - 100 * q_quote) < 1e-12
    h = 10.0
    q_nn = 1.0 + np.exp(M.R * 0.2) * (np.interp(k_mid + h, cache["K"], cache["C_nn"][1])
                                      - np.interp(k_mid - h, cache["K"], cache["C_nn"][1])) / (2 * h)
    assert abs(low["Q_nn_pct"] - 100 * q_nn) < 1e-12
    assert (round(low["Q_quote_pct"], 1), round(low["Q_nn_pct"], 1)) == (7.0, 5.9)
    assert round(row["qskew_quantiles_rec"][0]) == 4785 < Kq[0]            # q05 of the raw density < lowest quote 4800
    assert row["quote_qskew"]["defined"] is False


def test_accepted_only_ranges_and_the_tolerance_interval(computed):
    _, meta = computed
    rows, p, acc = meta["per_tau"], meta["pooled"], meta["acceptance"]
    accepted = [r for r in rows if r["acc"]["accepted"]]
    assert [r["tau"] for r in accepted] == [0.2, 0.373, 0.603, 0.871]
    assert abs(p["qskew_rec_acc_min"] - min(r["qskew_rec"] for r in accepted)) < 1e-15
    assert abs(p["qskew_rec_acc_max"] - max(r["qskew_rec"] for r in accepted)) < 1e-15
    assert abs(p["qskew_bs_acc_min"] - min(r["qskew_bs"] for r in accepted)) < 1e-15
    assert abs(p["qskew_bs_acc_max"] - max(r["qskew_bs"] for r in accepted)) < 1e-15
    assert [round(v, 3) for v in (p["qskew_rec_acc_min"], p["qskew_rec_acc_max"], p["qskew_bs_acc_min"],
                                  p["qskew_bs_acc_max"])] == [-0.169, -0.146, 0.074, 0.166]
    # tolerances for which tau = 0.123 is the ONLY excluded maturity
    lo, hi = acc["tolerance_robust_lo"], acc["tolerance_robust_hi"]
    err = {r["tau"]: r["acc"]["abs_iv_err_vp"] for r in rows}
    assert lo == max(err[t] for t in (0.2, 0.373, 0.603, 0.871)) and hi == err[0.123]
    assert (round(lo, 3), round(hi, 2)) == (0.517, 4.12)
    for tol, only_0123_fails in ((lo, True), ((lo + hi) / 2, True), (hi - 1e-9, True), (lo - 1e-3, False), (hi, False)):
        failing = [t for t, e in err.items() if e > tol]
        assert (failing == [0.123]) is only_0123_fails, (tol, failing)
    # the support test does not depend on the tolerance and passes everywhere
    assert all(r["acc"]["pass_support"] for r in rows)


def test_arbitrage_bound_matches_figure_3_and_is_small_next_to_the_smallest_difference(computed, ivs):
    _, meta = computed
    _, ivs_meta = ivs
    sa = ivs_meta["static_arbitrage"]["per_tau"]
    for row, a in zip(meta["per_tau"], sa):
        assert abs(row["arb_cdf_negativity_bound"] - abs(a["q_min"])) < 1e-15        # same grid, same h = 10
    p = meta["pooled"]
    assert abs(p["arb_cdf_negativity_bound_max"] - abs(ivs_meta["static_arbitrage"]["q_min_all"])) < 1e-15
    diffs = [abs(r["F_digital"] - r["Q_bs"]) for r in meta["per_tau"] if r["acc"]["accepted"]]
    assert abs(p["smallest_abs_diff_accepted"] - min(diffs)) < 1e-15 and abs(min(diffs) - 0.00499) < 1e-5
    assert p["arb_bound_over_min_diff"] < 0.1 and abs(p["arb_bound_over_min_diff"] - p["arb_cdf_negativity_bound_max"] / min(diffs)) < 1e-12


def test_r2_macro_values_and_stored_bounds(computed):
    _, meta = computed
    meta = json.loads(D._json_text(meta))
    by_name = {e["macro"]: e for e in N.ENTRIES}
    assert not [e for e in N.ENTRIES if "bound" in e]                    # directed rounding lives in the data
    got = {name: MN.format_value(_resolve(meta, e["path"]), e["fmt"])[0] for name, e in by_name.items()}
    want = {
        "PFBsbXmisfitC": "0.29", "PFBsbKmisfitC": "7800", "PFBsbXdotC": "0.21", "PFBsbKdotC": "7200",
        "PFBsbXqnfC": "0.18", "PFBsbXqnfD": "0.23", "PFBsbXqnfE": "0.27",
        "PFBsbQskewQuoteA": "-0.01", "PFBsbQskewQuoteC": "-0.13", "PFBsbQskewQuoteD": "-0.15",
        "PFBsbQskewQuoteRangeLoC": "-0.21", "PFBsbQskewQuoteRangeHiC": "-0.09",
        "PFBsbQskewQuoteRangeLoD": "-0.19", "PFBsbQskewQuoteRangeHiD": "-0.02",
        "PFBsbQskewQuoteRangeLoA": "-0.09", "PFBsbQskewQuoteRangeHiA": "0.11",
        "PFBsbQskewQuoteUbE": "-0.15", "PFBsbQskewQuoteHiUbE": "-0.12", "PFBsbQskewQuoteUbB": "-0.09",
        "PFBsbQskewQuoteHiUbB": "-0.02",
        "PFBsbSigmaGapMin": "0.06", "PFBsbSigmaGapMax": "0.84",
        "PFBsbDQdSigmaB": "0.26", "PFBsbDQdSigmaC": "0.84", "PFBsbDQdSigmaD": "1.20", "PFBsbDQdSigmaE": "1.34",
        "PFBsbExcessVolB": "10.6", "PFBsbExcessVolC": "3.5", "PFBsbExcessVolD": "1.5", "PFBsbExcessVolE": "0.4",
        "PFBsbDiffPpNnE": "0.4", "PFBsbIvErrE": "-0.3",
        "PFBsbKlowMidB": "4850", "PFBsbQquoteLowB": "7.0", "PFBsbQnnLowB": "5.9", "PFBsbQfiveB": "4785",
        "PFBsbQskewRecAccMin": "-0.17", "PFBsbQskewRecAccMax": "-0.15", "PFBsbQskewBsAccMin": "0.07",
        "PFBsbQskewBsAccMax": "0.17", "PFBsbTolRobustLo": "0.6", "PFBsbTolRobustHi": "4.1",
        "PFBsbArbBound": "3.0e-04"}
    for name, value in want.items():
        assert got[name] == value, (name, got[name], value)
    # the stored bounds really are bounds of the exact values: intervals enclose, upper bounds sit above,
    # the tolerance interval lies INSIDE the true one, the arbitrage bound is rounded up
    for i in (0, 2, 3):
        q = meta["per_tau"][i]["quote_qskew"]
        assert q["lo_bound"] <= q["lo"] <= q["skew"] <= q["hi"] <= q["hi_bound"]
    for i in (1, 4):
        q = meta["per_tau"][i]["quote_qskew"]
        assert q["skew_ub"] <= q["skew_ub_bound"] and q["hi_ub"] <= q["hi_ub_bound"] < 0
    acc, pooled = meta["acceptance"], meta["pooled"]
    assert acc["tolerance_robust_lo"] <= acc["tolerance_robust_lo_bound"] < acc["tolerance_robust_hi_bound"] <= acc["tolerance_robust_hi"]
    assert pooled["arb_cdf_negativity_bound_max"] <= pooled["arb_cdf_negativity_bound_max_bound"]
    # the macros for the undefined maturities are explicitly upper bounds and no point value exists there
    assert meta["per_tau"][1]["quote_qskew"]["skew"] is None and meta["per_tau"][4]["quote_qskew"]["skew"] is None


# ------------------------------------------------------------------ R3 additions ----
def _bracket_by_hand(Kq, Pq, T):
    """Independent re-implementation (plain loops) of the model-free bracket of Q(S_T < 0.8 F_T)."""
    Q, mid, _, _ = _quote_skew_by_hand(Kq, Pq, T)
    Ks = 0.8 * M.S0 * np.exp(M.R * T)
    hw = [2 * 0.0005 * np.exp(M.R * T) / (Kq[j + 1] - Kq[j]) for j in range(len(Kq) - 1)]
    if Ks < mid[0]:                                           # below the first midpoint: an upper bound only
        return dict(kind="upper_bound", ub=Q[0], m_b=mid[0], hw=hw[0], Ks=Ks)
    a = max(j for j in range(len(mid)) if mid[j] <= Ks)
    return dict(kind="bracket", m_a=mid[a], m_b=mid[a + 1], lo=min(Q[a], Q[a + 1]), hi=max(Q[a], Q[a + 1]),
                hw=max(hw[a], hw[a + 1]), Ks=Ks)


def test_quote_brackets_are_recomputed_by_hand_and_match_the_table(computed, cache):
    _, meta = computed
    table = {0.123: (4550.0, 4650.0, 1.57, 1.66), 0.373: (4650.0, 4750.0, 7.59, 7.59),      # m_a, m_b, lo %, hi %
             0.603: (4700.0, 4900.0, 12.44, 15.44), 0.871: (4700.0, 4900.0, 16.13, 18.56)}
    for i, (T, row) in enumerate(zip(M.TAUS, meta["per_tau"])):
        qb = row["quote_bracket"]
        hand = _bracket_by_hand(cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"], T)
        assert qb["kind"] == hand["kind"] and abs(row["K_star"] - hand["Ks"]) < 1e-9
        assert abs(qb["rounding_halfwidth"] - hand["hw"]) < 1e-15 and 4e-6 < qb["rounding_halfwidth"] < 1.1e-5
        nn = row["F_digital"]
        if hand["kind"] == "bracket":
            m_a, m_b, lo, hi = table[T]
            # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
            np.testing.assert_allclose([qb["m_a"], qb["m_b"]], [hand["m_a"], hand["m_b"]], rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose([hand["m_a"], hand["m_b"]], [m_a, m_b], rtol=1e-14, atol=1e-15)
            assert m_a <= row["K_star"] <= m_b
            assert abs(qb["Q_lo"] - hand["lo"]) < 1e-14 and abs(qb["Q_hi"] - hand["hi"]) < 1e-14
            assert (round(qb["Q_lo_pct"], 2), round(qb["Q_hi_pct"], 2)) == (lo, hi)
            assert qb["Q_lo"] <= qb["Q_hi"] and qb["Q_ub"] is None and qb["monotone"] is True
            assert abs(qb["nn_minus_lo_pp"] - (100 * nn - qb["Q_lo_pct"])) < 1e-9
            assert abs(qb["nn_minus_hi_pp"] - (100 * nn - qb["Q_hi_pct"])) < 1e-9
            assert qb["nn_inside"] == bool(hand["lo"] <= nn <= hand["hi"])
            assert abs(qb["nn_outside_pp"] - 100 * max(hand["lo"] - nn, nn - hand["hi"], 0.0)) < 1e-9
            assert qb["quotes_exceed_bs"] == bool(hand["lo"] > row["Q_bs"])
        else:                                              # tau = 0.2: 0.8 F lies below the first midpoint
            assert T == 0.2 and qb["m_a"] is None
            np.testing.assert_allclose([qb["m_b"], hand["m_b"]], 4850.0, rtol=1e-14, atol=1e-15)    # tolerance as above
            assert qb["Q_lo"] is None and qb["Q_hi"] is None and abs(qb["Q_ub"] - hand["ub"]) < 1e-14
            assert round(qb["Q_ub_pct"], 2) == 7.01 and qb["nn_inside"] is True        # NN: 3.54% < 7.01%
            assert qb["quotes_exceed_bs"] is None and qb["nn_outside_pp"] == 0.0
    # the table of the brief: NN 1.29 / 7.71 / 12.27 / 16.53 % and Black-Scholes 4.73 / 10.44 / 16.03 %
    assert [round(100 * meta["per_tau"][i]["F_digital"], 2) for i in (0, 2, 3, 4)] == [1.29, 7.71, 12.27, 16.53]
    assert [round(100 * meta["per_tau"][i]["Q_bs"], 2) for i in (2, 3, 4)] == [4.73, 10.44, 16.03]
    # degenerate: the prices are collinear at tau = 0.373, so both neighbouring first differences coincide
    q373 = meta["per_tau"][2]["quote_bracket"]
    assert q373["degenerate"] is True and abs(q373["Q_hi"] - q373["Q_lo"]) < 1e-12
    assert [meta["per_tau"][i]["quote_bracket"]["degenerate"] for i in (0, 3, 4)] == [False, False, False]
    # the excluded maturity keeps its bracket; the network sits BELOW it there (the misfit behind the exclusion)
    q123 = meta["per_tau"][0]["quote_bracket"]
    assert q123["nn_inside"] is False and q123["nn_minus_lo_pp"] < 0 and q123["nn_minus_hi_pp"] < q123["nn_minus_lo_pp"]


def test_quote_bracket_edge_cases_and_the_negative_controls_of_the_booleans(computed, cache):
    _, meta = computed
    rows = meta["per_tau"]
    inside = [2, 3, 4]                                                 # accepted maturities with 0.8 F inside the quotes
    # (1) quotes that ARE Black-Scholes prices must not exceed the benchmark: the boolean is False
    for i in inside:
        T, row = M.TAUS[i], rows[i]
        Kq = cache[f"quotes_K_{i}"]
        qb = B.quote_bracket(Kq, _bs_prices(Kq, T, row["sigma_atm"]), row["K_star"], M.R, T, row["F_digital"],
                             row["Q_bs"])
        assert qb["kind"] == "bracket" and qb["quotes_exceed_bs"] is False
        assert qb["Q_lo"] <= row["Q_bs"] + 1e-6 and qb["Q_hi"] >= row["Q_bs"] - 1e-6        # it brackets Q_BS
    # (2) the aggregate over the accepted maturities flips as soon as one of them does not exceed Black-Scholes
    flags = [rows[i]["quote_bracket"]["quotes_exceed_bs"] for i in inside]
    assert flags == [True, True, True] and all(flags) and not all(flags[:2] + [False])
    # (3) the distance outside the bracket: zero inside, otherwise the gap in percentage points
    Kq, Pq, T = cache["quotes_K_3"], cache["quotes_P_3"], 0.603
    ks, bs = rows[3]["K_star"], rows[3]["Q_bs"]
    lo, hi = B.quote_bracket(Kq, Pq, ks, M.R, T, 0.1, bs)["Q_lo"], B.quote_bracket(Kq, Pq, ks, M.R, T, 0.1, bs)["Q_hi"]
    mid_nn = B.quote_bracket(Kq, Pq, ks, M.R, T, 0.5 * (lo + hi), bs)
    assert mid_nn["nn_inside"] is True and mid_nn["nn_outside_pp"] == 0.0
    below = B.quote_bracket(Kq, Pq, ks, M.R, T, lo - 0.01, bs)
    above = B.quote_bracket(Kq, Pq, ks, M.R, T, hi + 0.02, bs)
    assert below["nn_inside"] is False and abs(below["nn_outside_pp"] - 1.0) < 1e-9
    assert above["nn_inside"] is False and abs(above["nn_outside_pp"] - 2.0) < 1e-9
    # (4) the other branches of the rule: K* exactly at a midpoint, K* above the last midpoint
    mid, Q = B.quote_cdf(Kq, Pq, M.R, T)
    at = B.quote_bracket(Kq, Pq, float(mid[5]), M.R, T, 0.1, bs)
    assert at["kind"] == "bracket" and at["m_a"] == mid[5] and at["m_b"] == mid[6]
    top = B.quote_bracket(Kq, Pq, 1e9, M.R, T, 0.99, 0.5)
    assert top["kind"] == "lower_bound" and top["Q_lb"] == Q[-1] and top["Q_lo"] is None and top["Q_ub"] is None


def test_quote_bracket_booleans_and_the_tolerance(computed, cache):
    _, meta = computed
    rows, summ = meta["per_tau"], meta["quote_bracket_summary"]
    exceed, outside = [], []
    for i in (2, 3, 4):                                                # accepted, 0.8 F inside the quoted strikes
        T, row = M.TAUS[i], rows[i]
        hand = _bracket_by_hand(cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"], T)
        F, sig = M.S0 * np.exp(M.R * T), row["sigma_atm"]
        q_bs = norm.cdf((np.log(0.8 * F) - (np.log(F) - 0.5 * sig ** 2 * T)) / (sig * np.sqrt(T)))   # analytic N(-d2)
        exceed.append(bool(hand["lo"] > q_bs))
        outside.append(100.0 * max(hand["lo"] - row["F_digital"], row["F_digital"] - hand["hi"], 0.0))
    assert exceed == [True, True, True]
    assert meta["quotes_exceed_bs_inside_accepted"] is True and summ["quotes_exceed_bs_inside_accepted"] is True
    assert summ["inside_accepted_taus"] == [0.373, 0.603, 0.871] and summ["upper_bound_taus"] == [0.2]
    # nn_within_bracket_tol_pp: the largest distance (percentage points) by which the NN lies outside its bracket
    assert [round(v, 3) for v in outside] == [0.125, 0.167, 0.0] and 0.16 < max(outside) < 0.17
    assert abs(meta["nn_within_bracket_tol_pp"] - max(outside)) < 1e-9
    assert abs(summ["nn_within_bracket_tol_pp"] - outside[1]) < 1e-12 and summ["nn_within_bracket_tol_pp_tau"] == 0.603
    assert summ["nn_inside_by_inside_accepted_tau"] == [False, False, True]
    assert abs(sum(summ["nn_outside_pp_by_inside_accepted_tau"]) - sum(outside)) < 1e-9
    assert summ["nn_outside_max_pp_bound"] == 0.2 >= max(outside)             # rounded UP to one decimal
    # the rounding half-width is price rounding only: about 1e-5 of probability, far below every bracket width
    assert summ["rounding_halfwidth_max"] < 1.1e-5 and summ["rounding_halfwidth_max_bound"] == 1.1e-5
    widths = [rows[i]["quote_bracket"]["Q_hi"] - rows[i]["quote_bracket"]["Q_lo"] for i in (0, 3, 4)]
    assert min(widths) > 5 * summ["rounding_halfwidth_max"]


def test_r3_macro_values_and_stored_bounds(computed):
    _, meta = computed
    meta = json.loads(D._json_text(meta))
    by_name = {e["macro"]: e for e in N.ENTRIES}
    got = {name: MN.format_value(_resolve(meta, e["path"]), e["fmt"])[0] for name, e in by_name.items()}
    want = {"PFBsbBrLoC": "7.5", "PFBsbBrHiC": "7.6", "PFBsbBrLoD": "12.4", "PFBsbBrHiD": "15.5",
            "PFBsbBrLoE": "16.1", "PFBsbBrHiE": "18.6", "PFBsbBrLoA": "1.5", "PFBsbBrHiA": "1.7",
            "PFBsbBrUbB": "7.1", "PFBsbBrUbBTwo": "7.01", "PFBsbNnOutMaxPp": "0.2", "PFBsbBrRoundMax": "1.1e-05"}
    for name, value in want.items():
        assert got[name] == value, (name, got[name], value)
    # the stored bounds enclose the exact values: lo rounded DOWN, hi and the upper bound rounded UP
    for i in (0, 2, 3, 4):
        qb = meta["per_tau"][i]["quote_bracket"]
        assert qb["Q_lo_pct_bound"] <= qb["Q_lo_pct"] <= qb["Q_hi_pct"] <= qb["Q_hi_pct_bound"]
    ub = meta["per_tau"][1]["quote_bracket"]
    assert ub["Q_ub_pct"] < ub["Q_ub_pct_bound"] == 7.1 and 7.0 < ub["Q_ub_pct"] < 7.02   # 7.01% is NOT "at most 7.0%"
    summ = meta["quote_bracket_summary"]
    assert summ["nn_within_bracket_tol_pp"] <= summ["nn_outside_max_pp_bound"]
    assert summ["rounding_halfwidth_max"] <= summ["rounding_halfwidth_max_bound"]


# ----------------------------------------------------------------- figure structure ----
def test_panel_a_curves_are_the_raw_density_times_k(computed, cache):
    arrays, meta = computed
    pa = meta["panel_a"]
    K, i = cache["K"], M.TAUS.index(0.373)
    win = (K >= 3600.0) & (K <= 10000.0)
    F = M.S0 * np.exp(M.R * 0.373)
    assert pa["n_points"] == win.sum() == arrays["a_x"].size
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(arrays["a_g_rec"], cache["f"][i][win] * K[win], rtol=1e-14, atol=1e-15)   # raw, unclipped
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
    # T notation only where the variable is S_T / F_T; maturities stay tau (panel text, maturity axis)
    assert ax_a.get_xlabel() == r"$x=\log(S_T/F_T)$" and ax_a.get_ylabel() == r"Density of $x$"
    assert ax_b.get_xlabel() == r"Maturity $\tau$ (years)" and ax_b.get_ylabel() == r"$Q(S_T<0.8F_T)$ (%)"
    assert ax_a.get_title() == "" == ax_b.get_title() and fig.legends == []
    # R3 wording: "NN density", the wing entry (the floor of the smallest NN shortfall in it), "NN (digital
    # identity)" and the quote-bracket entry; no legend entry or label still says "Recovered".  The last entry
    # of panel (b) is the upper-bound glyph (the arrow at tau = 0.2); it comes last because the long "excluded"
    # label, put under the bracket entry, would end beside the cap of the tau = 0.603 bracket (see the ink test).
    assert [t.get_text() for t in ax_a.get_legend().get_texts()] == [
        "NN density", S.LABELS["bs"], r"quoted strikes, NN $\geq$ 33% below market"]
    assert S.LABELS["nn_density"] == "NN density" and meta["panel_a"]["shortfall_pct_floor"] == 33
    assert [t.get_text() for t in ax_b.get_legend().get_texts()] == [
        "NN (digital identity)", S.LABELS["bs"], "quote first differences (bracket)",
        "excluded (open; grey bracket)", "upper bound only"]
    assert R.UPPER_BOUND_LABEL == "upper bound only"
    assert not any("recovered" in t.get_text().lower() for t in fig.findobj(Text))
    texts_a = [t.get_text() for t in ax_a.texts]
    assert S.tau_label(0.373) in texts_a and r"$0.8F_T$" in texts_a and "(a)" in texts_a
    assert not any("F_\\tau" in t or "S_\\tau" in t for t in texts_a)
    assert "(b)" in [t.get_text() for t in ax_b.texts]
    pa = meta["panel_a"]
    assert ax_a.get_xlim() == (pa["x_lo"], pa["x_hi"])
    vline = [ln for ln in ax_a.lines if len(ln.get_xdata()) == 2 and ln.get_xdata()[0] == ln.get_xdata()[1]]
    assert len(vline) == 1 and abs(vline[0].get_xdata()[0] - np.log(0.8)) < 1e-12
    assert _hex(vline[0].get_color()) == _hex(S.ROLE["zero"]["color"])


def _dash_pattern(line):
    pat = getattr(line, "_unscaled_dash_pattern", None)
    return None if pat is None or pat[1] is None else (pat[0], tuple(pat[1]))


def test_no_dotted_line_anywhere_and_the_panel_a_density_is_solid_over_the_whole_range(drawn, computed):
    arrays, meta = computed
    dotted = (S.DOTTED[0], tuple(S.DOTTED[1]))
    for ax in drawn.axes:                       # dotting is reserved, package-wide, for out-of-range strikes
        for ln in ax.lines:
            assert ln.get_linestyle() != ":" and _dash_pattern(ln) != dotted, "a dotted line in figure 4"
    ax_a = drawn.axes[0]
    blue, grey = _hex(S.ROLE["nn"]["color"]), _hex(S.ROLE["bs"]["color"])
    curves = [ln for ln in ax_a.lines if len(ln.get_xdata()) > 100]
    bs = [ln for ln in curves if _hex(ln.get_color()) == grey]
    rec = [ln for ln in curves if _hex(ln.get_color()) == blue]
    assert len(curves) == 2 and len(bs) == 1 and len(rec) == 1
    assert bs[0].get_linestyle() == "--" and _dash_pattern(bs[0]) == (S.DASHED[0], tuple(S.DASHED[1]))
    # ONE solid blue line over the whole plotted range, the raw density times K (x = log(K / F))
    assert rec[0].get_linestyle() == "-" and rec[0].get_linewidth() == S.ROLE["nn"]["lw"]
    np.testing.assert_array_equal(rec[0].get_xdata(), arrays["a_x"])
    np.testing.assert_array_equal(rec[0].get_ydata(), arrays["a_g_rec"])
    assert rec[0].get_xdata()[0] == arrays["a_x"][0] and rec[0].get_xdata()[-1] == arrays["a_x"][-1]
    assert round(meta["panel_a"]["x_dotted_from"], 2) == 0.21 and meta["panel_a"]["K_dotted_from"] == 7200.0


def test_the_misfit_wing_is_a_light_hatched_span_behind_the_curves(drawn, computed):
    arrays, meta = computed
    ax_a, pa = drawn.axes[0], meta["panel_a"]
    spans = [p for p in ax_a.patches if p.get_hatch()]
    assert len(spans) == 1
    sp = spans[0]
    # an unfilled, unoutlined vertical span from x_s = log(7200 / F) to the right edge of the plot, from the bottom of
    # the panel up to a little below the legend box (test_the_wing_stops_below_the_legend_...: not to the top)
    assert abs(sp.get_x() - pa["x_dotted_from"]) < 1e-12 and abs(sp.get_x() + sp.get_width() - pa["x_hi"]) < 1e-12
    assert sp.get_y() == 0.0 and 0.5 < sp.get_height() < 1.0 and ax_a.get_xlim()[1] == pa["x_hi"]
    assert sp.get_fill() is False and sp.get_linewidth() == 0
    assert _hex(sp.get_edgecolor()) == _hex(S.ROLE["zero"]["color"])                 # light grey
    # backslashes: a different pattern from figure 3's (a different meaning), thin strokes
    assert R.HATCH == "\\" * 4 and sp.get_hatch() == R.HATCH != RI.HATCH == "////"
    assert R.HATCH_LW <= 0.5
    # behind every curve and line
    assert sp.get_zorder() < min(ln.get_zorder() for ln in ax_a.lines)
    # the legend carries the same hatch and the wording of the claim, with the floor taken from the data
    leg = ax_a.get_legend()
    handles = leg.legend_handles
    assert len(handles) == 3 and isinstance(handles[2], Patch) and handles[2].get_hatch() == R.HATCH
    assert handles[2].get_fill() is False
    assert _hex(handles[0].get_color()) == _hex(S.ROLE["nn"]["color"]) and handles[0].get_linestyle() == "-"
    assert [t.get_text() for t in leg.get_texts()][2] == R.wing_label(pa) == \
        r"quoted strikes, NN $\geq$ " + f"{pa['shortfall_pct_floor']}% below market"
    # the legend box is opaque (the hatch must not run through its text) and flush with the panel's corner
    frame = leg.get_frame()
    assert leg.get_frame_on() and frame.get_alpha() == 1.0 and _hex(frame.get_facecolor()) == "#ffffff"


def test_the_wing_legend_claim_holds_for_every_quote_in_the_wing(computed, cache, ivs):
    arrays, meta = computed
    pa, i = meta["panel_a"], M.TAUS.index(0.373)
    Kq, Pq, Cq = cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"], cache[f"C_nn_at_quotes_{i}"]
    short = 100.0 * (Pq - Cq) / Pq                                    # NN below market, percent of the quote
    wing = Kq >= pa["K_dotted_from"]
    assert pa["K_dotted_from"] == 7200.0 and int(wing.sum()) == pa["n_wing_quotes"] == 18
    assert short[wing].min() >= pa["shortfall_pct_floor"] == 33          # every quoted strike in the wing
    assert abs(short[wing].min() - pa["shortfall_pct_min"]) < 1e-9 and 33.0 <= short[wing].min() < 34.0
    j = int(np.flatnonzero(wing)[0])                                     # 7200 is the FIRST such strike: the quote
    assert Kq[j] == 7200.0 and short[j - 1] < 30.0                       # before it is less than 30% below market
    assert R.wing_label(pa) == r"quoted strikes, NN $\geq$ 33% below market"
    # the 33 is Figure 3's own number: its macro PFIvsShortRelMinC (smallest shortfall, percent, tau = 0.373)
    entry = next(e for e in NI.ENTRIES if e["macro"] == "PFIvsShortRelMinC")
    ivs_meta = json.loads(D._json_text(ivs[1]))
    assert MN.format_value(_resolve(ivs_meta, entry["path"]), entry["fmt"])[0] == str(pa["shortfall_pct_floor"]) == "33"
    assert abs(_resolve(ivs_meta, entry["path"]) - pa["shortfall_pct_min"]) < 1e-12


def _min_distance_to_polyline(pt, pts):
    """Smallest distance (display units) from `pt` to the polyline through `pts`."""
    best = np.inf
    for a, b in zip(pts[:-1], pts[1:]):
        ab, ap = b - a, pt - a
        t = 0.0 if not ab.any() else float(np.clip(ap @ ab / (ab @ ab), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(pt - (a + t * ab))))
    return best


def test_panel_b_no_connector_no_line_through_the_open_marker_percent_axis_and_dagger(drawn, computed):
    arrays, meta = computed
    fig, ax_b = drawn, drawn.axes[1]
    nn, bs = S.ROLE["nn"], S.ROLE["bs"]
    pct = lambda i: 100.0 * meta["per_tau"][i]["F_digital"]                 # noqa: E731
    open_markers = [ln for ln in ax_b.lines if ln.get_markerfacecolor() == "white"]
    assert len(open_markers) == 1 and list(open_markers[0].get_xdata()) == [0.123]
    assert abs(open_markers[0].get_ydata()[0] - pct(0)) < 1e-9             # percent, not a fraction
    assert _hex(open_markers[0].get_markeredgecolor()) == _hex(S.ROLE["excluded"]["mec"])
    solid = [ln for ln in ax_b.lines if ln.get_linestyle() == "-" and _hex(ln.get_color()) == _hex(nn["color"])]
    assert len(solid) == 1 and list(solid[0].get_xdata()) == [0.2, 0.373, 0.603, 0.871]     # accepted only
    assert np.allclose(solid[0].get_ydata(), [pct(i) for i in (1, 2, 3, 4)])
    assert solid[0].get_marker() == "o" and solid[0].get_markerfacecolor() == solid[0].get_color()
    # the dotted connector is gone: no dotted / dashed blue line anywhere in panel (b)
    assert not [ln for ln in ax_b.lines if ln.get_linestyle() != "-" and _hex(ln.get_color()) == _hex(nn["color"])
                and ln.get_marker() in (None, "None")]
    assert sum(1 for ln in ax_b.lines if _hex(ln.get_color()) == _hex(nn["color"])) == 2     # solid + open marker only
    grey = [ln for ln in ax_b.lines if _hex(ln.get_color()) == _hex(bs["color"])]
    assert len(grey) == 1 and list(grey[0].get_xdata()) == [0.123, 0.2, 0.373, 0.603, 0.871]
    assert np.allclose(grey[0].get_ydata(), [100 * r["Q_bs"] for r in meta["per_tau"]])
    assert grey[0].get_marker() == "o" and grey[0].get_markersize() < solid[0].get_markersize()
    # NO line passes through (or touches) the open marker: distance from its centre to every other line
    fig.canvas.draw()
    mk = open_markers[0]
    centre = ax_b.transData.transform([[mk.get_xdata()[0], mk.get_ydata()[0]]])[0]
    radius = 0.5 * mk.get_markersize() * fig.dpi / 72.0 + 0.5 * mk.get_markeredgewidth() * fig.dpi / 72.0
    for ln in ax_b.lines:
        if ln is mk:
            continue
        pts = ln.get_transform().transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
        if len(pts) > 1 and ln.get_linestyle() != "None":
            assert _min_distance_to_polyline(centre, pts) > radius + 2.0, "a line runs through the open marker"
    # the dagger: attached to the tau = 0.2 marker, to its RIGHT, 1.3 x larger than in R2; that it touches nothing
    # is checked on its ink (test_the_dagger_touches_nothing_and_stays_right_of_its_marker)
    dagger = [t for t in ax_b.texts if t.get_text() == r"$^{\dagger}$"]
    assert len(dagger) == 1 and abs(dagger[0].xy[0] - 0.2) < 1e-12 and abs(dagger[0].xy[1] - pct(1)) < 1e-9
    assert dagger[0].xyann[0] > 0 and dagger[0].get_ha() == "left" and dagger[0].get_fontsize() == R.DAGGER_SIZE == 14
    # y axis in percent: probabilities from 0 up, room for the legend above the curves
    lo, hi = ax_b.get_ylim()
    assert lo < 0 < 17.0 < hi and [t.get_text() for t in ax_b.get_yticklabels()][:2] != []


def _polyline_samples(ln, n=40):
    """Display-space points along a Line2D: the SEGMENTS are sampled, not only the vertices."""
    pts = ln.get_transform().transform(np.column_stack([np.atleast_1d(ln.get_xdata()),
                                                         np.atleast_1d(ln.get_ydata())]))
    if len(pts) < 2 or len(pts) > 500:                       # a single point, or a curve dense enough on its own
        return pts
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.vstack([a + t * (b - a) for a, b in zip(pts[:-1], pts[1:])])


_LegendRow = collections.namedtuple("_LegendRow", "area artists text box")
ROW_CLEAR_PT = 1.0                  # panel (b): a curve or bracket glyph keeps at least this far from every legend row


def _legend_rows(leg, renderer):
    """The rows of a legend in order: (handle DrawingArea, its artists, label Text, display box around all three).

    A legend is a tree of offset boxes (a packer per column and per row, a DrawingArea per handle); it is read
    through the public get_children().  Call after a draw, so that the boxes have been placed."""
    areas = []

    def walk(box):
        for child in box.get_children():
            if isinstance(child, DrawingArea):
                areas.append(child)
            elif isinstance(child, OffsetBox):
                walk(child)

    for child in leg.get_children():
        if isinstance(child, OffsetBox):
            walk(child)
    assert len(areas) == len(leg.get_texts())
    rows = []
    for area, text in zip(areas, leg.get_texts()):
        arts = list(area.get_children())
        box = Bbox.union([area.get_window_extent(renderer), text.get_window_extent(renderer)]
                         + [a.get_window_extent(renderer) for a in arts])
        rows.append(_LegendRow(area, arts, text, box))
    return rows


def _clearance_pt(points, boxes, dpi):
    """Smallest distance (points) from the display `points` to the display `boxes`; -1 if one lies inside a box."""
    best = np.inf
    for b in boxes:
        dx = np.maximum(np.maximum(b.x0 - points[:, 0], points[:, 0] - b.x1), 0.0)
        dy = np.maximum(np.maximum(b.y0 - points[:, 1], points[:, 1] - b.y1), 0.0)
        d = np.hypot(dx, dy)
        if (d == 0.0).any():
            return -1.0
        best = min(best, float(d.min()))
    return best * 72.0 / dpi


def test_legends_overlap_neither_curves_nor_labels(drawn):
    fig = drawn
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        leg = ax.get_legend()
        lb = leg.get_window_extent(renderer)
        assert ax.bbox.x0 - 0.5 <= lb.x0 and lb.x1 <= ax.bbox.x1 + 0.5       # the legend sits inside its panel
        assert ax.bbox.y0 - 0.5 <= lb.y0 and lb.y1 <= ax.bbox.y1 + 0.5
        # Panel (a)'s legend has an opaque frame, so its whole box hides whatever lies behind it: no curve may run
        # through the box.  Panel (b)'s legend has no frame: only its rows (handle box, glyph, label) are drawn, not
        # the empty corner right of the shorter labels, so no curve or bracket glyph may come within ROW_CLEAR_PT
        # of a row -- all five, the upper-bound entry's cap and arrow included.  (Held to the whole box, five rows
        # would need the y axis stretched to ~30 percent only because the top of the tau = 0.603 bracket enters that
        # empty corner; the ink test below holds the drawn legend to 2 pt of everything.)
        rows = _legend_rows(leg, renderer)
        assert [r.text.get_text() for r in rows] == [t.get_text() for t in leg.get_texts()]
        assert leg.get_frame_on() == (ax is fig.axes[0])
        for ln in ax.lines:
            s = _polyline_samples(ln)
            if leg.get_frame_on():
                inside = (s[:, 0] > lb.x0) & (s[:, 0] < lb.x1) & (s[:, 1] > lb.y0) & (s[:, 1] < lb.y1)
                assert not inside.any(), "a curve runs through the legend box"
            else:
                assert _clearance_pt(s, [r.box for r in rows], fig.dpi) >= ROW_CLEAR_PT, \
                    "a curve or a bracket glyph touches a legend row"
        for t in ax.texts:                                    # labels, the dagger and the bracket arrow
            assert not lb.overlaps(t.get_window_extent(renderer)), t.get_text()
        for upper, lower in zip(rows[:-1], rows[1:]):         # the rows do not overlap each other
            assert not upper.box.overlaps(lower.box) and upper.box.y0 >= lower.box.y1 - 0.5
    ax_a = fig.axes[0]
    boxes = [t.get_window_extent(renderer) for t in ax_a.texts if not t.get_text().startswith("(")]
    assert not boxes[0].overlaps(boxes[1])                        # the 0.8 F label and the tau label


def test_the_row_clearance_measure_sees_a_line_through_or_beside_a_legend_row(computed):
    """NEGATIVE CONTROL for the row-wise overlap check: a line across the end of the long "excluded" label is
    inside a row, and one half a point beside it is closer than ROW_CLEAR_PT; neither passes."""
    arrays, meta = computed
    fig = R.draw(arrays, meta)
    try:
        fig.canvas.draw()
        rows = _legend_rows(fig.axes[1].get_legend(), fig.canvas.get_renderer())
        boxes = [r.box for r in rows]
        target = rows[3].box
        y = 0.5 * (target.y0 + target.y1)
        across = np.array([[target.x1 - 20.0, y], [target.x1 + 20.0, y]])
        beside = np.array([[target.x1 + 0.5 * fig.dpi / 72.0, y]] * 2)
        assert rows[3].text.get_text() == "excluded (open; grey bracket)"
        assert _clearance_pt(across, boxes, fig.dpi) < 0.0
        assert 0.0 <= _clearance_pt(beside, boxes, fig.dpi) < ROW_CLEAR_PT
    finally:
        R.plt.close(fig)


def test_the_wing_stops_below_the_legend_so_no_hatch_edge_meets_the_box(drawn):
    """Regression for the stray dashed line above the legend of panel (a).

    The hatched wing used to run to the top of the panel behind the opaque legend box, whose top and right edges are
    the panel's own edges (borderaxespad = 0), so the hatch was clipped at the same edges as the box.  A PDF viewer
    composites the anti-aliased edge pixels, and at some magnifications the stroke ends showed through as a row of
    dashes above the legend and a column of dots at its right.  Nothing is hatched behind the box now."""
    fig, ax_a = drawn, drawn.axes[0]
    renderer = fig.canvas.get_renderer()
    sp = next(p for p in ax_a.patches if p.get_hatch())
    lb = ax_a.get_legend().get_window_extent(renderer)
    wb = sp.get_window_extent(renderer)
    assert not wb.overlaps(lb) and wb.y1 < lb.y0                          # no hatch behind the box ...
    assert abs((lb.y0 - wb.y1) * 72.0 / fig.dpi - R.WING_GAP_PT) < 0.01     # ... it stops WING_GAP_PT below it
    assert 0.5 < R.WING_GAP_PT < 4.0                                      # (close enough to read as under the legend)
    # the box still ends at the panel's top and right edges: the coincident edges of the old drawing
    assert abs(lb.y1 - ax_a.bbox.y1) < 0.5 and abs(lb.x1 - ax_a.bbox.x1) < 0.5
    # below the box the wing is the same hatch: from the bottom of the panel to its right edge
    assert abs(wb.y0 - ax_a.bbox.y0) < 1e-6 and abs(wb.x1 - ax_a.bbox.x1) < 1e-6


def test_the_old_wing_geometry_overlaps_the_box_and_shares_its_edges(computed, monkeypatch):
    """NEGATIVE CONTROL: with the wing run to the top of the panel (the old drawing) the geometry check above
    sees the hatch behind the box, ending at the same top and right edges."""
    arrays, meta = computed
    monkeypatch.setattr(R, "_wing_top", lambda ax, legend: 1.0)
    fig = R.draw(arrays, meta)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_a = fig.axes[0]
        wb = next(p for p in ax_a.patches if p.get_hatch()).get_window_extent(renderer)
        lb = ax_a.get_legend().get_window_extent(renderer)
        assert wb.overlaps(lb) and abs(wb.y1 - lb.y1) < 0.5 and abs(wb.x1 - lb.x1) < 0.5
    finally:
        R.plt.close(fig)


HAVE_POPPLER = shutil.which("pdftoppm") is not None
SEAM_DPIS = (96, 110, 150, 220, 300)        # the old drawing showed hatch ends at 96, 220 and 300 dpi (poppler, pdfium)


def _seam_ink(fig, meta, pdf, tmp_path):
    """{dpi: (ink pixels in a band across the top edge of panel (a) over the wing's x range, ink pixels in a band
    across its right edge beside the legend rows)} in the PDF rasterised by pdftoppm."""
    fig.canvas.draw()
    ax_a = fig.axes[0]
    s = 1.0 / fig.dpi                                                      # display pixels -> inches
    lb = ax_a.get_legend().get_window_extent(fig.canvas.get_renderer())
    x_wing = ax_a.transData.transform((meta["panel_a"]["x_dotted_from"], 0.0))[0] * s
    top, right = ax_a.bbox.y1 * s, ax_a.bbox.x1 * s
    page_h = fig.get_size_inches()[1]
    out = {}
    for dpi in SEAM_DPIS:
        stem = str(tmp_path / f"seam{dpi}")
        subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-png", "-singlefile", pdf, stem], check=True)
        img = mimage.imread(stem + ".png")                                 # 0 black .. 1 white
        y_top = int((page_h - top) * dpi)                                  # image row of the panel's top edge
        band_top = img[y_top - 4:y_top + 2, int(x_wing * dpi):int(np.ceil(right * dpi)) + 2]
        r0, r1 = int((page_h - lb.y1 * s) * dpi) + 3, int((page_h - lb.y0 * s) * dpi) - 3
        band_right = img[r0:r1, int(right * dpi) - 1:int(np.ceil(right * dpi)) + 3]
        out[dpi] = (int((band_top < 250 / 255.0).sum()), int((band_right < 250 / 255.0).sum()))
    return out


@pytest.mark.skipif(not HAVE_POPPLER, reason="pdftoppm (poppler) is not installed")
def test_no_hatch_shows_around_the_legend_in_the_rasterised_pdf(computed, tmp_path):
    arrays, meta = computed
    fig = R.draw(arrays, meta)
    try:
        pdf, _ = S.save(fig, M.figure("bsbench")["out_stem"], out_root=tmp_path)
        ink = _seam_ink(fig, meta, pdf, tmp_path)
    finally:
        R.plt.close(fig)
    assert ink == {dpi: (0, 0) for dpi in SEAM_DPIS}, ink      # white above and right of the legend at every scale


@pytest.mark.skipif(not HAVE_POPPLER, reason="pdftoppm (poppler) is not installed")
def test_the_old_wing_geometry_shows_hatch_ends_around_the_legend_in_the_rasterised_pdf(computed, tmp_path, monkeypatch):
    """NEGATIVE CONTROL for the raster check: the old drawing leaves ink above the legend at some scale."""
    arrays, meta = computed
    monkeypatch.setattr(R, "_wing_top", lambda ax, legend: 1.0)
    fig = R.draw(arrays, meta)
    try:
        pdf, _ = S.save(fig, M.figure("bsbench")["out_stem"], out_root=tmp_path)
        ink = _seam_ink(fig, meta, pdf, tmp_path)
    finally:
        R.plt.close(fig)
    if not any(top or right for top, right in ink.values()):
        pytest.skip("this poppler build shows no hatch ends around the legend: the control cannot show the artefact")
    assert any(top > 0 for top, _ in ink.values()), ink        # the dashed line above the legend


def test_the_upper_bound_legend_entry_is_the_cap_and_arrow_of_the_plot(drawn):
    fig, ax_b = drawn, drawn.axes[1]
    renderer = fig.canvas.get_renderer()
    rows = _legend_rows(ax_b.get_legend(), renderer)
    row = rows[4]
    assert [r.text.get_text() for r in rows][4] == R.UPPER_BOUND_LABEL == "upper bound only"
    cap, arrow = row.artists
    assert isinstance(cap, Line2D) and isinstance(arrow, FancyArrowPatch)
    # the cap is the plotted cap of the tau = 0.2 bound (a lone marker), black
    plotted_cap = next(ln for ln in ax_b.lines if _is_cap(ln) and ln.get_linestyle() == "None")
    for getter in ("get_marker", "get_markersize", "get_markeredgewidth", "get_linestyle"):
        assert getattr(cap, getter)() == getattr(plotted_cap, getter)(), getter
    assert _hex(cap.get_color()) == _hex(plotted_cap.get_color()) == "#000000"
    # the arrow is the plotted arrow: the same style, head size, line width and colour
    (plotted,) = [t for t in ax_b.texts if _is_arrow(t)]
    pa = plotted.arrow_patch
    assert type(arrow.get_arrowstyle()) is type(pa.get_arrowstyle()) and \
        vars(arrow.get_arrowstyle()) == vars(pa.get_arrowstyle())
    assert arrow.get_mutation_scale() == pa.get_mutation_scale() == R.UB_ARROW["mutation_scale"]
    assert arrow.get_linewidth() == pa.get_linewidth() == R.BR_LW
    assert (arrow.shrinkA, arrow.shrinkB) == (pa.shrinkA, pa.shrinkB) == (0.0, 0.0)
    assert _hex(arrow.get_edgecolor()) == _hex(pa.get_edgecolor()) == _hex(arrow.get_facecolor()) == "#000000"
    # it starts at the cap, on the cap's axis, and points down; cap and arrow stay inside the handle box
    cx, cy = cap.get_transform().transform((cap.get_xdata()[0], cap.get_ydata()[0]))
    ab, hb = arrow.get_window_extent(renderer), row.area.get_window_extent(renderer)
    pt = 72.0 / fig.dpi
    assert abs(0.5 * (ab.x0 + ab.x1) - cx) < 0.5 and abs(ab.y1 - cy) < 0.5
    assert 4.0 < (ab.y1 - ab.y0) * pt <= R.UB_ARROW_PT                      # a visible arrow, never longer than the plotted one
    assert ab.y0 >= hb.y0 - 0.5 and cy + 0.5 * R.BR_LW * fig.dpi / 72.0 <= hb.y1 + 0.5
    # the plotted arrow is drawn from the cap at tau = 0.2 + BR_DX, downwards (the glyph is that arrow, shortened)
    assert tuple(plotted.xyann) == (0.0, -R.UB_ARROW_PT) and plotted.xy[1] > ax_b.get_ylim()[0]


def _glyph_sig(a):
    """What a legend-handle artist looks like: line style, marker and colours, or arrow style and colour."""
    if isinstance(a, Line2D):
        return ("Line2D", a.get_linestyle(), a.get_marker(), _hex(a.get_color()), _hex(a.get_markerfacecolor()))
    return (type(a).__name__, type(a.get_arrowstyle()).__name__, _hex(a.get_edgecolor()))


def test_the_excluded_bracket_is_the_black_glyph_in_grey_and_is_not_inflated(drawn, computed):
    """The grey bracket of the excluded tau = 0.123 is drawn by the same code as the black ones: a bar from the
    lower to the upper end of the quoted bracket with a cap at each end, a little right of its maturity.  Its
    quoted bracket is 0.09 percentage points tall -- under one pen width on the page -- so the two caps merge
    into a short thick tick; the figure must not stretch it into a taller bar (that would misstate the bracket)."""
    arrays, meta = computed
    fig, ax_b = drawn, drawn.axes[1]
    caps = {round(float(ln.get_xdata()[0]) - R.BR_DX, 6): ln for ln in ax_b.lines if _is_cap(ln)}
    grey, bars, tick = caps[0.123], (caps[0.603], caps[0.871]), caps[0.373]

    def style(ln):
        return (ln.get_marker(), ln.get_markersize(), ln.get_markeredgewidth(), ln.get_linewidth(),
                ln.get_linestyle(), ln.get_solid_capstyle(), ln.get_zorder())

    assert style(grey) == style(bars[0]) == style(bars[1]) == style(tick)        # every property but the colour
    assert _hex(grey.get_color()) == _hex(S.ROLE["zero"]["color"]) != "#000000"
    assert all(_hex(b.get_color()) == "#000000" for b in bars)
    xs, ys = grey.get_xdata(), grey.get_ydata()
    q = meta["per_tau"][0]["quote_bracket"]
    assert q["kind"] == "bracket" and q["degenerate"] is False
    assert len(xs) == len(ys) == 2 and xs[0] == xs[1] and abs(xs[0] - (0.123 + R.BR_DX)) < 1e-12
    assert abs(ys[0] - 100 * q["Q_lo"]) < 1e-9 and abs(ys[1] - 100 * q["Q_hi"]) < 1e-9 and ys[1] > ys[0]
    ylo, yhi = ax_b.get_ylim()
    pt_per_pp = ax_b.get_window_extent().height * 72.0 / fig.dpi / (yhi - ylo)
    height_pt = (ys[1] - ys[0]) * pt_per_pp
    assert abs(height_pt - 100 * (q["Q_hi"] - q["Q_lo"]) * pt_per_pp) < 1e-9       # the data height, not inflated
    assert 0.0 < height_pt < R.BR_LW                                            # under one pen width: a thick tick
    # the visible bars (tau = 0.603, 0.871) are several pen widths tall: the contrast the caption has to explain
    assert all((b.get_ydata()[1] - b.get_ydata()[0]) * pt_per_pp > 5 * R.BR_LW for b in bars)


def test_colours_only_from_the_roles(drawn):
    allowed = {_hex(v) for role in S.ROLE.values() for k, v in role.items()
               if k in ("color", "mec", "mfc", "facecolor", "edgecolor") and v not in ("none", "white")}
    allowed |= {"#000000", "#ffffff"}
    for ax in drawn.axes:
        for ln in ax.lines:
            assert _hex(ln.get_color()) in allowed
            assert ln.get_markerfacecolor() in ("white", "none") or _hex(ln.get_markerfacecolor()) in allowed
        for p in ax.patches:                                   # the hatched wing
            assert _hex(p.get_edgecolor()) in allowed
        for t in ax.texts:                                     # the upper-bound arrow
            if isinstance(t, Annotation) and t.arrow_patch is not None:
                assert _hex(t.arrow_patch.get_edgecolor()) in allowed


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


# ----------------------------------------------- R3 render: brackets, the dagger, ink clearances ----
INK_DPI = 200
INK_LEVEL = 30.0                                  # of 255: anti-aliased edge pixels count as ink


def _is_dagger(a):
    return isinstance(a, Annotation) and a.get_text() == r"$^{\dagger}$"


def _is_arrow(a):
    return isinstance(a, Annotation) and a.get_text() == ""


def _is_cap(a):
    return isinstance(a, Line2D) and a.get_marker() == "_"


def _is_bracket_glyph(a):
    return _is_cap(a) or _is_arrow(a)


def _is_marker_line(a):
    return isinstance(a, Line2D) and a.get_marker() == "o"            # the NN line, the BS line, the open marker


def _mask(arrays, meta, setup):
    """Boolean ink mask (INK_DPI) of a fresh drawing after setup(ax_a, ax_b) has hidden what is not wanted."""
    fig = R.draw(arrays, meta)
    try:
        setup(*fig.axes)
        fig.set_dpi(INK_DPI)
        fig.canvas.draw()
        gray = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float).mean(axis=2)
    finally:
        R.plt.close(fig)
    return (255.0 - gray) > INK_LEVEL


def _only_b(keep, *, legend=False, bare_markers=False):
    """Setup: panel (a) and the axes decoration of panel (b) hidden; only the artists `keep` selects stay."""
    def setup(ax_a, ax_b):
        ax_a.set_visible(False)
        ax_b.set_axis_off()
        ax_b.get_legend().set_visible(legend)
        for art in list(ax_b.lines) + list(ax_b.texts):
            art.set_visible(bool(keep(art)))
            if bare_markers and keep(art) and isinstance(art, Line2D):
                art.set_linestyle("none")                             # the marker alone, without its line
    return setup


def _only_a_legend(ax_a, ax_b):
    ax_b.set_visible(False)
    ax_a.set_axis_off()
    for art in list(ax_a.lines) + list(ax_a.texts) + list(ax_a.patches):
        art.set_visible(False)


def _all_but(hide=lambda a: False, *, legend_b=True, legend_a=True, wing=True):
    """Setup: everything visible except the panel (b) artists `hide` selects (and optionally a legend / the wing)."""
    def setup(ax_a, ax_b):
        for art in list(ax_b.lines) + list(ax_b.texts):
            art.set_visible(not hide(art))
        ax_b.get_legend().set_visible(legend_b)
        ax_a.get_legend().set_visible(legend_a)
        for p in ax_a.patches:
            p.set_visible(wing)
    return setup


def _gap_pt(a, b):
    """Smallest distance (points) between the ink of the masks a and b."""
    return float(ndi.distance_transform_edt(~a)[b].min() / (INK_DPI / 72.0))


@pytest.fixture(scope="module")
def ink(computed):
    arrays, meta = computed
    return dict(
        dagger=_mask(arrays, meta, _only_b(_is_dagger)),
        rest_wo_dagger=_mask(arrays, meta, _all_but(_is_dagger)),
        brackets=_mask(arrays, meta, _only_b(_is_bracket_glyph)),
        markers=_mask(arrays, meta, _only_b(_is_marker_line, bare_markers=True)),
        legend_b=_mask(arrays, meta, _only_b(lambda a: False, legend=True)),
        rest_wo_legend_b=_mask(arrays, meta, _all_but(legend_b=False)),
        legend_a=_mask(arrays, meta, _only_a_legend),
        rest_wo_legend_a=_mask(arrays, meta, _all_but(legend_a=False, wing=False)),
        rest_wing_wo_legend_a=_mask(arrays, meta, _all_but(legend_a=False, wing=True)))


def test_bracket_glyphs_sit_at_the_recomputed_values_just_right_of_the_markers(drawn, computed, cache):
    arrays, meta = computed
    fig, ax_b = drawn, drawn.axes[1]
    black, grey = "#000000", _hex(S.ROLE["zero"]["color"])
    caps = [ln for ln in ax_b.lines if _is_cap(ln)]
    assert len(caps) == 5 and all(ln.get_markersize() == R.BR_CAP_PT and ln.get_markeredgewidth() == R.BR_LW
                                  for ln in caps)                       # one glyph per maturity
    by_tau = {round(float(ln.get_xdata()[0]) - R.BR_DX, 6): ln for ln in caps}
    assert sorted(by_tau) == [0.123, 0.2, 0.373, 0.603, 0.871]
    ylo, yhi = ax_b.get_ylim()
    for i, T in enumerate(M.TAUS):
        hand = _bracket_by_hand(cache[f"quotes_K_{i}"], cache[f"quotes_P_{i}"], T)
        ln = by_tau[round(T, 6)]
        assert _hex(ln.get_color()) == (grey if T == 0.123 else black)       # the excluded maturity: grey
        if hand["kind"] == "bracket":                                        # a bar with a cap at each end
            # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
            np.testing.assert_allclose(ln.get_xdata(), [T + R.BR_DX] * 2, rtol=1e-14, atol=1e-15)
            assert ln.get_linestyle() == "-"
            assert np.allclose(sorted(ln.get_ydata()), [100 * hand["lo"], 100 * hand["hi"]], atol=1e-9)
            ys = ln.get_ydata()
        else:                                                                # tau = 0.2: only a cap (+ an arrow)
            np.testing.assert_allclose(ln.get_xdata(), [T + R.BR_DX], rtol=1e-14, atol=1e-15)           # tolerance as above
            assert ln.get_linestyle() == "None"
            assert abs(ln.get_ydata()[0] - 100 * hand["ub"]) < 1e-9
            ys = ln.get_ydata()
        assert ylo < min(ys) and max(ys) < yhi
    # the tau = 0.373 glyph is a horizontal TICK: both ends of the bar coincide
    y373 = by_tau[0.373].get_ydata()
    assert abs(y373[1] - y373[0]) < 1e-9
    # the arrow of the upper bound starts at its cap and points DOWN
    (arrow,) = [t for t in ax_b.texts if _is_arrow(t)]
    np.testing.assert_allclose(arrow.xy[0], 0.2 + R.BR_DX, rtol=1e-14, atol=1e-15)                   # tolerance as above
    assert abs(arrow.xy[1] - 100 * meta["per_tau"][1]["quote_bracket"]["Q_ub"]) < 1e-9
    assert tuple(arrow.xyann) == (0.0, -R.UB_ARROW_PT) and arrow.arrowprops["arrowstyle"] == "<|-"
    assert _hex(arrow.arrow_patch.get_edgecolor()) == black
    # "slightly" right of the markers: a few points, measured on the page
    pts_per_year = ax_b.get_window_extent().width / (ax_b.get_xlim()[1] - ax_b.get_xlim()[0]) * 72.0 / fig.dpi
    assert 4.0 < R.BR_DX * pts_per_year < 12.0


def test_the_legend_glyph_of_the_brackets_is_a_vertical_bar_with_caps(drawn):
    leg = drawn.axes[1].get_legend()
    glyph = leg.legend_handles[2]
    assert [t.get_text() for t in leg.get_texts()][2] == "quote first differences (bracket)"
    xs, ys = glyph.get_xdata(), glyph.get_ydata()
    assert glyph.get_marker() == "_" and len(xs) == 2 and xs[0] == xs[1] and ys[1] > ys[0]
    assert _hex(glyph.get_color()) == "#000000" and glyph.get_markersize() == R.BR_CAP_PT
    # a taller handle box than a plain line's, so the bar is a visible bar
    assert ys[1] - ys[0] > 5.0
    # the five handles are different glyphs: line with disc, dashed line with small disc, bar with caps, open disc
    # and the cap of the upper bound (a lone marker: its arrow is the second artist of the same handle box)
    sig = [(h.get_linestyle(), h.get_marker(), _hex(h.get_color())) for h in leg.legend_handles]
    assert len(set(sig)) == 5, sig
    # ... and as drawn -- every artist of every handle box, the arrow included -- the five rows all differ, and only
    # the upper-bound row has an arrow
    rows = _legend_rows(leg, drawn.canvas.get_renderer())
    drawn_sig = [tuple(_glyph_sig(a) for a in r.artists) for r in rows]
    assert len(set(drawn_sig)) == 5, drawn_sig
    assert [any(isinstance(a, FancyArrowPatch) for a in r.artists) for r in rows] == [False] * 4 + [True]
    assert [t.get_text() for t in leg.get_texts()][4] == "upper bound only"


def test_the_dagger_touches_nothing_and_stays_right_of_its_marker(computed, ink, monkeypatch):
    arrays, meta = computed
    assert R.DAGGER_SIZE == 14 and 1.2 < R.DAGGER_SIZE / 11.0 < 1.4          # about 1.3 x the R2 size of 11
    d = ink["dagger"]
    assert d.any() and 50 < d.sum() < 2000
    assert _gap_pt(ink["rest_wo_dagger"], d) >= 1.5, "the dagger touches (or nearly touches) another mark"
    # entirely to the right of the centre of the marker it belongs to
    fig = R.draw(arrays, meta)
    try:
        fig.set_dpi(INK_DPI)
        fig.canvas.draw()
        mx = fig.axes[1].transData.transform((0.2, 100.0 * meta["per_tau"][1]["F_digital"]))[0]
    finally:
        R.plt.close(fig)
    assert np.nonzero(d.any(axis=0))[0].min() > mx
    # NEGATIVE CONTROL: the R2 offset with the larger glyph runs into the blue line, and the measure sees it
    monkeypatch.setattr(R, "DAGGER_OFFSET_PT", (4.5, -3.5))
    d2 = _mask(arrays, meta, _only_b(_is_dagger))
    rest2 = _mask(arrays, meta, _all_but(_is_dagger))
    assert _gap_pt(rest2, d2) < 0.5


def test_brackets_do_not_hide_or_touch_any_marker(computed, ink, monkeypatch):
    arrays, meta = computed
    assert _gap_pt(ink["markers"], ink["brackets"]) >= 1.5                 # about 2.7 pt in the figure
    # NEGATIVE CONTROL: without the x offset the brackets sit on top of the markers
    monkeypatch.setattr(R, "BR_DX", 0.0)
    br0 = _mask(arrays, meta, _only_b(_is_bracket_glyph))
    mk0 = _mask(arrays, meta, _only_b(_is_marker_line, bare_markers=True))
    assert _gap_pt(mk0, br0) < 0.5


def test_legend_ink_is_clear_of_everything_else(ink):
    # panel (b): brackets, lines, spine -- five rows now; with the upper-bound entry under the bracket entry instead
    # of last, the closing parenthesis of the long "excluded" label comes within 1.8 pt of the cap of the
    # tau = 0.603 bracket, which is why it is last
    assert _gap_pt(ink["rest_wo_legend_b"], ink["legend_b"]) >= 2.0
    assert _gap_pt(ink["rest_wo_legend_a"], ink["legend_a"]) >= 2.0         # panel (a): curves and the 0.8 F label
    # the hatched wing too: it stops below the legend box now, so the legend ink keeps 2 pt from the hatch as well
    assert _gap_pt(ink["rest_wing_wo_legend_a"], ink["legend_a"]) >= 2.0


# ------------------------------------------------------------------ data + registry ----
def test_saved_data_is_current(computed, assert_arrays_close, assert_tree_close):
    arrays, meta = computed
    disk_arrays, disk_meta = D.load_data("bsbench")
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close(disk_arrays, arrays)                        # float arrays rtol 1e-14 / atol 1e-15, others exact
    assert_tree_close(disk_meta, json.loads(D._json_text(meta)))    # floats the same; strings, ints, booleans exact
    assert disk_meta["footnote"]["text"] == FOOTNOTE                    # the user's verbatim text, F_T included


def test_numbers_registry_resolves_and_formats(computed):
    _, meta = computed
    meta = json.loads(D._json_text(meta))
    seen = set()
    for e in N.ENTRIES:
        assert set(e) - {"bound"} == {"macro", "path", "fmt", "desc"} and e["desc"].isascii()
        assert e.get("bound") in (None, "upper", "lower")
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]) and e["macro"] not in seen
        seen.add(e["macro"])
        v = _resolve(meta, e["path"])
        assert isinstance(v, (int, float)) and not isinstance(v, bool), e["macro"]
        plain, tex, shown = MN.format_value(v, e["fmt"], bound=e.get("bound"))     # the real formatter
        assert plain and tex and shown is not None
    assert {"PFBsbQrecHead", "PFBsbQbsHead", "PFBsbRatioB", "PFBsbGapB", "PFBsbXmisfitC", "PFBsbKmisfitC",
            "PFBsbXdotC", "PFBsbXqnfC", "PFBsbXqnfD", "PFBsbXqnfE", "PFBsbQskewQuoteC", "PFBsbSigmaGapMin",
            "PFBsbDQdSigmaB", "PFBsbExcessVolE", "PFBsbDiffPpNnE", "PFBsbKlowMidB", "PFBsbQfiveB",
            "PFBsbQskewRecAccMin", "PFBsbTolRobustLo", "PFBsbTolRobustHi", "PFBsbArbBound",
            "PFBsbBrLoC", "PFBsbBrHiC", "PFBsbBrLoD", "PFBsbBrHiD", "PFBsbBrLoE", "PFBsbBrHiE", "PFBsbBrLoA",
            "PFBsbBrHiA", "PFBsbBrUbB", "PFBsbBrUbBTwo", "PFBsbNnOutMaxPp", "PFBsbBrRoundMax"} <= seen
