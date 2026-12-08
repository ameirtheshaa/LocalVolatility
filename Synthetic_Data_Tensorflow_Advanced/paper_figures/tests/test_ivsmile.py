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
from paper_figures import make_numbers as MN
from paper_figures import manifest as M
from paper_figures import prov
from paper_figures import style as S
from paper_figures.extract import ivsmile as X
from paper_figures.pfnumbers import bsbench as NB
from paper_figures.pfnumbers import ivsmile as N
from paper_figures.render import ivsmile as R
from paper_figures.vendor import ivbs_core as C


# archive: every test reads only files inside paper_figures/ (the frozen W2 snapshot, data/, out/)
pytestmark = pytest.mark.archive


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
    # redesign 2026-11-02: the span x-range kept in the data (no longer drawn) covers exactly these three quotes and not the next one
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


# ------------------------------------------------- static no-arbitrage of the network (R2) ----
def _implied_cdf_by_hand(Cnn_i, T, h):
    """Q on the nodes that have both neighbours, by slicing (independent of extract.ivsmile.implied_cdf)."""
    n = int(round(h / 0.625))
    return np.exp(M.R * T) * (Cnn_i[2 * n:] - Cnn_i[:-2 * n]) / (2.0 * h) + 1.0, n


def test_static_arbitrage_block_is_recomputed_from_the_cached_grid(computed):
    _, meta = computed
    sa = meta["static_arbitrage"]
    with np.load(X.ARRAYS_NPZ) as z:
        K, Cnn = z["K"], z["C_nn"]
    assert sa["h"] == 10.0 and sa["h_alt"] == 20.0 and sa["threshold"] == -1e-5
    for i, T in enumerate(M.TAUS):
        row, (qlo, qhi) = sa["per_tau"][i], M.QUOTED_RANGE[T]
        assert row["tau"] == T
        for h, tag in ((10.0, ""), (20.0, "_h20")):
            Q, n = _implied_cdf_by_hand(Cnn[i], T, h)
            Kn = K[n:-n]
            j = int(np.argmin(Q))
            assert abs(row["q_min" + tag] - Q[j]) < 1e-15 and row["K_at_min" + tag] == Kn[j]
        Q, n = _implied_cdf_by_hand(Cnn[i], T, 10.0)
        Kn = K[n:-n]
        neg = Q < -1e-5
        assert row["K_neg_lo"] == Kn[neg][0] and row["K_neg_hi"] == Kn[neg][-1] and row["n_neg"] == int(neg.sum())
        assert not (neg & (Kn >= qlo) & (Kn <= qhi)).any() and row["all_neg_outside_quoted"] is True
        assert row["K_neg_hi"] < qlo - 100.0 and row["gap_neg_hi_to_lowest_quote"] > 100.0
        assert row["K_neg_lo_r10"] % 10 == 0 and abs(row["K_neg_lo_r10"] - row["K_neg_lo"]) <= 5.0
        assert row["K_neg_hi_r100"] % 100 == 0 and abs(row["K_neg_hi_r100"] - row["K_neg_hi"]) <= 50.0
        assert -4e-4 < row["q_min"] < -2e-4 and -4e-4 < row["q_min_h20"] < -2e-4
    # the Q < 0 edges of the verified table (426 to 3489 at tau = 0.123), with no noise margin
    assert round(sa["per_tau"][0]["K_neg_lo_zero"]) == 426 and round(sa["per_tau"][0]["K_neg_hi_zero"]) == 3489
    assert sa["q_min_all"] == min(r["q_min"] for r in sa["per_tau"]) == sa["per_tau"][0]["q_min"]
    assert round(sa["q_min_all"], 6) == -0.000295 and sa["q_min_all_tau"] == 0.123


def test_all_negative_implied_cdf_is_outside_the_quoted_strikes(computed):
    _, meta = computed
    sa = meta["static_arbitrage"]
    assert sa["all_neg_outside_quoted"] is True                           # the required boolean
    assert sa["all_neg_outside_quoted_3sigma"] is True and sa["all_neg_outside_quoted_zero"] is True
    assert meta["claims"]["network_implied_cdf_negative_only_outside_quoted_strikes"] is True
    assert all(r["all_neg_outside_quoted"] and r["n_neg_inside_quoted"] == 0 for r in sa["per_tau"])
    # the check is not vacuous: with a threshold that quoted strikes do fall below it fails
    with np.load(X.ARRAYS_NPZ) as z:
        K, Cnn = z["K"], z["C_nn"]
    Q, n = _implied_cdf_by_hand(Cnn[0], M.TAUS[0], 10.0)
    Kn = K[n:-n]
    assert ((Q < 0.5) & (Kn >= 3800.0) & (Kn <= 8400.0)).any()


def test_float32_noise_of_the_difference_is_estimated_and_recorded(computed):
    _, meta = computed
    sa = meta["static_arbitrage"]
    with np.load(X.ARRAYS_NPZ) as z:
        K, Cnn = z["K"], z["C_nn"]
    win = (K[1:-1] >= 200.0) & (K[1:-1] <= 3000.0)
    for i, T in enumerate(M.TAUS):
        row = sa["per_tau"][i]
        sigma_c = float(np.std(np.diff(Cnn[i], 2)[win]) / np.sqrt(6.0))
        assert abs(row["noise_sigma_C"] - sigma_c) < 1e-12
        sigma_q = np.exp(M.R * T) * sigma_c * np.sqrt(2.0) / (2.0 * 10.0)
        assert abs(row["noise_sigma_Q_h10"] - sigma_q) < 1e-12
        assert 5e-6 < row["noise_sigma_Q_h10"] < 3e-5                     # about 1.4e-5
        assert abs(row["noise_sigma_Q_h10_direct"] / row["noise_sigma_Q_h10"] - 1.0) < 0.15   # two estimates agree
        assert row["q_min_over_noise"] > 10.0                             # the dip is far above the noise
    # the 1e-5 threshold of the brief is BELOW one noise s.d. of the difference: recorded, and the edges are
    # also given at 3 sigma (they move by well under 200 strikes; the conclusion does not change)
    assert sa["threshold_over_noise_min"] < 1.0
    for r in sa["per_tau"]:
        assert 0.0 <= r["K_neg_lo_3sigma"] - r["K_neg_lo"] < 100.0
        assert 0.0 <= r["K_neg_hi"] - r["K_neg_hi_3sigma"] < 100.0


# ------------------------------------------------------------ the upside shortfall (R2) ----
def test_upside_shortfall_block_is_recomputed(computed):
    arrays, meta = computed
    us = meta["upside_shortfall"]
    assert us["threshold_rel"] == -0.30
    for blk, i, want_k in zip(us["per_tau"], (2, 4), (7200.0, 8400.0)):
        sel = arrays["q_tau_idx"] == i
        K, x, P, Cn, res = (arrays[k][sel] for k in ("q_K", "q_x", "q_P", "q_C_nn", "q_res_nn_mkt_vp"))
        F = arrays["F"][i]
        rel = (Cn - P) / P
        js = next(j for j in range(K.size) if K[j] > F and np.all(rel[j:] <= -0.30))      # by hand
        assert blk["tau"] == M.TAUS[i] and blk["K_s"] == K[js] == want_k and abs(blk["x_s"] - x[js]) < 1e-15
        assert js == 0 or not np.all(rel[js - 1:] <= -0.30) or K[js - 1] <= F             # the SMALLEST such strike
        assert blk["n"] == K.size - js and list(blk["K"]) == list(K[js:])
        short = 100.0 * (P[js:] - Cn[js:]) / P[js:]
        assert abs(blk["rel_shortfall_pct_min"] - short.min()) < 1e-12 and abs(blk["rel_shortfall_pct_max"] - short.max()) < 1e-12
        assert short.min() >= 30.0
        e = res[js:]
        assert blk["iv_lo"] == e[np.argmin(np.abs(e))] and blk["iv_hi"] == e[np.argmax(np.abs(e))]
        assert blk["iv_hi"] < blk["iv_lo"] < 0 and abs(blk["P_max"] - P[js:].max()) < 1e-12
    c, e_ = us["per_tau"]
    assert (round(c["x_s"], 2), round(c["rel_shortfall_pct_min"]), round(c["rel_shortfall_pct_max"])) == (0.21, 33, 99)
    assert (round(c["iv_lo"], 1), round(c["iv_hi"], 1)) == (-1.1, -3.9)
    assert (round(e_["x_s"], 2), round(e_["rel_shortfall_pct_min"]), round(e_["rel_shortfall_pct_max"])) == (0.34, 32, 75)
    assert (round(e_["iv_lo"], 1), round(e_["iv_hi"], 1)) == (-0.9, -2.4)
    assert [r["K_s"] for r in us["rule_all_taus"]] == [None, None, 7200.0, 8000.0, 8400.0]   # rule at every tau
    assert meta["claims"]["upside_shortfall_at_least_30pct_of_price_from_K_s"] is True


def test_far_upside_at_tau_0123_is_above_the_market_on_tiny_prices(computed):
    arrays, meta = computed
    fu = meta["upside_shortfall"]["far_up_0123"]
    sel = (arrays["q_tau_idx"] == 0) & (arrays["q_x"] > 0.2)
    P, Cn, res, K = (arrays[k][sel] for k in ("q_P", "q_C_nn", "q_res_nn_mkt_vp", "q_K"))
    assert fu["n"] == int(sel.sum()) == 12 and fu["K_from"] == K.min() == 7100.0
    assert abs(fu["P_max"] - P.max()) < 1e-12 and P.max() <= 0.24 and abs(fu["P_max"] - 0.234) < 1e-12
    assert fu["all_nn_above_market"] is True and np.all(Cn > P)
    rel = 100.0 * (Cn - P) / P
    assert round(rel.min()) == round(fu["rel_excess_pct_min"]) == 32 and round(rel.max()) == round(fu["rel_excess_pct_max"]) == 656
    assert fu["iv_lo"] == res[np.argmin(np.abs(res))] and fu["iv_hi"] == res[np.argmax(np.abs(res))]
    assert (round(fu["iv_lo"], 1), round(fu["iv_hi"], 1)) == (0.5, 2.7)       # opposite sign to tau = 0.373, 0.871


def test_directed_rounding_helper_and_the_stored_bounds(computed):
    _, meta = computed
    # the helper: "magnitude rounded up" of a negative number is rounding DOWN the signed value
    assert X.directed(-2.9510717e-4, "down", sig=1) == -3.0e-4 and X.directed(-2.9e-4, "down", sig=1) == -2.9e-4
    assert X.directed(0.234, "up", nd=2) == 0.24 and X.directed(0.24, "up", nd=2) == 0.24
    assert X.directed(1.5258e-5, "up", sig=1) == 1.6e-5 and X.directed(-0.0, "up", sig=1) == 0.0
    sa, fu = meta["static_arbitrage"], meta["upside_shortfall"]["far_up_0123"]
    for row in sa["per_tau"]:
        assert row["q_min_bound"] <= row["q_min"] and row["q_min"] - row["q_min_bound"] < 1.0001e-5
    assert sa["q_min_all_bound"] <= sa["q_min_all"] and sa["q_min_all_h20_bound"] <= sa["q_min_all_h20"]
    assert sa["noise_sigma_Q_h10_max_bound"] >= sa["noise_sigma_Q_h10_max"]
    assert fu["P_max_bound"] >= fu["P_max"] and fu["P_max_bound"] - fu["P_max"] < 0.01 + 1e-12
    for blk in meta["upside_shortfall"]["per_tau"]:
        assert blk["P_max_bound"] >= blk["P_max"]


def test_r2_macro_values_quoted_in_the_revised_caption(computed):
    """Every macro of this registry goes through make_numbers' own formatter; none carries a bound flag, the
    directed rounding lives in the data (the *_bound fields), so a nearest-rounding re-derivation agrees."""
    _, meta = computed
    meta = json.loads(D._json_text(meta))
    by_name = {e["macro"]: e for e in N.ENTRIES}
    assert not [e for e in N.ENTRIES if "bound" in e]
    got = {}
    for name, e in by_name.items():
        plain, tex, shown = MN.format_value(_resolve(meta, e["path"]), e["fmt"])
        got[name] = plain
    assert (got["PFIvsArbQminA"], got["PFIvsArbQminAll"]) == ("-3.0e-04", "-3.0e-04")       # magnitude rounded UP
    assert got["PFIvsFarUpPmaxA"] == "0.24"
    assert (got["PFIvsArbKhiA"], got["PFIvsArbKloC"], got["PFIvsArbKhiC"]) == ("3400", "540", "1990")
    assert (got["PFIvsShortKC"], got["PFIvsShortXC"], got["PFIvsShortRelMinC"], got["PFIvsShortRelMaxC"]) == (
        "7200", "0.21", "33", "99")
    assert (got["PFIvsShortIvLoC"], got["PFIvsShortIvHiC"]) == ("-1.1", "-3.9")
    assert (got["PFIvsShortKE"], got["PFIvsShortXE"], got["PFIvsShortIvLoE"], got["PFIvsShortIvHiE"]) == (
        "8400", "0.34", "-0.9", "-2.4")
    assert (got["PFIvsFarUpIvLoA"], got["PFIvsFarUpIvHiA"]) == ("+0.5", "+2.7")
    # the stored bounds are true bounds of the exact values behind them
    for name, exact_path, mode in (("PFIvsArbQminA", "static_arbitrage.per_tau.0.q_min", "lower"),
                                   ("PFIvsArbQminAll", "static_arbitrage.q_min_all", "lower"),
                                   ("PFIvsFarUpPmaxA", "upside_shortfall.far_up_0123.P_max", "upper"),
                                   ("PFIvsArbNoiseQ", "static_arbitrage.noise_sigma_Q_h10_max", "upper")):
        shown, exact = float(got[name]), _resolve(meta, exact_path)
        assert (shown <= exact) if mode == "lower" else (shown >= exact), name


# --------------------------------------------------------------- figure structure ----
def _signature(handle):
    """What a legend glyph looks like: (has line, line width, marker, hatch).  Two entries with the same
    signature would share a glyph."""
    if hasattr(handle, "get_hatch"):
        return ("patch", None, None, handle.get_hatch())
    has_line = handle.get_linestyle() not in ("None", "none", "", " ")
    marker = handle.get_marker()
    return ("line", round(handle.get_linewidth(), 2) if has_line else None,
            marker if marker not in (None, "None", "none", "") else None, None)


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
    assert all(ax.get_xlabel() == r"$x=\log(K/F_T)$" for ax in bot)
    assert all(ax.get_xlabel() == "" for ax in top)
    assert all(ax.get_title() == "" for ax in axes)
    # panel labels carry the maturity: "(a) tau = 0.123"; there is no separate tau text inside the axes
    for ax, tau, tag in zip(top, meta["panel_taus"], "abc"):
        texts = [t.get_text() for t in ax.texts]
        assert texts == [f"({tag}) " + S.tau_label(tau)] and S.tau_label(tau) not in texts
        assert texts[0] == {"a": r"(a) $\tau = 0.123$", "b": r"(b) $\tau = 0.373$", "c": r"(c) $\tau = 0.871$"}[tag]
    assert all(not ax.texts for ax in bot)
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
        # top: a 121-point thick blue line (NaN where undefined) and the black market dots
        line, dots = top[c].lines
        assert _hex(line.get_color()) == blue and line.get_linestyle() == "-"
        assert line.get_linewidth() == S.ROLE["nn"]["lw"]
        assert len(line.get_xdata()) == 121
        assert dots.get_linestyle() == "None" and dots.get_marker() == "o"
        assert np.allclose(dots.get_ydata(), 100 * arrays["q_iv_mkt"][sel])
        np.testing.assert_array_equal(np.isnan(line.get_ydata()), np.isnan(arrays["d_iv_dens"][i]))
        # redesign 2026-11-02: bottom = the zero line and ONE curve, From density minus Market in vol points
        zero, diff = bot[c].lines  # redesign 2026-11-02: zero line + difference, not three lines
        assert _hex(zero.get_color()) == grey and list(zero.get_ydata()) == [0.0, 0.0]
        assert _hex(diff.get_color()) == "#000000" == _hex(S.ROLE["metric"]["color"])  # redesign 2026-11-02: the black "metric" role
        assert diff.get_linestyle() == "-" and diff.get_marker() in (None, "None")  # redesign 2026-11-02: a plain line, no crosses
        assert diff.get_linewidth() == S.ROLE["metric"]["lw"]  # redesign 2026-11-02: width from the role
        d_vp = 100.0 * (arrays["q_iv_dens"][sel] - arrays["q_iv_mkt"][sel])  # redesign 2026-11-02: From density minus Market (vol pts)
        ok = np.isfinite(d_vp)  # redesign 2026-11-02: quotes with an implied vol from the density
        assert np.array_equal(ok, ~arrays["q_undefined"][sel])  # redesign 2026-11-02: the extract's own undefined flags
        assert int((~ok).sum()) == meta["per_tau"][i]["n_undefined"] == (3 if tau == 0.123 else 0)  # redesign 2026-11-02: three at 0.123, none elsewhere
        assert np.array_equal(diff.get_xdata(), arrays["q_x"][sel][ok])  # redesign 2026-11-02: quote strikes, undefined ones left out
        assert np.isfinite(diff.get_ydata()).all()  # redesign 2026-11-02: no NaN gaps
        assert np.allclose(diff.get_ydata(), d_vp[ok], rtol=0, atol=1e-9)  # redesign 2026-11-02: the values
        res = (arrays["q_res_dens_nn_vp"] + arrays["q_res_nn_mkt_vp"])[sel][ok]  # redesign 2026-11-02: (density - NN) + (NN - market)
        assert np.allclose(diff.get_ydata(), res, rtol=0, atol=1e-9)  # redesign 2026-11-02: the same numbers from the stored residuals
    # redesign 2026-11-02: no density - NN line and no NN - market crosses are drawn any more;
    # redesign 2026-11-02: density - NN < 0.05 vol points is checked on the data in test_density_reprices_the_nn_surface


def test_no_hatching_and_the_undefined_quotes_are_left_out_of_the_difference(drawn, computed):  # redesign 2026-11-02: replaces the hatched-span test
    arrays, meta = computed
    fig = drawn
    x123 = arrays["q_x"][arrays["q_tau_idx"] == 0]
    und_x = x123[:3]
    assert all(not ax.patches and not ax.collections for ax in fig.axes)  # redesign 2026-11-02: nothing hatched, shaded or boxed
    assert np.array_equal(arrays["q_x"][arrays["q_undefined"]], und_x)  # redesign 2026-11-02: the three lowest strikes at tau = 0.123
    (_, dots), (zero, diff) = fig.axes[0].lines, fig.axes[3].lines  # redesign 2026-11-02: column (a), top and bottom row
    assert diff.get_xdata().size == x123.size - 3 == meta["per_tau"][0]["n_defined"]  # redesign 2026-11-02: three fewer than the market dots
    assert np.array_equal(diff.get_xdata(), x123[3:])  # redesign 2026-11-02: they are simply absent from the difference
    assert not np.isin(und_x, diff.get_xdata()).any()  # redesign 2026-11-02: none of the undefined strikes is plotted
    assert np.array_equal(dots.get_xdata(), x123)  # redesign 2026-11-02: the market dots still show all quotes
    assert np.isfinite(dots.get_ydata()).all()  # redesign 2026-11-02: the market vol exists at every quote
    for k, tau in ((4, 0.373), (5, 0.871)):  # redesign 2026-11-02: the other two columns lose no quote
        assert fig.axes[k].lines[1].get_xdata().size == int((arrays["q_tau_idx"] == M.TAUS.index(tau)).sum())  # redesign 2026-11-02: all quotes


def _drawn_in_box(ln, box, pad=3.0):  # redesign 2026-11-02: new helper, the legend-covers-no-data check
    # redesign 2026-11-02: True if a vertex of the Line2D (for a drawn line also 0.5-pixel samples along each segment)
    # redesign 2026-11-02: lies within `pad` pixels of the display-space box; NaN gaps are skipped
    pts = ln.get_transform().transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))  # redesign 2026-11-02: display coordinates
    seen = [pts[np.isfinite(pts).all(axis=1)]]  # redesign 2026-11-02: the vertices
    if ln.get_linestyle() not in ("None", "none", "", " "):  # redesign 2026-11-02: a drawn line
        for a, b in zip(pts[:-1], pts[1:]):  # redesign 2026-11-02: each segment
            if np.isfinite(a).all() and np.isfinite(b).all():  # redesign 2026-11-02: not across a NaN gap
                n = int(np.abs(b - a).max() * 2) + 2  # redesign 2026-11-02: 0.5-pixel steps
                seen.append(a + np.linspace(0.0, 1.0, n)[:, None] * (b - a))  # redesign 2026-11-02: samples along the segment
    p = np.vstack(seen)  # redesign 2026-11-02: every sampled point
    hit = (box.x0 - pad <= p[:, 0]) & (p[:, 0] <= box.x1 + pad)  # redesign 2026-11-02: within the box in x ...
    hit &= (box.y0 - pad <= p[:, 1]) & (p[:, 1] <= box.y1 + pad)  # redesign 2026-11-02: ... and in y
    return bool(hit.any())  # redesign 2026-11-02: any point under the legend


def test_two_legends_one_per_row_inside_the_first_column_no_shared_glyph_and_no_overlap(drawn):  # redesign 2026-11-02: renamed (was ..._split_by_row_...)
    fig = drawn
    assert not fig.legends  # redesign 2026-11-02: no figure legend any more
    assert [k for k, ax in enumerate(fig.axes) if ax.get_legend() is not None] == [0, 3]  # redesign 2026-11-02: one axes legend per row, first column
    leg_top, leg_bot = fig.axes[0].get_legend(), fig.axes[3].get_legend()  # redesign 2026-11-02: top row, bottom row
    assert [t.get_text() for t in leg_top.get_texts()] == ["Market", "From density"]  # redesign 2026-11-02: the short legend wording
    assert [t.get_text() for t in leg_bot.get_texts()] == ["Difference"]  # redesign 2026-11-02: the short legend wording
    # R3 renames: the word "recovered" is gone from every legend entry
    assert not any("recovered" in t.get_text().lower() for lg in (leg_top, leg_bot) for t in lg.get_texts())
    # redesign 2026-11-02: no two entries (across both legends) share a glyph: dot, thick blue line, black line
    handles = list(leg_top.legend_handles) + list(leg_bot.legend_handles)
    sigs = [_signature(h) for h in handles]
    cols = [_hex(h.get_color()) for h in handles]  # redesign 2026-11-02: the two lines differ in colour as well
    assert len(sigs) == 3 and len(set(sigs)) == 3 and len(set(zip(sigs, cols))) == 3, sigs  # redesign 2026-11-02: three entries, three glyphs
    assert [s[0] for s in sigs] == ["line"] * 3  # redesign 2026-11-02: no hatch patch any more
    assert sigs[0][2] == "o" and sigs[1][2] is None and sigs[2][2] is None  # redesign 2026-11-02: a dot and two plain lines, no cross
    assert cols == ["#000000", _hex(S.ROLE["nn"]["color"]), "#000000"]  # redesign 2026-11-02: black dot, blue line, black line
    assert sigs[1][1] == S.ROLE["nn"]["lw"] and sigs[2][1] == S.ROLE["metric"]["lw"]  # redesign 2026-11-02: widths of the plotted artists
    # redesign 2026-11-02: each legend sits inside the figure and inside its own axes, on empty ground
    renderer = fig.canvas.get_renderer()
    bt, bb = leg_top.get_window_extent(renderer), leg_bot.get_window_extent(renderer)
    for lb in (bt, bb):
        assert fig.bbox.x0 <= lb.x0 and lb.x1 <= fig.bbox.x1 and fig.bbox.y0 <= lb.y0 and lb.y1 <= fig.bbox.y1
    for ax, lb in ((fig.axes[0], bt), (fig.axes[3], bb)):  # redesign 2026-11-02: replaces the above / below the panels checks
        ab = ax.get_window_extent(renderer)  # redesign 2026-11-02: the axes of this legend
        assert ab.x0 <= lb.x0 and lb.x1 <= ab.x1 and ab.y0 <= lb.y0 and lb.y1 <= ab.y1  # redesign 2026-11-02: inside its axes
        assert not any(_drawn_in_box(ln, lb) for ln in ax.lines)  # redesign 2026-11-02: no plotted point or line under it
    for ax in fig.axes:
        for t in ax.texts:
            assert not bt.overlaps(t.get_window_extent(renderer)) and not bb.overlaps(t.get_window_extent(renderer))
    assert not bt.overlaps(bb)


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
def test_saved_data_is_current(computed, assert_arrays_close, assert_tree_close):
    arrays, meta = computed
    disk_arrays, disk_meta = D.load_data("ivsmile")
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close(disk_arrays, arrays)                        # float arrays rtol 1e-14 / atol 1e-15, others exact
    assert_tree_close(disk_meta, json.loads(D._json_text(meta)))    # floats the same; strings, ints, booleans exact


def test_numbers_registry_resolves_and_formats(computed):
    _, meta = computed
    meta = json.loads(D._json_text(meta))                  # as the render / make_numbers stage sees it
    seen = set()
    for e in N.ENTRIES + NB.ENTRIES:
        assert set(e) - {"bound"} == {"macro", "path", "fmt", "desc"} and e["desc"].isascii()
        assert e.get("bound") in (None, "upper", "lower")
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]) and e["macro"] not in seen
        seen.add(e["macro"])
    for e in N.ENTRIES:
        v = _resolve(meta, e["path"])
        assert isinstance(v, (int, float)) and not isinstance(v, bool), e["macro"]
        plain, tex, shown = MN.format_value(v, e["fmt"], bound=e.get("bound"))     # the real formatter
        assert plain and tex and shown is not None
    assert {e["macro"] for e in N.ENTRIES} >= {
        "PFIvsRmseAll", "PFIvsMaxCfCnn", "PFIvsGapMin", "PFIvsArbQminA", "PFIvsArbKhiA", "PFIvsArbKloC",
        "PFIvsArbKhiC", "PFIvsArbQminAll", "PFIvsShortKC", "PFIvsShortXC", "PFIvsShortRelMinC",
        "PFIvsShortRelMaxC", "PFIvsShortIvLoC", "PFIvsShortIvHiC", "PFIvsShortKE", "PFIvsShortXE",
        "PFIvsShortRelMinE", "PFIvsShortRelMaxE", "PFIvsShortIvLoE", "PFIvsShortIvHiE", "PFIvsFarUpPmaxA",
        "PFIvsFarUpIvLoA", "PFIvsFarUpIvHiA"}
