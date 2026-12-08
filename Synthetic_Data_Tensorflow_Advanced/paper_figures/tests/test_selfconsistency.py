"""Main Figure 2 (selfconsistency): extract, data files, render and the macro registry.

The extract is re-run in memory from the frozen snapshots (about 0.1 s) and compared with the
cached values of the snapshots and with the numbers the figure's caption relies on; the render is
exercised through a temporary data / output directory, so nothing here depends on (or touches)
the committed data/ and out/ files -- except one test that checks they are not stale.

Round 2: panel (a) draws the 16-run mean with two bands (light +-2 s.d., dark +-2 s.e.); panel
(b) adds the reference-mean ticks; the new statistics (band widths and exceedances, reference
mean, Welch t, ladder margin, pooled ratio, clipping effect on the route-A CDF) are recomputed here
from the npz arrays and from the raw snapshot columns by independent code.
"""
import collections
import csv
import json
import os
import re
import subprocess
import sys
import zipfile

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.collections import PolyCollection     # noqa: E402
from matplotlib.legend import Legend                  # noqa: E402
from matplotlib.colors import to_rgb, to_rgba        # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.offsetbox import DrawingArea, OffsetBox   # noqa: E402
from matplotlib.patches import Patch      # noqa: E402  # redesign 2026-11-02: Rectangle was only used for the boxes of panel (b)
from matplotlib.text import Text                     # noqa: E402
from matplotlib.transforms import Bbox              # noqa: E402
from scipy import stats as sps                       # noqa: E402

from paper_figures import data_io as D               # noqa: E402
from paper_figures import make_numbers as MN         # noqa: E402
from paper_figures import manifest as M              # noqa: E402
from paper_figures import prov                       # noqa: E402
from paper_figures import style as S                 # noqa: E402
from paper_figures.extract import selfconsistency as X   # noqa: E402
from paper_figures.pfnumbers import selfconsistency as N  # noqa: E402
from paper_figures.render import selfconsistency as R     # noqa: E402


# archive: every test reads only files inside paper_figures/ (the frozen W1/W2 snapshots, data/)
pytestmark = pytest.mark.archive

TAUS = M.TAUS
N_ABOVE_Q95 = [15, 7, 4, 1, 3]            # runs above the reference 95th percentile, of 16


@pytest.fixture(scope="module")
def built():
    return X.build()


@pytest.fixture(scope="module")
def arrays(built):
    return built[0]


@pytest.fixture(scope="module")
def meta(built):
    return built[1]


@pytest.fixture(scope="module")
def snap():
    with open(X.DATA_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def csv_columns():
    """{tau: {column: ndarray}} from the snapshot CSV, parsed with the csv module."""
    with open(X.CURVES_CSV, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        rows = np.array([[float(v) for v in r] for r in rd])
    out = {}
    for t in TAUS:
        sel = np.isclose(rows[:, 0], t, rtol=0.0, atol=1e-9)
        out[t] = {name: rows[sel, j] for j, name in enumerate(head)}
    return out


@pytest.fixture(scope="module")
def w2():
    """The raw arrays of the second snapshot (same network): grid, call prices, raw density, slopes."""
    with np.load(X.W2_NPZ, allow_pickle=False) as z:
        return {k: z[k] for k in ("K", "C_nn", "f", "dK_primary", "dCdK_hi", "dCdK_lo", "r")}


@pytest.fixture(autouse=True)
def _journal_style():
    S.use()
    yield
    plt.close("all")


# ------------------------------------------------------------------ provenance ----
def test_snapshot_files_match_the_hashes_in_provenance_json(meta):
    with open(X.PROVENANCE_JSON, "r", encoding="utf-8") as fh:
        recorded = json.load(fh)["sources"]
    files = {f["copy"]: f for snap_rec in recorded.values() for f in snap_rec["files"]}
    roles = [s["role"] for s in meta["sources"]]
    assert len(meta["sources"]) == len(X.SOURCE_FILES) + len(X.W2_SOURCE_FILES) == 8
    assert roles.count("data") == 4 and roles.count("definition") == 4
    names = {s["path"].rsplit("/", 1)[-1] for s in meta["sources"]}
    assert {"ivbs_arrays.npz", "ivbs_provenance.json", "pub_compute_ivbs.py"} <= names
    for s in meta["sources"]:
        path = os.path.join(M.W0, *s["path"].split("/"))
        copy = os.path.relpath(path, M.PF).replace(os.sep, "/")
        assert os.path.isfile(path), s["path"]
        assert copy in files, f"{copy} is not recorded in PROVENANCE.json"
        assert D.sha256(path) == files[copy]["sha256"] == s["sha256"], s["path"]


def test_a_changed_snapshot_file_is_refused(monkeypatch):
    monkeypatch.setattr(D, "sha256", lambda path: "0" * 64)
    with pytest.raises(RuntimeError, match="differs from PROVENANCE.json"):
        X.checked_sources()


def test_recomputation_mismatch_raises():
    X._close(1.0, 1.0 + 1e-14, "x")
    with pytest.raises(ValueError, match="recomputed"):
        X._close(1.0, 1.0 + 1e-6, "x")


def test_provenance_scalars(meta, snap):
    p = meta["provenance"]
    assert (p["M"], p["n_runs"], p["M_pooled"], p["dt"]) == (40000, 16, 640000, 0.001)
    assert p["seeds"] == list(range(42, 58)) and p["production_seed"] == 42
    assert p["scheme"] == "Euler-Maruyama in S, float32" and p["antithetic"] is True
    assert p["n_steps"] == 871
    assert p["model"] == "nbexpk7" and (p["S0"], p["r"]) == (M.S0, M.R)
    assert round(p["bandwidth_rep"]) == 109 and p["bandwidth"] == [r["h"] for r in snap["rows"]]
    assert p["model_sha256"] == snap["provenance"]["model_sha256"]
    assert set(p["model_sha256"]) == {"NN_phi_final.keras", "NN_eta_final.keras", "metadata.json"}
    assert meta["taus"] == list(TAUS) and meta["tau_rep"] == M.REP_TAU == TAUS[meta["tau_rep_index"]]
    assert tuple(meta["trained_range"]) == M.TRAINED_RANGE


# ------------------------------------------------- recomputed counts and means ----
def test_counts_means_and_sds_equal_the_snapshot(arrays, meta, snap):
    rows = snap["rows"]
    got_counts = [p["n_above_q95"] for p in meta["per_tau"]]
    assert got_counts == N_ABOVE_Q95 == arrays["n_above_q95"].tolist()
    for i, (r, p) in enumerate(zip(rows, meta["per_tau"])):
        ks = np.array(r["ks_seeds"])
        assert ks.size == 16 and p["n_runs"] == 16
        assert p["n_above_q95"] == int(np.sum(ks > r["floor_q95"]))        # the cached q95
        assert p["ks_mean"] == pytest.approx(r["ks_seed_mean"], rel=1e-12, abs=0)
        assert p["ks_sd"] == pytest.approx(r["ks_seed_sd"], rel=1e-12, abs=0)
        assert p["ks_mean"] == pytest.approx(float(np.mean(ks)), rel=1e-12, abs=0)
        assert p["ks_sd"] == pytest.approx(float(np.std(ks, ddof=1)), rel=1e-12, abs=0)
        assert p["floor_median"] == pytest.approx(r["floor_median"], rel=1e-12, abs=0)
        assert p["floor_q95"] == pytest.approx(r["floor_q95"], rel=1e-12, abs=0)
        assert p["floor_max"] == pytest.approx(r["floor_max"], rel=1e-12, abs=0)
        assert p["ks_prod"] == r["ks"] == r["ks_seeds"][0]                  # seed 42
        assert p["ks_pooled"] == r["ks_pooled"] and p["M_pooled"] == 640000
        np.testing.assert_array_equal(arrays["ks_seeds"][i], r["ks_seeds"])
        np.testing.assert_array_equal(arrays["floor"][i], r["floor"])
        assert arrays["ks_seed_mean"][i] == p["ks_mean"] and arrays["floor_q95"][i] == p["floor_q95"]
    assert arrays["ks_seeds"].shape == arrays["floor"].shape == (5, 16)


def test_reference_median_does_not_exceed_its_95th_percentile(meta):
    for p in meta["per_tau"]:
        assert p["floor_median"] <= p["floor_q95"] <= p["floor_max"], p["tau"]


def test_shortest_maturity_is_resolved_above_the_reference(meta):
    p = meta["per_tau"][0]
    assert p["tau"] == 0.123
    assert p["ks_mean"] > p["floor_q95"] and p["mean_minus_q95"] > 0.001
    assert p["n_above_q95"] == 15 and p["ks_min"] < p["floor_q95"]          # one run is not above
    assert p["ks_mean"] == max(q["ks_mean"] for q in meta["per_tau"])


def test_second_maturity_sits_at_the_upper_edge_of_the_reference(meta):
    p = meta["per_tau"][1]
    assert p["tau"] == 0.2 and p["n_above_q95"] == 7
    assert abs(p["mean_minus_q95"]) < 1e-4                                  # 4.527e-3 against 4.500e-3
    for q in meta["per_tau"][2:]:
        assert q["ks_mean"] < q["floor_q95"]                                # the others: inside the box


def test_pooled_ks_range_and_noise_orientation(meta):
    agg = meta["derived"]["aggregate"]
    assert round(agg["pooled_ks_min"], 4) == 0.0016 and round(agg["pooled_ks_max"], 4) == 0.0035
    for p, d in zip(meta["per_tau"], meta["derived"]["per_tau"]):
        assert d["pooled_noise_median"] == pytest.approx(p["floor_median"] / 4.0, rel=1e-12)
        assert d["pooled_noise_q95"] == pytest.approx(p["floor_q95"] / 4.0, rel=1e-12)
        assert p["ks_pooled"] > d["pooled_noise_q95"]       # a smaller, but resolved, difference
        assert d["pooled_ks_over_noise_median"] > 1.9


def test_dt_check_and_step_ladder(arrays, meta):
    c = meta["dt_check"]
    assert c["tau"] == 0.373 and c["coupled"] is True and c["n_steps"] == [373, 746]
    assert (round(c["ks_dt_mean"], 6), round(c["ks_dt2_mean"], 6)) == (0.003935, 0.003961)
    assert round(c["pooled_gap"], 5) == 0.00029 and c["M_pooled"] == 640000
    assert abs(c["ks_change_mean"]) < 2 * c["ks_change_se"]                 # no resolved change
    assert arrays["dtc_ks_dt"].mean() == pytest.approx(c["ks_dt_mean"], rel=1e-12)
    assert arrays["dtc_gap"].max() == pytest.approx(c["per_run_gap_max"], rel=1e-12)
    assert arrays["dtc_seed"].tolist() == list(range(42, 58))
    lad = meta["ladder"]
    assert lad["tau"] == 0.123 and lad["seed"] == 42 and lad["coupled"] is False
    assert lad["n_steps"] == [123, 246, 492, 984] and lad["refinement_factor"] == 8
    assert [round(k, 5) for k in lad["ks"]] == [0.00484, 0.00503, 0.00581, 0.00500]
    assert lad["ks"][0] == meta["per_tau"][0]["ks_prod"]                    # same run as the figure
    assert min(lad["ks"]) > meta["per_tau"][0]["floor_q95"]                 # persists above the reference
    np.testing.assert_array_equal(arrays["ladder_n"], lad["n_steps"])


# ------------------------------------------------ round 2: reference mean, Welch t, margins ----
def test_reference_mean_counts_above_max_and_welch_t_from_the_arrays(arrays, meta):
    ks, fl = arrays["ks_seeds"], arrays["floor"]
    np.testing.assert_allclose(arrays["ref_mean"], fl.mean(axis=1), rtol=1e-14, atol=0)
    n_max = (ks > fl.max(axis=1, keepdims=True)).sum(axis=1)
    assert n_max.tolist() == [11, 1, 1, 1, 2] == arrays["n_above_ref_max"].tolist()
    for i, p in enumerate(meta["per_tau"]):
        assert p["ref_mean"] == pytest.approx(fl[i].mean(), rel=1e-14)
        assert p["n_above_ref_max"] == n_max[i]
        res = sps.ttest_ind(ks[i], fl[i], equal_var=False)
        assert p["welch_t"] == pytest.approx(res.statistic, rel=1e-10)
        va, vb = ks[i].var(ddof=1) / 16, fl[i].var(ddof=1) / 16
        assert p["welch_df"] == pytest.approx((va + vb) ** 2 / (va ** 2 / 15 + vb ** 2 / 15), rel=1e-10)
    assert [round(p["ref_mean"], 5) for p in meta["per_tau"]] == [0.00336, 0.00313, 0.00317, 0.00344, 0.00309]
    assert [round(p["welch_t"], 1) for p in meta["per_tau"]] == [7.3, 5.4, 1.8, 1.0, 0.9]
    # where the tick of panel (b) falls: inside the box, except at tau = 0.123 (just below its lower edge)
    assert meta["per_tau"][0]["ref_mean"] < meta["per_tau"][0]["floor_median"]
    for p in meta["per_tau"][1:]:
        assert p["floor_median"] <= p["ref_mean"] <= p["floor_q95"]


def test_pooled_over_scaled_q95_and_ladder_margin(arrays, meta):
    ratio = arrays["ks_pooled"] / (arrays["floor_q95"] / np.sqrt(16))
    got = [t["pooled_over_scaled_q95"] for t in meta["derived"]["per_tau"]]
    np.testing.assert_allclose(got, ratio, rtol=1e-14, atol=0)
    agg = meta["derived"]["aggregate"]
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose((agg["pooled_over_scaled_q95_min"], agg["pooled_over_scaled_q95_max"]),
                               (ratio.min(), ratio.max()), rtol=1e-14, atol=1e-15)
    assert [round(r, 2) for r in ratio] == [3.25, 2.43, 1.39, 1.22, 1.43]
    assert (f"{ratio.min():.1f}", f"{ratio.max():.1f}") == ("1.2", "3.2")
    lad = meta["ladder"]
    margin = (arrays["ladder_ks"] - arrays["floor_q95"][0]) / arrays["ks_seed_sd"][0]
    assert lad["margin_over_q95_sd"] == pytest.approx(margin.tolist(), rel=1e-12)
    assert lad["margin_min_sd"] == pytest.approx(margin.min(), rel=1e-12) and f"{margin.min():.1f}" == "0.5"
    assert np.all(margin > 0.45)                       # every rung of the ladder sits above q95


def test_panel_a_band_statistics_recomputed_from_the_arrays(arrays, meta):
    K, gA, gM, sd = (arrays[k] for k in ("a_K", "a_gA", "a_gB_mean", "a_gB_sd"))
    pa = meta["panel_a"]
    xl = pa["xlim"]
    win = (K >= xl[0]) & (K <= xl[1])
    tr = win & (K >= M.TRAINED_RANGE[0]) & (K <= M.TRAINED_RANGE[1])
    se, gap, peak = sd / 4.0, np.abs(gA - gM), gA.max()
    assert pa["curve"] == "gB_mean" and pa["se_divisor"] == 4.0
    assert pa["n_window_points"] == win.sum() == 2294 and pa["n_window_points_trained"] == tr.sum()
    assert pa["peak_density"] == pytest.approx(peak, rel=1e-14)
    assert pa["band_se_halfwidth_max_pct_peak"] == pytest.approx(100 * (2 * se[win]).max() / peak, rel=1e-12)
    assert pa["band_sd_halfwidth_max_pct_peak"] == pytest.approx(100 * (2 * sd[win]).max() / peak, rel=1e-12)
    assert pa["max_gap_mean_pct"] == pytest.approx(100 * gap[win].max() / peak, rel=1e-12)
    assert pa["max_gap_mean_pct"] == pytest.approx(meta["derived"]["per_tau"][2]["max_gap_rel_peak_pct"], rel=1e-9)
    out_se, out_sd = gap > 2 * se, gap > 2 * sd
    assert pa["frac_outside_band_pct"] == pytest.approx(100 * out_se[win].mean(), rel=1e-12)
    assert pa["frac_outside_band_pct_trained"] == pytest.approx(100 * out_se[tr].mean(), rel=1e-12)
    assert pa["frac_outside_sd_band_pct"] == pytest.approx(100 * out_sd[win].mean(), abs=1e-12)
    assert pa["frac_mass_outside_band_pct"] == pytest.approx(
        100 * np.sum(gA[win] * out_se[win]) / np.sum(gA[win]), rel=1e-12)
    # the numbers of the revised caption
    assert round(pa["band_se_halfwidth_max_pct_peak"], 3) == 0.554
    assert round(pa["band_sd_halfwidth_max_pct_peak"], 2) == 2.22
    assert round(pa["max_gap_mean_pct"], 3) == 0.781
    assert round(pa["frac_outside_band_pct"]) == 25 and 100 * out_se.mean() == pytest.approx(25.0, abs=0.05)
    assert round(pa["frac_outside_band_pct_trained"]) == 32
    assert pa["frac_outside_sd_band_pct"] == 0.0         # the NN curve never leaves the single-run band
    assert round(pa["frac_mass_outside_band_pct"]) == 28  # the exceedance is not a tail artefact
    # the residual strip: difference in percent of the peak, and its symmetric y range
    resid = 100 * (gA - gM) / peak
    assert pa["residual_min_pct"] == pytest.approx(resid[win].min(), rel=1e-12)
    assert pa["residual_max_pct"] == pytest.approx(resid[win].max(), rel=1e-12)
    assert pa["residual_min_at_K"] == K[win][np.argmin(resid[win])] == 6310.0
    assert pa["residual_max_at_K"] == K[win][np.argmax(resid[win])] == 5040.0
    assert pa["max_gap_mean_pct"] == pytest.approx(max(-pa["residual_min_pct"], pa["residual_max_pct"]), rel=1e-12)
    assert (round(pa["residual_min_pct"], 3), round(pa["residual_max_pct"], 3)) == (-0.781, 0.471)
    ylim = pa["residual_ylim_pct"]
    need = max(pa["band_sd_halfwidth_max_pct_peak"], np.abs(resid[win]).max())
    assert ylim == pytest.approx(2.6, abs=1e-9)                                  # "about +-2.6%"
    assert ylim >= 1.1 * need and ylim <= 1.3 * need + 0.2                       # room around both bands, not wasteful
    assert ylim == pytest.approx(np.ceil(1.15 * need / 0.2) * 0.2, abs=1e-9)


# ------------------------------------------------------------------ curves ----
def test_panel_a_curves_are_the_csv_columns_inside_the_window(arrays, meta, csv_columns):
    c = csv_columns[0.373]
    lo = float(np.interp(1e-3, c["FA"], c["K"]))
    hi = float(np.interp(1 - 1e-3, c["FA"], c["K"]))
    w = hi - lo
    xlim = meta["panel_a"]["xlim"]
    assert xlim == pytest.approx([lo - 0.04 * w, hi + 0.04 * w], rel=1e-12)
    assert 2300 < xlim[0] < 2340 and 8040 < xlim[1] < 8070                # the original plot window
    K = arrays["a_K"]
    assert K.size == meta["panel_a"]["n_points"] == 2296
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(np.diff(K), 2.5, rtol=1e-14, atol=1e-15)
    assert K[0] <= xlim[0] and K[-1] >= xlim[1] and K[0] > xlim[0] - 2.5 - 1e-9
    assert K[-1] < xlim[1] + 2.5 + 1e-9
    sel = np.isin(c["K"], K)
    assert sel.sum() == K.size
    for name in ("gA", "gB", "gB_sd", "gB_mean"):
        np.testing.assert_allclose(arrays["a_" + name], c[name][sel], rtol=1e-12, atol=0)
    assert np.all(arrays["a_gB_sd"] >= 0) and np.all(arrays["a_gA"] >= 0)
    assert 5.6e-4 < arrays["a_gA"].max() < 5.7e-4                           # peak of 5.66e-4


def test_derived_gaps_recomputed_independently(meta, csv_columns):
    for i, t in enumerate(TAUS):
        c = csv_columns[t]
        K, gA, gBm, gB = c["K"], c["gA"], c["gB_mean"], c["gB"]
        peak = gA.max()
        d = meta["derived"]["per_tau"][i]
        assert d["tau"] == t
        assert d["max_gap_rel_peak"] == pytest.approx(np.max(np.abs(gA - gBm)) / peak, rel=1e-9)
        assert d["max_gap_rel_peak_seed42"] == pytest.approx(np.max(np.abs(gA - gB)) / peak, rel=1e-9)
        assert d["max_gap_rel_peak_pct"] == pytest.approx(100 * d["max_gap_rel_peak"], rel=1e-12)
        assert d["band_halfwidth_pct_peak"] == pytest.approx(
            200 * c["gB_sd"].max() / c["gB_mean"].max(), rel=1e-9)
        # L1 over the trained range by an explicit trapezoid sum
        k = (K >= 3600) & (K <= 10000)
        Kt, f, g = K[k], gA[k], gBm[k]
        l1 = np.sum(0.5 * (np.abs(f - g)[1:] + np.abs(f - g)[:-1]) * np.diff(Kt))
        mass = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(Kt))
        assert d["l1_rel_trained"] == pytest.approx(l1 / mass, rel=1e-9)
        assert d["l1_rel_trained_pct"] == pytest.approx(100 * l1 / mass, rel=1e-9)
        # the two routes differ by about a percent of the peak, not by tens of percent
        assert 0.002 < d["max_gap_rel_peak"] < 0.02 and 0.002 < d["l1_rel_trained"] < 0.02
    agg = meta["derived"]["aggregate"]
    assert agg["max_gap_rel_peak_pct_max"] == max(d["max_gap_rel_peak_pct"] for d in meta["derived"]["per_tau"])


def test_cached_ks_is_consistent_with_the_cdfs_in_the_csv(meta, csv_columns, snap):
    """Independent check of the cached seed-42 KS: the supremum on the 2.5-point grid is a lower
    bound of the exact one, and close to it."""
    for i, t in enumerate(TAUS):
        c = csv_columns[t]
        grid_ks = np.max(np.abs(c["FA"] - c["FB"]))
        exact = snap["rows"][i]["ks"]
        assert grid_ks <= exact + 1e-7
        assert exact - grid_ks < 5e-4, (t, grid_ks, exact)
        assert meta["derived"]["per_tau"][i]["grid_ks_seed42"] == pytest.approx(grid_ks, rel=1e-9)


# ------------------------------------------------------------ clipping + renormalising ----
def _cumtrapz0(f, K):
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(K))])


def test_clipping_shift_recomputed_from_the_raw_columns(meta, csv_columns, w2):
    """Route A as used against the price-implied CDF, by code independent of the extract."""
    clip = meta["derived"]["clipping"]
    assert clip["same_network_w1_w2"] is True and len(clip["per_tau"]) == 5
    for i, T in enumerate(TAUS):
        c = csv_columns[T]
        K, f = c["K"], c["fA_raw"]
        P = _cumtrapz0(np.maximum(f, 0.0), K)
        Z = P[-1]
        FA = P / Z
        assert np.max(np.abs(FA - c["FA"])) < 2e-8                      # the csv column IS clip + renormalise
        Fr = _cumtrapz0(f, K)
        q_hi = 1.0 + np.exp(M.R * T) * w2["dCdK_hi"][i]
        assert abs(q_hi - 1.0) < 1e-12                                  # the network has no slope at K_hi
        q0 = q_hi - Fr[-1]                                              # its mass below K = 100
        Fu = q0 + Fr                                                    # = 1 + exp(r tau) dC/dK
        last_neg = int(np.flatnonzero(f < 0)[-1])
        bulk = np.arange(K.size) > last_neg
        d = c["FA"] - Fu                                                # route A as used (csv column)
        cl = clip["per_tau"][i]
        assert cl["tau"] == T and cl["K_lobe_end"] == K[last_neg]
        assert cl["shift_bulk"] == pytest.approx(np.abs(d[bulk]).max(), rel=1e-9)
        assert cl["shift_grid"] == pytest.approx(np.abs(d).max(), rel=1e-9)
        assert meta["per_tau"][i]["clip_cdf_shift"] == cl["shift_bulk"]
        assert meta["per_tau"][i]["clip_cdf_shift_grid"] == cl["shift_grid"]
        # closed form beyond the last negative lobe: F_A - F_u = (Z - 1)(1 - F_A) >= 0
        np.testing.assert_allclose(d[bulk], (Z - 1.0) * (1.0 - FA[bulk]), rtol=0, atol=2e-8)
        assert cl["shift_bulk"] == pytest.approx((Z - 1.0) * (1.0 - FA[last_neg + 1]), abs=2e-8)
        assert d[bulk].min() > -2e-8
        assert cl["mass_clip"] == pytest.approx(Z, rel=1e-12) and cl["renorm_delta"] == pytest.approx((Z - 1) / Z)
        assert cl["mass_below_grid"] == pytest.approx(q0, rel=1e-12)
        # the whole-grid maximum is the network's mass below the grid, at the far left of the grid
        assert cl["shift_grid"] > cl["shift_bulk"] and cl["shift_grid_at_K"] < 250
        assert cl["shift_grid"] == pytest.approx(q0, rel=0.05)
        # W2's central difference of the cached prices (h = 50 at K = 100) agrees with q0 to its O(h^2) bias
        assert abs(cl["mass_below_grid_w2_fd"] - q0) < 2.5e-5
        # the price-implied CDF is that of the cached call prices: central difference, h = 10
        n = 16
        Q = 1 + np.exp(M.R * T) * (w2["C_nn"][i][2 * n:] - w2["C_nn"][i][:-2 * n]) / (2 * n * float(w2["dK_primary"]))
        assert np.max(np.abs(Q - np.interp(w2["K"][n:-n], K, Fu))) < 1e-4
        assert cl["digital_fd_max_dev"] < 1e-4 and cl["w1_w2_density_max_rel"] < 1e-5


def test_clipping_aggregate_confirms_the_referee_range_as_a_bound(meta):
    agg, per = meta["derived"]["aggregate"], meta["derived"]["clipping"]["per_tau"]
    shifts = [c["shift_bulk"] for c in per]
    assert agg["clip_cdf_shift_max"] == max(shifts) == meta["per_tau"][4]["clip_cdf_shift"]
    assert agg["clip_cdf_shift_max_up"] >= agg["clip_cdf_shift_max"]
    assert agg["clip_cdf_shift_max_up"] - agg["clip_cdf_shift_max"] < 1e-5          # rounded up to 2 s.f.
    assert agg["clip_cdf_shift_max_up"] == pytest.approx(3.5e-4, rel=1e-12)
    assert agg["clip_cdf_shift_grid_max"] == max(c["shift_grid"] for c in per)
    assert agg["clip_cdf_shift_grid_max_up"] == pytest.approx(4.7e-4, rel=1e-12)
    # the referee's 2.8-3.4e-4 at tau >= 0.373, 18-21% of the pooled KS: true as a bound
    assert [round(x, 5) for x in shifts[2:]] == [0.00028, 0.00029, 0.00034]
    assert agg["clip_share_taus"] == [0.373, 0.603, 0.871]
    assert (round(agg["clip_share_pct_lo"]), round(agg["clip_share_pct_hi"])) == (18, 21)
    for c, p in zip(per, meta["per_tau"]):
        assert c["share_of_pooled_ks_pct"] == pytest.approx(100 * c["shift_bulk"] / p["ks_pooled"], rel=1e-12)
    # ... but it is a bound, not an effect: route A lies ABOVE the price-implied CDF where the paths live, so
    # replacing it lowers the seed-42 grid KS, by less than the bound; the KS is attained in the bulk
    for c in per:
        assert c["seed42_grid_ks_change"] < 0 and abs(c["seed42_grid_ks_change"]) <= c["shift_bulk"] + 1e-9
        assert c["seed42_max_below_bulk"] < 0.25 * c["seed42_grid_ks"]
    assert (round(agg["clip_ks_drop_seed42_min"] * 1e4, 1), round(agg["clip_ks_drop_seed42_max"] * 1e4, 1)) == (0.6, 2.5)


def test_clipping_is_documented_in_the_definitions(meta):
    d = meta["definitions"]["clipping"]
    for word in ("cumtrapz(max(f_raw, 0))", "price-implied", "Q(K_hi) = 1", "last strike with f_raw < 0",
                 "ivbs_arrays.npz", "nbexpk7"):
        assert word in d, word
    assert d.isascii()


# ------------------------------------------------------------- honesty guards ----
def test_data_files_do_not_carry_the_whole_grid_band_statistic(arrays, meta):
    text = D._json_text(meta)
    assert "out_of_2sd" not in text and "2sd" not in text
    assert not any("2sd" in name for name in arrays)
    on_disk = [p for p in D.data_paths(X.KEY) if os.path.exists(p)]
    for p in on_disk:
        if p.endswith(".json"):
            with open(p, encoding="utf-8") as fh:
                assert "out_of_2sd" not in fh.read()
        else:
            with zipfile.ZipFile(p) as zf:
                assert not any("2sd" in n for n in zf.namelist())


def test_no_claim_of_agreement_within_noise_in_the_data_or_the_figure(meta, figure_dirs):
    banned = re.compile(r"within (monte carlo|mc|sampling) (noise|error)|agree within|consistent with noise",
                        re.IGNORECASE)
    assert not banned.search(D._json_text(meta))
    fig, _ = R.make_figure(figure_dirs[0])
    for t in fig.findobj(Text):
        assert not banned.search(t.get_text()), t.get_text()
    assert any("Dupire" in c and "not a direct measure" in c for c in meta["caveats"])
    assert any("shared by all runs" in c for c in meta["caveats"])


# ------------------------------------------------------------------ determinism ----
def test_extract_is_deterministic_and_committed_data_is_current(tmp_path, assert_arrays_close, assert_tree_close):
    a = X.run(tmp_path / "a")
    b = X.run(tmp_path / "b")
    for pa, pb in zip(a, b):
        assert D.sha256(pa) == D.sha256(pb)
    committed = [p for p in D.data_paths(X.KEY) if os.path.exists(p)]
    if len(committed) < 2:
        pytest.skip("data/selfconsistency.{npz,json} not generated yet")
    arr_c, meta_c = D.load_data(X.KEY)
    arr_f, meta_f = D.load_data(X.KEY, tmp_path / "a")
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_tree_close(meta_c, meta_f)                      # the two sha256 equalities above stay exact
    assert_arrays_close(arr_c, arr_f)                      # float arrays rtol 1e-14 / atol 1e-15, others exact


# ------------------------------------------------------------------------ render ----
# redesign 2026-11-02: the render tests below describe the redesigned figure: two panels, short legends, panel (a) without
# redesign 2026-11-02: residual strip and shading, panel (b) with one line and one grey band.  The "Round 2" description in
# redesign 2026-11-02: the docstring above is superseded for them.  test_jitter_is_deterministic_and_within_the_cloud is
# redesign 2026-11-02: removed with the per-run dots of panel (b) it tested.


@pytest.fixture(scope="module")
def figure_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("sc")
    X.run(root / "data")
    return root / "data", root / "out"


def test_render_writes_exact_size_pdf_and_png(figure_dirs):
    data_dir, out_root = figure_dirs
    pdf, png = R.render(data_dir=data_dir, out_root=out_root)
    assert os.path.basename(pdf) == "F2_selfconsistency.pdf" and os.path.basename(png) == "F2_selfconsistency.png"
    assert os.path.getsize(pdf) > 10_000 and os.path.getsize(png) > 10_000
    w, h = M.size("selfconsistency")
    assert w == 7.0 and 3.0 <= h <= 3.2                   # raised from 2.6 in for the residual strip
    assert S._png_size_px(png) == (int(w * S.PNG_DPI), int(h * S.PNG_DPI))
    pw, ph = S._pdf_page_size_in(pdf)
    assert abs(pw - w) < 1e-3 and abs(ph - h) < 1e-3


def _luma(c):
    r, g, b = to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _band_edges(coll, K):
    """(lower, upper) edge of a fill_between PolyCollection at the strikes K."""
    v = coll.get_paths()[0].vertices
    idx = np.minimum(np.searchsorted(K, v[:, 0]), K.size - 1)
    ok = np.isclose(K[idx], v[:, 0], rtol=0, atol=1e-9)
    lo, up = np.full(K.size, np.inf), np.full(K.size, -np.inf)
    for i, y in zip(idx[ok], v[ok, 1]):
        lo[i], up[i] = min(lo[i], y), max(up[i], y)
    return lo, up


LABEL_FROM_PRICES = "From prices"                  # redesign 2026-11-02: the legend wording of the redesigned figure,
LABEL_FROM_VOL = "From volatility"                 # redesign 2026-11-02: written out here, not read from the renderer under test
LABEL_VARIATION = "Simulation variation"           # redesign 2026-11-02: panels (a) and (b): the grey band
LABEL_DIFFERENCE = "Difference"                    # redesign 2026-11-02: panel (b): the line of dots, also its y axis label

_LegendRow = collections.namedtuple("_LegendRow", "area artists text box")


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


def _legends(ax):
    """All Legend artists of an axes (a second ax.legend() call replaces the first unless it is kept)."""
    return [c for c in ax.get_children() if isinstance(c, Legend)]


def _panels(fig):                                              # redesign 2026-11-02: two axes now, no residual strip
    """The two axes in creation order: (a), (b)."""            # redesign 2026-11-02: two axes now, no residual strip
    assert len(fig.axes) == 2                                  # redesign 2026-11-02: two axes now, no residual strip
    main, b = fig.axes                                         # redesign 2026-11-02: two axes now, no residual strip
    return main, b                                             # redesign 2026-11-02: two axes now, no residual strip


def test_layout_two_panels_of_the_same_height(figure_dirs):         # redesign 2026-11-02: no residual strip any more
    fig, meta = R.make_figure(figure_dirs[0])
    main, b = _panels(fig)                                         # redesign 2026-11-02: two axes, no residual strip
    pm, pb = main.get_position(), b.get_position()                 # redesign 2026-11-02: two axes, no residual strip
    # redesign 2026-11-02: (a) and (b) stand side by side with the same bottom and top; (a) is the wider one
    assert pb.y0 == pytest.approx(pm.y0) and pb.y1 == pytest.approx(pm.y1) and pb.x0 > pm.x1 and pm.width > pb.width  # redesign 2026-11-02: see above
    # redesign 2026-11-02: each panel carries its own tick labels and x label (the strike axis is shared with nothing)
    assert main.xaxis.get_tick_params()["labelbottom"] and b.xaxis.get_tick_params()["labelbottom"]   # redesign 2026-11-02: see above
    assert not main.get_shared_x_axes().joined(main, b)            # redesign 2026-11-02: see above
    assert main.get_xlabel() == r"Strike $K$" and b.get_xlabel() == r"Maturity $\tau$ (years)"   # redesign 2026-11-02: see above
    # redesign 2026-11-02: panel letters (a) and (b) only, at the same height for both letters
    letters = [(ax, t) for ax in (main, b) for t in ax.texts if re.fullmatch(r"\([a-z]\)", t.get_text())]   # redesign 2026-11-02: two axes
    assert [(id(ax), t.get_text()) for ax, t in letters] == [(id(main), "(a)"), (id(b), "(b)")]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ya, yb = (t.get_window_extent(rend).y0 for _, t in letters)
    assert abs(ya - yb) < 1.0
    plt.close(fig)


def test_figure_structure_matches_the_specification(figure_dirs):
    data_dir, _ = figure_dirs
    fig, meta = R.make_figure(data_dir)
    main, b = _panels(fig)                                         # redesign 2026-11-02: two axes, no residual strip
    arr, _ = D.load_data(X.KEY, data_dir)
    K, peak = arr["a_K"], meta["panel_a"]["peak_density"]
    assert peak == arr["a_gA"].max()
    # redesign 2026-11-02: main (a): NN solid, 16-run mean dashed, light band; no dark band, no shading
    assert main.get_ylabel() == r"Density $f(K)$ ($\times 10^{-4}$)"
    assert [t.get_text() for t in main.get_legend().get_texts()] == [
        LABEL_FROM_PRICES, LABEL_FROM_VOL, LABEL_VARIATION]        # redesign 2026-11-02: the new legend wording
    assert S.tau_label(0.373) in [t.get_text() for t in main.texts]
    assert main.get_xlim() == pytest.approx(tuple(meta["panel_a"]["xlim"]))
    assert main.get_ylim()[0] == 0.0
    lines = {ln.get_label(): ln for ln in main.lines}
    assert LABEL_FROM_VOL == R.LABEL_FROM_VOL and LABEL_FROM_PRICES == R.LABEL_FROM_PRICES   # redesign 2026-11-02: new wording
    sim = lines[LABEL_FROM_VOL]                                    # redesign 2026-11-02: new wording
    assert sim.get_color() == S.ROLE["lv_sim"]["color"]
    assert list(sim._unscaled_dash_pattern[1]) == list(S.DASHED[1])           # tuple styles report "--"
    np.testing.assert_allclose(sim.get_xdata(), K, rtol=0, atol=0)
    np.testing.assert_allclose(sim.get_ydata(), 1e4 * arr["a_gB_mean"], rtol=1e-14, atol=0)   # the MEAN, not seed 42
    assert np.max(np.abs(sim.get_ydata() - 1e4 * arr["a_gB"])) > 0.05
    nn_solid = lines[LABEL_FROM_PRICES]                            # redesign 2026-11-02: new wording
    assert nn_solid.get_color() == S.ROLE["nn"]["color"] and nn_solid.get_linestyle() == "-"
    assert nn_solid.get_xdata().min() >= M.TRAINED_RANGE[0] - 1e-9          # solid only inside the range
    dotted = [ln for ln in main.lines if ln.get_color() == S.ROLE["nn"]["color"] and ln is not nn_solid]
    assert dotted and all(list(ln._unscaled_dash_pattern[1]) == list(S.DOTTED[1]) for ln in dotted)
    assert max(ln.get_xdata().max() for ln in dotted) <= M.TRAINED_RANGE[0] + 1e-9
    polys = [c for c in main.collections if isinstance(c, PolyCollection)]
    assert len(polys) == 1                                                    # the light band only
    mean_m, sd_m = 1e4 * arr["a_gB_mean"], 1e4 * arr["a_gB_sd"]
    lo, up = _band_edges(polys[0], K)
    np.testing.assert_allclose(up, mean_m + 2 * sd_m, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lo, mean_m - 2 * sd_m, rtol=1e-12, atol=1e-12)
    assert tuple(polys[0].get_facecolor()[0][:3]) == to_rgb(S.ROLE["band"]["facecolor"])
    assert polys[0].get_zorder() < nn_solid.get_zorder()
    # redesign 2026-11-02: the residual strip (difference line, +-2 s.d. / +-2 s.e. bands, its legends) is removed, so is
    # redesign 2026-11-02: panel (b) with its per-run dots, boxes and reference-mean ticks; (a) shares its strike axis with
    # redesign 2026-11-02: nothing, and panel (b) is checked in test_panel_b_draws_the_difference_line_and_the_simulation_band_only
    assert len(fig.axes) == 2 and not main.get_shared_x_axes().joined(main, b)   # redesign 2026-11-02: no residual strip
    # no open markers anywhere (open markers mean "excluded" in this figure set)
    for ax in (main, b):                                           # redesign 2026-11-02: two axes
        for ln in ax.lines + [h for lg in _legends(ax) for h in lg.get_lines()]:
            if ln.get_marker() not in (None, "", "None", "none", " "):
                face = ln.get_markerfacecolor()
                assert to_rgba(face)[3] > 0 and to_rgb(face) != (1.0, 1.0, 1.0), ln.get_label()
    plt.close(fig)


def test_the_shading_and_its_legend_entry_are_gone(figure_dirs):    # redesign 2026-11-02: the shading is removed
    fig, meta = R.make_figure(figure_dirs[0])                      # redesign 2026-11-02: see above
    main, b = _panels(fig)                                         # redesign 2026-11-02: see above
    leg = main.get_legend()                                        # redesign 2026-11-02: see above
    shade_rgb, band_rgb = to_rgb(S.ROLE["shade"]["facecolor"]), to_rgb(S.ROLE["band"]["facecolor"])   # redesign 2026-11-02: see above
    # redesign 2026-11-02: no block of any kind in the plot (the shading was an axvspan, a patch), none of its colour anywhere
    assert not [p for ax in (main, b) for p in ax.patches]         # redesign 2026-11-02: see above
    assert not [c for ax in (main, b) for c in ax.collections if shade_rgb in [tuple(f[:3]) for f in c.get_facecolor()]]   # redesign 2026-11-02: see above
    # redesign 2026-11-02: no legend entry about a trained range, no swatch of the shading colour
    for ax in (main, b):                                           # redesign 2026-11-02: see above
        assert not [t for t in ax.get_legend().get_texts() if re.search("outside|trained", t.get_text())]   # redesign 2026-11-02: see above
        assert shade_rgb not in [tuple(h.get_facecolor()[:3]) for h in ax.get_legend().legend_handles if isinstance(h, Patch)]   # redesign 2026-11-02: see above
    # redesign 2026-11-02: the three glyphs of the main legend all differ: solid blue line, black dashed line, band patch
    sigs = [("Line2D", h.get_linestyle(), tuple(to_rgb(h.get_color()))) if isinstance(h, Line2D)
            else ("Patch", tuple(h.get_facecolor()[:3])) for h in leg.legend_handles]
    assert len(set(sigs)) == 3, sigs                               # redesign 2026-11-02: three glyphs now
    h_nn, h_sim, h_band = leg.legend_handles                       # redesign 2026-11-02: three glyphs now
    assert isinstance(h_band, Patch) and tuple(h_band.get_facecolor()[:3]) == band_rgb != shade_rgb   # redesign 2026-11-02: see above
    plt.close(fig)


def test_panel_b_draws_the_difference_line_and_the_simulation_band_only(figure_dirs):   # redesign 2026-11-02: new test
    fig, meta = R.make_figure(figure_dirs[0])                      # redesign 2026-11-02: new test
    main, b = _panels(fig)                                         # redesign 2026-11-02: new test
    arr, _ = D.load_data(X.KEY, figure_dirs[0])                    # redesign 2026-11-02: new test
    x = np.arange(5.0)                                             # redesign 2026-11-02: new test
    # redesign 2026-11-02: plain axes: the five maturities as equally spaced categories, a distance axis from zero, unscaled
    assert b.get_xlabel() == r"Maturity $\tau$ (years)" and b.get_ylabel() == "Difference" == R.LABEL_DIFFERENCE   # redesign 2026-11-02: new test
    assert [t.get_text() for t in b.get_xticklabels()] == ["0.123", "0.200", "0.373", "0.603", "0.871"]   # redesign 2026-11-02: new test
    assert list(b.get_xticks()) == [0, 1, 2, 3, 4] and b.get_ylim()[0] == 0.0   # redesign 2026-11-02: new test
    fig.canvas.draw()                                              # redesign 2026-11-02: new test
    top = b.get_ylim()[1]                                          # redesign 2026-11-02: new test
    yticks = [t.get_text() for loc, t in zip(b.get_yticks(), b.get_yticklabels()) if -1e-12 <= loc <= top + 1e-12]   # redesign 2026-11-02: new test
    assert yticks == ["0.000", "0.002", "0.004", "0.006", "0.008"]   # redesign 2026-11-02: new test
    # redesign 2026-11-02: two items only: one line of five dots and one grey band; no per-run dots, boxes, ticks or notes
    assert len(b.lines) == 1 and len(b.collections) == 1 and not b.patches   # redesign 2026-11-02: new test
    assert [t.get_text() for t in b.texts] == ["(b)"]              # redesign 2026-11-02: new test
    (line,) = b.lines                                              # redesign 2026-11-02: new test
    (band,) = b.collections                                        # redesign 2026-11-02: new test
    assert isinstance(band, PolyCollection)                        # redesign 2026-11-02: new test
    assert line.get_label() == LABEL_DIFFERENCE and line.get_marker() == "o" and line.get_linestyle() == "-"   # redesign 2026-11-02: new test
    assert line.get_color() == S.ROLE["metric"]["color"] and line.get_markerfacecolor() == line.get_color()   # redesign 2026-11-02: new test
    np.testing.assert_allclose(line.get_xdata(), x, rtol=0, atol=0)   # redesign 2026-11-02: new test
    np.testing.assert_allclose(line.get_ydata(), arr["ks_seed_mean"], rtol=1e-14, atol=0)   # redesign 2026-11-02: the run mean, unscaled
    lo, up = _band_edges(band, x)                                  # redesign 2026-11-02: new test
    np.testing.assert_allclose(lo, arr["floor_median"], rtol=1e-14, atol=0)   # redesign 2026-11-02: the spread already in data/
    np.testing.assert_allclose(up, arr["floor_q95"], rtol=1e-14, atol=0)   # redesign 2026-11-02: the spread already in data/
    assert tuple(band.get_facecolor()[0][:3]) == to_rgb(S.ROLE["band"]["facecolor"])   # redesign 2026-11-02: new test
    assert band.get_zorder() < line.get_zorder()                   # redesign 2026-11-02: new test
    # redesign 2026-11-02: what the picture must show: small at every maturity, slightly larger at the shortest one
    y = line.get_ydata()                                           # redesign 2026-11-02: new test
    assert y.max() < 0.01 and y.argmax() == 0                      # redesign 2026-11-02: small everywhere, largest at tau = 0.123
    assert y[0] > up[0] + 1e-3 and y[0] < 1.5 * y[1:].max()        # redesign 2026-11-02: above the band there, by less than half again
    assert np.all((y[2:] >= lo[2:]) & (y[2:] <= up[2:])) and abs(y[1] - up[1]) < 1e-4   # redesign 2026-11-02: inside it, on its edge at 0.200
    # redesign 2026-11-02: the legend: the line with its dot, then the grey patch of the band
    leg = b.get_legend()                                           # redesign 2026-11-02: new test
    assert [t.get_text() for t in leg.get_texts()] == [LABEL_DIFFERENCE, LABEL_VARIATION]   # redesign 2026-11-02: new test
    h_line, h_band = leg.legend_handles                            # redesign 2026-11-02: new test
    assert h_line.get_marker() == "o" and h_line.get_color() == line.get_color() and h_line.get_linestyle() == "-"   # redesign 2026-11-02: new test
    assert isinstance(h_band, Patch) and tuple(h_band.get_facecolor()[:3]) == to_rgb(S.ROLE["band"]["facecolor"])   # redesign 2026-11-02: new test
    plt.close(fig)                                                 # redesign 2026-11-02: new test


def test_the_plot_holds_only_the_short_legends_axis_labels_and_tau(figure_dirs):   # redesign 2026-11-02: new test
    fig, meta = R.make_figure(figure_dirs[0])                      # redesign 2026-11-02: new test
    main, b = _panels(fig)                                         # redesign 2026-11-02: new test
    fig.canvas.draw()                                              # redesign 2026-11-02: new test
    # redesign 2026-11-02: the whole inventory of words: two short legends, plain axis labels, two panel letters, the one note tau
    assert [[t.get_text() for t in ax.get_legend().get_texts()] for ax in (main, b)] == [   # redesign 2026-11-02: new test
        [LABEL_FROM_PRICES, LABEL_FROM_VOL, LABEL_VARIATION], [LABEL_DIFFERENCE, LABEL_VARIATION]]   # redesign 2026-11-02: new test
    assert [(ax.get_xlabel(), ax.get_ylabel()) for ax in (main, b)] == [   # redesign 2026-11-02: new test
        (r"Strike $K$", r"Density $f(K)$ ($\times 10^{-4}$)"), (r"Maturity $\tau$ (years)", "Difference")]   # redesign 2026-11-02: new test
    assert sorted(t.get_text() for t in main.texts) == sorted(["(a)", S.tau_label(0.373)])   # redesign 2026-11-02: new test
    assert [t.get_text() for t in b.texts] == ["(b)"]              # redesign 2026-11-02: new test
    assert not fig.texts and not fig.legends                       # redesign 2026-11-02: new test
    assert all(t.get_fontsize() == matplotlib.rcParams["legend.fontsize"] for ax in (main, b) for t in ax.get_legend().get_texts())   # redesign 2026-11-02: legends at the package font size
    assert not [ax.get_title(loc) for ax in (main, b) for loc in ("left", "center", "right") if ax.get_title(loc)]   # redesign 2026-11-02: new test
    # redesign 2026-11-02: none of the technical wording of the earlier versions is left anywhere, tick labels included
    banned = re.compile(r"\bKS\b|reference mean|95th|16-run|Monte Carlo|\bMC\b|\bpct\b|outside trained|"   # redesign 2026-11-02: new test
                        r"s\.d\.|s\.e\.|of peak|percentile|rounding|bracket|digital", re.IGNORECASE)   # redesign 2026-11-02: new test
    for t in fig.findobj(Text):                                    # redesign 2026-11-02: new test
        assert not banned.search(t.get_text()), t.get_text()       # redesign 2026-11-02: new test
    plt.close(fig)                                                 # redesign 2026-11-02: new test


def test_legends_and_labels_overlap_neither_curves_nor_the_band(figure_dirs):    # redesign 2026-11-02: no shaded block, no strip
    fig, meta = R.make_figure(figure_dirs[0])
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    main, b = _panels(fig)                                         # redesign 2026-11-02: two axes, no residual strip
    arr, _ = D.load_data(X.KEY, figure_dirs[0])

    def inside(box, pts):
        return (pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1) & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1)

    # redesign 2026-11-02: main: the legend sits above both curves and the light band, upper right
    leg = main.get_legend().get_window_extent(rend)
    K, mean, sd = arr["a_K"], 1e4 * arr["a_gB_mean"], 1e4 * arr["a_gB_sd"]
    for y in (1e4 * arr["a_gA"], mean, mean + 2 * sd):
        assert not inside(leg, main.transData.transform(np.column_stack([K, y]))).any()
    ax_box = main.get_window_extent(rend)
    assert leg.x0 > ax_box.x0 + 0.25 * ax_box.width and leg.x1 <= ax_box.x1 + 1 and leg.y1 <= ax_box.y1 + 1   # upper right
    assert leg.y0 > ax_box.y0 + 0.5 * ax_box.height                      # ... and in the upper half
    tau_box = next(t for t in main.texts if t.get_text() == S.tau_label(0.373)).get_window_extent(rend)
    assert tau_box.x0 < ax_box.x0 + 0.2 * ax_box.width and tau_box.y1 > ax_box.y0 + 0.8 * ax_box.height   # upper left
    assert not tau_box.overlaps(leg)
    # redesign 2026-11-02: the three rows do not overlap each other
    rows = _legend_rows(main.get_legend(), rend)
    assert [r.text.get_text() for r in rows] == [LABEL_FROM_PRICES, LABEL_FROM_VOL, LABEL_VARIATION]   # redesign 2026-11-02: three rows
    for upper_row, lower_row in zip(rows[:-1], rows[1:]):
        assert not upper_row.box.overlaps(lower_row.box) and upper_row.box.y0 >= lower_row.box.y1 - 0.5
    # redesign 2026-11-02: the legend clears the highest point of the curves and the band beneath it by at least 3 pt
    under = main.transData.transform(np.column_stack([K, np.maximum(1e4 * arr["a_gA"], mean + 2 * sd)]))
    under = under[(under[:, 0] >= leg.x0) & (under[:, 0] <= leg.x1)]
    assert under.size and (leg.y0 - under[:, 1].max()) * 72.0 / fig.dpi >= 3.0
    # redesign 2026-11-02: panel (b): the legend lies inside the axes, upper right, clear of the dots, the line and the band
    legb, box_b = b.get_legend().get_window_extent(rend), b.get_window_extent(rend)   # redesign 2026-11-02: see above
    assert legb.x0 >= box_b.x0 and legb.x1 <= box_b.x1 + 1 and legb.y0 >= box_b.y0 and legb.y1 <= box_b.y1 + 1   # redesign 2026-11-02: see above
    assert legb.x0 > box_b.x0 + 0.25 * box_b.width and legb.y0 > box_b.y0 + 0.5 * box_b.height   # redesign 2026-11-02: upper right
    (line,) = b.lines                                              # redesign 2026-11-02: see above
    xs = np.linspace(0.0, 4.0, 801)                                # redesign 2026-11-02: the line and the band at every x, not only at the dots
    curves = [np.interp(xs, line.get_xdata(), line.get_ydata()),   # redesign 2026-11-02: see above
              np.interp(xs, np.arange(5.0), arr["floor_q95"]), np.interp(xs, np.arange(5.0), arr["floor_median"])]   # redesign 2026-11-02: see above
    for ys in curves:                                              # redesign 2026-11-02: see above
        pts = b.transData.transform(np.column_stack([xs, ys]))     # redesign 2026-11-02: see above
        assert not inside(legb, pts).any()                         # redesign 2026-11-02: see above
        under = pts[(pts[:, 0] >= legb.x0) & (pts[:, 0] <= legb.x1)]   # redesign 2026-11-02: see above
        assert under.size and (legb.y0 - under[:, 1].max()) * 72.0 / fig.dpi >= 3.0   # redesign 2026-11-02: at least 3 pt clear
    rows_b = _legend_rows(b.get_legend(), rend)                    # redesign 2026-11-02: see above
    assert [r.text.get_text() for r in rows_b] == [LABEL_DIFFERENCE, LABEL_VARIATION]   # redesign 2026-11-02: see above
    assert not rows_b[0].box.overlaps(rows_b[1].box) and rows_b[0].box.y0 >= rows_b[1].box.y1 - 0.5   # redesign 2026-11-02: see above
    plt.close(fig)


def test_render_module_has_no_colour_literals_and_no_tensorflow():
    path = R.__file__
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    assert not re.search(r"#[0-9A-Fa-f]{6}\b", src), "colours must come from style.ROLE"
    assert not re.search(prov._TF_IMPORT_PATTERN, src, flags=re.MULTILINE)
    code = ("import sys; sys.path.insert(0, %r); import paper_figures.render.selfconsistency; "
            "print('TF', 'tensorflow' in sys.modules)" % M.ADV)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-500:]
    assert "TF False" in out.stdout


# ---------------------------------------------------------------- macro registry ----
def _resolve(meta, path):
    cur = meta
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _plain(e, meta):
    """The formatted value of a registry entry, exactly as make_numbers.py shows it."""
    return MN.format_value(_resolve(meta, e["path"]), e["fmt"], bound=e.get("bound"))[0]


def test_registry_entries_are_well_formed_and_resolve(meta):
    macros = [e["macro"] for e in N.ENTRIES]
    assert len(macros) == len(set(macros)) > 100
    for e in N.ENTRIES:
        assert set(e) in ({"macro", "path", "fmt", "desc"}, {"macro", "path", "fmt", "desc", "bound"})
        assert e.get("bound", "upper") == "upper"
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e["macro"]
        assert e["desc"].isascii() and e["desc"]
        text = _plain(e, meta)
        assert text and text.isascii() and "%" not in text and "\\" not in text, (e["macro"], text)
    # and through the integrator's own builder: every path resolves, every value is finite and fits its format
    entries = [dict(e, key="selfconsistency", origin="registry") for e in N.ENTRIES]
    built, problems = MN.build_macros(entries, {"selfconsistency": meta})
    assert problems == [] and len(built) == len(N.ENTRIES)


def test_registry_values_for_the_caption(meta):
    got = {e["macro"]: _plain(e, meta) for e in N.ENTRIES}
    assert got["PFSelfPaths"] == "40,000" and got["PFSelfRuns"] == "16"
    assert got["PFSelfPooledPaths"] == "640,000" and got["PFSelfDt"] == "0.001"
    assert got["PFSelfBandwidth"] == "109" and got["PFSelfTauRep"] == "0.373"
    assert (got["PFSelfTrainedLo"], got["PFSelfTrainedHi"]) == ("3,600", "10,000")
    assert [got[f"PFSelfAboveRef{w}"] for w in N.TAU_WORDS] == ["15", "7", "4", "1", "3"]
    assert got["PFSelfAboveRefTwo"] == "7"
    assert (got["PFSelfPooledKsMin"], got["PFSelfPooledKsMax"]) == ("0.0016", "0.0035")
    assert (got["PFSelfDtCheckKsCoarse"], got["PFSelfDtCheckKsFine"]) == ("0.003935", "0.003961")
    assert got["PFSelfDtCheckPooledGap"] == "0.00029"
    assert [got[f"PFSelfLadderKs{w}"] for w in ("One", "Two", "Three", "Four")] == [
        "0.00484", "0.00503", "0.00581", "0.00500"]
    assert [got[f"PFSelfLadderSteps{w}"] for w in ("One", "Two", "Three", "Four")] == [
        "123", "246", "492", "984"]
    assert got["PFSelfKsMeanMaxTau"] == "0.123" and got["PFSelfLadderFactor"] == "8"
    assert got["PFSelfRefMedianMin"] == "0.0028" and got["PFSelfRefQNinetyFiveMax"] == "0.0054"
    for w in N.TAU_WORDS:
        assert float(got[f"PFSelfRefMedian{w}"]) <= float(got[f"PFSelfRefQNinetyFive{w}"])
    # round 2
    assert [got[f"PFSelfRefMean{L}"] for L in "ABCDE"] == ["0.0034", "0.0031", "0.0032", "0.0034", "0.0031"]
    assert [got[f"PFSelfAboveMax{L}"] for L in "ABCDE"] == ["11", "1", "1", "1", "2"]
    assert [got[f"PFSelfWelch{L}"] for L in "ABCDE"] == ["7.3", "5.4", "1.8", "1.0", "0.9"]
    assert (got["PFSelfBandSePct"], got["PFSelfBandSdPct"]) == ("0.55", "2.22")
    assert (got["PFSelfFracOutsidePct"], got["PFSelfFracOutsideTrainedPct"], got["PFSelfFracOutsideSdPct"]) == (
        "25", "32", "0")
    assert (got["PFSelfPooledRatioMin"], got["PFSelfPooledRatioMax"]) == ("1.2", "3.2")
    assert got["PFSelfLadderMarginMinSd"] == "0.5"
    assert got["PFSelfMaxGapPctThree"] == "0.8"
    assert (got["PFSelfClipShareLoPct"], got["PFSelfClipShareHiPct"]) == ("18", "21")
    assert (got["PFSelfClipKsDropMin"], got["PFSelfClipKsDropMax"]) == ("6.2e-05", "2.5e-04")


def test_registry_quotes_the_plotted_curve_and_rounds_the_clipping_bounds_up(meta):
    by = {e["macro"]: e for e in N.ENTRIES}
    assert by["PFSelfMaxGapPctThree"]["path"] == "panel_a.max_gap_mean_pct"       # the curve plotted in (a)
    assert _resolve(meta, by["PFSelfMaxGapPctThree"]["path"]) == meta["derived"]["per_tau"][2]["max_gap_rel_peak_pct"]
    agg = meta["derived"]["aggregate"]
    for macro, exact, shown in (("PFSelfClipShiftMax", agg["clip_cdf_shift_max"], "3.5e-04"),
                                ("PFSelfClipShiftGridMax", agg["clip_cdf_shift_grid_max"], "4.7e-04")):
        e = by[macro]
        assert e["fmt"] == "sci1" and e["bound"] == "upper"
        plain, tex, displayed = MN.format_value(_resolve(meta, e["path"]), e["fmt"], bound=e["bound"])
        assert plain == shown and displayed >= exact and displayed - exact < 1e-5   # "up to X" is a true bound
        # ... also when the formatter is applied to the exact value (what the integrator may do)
        assert MN.format_value(exact, "sci1", bound="upper")[0] == shown
        assert tex.endswith("\\times10^{-4}")


def test_registry_agrees_with_the_caption_macros_of_the_original_figure(meta):
    """Cross-check against the numbers file written by the original pipeline (pinned snapshot)."""
    tex = os.path.join(M.SNAP_W1, "Synthetic_Data_Tensorflow_Advanced", "presentation", "figures",
                       "forward_density", "fig_selfconsistency_numbers.tex")
    with open(tex, "r", encoding="utf-8") as fh:
        old = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", fh.read()))
    new = {e["macro"]: _plain(e, meta) for e in N.ENTRIES}
    pairs = {"SCtauRep": "PFSelfTauRep", "SCksMax": "PFSelfKsProdMax", "SCksMin": "PFSelfKsProdMin",
             "SCksMeanMax": "PFSelfKsMeanMax", "SCksMeanMaxTau": "PFSelfKsMeanMaxTau",
             "SCksPooledMax": "PFSelfPooledKsMax", "SCfloorLo": "PFSelfRefMedianMin",
             "SCfloorHi": "PFSelfRefQNinetyFiveMax", "SCpaths": "PFSelfPaths", "SCseeds": "PFSelfRuns",
             "SCdt": "PFSelfDt", "SCbandwidth": "PFSelfBandwidth", "SCKtrainLo": "PFSelfTrainedLo",
             "SCKtrainHi": "PFSelfTrainedHi"}
    for o, n in pairs.items():
        assert old[o] == new[n], (o, old[o], n, new[n])
    assert old["SCdtKS"] == f"{float(new['PFSelfDtCheckKsCoarse']):.4f}"
    assert old["SCdtHalfKS"] == f"{float(new['PFSelfDtCheckKsFine']):.4f}"
    assert old["SCdtGap"] == f"{float(new['PFSelfDtCheckPooledGap']):.4f}"


def test_render_reads_only_the_data_directory():
    with open(R.__file__, "r", encoding="utf-8") as fh:
        src = fh.read()
    for forbidden in ("SNAP_", ".csv", "PROVENANCE", "extract"):
        assert forbidden not in src, forbidden


def test_every_drawn_colour_is_a_role_colour(figure_dirs):
    from matplotlib.collections import Collection
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    keys = ("color", "mec", "mfc", "facecolor", "edgecolor")
    allowed = {"#000000", "#ffffff"}
    for spec in S.ROLE.values():
        allowed |= {to_hex(spec[k]) for k in keys if isinstance(spec.get(k), str) and spec[k] != "none"}
    fig, _ = R.make_figure(figure_dirs[0])
    frames = {id(ax.get_legend().get_frame()) for ax in fig.axes}      # legend frames are not drawn
    used = set()
    for ln in fig.findobj(Line2D):
        if not ln.get_visible():                 # e.g. the (switched-off) grid lines: rc grid colour
            continue
        for c in (ln.get_color(), ln.get_markerfacecolor(), ln.get_markeredgecolor()):
            if isinstance(c, str) and c.lower() in ("none", "auto"):
                continue
            rgba = to_rgba(c)
            if rgba[3] > 0:
                used.add(to_hex(rgba[:3]))
    for art in fig.findobj(Patch) + fig.findobj(Collection):
        if id(art) in frames or not art.get_visible():
            continue
        for c in np.atleast_2d(art.get_facecolor()).tolist() + np.atleast_2d(art.get_edgecolor()).tolist():
            if len(c) >= 4 and c[3] > 0:
                used.add(to_hex(c[:3]))
    assert used <= allowed, sorted(used - allowed)
    assert to_hex(S.ROLE["nn"]["color"]) in used and to_hex(S.ROLE["lv_sim"]["color"]) in used
