"""Main Figure 5 (key ``realised``): extract -> data -> render, the macro registry, and the claims the
caption makes.  Statistics are recomputed here from the arrays or from the frozen inputs with
independent code (plain numpy cumulative sums), never read back from the numbers under test."""
import csv
import datetime
import importlib.util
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
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.colors import same_color                          # noqa: E402
from PIL import Image                                             # noqa: E402
from scipy.stats import gaussian_kde                              # noqa: E402

from paper_figures import data_io as D                            # noqa: E402
from paper_figures import manifest as M                           # noqa: E402
from paper_figures import prov as P                               # noqa: E402
from paper_figures import style as S                              # noqa: E402
from paper_figures.extract import realised as X                   # noqa: E402
from paper_figures.pfnumbers import realised as N                 # noqa: E402
from paper_figures.render import realised as R                    # noqa: E402

TAUS = M.TAUS
LAST = len(TAUS) - 1                                              # tau = 0.871


# -------------------------------------------------------------------- fixtures ----
@pytest.fixture(scope="module")
def bundle():
    return X.build()


@pytest.fixture(scope="module")
def arrays(bundle):
    return bundle[0]


@pytest.fixture(scope="module")
def meta(bundle):
    return bundle[1]


@pytest.fixture(scope="module")
def w3_stats():
    with open(X.SOURCE_FILES["w3_stats_json"], "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def figure(bundle):
    fig, ax, info = R.build_figure(*bundle)
    yield fig, ax, info
    plt.close(fig)


def cum_trapz(x, w):
    """Cumulative trapezoid of w over x, normalised to end at 1 (independent of scipy)."""
    c = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(x))])
    return c / c[-1]


def qskew(x, w, ps=(0.05, 0.50, 0.95)):
    q = np.interp(ps, cum_trapz(x, w), x)
    return float((q[2] + q[0] - 2.0 * q[1]) / (q[2] - q[0]))


def w3_render_module():
    """The W3 render script as a module, loaded without writing bytecode next to it."""
    spec = importlib.util.spec_from_file_location("w3_pubfig_realised_render", X.SOURCE_FILES["w3_render_py"])
    mod = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = keep
    return mod


# ------------------------------------------------------------- z bounds and sources ----
def test_quoted_range_z_bounds_come_from_the_manifest(arrays, meta, w3_stats):
    glo, ghi = M.TRAINED_RANGE
    for j, tau in enumerate(TAUS):
        lo, hi = M.QUOTED_RANGE[tau]
        mu, sd = w3_stats["per_tau"][j]["mu"], w3_stats["per_tau"][j]["sd"]
        assert (arrays["K_lo"][j], arrays["K_hi"][j]) == (lo, hi)
        assert arrays["z_lo"][j] == pytest.approx((lo - mu) / sd, abs=1e-12)
        assert arrays["z_hi"][j] == pytest.approx((hi - mu) / sd, abs=1e-12)
        assert arrays["z_lo"][j] < 0.0 < arrays["z_hi"][j]
        p = meta["per_tau"][j]
        assert (p["tau"], p["K_lo"], p["K_hi"]) == (tau, lo, hi)
        assert p["z_lo"] == arrays["z_lo"][j] and p["z_hi"] == arrays["z_hi"][j]
        assert lo in arrays["K"] and hi in arrays["K"]            # the solid/dotted cut falls on grid nodes
    # the two maturities whose quoted range is narrower than the trained box must not use the box
    for j in (0, 1):
        mu, sd = w3_stats["per_tau"][j]["mu"], w3_stats["per_tau"][j]["sd"]
        box = ((glo - mu) / sd, (ghi - mu) / sd)
        assert (arrays["z_lo"][j], arrays["z_hi"][j]) != pytest.approx(box)
    assert meta["grid"]["trained_range"] == list(M.TRAINED_RANGE)


def test_input_hashes_are_recorded_and_current(meta):
    src = meta["sources"]
    assert set(src) == set(X.SOURCE_FILES)
    for name, rec in src.items():
        assert not os.path.isabs(rec["path"]) and "\\" not in rec["path"]
        path = os.path.join(M.W0, rec["path"])
        assert os.path.isfile(path), name
        assert re.fullmatch(r"[0-9a-f]{64}", rec["sha256"])
        assert D.sha256(path) == rec["sha256"], name
    assert M.W0 not in json.dumps(meta) and os.path.expanduser("~") not in json.dumps(meta)


def test_figure_4_inputs_are_the_pinned_snapshot(meta):
    with open(P.PROVENANCE_JSON, "r", encoding="utf-8") as fh:
        pinned = {f["copy"]: f["sha256"] for f in json.load(fh)["sources"]["ivbs_W2"]["files"]}
    for name in ("w2_moments_csv", "w2_ivbs_arrays_npz", "w2_ivbs_core_py"):
        copy = meta["sources"][name]["path"].split("paper_figures/", 1)[1]
        assert pinned[copy] == meta["sources"][name]["sha256"], name


# ---------------------------------------------------------------- quantile skewness ----
def test_quantile_skews_recomputed_from_the_arrays(arrays, meta):
    K, raw = arrays["K"], arrays["raw_f"]
    for j in range(len(TAUS)):
        p = meta["per_tau"][j]
        clipped = qskew(arrays["z"][j], arrays["g"][j])                      # the plotted density
        raw_sk = qskew(K, raw[j] / np.trapezoid(raw[j], K))                   # unclipped, own mass
        assert clipped == pytest.approx(p["qskew_clipped"], abs=1e-9)
        assert raw_sk == pytest.approx(p["qskew_raw"], abs=1e-9)
        assert p["clip_effect"] == pytest.approx(clipped - raw_sk, abs=1e-12)
        assert clipped < 0.0 and raw_sk < 0.0
        # affine invariance: same statistic from max(raw_f, 0) in strike space
        assert qskew(K, np.maximum(raw[j], 0.0)) == pytest.approx(clipped, abs=1e-10)
        assert -0.18 < clipped < -0.14                                       # "about -0.16"
    z = arrays["z_his"]
    q = np.quantile(z, [0.05, 0.5, 0.95], method="linear")
    realised = float((q[2] + q[0] - 2 * q[1]) / (q[2] - q[0]))
    assert realised == pytest.approx(meta["realised"]["qskew"], abs=1e-12)
    assert -0.58 < realised < -0.52                                          # "about -0.55"
    # standardisation does not matter: same value from the discounted closes themselves
    disc = arrays["realised_closes"] * np.exp(-0.045 * np.arange(z.size) / 252.0)
    qd = np.quantile(disc, [0.05, 0.5, 0.95], method="linear")
    assert float((qd[2] + qd[0] - 2 * qd[1]) / (qd[2] - qd[0])) == pytest.approx(realised, abs=1e-12)
    d = meta["derived"]
    assert d["all_implied_qskew_negative"] and d["realised_qskew_negative"]
    assert d["qskew_clipped_lo"] == min(p["qskew_clipped"] for p in meta["per_tau"])
    assert d["qskew_clipped_hi"] == max(p["qskew_clipped"] for p in meta["per_tau"])
    assert 3.0 < d["qskew_ratio_realised_to_implied_mean"] < 4.0


def test_quartile_robustness_values_keep_the_sign(arrays, meta):
    for j in range(len(TAUS)):
        p = meta["per_tau"][j]
        assert qskew(arrays["z"][j], arrays["g"][j], (0.25, 0.5, 0.75)) == pytest.approx(
            p["bowley_quartile_clipped"], abs=1e-9)
        assert p["bowley_quartile_clipped"] < 0.0 and p["bowley_quartile_raw"] < 0.0
    assert meta["realised"]["bowley_quartile"] < 0.0
    q = np.quantile(arrays["z_his"], [0.25, 0.5, 0.75])
    assert (q[2] + q[0] - 2 * q[1]) / (q[2] - q[0]) == pytest.approx(meta["realised"]["bowley_quartile"], abs=1e-12)


def test_cross_check_against_figure_4_values(meta):
    with open(X.SOURCE_FILES["w2_moments_csv"], newline="") as fh:
        w2 = {M.tau_key(float(r["tau"])): float(r["bowley_skew"]) for r in csv.DictReader(fh)
              if r["side"] == "market"}
    assert 0.14 < -max(w2.values()) < 0.15 and 0.16 < -min(w2.values()) < 0.17
    for j, tau in enumerate(TAUS):
        p = meta["per_tau"][j]
        grid_effect = p["qskew_raw"] - w2[tau]            # 5961-point grid here vs 23841 points in Figure 4
        clip_effect = p["qskew_clipped"] - p["qskew_raw"]
        assert p["w2_qskew"] == w2[tau]
        assert abs(grid_effect) <= 1e-5
        assert abs(clip_effect) <= 3e-3                   # 7.5e-4 of mass clipped
        assert abs(p["qskew_clipped"] - w2[tau]) <= abs(grid_effect) + abs(clip_effect) + 1e-12
        assert p["diff_raw_vs_w2"] == pytest.approx(grid_effect, abs=1e-15)
        assert p["diff_clipped_vs_w2"] == pytest.approx(p["qskew_clipped"] - w2[tau], abs=1e-15)
        assert p["w2_qskew_recomputed"] == pytest.approx(w2[tau], abs=1e-9)   # same definition as W2


# ------------------------------------------------------------ clipping and densities ----
def test_clipped_mass_is_small_and_g_is_the_clipped_renormalised_density(arrays, meta):
    K, raw = arrays["K"], arrays["raw_f"]
    masses = []
    for j in range(len(TAUS)):
        neg = float(np.trapezoid(np.maximum(-raw[j], 0.0), K))
        masses.append(neg)
        assert neg == pytest.approx(meta["per_tau"][j]["neg_mass"], rel=1e-12)
        assert 0.0 < neg <= 1e-3
        fc = np.maximum(raw[j], 0.0)
        sigma = meta["per_tau"][j]["sigma"]
        assert np.allclose(arrays["g"][j], sigma * fc / np.trapezoid(fc, K), rtol=1e-12, atol=0)   # not raw f
        assert np.trapezoid(arrays["g"][j], arrays["z"][j]) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(arrays["z"][j], (K - meta["per_tau"][j]["mu"]) / sigma, rtol=0, atol=1e-12)
    assert max(masses) == pytest.approx(meta["derived"]["neg_mass_max"], rel=1e-12)
    assert max(masses) < 7.6e-4                           # 7.5e-4 to two significant figures
    assert meta["derived"]["neg_mass_max_tau"] == TAUS[int(np.argmax(masses))]
    assert meta["derived"]["clip_effect_abs_max"] < 3e-3


def test_dotted_stretch_is_not_near_zero_density(arrays, meta):
    long_ = meta["per_tau"][LAST]
    g_3600 = float(np.interp(3600.0, arrays["K"], arrays["g"][LAST]))
    assert g_3600 == pytest.approx(long_["g_at_z_lo"], abs=1e-12) and 0.06 < g_3600 < 0.08
    for j in (1, 2, 3, 4):                                # the maturities with a dotted left stretch in view
        assert meta["per_tau"][j]["dotted_left_visible"]
        assert meta["per_tau"][j]["g_at_z_lo"] > 0.01


def test_mass_outside_the_quoted_range_per_maturity(arrays, meta, w3_stats):
    K = arrays["K"]
    for j, tau in enumerate(TAUS):
        lo, hi = M.QUOTED_RANGE[tau]
        c = cum_trapz(arrays["z"][j], arrays["g"][j])
        below, above = float(np.interp(lo, K, c)), 1.0 - float(np.interp(hi, K, c))
        p = meta["per_tau"][j]
        assert p["mass_outside_quoted"] == pytest.approx(below + above, abs=1e-12)
        assert p["mass_outside_quoted_pct"] == pytest.approx(100.0 * (below + above), abs=1e-10)
        # the global-box number of the W3 notes is a different quantity and is kept separate
        trained = float(np.interp(M.TRAINED_RANGE[0], K, c) + 1.0 - np.interp(M.TRAINED_RANGE[1], K, c))
        assert p["mass_outside_trained"] == pytest.approx(w3_stats["per_tau"][j]["mass_outside_domain"], abs=1e-9)
        assert p["mass_outside_trained"] == pytest.approx(trained, abs=1e-12)
    assert 0.05 < meta["derived"]["mass_outside_quoted_pct_lo"] < 0.12
    assert 5.5 < meta["derived"]["mass_outside_quoted_pct_hi"] < 6.2


def test_fifth_percentile_against_the_lowest_quote(arrays, meta):
    below = []
    for j, tau in enumerate(TAUS):
        q05 = float(np.interp(0.05, cum_trapz(arrays["K"], np.maximum(arrays["raw_f"][j], 0.0)), arrays["K"]))
        p = meta["per_tau"][j]
        assert p["q05_K"] == pytest.approx(q05, abs=1e-6)
        assert p["q05_minus_K_lo"] == pytest.approx(q05 - M.QUOTED_RANGE[tau][0], abs=1e-6)
        assert p["q05_supported"]                          # inside Figure 4's 250-point support margin
        if q05 < M.QUOTED_RANGE[tau][0]:
            below.append(tau)
        assert p["q05_below_lowest_quote"] == (q05 < M.QUOTED_RANGE[tau][0])
    assert below == [0.2] == meta["derived"]["q05_below_lowest_quote_taus"]


# ------------------------------------------------------------------ realised path ----
def test_realised_series_and_sample_statistics(arrays, meta, w3_stats):
    closes, z = arrays["realised_closes"], arrays["z_his"]
    r = meta["realised"]
    assert closes.size == z.size == r["n"] == 316
    assert (str(arrays["realised_dates"][0]), str(arrays["realised_dates"][-1])) == ("2001-08-07", "2002-11-01")
    assert abs(closes[0] - M.S0) < 0.01
    disc = closes * np.exp(-0.045 * np.arange(closes.size) / 252.0)
    assert np.array_equal(z, (disc - disc.mean()) / disc.std(ddof=1))
    d = z - z.mean()
    assert float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5) == pytest.approx(r["skew_moment"], abs=1e-12)
    assert r["skew_moment"] == pytest.approx(w3_stats["realised"]["skew_primary_discounted"], abs=1e-12)
    assert r["skew_moment"] == pytest.approx(-0.798, abs=5e-4)
    assert r["skew_moment_r04"] == pytest.approx(-0.800, abs=5e-4)
    rho = float(np.corrcoef(z[:-1], z[1:])[0, 1])
    assert rho == pytest.approx(r["lag1_autocorr"], abs=1e-12) and rho == pytest.approx(0.993, abs=5e-4)
    assert r["n_eff_ar1"] == pytest.approx(z.size * (1 - rho) / (1 + rho), rel=1e-12) and r["n_eff_ar1"] < 1.5
    assert (r["discount_rate"], r["model_rate"]) == (0.045, M.R)
    assert r["fall_end_to_start_pct_abs"] == pytest.approx(45.0, abs=0.1)
    assert r["window_years"] > max(TAUS) and meta["derived"]["window_exceeds_longest_maturity"]


def test_kde_matches_the_w3_render_construction(arrays, meta, w3_stats):
    w3 = w3_render_module()
    z = arrays["z_his"]
    h = float(gaussian_kde(z).factor)
    assert h == pytest.approx(z.size ** -0.2, abs=1e-15) and h == meta["realised"]["kde"]["bandwidth"]
    grid = np.linspace(-4.5, 4.5, 700)                    # the W3 render's own grid
    assert np.array_equal(X.kde_fixed(z, grid, h), w3.kde_fixed(z, grid, h))
    assert np.array_equal(arrays["kde"], w3.kde_fixed(z, arrays["kde_z"], h))
    assert np.array_equal(arrays["kde_z"], np.linspace(-4.2, 4.2, 841))
    src = open(X.SOURCE_FILES["w3_render_py"], "r", encoding="utf-8").read()
    assert "h_scott = float(gaussian_kde(z_his).factor)" in src and "kde_fixed(z_his, zg, h_scott)" in src
    k = meta["realised"]["kde"]
    assert np.trapezoid(arrays["kde"], arrays["kde_z"]) == pytest.approx(1.0, abs=1e-6)
    assert k["skew"] == pytest.approx(w3_stats["checks"]["check9_kde_robustness"]["scott"]["skew"], abs=1e-6)
    assert k["skew"] == pytest.approx(-0.68, abs=5e-3) and k["sd"] == pytest.approx(1.0, abs=5e-3)
    assert np.allclose(arrays["gauss_ref"], np.exp(-0.5 * arrays["kde_z"] ** 2) / np.sqrt(2 * np.pi), rtol=1e-14)


def test_moment_skews_are_supporting_numbers_that_match_w3(meta, w3_stats):
    for j in range(len(TAUS)):
        p, w = meta["per_tau"][j], w3_stats["per_tau"][j]
        assert p["skew_moment"] == pytest.approx(w["skew_quadrature"], abs=1e-9)
        assert p["skew_trunc_trained"] == pytest.approx(w["skew_truncated_domain"], abs=1e-9)
        assert p["skew_quantile_20k"] == w["skew_quantile_20k"]
    long_ = meta["per_tau"][LAST]
    assert long_["skew_trunc_trained"] == pytest.approx(-0.039, abs=5e-4)      # the cached "-0.04"
    assert long_["skew_trunc_quoted"] == pytest.approx(-0.084, abs=5e-4)       # its own quoted range [3600, 9000]
    assert abs(long_["skew_trunc_quoted"]) < abs(long_["skew_moment"]) / 4
    assert meta["derived"]["skew_moment_lo"] == pytest.approx(-0.766, abs=5e-4)
    assert meta["derived"]["skew_moment_hi"] == pytest.approx(-0.420, abs=5e-4)


def test_the_scope_note_states_the_qualitative_limits(meta):
    scope = meta["notes"]["scope"]
    for phrase in ("Qualitative only", "physical measure P", "one path", "risk-neutral measure Q",
                   "not a forecast validation"):
        assert phrase in scope


# ------------------------------------------------- R2: horizon-aligned window (closes up to the last expiry) ----
def _std(x):
    return (x - x.mean()) / x.std(ddof=1)


def _qsk(z, probs):
    q = np.quantile(z, probs, method="linear")
    return float((q[2] + q[0] - 2.0 * q[1]) / (q[2] - q[0]))


def test_aligned_window_is_recomputed_from_the_npz_closes_and_dates(arrays, meta):
    closes = arrays["realised_closes"]
    dates = [datetime.date.fromisoformat(str(s)) for s in arrays["realised_dates"]]
    a = meta["aligned"]
    # the longest expiry: start + 0.871 y, and it is the third Friday of June 2002
    expiry = dates[0] + datetime.timedelta(days=round(max(TAUS) * 365.25))
    fridays = [d for d in (datetime.date(expiry.year, expiry.month, k) for k in range(1, 29)) if d.weekday() == 4]
    assert expiry == fridays[2] == datetime.date(2002, 6, 21)
    assert a["expiry_date"] == a["expiry_third_friday"] == "2002-06-21" and a["expiry_is_third_friday"] is True
    assert a["expiry_days_from_start"] == 318 and a["expiry_days_exact"] == pytest.approx(0.871 * 365.25)
    assert a["expiry_weekday"] == "Friday" and a["expiry_is_trading_day"] is True
    assert datetime.date.fromisoformat(a["expiry_date"]) == expiry                  # a valid ISO date string
    # the aligned closes are the date-ordered prefix up to the expiry
    n = sum(d <= expiry for d in dates)
    assert dates[n - 1] == expiry and dates[n] > expiry
    assert (a["n"], a["n_after_expiry"]) == (n, len(dates) - n) == (221, 95)
    assert (a["start"], a["end"]) == ("2001-08-07", "2002-06-21") and a["window_years"] == pytest.approx(n / 252)

    def z_of(rate, cut):
        return _std(closes[:cut] * np.exp(-rate * np.arange(cut) / 252.0))

    for rate, sfx in ((0.045, ""), (0.04, "_r04")):
        z = z_of(rate, n)
        rho = float(np.corrcoef(z[:-1], z[1:])[0, 1])
        assert _qsk(z, [0.05, 0.5, 0.95]) == pytest.approx(a["qskew" + sfx], abs=1e-12)
        assert _qsk(z, [0.25, 0.5, 0.75]) == pytest.approx(a["bowley_quartile" + sfx], abs=1e-12)
        assert rho == pytest.approx(a["lag1_autocorr" + sfx], abs=1e-12)
        assert n * (1 - rho) / (1 + rho) == pytest.approx(a["n_eff_ar1" + sfx], rel=1e-12)
        assert a["qskew" + sfx] < 0.0 and a["bowley_quartile" + sfx] < 0.0
    # full window at the model's 4%
    assert _qsk(z_of(0.04, len(dates)), [0.05, 0.5, 0.95]) == pytest.approx(meta["realised"]["qskew_r04"], abs=1e-12)
    # falls: start to end, and the largest decline from a running peak
    c = closes[:n]
    assert -100.0 * (c[-1] / c[0] - 1.0) == pytest.approx(a["fall_end_to_start_pct_abs"], abs=1e-12)
    peak, worst = c[0], 0.0
    for x in c:
        peak = max(peak, x)
        worst = max(worst, (peak - x) / peak)
    assert 100.0 * worst == pytest.approx(a["fall_peak_to_trough_pct"], abs=1e-12)
    # months past the expiry
    days_past = (dates[-1] - expiry).days
    assert a["days_past_expiry"] == days_past == 133
    assert days_past / (365.25 / 12.0) == pytest.approx(a["months_past_expiry_exact"], abs=1e-12)
    assert a["months_past_expiry"] == round(days_past / (365.25 / 12.0), 1) == 4.4
    # closes more than one s.d. below the mean (full-window standardisation) all fall after the expiry
    low = np.flatnonzero(z_of(0.045, len(dates)) < -1.0)
    assert (a["n_zlow_full"], a["n_zlow_after_expiry"]) == (low.size, int((low >= n).sum())) == (67, 67)
    assert a["all_zlow_after_expiry"] is True and meta["derived"]["window_exceeds_longest_maturity"]
    # the figures the main thread checked (calendar-day discounting): shown to the same precision, and exactly
    # reproduced by the calendar-day sensitivity block, which is where the 0.002-0.005 differences come from
    assert a["qskew"] == pytest.approx(-0.275, abs=0.004) and a["bowley_quartile"] == pytest.approx(-0.023, abs=0.006)
    assert a["qskew_r04"] == pytest.approx(-0.287, abs=0.004) and a["bowley_quartile_r04"] == pytest.approx(-0.018, abs=0.004)
    assert a["lag1_autocorr"] == pytest.approx(0.968, abs=5e-4) and a["fall_peak_to_trough_pct"] == pytest.approx(34.0, abs=0.5)
    cal = np.array([(d - dates[0]).days for d in dates], float) / 365.25
    sens = a["sensitivity_calendar_day_discount"]
    for rate, sfx in ((0.045, ""), (0.04, "_r04")):
        zc = _std(closes[:n] * np.exp(-rate * cal[:n]))
        assert _qsk(zc, [0.05, 0.5, 0.95]) == pytest.approx(sens["aligned"]["qskew" + sfx], abs=1e-12)
        assert _qsk(zc, [0.25, 0.5, 0.75]) == pytest.approx(sens["aligned"]["bowley_quartile" + sfx], abs=1e-12)
    assert (sens["aligned"]["qskew"], sens["aligned"]["bowley_quartile"]) == pytest.approx((-0.275, -0.023), abs=1e-3)
    assert (sens["aligned"]["qskew_r04"], sens["aligned"]["bowley_quartile_r04"]) == pytest.approx((-0.287, -0.018), abs=1e-3)
    assert sens["full"]["qskew_r04"] == pytest.approx(-0.555, abs=1e-3)


def _moment_skew(x, w):
    w = w / np.trapezoid(w, x)
    m = np.trapezoid(x * w, x)
    sd = np.sqrt(np.trapezoid((x - m) ** 2 * w, x))
    return float(np.trapezoid(((x - m) / sd) ** 3 * w, x))


def test_moment_skew_full_quoted_trained_raw_and_the_extrapolation_flag(arrays, meta):
    K, raw = arrays["K"], arrays["raw_f"]
    with open(X.SOURCE_FILES["w2_moments_csv"], newline="") as fh:
        w2 = {M.tau_key(float(r["tau"])): float(r["skew"]) for r in csv.DictReader(fh) if r["side"] == "market"}
    gaps = []
    for j, tau in enumerate(TAUS):
        p = meta["per_tau"][j]
        lo, hi = M.QUOTED_RANGE[tau]
        z, g = arrays["z"][j], arrays["g"][j]
        quoted, trained = (K >= lo) & (K <= hi), (K >= M.TRAINED_RANGE[0]) & (K <= M.TRAINED_RANGE[1])
        full_sk = _moment_skew(z, g)
        assert full_sk == pytest.approx(p["skew_moment"], abs=1e-12)
        assert _moment_skew(z[quoted], g[quoted]) == pytest.approx(p["skew_trunc_quoted"], abs=1e-12)
        assert _moment_skew(z[trained], g[trained]) == pytest.approx(p["skew_trunc_trained"], abs=1e-12)
        raw_sk = _moment_skew(K, raw[j])                      # unclipped, mass-normalised over its own grid
        assert raw_sk == pytest.approx(p["skew_moment_raw"], abs=1e-12)
        assert abs(raw_sk - w2[tau]) < 5e-4                   # W2's csv: same density on a 4x finer grid
        assert p["skew_moment_raw_w2"] == w2[tau]
        gap = abs(full_sk - _moment_skew(z[quoted], g[quoted]))
        gaps.append(gap)
        assert p["moment_skew_extrapolation_dependent"] is bool(gap >= 0.1)
        assert p["moment_full_minus_quoted"] == pytest.approx(full_sk - _moment_skew(z[quoted], g[quoted]), abs=1e-12)
    flag = all(gap >= 0.1 for gap in gaps)
    assert flag is True                                       # the caption's "at every maturity" depends on this
    assert meta["derived"]["moment_skew_extrapolation_dependent_all"] is flag
    assert meta["moment_skew_extrapolation_dependent_all"] is flag
    assert meta["derived"]["moment_skew_full_minus_quoted_abs_min"] == pytest.approx(min(gaps), abs=1e-12)
    assert 0.19 < min(gaps) < 0.21 and max(gaps) == pytest.approx(0.657, abs=5e-4)
    # the raw density's far-left negative excursion carries a large cubed weight: the raw skew is POSITIVE at 0.123
    assert meta["per_tau"][0]["skew_moment_raw"] == pytest.approx(0.820, abs=5e-4)
    assert meta["derived"]["skew_moment_raw_positive_taus"] == [0.123]
    assert all(meta["per_tau"][j]["skew_moment_raw"] < 0.0 for j in range(1, 5))


# -------------------------------------------------------------------- data on disk ----
def test_committed_data_matches_a_fresh_extract(bundle):
    npz, js = D.data_paths("realised")
    if not (os.path.isfile(npz) and os.path.isfile(js)):
        pytest.skip("data/realised.* not written yet (run python -m paper_figures.extract.realised)")
    arrays, meta = bundle
    got_arrays, got_meta = D.load_data("realised")
    assert set(got_arrays) == set(arrays)
    for name, value in arrays.items():
        assert np.array_equal(got_arrays[name], value), name
    assert got_meta == json.loads(D._json_text(meta))


# ---------------------------------------------------------------------- the registry ----
def _resolve(meta, path):
    cur = meta
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _format(value, fmt):
    if fmt in ("sci1", "sci2"):                           # LaTeX scientific notation is make_numbers' job
        assert np.isfinite(value) and value != 0
        return f"{value:.{int(fmt[-1])}e}"
    return fmt.format(value)


def test_registry_entries_are_well_formed_and_resolve(bundle):
    _, meta = bundle
    macros = [e["macro"] for e in N.ENTRIES]
    assert len(macros) == len(set(macros)) > 80
    for e in N.ENTRIES:
        assert set(e) == {"macro", "path", "fmt", "desc"} and e["desc"]
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e["macro"]
        value = _resolve(meta, e["path"])
        assert not isinstance(value, (list, dict, bool)), e["path"]
        assert _format(value, e["fmt"]), e["macro"]


def test_registry_has_the_r2_macros_with_the_agreed_paths(bundle):
    _, meta = bundle
    by = {e["macro"]: e for e in N.ENTRIES}
    scalar = {
        "PFRealisedAlignedN": ("aligned.n", "{:d}"), "PFRealisedAlignedQskew": ("aligned.qskew", "{:.2f}"),
        "PFRealisedAlignedQuartile": ("aligned.bowley_quartile", "{:.2f}"),
        "PFRealisedAlignedLagOne": ("aligned.lag1_autocorr", "{:.3f}"),
        "PFRealisedAlignedFallPct": ("aligned.fall_peak_to_trough_pct", "{:.0f}"),
        "PFRealisedAlignedQskewRFour": ("aligned.qskew_r04", "{:.2f}"),
        "PFRealisedMonthsPast": ("aligned.months_past_expiry", "{:.1f}"),
        "PFRealisedZlowN": ("aligned.n_zlow_full", "{:d}"), "PFRealisedZlowAfterN": ("aligned.n_zlow_after_expiry", "{:d}"),
        "PFRealisedNAfter": ("aligned.n_after_expiry", "{:d}"), "PFRealisedQskewRFour": ("realised.qskew_r04", "{:.2f}"),
    }
    for macro, (path, fmt) in scalar.items():
        assert (by[macro]["path"], by[macro]["fmt"]) == (path, fmt), macro
        assert _resolve(meta, path) is not None
    for j, letter in enumerate("ABCDE"):
        for kind, field in (("Full", "skew_moment"), ("Quoted", "skew_trunc_quoted"), ("Raw", "skew_moment_raw")):
            e = by[f"PFRealisedMom{kind}{letter}"]
            assert (e["path"], e["fmt"]) == (f"per_tau.{j}.{field}", "{:.2f}")
            assert _resolve(meta, e["path"]) == meta["per_tau"][j][field]
    # integer macros really are integers (their format is {:d}) and the expiry is an ISO date string
    for macro in ("PFRealisedAlignedN", "PFRealisedZlowN", "PFRealisedZlowAfterN", "PFRealisedNAfter"):
        assert isinstance(_resolve(meta, by[macro]["path"]), int)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta["aligned"]["expiry_date"])


def test_registry_headline_values(bundle):
    _, meta = bundle
    got = {e["macro"]: _format(_resolve(meta, e["path"]), e["fmt"]) for e in N.ENTRIES}
    want = {
        "PFRealisedN": "316", "PFRealisedQskew": "-0.55", "PFRealisedQskewTab": "-0.553",
        "PFRealisedQskewImpliedLo": "-0.17", "PFRealisedQskewImpliedHi": "-0.15",
        "PFRealisedQskewImpliedTwo": "-0.171", "PFRealisedQskewImpliedFive": "-0.148",
        "PFRealisedMomentSkewTab": "-0.798", "PFRealisedMomentSkewRFour": "-0.800",
        "PFRealisedKdeSkew": "-0.68", "PFRealisedLagOneAutocorr": "0.993", "PFRealisedNeff": "1.2",
        "PFRealisedRatePct": "4.5", "PFRealisedModelRatePct": "4.0", "PFRealisedFallPct": "45",
        "PFRealisedTruncTrainedLongest": "-0.04", "PFRealisedTruncQuotedLongest": "-0.08",
        "PFRealisedGAtLowestQuoteLongest": "0.07", "PFRealisedQuantileLowMinusLowestQuoteTwo": "-20",
        "PFRealisedClipMassMax": "7.51e-04", "PFRealisedMassOutsideQuotedHiPct": "5.8",
        "PFRealisedTauValueOne": "0.123", "PFRealisedTauValueFive": "0.871",
        # R2: horizon-aligned window and moment skewness per maturity
        "PFRealisedAlignedN": "221", "PFRealisedAlignedQskew": "-0.27", "PFRealisedAlignedQuartile": "-0.02",
        "PFRealisedAlignedLagOne": "0.968", "PFRealisedAlignedFallPct": "34", "PFRealisedAlignedEndFallPct": "26",
        "PFRealisedAlignedQskewRFour": "-0.29", "PFRealisedAlignedNEff": "3.6", "PFRealisedMonthsPast": "4.4",
        "PFRealisedZlowN": "67", "PFRealisedZlowAfterN": "67", "PFRealisedNAfter": "95",
        "PFRealisedQskewRFour": "-0.56", "PFRealisedMomFullA": "-0.77", "PFRealisedMomFullE": "-0.42",
        "PFRealisedMomQuotedB": "-0.10", "PFRealisedMomQuotedE": "-0.08", "PFRealisedMomRawA": "0.82",
        "PFRealisedMomRawB": "-0.21", "PFRealisedMomRawE": "-0.38",
    }
    for macro, text in want.items():
        assert got[macro] == text, macro
    # the registry also works against the file that is actually on disk
    npz, js = D.data_paths("realised")
    if os.path.isfile(js):
        with open(js, "r", encoding="utf-8") as fh:
            on_disk = json.load(fh)
        for e in N.ENTRIES:
            assert _format(_resolve(on_disk, e["path"]), e["fmt"]) == got[e["macro"]], e["macro"]


# ---------------------------------------------------------------------- the figure ----
def test_panel_geometry_text_and_axes(figure):
    fig, ax, info = figure
    assert fig.get_size_inches() == pytest.approx(M.size("realised")) and M.size("realised") == (3.4, 2.6)
    assert len(fig.axes) == 1 and ax.get_title() == "" and len(fig.texts) == 0 and len(ax.texts) == 0
    assert ax.get_xlim() == pytest.approx((-4.2, 4.2))
    assert ax.get_xlabel() == "Standardised level $z$" and ax.get_ylabel() == "Density"
    assert ax.get_ylim()[0] == 0.0
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
    assert R.texts_too_close_to_edge(fig, ax, info["legend"]) == []
    assert not any(ln.get_marker() not in ("None", None, "") for ln in ax.lines)      # no open / excluded markers
    assert ax.get_position().height * M.size("realised")[1] > 2.1                     # legend inside: tall plot area


def test_legend_names_the_data_only_in_one_column(figure):
    fig, ax, info = figure
    leg = info["legend"]
    labels = [t.get_text() for t in leg.get_texts()]
    assert labels == [S.LABELS["realised"], *[S.tau_label(t) for t in TAUS], S.LABELS["gauss"]]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(rend) for t in leg.get_texts()]
    assert len({round(b.x0 / 2.0) for b in boxes}) == 1                               # one column (2-px buckets)
    assert all(b0.y0 > b1.y0 for b0, b1 in zip(boxes, boxes[1:]))                     # top to bottom, in order
    assert 6.5 <= leg.get_texts()[0].get_fontsize() <= 7.0
    colours = [S.ROLE["realised"]["color"], *S.tau_colors(len(TAUS)), S.ROLE["gauss_ref"]["color"]]
    for handle, colour in zip(leg.get_lines(), colours):
        assert same_color(handle.get_color(), colour)


def test_curves_use_style_roles_and_the_quoted_range_split(figure, meta, arrays):
    fig, ax, info = figure
    colours = S.tau_colors(len(TAUS))
    allowed = [S.ROLE["realised"]["color"], S.ROLE["gauss_ref"]["color"], *colours]
    assert all(any(same_color(ln.get_color(), c) for c in allowed) for ln in ax.lines)
    # realised curve: ROLE, and the data KDE except where it lies on the axis
    real = info["line_realised"]
    assert real.get_linewidth() == S.ROLE["realised"]["lw"] and real.get_label() == S.LABELS["realised"]
    tau_zorders = [ln.get_zorder() for ln in ax.lines if ln is not real and ln is not info["line_gauss"]]
    assert real.get_clip_on() and max(tau_zorders) < real.get_zorder() < ax.spines["bottom"].get_zorder()
    y = real.get_ydata()
    assert np.array_equal(np.isnan(y), arrays["kde"] < R.KDE_DRAW_MIN)
    assert np.array_equal(y[~np.isnan(y)], arrays["kde"][arrays["kde"] >= R.KDE_DRAW_MIN])
    assert np.nanmax(y) == pytest.approx(meta["realised"]["kde"]["peak"], rel=1e-12)
    # the N(0,1) yardstick
    g = info["line_gauss"]
    assert g.get_label() == S.LABELS["gauss"] and g.get_linewidth() == S.ROLE["gauss_ref"]["lw"]
    assert np.interp(0.0, g.get_xdata(), g.get_ydata()) == pytest.approx(1 / np.sqrt(2 * np.pi), abs=1e-6)
    # implied curves: solid inside [z_lo, z_hi] of THEIR quoted range, dotted outside
    n_with_dotted_in_view = 0
    for j, tau in enumerate(TAUS):
        lo, hi = float(arrays["z_lo"][j]), float(arrays["z_hi"][j])
        mine = [ln for ln in ax.lines if same_color(ln.get_color(), colours[j])]
        solid = [ln for ln in mine if ln.get_label() == S.tau_label(tau)]
        dotted = [ln for ln in mine if ln.get_label().startswith("_")]
        assert len(solid) == 1 and solid[0].get_linestyle() == "-" and solid[0].get_linewidth() == R.TAU_LW
        xs = solid[0].get_xdata()
        assert xs.min() >= lo - 1e-12 and xs.max() <= hi + 1e-12
        in_view = False
        for ln in dotted:
            x = ln.get_xdata()
            assert ln.get_linestyle() != "-"
            assert x.max() <= lo + 1e-12 or x.min() >= hi - 1e-12            # entirely outside the quoted range
            in_view |= bool(np.any((x > -4.2) & (x < 4.2)))
        n_with_dotted_in_view += in_view
        assert in_view == bool(meta["per_tau"][j]["dotted_left_visible"] or meta["per_tau"][j]["dotted_right_visible"])
        # nothing is lost: the curves together cover the whole window
        xmin = min(ln.get_xdata().min() for ln in mine)
        xmax = max(ln.get_xdata().max() for ln in mine)
        assert xmin <= -4.2 and xmax >= 4.2
    assert n_with_dotted_in_view == meta["derived"]["n_taus_with_visible_dotted"] == 4


def test_legend_covers_no_data(figure, arrays):
    fig, ax, info = figure
    fig.canvas.draw()
    bb = info["legend"].get_window_extent(fig.canvas.get_renderer())
    # no plotted vertex lies inside the legend box (display coordinates)
    for ln in ax.lines:
        xy = ln.get_xydata()
        px = ax.transData.transform(xy[np.isfinite(xy).all(axis=1)])
        assert not np.any((px[:, 0] >= bb.x0) & (px[:, 0] <= bb.x1) & (px[:, 1] >= bb.y0) & (px[:, 1] <= bb.y1))
    # the box is inside the axes, in the empty upper-left region: z < -1, density above 0.22
    assert bb.x0 >= ax.bbox.x0 and bb.x1 <= ax.bbox.x1 and bb.y0 >= ax.bbox.y0 and bb.y1 <= ax.bbox.y1
    z0, z1, y0, y1 = R.legend_box_in_data(fig, ax, info["legend"])
    assert (z0, z1, y0, y1) == pytest.approx(info["legend_box"])
    assert z1 < -1.0 and y0 > 0.22
    # and, from the data alone: every curve over the legend's z-range stays below the legend's bottom
    zk = arrays["kde_z"]
    in_box = (zk >= z0) & (zk <= z1)
    peaks = [float(arrays["kde"][in_box].max()), float(arrays["gauss_ref"][in_box].max())]
    for j in range(len(TAUS)):
        m = (arrays["z"][j] >= z0) & (arrays["z"][j] <= z1)
        peaks.append(float(arrays["g"][j][m].max()))
    assert max(peaks) < y0
    # measured gap (dense sampling, line widths included) and headroom under the top tick
    assert info["clearance_pt"] >= R.MIN_CLEARANCE_PT
    ymax = max(float(np.nanmax(c[1])) for c in info["curves"])
    assert ax.get_ylim()[1] >= ymax                       # no curve is cut by the top


def test_saved_files_have_the_manifest_size_and_are_deterministic(bundle, tmp_path):
    first = R.render(*bundle, out_root=tmp_path / "a")
    second = R.render(*bundle, out_root=tmp_path / "b")
    assert [os.path.basename(p) for p in first] == ["F5_realised.pdf", "F5_realised.png"]
    assert Image.open(first[1]).size == (round(3.4 * 600), round(2.6 * 600))
    for a, b in zip(first, second):
        assert D.sha256(a) == D.sha256(b)


def test_delivered_figure_files_exist_with_the_right_size():
    pdf, png = os.path.join(M.OUT_PDF, "F5_realised.pdf"), os.path.join(M.OUT_PNG, "F5_realised.png")
    if not (os.path.isfile(pdf) and os.path.isfile(png)):
        pytest.skip("out/pdf/F5_realised.pdf not written yet (run python -m paper_figures.render.realised)")
    assert Image.open(png).size == (2040, 1560)
    w, h = S._pdf_page_size_in(pdf)
    assert (w, h) == pytest.approx((3.4, 2.6), abs=0.01)


# ------------------------------------------------------------------------- guards ----
def test_render_module_never_loads_tensorflow():
    code = ("import sys; sys.path.insert(0, %r); import paper_figures.render.realised as r; "
            "print('TF', 'tensorflow' in sys.modules, 'keras' in sys.modules)" % M.ADV)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    assert out.stdout.strip().endswith("TF False False")
    for path in (R.__file__,):
        text = open(path, "r", encoding="utf-8").read()
        assert not re.search(r"^\s*(?:import|from)\s+(?:tensorflow|keras|scipy)\b", text, re.M)


def test_no_training_or_model_saving_calls_in_this_figures_modules(tmp_path):
    for sub, mod in (("extract", X), ("render", R), ("pfnumbers", N)):
        (tmp_path / sub).mkdir()
        shutil.copy(mod.__file__, tmp_path / sub / "realised.py")
    assert P.static_no_training_guard(root=str(tmp_path)) == []
