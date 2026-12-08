"""Main Figure 5 (key ``realised``): extract -> data -> render, the macro registry, and the claims the
caption makes.  Statistics are recomputed here from the arrays or from the frozen inputs with
independent code (plain numpy cumulative sums), never read back from the numbers under test."""
import calendar
import csv
import datetime
import hashlib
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
from paper_figures import make_numbers as MN                      # noqa: E402
from paper_figures import manifest as M                           # noqa: E402
from paper_figures import prov as P                               # noqa: E402
from paper_figures import style as S                              # noqa: E402
from paper_figures.extract import realised as X                   # noqa: E402
from paper_figures.pfnumbers import realised as N                 # noqa: E402
from paper_figures.render import realised as R                    # noqa: E402


# archive: every test reads only files inside paper_figures/ (provenance/snapshots/realised_W3 and
# ivbs_W2, provenance/w0_caches, data/, out/) and calls only the archive-runnable extract realised
pytestmark = pytest.mark.archive

TAUS = M.TAUS
LAST = len(TAUS) - 1                                              # tau = 0.871
W3_NPZ = os.path.join(M.FT_W3, "pubfig_realised_data.npz")        # the merged realised bundle, inside the package
# data/realised.npz as committed: its arrays are the reference of Figure S1 and must never change
REALISED_NPZ_SHA256 = "6c48b6db427591965c14b24aec0990f2aa9f7c8e4b20303821fdd611645cf9a8"
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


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


@pytest.fixture(scope="module")
def aligned_bundle(bundle):
    """(arrays, meta) of data/realised_aligned.*, freshly built from the frozen inputs."""
    return X.build_aligned(bundle[1])


@pytest.fixture(scope="module")
def main_bundle(bundle, aligned_bundle):
    """(arrays, meta) drawn by MAIN Figure 5: realised.* with the realised KDE of the aligned window."""
    return R.main_arrays(bundle[0], aligned_bundle[0]), bundle[1]


@pytest.fixture(scope="module")
def main_figure(main_bundle):
    fig, ax, info = R.build_figure(*main_bundle)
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
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(z, (disc - disc.mean()) / disc.std(ddof=1), rtol=1e-14, atol=1e-15)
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


# ------------------------- R3: the window of MAIN Figure 5 = the closes up to the longest expiry (n = 221) ----
# Float policy of this section: values recomputed here with plain numpy follow the same arithmetic as the extract,
# so they agree to a few ulp; they are compared with rtol = 1e-14, atol = 1e-15 (float64 eps = 2.2e-16, and the
# quartile skewness loses about one digit to cancellation).  Hashes and byte-copied arrays are compared exactly.
def _close(got, want, what=""):
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15, err_msg=what)


def _third_friday(year, month):
    """The third Friday of a month, from the calendar module (independent of the extract's own rule)."""
    days = [d for week in calendar.Calendar().monthdatescalendar(year, month) for d in week
            if d.month == month and d.weekday() == calendar.FRIDAY]
    return days[2]


def _w3_closes_and_dates():
    """Closes and dates straight from the snapshot npz of the merged W3 bundle (plain numpy, no extract code)."""
    with np.load(W3_NPZ, allow_pickle=False) as z:
        return (np.asarray(z["realised_closes"], float),
                [datetime.date.fromisoformat(str(s)) for s in z["realised_dates"]])


def _plain_stats(closes, n, rate):
    """Standardised discounted levels of the first n closes and their statistics, in plain numpy."""
    x = closes[:n] * np.exp(-rate * np.arange(n) / 252.0)
    z = (x - x.mean()) / x.std(ddof=1)
    q, qq = np.quantile(z, [0.05, 0.5, 0.95]), np.quantile(z, [0.25, 0.5, 0.75])
    rho = np.corrcoef(z[:-1], z[1:])[0, 1]
    return dict(z=z, q05=q[0], q50=q[1], q95=q[2], qskew=(q[2] + q[0] - 2 * q[1]) / (q[2] - q[0]),
                q25=qq[0], q75=qq[2], bowley_quartile=(qq[2] + qq[0] - 2 * qq[1]) / (qq[2] - qq[0]),
                lag1_autocorr=rho, n_eff_ar1=n * (1 - rho) / (1 + rho), n_zlow=int(np.sum(z < -1.0)),
                z_min=z.min(), z_max=z.max())


def test_aligned_n_is_221_and_the_longest_expiry_is_the_third_friday(aligned_bundle):
    arrays, meta = aligned_bundle
    closes, dates = _w3_closes_and_dates()
    tau = max(TAUS)
    d365_25, d365 = round(tau * 365.25), round(tau * 365)
    assert tau == 0.871 and (d365_25, d365) == (318, 318)               # both day counts give the same day count
    expiry = dates[0] + datetime.timedelta(days=d365_25)
    assert expiry == dates[0] + datetime.timedelta(days=d365) == _third_friday(2002, 6) == datetime.date(2002, 6, 21)
    assert expiry.weekday() == calendar.FRIDAY and expiry in dates       # a Friday and a trading day
    n = sum(d <= expiry for d in dates)
    assert n == 221 == meta["aligned"]["n"] == arrays["closes"].size == arrays["z_his"].size == arrays["dates"].size
    assert len(dates) == 316 and dates[n - 1] == expiry and dates[n] > expiry
    a = meta["aligned"]
    assert (a["expiry_days_365_25"], a["expiry_days_act365"]) == (318, 318)
    assert a["expiry_same_under_both_day_counts"] is True and a["expiry_is_third_friday"] is True
    assert (a["expiry_date"], a["expiry_act365_date"], a["expiry_third_friday"]) == ("2002-06-21",) * 3
    assert a["expiry_weekday"] == "Friday" and a["expiry_is_trading_day"] is True and a["expiry_tau"] == tau
    assert a["expiry_days_exact_365_25"] == pytest.approx(0.871 * 365.25, abs=1e-12)
    assert a["expiry_days_exact_act365"] == pytest.approx(0.871 * 365.0, abs=1e-12)
    assert (a["start"], a["end"]) == ("2001-08-07", "2002-06-21")
    # the aligned closes are the date-ordered prefix of the committed ones, byte for byte
    assert np.array_equal(arrays["closes"], closes[:n])
    assert [str(s) for s in arrays["dates"]] == [d.isoformat() for d in dates[:n]]
    assert np.array_equal(arrays["i_day"], np.arange(n))


def test_aligned_statistics_are_recomputed_independently_from_the_snapshot_closes(aligned_bundle):
    arrays, meta = aligned_bundle
    closes, dates = _w3_closes_and_dates()
    n, a, f = 221, meta["aligned"], meta["full"]
    for blk, rate in (("model_rate", 0.04), ("original_rate", 0.045)):
        mine, got = _plain_stats(closes, n, rate), a[blk]
        assert got["rate"] == rate and got["rate_pct"] == pytest.approx(100.0 * rate, abs=1e-12)
        for k in ("q05", "q50", "q95", "qskew", "q25", "q75", "bowley_quartile", "lag1_autocorr", "n_eff_ar1",
                  "z_min", "z_max"):
            _close(got[k], mine[k], f"aligned.{blk}.{k}")
        assert got["n_zlow"] == mine["n_zlow"]
        assert got["qskew"] < 0.0 and got["bowley_quartile"] < 0.0
    _close(arrays["z_his"], _plain_stats(closes, n, 0.04)["z"], "z_his")
    _close(arrays["z_his_original_rate"], _plain_stats(closes, n, 0.045)["z"], "z_his_original_rate")
    assert a["model_rate"]["n_zlow"] == a["original_rate"]["n_zlow"] == 36
    # falls of the index: start to end, and the largest decline from a running peak (explicit loop)
    c = closes[:n]
    peak, run_i, worst, i_pk, i_tr = c[0], 0, 0.0, 0, 0
    for i, x in enumerate(c):
        if x > peak:
            peak, run_i = x, i
        if (peak - x) / peak > worst:
            worst, i_pk, i_tr = (peak - x) / peak, run_i, i
    _close(a["fall_peak_to_trough_pct"], 100.0 * worst, "peak-to-trough fall")
    _close(a["fall_start_to_end_pct"], -100.0 * (c[-1] / c[0] - 1.0), "start-to-end fall")
    assert (a["date_peak"], a["date_trough"]) == (dates[i_pk].isoformat(), dates[i_tr].isoformat())
    assert (a["S_first"], a["S_last"], a["S_peak"], a["S_trough"]) == (c[0], c[-1], c[i_pk], c[i_tr])
    assert a["fall_peak_to_trough_pct"] == pytest.approx(34.2, abs=0.05)
    assert a["fall_start_to_end_pct"] == pytest.approx(26.4, abs=0.05)
    # the full 316-close window relative to the expiry (the extent of Figure S1)
    expiry = datetime.date.fromisoformat(a["expiry_date"])
    for blk, rate in (("model_rate", 0.04), ("original_rate", 0.045)):
        mine, got = _plain_stats(closes, len(closes), rate), f[blk]
        for k in ("qskew", "bowley_quartile", "lag1_autocorr", "n_eff_ar1", "q05", "q50", "q95", "q25", "q75"):
            _close(got[k], mine[k], f"full.{blk}.{k}")
        low = np.flatnonzero(mine["z"] < -1.0)
        assert got["n_zlow"] == low.size == 67 and got["n_zlow_after_expiry"] == int((low >= n).sum()) == 67
        assert got["all_zlow_after_expiry"] is bool((low >= n).all()) is True
    days_past = (dates[-1] - expiry).days
    assert f["days_past_expiry"] == days_past == 133 and f["n"] == len(dates) == 316 and f["n_after_expiry"] == 95
    _close(f["months_past_expiry_exact"], days_past / (365.25 / 12.0), "months past expiry")
    assert f["months_past_expiry"] == round(days_past / (365.25 / 12.0), 1) == 4.4
    assert (f["start"], f["end"]) == ("2001-08-07", "2002-11-01")


def test_aligned_standard_lag1_acf_and_effective_n_are_recomputed_with_plain_numpy():
    """The Box-Jenkins lag-1 autocorrelation of the aligned closes at 4.0% and the effective sample size built on it,
    from the snapshot closes with this test's own numpy code (no function of the extract is imported or called).  The
    stored values of data/realised_aligned.json enter only in the two comparisons at the end."""
    closes, _ = _w3_closes_and_dates()                       # the snapshot npz, plain numpy
    n, rate = 221, 0.04
    x = closes[:n] * np.exp(-rate * np.arange(n) / 252.0)    # discounted levels, trading-day index / 252
    d = x - x.mean()                                         # ONE mean, over the whole aligned sample
    rho = float(np.sum(d[:-1] * d[1:]) / np.sum(d * d))      # sum (z_t - zbar)(z_t+1 - zbar) / sum (z_t - zbar)^2
    n_eff = float(n * (1.0 - rho) / (1.0 + rho))             # AR(1) effective sample size
    z = d / x.std(ddof=1)                                    # an affine map of the levels leaves rho unchanged
    dz = z - z.mean()
    assert abs(float(np.sum(dz[:-1] * dz[1:]) / np.sum(dz * dz)) - rho) <= 1e-12
    assert (f"{rho:.2f}", f"{n_eff:.1f}") == ("0.94", "6.6")   # as the two macros show them
    with open(D.data_paths("realised_aligned")[1], "r", encoding="utf-8") as fh:
        stored = json.load(fh)["aligned"]["model_rate"]
    # tolerance: 1e-12 absolute, as agreed for the standard-estimator fields (independent code, own operation order)
    np.testing.assert_allclose(stored["lag1_acf_standard"], rho, rtol=0, atol=1e-12)
    np.testing.assert_allclose(stored["n_eff_acf"], n_eff, rtol=0, atol=1e-12)


def test_aligned_skew_at_4p5_reproduces_the_committed_aligned_block(aligned_bundle, meta):
    a, ref = aligned_bundle[1]["aligned"], meta["aligned"]
    assert abs(a["original_rate"]["qskew"] - ref["qskew"]) <= 1e-12                    # the extract asserts this too
    assert a["original_rate"]["qskew"] == pytest.approx(-0.2725, abs=5e-5)
    for k in ("bowley_quartile", "lag1_autocorr", "n_eff_ar1"):
        assert a["original_rate"][k] == pytest.approx(ref[k], abs=1e-12), k
        assert a["model_rate"][k] == pytest.approx(ref[k + "_r04"], abs=1e-12), k
    assert a["model_rate"]["qskew"] == pytest.approx(ref["qskew_r04"], abs=1e-12)
    assert a["model_rate"]["qskew"] == pytest.approx(-0.2889, abs=5e-5)
    # the three headline numbers of Figure 5, as displayed
    assert (round(a["model_rate"]["qskew"], 2), round(a["original_rate"]["qskew"], 2)) == (-0.29, -0.27)
    assert round(a["model_rate"]["bowley_quartile"], 2) == -0.02 and round(a["model_rate"]["lag1_autocorr"], 2) == 0.97
    # the extract's own parity record
    chk = aligned_bundle[1]["checks"]
    assert chk["parity_max_abs_diff"] <= chk["tol"] == 1e-12 and chk["aligned_qskew_4p5_vs_realised_json"] <= 1e-12
    assert chk["n_equals_221"] is True and chk["expiry_same_under_both_day_counts"] is True


def test_aligned_kde_matches_a_plain_numpy_gaussian_kernel_sum(aligned_bundle):
    arrays, meta = aligned_bundle
    z = arrays["z_his"]
    n = z.size
    h = n ** -0.2                                                    # the Scott factor of a 1-D sample
    xs = z / np.sqrt(1.0 + h ** 2)                                   # data pre-shrunk by (1 + h^2)^(-1/2)
    g = np.linspace(-4.2, 4.2, 841)
    dens = np.exp(-0.5 * ((g[:, None] - xs[None, :]) / h) ** 2).sum(axis=1) / (n * h * np.sqrt(2.0 * np.pi))
    # scipy evaluates the same sum on whitened coordinates: a few ulp apart, hence rtol 1e-11 here (not 1e-14)
    np.testing.assert_allclose(arrays["kde"], dens, rtol=1e-11, atol=1e-15)
    assert np.array_equal(arrays["kde_z"], g)
    k = meta["aligned"]["kde"]
    assert k["bandwidth"] == pytest.approx(h, abs=1e-15) and k["n_grid"] == 841 and (k["grid_lo"], k["grid_hi"]) == (-4.2, 4.2)
    assert k["pre_shrink"] == pytest.approx(1.0 / np.sqrt(1.0 + h ** 2), abs=1e-15) and k["rate"] == 0.04
    assert k["peak"] == float(arrays["kde"].max()) and k["mode"] == float(g[int(np.argmax(arrays["kde"]))])
    assert np.trapezoid(arrays["kde"], g) == pytest.approx(k["integral"], abs=1e-15)
    assert k["integral"] == pytest.approx(1.0, abs=1e-6)
    assert k["sd"] == pytest.approx(1.0, abs=5e-3) and k["skew"] < 0.0
    assert not np.array_equal(arrays["kde"], D.load_data("realised")[0]["kde"])        # not the 316-close curve


def test_committed_aligned_data_matches_a_fresh_extract(aligned_bundle, assert_arrays_close, assert_tree_close):
    npz, js = D.data_paths("realised_aligned")
    if not (os.path.isfile(npz) and os.path.isfile(js)):
        pytest.skip("data/realised_aligned.* not written yet (run python -m paper_figures.extract.realised)")
    arrays, meta = aligned_bundle
    got_arrays, got_meta = D.load_data("realised_aligned")
    assert set(got_arrays) == set(arrays) == {"kde_z", "kde", "z_his", "z_his_original_rate", "closes", "dates", "i_day"}
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close(got_arrays, arrays)                # float arrays rtol 1e-14 / atol 1e-15, others exact
    assert_tree_close(got_meta, json.loads(D._json_text(meta)))


def test_aligned_json_records_its_sources_and_definitions(aligned_bundle):
    meta = aligned_bundle[1]
    assert meta["key"] == "realised_aligned"
    assert set(meta["sources"]) == {"w3_data_npz", "w3_stats_json", "w3_compute_py", "w3_render_py", "w3_notes_md"}
    for name, rec in meta["sources"].items():
        assert not os.path.isabs(rec["path"]) and "\\" not in rec["path"] and "/provenance/snapshots/realised_W3/" in rec["path"]
        assert re.fullmatch(r"[0-9a-f]{64}", rec["sha256"]) and D.sha256(os.path.join(M.W0, rec["path"])) == rec["sha256"], name
    assert M.W0 not in json.dumps(meta) and os.path.expanduser("~") not in json.dumps(meta)
    for key in ("aligned", "expiry", "level", "model_rate", "original_rate", "qskew", "bowley_quartile", "kde", "full"):
        assert meta["definitions"][key].strip(), key
    assert "5/50/95" in meta["definitions"]["qskew"] and "ddof=1" in meta["definitions"]["level"]
    assert "Qualitative only" in meta["notes"]["scope"] and "not a forecast validation" in meta["notes"]["scope"]
    assert "NOT verified" in meta["notes"]["expiry_metadata"]        # the maturity file could not be read: said so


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
def test_committed_data_matches_a_fresh_extract(bundle, assert_arrays_close, assert_tree_close):
    npz, js = D.data_paths("realised")
    if not (os.path.isfile(npz) and os.path.isfile(js)):
        pytest.skip("data/realised.* not written yet (run python -m paper_figures.extract.realised)")
    arrays, meta = bundle
    got_arrays, got_meta = D.load_data("realised")
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close(got_arrays, arrays)                # float arrays rtol 1e-14 / atol 1e-15, others exact
    assert_tree_close(got_meta, json.loads(D._json_text(meta)))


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
    if fmt == "date":                                     # caption text: an ISO date string -> "7 Aug 2001"
        d = datetime.date.fromisoformat(value)
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    return fmt.format(value)


def _metas(bundle, aligned_bundle):
    """The data files the registry reads, keyed like the entries' `key` (default: realised)."""
    return {"realised": bundle[1], "realised_aligned": aligned_bundle[1]}


def _entry_value(e, metas):
    return _resolve(metas[e.get("key", "realised")], e["path"])


def test_registry_entries_are_well_formed_and_resolve(bundle, aligned_bundle):
    metas = _metas(bundle, aligned_bundle)
    macros = [e["macro"] for e in N.ENTRIES]
    assert len(macros) == len(set(macros)) > 80
    for e in N.ENTRIES:
        assert {"macro", "path", "fmt", "desc"} <= set(e) <= {"macro", "path", "fmt", "desc", "key", "kind"}
        assert e["desc"] and e["desc"].isascii() and e.get("key", "realised") in metas
        assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e["macro"]
        value = _entry_value(e, metas)
        assert not isinstance(value, (list, dict, bool)), e["path"]
        assert _format(value, e["fmt"]), e["macro"]
        if e.get("kind") == "text":
            assert e["fmt"] == "date"


def test_registry_keeps_the_151_entries_that_read_realised_json_and_adds_20_for_the_aligned_data():
    own = [e for e in N.ENTRIES if "key" not in e]
    aligned = [e for e in N.ENTRIES if e.get("key") == "realised_aligned"]
    # 20 = the 18 macros of the aligned window and Figure S1 + the two standard-estimator macros, PFRealisedMainLagOneAcf
    # and PFRealisedMainNEffAcf (the Box-Jenkins lag-1 autocorrelation and the effective sample size built on it)
    assert (len(own), len(aligned), len(N.ENTRIES)) == (151, 20, 171)
    assert {"PFRealisedMainLagOneAcf", "PFRealisedMainNEffAcf"} <= {e["macro"] for e in aligned}
    assert N.ENTRIES[:151] == own                                     # the older entries are untouched, in front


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


def test_registry_has_the_main_and_extended_figure_macros_with_the_agreed_paths(bundle, aligned_bundle):
    by = {e["macro"]: e for e in N.ENTRIES}
    scalar = {
        # main Figure 5: closes up to the longest expiry (4.0% = Model, 4.5% = Orig)
        "PFRealisedMainN": ("aligned.n", "{:d}"), "PFRealisedMainExpiryDays": ("aligned.expiry_days_365_25", "{:d}"),
        "PFRealisedMainQskewModel": ("aligned.model_rate.qskew", "{:.2f}"),
        "PFRealisedMainQskewOrig": ("aligned.original_rate.qskew", "{:.2f}"),
        "PFRealisedMainQuartileModel": ("aligned.model_rate.bowley_quartile", "{:.2f}"),
        "PFRealisedMainQuartileOrig": ("aligned.original_rate.bowley_quartile", "{:.2f}"),
        "PFRealisedMainLagOne": ("aligned.model_rate.lag1_autocorr", "{:.2f}"),
        "PFRealisedMainNEff": ("aligned.model_rate.n_eff_ar1", "{:.1f}"),
        "PFRealisedMainFallPct": ("aligned.fall_peak_to_trough_pct", "{:.0f}"),
        "PFRealisedMainEndFallPct": ("aligned.fall_start_to_end_pct", "{:.0f}"),
        "PFRealisedMainZlowN": ("aligned.model_rate.n_zlow", "{:d}"),
        # Figure S1: the full 316-close window
        "PFRealisedExtQskewOrig": ("full.original_rate.qskew", "{:.2f}"),
        "PFRealisedExtQskewModel": ("full.model_rate.qskew", "{:.2f}"),
        "PFRealisedExtQuartileOrig": ("full.original_rate.bowley_quartile", "{:.2f}"),
        "PFRealisedExtLagOne": ("full.original_rate.lag1_autocorr", "{:.2f}"),
        "PFRealisedExtMonthsPast": ("full.months_past_expiry", "{:.1f}"),
    }
    for macro, (path, fmt) in scalar.items():
        assert by[macro]["key"] == "realised_aligned" and (by[macro]["path"], by[macro]["fmt"]) == (path, fmt), macro
        assert "kind" not in by[macro]
    for macro, path in (("PFRealisedMainStart", "aligned.start"), ("PFRealisedMainExpiry", "aligned.expiry_date")):
        assert by[macro]["key"] == "realised_aligned" and by[macro]["path"] == path
        assert (by[macro]["fmt"], by[macro]["kind"]) == ("date", "text")        # caption text, like PFXRealisedStart
    assert len(scalar) + 2 == 18
    # integer macros are integers, dates are ISO strings
    metas = _metas(bundle, aligned_bundle)
    for macro in ("PFRealisedMainN", "PFRealisedMainExpiryDays", "PFRealisedMainZlowN"):
        assert isinstance(_entry_value(by[macro], metas), int), macro
    for macro in ("PFRealisedMainStart", "PFRealisedMainExpiry"):
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", _entry_value(by[macro], metas)), macro
    # the implied-density ranges are NOT repeated: the older macros give them (two decimals, window-independent)
    for macro, path in (("PFRealisedQskewImpliedLo", "derived.qskew_clipped_lo"), ("PFRealisedQskewImpliedHi", "derived.qskew_clipped_hi"),
                        ("PFRealisedQuartileBowleyImpliedLo", "derived.bowley_quartile_clipped_lo"),
                        ("PFRealisedQuartileBowleyImpliedHi", "derived.bowley_quartile_clipped_hi")):
        assert (by[macro]["path"], by[macro]["fmt"]) == (path, "{:.2f}") and "key" not in by[macro]


def test_make_numbers_resolves_the_aligned_entries_against_realised_aligned_json():
    macros = {m["macro"]: m for m in MN.make()}
    _, js = D.data_paths("realised_aligned")
    with open(js, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    n_aligned = 0
    for e in N.ENTRIES:
        if e.get("key") == "realised_aligned":
            m = macros[e["macro"]]
            assert m["source"] == "realised_aligned" and m["path"] == e["path"] and m["value"] == _resolve(meta, e["path"])
            assert m["kind"] == e.get("kind", "math")
            n_aligned += 1
    assert n_aligned == 20     # 18 + the two standard-estimator macros (PFRealisedMainLagOneAcf, PFRealisedMainNEffAcf)
    shown = {k: macros[k]["plain"] for k in ("PFRealisedMainN", "PFRealisedMainStart", "PFRealisedMainExpiry",
                                              "PFRealisedMainQskewModel", "PFRealisedMainQskewOrig")}
    assert shown == {"PFRealisedMainN": "221", "PFRealisedMainStart": "7 Aug 2001", "PFRealisedMainExpiry": "21 Jun 2002",
                     "PFRealisedMainQskewModel": "−0.29", "PFRealisedMainQskewOrig": "−0.27"}
    # nothing that was there before changed: the older realised macros still resolve against realised.json
    assert macros["PFRealisedAlignedQskew"]["source"] == "realised" and macros["PFRealisedAlignedQskew"]["plain"] == "−0.27"
    assert macros["PFRealisedN"]["plain"] == "316" and macros["PFRealisedQskew"]["plain"] == "−0.55"


def test_registry_headline_values(bundle, aligned_bundle):
    metas = _metas(bundle, aligned_bundle)
    got = {e["macro"]: _format(_entry_value(e, metas), e["fmt"]) for e in N.ENTRIES}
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
        # R3: MAIN Figure 5 (aligned window; Model = 4.0%, Orig = 4.5%) and Figure S1 (the full 316-close window)
        "PFRealisedMainN": "221", "PFRealisedMainStart": "7 Aug 2001", "PFRealisedMainExpiry": "21 Jun 2002",
        "PFRealisedMainExpiryDays": "318", "PFRealisedMainQskewModel": "-0.29", "PFRealisedMainQskewOrig": "-0.27",
        "PFRealisedMainQuartileModel": "-0.02", "PFRealisedMainQuartileOrig": "-0.02", "PFRealisedMainLagOne": "0.97",
        "PFRealisedMainNEff": "3.6", "PFRealisedMainFallPct": "34", "PFRealisedMainEndFallPct": "26",
        "PFRealisedMainZlowN": "36", "PFRealisedExtQskewOrig": "-0.55", "PFRealisedExtQskewModel": "-0.56",
        "PFRealisedExtQuartileOrig": "-0.48", "PFRealisedExtLagOne": "0.99", "PFRealisedExtMonthsPast": "4.4",
    }
    for macro, text in want.items():
        assert got[macro] == text, macro
    # the registry also works against the file that is actually on disk
    for data_key in ("realised", "realised_aligned"):
        npz, js = D.data_paths(data_key)
        if os.path.isfile(js):
            with open(js, "r", encoding="utf-8") as fh:
                on_disk = json.load(fh)
            for e in N.ENTRIES:
                if e.get("key", "realised") == data_key:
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


def test_saved_files_have_the_manifest_size_and_are_deterministic(main_bundle, tmp_path):
    first = R.render(*main_bundle, out_root=tmp_path / "a")
    second = R.render(*main_bundle, out_root=tmp_path / "b")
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


# ------------------------------------------------------- R3: MAIN Figure 5 (aligned) and Figure S1 (full window) ----
def test_main_figure_draws_the_aligned_kde_over_the_unchanged_implied_curves(main_figure, main_bundle,
                                                                             aligned_bundle, bundle):
    fig, ax, info = main_figure
    arrays_main, _ = main_bundle
    al_arrays, al_meta = aligned_bundle
    full_arrays, full_meta = bundle
    y = info["line_realised"].get_ydata()
    assert np.array_equal(np.isnan(y), al_arrays["kde"] < R.KDE_DRAW_MIN)
    assert np.array_equal(y[~np.isnan(y)], al_arrays["kde"][al_arrays["kde"] >= R.KDE_DRAW_MIN])
    assert np.nanmax(y) == pytest.approx(al_meta["aligned"]["kde"]["peak"], rel=1e-12)
    assert abs(np.nanmax(y) - full_meta["realised"]["kde"]["peak"]) > 0.05          # not the full-window curve
    # everything else in the drawn arrays is data/realised.npz as it is
    assert set(arrays_main) == set(full_arrays)
    for name in set(full_arrays) - {"kde"}:
        assert np.array_equal(arrays_main[name], full_arrays[name]), name
    assert np.array_equal(arrays_main["kde"], al_arrays["kde"])
    # layout: no title, no text on the canvas, the same one-column legend, nothing covered
    assert ax.get_title() == "" and len(fig.texts) == 0 and len(ax.texts) == 0
    labels = [t.get_text() for t in info["legend"].get_texts()]
    assert labels == ["Realised DAX", *[S.tau_label(t) for t in TAUS], S.LABELS["gauss"]]
    assert info["clearance_pt"] >= R.MIN_CLEARANCE_PT and R.texts_too_close_to_edge(fig, ax, info["legend"]) == []
    assert fig.get_size_inches() == pytest.approx((3.4, 2.6)) and len(fig.axes) == 1
    assert ax.get_xlabel() == "Standardised level $z$" and ax.get_ylabel() == "Density"


def test_main_and_extended_figures_differ_only_in_the_realised_curve(main_figure, figure):
    _, ax_m, info_m = main_figure
    _, ax_s, info_s = figure                              # realised.* as it is: the drawing of Figure S1
    others_m = [ln for ln in ax_m.lines if ln is not info_m["line_realised"]]
    others_s = [ln for ln in ax_s.lines if ln is not info_s["line_realised"]]
    assert len(others_m) == len(others_s) > 5
    for a, b in zip(others_m, others_s):
        assert np.array_equal(a.get_xydata(), b.get_xydata(), equal_nan=True)
        assert (a.get_linestyle(), a.get_linewidth(), a.get_label()) == (b.get_linestyle(), b.get_linewidth(), b.get_label())
    assert not np.array_equal(info_m["line_realised"].get_ydata(), info_s["line_realised"].get_ydata(), equal_nan=True)
    assert [t.get_text() for t in info_m["legend"].get_texts()] == [t.get_text() for t in info_s["legend"].get_texts()]
    assert info_m["line_realised"].get_label() == info_s["line_realised"].get_label() == "Realised DAX"


def test_main_arrays_rejects_a_kde_on_another_grid(bundle, aligned_bundle):
    bad = dict(aligned_bundle[0])
    bad["kde_z"] = bad["kde_z"] + 1e-6
    with pytest.raises(ValueError, match="grid"):
        R.main_arrays(bundle[0], bad)


def test_load_main_reads_realised_and_the_aligned_kde_from_data(main_bundle, assert_arrays_close, assert_tree_close):
    if not os.path.isfile(D.data_paths("realised_aligned")[0]):
        pytest.skip("data/realised_aligned.npz not written yet (run python -m paper_figures.extract.realised)")
    arrays, meta = R.load_main()
    want, want_meta = main_bundle
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close(arrays, want)
    assert_tree_close(meta, json.loads(D._json_text(want_meta)))


def test_figure_s1_input_is_realised_npz_exactly_and_that_file_is_unchanged(bundle, tmp_path, assert_arrays_close):
    npz, _ = D.data_paths("realised")
    assert D.sha256(npz) == REALISED_NPZ_SHA256                    # the committed 316-close arrays, byte for byte
    arrays, meta = D.load_data("realised")
    fresh, _ = bundle
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    assert_arrays_close(arrays, fresh)                     # the sha256 above is the exact check of the stored bytes
    assert arrays["realised_closes"].size == arrays["z_his"].size == 316 and meta["realised"]["n"] == 316
    assert meta["realised"]["discount_rate"] == 0.045                # discounted at 4.5%, as committed
    # Figure S1 draws exactly that file: the default render and a render of the stored arrays are byte-identical
    stem = M.figure("realised_extended")["out_stem"]
    default = R.render_extended(out_root=tmp_path / "default")
    explicit = R.render_extended(arrays, meta, out_root=tmp_path / "explicit")
    assert [os.path.basename(p) for p in default] == [stem + ".pdf", stem + ".png"]
    for a, b in zip(default, explicit):
        assert D.sha256(a) == D.sha256(b)
    fig, ax, info = R.build_figure(arrays, meta)                   # ... and its black line is the stored KDE
    try:
        y = info["line_realised"].get_ydata()
        assert np.array_equal(np.isnan(y), arrays["kde"] < R.KDE_DRAW_MIN)
        assert np.array_equal(y[~np.isnan(y)], arrays["kde"][arrays["kde"] >= R.KDE_DRAW_MIN])
    finally:
        plt.close(fig)


def test_figure_s1_files_have_the_manifest_size_and_are_deterministic(bundle, main_bundle, tmp_path):
    stem = "F5S_realised_extended_window"
    first = R.render_extended(*bundle, out_root=tmp_path / "a")
    second = R.render_extended(*bundle, out_root=tmp_path / "b")
    assert [os.path.basename(p) for p in first] == [stem + ".pdf", stem + ".png"]
    assert Image.open(first[1]).size == (round(3.4 * 600), round(2.6 * 600))
    assert S._pdf_page_size_in(first[0]) == pytest.approx((3.4, 2.6), abs=0.01)
    for a, b in zip(first, second):
        assert D.sha256(a) == D.sha256(b)
    main = R.render(*main_bundle, out_root=tmp_path / "m")
    assert D.sha256(main[1]) != D.sha256(first[1]) and D.sha256(main[0]) != D.sha256(first[0])   # a different figure


def test_delivered_figure_s1_files_exist_with_the_right_size():
    stem = "F5S_realised_extended_window"
    pdf, png = os.path.join(M.OUT_PDF, stem + ".pdf"), os.path.join(M.OUT_PNG, stem + ".png")
    if not (os.path.isfile(pdf) and os.path.isfile(png)):
        pytest.skip("out/pdf/F5S_realised_extended_window.pdf not written yet (run python -m paper_figures.render.realised)")
    assert Image.open(png).size == (2040, 1560)
    assert S._pdf_page_size_in(pdf) == pytest.approx((3.4, 2.6), abs=0.01)


def test_delivered_figures_are_a_fresh_render_of_the_stored_data(tmp_path):
    names = ("F5_realised", "F5S_realised_extended_window")
    if not all(os.path.isfile(os.path.join(d, n + e)) for n in names for d, e in ((M.OUT_PDF, ".pdf"), (M.OUT_PNG, ".png"))):
        pytest.skip("figures not rendered yet (run python -m paper_figures.render.realised)")
    fresh = {"F5_realised": R.render(out_root=tmp_path), "F5S_realised_extended_window": R.render_extended(out_root=tmp_path)}
    for stem, (pdf, png) in fresh.items():
        assert D.sha256(pdf) == D.sha256(os.path.join(M.OUT_PDF, stem + ".pdf")), stem
        assert D.sha256(png) == D.sha256(os.path.join(M.OUT_PNG, stem + ".png")), stem


# ---------------------------------- R3: the inputs sit inside the package; S1 is listed apart from the sequence ----
def _provenance():
    with open(P.PROVENANCE_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_every_extract_input_lives_inside_the_package_and_is_the_w3_snapshot_copy(meta):
    rec = {f["name"]: f for f in _provenance()["realised_W3"]["files"]}
    want = {"w3_data_npz": "pubfig_realised_data.npz", "w3_stats_json": "pubfig_realised_stats.json",
            "w3_compute_py": "pubfig_realised_compute.py", "w3_render_py": "pubfig_realised_render.py",
            "w3_notes_md": "PUBFIG_REALISED.md"}
    for key, name in want.items():
        path = meta["sources"][key]["path"]
        assert path == rec[name]["copy_rel"] and "/provenance/snapshots/realised_W3/" in path
        assert meta["sources"][key]["sha256"] == rec[name]["sha256"]       # unchanged by the move
        assert os.path.abspath(X.SOURCE_FILES[key]) == os.path.join(M.W0, *path.split("/"))
    for name, p in X.SOURCE_FILES.items():                                 # nothing outside paper_figures/
        assert os.path.commonpath([os.path.abspath(p), M.PF]) == M.PF, name
    assert os.path.commonpath([M.FT_W3, M.PF]) == M.PF and os.path.commonpath([M.W0_CACHES, M.PF]) == M.PF


def test_realised_w3_snapshot_is_byte_identical_to_the_recorded_git_blobs():
    rec = _provenance()["realised_W3"]
    names = ["pubfig_realised_data.npz", "pubfig_realised_stats.json", "pubfig_realised_compute.py",
             "pubfig_realised_render.py", "PUBFIG_REALISED.md"]
    assert [f["name"] for f in rec["files"]] == names and rec["source_status_short"] == ""
    for f in rec["files"]:
        path = os.path.join(M.PF, f["copy"])
        with open(path, "rb") as fh:
            data = fh.read()
        assert len(data) == f["size"] > 0 and hashlib.sha256(data).hexdigest() == f["sha256"]
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()    # the git blob id, recomputed here
        assert blob == f["head_blob"] == f["copy_blob"] and f["blob_equal"] is True
        assert f["copy_rel"] == f"Synthetic_Data_Tensorflow_Advanced/paper_figures/{f['copy']}"
        assert not os.path.isabs(f["source_rel"]) and f["source_rel"].endswith("/forward_test/" + f["name"])
        assert os.path.join(M.FT_W3, f["name"]) == os.path.join(M.PF, f["copy"])
    assert rec["historical_source_paths"] == {f["source_rel"]: f["copy_rel"] for f in rec["files"]}
    assert len(rec["source_head"]) == 40 and rec["source_branch"]


def test_w0_caches_have_archive_copies_with_the_recorded_hashes():
    caches = _provenance()["w0_caches"]
    assert [os.path.basename(c["path"]) for c in caches] == ["fig1_data.npz", "fig2_data.npz", "fig3_data.npz"]
    for c in caches:
        name = os.path.basename(c["path"])
        assert c["path"].endswith("/pub3/" + name)                         # the original path is kept
        assert c["archive_path"] == f"Synthetic_Data_Tensorflow_Advanced/paper_figures/provenance/w0_caches/{name}"
        path = os.path.join(M.W0, *c["archive_path"].split("/"))
        assert os.path.normpath(path) == os.path.normpath(os.path.join(M.W0_CACHES, name))
        assert os.path.getsize(path) == c["size"] and D.sha256(path) == c["sha256"]


def test_regenerated_data_json_changed_only_in_the_recorded_path_strings():
    rec = _provenance()["data_json_path_changes"]["files"]
    assert set(rec) == {"realised", "dax_rawfd", "extraction_check"}
    for key, r in rec.items():
        npz, js = D.data_paths(key)
        assert D.sha256(npz) == r["npz_sha256_unchanged"], key              # the arrays did not change
        with open(js, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        assert r["path_strings"] and all(dotted.endswith(".path") for dotted in r["path_strings"])
        for dotted, change in r["path_strings"].items():
            assert _resolve(meta, dotted) == change["new"] != change["old"], (key, dotted)
    assert rec["realised"]["npz_sha256_unchanged"] == REALISED_NPZ_SHA256
    assert len(rec["realised"]["path_strings"]) == 5 and len(rec["dax_rawfd"]["path_strings"]) == 1
    assert len(rec["extraction_check"]["path_strings"]) == 2


def test_figure_s1_is_listed_apart_from_the_numbered_sequence():
    assert [f["number"] for f in M.FIGURES] == ["1", "2", "3", "4", "5", "6", "A1", "A2"] and len(M.FIGURES) == 8   # figure 6: Figure 6 is the sixth main figure (was 7 figures)
    (s1,) = M.SUPPLEMENTARY
    assert (s1["key"], s1["number"], s1["placement"], s1["out_stem"]) == (
        "realised_extended", "S1", "supplementary", "F5S_realised_extended_window")
    assert set(s1) == {"key", "number", "placement", "out_stem", "width", "height_in", "short_title"}
    assert s1["short_title"].isascii() and (s1["width"], s1["height_in"]) == ("single", 2.6)
    assert s1["key"] not in {f["key"] for f in M.FIGURES} and s1["out_stem"] not in {f["out_stem"] for f in M.FIGURES}
    assert M.size("realised_extended") == M.size("realised") == (3.4, 2.6) and M.figure("realised_extended")["number"] == "S1"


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
