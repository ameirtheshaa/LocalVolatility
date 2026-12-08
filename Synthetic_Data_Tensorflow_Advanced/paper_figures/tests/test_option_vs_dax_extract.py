"""Main Figure 6 (key option_vs_dax), stage 1: data/option_vs_dax.* against an independent recomputation, and its macros."""  # figure 6: module docstring
# figure 6: every quantity is recomputed from data/realised.npz with this file's own code (sorted-sample quantiles, cumulative sums of
# figure 6: trapezoid areas, a hand-written inversion of the distribution function) and compared with what the extract stored on disk;
# figure 6: the extract module itself is deliberately NOT imported.
import datetime  # figure 6: ISO dates of the realised window
import hashlib  # figure 6: sha256 of the input file, independent of data_io
import json  # figure 6: the stored JSON metadata
import os  # figure 6: file paths
import re  # figure 6: the bound-word scan of the registry descriptions

import numpy as np  # figure 6: array arithmetic
import pytest  # figure 6: fixtures, marks, skips

from paper_figures import make_numbers as MN  # figure 6: the real macro machinery (registry_keys, build_macros, load_numbers)
from paper_figures import manifest as M  # figure 6: data paths and the quoted strike range
from paper_figures.pfnumbers import option_vs_dax as N  # figure 6: the macro registry under test

pytestmark = pytest.mark.archive  # figure 6: reads only files inside paper_figures/ (data/, pfnumbers/, out/)

KEY = "option_vs_dax"  # figure 6: data key of Main Figure 6
RATE, TAU = 0.04, 0.871  # figure 6: model rate and longest maturity, as decided by the user
TRADING_DAYS = 252.0  # figure 6: trading-day index over 252, the package's convention
N_CLOSES = 316  # figure 6: closes of the realised window
FIRST, LAST = "2001-08-07", "2002-11-01"  # figure 6: first and last close
WINDOW = (2000.0, 8500.0)  # figure 6: plot window, discounted index points
QUOTED = (3600.0, 9000.0)  # figure 6: quoted strikes at tau = 0.871 (manifest.QUOTED_RANGE)
P_TAIL = (0.05, 0.50, 0.95)  # figure 6: probabilities of the quantile skewness
NPZ = os.path.join(M.DATA_DIR, KEY + ".npz")  # figure 6: the stored arrays
JS = os.path.join(M.DATA_DIR, KEY + ".json")  # figure 6: the stored metadata
SRC = os.path.join(M.DATA_DIR, "realised.npz")  # figure 6: the only input of the extract
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")  # figure 6: month names of caption dates
MACROS = ("PFOptN", "PFOptFirstDate", "PFOptLastDate", "PFOptRate", "PFOptTau",  # figure 6: the 15 macros asked for, in the asked order
          "PFOptRealMedian", "PFOptImplMedian", "PFOptSkewReal", "PFOptSkewImpl",  # figure 6: medians and skewness
          "PFOptBelowQuotesReal", "PFOptMassBelowQuotes", "PFOptMassAboveQuotes",  # figure 6: shares and masses beyond the quotes
          "PFOptClipMass", "PFOptQuotedLo", "PFOptQuotedHi")  # figure 6: clipped mass and the discounted quoted range


# figure 6: this file's own numerics --------------------
def _trapz(y, x):  # figure 6: trapezoid rule written out (not np.trapezoid / scipy)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))  # figure 6: sum of trapezoid areas


def _cdf(x, w):  # figure 6: distribution function of the density w on the grid x
    c = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(x))])  # figure 6: cumulative trapezoid areas, starting at 0
    return c / c[-1]  # figure 6: normalised to end at 1


def _invert(x, c, p):  # figure 6: position where the distribution function c reaches p, linear between the nodes
    j = int(np.searchsorted(c, p, side="right")) - 1  # figure 6: last node with c <= p
    return float(x[j] + (p - c[j]) * (x[j + 1] - x[j]) / (c[j + 1] - c[j]))  # figure 6: linear interpolation inside that cell


def _sample_quantile(sorted_values, p):  # figure 6: the "linear" (type 7) sample quantile written out
    h = p * (sorted_values.size - 1)  # figure 6: fractional rank
    j = int(np.floor(h))  # figure 6: lower rank
    return float(sorted_values[j] + (h - j) * (sorted_values[j + 1] - sorted_values[j]))  # figure 6: interpolate between neighbours


def _skew(q05, q50, q95):  # figure 6: the 5/50/95% quantile skewness
    return (q95 + q05 - 2.0 * q50) / (q95 - q05)  # figure 6: (q95 + q05 - 2 q50)/(q95 - q05)


def _close(got, want, what=""):  # figure 6: comparison of every value that is recomputed here with other code
    # figure 6: tolerance rtol=1e-14, atol=1e-15: a few tens of ulp of float64 (eps = 2.2e-16).  The values are recomputed with other code
    # figure 6: (np.sum vs np.trapezoid, np.cumsum vs cumulative_trapezoid, a hand-written inversion vs np.interp / np.quantile), so only
    # figure 6: round-off may differ; a different method or a different convention would differ by far more.
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15, err_msg=what)  # figure 6: elementwise for arrays


def _date(iso):  # figure 6: caption text of an ISO date, "7 Aug 2001"
    d = datetime.date.fromisoformat(iso)  # figure 6: parse
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"  # figure 6: day, month name, year


def _sci1(x):  # figure 6: TeX body of a number with two significant figures, a.b\times10^{e}
    mantissa, exponent = f"{x:.1e}".split("e")  # figure 6: one decimal in the mantissa
    return f"{mantissa}\\times10^{{{int(exponent)}}}"  # figure 6: exponent without sign padding


def _shown(tex):  # figure 6: the number a TeX body displays
    mantissa, _, exponent = tex.partition("\\times10^")  # figure 6: split a.b and {e}
    return float(mantissa) * 10.0 ** (int(exponent.strip("{}")) if exponent else 0)  # figure 6: mantissa times power of ten


def _half_unit(tex):  # figure 6: half a unit of the last displayed digit
    mantissa, _, exponent = tex.partition("\\times10^")  # figure 6: split a.b and {e}
    places = len(mantissa.split(".")[1]) if "." in mantissa else 0  # figure 6: decimals of the mantissa
    return 0.5 * 10.0 ** ((int(exponent.strip("{}")) if exponent else 0) - places)  # figure 6: 0.5 * 10^(exponent - decimals)


# figure 6: fixtures --------------------
@pytest.fixture(scope="module")  # figure 6: read the input once
def src():  # figure 6: the arrays of data/realised.npz that the method uses
    with np.load(SRC, allow_pickle=False) as z:  # figure 6: pickle-free read
        return {k: np.array(z[k]) for k in ("realised_closes", "realised_dates", "K", "taus", "raw_f")}  # figure 6: closes, dates, strikes, maturities, densities


@pytest.fixture(scope="module")  # figure 6: read the stored files once
def stored():  # figure 6: (arrays, meta) written by the extract
    assert os.path.isfile(NPZ) and os.path.isfile(JS), "data/option_vs_dax.* missing: run python -m paper_figures.extract.option_vs_dax"  # figure 6: fail loudly
    with np.load(NPZ, allow_pickle=False) as z:  # figure 6: pickle-free read
        arrays = {k: np.array(z[k]) for k in z.files}  # figure 6: every stored array
    with open(JS, "r", encoding="utf-8") as fh:  # figure 6: the metadata
        return arrays, json.load(fh)  # figure 6: (arrays, meta)


@pytest.fixture(scope="module")  # figure 6: computed once
def rec(src):  # figure 6: every number of the figure, recomputed from the input with this file's own code
    closes, K = src["realised_closes"], src["K"]  # figure 6: closes and strike grid
    row = [i for i, t in enumerate(src["taus"]) if abs(t - TAU) < 1e-9]  # figure 6: the row of tau = 0.871 by a plain comparison
    assert len(row) == 1  # figure 6: exactly one such row
    raw = src["raw_f"][row[0]]  # figure 6: the unclipped density of that maturity
    out = {"K": K, "raw": raw}  # figure 6: results collected here
    out["y_real"] = closes * np.exp(-RATE * np.arange(closes.size) / TRADING_DAYS)  # figure 6: y_i = S_i exp(-r i/252)
    f = np.maximum(raw, 0.0)  # figure 6: clip the negative part
    f = f / _trapz(f, K)  # figure 6: renormalise to integral 1 on K
    out["f"] = f  # figure 6: the clipped, renormalised density in strike units
    out["y_grid"] = K * np.exp(-RATE * TAU)  # figure 6: discounted strikes
    out["g"] = f * np.exp(RATE * TAU)  # figure 6: density in discounted units
    c = _cdf(out["y_grid"], out["g"])  # figure 6: its distribution function
    out["cdf"] = c  # figure 6: kept for the np.interp cross-check
    q_impl = [_invert(out["y_grid"], c, p) for p in P_TAIL]  # figure 6: implied 5/50/95% quantiles
    ys = np.sort(out["y_real"])  # figure 6: sorted realised sample
    q_real = [_sample_quantile(ys, p) for p in P_TAIL]  # figure 6: realised 5/50/95% quantiles
    out["q_real"], out["q_impl"] = q_real, q_impl  # figure 6: the two triples
    out["qskew_real"], out["qskew_impl"] = _skew(*q_real), _skew(*q_impl)  # figure 6: quantile skewness of each
    out["quoted_lo"], out["quoted_hi"] = (k * np.exp(-RATE * TAU) for k in M.QUOTED_RANGE[TAU])  # figure 6: discounted quoted range
    below, above, inside = K <= QUOTED[0], K >= QUOTED[1], (K >= QUOTED[0]) & (K <= QUOTED[1])  # figure 6: grid nodes below / above / inside (both ends are nodes)
    out["mass_below"] = _trapz(out["g"][below], out["y_grid"][below])  # figure 6: implied mass below the lowest quote
    out["mass_above"] = _trapz(out["g"][above], out["y_grid"][above])  # figure 6: implied mass above the highest quote
    out["mass_inside"] = _trapz(out["g"][inside], out["y_grid"][inside])  # figure 6: implied mass inside the quoted range
    out["n_below"] = int(np.sum(out["y_real"] < out["quoted_lo"]))  # figure 6: realised closes below the lowest quote
    out["clip_mass"] = -_trapz(np.minimum(raw, 0.0), K)  # figure 6: absolute clipped mass of the raw density
    return out  # figure 6: the recomputed numbers


def _printed(rec):  # figure 6: macro -> (derived key, value recomputed here, TeX body printed), formatted by this file's own rules
    share, below, above = 100.0 * rec["n_below"] / N_CLOSES, 100.0 * rec["mass_below"], 100.0 * rec["mass_above"]  # figure 6: the three percent values
    return {  # figure 6: one row per macro
        "PFOptN": ("n", N_CLOSES, f"{N_CLOSES:d}"),  # figure 6: 316
        "PFOptFirstDate": ("first_date", FIRST, _date(FIRST)),  # figure 6: 7 Aug 2001
        "PFOptLastDate": ("last_date", LAST, _date(LAST)),  # figure 6: 1 Nov 2002
        "PFOptRate": ("rate_pct", 100.0 * RATE, f"{100.0 * RATE:.1f}"),  # figure 6: 4.0 (percent)
        "PFOptTau": ("tau", TAU, f"{TAU:.3f}"),  # figure 6: 0.871
        "PFOptRealMedian": ("median_real", rec["q_real"][1], f"{rec['q_real'][1]:.0f}"),  # figure 6: nearest integer
        "PFOptImplMedian": ("median_impl", rec["q_impl"][1], f"{rec['q_impl'][1]:.0f}"),  # figure 6: nearest integer
        "PFOptSkewReal": ("qskew_real", rec["qskew_real"], f"{rec['qskew_real']:.2f}"),  # figure 6: two decimals
        "PFOptSkewImpl": ("qskew_impl", rec["qskew_impl"], f"{rec['qskew_impl']:.2f}"),  # figure 6: two decimals
        "PFOptBelowQuotesReal": ("share_real_below_quotes_pct", share, f"{share:.0f}"),  # figure 6: percent, integer
        "PFOptMassBelowQuotes": ("mass_below_quotes_pct", below, f"{below:.0f}"),  # figure 6: percent, integer
        "PFOptMassAboveQuotes": ("mass_above_quotes_pct", above, f"{above:.1f}"),  # figure 6: percent, one decimal
        "PFOptClipMass": ("clip_mass", rec["clip_mass"], _sci1(rec["clip_mass"])),  # figure 6: two significant figures
        "PFOptQuotedLo": ("quoted_lo", rec["quoted_lo"], f"{rec['quoted_lo']:.0f}"),  # figure 6: index points, nearest integer
        "PFOptQuotedHi": ("quoted_hi", rec["quoted_hi"], f"{rec['quoted_hi']:.0f}"),  # figure 6: index points, nearest integer
    }  # figure 6: end of the table


# figure 6: the stored data --------------------
def test_stored_arrays_have_the_agreed_names_shapes_and_types(stored):  # figure 6: the exact npz keys
    arr = stored[0]  # figure 6: stored arrays
    assert set(arr) == {"y_real", "y_grid", "g_dens", "real_dates", "x_lo", "x_hi", "tau", "rate"}  # figure 6: exactly these eight keys
    assert arr["y_real"].shape == (N_CLOSES,) and arr["real_dates"].shape == (N_CLOSES,)  # figure 6: 316 closes and dates
    assert arr["y_grid"].shape == (5961,) and arr["g_dens"].shape == (5961,)  # figure 6: the 5961-point strike grid
    assert all(arr[k].dtype == np.float64 for k in ("y_real", "y_grid", "g_dens"))  # figure 6: float64 arrays
    assert arr["real_dates"].dtype.kind == "U"  # figure 6: dates are strings
    assert all(arr[k].shape == () and arr[k].dtype == np.float64 for k in ("x_lo", "x_hi", "tau", "rate"))  # figure 6: scalars
    assert np.all(np.isfinite(arr["y_real"])) and np.all(np.isfinite(arr["g_dens"])) and np.all(np.isfinite(arr["y_grid"]))  # figure 6: no NaN, no inf


def test_n_is_316_and_the_first_and_last_dates(stored, src):  # figure 6: n and the dates
    arr, d = stored[0], stored[1]["derived"]  # figure 6: arrays and derived block
    assert arr["y_real"].size == arr["real_dates"].size == d["n"] == N_CLOSES == src["realised_closes"].size  # figure 6: n = 316 everywhere
    assert (str(arr["real_dates"][0]), str(arr["real_dates"][-1])) == (FIRST, LAST)  # figure 6: first and last date in the npz
    assert (d["first_date"], d["last_date"]) == (FIRST, LAST)  # figure 6: first and last date in the json
    assert list(arr["real_dates"]) == list(src["realised_dates"])  # figure 6: the dates are the input's dates, unchanged
    days = [datetime.date.fromisoformat(s) for s in arr["real_dates"]]  # figure 6: parsed ISO dates
    assert all(b > a for a, b in zip(days, days[1:]))  # figure 6: strictly increasing


def test_discounted_realised_closes_are_recomputed(stored, rec, src):  # figure 6: y_i = S_i exp(-r i/252)
    y = stored[0]["y_real"]  # figure 6: stored discounted closes
    _close(y, rec["y_real"], "y_real")  # figure 6: against the recomputation
    assert y[0] == src["realised_closes"][0]  # figure 6: i = 0 is not discounted (exp(0) = 1 exactly)
    _close(y / src["realised_closes"], np.exp(-RATE * np.arange(N_CLOSES) / TRADING_DAYS), "discount factors")  # figure 6: factor exp(-r i/252) per close
    assert np.all(y[1:] < src["realised_closes"][1:])  # figure 6: discounting lowers every later close


def test_implied_density_is_recomputed_and_integrates_to_one(stored, rec):  # figure 6: clipped, renormalised, discounted density
    y, g = stored[0]["y_grid"], stored[0]["g_dens"]  # figure 6: stored grid and density
    _close(y, rec["y_grid"], "y_grid")  # figure 6: discounted strikes
    _close(g, rec["g"], "g_dens")  # figure 6: density in discounted units
    _close(y / rec["K"], np.exp(-RATE * TAU) * np.ones_like(y), "y_grid / K")  # figure 6: the grid is the strike grid times exp(-r tau)
    assert np.all(np.diff(y) > 0.0) and np.all(g >= 0.0)  # figure 6: increasing grid, no negative density
    assert np.all(g[rec["raw"] <= 0.0] == 0.0)  # figure 6: clipped where the raw density is not positive
    assert abs(_trapz(g, y) - 1.0) <= 1e-12  # figure 6: trapezoid integral of g_dens on the discounted grid is 1 to 1e-12
    assert abs(_trapz(rec["f"], rec["K"]) - 1.0) <= 1e-12  # figure 6: and f integrates to 1 on K
    assert abs(stored[1]["checks"]["integral_g_minus_one"]) <= 1e-12  # figure 6: the extract's own record of that integral


def test_medians_and_quantile_skewness_are_recomputed(stored, rec):  # figure 6: 5/50/95 quantiles and their skewness
    d = stored[1]["derived"]  # figure 6: derived block
    for key, want in (("q05_real", rec["q_real"][0]), ("median_real", rec["q_real"][1]), ("q95_real", rec["q_real"][2]),  # figure 6: realised quantiles
                      ("q05_impl", rec["q_impl"][0]), ("median_impl", rec["q_impl"][1]), ("q95_impl", rec["q_impl"][2]),  # figure 6: implied quantiles
                      ("qskew_real", rec["qskew_real"]), ("qskew_impl", rec["qskew_impl"])):  # figure 6: and the skewness of each
        _close(d[key], want, key)  # figure 6: stored against recomputed
    _close(rec["q_real"], np.quantile(rec["y_real"], P_TAIL, method="linear"), "np.quantile oracle")  # figure 6: the hand-written quantile equals numpy's "linear"
    _close(rec["q_real"][1], np.median(rec["y_real"]), "np.median oracle")  # figure 6: the median equals numpy's
    _close(rec["q_impl"], np.interp(P_TAIL, rec["cdf"], rec["y_grid"]), "np.interp oracle")  # figure 6: the hand-written inversion equals np.interp
    for tag in ("real", "impl"):  # figure 6: both curves
        q05, q50, q95 = d[f"q05_{tag}"], d[f"median_{tag}"], d[f"q95_{tag}"]  # figure 6: the stored quantiles
        _close(d[f"qskew_{tag}"], _skew(q05, q50, q95), f"skew from the stored {tag} quantiles")  # figure 6: the stored skewness follows from them


def test_quoted_range_masses_share_and_clipped_mass_are_recomputed(stored, rec, src):  # figure 6: the quoted range and what lies beyond it
    d = stored[1]["derived"]  # figure 6: derived block
    assert M.QUOTED_RANGE[TAU] == QUOTED  # figure 6: the manifest's quoted range at tau = 0.871 is 3600 .. 9000
    assert QUOTED[0] in src["K"] and QUOTED[1] in src["K"]  # figure 6: both ends are strike-grid nodes, so the mass split is exact
    assert (d["quoted_K_lo"], d["quoted_K_hi"]) == QUOTED  # figure 6: undiscounted ends stored
    _close(d["quoted_lo"], rec["quoted_lo"], "quoted_lo")  # figure 6: 3600 exp(-r tau)
    _close(d["quoted_hi"], rec["quoted_hi"], "quoted_hi")  # figure 6: 9000 exp(-r tau)
    _close(d["discount_factor_tau"], np.exp(-RATE * TAU), "discount factor")  # figure 6: exp(-r tau)
    for tag in ("below", "above", "inside"):  # figure 6: the three masses
        _close(d[f"mass_{tag}_quotes"], rec[f"mass_{tag}"], f"mass {tag}")  # figure 6: stored against recomputed
    _close(d["mass_below_quotes_pct"], 100.0 * rec["mass_below"], "mass below, percent")  # figure 6: percent key
    _close(d["mass_above_quotes_pct"], 100.0 * rec["mass_above"], "mass above, percent")  # figure 6: percent key
    assert abs(rec["mass_below"] + rec["mass_inside"] + rec["mass_above"] - 1.0) <= 1e-12  # figure 6: the three masses add up to 1
    assert d["n_real_below_quotes"] == rec["n_below"] and isinstance(d["n_real_below_quotes"], int)  # figure 6: count of realised closes below the lowest quote
    assert np.min(np.abs(rec["y_real"] - rec["quoted_lo"])) > 1e-6  # figure 6: no close sits on the threshold, the count is not a rounding accident
    _close(d["share_real_below_quotes"], rec["n_below"] / N_CLOSES, "share")  # figure 6: share as a fraction
    _close(d["share_real_below_quotes_pct"], 100.0 * rec["n_below"] / N_CLOSES, "share, percent")  # figure 6: and in percent
    _close(d["clip_mass"], rec["clip_mass"], "clip_mass")  # figure 6: absolute clipped mass
    assert 0.0 < d["clip_mass"] < 1e-3  # figure 6: positive and small
    _close(d["y_real_min"], rec["y_real"].min(), "y_real_min")  # figure 6: smallest discounted realised value
    _close(d["y_real_max"], rec["y_real"].max(), "y_real_max")  # figure 6: largest discounted realised value
    assert WINDOW[0] < d["y_real_min"] and d["y_real_max"] < WINDOW[1]  # figure 6: the realised path lies inside the plot window


def test_the_npz_and_the_json_agree(stored, rec):  # figure 6: the two files describe the same data
    arr, meta = stored  # figure 6: arrays and metadata
    d, w = meta["derived"], meta["window"]  # figure 6: derived block and window block
    assert (float(arr["x_lo"]), float(arr["x_hi"])) == (w["x_lo"], w["x_hi"]) == WINDOW  # figure 6: plot window, exactly
    assert float(arr["tau"]) == d["tau"] == TAU and float(arr["rate"]) == d["rate"] == RATE  # figure 6: maturity and rate, exactly
    assert d["rate_pct"] == 100.0 * RATE == 4.0  # figure 6: the percent value of the rate
    assert arr["y_real"].size == d["n"] == meta["grid"]["n_real"] and arr["y_grid"].size == meta["grid"]["n_K"]  # figure 6: sizes
    assert (str(arr["real_dates"][0]), str(arr["real_dates"][-1])) == (d["first_date"], d["last_date"])  # figure 6: dates
    assert float(arr["y_real"].min()) == d["y_real_min"] and float(arr["y_real"].max()) == d["y_real_max"]  # figure 6: min and max are selections, exact
    ys, yg, g = np.sort(arr["y_real"]), arr["y_grid"], arr["g_dens"]  # figure 6: stored arrays, sorted sample
    _close(_sample_quantile(ys, 0.5), d["median_real"], "median from the stored y_real")  # figure 6: realised median from the npz equals the json's
    _close(_invert(yg, _cdf(yg, g), 0.5), d["median_impl"], "median from the stored g_dens")  # figure 6: implied median from the npz equals the json's
    _close(_skew(*(_sample_quantile(ys, p) for p in P_TAIL)), d["qskew_real"], "skew from the stored y_real")  # figure 6: realised skewness
    _close(_skew(*(_invert(yg, _cdf(yg, g), p) for p in P_TAIL)), d["qskew_impl"], "skew from the stored g_dens")  # figure 6: implied skewness
    assert int(np.sum(arr["y_real"] < d["quoted_lo"])) == d["n_real_below_quotes"]  # figure 6: count of closes below the lowest quote, from the npz
    assert (np.trapezoid(g, yg) if hasattr(np, "trapezoid") else np.trapz(g, yg)) == pytest.approx(1.0, abs=1e-12)  # figure 6: numpy's trapezoid agrees with 1


def test_the_json_records_the_input_and_the_conventions(stored):  # figure 6: sources, conventions, window
    meta = stored[1]  # figure 6: metadata
    assert meta["key"] == KEY and {"sources", "conventions", "derived", "window"} <= set(meta)  # figure 6: the agreed blocks are there
    assert set(meta["sources"]) == {"realised_npz"}  # figure 6: one input file
    rec_src = meta["sources"]["realised_npz"]  # figure 6: its record
    assert rec_src["path"] == "Synthetic_Data_Tensorflow_Advanced/paper_figures/data/realised.npz"  # figure 6: worktree-relative path with forward slashes
    assert not os.path.isabs(rec_src["path"]) and "\\" not in rec_src["path"]  # figure 6: no machine-specific prefix
    assert re.fullmatch(r"[0-9a-f]{64}", rec_src["sha256"])  # figure 6: a sha256 hex digest
    h = hashlib.sha256()  # figure 6: hash the input file here, not through data_io
    with open(SRC, "rb") as fh:  # figure 6: the input
        h.update(fh.read())  # figure 6: whole file
    assert h.hexdigest() == rec_src["sha256"]  # figure 6: the recorded hash is the current hash of data/realised.npz
    assert os.path.isfile(os.path.join(M.W0, rec_src["path"]))  # figure 6: the recorded path resolves from the worktree root
    text = json.dumps(meta)  # figure 6: whole metadata as text
    assert M.W0 not in text and os.path.expanduser("~") not in text  # figure 6: no absolute path leaks into the data file
    c = meta["conventions"]  # figure 6: the convention text
    assert isinstance(c, str) and "exp(-r i/252)" in c and "exp(r tau)" in c  # figure 6: the discounting is stated
    assert "renormalised" in c and "trapezoid" in c  # figure 6: the renormalisation is stated
    assert meta["window"]["unit"] == "discounted index points" and meta["window"]["note"].strip()  # figure 6: the window is documented


def test_figure_5_data_gives_the_same_numbers_at_tau_0871(stored):  # figure 6: cross-check against the independent Figure 5 extraction
    with open(os.path.join(M.DATA_DIR, "realised.json"), "r", encoding="utf-8") as fh:  # figure 6: committed Figure 5 metadata
        p = json.load(fh)["per_tau"][4]  # figure 6: the tau = 0.871 record
    d = stored[1]["derived"]  # figure 6: derived block of Figure 6
    assert p["tau"] == TAU and (p["K_lo"], p["K_hi"]) == QUOTED  # figure 6: same maturity and quoted range
    # figure 6: tolerance 1e-9 relative: Figure 5 measures the same quantities in standardised units through np.interp on a distribution function
    # figure 6: (the upper tail as 1 - CDF at K_hi, which loses about 1e-13 relative precision), a different path from this figure's.
    np.testing.assert_allclose(d["qskew_impl"], p["qskew_clipped"], rtol=1e-9, atol=0.0)  # figure 6: quantile skewness is affine invariant
    np.testing.assert_allclose(d["clip_mass"], p["neg_mass"], rtol=1e-9, atol=0.0)  # figure 6: absolute clipped mass
    np.testing.assert_allclose(d["mass_below_quotes"], p["mass_below_K_lo"], rtol=1e-9, atol=0.0)  # figure 6: mass below the lowest quote
    np.testing.assert_allclose(d["mass_above_quotes"], p["mass_above_K_hi"], rtol=1e-9, atol=0.0)  # figure 6: mass above the highest quote


# figure 6: the macros --------------------
def test_the_registry_is_discovered_by_make_numbers():  # figure 6: registered the way every pfnumbers module is
    assert KEY in MN.registry_keys()  # figure 6: make_numbers finds pfnumbers/option_vs_dax.py
    entries = MN._load_registry(os.path.join(M.PF, "pfnumbers", KEY + ".py"), KEY)  # figure 6: loaded the way make_numbers loads it
    assert [e["macro"] for e in entries] == list(MACROS) == [e["macro"] for e in N.ENTRIES]  # figure 6: the 15 macros, in the asked order
    assert len(set(MACROS)) == 15 and all(re.fullmatch(r"PF[A-Za-z]+", m) for m in MACROS)  # figure 6: unique, letters only, start with PF


def test_registry_entries_use_no_bound_word_and_no_bound_flag():  # figure 6: no bound is claimed anywhere
    for e in N.ENTRIES:  # figure 6: every entry
        assert set(e) <= {"macro", "path", "fmt", "desc", "kind"}, e  # figure 6: no bound / fn / key field
        assert e["desc"].strip() and e["desc"].isascii(), e["macro"]  # figure 6: a plain-ASCII description
        assert e["path"].startswith("derived."), e["macro"]  # figure 6: every number is a derived value
        assert re.search(r"at most|up to|within|over|down to", e["desc"], flags=re.I) is None, e["macro"]  # figure 6: none of the bound words, also as a substring
        assert (e["kind"], e["fmt"]) == ("text", "date") if e["macro"].endswith("Date") else "kind" not in e, e["macro"]  # figure 6: only the two dates are text


def test_each_macro_prints_the_derived_value(stored, rec):  # figure 6: printed value == derived value at the macro's precision
    meta = stored[1]  # figure 6: metadata
    entries = [{"key": KEY, **e, "origin": "registry"} for e in N.ENTRIES]  # figure 6: entries as make_numbers.collect_entries makes them
    macros, problems = MN.build_macros(entries, {KEY: meta})  # figure 6: resolve and format with the real machinery
    assert problems == []  # figure 6: nothing fails to resolve or format
    by = {m["macro"]: m for m in macros}  # figure 6: by name
    want = _printed(rec)  # figure 6: this file's own expectation
    assert list(by) == list(want) == list(MACROS)  # figure 6: the same 15 macros in the same order
    for name, (dkey, value, tex) in want.items():  # figure 6: each macro
        m, derived = by[name], meta["derived"][dkey]  # figure 6: macro record and the derived value it reads
        assert (m["source"], m["path"]) == (KEY, "derived." + dkey), name  # figure 6: reads the derived value it should
        assert m["value"] == derived, name  # figure 6: the macro's value is the stored derived value
        assert m["formatted"] == tex, name  # figure 6: printed text equals the independent formatting of the recomputed value
        assert m["kind"] == ("text" if name.endswith("Date") else "math"), name  # figure 6: dates are text, the rest math
        if isinstance(value, str):  # figure 6: the two date macros
            assert derived == value, name  # figure 6: ISO date stored
            continue  # figure 6: nothing numeric to compare
        _close(derived, value, name)  # figure 6: derived value equals the recomputed value
        assert abs(_shown(tex) - derived) <= _half_unit(tex) * (1.0 + 1e-9), name  # figure 6: the printed number is the derived one to half a unit of its last digit
    assert by["PFOptSkewReal"]["plain"].startswith("\u2212") and by["PFOptSkewImpl"]["plain"].startswith("\u2212")  # figure 6: both skewnesses print with a true minus
    assert by["PFOptClipMass"]["formatted"].endswith("\\times10^{-4}")  # figure 6: the clipped mass is a number times 10^-4


def test_out_paper_numbers_json_holds_the_printed_values(stored, rec):  # figure 6: the generated file carries the same printed values
    path = os.path.join(M.PF, "out", MN.JSON_NAME)  # figure 6: out/paper_numbers.json
    if not os.path.isfile(path):  # figure 6: not built yet
        pytest.skip("out/paper_numbers.json not built yet (python -m paper_figures.make_numbers)")  # figure 6: nothing to check
    nums = MN.load_numbers(path)  # figure 6: macro -> record
    present = [name for name in MACROS if name in nums]  # figure 6: which of the 15 macros the generated file already holds
    if not present:  # figure 6: the file predates Figure 6 (the freshness of out/ is test_numbers_captions.py's job)
        pytest.skip("out/paper_numbers.json has no Figure 6 macros yet (python -m paper_figures.make_numbers)")  # figure 6: nothing to compare
    assert present == list(MACROS)  # figure 6: all fifteen or none
    for name, (dkey, value, tex) in _printed(rec).items():  # figure 6: each macro
        assert nums[name]["formatted"] == tex and nums[name]["source"] == KEY, name  # figure 6: printed text and source
        assert nums[name]["value"] == stored[1]["derived"][dkey], name  # figure 6: value equals the derived value on disk
