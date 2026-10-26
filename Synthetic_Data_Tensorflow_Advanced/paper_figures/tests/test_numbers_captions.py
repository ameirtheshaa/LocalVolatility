"""Integrator tests: numbers macros, final captions, booklet, build driver and FIGURES.md.

Covers make_numbers.py (formatting, hard failures, round trip to data/*.json, bounds), captions.tex (macros,
percent signs, word budget, bare digits, verbatim sentences, forbidden phrases), booklet.tex (structure,
deterministic build), build_all.py (dry run, refusal, --check) and FIGURES.md (up to date, complete).
Everything that depends on a LaTeX or poppler binary is skipped when it is missing.
"""
import json
import math
import os
import re
import shutil
import subprocess

import pytest

from paper_figures import build_all as B
from paper_figures import caption_extras as X
from paper_figures import captions_text as C
from paper_figures import make_figures_md as MF
from paper_figures import make_numbers as N
from paper_figures import manifest as M

HAVE_LATEX = shutil.which("pdflatex") is not None
HAVE_POPPLER = shutil.which("pdftoppm") is not None and shutil.which("pdftotext") is not None

CAPTIONS_TEX = os.path.join(M.PF, "captions.tex")
BOOKLET_TEX = os.path.join(M.PF, "booklet.tex")
TEMPLATE = os.path.join(M.PF, "FIGURES.template.md")
FIGURES_MD = os.path.join(M.PF, "FIGURES.md")
SUFFIXES = ["Dax", "Self", "Ivs", "Bsb", "Real", "Synth", "Ext"]
KEYS = [f["key"] for f in M.FIGURES]
MINUS = "\u2212"


# ------------------------------------------------------------------------------ fixtures ----
@pytest.fixture(scope="module")
def macros():
    return N.make()


@pytest.fixture(scope="module")
def nums(macros):
    return {m["macro"]: m for m in macros}


@pytest.fixture(scope="module")
def src():
    with open(CAPTIONS_TEX, "r", encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture(scope="module")
def caps(nums):
    return C.captions_text(nums)


@pytest.fixture(scope="module")
def metas():
    out = {}
    for key in KEYS:
        with open(os.path.join(M.DATA_DIR, key + ".json"), "r", encoding="utf-8") as fh:
            out[key] = json.load(fh)
    return out


def resolve(meta, path):
    """Independent dot-path resolver (does not use make_numbers.resolve)."""
    cur = meta
    for comp in path.split("."):
        cur = cur[int(comp)] if isinstance(cur, list) else cur[comp]
    return cur


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


# ====================================================================== number formatting ====
def test_format_value_cases():
    f = N.format_value
    assert f(0, "sci1")[:2] == ("0", "0")                       # zero prints 0, not 0.0e+00
    assert f(0.0, "sci2")[:2] == ("0", "0")
    assert f(6.2914368e-4, "sci1")[:2] == ("6.3e-04", "6.3\\times10^{-4}")
    assert f(-1.9684366e-06, "sci2")[1] == "-1.97\\times10^{-6}"
    assert f(5.0e-5, "sci0")[1] == "5\\times10^{-5}"
    assert f(1.0, "sci1")[1] == "1.0"                             # exponent 0: mantissa only
    assert f(40000, "{:,d}")[1] == "40{,}000"                    # no math spacing around the comma
    assert f(640000, "{:,d}")[1] == "640{,}000"
    assert f(-0.17, "{:.2f}")[1] == "-0.17"
    assert f(1.8972, "{:+.2f}")[1] == "+1.90"
    assert f(0.001, "{:g}")[1] == "0.001"
    assert f(800.0, "{:g}")[1] == "800"
    assert f("2001-08-07", "date", kind="text")[1] == "7 Aug 2001"
    assert f("7 August 2001", "{}", kind="text")[1] == "7 August 2001"
    assert f(3.5, "{:.1f}")[2] == 3.5


@pytest.mark.parametrize("value,fmt", [(None, "{:.2f}"), (float("nan"), "{:.2f}"), (float("inf"), "sci1"),
                                       ("x", "{:.2f}"), (True, "{:d}"), (1.5, "{:d}")])
def test_format_value_rejects(value, fmt):
    with pytest.raises(ValueError):
        N.format_value(value, fmt)


def test_percent_sign_is_rejected():
    with pytest.raises(ValueError, match="percent"):
        N.format_value(0.5, "{:.1%}")


def test_directed_rounding_keeps_bounds_true():
    f = N.format_value
    v = 0.0022101654334372445
    assert f(v, "sci1")[2] < v                                    # nearest rounding is NOT an upper bound
    for fmt in ("sci0", "sci1", "sci2", "sci3"):
        assert f(v, fmt, bound="upper")[2] >= v
        assert f(v, fmt, bound="lower")[2] <= v
    assert f(v, "sci2", bound="upper")[1] == "2.22\\times10^{-3}"
    assert f(9.634992720997104e-06, "sci0", bound="upper")[1] == "1\\times10^{-5}"
    assert f(0.0436, "{:.3f}", bound="upper")[0] == "0.044" and f(0.0436, "{:.3f}", bound="lower")[0] == "0.043"
    assert f(6.1500384e-5, "sci1", bound="upper")[2] >= 6.1500384e-5
    assert f(-0.5, "{:.0f}", bound="upper")[2] >= -0.5


def test_plain_text_rendering():
    assert N.plain_text("-0.17") == MINUS + "0.17"
    assert N.plain_text("6.3\\times10^{-4}") == "6.3\u00d710\u207b\u2074"
    assert N.plain_text("40{,}000") == "40,000"
    assert N.plain_text("+1.90") == "+1.90"


# ============================================================================ hard failures ====
def _entry(macro, path="a.b", fmt="{:.2f}", key="k", **kw):
    return dict(key=key, macro=macro, path=path, fmt=fmt, desc="d", origin="registry", **kw)


META = {"k": {"a": {"b": 1.234, "c": [10, 20, 30], "n": None, "t": "text", "nan": float("nan")}}}


def test_build_macros_accepts_good_entries():
    ms, problems = N.build_macros([_entry("PFOk"), _entry("PFList", "a.c.2", "{:d}")], META)
    assert problems == [] and [m["macro"] for m in ms] == ["PFOk", "PFList"]
    assert ms[1]["formatted"] == "30" and ms[0]["source"] == "k" and ms[0]["path"] == "a.b"


@pytest.mark.parametrize("entries,needle", [
    ([_entry("PFDup"), _entry("PFDup")], "duplicate"),
    ([_entry("pfLower")], "letters only"),
    ([_entry("NoPrefix")], "letters only"),
    ([_entry("PF_x")], "letters only"),
    ([_entry("PFDigit2")], "letters only"),
    ([_entry("PFMissing", "a.zzz")], "does not resolve"),
    ([_entry("PFIndex", "a.c.7", "{:d}")], "does not resolve"),
    ([_entry("PFScalar", "a.b.c")], "does not resolve"),
    ([_entry("PFNull", "a.n")], "null"),
    ([_entry("PFNaN", "a.nan")], "non-finite"),
    ([_entry("PFBadFmt", "a.t")], "cannot format"),
    ([_entry("PFPct", "a.b", "{:.1%}")], "percent"),
    ([_entry("PFBadKey", key="zz")], "unknown data key"),
])
def test_build_macros_hard_failures(entries, needle):
    _, problems = N.build_macros(entries, META)
    assert problems and any(needle in p for p in problems), problems


def test_bound_violation_is_a_hard_failure(monkeypatch):
    monkeypatch.setitem(X.BOUNDS, "PFTight", "upper")
    meta = {"k": {"a": {"b": 2.2102e-3}}}
    _, problems = N.build_macros([_entry("PFTight", "a.b", "sci1")], meta)         # 2.2e-3 < 2.2102e-3
    assert problems and "true upper bound" in problems[0]
    _, ok = N.build_macros([_entry("PFTight", "a.b", "sci1", bound="upper")], meta)  # directed rounding
    assert ok == []


def test_cli_fails_cleanly_on_missing_data(tmp_path, capsys):
    assert N.main(["--out-dir", str(tmp_path), "--data-dir", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().err
    assert not (tmp_path / "paper_numbers.tex").exists()


def test_cli_writes_both_files(tmp_path):
    assert N.main(["--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "paper_numbers.tex").read_text() == N.render_tex(N.make())
    assert (tmp_path / "paper_numbers.json").read_text() == N.render_json(N.make())


# ============================================================================== registries ====
def test_every_macro_is_defined_exactly_once_with_a_letters_only_name(macros):
    names = [m["macro"] for m in macros]
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"PF[A-Za-z]+", n) for n in names)
    tex = N.render_tex(macros)
    defined = re.findall(r"^\\newcommand\{\\(PF[A-Za-z]+)\}\{", tex, flags=re.M)
    assert defined == names and len(defined) == len(set(defined))


def test_macro_count_is_the_sum_of_the_parts(macros):
    entries = N.collect_entries()
    assert len(macros) == len(entries)
    n_registry = sum(len(N._load_registry(os.path.join(M.PF, "pfnumbers", k + ".py"), k))
                     for k in N.registry_keys())
    n_general = len(X.GENERAL) + len(X.FIGURE_NUMBER_MACROS)
    assert len(macros) == n_registry + n_general + len(X.EXTRAS)
    assert N.registry_keys() == KEYS                                  # one registry per figure, paper order


def test_registry_entries_are_well_formed():
    for key in KEYS:
        for e in N._load_registry(os.path.join(M.PF, "pfnumbers", key + ".py"), key):
            assert set(e) >= {"macro", "path", "fmt", "desc"} and e["desc"].strip(), (key, e)
            assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e


def test_macro_values_round_trip_to_the_data_json(macros, metas):
    extras = {e["macro"]: e for e in N.collect_entries()}        # registry entries may carry a bound or an fn as well
    n_checked = 0
    for m in macros:
        if m["source"] == "manifest":
            assert m["value"] == next(f["number"] for f in M.FIGURES
                                      if f["key"] == m["path"].split(".")[1]), m["macro"]
            continue
        meta = metas.get(m["source"])
        if meta is None:                                              # general macros read other figures' data
            with open(os.path.join(M.DATA_DIR, m["source"] + ".json"), encoding="utf-8") as fh:
                meta = json.load(fh)
        e = extras.get(m["macro"])
        if e is not None and e.get("fn"):
            want = e["fn"](meta)
        else:
            want = resolve(meta, m["path"])
        assert m["value"] == want, m["macro"]
        plain, tex, shown = N.format_value(want, m["fmt"], bound=m.get("bound") if e and e.get("bound") else None,
                                           kind=m["kind"])
        assert m["formatted"] == tex, m["macro"]
        n_checked += 1
    assert n_checked > 500


def test_displayed_values_are_correctly_rounded(macros):
    """Independent of format_value: nearest rounding to the stated precision, or a directed one for bounds."""
    for m in macros:
        if m["kind"] != "math":
            continue
        plain = m["formatted"].replace("{,}", "")
        sci = re.fullmatch(r"([-+]?[\d.]+)\\times10\^\{(-?\d+)\}", plain)
        if sci:
            mant, exp = sci.group(1), int(sci.group(2))
            decimals = len(mant.split(".")[1]) if "." in mant else 0
            shown, unit = float(mant) * 10.0 ** exp, 10.0 ** (exp - decimals)
        else:
            decimals = len(plain.split(".")[1]) if "." in plain else 0
            shown, unit = float(plain), 10.0 ** (-decimals)
        err = shown - m["value"]
        if "bound" in m:
            assert (err >= -1e-12 * abs(shown)) if m["bound"] == "upper" else (err <= 1e-12 * abs(shown)), m["macro"]
            assert abs(err) <= unit * (1 + 1e-9), m["macro"]
        else:
            assert abs(err) <= 0.5 * unit * (1 + 1e-9), (m["macro"], shown, m["value"])


def test_formatted_bodies_are_latex_safe(macros):
    for m in macros:
        body = m["formatted"]
        assert "%" not in body and body.count("{") == body.count("}"), m["macro"]
        if m["kind"] == "math":
            rest = re.sub(r"\\times10\^\{-?\d+\}", "", body).replace("{,}", "")
            assert re.fullmatch(r"[-+]?\d+(\.\d+)?", rest), (m["macro"], body)


def test_every_numeric_macro_records_whether_it_is_a_true_bound(macros):
    n = 0
    for m in macros:
        if m["kind"] != "math":
            continue
        n += 1
        assert m["displayed_ge_value"] == N.is_upper_bound(m["displayed"], m["value"]), m["macro"]
        assert m["displayed_le_value"] == N.is_lower_bound(m["displayed"], m["value"]), m["macro"]
        assert m["displayed_ge_value"] or m["displayed_le_value"], m["macro"]
        if m.get("bound") == "upper":
            assert m["displayed_ge_value"], m["macro"]
        if m.get("bound") == "lower":
            assert m["displayed_le_value"], m["macro"]
    assert n > 500


def test_json_record_fields(macros):
    rec = json.loads(N.render_json(macros))
    assert set(rec) == {m["macro"] for m in macros}
    for name, r in rec.items():
        assert {"value", "formatted", "source", "path", "desc", "kind"} <= set(r), name
        assert r["desc"].strip() and r["source"] and r["path"], name
        assert not (isinstance(r["value"], float) and math.isnan(r["value"])), name


def test_general_macros_match_the_manifest(nums):
    v = lambda n: nums[n]["formatted"]                                # noqa: E731
    assert v("PFQuoteDate") == M.QUOTE_DATE == "7 August 2001" and nums["PFQuoteDate"]["kind"] == "text"
    assert (v("PFSpot"), v("PFRate"), v("PFNCalls"), v("PFNInterior")) == ("5752.51", "0.04", "217", "207")
    assert [v(f"PFTau{c}") for c in "ABCDE"] == ["0.123", "0.200", "0.373", "0.603", "0.871"]
    assert [float(v(f"PFTau{c}")) for c in "ABCDE"] == list(M.TAUS)
    assert (v("PFKTrainLo"), v("PFKTrainHi")) == ("3600", "10000")
    assert [v(n) for n in ("PFnumDax", "PFnumSelf", "PFnumIvs", "PFnumBsb", "PFnumReal", "PFnumSynth",
                           "PFnumExt")] == ["1", "2", "3", "4", "5", "A1", "A2"]
    assert all(nums[n]["kind"] == "text" for n in nums if n.startswith("PFnum"))
    assert v("PFNCalls") == v("PFIvsNQuotesAll") and v("PFNInterior") == v("PFDaxInterior")
    assert v("PFKGridLo") == "100" and v("PFKGridHi") == "15000"


def test_bound_macros_are_true_bounds(nums):
    assert {"PFSelfMaxGapPctThree", "PFIvsMaxDensNn", "PFIvsMaxDensNnRest", "PFIvsMaxCfCnn",
            "PFRealisedClipMassMax"} <= set(X.BOUNDS)
    n = 0
    for name, m in nums.items():
        mode = m.get("bound")
        if not mode:
            continue
        n += 1
        shown, value = m["displayed"], m["value"]
        assert N.is_upper_bound(shown, value) if mode == "upper" else N.is_lower_bound(shown, value), name
    assert n >= len(X.BOUNDS) + 3
    assert nums["PFXRealisedClipEffectMax"]["formatted"] == "2.22\\times10^{-3}"      # 2.2102e-3 rounded UP
    assert nums["PFRealisedClipMassMax"]["formatted"] == "7.51\\times10^{-4}"         # 7.5066e-4, not 7.5


R2_UPPER = ("PFIvsFarUpPmaxA", "PFBsbQskewQuoteRangeHiA", "PFBsbQskewQuoteRangeHiC", "PFBsbQskewQuoteRangeHiD",
            "PFBsbQskewQuoteUbB", "PFBsbQskewQuoteUbE", "PFBsbQskewQuoteHiUbB", "PFBsbQskewQuoteHiUbE", "PFBsbTolRobustLo", "PFBsbArbBound",
            "PFSelfClipShiftMax", "PFSelfClipShiftGridMax",
            # revision R3: figC's model-free brackets of Q(S_T < 0.8 F_T) and the shortfall range of the F3/F4 captions
            "PFBsbNnOutMaxPp", "PFBsbBrHiA", "PFBsbBrHiC", "PFBsbBrHiD", "PFBsbBrHiE", "PFBsbBrUbB", "PFBsbBrRoundMax", "PFIvsShortRelMaxC")
R2_LOWER = ("PFIvsArbQminA", "PFIvsArbQminAll", "PFBsbQskewQuoteRangeLoA", "PFBsbQskewQuoteRangeLoC",
            "PFBsbQskewQuoteRangeLoD", "PFBsbTolRobustHi",
            "PFBsbBrLoA", "PFBsbBrLoC", "PFBsbBrLoD", "PFBsbBrLoE", "PFIvsShortRelMinC")


def test_r2_directed_rounding_bounds_are_registered_and_verified(nums, metas):
    """The figure agents store *_bound fields already rounded outwards; make_numbers must verify the printed number."""
    for name in R2_UPPER:
        assert X.BOUNDS.get(name) == "upper" and nums[name]["bound"] == "upper" and nums[name]["displayed_ge_value"], name
    for name in R2_LOWER:
        assert X.BOUNDS.get(name) == "lower" and nums[name]["bound"] == "lower" and nums[name]["displayed_le_value"], name
    # the stored bound fields are true bounds of the unrounded fields they were made from
    sa, ivs = metas["ivsmile"]["static_arbitrage"], metas["ivsmile"]
    assert sa["per_tau"][0]["q_min_bound"] <= sa["per_tau"][0]["q_min"] and sa["q_min_all_bound"] <= sa["q_min_all"]
    assert ivs["upside_shortfall"]["far_up_0123"]["P_max_bound"] >= ivs["upside_shortfall"]["far_up_0123"]["P_max"]
    acc = metas["bsbench"]["acceptance"]
    assert acc["tolerance_robust_lo_bound"] >= acc["tolerance_robust_lo"] and acc["tolerance_robust_hi_bound"] <= acc["tolerance_robust_hi"]
    assert metas["bsbench"]["pooled"]["arb_cdf_negativity_bound_max_bound"] >= metas["bsbench"]["pooled"]["arb_cdf_negativity_bound_max"]
    for L, i in (("A", 0), ("C", 2), ("D", 3)):
        q = metas["bsbench"]["per_tau"][i]["quote_qskew"]
        assert q["lo_bound"] <= q["lo"] and q["hi_bound"] >= q["hi"], L
    # revision R3: the bracket ends are stored rounded outwards (lower ends down, upper ends and the upper bound up)
    bq = [p["quote_bracket"] for p in metas["bsbench"]["per_tau"]]
    for i in (0, 2, 3, 4):
        assert bq[i]["Q_lo_pct_bound"] <= bq[i]["Q_lo_pct"] and bq[i]["Q_hi_pct_bound"] >= bq[i]["Q_hi_pct"], i
    assert bq[1]["Q_ub_pct_bound"] >= bq[1]["Q_ub_pct"] == 100.0 * bq[1]["Q_ub"]
    qs = metas["bsbench"]["quote_bracket_summary"]
    assert qs["rounding_halfwidth_max_bound"] >= qs["rounding_halfwidth_max"] == max(b["rounding_halfwidth"] for b in bq)
    assert qs["nn_outside_max_pp_bound"] >= max(qs["nn_outside_pp_by_inside_accepted_tau"]) == qs["nn_within_bracket_tol_pp"]
    assert (nums["PFBsbBrLoC"]["plain"], nums["PFBsbBrHiC"]["plain"], nums["PFBsbBrLoD"]["plain"], nums["PFBsbBrHiD"]["plain"]) == \
        ("7.5", "7.6", "12.4", "15.5")
    assert (nums["PFBsbBrLoE"]["plain"], nums["PFBsbBrHiE"]["plain"], nums["PFBsbBrUbB"]["plain"], nums["PFBsbBrRoundMax"]["plain"]) == \
        ("16.1", "18.6", "7.1", "1.1\u00d710\u207b\u2075")
    # "down to -3.0e-4" is a lower bound of the (negative) minimum, i.e. an upper bound of its magnitude
    assert nums["PFIvsArbQminA"]["plain"] == "\u22123.0\u00d710\u207b\u2074" and nums["PFIvsArbQminA"]["value"] < sa["per_tau"][0]["q_min"] + 1e-15
    assert nums["PFBsbArbBound"]["plain"] == "3.0\u00d710\u207b\u2074"


def test_new_r2_caption_precision_macros(nums, metas):
    v = lambda n: nums[n]["plain"]                                                # noqa: E731
    assert v("PFXSelfMaxGapMeanPct") == "0.79" and nums["PFXSelfMaxGapMeanPct"]["bound"] == "upper"      # 0.7808 rounded UP
    assert metas["selfconsistency"]["panel_a"]["max_gap_mean_pct"] < 0.79 and v("PFSelfMaxGapPctThree") == "0.8"
    assert v("PFXSelfBandSePct") == "0.56" and nums["PFXSelfBandSePct"]["bound"] == "upper"            # 0.5544 rounded UP
    assert v("PFSelfFracOutsidePct") == "25" and metas["selfconsistency"]["panel_a"]["frac_outside_band_pct"] > 25.0
    assert (v("PFXSelfPooledKsLo"), v("PFXSelfPooledKsHi")) == ("1.6\u00d710\u207b\u00b3", "3.5\u00d710\u207b\u00b3")
    assert v("PFXSelfOtherRuns") == "15" == str(metas["selfconsistency"]["provenance"]["n_runs"] - 1)
    assert v("PFXRealisedExpiry") == "21 Jun 2002" and nums["PFXRealisedExpiry"]["kind"] == "text"
    assert v("PFXRealisedStart") == "7 Aug 2001" and v("PFXRealisedEnd") == "1 Nov 2002"
    assert v("PFXBsbAbsErrA") == "4.12" and v("PFXBsbQfiveBelowB") == "15" and v("PFXBsbArbOverDiff") == "17"
    assert (v("PFXSynthNNMedLo"), v("PFXSynthNNMedHi"), v("PFXSynthNNMaxHigh")) == ("0.93", "1.63", "3.55")
    assert (v("PFXSynthNNMedZero"), v("PFXSynthNNMedMid"), v("PFXSynthNNNegFracMax")) == ("1.08", "0.93", "13.2")
    assert v("PFXSynthPriceDevUb") == "0.037" and v("PFXSynthPriceDevFine") == "0.0363" and v("PFXSynthPriceDevOverEps") == "73"
    assert metas["synth_benchmark"]["caption"]["quote_exact_vs_truth_price_dev"] > 0.036            # "within 0.036" would be false
    # the registry macros keep their one-decimal values (pinned by tests/test_synth_benchmark.py)
    assert (v("PFSynthNNMedLo"), v("PFSynthNNMedHi")) == ("0.9", "1.6")
    # two-decimal skewness macros of the captions (the three-decimal 'Tab' ones stay for the tables)
    assert (v("PFRealisedQskew"), v("PFRealisedQskewImpliedLo"), v("PFRealisedQskewImpliedHi")) == ("\u22120.55", "\u22120.17", "\u22120.15")
    assert (v("PFBsbQskewRecAccMin"), v("PFBsbQskewRecAccMax"), v("PFBsbQskewBsAccMin"), v("PFBsbQskewBsAccMax")) == \
        ("\u22120.17", "\u22120.15", "0.07", "0.17")
    assert (v("PFRealisedQskewTab"), v("PFRealisedQskewImpliedHiTab"), v("PFRealisedQskewImpliedLoTab")) == \
        ("\u22120.553", "\u22120.148", "\u22120.171")


def test_new_r3_bracket_macros(nums, metas):
    """Two-decimal macros of the FIGURES.md prose on the model-free brackets (nearest rounding; no bound word uses them)."""
    v = lambda n: nums[n]["plain"]                                                # noqa: E731
    bq = [p["quote_bracket"] for p in metas["bsbench"]["per_tau"]]
    assert (v("PFXBsbNnOutA"), v("PFXBsbNnOutC"), v("PFXBsbNnOutD")) == ("0.28", "0.13", "0.17")
    assert (round(bq[0]["nn_outside_pp"], 2), round(bq[2]["nn_outside_pp"], 2), round(bq[3]["nn_outside_pp"], 2)) == (0.28, 0.13, 0.17)
    assert bq[2]["nn_minus_hi_pp"] > 0 > bq[3]["nn_minus_lo_pp"] and bq[0]["nn_minus_lo_pp"] < 0 and bq[4]["nn_inside"] is True   # above, below, below, inside
    assert (v("PFXBsbBrMarginC"), v("PFXBsbBrMarginD"), v("PFXBsbBrMarginE")) == ("2.86", "2.00", "0.10")
    assert [round(bq[i]["Q_lo_pct"] - bq[i]["bs_pct"], 2) for i in (2, 3, 4)] == [2.86, 2.0, 0.1]
    assert (v("PFXBsbBrPointC"), v("PFXBsbBrLoFineA"), v("PFXBsbBrHiFineA"), v("PFXBsbNnPctFineA")) == ("7.59", "1.57", "1.66", "1.29")
    assert abs(bq[2]["Q_lo_pct"] - bq[2]["Q_hi_pct"]) < 1e-9 and bq[2]["degenerate"] is True             # one point at tau = 0.373
    assert nums["PFBsbNnOutMaxPp"]["plain"] == "0.2" and float(v("PFXBsbNnOutD")) <= float(v("PFBsbNnOutMaxPp"))


def test_float_noise_does_not_break_a_bound():
    """13.200000000000001 (an exact 13.2%) must print 13.2 as an upper bound, not 13.3."""
    plain, tex, shown = N.format_value(13.200000000000001, "{:.1f}", bound="upper")
    assert plain == "13.2" and N.is_upper_bound(shown, 13.200000000000001)
    assert N.format_value(13.200000000000001, "{:.1f}", bound="lower")[0] == "13.2"
    assert not N.is_upper_bound(13.2, 13.21) and not N.is_lower_bound(13.21, 13.2)


def test_consistency_with_manifest_is_enforced(metas, monkeypatch):
    assert N.consistency_problems(metas) == []
    bad = json.loads(json.dumps(metas))
    bad["dax_rawfd"]["S0"] = 1.0
    assert any("S0" in p for p in N.consistency_problems(bad))


def test_out_paper_numbers_are_up_to_date(macros):
    tex, js = os.path.join(M.PF, "out", N.TEX_NAME), os.path.join(M.PF, "out", N.JSON_NAME)
    if not (os.path.isfile(tex) and os.path.isfile(js)):
        pytest.skip("out/paper_numbers.* not built yet (python -m paper_figures.build_all)")
    assert open(tex, encoding="utf-8").read() == N.render_tex(macros)
    assert open(js, encoding="utf-8").read() == N.render_json(macros)


# ================================================================================= captions ====
def test_captions_define_exactly_the_seven_macros(src):
    raw = C.read_captions()
    assert sorted(raw) == sorted("PFcap" + s for s in SUFFIXES)
    assert [m for m, *_ in C.CAPTION_MACROS.values()] == ["PFcap" + s for s in SUFFIXES]
    assert re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", src) == ["PFcap" + s for s in SUFFIXES]


def test_every_pf_macro_used_in_the_captions_is_defined(src, nums):
    used = set(re.findall(r"\\(PF[A-Za-z]+)", src)) - {"PF" + "cap" + s for s in SUFFIXES}
    assert used and not (used - set(nums)), sorted(used - set(nums))


def test_no_unescaped_percent_sign(src):
    assert not re.search(r"(?<!\\)%", src)
    assert "\\%" in src


def test_macros_are_never_followed_by_whitespace(src):
    """TeX swallows the space after a control word: every macro is followed by {}, punctuation or math."""
    assert not re.search(r"\\PF[A-Za-z]+\s", src)
    assert not re.search(r"\\PF[A-Za-z]+$", src, flags=re.M)


def test_only_the_seven_figure_labels_are_referenced(src):
    labels = set(re.findall(r"\\ref\{([^}]*)\}", src))
    assert labels and labels <= set(C.LABELS) == {"fig:dax", "fig:self", "fig:ivs", "fig:bsb", "fig:real",
                                                  "fig:synth", "fig:ext"}
    assert "\\label" not in src and "\\cite" not in src
    raw = C.read_captions()
    assert "\\ref{fig:synth}" in raw["PFcapDax"] and "\\ref{fig:ivs}" in raw["PFcapBsb"]


CAPTION_WORDS = (70, 225)                         # revision R3: was 70-140, 70-185, 70-190, 70-200, 70-210, 70-220


def test_caption_word_budget_is_70_to_225(caps):
    lo, hi = CAPTION_WORDS
    for key, text in caps.items():
        tokens, words = C.word_counts(text)
        assert lo <= tokens <= hi and lo <= words <= hi, (key, tokens, words)
    assert len(caps) == 7


def test_template_states_the_current_caption_budget():
    tpl = open(TEMPLATE, encoding="utf-8").read()
    assert "Each caption has 70 to 225 words." in tpl
    assert tpl.count("**Left out of the caption for length (70-225 words).**") == 7
    for old in ("70-140", "70 to 140", "70-185", "70 to 185", "70-190", "70 to 190", "70-200", "70 to 200",
                "70-210", "70 to 210", "70-220", "70 to 220"):
        assert old not in tpl, old
    src = open(CAPTIONS_TEX, encoding="utf-8").read()
    assert "Word budget: 70 to 225 words each" in src
    for old in ("70 to 140", "70 to 185", "70 to 190", "70 to 200", "70 to 210", "70 to 220"):
        assert old not in src, old


def test_captions_have_no_bare_digits(src):
    s = re.sub(r"\\iffalse.*?\\fi", "", src, flags=re.S)
    s = re.sub(r"\\newcommand\{\\PFcap[A-Za-z]+\}", "", s)
    s = re.sub(r"\\ref\{[^}]*\}|\\PF[A-Za-z]+", "", s)
    allowed = [r"\^\{?[+-]?2\}?", r"\^1", r"_\{?[12]\}?", r"4\\epsilon", r"5/50/95", r"95th", r"\\pm2",
               r"N\(0,1\)", r"float32", r"lag-1", r"eq\.~4\.1", r"1\+e", r"1/\\sqrt"]
    for a in allowed:
        s = re.sub(a, "", s)
    assert re.findall(r"\d+", s) == []


def test_captions_expand_to_clean_text(caps):
    for text in caps.values():
        assert not re.search(r"[\\{}$]", text)
        assert text == norm(text) and "~" not in text and "--" not in text


def test_expand_refuses_unknown_constructs(nums):
    with pytest.raises(ValueError, match="undefined number macro"):
        C.expand(r"value \PFNoSuchMacro{} here", nums)
    with pytest.raises(ValueError, match="unknown label"):
        C.expand(r"see Figure~\ref{fig:other}", nums)
    with pytest.raises(ValueError, match="unknown math command"):
        C.expand(r"$\frobnicate$", nums)
    with pytest.raises(ValueError, match="odd number"):
        C.expand(r"cost $5", nums)
    assert C.expand(r"Figure~\ref{fig:synth}, $\tau=\PFTauC$ and 5\%", nums) == "Figure A1, \u03c4 = 0.373 and 5%"


VERBATIM_FOOTNOTE = ("At \u03c4 = 0.2, 0.8F_T = 4639, which is 161 points below the lowest quoted strike K = 4800, "
                     "within the predefined 250-point support margin.")
VERBATIM_IVS = ("At \u03c4 = 0.123, the network genuinely underprices several deep-in-the-money calls. Their "
                "unusually large implied-volatility errors are amplified by the very low vega in this region; three "
                "reconstructed prices fall slightly below discounted intrinsic value and therefore have no defined "
                "implied volatility.")


def test_verbatim_required_sentences(caps, src, metas):
    assert "\u2020" + VERBATIM_FOOTNOTE in caps["bsbench"]
    assert VERBATIM_FOOTNOTE.replace("\u03c4", "\u03c4") == metas["bsbench"]["footnote"]["text"]
    assert VERBATIM_IVS in caps["ivsmile"]
    # in the LaTeX source, modulo the math typesetting of the two numbers
    flat = norm(src)
    assert norm("the network genuinely underprices several deep-in-the-money calls. Their unusually large "
                "implied-volatility errors are amplified by the very low vega in this region; three reconstructed "
                "prices fall slightly below discounted intrinsic value and therefore have no defined implied "
                "volatility.") in flat
    assert "At $\\tau=\\PFTauA$, the network genuinely underprices" in flat
    assert "At $\\tau=\\PFXBsbFootTau$, $\\PFXBsbAlpha{}F_T=\\PFBsbKstarB$, which is \\PFBsbGapB{} points below the " \
           "lowest quoted strike $K=\\PFBsbLowB$, within the predefined \\PFBsbMargin-point support margin." in flat
    assert "$^\\dagger$At" in flat
    # the 'three' of the required sentence is the number of undefined implied volatilities
    assert metas["ivsmile"]["overall"]["n_undefined"] == 3 == metas["ivsmile"]["undefined"].get("n", 3)


FORBIDDEN = (
    # brief
    "within Monte Carlo noise", "negative probability density", "out-of-sample validation", "Bowley",
    "thinner right tail",
    # revision R2
    "borderline", "quotation step", "matched at-the-money", "about 3.4 times", "same at-the-money volatility",
    "ground truth", "arbitrage-free", "traded quotes", "no excess", "consistent with MC noise",
    # last batch
    "q95 edge")
NEGATION = re.compile(r"\b(?:no|not|never|without|nothing|neither|nor|cannot)\b|n't", re.IGNORECASE)


def _fold(s):
    """Lower case; every run of white space or hyphen / dash characters becomes one space."""
    return re.sub(r"[\s\-\u2010-\u2015]+", " ", s.lower())


def forbidden_hits(text):
    """Forbidden phrases that are NOT negated earlier in their own sentence (hyphens and spaces are equivalent)."""
    hits = []
    for sentence in re.split(r"(?<=[.;])\s+", text):
        low = _fold(sentence)
        for phrase in FORBIDDEN:
            i = low.find(_fold(phrase))
            if i >= 0 and not NEGATION.search(low[:i]):
                hits.append((phrase, sentence))
    return hits


def test_forbidden_phrase_checker_logic():
    assert forbidden_hits("The two curves agree within Monte Carlo noise.")
    assert forbidden_hits("A thinner right tail follows.")
    assert forbidden_hits("This is the Bowley skewness.")
    assert forbidden_hits("A negative probability density appears.")
    assert forbidden_hits("An out-of-sample validation of the fit.")
    assert not forbidden_hits("No claim is made about a thinner right tail.")
    assert not forbidden_hits("This is not an out-of-sample validation.")
    assert not forbidden_hits("It is not evidence of a negative probability density.")
    assert not forbidden_hits("The right tail is not claimed to be thinner. Quantile skewness is used.")
    assert not forbidden_hits("Agreement is close at every maturity.")
    # revision R2 phrases
    for bad in ("Tau = 0.2 is borderline.", "half the 0.001 quotation step", "the matched at-the-money-forward volatility",
                "about 3.4 times smaller in magnitude", "with the same at-the-money volatility",
                "Ground-truth accuracy: Figure A1.", "Ground truth is known.", "An arbitrage-free extrapolation.",
                "They are traded quotes.", "There is no excess at 0.871.",
                "The runs are consistent with MC noise.", "The run mean sits at the q95 edge.", "At the Q95-edge of the box."):
        assert forbidden_hits(bad), bad
    for good in ("The DAX has no ground truth.", "These are not traded quotes.", "The fit is not borderline.",
                 "It is never arbitrage-free there.", "Static no-arbitrage is violated.",
                 "The market at-the-money-forward volatility is used.", "Reported to 0.001 index points."):
        assert not forbidden_hits(good), good
    assert not forbidden_hits("The mean is not at the q95 edge: it lies inside the box.")
    assert len(FORBIDDEN) == len(set(FORBIDDEN)) == 16


def test_captions_contain_no_forbidden_phrases(caps, src):
    for key, text in caps.items():
        assert forbidden_hits(text) == [], key
    flat = norm(src)
    assert forbidden_hits(flat) == []                      # also in the LaTeX source, outside any macro value
    assert "thinner right tail" not in flat.lower()
    assert "monte carlo noise" not in flat.lower() and "paired excess" not in flat.lower()


UPPER_WORDS = r"(?:at most|up to|no more than|within)\s+\$?\\(PF[A-Za-z]+)"
LOWER_WORDS = r"(?:at least|down to)\s+\$?\\(PF[A-Za-z]+)"
OVER_PERCENT = r"over\s+\\(PF[A-Za-z]+)\\%"                     # "over 25% of the window": a lower bound


def _is_bound(nums, name, mode):
    return nums[name].get("bound") == mode or X.BOUNDS.get(name) == mode


def test_bound_words_are_followed_by_bound_macros(src, nums):
    """'at most X' / 'up to X' / 'no more than X' / 'within X' only with a macro whose rounding is a true upper bound;
    'at least X' / 'down to X' (a negative minimum) / 'over X%' only with a true lower bound."""
    flat = norm(src)                                    # a bound word split over two source lines ("down" / "to") must not escape the check
    found = re.findall(UPPER_WORDS, flat)
    assert len(found) >= 8
    for name in found:
        assert _is_bound(nums, name, "upper"), name
    lower = re.findall(LOWER_WORDS, flat) + re.findall(OVER_PERCENT, flat)
    assert {"PFIvsArbQminA", "PFSelfFracOutsidePct"} <= set(lower)               # "down to -3.0e-4", "over 25%"
    for name in lower:
        assert _is_bound(nums, name, "lower"), name


def test_bound_word_checker_logic(nums):
    assert re.findall(UPPER_WORDS, r"at most \PFXSelfMaxGapMeanPct\% and up to $\PFIvsMaxCfCnn$ within the bound") == \
        ["PFXSelfMaxGapMeanPct", "PFIvsMaxCfCnn"]
    assert re.findall(OVER_PERCENT, r"over \PFSelfFracOutsidePct\% of the window, pooled over \PFDaxNTau{} maturities") == \
        ["PFSelfFracOutsidePct"]
    assert not _is_bound(nums, "PFDaxNTau", "upper") and _is_bound(nums, "PFXSelfMaxGapMeanPct", "upper")


def test_caption_facts_come_from_the_macros(caps, nums):
    """Revision R3 captions: every number below is the printed value of a macro (pinned here by wording)."""
    d, sf, iv, bs, rl, sy, ex = (caps[k] for k in ("dax_rawfd", "selfconsistency", "ivsmile", "bsbench", "realised",
                                                   "synth_benchmark", "extraction_check"))
    # Figure 1: the maturity is named with its selection reason; the K range of the static-arbitrage statement is the one of THIS maturity
    assert d.startswith("DAX calls, 7 August 2001, τ = 0.373 (widest quoted strike range and lowest price misfit of the five maturities). "
                        "(a) The 62 prices and the NN price surface. (b) NN density e^(rτ)∂²C_NN/∂K² (automatic differentiation) "
                        "against three-point second differences of the prices;")
    assert "(automatic differentiation)" in d and "autodiff" not in d
    assert "ε = 0.0005, half the 0.001 reporting step), which covers rounding only" in d
    assert "largest 5.5× the NN peak; 2.7–6.9× across maturities" in d
    assert "(30 of 60 here; 33 of 56 at τ = 0.123 to 6 of 31 at τ = 0.871)" in d
    assert "Over all maturities 36 of 207 are negative, none beyond the bound: their sign is unresolved, not a negative probability." in d
    assert "(8 collinear to rounding, K = 5850–6200)" in d
    assert ("The NN density is one smooth estimate fitting them to 2.1 index points RMS. It is non-negative inside the quoted strikes "
            "(outside: dotted, shaded), but far below them (K ≈ 540–1990) its implied distribution function dips slightly below zero, "
            "a static-arbitrage violation (Figure 3).") in d
    assert d.endswith("Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices.")
    # Figure 2: the model, both bands, the explicit conclusion, "suggests a small systematic difference"
    assert sf.startswith("(a) τ = 0.373. Upper: NN density (clipped at zero, renormalised) against the terminal law simulated from the "
                         "local-volatility network trained with it through the Dupire equation (mean of 16 runs of 40,000 antithetic "
                         "Euler paths), both smoothed with the same Gaussian kernel.")
    assert ("Light band: ±2 s.d. of a single run (empirical sampling variability, not a confidence interval). "
            "Shading: outside the trained range.") in sf                             # the user's required wording: "empirical sampling variability"
    assert "Lower: their difference (% of the peak) with ±2 s.e. of the 16-run mean (dark: Monte Carlo error of the plotted mean)." in sf
    assert ("The difference is at most 0.79% of the peak; it is resolved over 25% of the plotted strikes, though within "
            "single-run variability.") in sf
    assert ("(b) Kolmogorov–Smirnov distance between each run's paths and the NN density's distribution function (dots; diamonds: means), "
            "against a Monte Carlo reference, each run's distance from the other 15 pooled (boxes: median to 95th percentile; ticks: means), "
            "which cannot detect bias shared by all runs.") in sf
    assert ("Distances are small (run means 0.0034–0.0057) but exceed the reference at τ = 0.123 (15 of 16 above its 95th percentile, "
            "also with an 8-fold smaller step) and less strongly at τ = 0.200 (7 of 16).") in sf
    assert ("Single runs do not clearly resolve a difference at τ ≥ 0.373; pooling all 640,000 paths suggests a small systematic "
            "difference at every maturity (pooled KS 1.6×10⁻³–3.5×10⁻³).") in sf
    assert sf.endswith("KS is not a direct measure of the Dupire-equation residual.")
    assert "indicates" not in sf and "indication" not in sf and "significan" not in sf          # never a significance claim from single runs
    assert "price-curvature" not in sf and "recovered" not in sf and "scaled reference" not in sf and "1/√" not in sf
    # Figure 3 ("reconstructed", pooled over all five maturities, the identity as an exact sentence)
    assert iv.startswith("(a)–(c) τ = 0.123, 0.373, 0.871. Top: market implied volatilities (dots) and those of calls reconstructed from "
                         "the NN density (line). Bottom, in vol points: reconstructed minus NN (line), within float32 noise (at most "
                         "6.3×10⁻⁴ index points in price), and NN minus market (crosses), in-sample (RMSE 1.77 vol points pooled over "
                         "all five maturities; 214 of 217 defined).")
    assert ("Hatching marks them. Such prices violate static no-arbitrage: at every maturity the network's implied distribution function "
            "1+e^(rτ)∂C_NN/∂K is slightly negative below the quoted strikes (down to −3.0×10⁻⁴; here below K ≈ 3400), and the price minus "
            "discounted intrinsic value is the discounted integral of that function up to the strike.") in iv
    assert "deficit" not in iv                                         # the identity is stated exactly: price minus discounted intrinsic value
    assert ("(τ = 0.373: from K = 7200, x ≈ 0.21, NN prices 33–99% below the market, −1.1 to −3.9 vol points; "
            "τ = 0.871: from K = 8400, −0.9 to −2.4 vol points) is a calibration misfit inherited by the density, "
            "not an extraction error;") in iv
    assert "at τ = 0.123 the far-upside error, on market prices of at most 0.24 index points, has the opposite sign." in iv
    assert "tiny" not in iv and "8200" not in iv and "recovered" not in iv                  # the old "beyond K = 8200, at tiny prices"
    # Figure 4 (hatching, model-free brackets, "NN" naming, verbatim footnote)
    assert bs.startswith("(a) T = τ = 0.373: density of x = log(S_T/F_T), NN (unclipped) against Black–Scholes at the market "
                         "at-the-money-forward implied volatility (21.0%): heavier left tail below x ≈ −0.26; hatching: quoted strikes "
                         "where the network prices calls 33–99% below the market (Figure 3).")
    assert ("(b) Q(S_T < 0.8F_T): NN digital 1+e^(rτ)∂C_NN/∂K at K = 0.8F_T (central difference) against Black–Scholes N(−d₂); black bars: "
            "model-free brackets from first differences of the quotes (at τ = 0.2 an upper bound; grey: the excluded τ = 0.123).") in bs
    assert ("Among accepted maturities whose threshold lies inside the quotes, the excess is clearest at intermediate ones: "
            "7.7% against 4.7% (τ = 0.373) and 12.3% against 10.4% (τ = 0.603). The brackets alone show it; the NN lies within "
            "0.2 percentage points of them.") in bs
    assert ("At τ = 0.871 (16.5% against 16.0%) the excess equals the effect of a 0.4-vol-point change in at-the-money volatility; "
            "at τ = 0.2† it rests on extrapolation (3.5% against 0.8%).") in bs
    assert "Open marker: τ = 0.123, excluded (nearest-quote implied-volatility error 4.12 vol points, above the 3-vol-point tolerance)." in bs
    assert "predefined 3" not in bs and "predefined tolerance" not in bs
    assert ("Quantile skewness of S_T (5/50/95%, τ ≥ 0.2): NN −0.17 to −0.15, Black–Scholes +0.07 to +0.17; first differences of the "
            "quotes confirm the negative sign at every accepted maturity.") in bs
    assert bs.count("T = τ") == 1 and "S_τ" not in bs and "F_τ" not in bs         # "T = tau" is stated once
    assert "dotted" not in bs and "recovered" not in bs and "Recovered" not in bs
    # Figure 5 (the lead question, "NN densities", tau = 0.123 shown for completeness)
    assert rl.startswith("Do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? A shape "
                         "comparison only, not a forecast or goodness-of-fit test. Realised DAX: kernel density estimate of 316 daily closes "
                         "(7 Aug 2001 to 1 Nov 2002, discounted at 4.5%, standardised), the occupation distribution (levels visited) of one "
                         "path under the physical measure P. Implied: the five risk-neutral (Q) terminal NN densities of 7 August 2001, "
                         "light to dark with maturity (they nearly coincide; τ = 0.123, excluded from Figure 4, is shown for completeness), "
                         "each standardised by its own mean and s.d.")
    assert "(clipped mass at most 7.51×10⁻⁴)" in rl and "≤" not in rl
    assert "(5/50/95% quantile skewness −0.55 realised, −0.17 to −0.15 implied)" in rl
    assert "the realised window runs 4.4 months past the longest expiry (21 Jun 2002)" in rl
    assert "every close more than one s.d. below the mean falls after it, and closes up to that expiry give −0.27." in rl
    assert "Standardisation hides the realised 45% fall" in rl and "(lag-1 0.993)" in rl
    assert "depends on the extrapolated lower tail at every maturity (τ = 0.871: −0.42 on the full support, −0.08 within its quoted strikes)." in rl
    assert "3.4" not in rl and "supporting table" not in rl and "recovered" not in rl
    # Figure A1 (unchanged by R3)
    assert "(within 0.037 index points of the fine-grid truth), plus independent Gaussian implied-volatility noise (unrounded)" in sy
    assert "(b) is the pre-specified realisation (seed 1), which happens to give the largest finite-difference error of the 10 cases " \
           "at this level (631%; median 269%); NN 0.88% (median 0.93%); triangles: 41 off-scale values." in sy
    assert "(bars: min–max over 5 maturities × 2 seeds)" in sy
    assert "(0.19% against 1.08%; stencil truncation error) but degrade with noise (111%, 269%, 825%; 77, 138 and 188 of 414 values negative)" in sy
    assert "The NN stays at 0.93–1.63% median (worst 3.55%)" in sy
    assert "(τ = 0.123: up to 13.2% of points, negative mass up to 1.3×10⁻³)" in sy
    # Figure A2 ("grid minimum": the smallest value on the step grid, not an optimum)
    assert "−1.97 (h ≤ 1, 4 points) and +1.90 (h ≥ 200, 3 points)" in ex
    assert ("The smallest difference on the step grid, 1.5×10⁻⁴, is at h = 50 (vertical line), which is also the at-the-money strike "
            "spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation") in ex
    assert "so the spikes of Figure 1(b) come from the prices, not from finite differencing as such." in ex
    assert "Figure 4's digital probability uses a first difference of the network prices." in ex
    assert "optimum" not in ex and "h*" not in ex
    # the two-decimal ranges are the registry's bounds-safe values
    assert nums["PFRealisedQskewImpliedLo"]["plain"] == "−0.17" and nums["PFBsbQskewRecAccMin"]["plain"] == "−0.17"
    assert "paired excess" not in " ".join(caps.values()).lower()
    # revision R3: one name for the density in every caption
    for key, text in caps.items():
        low = text.lower()
        assert "recovered density" not in low and "price-curvature" not in low and "network density" not in low, key


def test_conditional_caption_claims_follow_the_data(caps, metas, nums):
    """A claim that holds only while a figure agent's boolean is true is tested twice: the caption must carry the claim
    exactly when the boolean is true, and the boolean must be true (the test fails if it ever becomes false)."""
    dax, bsb, real, ext = metas["dax_rawfd"], metas["bsbench"], metas["realised"], metas["extraction_check"]
    # F1: "widest quoted strike range" and "lowest price misfit of the five maturities"
    assert dax["rep_is_widest_quoted_range"] is True and dax["rmse_rep_is_lowest"] is True
    assert ("widest quoted strike range and lowest price misfit of the five maturities" in caps["dax_rawfd"]) == \
        (dax["rep_is_widest_quoted_range"] and dax["rmse_rep_is_lowest"])
    widths = [p["quoted_width"] for p in dax["per_tau"]]                      # recomputed, independent of the boolean
    assert widths.index(max(widths)) == dax["i_rep"] and dax["tau_rep"] == 0.373 and widths.count(max(widths)) == 1
    rmses = [p["nn_price_rmse"] for p in dax["per_tau"]]
    assert rmses.index(min(rmses)) == dax["i_rep"] and abs(min(rmses) - dax["rep"]["nn_price_rmse"]) < 1e-12
    # F1 (R3): the K range of the static-arbitrage statement belongs to THIS maturity: negative only far below the quoted strikes
    sa = metas["ivsmile"]["static_arbitrage"]
    sa_rep = sa["per_tau"][dax["i_rep"]]
    assert sa_rep["all_neg_outside_quoted"] is True and sa_rep["n_neg_inside_quoted"] == 0 and sa_rep["q_min"] < 0
    assert sa_rep["K_neg_hi_r10"] < sa_rep["lowest_quote"] and sa_rep["gap_neg_hi_to_lowest_quote"] > 1000          # "far below"
    assert ("far below them (K ≈ 540–1990) its implied distribution function dips slightly below zero" in caps["dax_rawfd"]) == \
        (sa_rep["all_neg_outside_quoted"] and sa_rep["K_neg_hi_r10"] < sa_rep["lowest_quote"])
    assert (nums["PFIvsArbKloC"]["value"], nums["PFIvsArbKhiC"]["value"]) == (sa_rep["K_neg_lo_r10"], sa_rep["K_neg_hi_r10"]) == (540.0, 1990.0)
    # F3 (R3): "at every maturity ... slightly negative below the quoted strikes": recomputed over all five maturities
    neg_every = all(q["n_neg"] > 0 and q["q_min"] < 0 and q["all_neg_outside_quoted"] and q["n_neg_inside_quoted"] == 0
                    and q["K_neg_hi"] < q["lowest_quote"] for q in sa["per_tau"])
    assert neg_every and len(sa["per_tau"]) == 5 and sa["all_neg_outside_quoted"] is True
    assert ("at every maturity the network's implied distribution function 1+e^(rτ)∂C_NN/∂K is slightly negative below the quoted strikes"
            in caps["ivsmile"]) == neg_every
    # ... but "far below the quotes" is NOT supported at every maturity: at tau = 0.123 the negative region ends only 351 points below the
    # lowest quote (over 1600 at the other four), so the F3 caption must not say "far" (it is true of the F1 maturity, tau = 0.373, alone)
    gaps = [q["gap_neg_hi_to_lowest_quote"] for q in sa["per_tau"]]
    assert min(gaps) == gaps[0] and 350 < gaps[0] < 352 and min(gaps[1:]) > 1600 and min(gaps) < 1000
    assert "far below the quotes" not in caps["ivsmile"] and ("far below" in caps["ivsmile"]) == (min(gaps) > 1000)
    assert max(q["q_min"] for q in sa["per_tau"]) < -2e-4 and min(q["q_min"] for q in sa["per_tau"]) > -3.0e-4 - 1e-12      # "down to -3.0e-4"
    # F3/F4: "33-99% below the market" contains the true range of the shortfall from K = 7200
    sh = metas["ivsmile"]["upside_shortfall"]["per_tau"][0]
    assert nums["PFIvsShortRelMinC"]["displayed_le_value"] and nums["PFIvsShortRelMaxC"]["displayed_ge_value"]
    assert (nums["PFIvsShortRelMinC"]["plain"], nums["PFIvsShortRelMaxC"]["plain"]) == ("33", "99")
    assert 33.0 <= sh["rel_shortfall_pct_min"] and sh["rel_shortfall_pct_max"] <= 99.0 and bsb["panel_a"]["shortfall_pct_floor"] == 33
    # F2 (R3): "resolved over 25% of the plotted strikes, though within single-run variability", recomputed from the arrays
    import numpy as np
    from paper_figures import data_io
    sc = metas["selfconsistency"]
    arr_sc, _ = data_io.load_data("selfconsistency")
    K, gA, gM, gSd = (np.asarray(arr_sc[k], float) for k in ("a_K", "a_gA", "a_gB_mean", "a_gB_sd"))
    xlim, n_runs = sc["panel_a"]["xlim"], sc["provenance"]["n_runs"]
    win = (K >= xlim[0]) & (K <= xlim[1])
    gap = np.abs(gA - gM)
    frac_dark = 100.0 * float(np.mean((gap > 2.0 * gSd / np.sqrt(n_runs))[win]))             # leaves the dark (+-2 s.e.) band
    frac_light = 100.0 * float(np.mean((gap > 2.0 * gSd)[win]))                                # leaves the light (+-2 s.d.) band
    assert abs(frac_dark - sc["panel_a"]["frac_outside_band_pct"]) < 1e-9 and frac_dark > 25.0 and frac_light == 0.0
    resolved_by_mean, within_single_run = frac_dark > 25.0, frac_light == 0.0
    assert ("it is resolved over 25% of the plotted strikes, though within single-run variability" in caps["selfconsistency"]) == \
        (resolved_by_mean and within_single_run)
    assert nums["PFSelfFracOutsidePct"]["bound"] == "lower" and nums["PFSelfFracOutsidePct"]["plain"] == "25"
    assert 100.0 * float(gap[win].max() / gA.max()) < 0.79 == float(nums["PFXSelfMaxGapMeanPct"]["plain"])           # "at most 0.79% of the peak"
    # F2 (R3): "suggests a small systematic difference at every maturity" needs the pooled KS above the scaled reference everywhere
    agg = sc["derived"]["aggregate"]
    assert agg["pooled_over_scaled_q95_min"] > 1.0
    assert ("pooling all 640,000 paths suggests a small systematic difference at every maturity" in caps["selfconsistency"]) == \
        (agg["pooled_over_scaled_q95_min"] > 1.0)
    # F4: the sign of the quotes' own first-difference skewness at EVERY accepted maturity (as upper bounds at tau = 0.2 and 0.871)
    # rests on three booleans of figC; the test fails if any of them is false (or missing)
    qq = bsb["quote_qskew"]
    assert "negative_all_accepted_incl_upper_bounds" in qq, "figC's boolean quote_qskew.negative_all_accepted_incl_upper_bounds is missing"
    assert bsb["quote_qskew_negative_all_defined_ge_0373"] is True
    assert qq["negative_ge_0373_incl_upper_bounds"] is True
    assert qq["negative_all_accepted_incl_upper_bounds"] is True and qq["negative_incl_upper_bound_by_accepted_tau"] == [True] * 4
    assert qq["accepted_taus"] == bsb["acceptance"]["accepted_taus"] == [0.2, 0.373, 0.603, 0.871]
    allb = bsb["quote_qskew_negative_all_defined_ge_0373"] and qq["negative_ge_0373_incl_upper_bounds"] \
        and qq["negative_all_accepted_incl_upper_bounds"]
    assert ("first differences of the quotes confirm the negative sign at every accepted maturity" in caps["bsbench"]) == allb
    assert "at τ = 0.373–0.871" not in caps["bsbench"]
    q = [p["quote_qskew"] for p in bsb["per_tau"]]                            # independent check of the booleans
    assert q[2]["defined"] and q[3]["defined"] and q[2]["hi_bound"] < 0 and q[3]["hi_bound"] < 0 and q[2]["skew"] < 0 and q[3]["skew"] < 0
    assert not q[4]["defined"] and q[4]["skew_ub_bound"] < 0 and q[4]["hi_ub_bound"] < 0
    assert not q[1]["defined"] and q[1]["skew_ub_bound"] < 0 and q[1]["hi_ub_bound"] < 0                  # tau = 0.2: upper bounds
    assert bsb["quote_qskew"]["defined_taus_ge_0373"] == [0.373, 0.603] and bsb["quote_qskew"]["undefined_taus_ge_0373"] == [0.871]
    assert nums["PFBsbQskewQuoteHiUbB"]["value"] < 0 and nums["PFBsbQskewQuoteHiUbE"]["value"] < 0
    # F4 (R3): "The brackets alone show it; the NN lies within 0.2 percentage points of them" (figC's brackets of Q(S_T < 0.8 F_T))
    qs = bsb["quote_bracket_summary"]
    assert qs["quotes_exceed_bs_inside_accepted"] is True and bsb["quotes_exceed_bs_inside_accepted"] is True      # figC's boolean
    assert qs["inside_accepted_taus"] == [0.373, 0.603, 0.871] and qs["upper_bound_taus"] == [0.2]
    assert ("The brackets alone show it" in caps["bsbench"]) == qs["quotes_exceed_bs_inside_accepted"]
    bq = [p["quote_bracket"] for p in bsb["per_tau"]]
    assert all(b["monotone"] is True for b in bq if b["kind"] == "bracket")                                   # the monotone-CDF assumption holds
    from paper_figures import data_io as _dio                                                                 # recompute every bracket from the quotes
    qa, _ = _dio.load_data("ivsmile")
    outside = []
    for i, tau in enumerate(M.TAUS):
        sel = qa["q_tau"] == tau
        k, pr = qa["q_K"][sel], qa["q_P"][sel]
        o = np.argsort(k)
        k, pr = k[o], pr[o]
        mid, qj = 0.5 * (k[1:] + k[:-1]), 1.0 + np.exp(M.R * tau) * np.diff(pr) / np.diff(k)
        kstar = 0.8 * bsb["per_tau"][i]["F"]
        b = bq[i]
        if kstar < mid[0]:                                                                                     # below the first midpoint
            assert b["kind"] == "upper_bound" and abs(b["Q_ub_pct"] - 100.0 * qj[0]) < 1e-9 and b["m_b"] == mid[0], tau
            assert bsb["per_tau"][i]["Q_rec_pct"] < b["Q_ub_pct"] and bsb["per_tau"][i]["Q_bs_pct"] < b["Q_ub_pct"]
            continue
        ia = int(np.searchsorted(mid, kstar, side="right") - 1)
        lo, hi = 100.0 * min(qj[ia], qj[ia + 1]), 100.0 * max(qj[ia], qj[ia + 1])
        assert b["kind"] == "bracket" and (b["m_a"], b["m_b"]) == (mid[ia], mid[ia + 1]), tau
        assert abs(b["Q_lo_pct"] - lo) < 1e-9 and abs(b["Q_hi_pct"] - hi) < 1e-9, tau
        nn, bs_ = bsb["per_tau"][i]["Q_rec_pct"], bsb["per_tau"][i]["Q_bs_pct"]
        dist = max(0.0, lo - nn, nn - hi)
        assert abs(dist - b["nn_outside_pp"]) < 1e-9 and abs(nn - b["nn_pct"]) < 1e-9 and abs(bs_ - b["bs_pct"]) < 1e-9
        assert (lo > bs_) == b["quotes_exceed_bs"] is True, tau                                                # the quotes alone exceed Black-Scholes
        if tau in qs["inside_accepted_taus"]:
            outside.append(dist)
        assert b["degenerate"] == (abs(lo - hi) < 1e-9), tau
    assert abs(max(outside) - qs["nn_within_bracket_tol_pp"]) < 1e-9 and max(outside) < nums["PFBsbNnOutMaxPp"]["value"] == 0.2
    assert nums["PFBsbNnOutMaxPp"]["bound"] == "upper" and nums["PFBsbNnOutMaxPp"]["displayed_ge_value"]
    assert ("the NN lies within 0.2 percentage points of them" in caps["bsbench"]) == (max(outside) <= 0.2)
    # ... the degenerate bracket at tau = 0.373 rests on collinear prices (equal increments over three consecutive strikes)
    assert bq[2]["degenerate"] is True and not any(bq[i]["degenerate"] for i in (0, 3, 4))
    sel = qa["q_tau"] == 0.373
    kk, pp = qa["q_K"][sel], qa["q_P"][sel]
    pp = pp[np.argsort(kk)]
    kk = np.sort(kk)
    ia = int(np.searchsorted(kk, bq[2]["m_a"]))
    assert abs(pp[ia - 1] - 2.0 * pp[ia] + pp[ia + 1]) <= 0.0011 and kk[ia + 1] - kk[ia] == kk[ia] - kk[ia - 1]
    # ... the margin at tau = 0.871 is small (0.10 percentage points) but far above the rounding half-width of one first difference
    assert abs(bq[4]["Q_lo_pct"] - bq[4]["bs_pct"] - 0.10) < 0.005 and bq[4]["Q_lo_pct"] - bq[4]["bs_pct"] > 50 * bq[4]["rounding_halfwidth_pp"]
    assert nums["PFBsbBrRoundMax"]["bound"] == "upper" and bq[1]["rounding_halfwidth"] <= qs["rounding_halfwidth_max_bound"] == 1.1e-5
    # F4 (R3): at tau = 0.123 (excluded) the NN lies below its bracket, "consistent with the exclusion"
    assert bq[0]["nn_inside"] is False and bq[0]["nn_minus_lo_pp"] < 0 and bsb["acceptance"]["failed_taus"] == [0.123]
    # F4 (final): "black bars ... (at tau = 0.2 an upper bound; grey: the excluded tau = 0.123)": the renderer draws the bracket of an
    # excluded maturity in the grey of ROLE["zero"] and the accepted ones in black, and only tau = 0.2 has an upper bound alone
    from paper_figures import style as S_
    rsrc = open(os.path.join(M.PF, "render", "bsbench.py"), encoding="utf-8").read()
    grey = S_.ROLE["zero"]["color"].lstrip("#")
    assert re.search(r'colour = "k" if ok else S\.ROLE\["zero"\]\["color"\]', rsrc) and grey[0:2] == grey[2:4] == grey[4:6]
    assert ("(at τ = 0.2 an upper bound; grey: the excluded τ = 0.123)" in caps["bsbench"]) == \
        (bsb["acceptance"]["failed_taus"] == [0.123] and [b["kind"] for b in bq] == ["bracket", "upper_bound", "bracket", "bracket", "bracket"])
    # F4: "Among accepted maturities whose threshold lies inside the quotes, the excess is clearest at intermediate ones"
    assert "Among accepted maturities whose threshold lies inside the quotes, the excess is clearest at intermediate ones" in caps["bsbench"]
    kstar = [p["K_star"] for p in bsb["per_tau"]]
    klo = [p["K_lo"] for p in real["per_tau"]]
    khi = [p["K_hi"] for p in real["per_tau"]]
    assert [klo[i] <= kstar[i] <= khi[i] for i in range(5)] == [True, False, True, True, True]     # tau = 0.2 is the extrapolation
    assert kstar[1] < klo[1] and abs(bsb["footnote"]["gap_below_lowest"] - (klo[1] - kstar[1])) < 1e-9 and klo[1] - kstar[1] < bsb["footnote"]["margin"]
    # the vol-point equivalents behind "clearest": 3.5 and 1.5 at the intermediate maturities against 0.4 at 0.871; tau = 0.2: 10.6
    eq = [p.get("excess_equiv_vol_vp") for p in bsb["per_tau"]]
    assert [round(e, 1) for e in eq[1:]] == [10.6, 3.5, 1.5, 0.4] and eq[3] < eq[2] < eq[1]
    assert round(eq[2], 1) > 3 * round(eq[4], 1) and round(eq[3], 1) > 3 * round(eq[4], 1)
    # F5 (R3): "they nearly coincide" -- the five standardised NN densities, recomputed from the arrays on the plotted window
    import itertools
    ar = np.load(os.path.join(M.DATA_DIR, "realised.npz"))
    grid = np.linspace(float(ar["kde_z"][0]), float(ar["kde_z"][-1]), 2001)
    g5 = np.array([np.interp(grid, ar["z"][j], ar["g"][j], left=np.nan, right=np.nan) for j in range(5)])
    peak = float(np.nanmax(g5))
    pair = max(float(np.nanmax(np.abs(g5[a] - g5[b]))) for a, b in itertools.combinations(range(5), 2)) / peak
    gauss = min(float(np.nanmax(np.abs(g5[j] - np.interp(grid, ar["kde_z"], ar["gauss_ref"])))) for j in range(5)) / peak
    nearly = pair <= 0.10 and pair <= 0.5 * gauss                    # within 10% of the peak, and at most half the distance to N(0,1)
    assert nearly and 0.05 < pair < 0.06 and 0.14 < gauss < 0.15      # measured: 5.6% of the peak against 14.5% for the closest to N(0,1)
    assert ("(they nearly coincide;" in caps["realised"]) == nearly
    assert abs(100 * pair - MF.real_coincide_pct(MF.Ctx())) < 1e-9 and MF.CALCS["real_coincide_pct_ub"](MF.Ctx()) == "5.7"
    assert MF.CALCS["real_gauss_pct_lb"](MF.Ctx()) == "14.5" and 100 * pair <= 5.7 and 100 * gauss >= 14.5
    assert "excluded from Figure 4, is shown for completeness" in caps["realised"] and bsb["acceptance"]["failed_taus"] == [real["per_tau"][0]["tau"]]
    # F5: "every close more than one s.d. below the mean falls after it" and "at every maturity"
    al = real["aligned"]
    assert al["all_zlow_after_expiry"] is True and al["n_zlow_after_expiry"] == al["n_zlow_full"] == 67
    assert ("every close more than one s.d. below the mean falls after it" in caps["realised"]) == al["all_zlow_after_expiry"]
    assert nums["PFRealisedZlowAfterN"]["value"] == nums["PFRealisedZlowN"]["value"]
    assert real["derived"]["moment_skew_extrapolation_dependent_all"] is True
    assert ("depends on the extrapolated lower tail at every maturity" in caps["realised"]) == \
        real["derived"]["moment_skew_extrapolation_dependent_all"]
    gaps = [abs(p["skew_moment"] - p["skew_trunc_quoted"]) for p in real["per_tau"]]                  # independent recomputation
    assert min(gaps) >= real["derived"]["moment_skew_extrapolation_threshold"] == 0.1 and abs(min(gaps) - 0.1997) < 1e-4
    assert real["derived"]["window_exceeds_longest_maturity"] is True
    assert al["months_past_expiry"] == 4.4 and al["expiry_date"] == "2002-06-21" and al["expiry_tau"] == 0.871
    # A2 (R3): the vertical line is the GRID MINIMUM and, by the data, the at-the-money strike spacing of the quotes
    ex_arr, _ = data_io.load_data("extraction_check")
    assert float(ex_arr["hs"][int(np.argmin(ex_arr["overall_mean"]))]) == ext["h_star"] == 50.0           # smallest value of the mean curve on the grid
    assert ext["atm_spacing_equals_h_star"] is True and ext["atm_spacing"] == ext["h_star"] == 50
    assert ("which is also the at-the-money strike spacing of the quotes" in caps["extraction_check"]) == ext["atm_spacing_equals_h_star"]
    assert nums["PFExtAtmSpacing"]["value"] == nums["PFExtHStar"]["value"]


def test_caption_claims_about_counts_and_signs_hold_in_the_data(metas, nums):
    dax, ivs, sc, sy = metas["dax_rawfd"], metas["ivsmile"], metas["selfconsistency"], metas["synth_benchmark"]["caption"]
    # F1: none of the 36 negative raw second differences exceeds the bound; the NN density is non-negative inside the quotes
    assert dax["pooled"]["n_neg_raw"] == 36 and dax["pooled"]["round"]["n_neg_beyond"] == 0 and nums["PFDaxNegBeyond"]["value"] == 0
    assert dax["pooled"]["nn_neg_quoted"] == 0 == dax["pooled"]["nn_neg_trained"] and dax["pooled"]["nn_neg_extrapolated"] > 0
    run = dax["rep"]["longest_run_within"]
    assert run["n_quotes_collinear"] == 8 and run["n_exact_zero"] == 0 and run["max_dev_from_line"] < dax["eps"]["round"]
    # F2: the per-run statements (15 and 7 of 16 above the 95th percentile; none resolved per run at tau >= 0.373)
    pt = sc["per_tau"]
    assert [pt[0]["n_above_q95"], pt[1]["n_above_q95"]] == [15, 7] and pt[0]["n_runs"] == 16
    assert pt[0]["welch_t"] > 2 and pt[1]["welch_t"] > 2 and all(p["welch_t"] < 2 for p in pt[2:])
    assert all(p["n_above_ref_max"] <= 2 for p in pt[2:]) and [p["n_above_ref_max"] for p in pt] == [11, 1, 1, 1, 2]
    assert pt[1]["n_above_q95"] < pt[0]["n_above_q95"] and pt[1]["welch_t"] < pt[0]["welch_t"]          # "less so at 0.200"
    assert sc["ladder"]["refinement_factor"] == 8 and sc["ladder"]["margin_min_sd"] > 0 and sc["ladder"]["tau"] == 0.123
    agg = sc["derived"]["aggregate"]
    assert agg["pooled_over_scaled_q95_min"] > 1.0                                                      # pooled differences indicated
    ratios = [p["ks_pooled"] / (p["floor_q95"] / math.sqrt(p["n_runs"])) for p in pt]                  # recomputed, orientation only
    assert abs(min(ratios) - agg["pooled_over_scaled_q95_min"]) < 1e-9 and abs(max(ratios) - agg["pooled_over_scaled_q95_max"]) < 1e-9
    assert (round(min(ratios), 1), round(max(ratios), 1)) == (1.2, 3.2) and nums["PFSelfPooledRatioMin"]["plain"] == "1.2"
    assert nums["PFSelfPooledRatioMax"]["plain"] == "3.2" and nums["PFSelfAboveRefThree"]["value"] == pt[2]["n_above_q95"] == 4
    # "Single runs do not clearly resolve a difference at tau >= 0.373": 4 of 16 runs above the interpolated 95th percentile at
    # tau = 0.373 is not significant (a new draw exceeds the q95 of 16 reference values, interpolated between the two largest,
    # with probability about 1.75/17), and the Welch t of the run means is below 2 -- so no significance is ever claimed
    p_chance = (16 + 1 - (0.95 * 15 + 1)) / 17
    p_tail = sum(math.comb(16, k) * p_chance ** k * (1 - p_chance) ** (16 - k) for k in range(4, 17))
    assert 0.09 < p_chance < 0.11 and p_tail > 0.05 and max(p["welch_t"] for p in pt[2:]) < 2
    assert agg["pooled_ks_min"] > 4 * agg["clip_cdf_shift_max_up"] and agg["clip_cdf_shift_max_up"] == 3.5e-4
    assert sc["panel_a"]["frac_outside_band_pct"] > 25.0 and sc["panel_a"]["max_gap_mean_pct"] < 0.79
    assert sc["panel_a"]["frac_outside_sd_band_pct"] == 0.0                                            # inside the light band throughout
    assert sc["provenance"]["antithetic"] is True and sc["provenance"]["M"] == 40000 and sc["provenance"]["n_runs"] == 16
    # F3: the opposite sign at tau = 0.123, and the far-left negativity lies beyond the quotes
    assert ivs["claims"]["upside_error_opposite_sign_at_0123"] and ivs["upside_shortfall"]["far_up_0123"]["all_nn_above_market"]
    arb = ivs["static_arbitrage"]["per_tau"][0]
    assert arb["K_neg_hi_r100"] == 3400 and arb["K_neg_hi_r100"] < ivs["static_arbitrage"]["per_tau"][0]["lowest_quote"]
    assert ivs["static_arbitrage"]["all_neg_outside_quoted"] is True and ivs["static_arbitrage"]["q_min_all_tau"] == 0.123
    short = ivs["upside_shortfall"]["per_tau"]
    assert [short[0]["K_s"], short[1]["K_s"]] == [7200.0, 8400.0] and short[0]["rel_shortfall_pct_min"] >= 30 and short[1]["tau"] == 0.871
    # A1: the (b) panel is the largest of the ten cases; NN negativity occurs at tau = 0.123 only
    assert sy["noisy"]["fd_rank_in_pool"] == sy["n_cases"] == 10 and sy["nn_neg_taus"] == [0.123]
    assert abs(sy["nn_median_pct"][2] - 0.93) < 0.005 and abs(sy["noisy"]["nn_rel_L1_pct"] - 0.88) < 0.005
    assert max(sy["nn_max_pct"]) == sy["nn_max_pct"][3]                                                 # "worst 3.55%" is the 1.0 level


def test_no_paired_excess_anywhere():
    for path in (CAPTIONS_TEX, BOOKLET_TEX, TEMPLATE, FIGURES_MD):
        if os.path.isfile(path):
            assert "paired excess" not in open(path, encoding="utf-8").read().lower(), path


# ============================================================ claims made in FIGURES.md prose ====
def test_prose_relations_hold_in_the_data(metas, nums):
    # F1: the sensitivity ratio is the largest at tau = 0.373 and the other maturities span D..B
    ratios = [r["ratio"] for r in metas["dax_rawfd"]["sensitivity"]["per_tau"]]
    assert ratios[2] == metas["dax_rawfd"]["sensitivity"]["rep"]["ratio"] == max(ratios)
    others = ratios[:2] + ratios[3:]
    assert min(others) == ratios[3] and max(others) == ratios[1]
    assert (nums["PFDaxSensRatioD"]["plain"], nums["PFDaxSensRatioB"]["plain"]) == ("0.46", "1.02")
    # F2: mean KS inside the reference box at 0.373, 0.603, 0.871; at the upper edge at 0.200; above at 0.123
    pt = metas["selfconsistency"]["per_tau"]
    for i in (2, 3, 4):
        assert pt[i]["floor_median"] < pt[i]["ks_mean"] < pt[i]["floor_q95"]
    assert abs(pt[1]["ks_mean"] - pt[1]["floor_q95"]) < 0.03 * pt[1]["floor_q95"]
    assert pt[0]["ks_mean"] > pt[0]["floor_q95"] and pt[0]["n_above_q95"] == 15
    assert min(p["ks_mean"] for p in pt) == pt[4]["ks_mean"] and max(p["ks_mean"] for p in pt) == pt[0]["ks_mean"]
    # F3: the largest density-minus-NN gap in vol points sits at tau = 0.123, K = 4100
    iv = metas["ivsmile"]
    assert iv["overall"]["max_abs_dens_nn_vp"] == iv["per_tau"][0]["max_abs_dens_nn_vp"]
    assert iv["itm_summary"]["K_first"] == 4100.0 and iv["overall"]["n_undefined"] == 3
    assert iv["per_tau"][0]["up"]["mean"] > 0 and all(iv["per_tau"][i]["up"]["mean"] < 0 for i in (1, 2, 3, 4))
    assert iv["claims"]["in_sample"] and iv["claims"]["upside_error_opposite_sign_at_0123"]
    # F4: accepted maturities, the most negative recovered skewness, the support margin, derivative steps
    bs = metas["bsbench"]
    assert bs["acceptance"]["accepted_taus"] == [0.2, 0.373, 0.603, 0.871] and bs["acceptance"]["failed_taus"] == [0.123]
    skew = [p["qskew_rec"] for p in bs["per_tau"]]
    assert skew.index(min(skew)) == 1 and max(skew) == skew[4] and all(s < 0 for s in skew)
    assert all(p["qskew_bs"] > 0 for p in bs["per_tau"])
    gap = metas["realised"]["per_tau"][1]["q05_minus_K_lo"]
    assert -M.SUPPORT_MARGIN < gap < 0
    assert bs["constants"]["fd_steps"] == [5.0, 10.0, 20.0] and bs["constants"]["fd_primary"] == 10.0
    assert bs["constants"]["alpha"] == 0.8 and bs["constants"]["support_margin"] == 250.0
    assert bs["pooled"]["fd_spread_max_tau"] == 0.603 and bs["pooled"]["fd_failures_brief_tol"] == [0.603]
    tol = bs["derived"]["checks"]["fd_tol_brief"]
    assert [p["fd_spread"] < tol for p in bs["per_tau"]] == [True, True, True, False, True]
    assert bs["pooled"]["fd_spread_max"] == bs["per_tau"][3]["fd_spread"] and bs["pooled"]["fd_spread_max"] > tol
    assert all(abs(p["F_digital_h10"] - p["F_digital_h20"]) <= 1e-5 for p in bs["per_tau"])
    assert max(abs(p["F_digital_h5"] - p["F_digital_h10"]) for p in bs["per_tau"]) == bs["pooled"]["fd_spread_max"]
    assert all(abs(p["F_digital_h5"] - p["F_digital_h10"]) >= abs(p["F_digital_h10"] - p["F_digital_h20"]) or i in (1, 2)
               for i, p in enumerate(bs["per_tau"]))
    assert bs["per_tau"][0]["acc"]["nearest_K"] == 4600.0 and bs["per_tau"][0]["acc"]["abs_iv_err_vp"] > 3.0
    # F5 / A1 / A2
    re_ = metas["realised"]
    assert re_["realised"]["n"] == 316 and re_["realised"]["start"] == "2001-08-07" and re_["realised"]["end"] == "2002-11-01"
    assert re_["derived"]["skew_moment_hi"] == re_["per_tau"][4]["skew_moment"]
    assert re_["per_tau"][4]["K_lo"] == 3600.0 and re_["per_tau"][4]["K_hi"] == 9000.0
    sy = metas["synth_benchmark"]["caption"]
    assert sy["n_cases"] == sy["n_maturities"] * sy["n_seeds"] == 10 and 4 * sy["n_cases"] == 40
    assert sy["noisy"]["fd_rank_in_pool"] == sy["n_cases"] and sy["noisy"]["seed"] == 1
    assert sy["fd_neg_total"] == 414 and sy["noise_vol_pts"] == [0.0, 0.1, 0.3, 1.0]
    ex = metas["extraction_check"]["slopes"]
    assert (ex["round"]["h_hi"], ex["trunc"]["h_lo"]) == (1.0, 200.0) and (ex["round"]["n_points"], ex["trunc"]["n_points"]) == (4, 3)


def test_figure_4_panel_a_claims_hold_in_the_arrays(metas):
    """Higher peak, mode above the forward, heavier left tail below the first crossing x = -0.26."""
    import numpy as np
    from paper_figures import data_io
    arrays, meta = data_io.load_data("bsbench")
    x, g_rec, g_bs = arrays["a_x"], arrays["a_g_rec"], arrays["a_g_bs"]
    assert g_rec.max() > g_bs.max()
    assert x[np.argmax(g_rec)] > 0.0                                    # the mode of the recovered density is above F
    cross = meta["panel_a"]["crossings_x"][0]
    assert round(cross, 2) == -0.26
    left = x < cross - 1e-9
    assert left.any() and (g_rec[left] > g_bs[left]).all()              # heavier left tail below the crossing
    assert (g_rec[(x > cross) & (x < -0.1)] < g_bs[(x > cross) & (x < -0.1)]).all()


# ===================================================================================== booklet ====
def test_booklet_tex_structure():
    s = open(BOOKLET_TEX, encoding="utf-8").read()
    assert "\\pdfinfoomitdate=1" in s and "\\pdftrailerid{}" in s and "\\pdfsuppressptexinfo=-1" in s
    assert s.index("\\pdfinfoomitdate") < s.index("\\documentclass")
    assert "\\input{out/paper_numbers.tex}" in s and "\\input{captions.tex}" in s
    assert "{\\large\\bfseries Figures and captions in paper order}" in s and "\\section*{Appendix}" in s
    assert "/Title (Figures and captions in paper order)" in s
    body = "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("%"))          # without comments
    assert "Forward-density" not in body and "Main Figures" not in body and "all numbers from" not in body
    assert "\\PFfignote" not in s                                     # no file-name notes under the figures
    assert s.count("\\footnotesize") == 7                            # only the seven captions are set smaller
    # between the title and the first figure there is nothing but comments (no header paragraph)
    assert re.search(r"Figures and captions in paper order\}\\par\\vspace\{4pt\}\s*(?:%[^\n]*\s*)*\\begin\{figure\}", s)
    assert "\\renewcommand{\\thefigure}{A\\arabic{figure}}" in s
    assert s.index("\\section*{Appendix}") < s.index("\\setcounter{figure}{0}") < s.index("\\renewcommand{\\thefigure}")
    order = [re.search(r"out/pdf/([A-Za-z0-9_]+)\.pdf", m).group(1)
             for m in re.findall(r"\\includegraphics[^\n]*", s)]
    assert order == [f["out_stem"] for f in M.FIGURES]
    caps = re.findall(r"\\caption\{\\(PFcap[A-Za-z]+)\}\\label\{(fig:[a-z]+)\}", s)
    assert caps == [(m, label) for m, label, _ in C.CAPTION_MACROS.values()]
    assert s.count("\\begin{figure}") == 7 == s.count("\\end{figure}")
    inch = lambda f: "\\linewidth" if f["width"] == "double" else "\\PFcolwidth"        # noqa: E731
    for f, inc in zip(M.FIGURES, re.findall(r"\\includegraphics\[width=([^\]]+)\]", s)):
        assert inc == inch(f), f["key"]
    assert "\\newcommand{\\PFcolwidth}{3.4in}" in s
    defined = set(re.findall(r"\\newcommand\{\\(PF[A-Za-z]+)\}", s))
    used = set(re.findall(r"\\(PF[A-Za-z]+)", s)) - defined
    nums_tex = N.render_tex(N.make())
    cap_src = open(CAPTIONS_TEX, encoding="utf-8").read()
    known = set(re.findall(r"\\newcommand\{\\(PF[A-Za-z]+)\}", nums_tex + cap_src))
    assert used <= known, sorted(used - known)


def _tex_env(tmp):
    return dict(os.environ, SOURCE_DATE_EPOCH="0", TZ="UTC", LC_ALL="C", TEXINPUTS=f"{tmp}:")


def _mini_tree(tmp_path):
    """A scratch copy of booklet.tex + captions.tex + fresh numbers + the figure PDFs."""
    pdfs = [os.path.join(M.OUT_PDF, f["out_stem"] + ".pdf") for f in M.FIGURES]
    if not all(os.path.isfile(p) for p in pdfs):
        pytest.skip("figure PDFs not built (python -m paper_figures.build_all)")
    root = tmp_path / "tree"
    (root / "out" / "pdf").mkdir(parents=True)
    for p in pdfs:
        shutil.copy(p, root / "out" / "pdf")
    shutil.copy(BOOKLET_TEX, root)
    shutil.copy(CAPTIONS_TEX, root)
    N.write(out_dir=str(root / "out"))
    return root


def _pdflatex(root, outdir):
    os.makedirs(outdir, exist_ok=True)
    cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={outdir}",
           "-jobname=forward_density_figures", "booklet.tex"]
    for _ in range(2):
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=_tex_env(root))
        assert proc.returncode == 0, proc.stdout[-1500:]
    return os.path.join(outdir, "forward_density_figures.pdf"), os.path.join(outdir, "forward_density_figures.log")


@pytest.mark.skipif(not HAVE_LATEX, reason="pdflatex not installed")
def test_paper_numbers_tex_typesets_every_macro(tmp_path, macros):
    N.write(out_dir=str(tmp_path))
    lines = "\n".join(f"\\texttt{{{m['macro'][2:]}}}: \\{m['macro']}\\par" for m in macros)
    (tmp_path / "all.tex").write_text(
        "\\documentclass{article}\n\\usepackage{amsmath}\n\\input{paper_numbers.tex}\n\\begin{document}\n"
        + lines + "\n\\end{document}\n")
    proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "all.tex"], cwd=tmp_path,
                          capture_output=True, text=True, env=dict(os.environ, SOURCE_DATE_EPOCH="0"))
    assert proc.returncode == 0, proc.stdout[-1500:]
    assert "Undefined control sequence" not in proc.stdout


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
def test_booklet_builds_deterministically_with_the_required_content(tmp_path, caps):
    root = _mini_tree(tmp_path)
    pdf1, log1 = _pdflatex(root, str(tmp_path / "b1"))
    pdf2, _ = _pdflatex(root, str(tmp_path / "b2"))
    assert open(pdf1, "rb").read() == open(pdf2, "rb").read()               # byte-identical
    raw = open(pdf1, "rb").read()
    assert b"/CreationDate" not in raw and b"/ModDate" not in raw and b"/ID" not in raw and b"PTEX" not in raw
    log = open(log1, encoding="utf-8", errors="replace").read()
    assert "Overfull" not in log and "Underfull" not in log and "undefined" not in log.lower().replace("undefined control", "")
    info = subprocess.run(["pdfinfo", pdf1], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    assert pages == 4 and "A4" in info and "Title:           Figures and captions in paper order" in info      # two figures per page (R3: captions up to 225 words)
    text = subprocess.run(["pdftotext", "-layout", pdf1, "-"], capture_output=True, text=True).stdout
    flat = norm(text)
    assert "Figures and captions in paper order" in flat and "Appendix" in flat
    assert "Forward-density" not in flat and "all numbers from" not in flat and "paper_numbers" not in flat
    assert "double column" not in flat and "natural size" not in flat      # the per-figure notes are gone
    for f in M.FIGURES:
        assert f["out_stem"].replace("_", "\\_") not in flat and f["out_stem"] + ".pdf" not in flat
    for label in ("Figure 1:", "Figure 2:", "Figure 3:", "Figure 4:", "Figure 5:", "Figure A1:", "Figure A2:"):
        assert label in flat, label
    # pdftotext breaks lines at hyphens ("deep-in-the-" / "money", "proba-" / "bility"): compare without white space and hyphens
    sq = lambda x: re.sub(r"[\s\-\u2010-\u2015\u00ad]+", "", x)           # noqa: E731
    assert sq(VERBATIM_IVS.split(", the network")[1]) in sq(flat)             # the required sentence is typeset in full
    # the required footnote (its math, tau and F_T, is not extractable as plain text; the rest is typeset in full)
    assert sq("which is 161 points below the lowest quoted strike") in sq(flat)
    assert sq("within the predefined 250-point support margin.") in sq(flat)
    assert sq("Figure A1 tests accuracy under i.i.d. noise") in sq(flat) and sq("a static-arbitrage violation (Figure 3)") in sq(flat)
    assert sq("The brackets alone show it") in sq(flat) and sq("within 0.2 percentage points of them") in sq(flat)      # R3: the model-free brackets
    assert sq("suggests a small systematic difference at every maturity") in sq(flat) and sq("which is also the at-the-money strike spacing") in sq(flat)
    assert sq("so the spikes of Figure 1(b) come from the prices") in sq(flat)   # \ref resolved, with the A prefix
    assert "?" not in re.findall(r"Figure\s+\S+", flat).__str__()


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
def test_committed_booklet_is_the_current_build(tmp_path):
    committed = os.path.join(M.PF, "out", "forward_density_figures.pdf")
    if not os.path.isfile(committed):
        pytest.skip("booklet not built yet")
    root = _mini_tree(tmp_path)
    fresh, _ = _pdflatex(root, str(tmp_path / "fresh"))
    assert open(committed, "rb").read() == open(fresh, "rb").read(), "out/forward_density_figures.pdf is stale: rebuild"


@pytest.mark.skipif(not HAVE_POPPLER, reason="poppler not installed")
def test_gray_proofs_are_gray_and_current(tmp_path):
    gray_dir = os.path.join(M.PF, "out", "gray")
    if not os.path.isdir(gray_dir):
        pytest.skip("gray proofs not built yet")
    from matplotlib import image as mpimg
    for f in M.FIGURES:
        stem = f["out_stem"]
        proof = os.path.join(gray_dir, stem + ".png")
        assert os.path.isfile(proof), stem
        a = mpimg.imread(proof)
        assert a.ndim in (2, 3)
        if a.ndim == 3:
            assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all(), stem
        assert abs(a.shape[1] / 150.0 - M.size(f["key"])[0]) < 0.02 and abs(a.shape[0] / 150.0 - M.size(f["key"])[1]) < 0.02
        fresh = tmp_path / (stem + ".png")
        subprocess.run(["pdftoppm", "-gray", "-r", "150", "-png", "-singlefile",
                        os.path.join(M.OUT_PDF, stem + ".pdf"), str(tmp_path / stem)], check=True)
        assert open(proof, "rb").read() == open(fresh, "rb").read(), stem


# ================================================================================== build_all ====
def test_build_all_dry_run_lists_every_step(capsys):
    assert B.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for key in KEYS:
        assert f"paper_figures.render.{key}" in out
    assert "paper_figures.make_numbers" in out and "pdflatex" in out and "pdftoppm" in out
    assert "paper_figures.make_figures_md" in out and "paper_figures.extract." not in out
    for step in ("render", "numbers", "booklet", "gray", "figures_md", "total"):
        assert re.search(rf"^\s+{step}\s+[\d.]+ s", out, flags=re.M), step      # timed, one line each


def test_build_all_dry_run_with_extract_lists_the_extractors(capsys):
    assert B.main(["--dry-run", "--extract"]) == 0
    out = capsys.readouterr().out
    for key in KEYS:
        assert f"paper_figures.extract.{key}" in out
    assert out.index("paper_figures.extract.dax_rawfd") < out.index("paper_figures.render.dax_rawfd")


def test_build_all_rejects_unknown_skip_step():
    with pytest.raises(SystemExit):
        B.main(["--skip", "nonsense"])


def test_build_all_extract_refuses_when_the_models_are_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(M.MODEL_DIRS, "nbexpk7", str(tmp_path / "no_such_models" / "nbexpk7"))
    monkeypatch.setitem(M.MODEL_DIRS, "fig1_noise_sweep", str(tmp_path / "no_such_runs"))
    with pytest.raises(B.Refusal) as exc:
        B.preflight_models()
    msg = str(exc.value)
    assert "FWD_MODELS" in msg and "FIG1_RUNS" in msg and "no_such_models" in msg and "no_such_runs" in msg
    assert "model_integrity_fig1_hpc.json" in msg and "density_sweep_20260924" in msg
    assert B.main(["--extract", "--skip", "render,numbers,booklet,gray,figures_md"]) == 2
    assert "refuses to run" in capsys.readouterr().err


def test_build_all_extract_refuses_placeholder_files(tmp_path, monkeypatch):
    runs = tmp_path / "runs" / "s0.000_seed1"
    runs.mkdir(parents=True)
    (runs / "NN_eta_final.keras").write_bytes(b"")                       # a Dropbox-placeholder-like empty file
    monkeypatch.setitem(M.MODEL_DIRS, "fig1_noise_sweep", str(tmp_path / "runs"))
    with pytest.raises(B.Refusal):
        B.preflight_models()


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
def test_build_all_check_reports_byte_identity(capsys):
    assert B.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "RESULT: byte-identical" in out
    for cat in ("out/pdf", "out/png", "data", "booklet"):
        assert re.search(rf"{re.escape(cat)}\s+A==B: yes", out), cat
    assert "A==repository: 7/7" in out and "A==repository: 14/14" in out      # the figures and data reproduce


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
def test_check_compares_text_and_page_sizes_when_pdfs_differ(tmp_path, capsys):
    """If two PDFs differ byte-wise, --check also reports whether text and page sizes agree."""
    def make_pdf(dest, text, title, size=""):
        work = tmp_path / ("w_" + os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(dest))))))
        work.mkdir(exist_ok=True)
        (work / "t.tex").write_text(
            "\\pdfinfoomitdate=1\\pdftrailerid{}\\documentclass{article}" + size + "\\pdfinfo{/Title (" + title
            + ")}\\begin{document}" + text + "\\end{document}\n")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=work, check=True,
                       capture_output=True, env=dict(os.environ, SOURCE_DATE_EPOCH="0"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(work / "t.pdf", dest)

    def trees(text_b, title_b, size_b=""):
        out = []
        for tag, text, title, size in (("a", "same words here", "title one", ""),
                                       ("b", text_b, title_b, size_b), ("r", "same words here", "title one", "")):
            adv = tmp_path / tag / "adv"
            make_pdf(str(adv / "paper_figures" / "out" / "pdf" / "x.pdf"), text, title, size)
            out.append(B.Tree(str(adv)))
        return out

    a, b, r = trees("same words here", "title two")                  # bytes differ (metadata), text and size agree
    assert B.sha256(os.path.join(a.pdf, "x.pdf")) != B.sha256(os.path.join(b.pdf, "x.pdf"))
    assert B.compare_trees(a, b, r) is False
    out = capsys.readouterr().out
    assert "A and B differ: x.pdf" in out and "extracted text identical: True; page sizes identical: True" in out
    a, b, r = trees("other words there", "title one", "\\pdfpagewidth=4in\\pdfpageheight=5in")
    B.compare_trees(a, b, r)
    assert "extracted text identical: False; page sizes identical: False" in capsys.readouterr().out


def test_hash_helpers(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    assert B.hash_dir(str(tmp_path)) == {"a.txt": B.sha256(str(tmp_path / "a.txt"))}
    assert B.hash_dir(str(tmp_path / "missing")) == {}
    assert len(B.sha256(str(tmp_path / "a.txt"))) == 64


# =================================================================================== FIGURES.md ====
@pytest.fixture(scope="module")
def figures_md():
    return MF.build()


def test_figures_md_is_up_to_date(figures_md):
    assert os.path.isfile(FIGURES_MD)
    assert open(FIGURES_MD, encoding="utf-8").read() == figures_md, "FIGURES.md is stale: python -m paper_figures.make_figures_md"


def test_figures_md_has_no_unresolved_placeholders(figures_md):
    assert "{{" not in figures_md and "}}" not in figures_md
    leftovers = set(re.findall(r"\\PF[A-Za-z]*", figures_md)) - {"\\PFxxx"} - {"\\PFcap" + s for s in SUFFIXES}
    assert not leftovers, leftovers                                  # only the documented examples are LaTeX macros


def test_figures_md_manifest_and_captions(figures_md, nums):
    caps_md = C.captions_text(nums, markdown=True)
    for f in M.FIGURES:
        stem = f["out_stem"]
        row = next(r for r in figures_md.splitlines() if r.startswith(f"| Figure {f['number']} |"))
        assert f"`out/pdf/{stem}.pdf`" in row and f"`out/png/{stem}.png`" in row and f["placement"] in row
        assert f"> {caps_md[f['key']]}" in figures_md                       # the final caption, numbers resolved
    for h in ("## 1. Manifest", "## 2. The figures", "## 3. Regeneration", "## 4. Provenance",
              "## 5. Role table and style deviations", "## 6. Old claims, captions and deck text that must be revised",
              "## 7. Limitations and out-of-scope follow-ups", "## 8. Referee findings: closure table (R2)"):
        assert h in figures_md
    assert figures_md.index("## 6. Old claims") < figures_md.index("## 7. Limitations") < figures_md.index("## 8. Referee findings")
    for key in KEYS:
        assert f"`data/{key}.json`" in figures_md and f"`tests/test_{key}.py`" in figures_md


def test_figures_md_per_figure_blocks(figures_md):
    for label in ("**Claim supported.**", "**Limitation.**", "**Proposed manuscript sentences.**", "**Establishes:**",
                  "**Does not establish:**", "**Caption (final).**"):
        assert figures_md.count(label) == 7, label
    blocks = re.split(r"\n### Figure ", figures_md.split("## 2. The figures")[1].split("## 3. Regeneration")[0])[1:]
    assert len(blocks) == 7
    for b in blocks:
        sentences = re.search(r"\*\*Proposed manuscript sentences\.\*\*\n\n((?:\d\. .*\n)+)", b)
        assert sentences and 2 <= len(sentences.group(1).strip().splitlines()) <= 4
        for part in ("Claim supported.", "Limitation."):
            sent = re.search(rf"\*\*{re.escape(part)}\*\* (.*)", b).group(1)
            assert "\n" not in sent and sent.endswith(".")
        for part in ("Establishes:", "Does not establish:"):                    # revision R2: one sentence each
            sent = re.search(rf"\*\*{re.escape(part)}\*\* (.*)", b).group(1)
            assert sent.endswith(".") and not re.search(r"\. [A-Z]", sent), (part, sent)
            assert sent.count(";") <= 1, (part, sent)


def test_figures_md_regeneration_provenance_and_no_retraining(figures_md):
    for needle in ("python -m paper_figures.build_all", "--check", "--extract", "FWD_MODELS", "FIG1_RUNS",
                   "~/LocalVolatility-experiments/density_sweep_20260924/runs", "model_integrity_fig1_hpc.json",
                   "provenance/build_env.json", "D1", "D2", "D3", "main commit 54d7de9", "online-only placeholders",
                   "no hit", "4 distinct evaluations", "re-extraction after the baseline file's path field was blanked",
                   "72f94a0754a2a07e", "dad28bf4cce30f9c", "c1d58be9b62f273d", "54c64ae49b2218d7", "unchanged",
                   "S1:", "S2:", "grey dash-dot", "black dashed", "Black-Scholes benchmark (grey dashed)"):
        assert needle in figures_md, needle
    assert "HITS" not in figures_md and "CHANGED" not in figures_md


def test_figures_md_old_claims_list_is_complete(figures_md):
    section = figures_md.split("## 6. Old claims")[1].split("## 7.")[0]
    for needle in (
            "presentation/journal_forward_density.tex", "prices are rounded to the nearest 0.01",
            "the second difference is dominated by where the rounding happens to put a kink",
            "a negative probability density", "It survives the checks that matter", "licenses reading the minimum at h = 50",
            "2.5% wider; refining 8\u00d7 closes only 35%", "KS \u2264 0.0047", "L150", "active call quotes",
            "skewness \u22120.75 (quantile-sample) conflicts with \u22120.77 (quadrature)", "\"same direction\" \u2192 sign only",
            "\"51%\"", "out_of_2sd", "old evolution figure (deck Fig 1)",
            "FORWARD_DENSITY_IV_BS.md", "upside systematically under-priced", "a tiny price miss at near-zero vega",
            "The Fig 8 caption overflows its slide", "\"Bowley\"", "Deck Fig 7/8", "support margin must be stated explicitly",
            "PUBFIG_REALISED.md", "global trained box", "g \u2248 0.07", "RAW f / linear interpolation", "Figure X",
            "137.5-1995", "docs/EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md", "approximately 200 quotes",
            "6-25% negative", "docs/DAX_ANALYSIS.md", "11-slide result", "density_validation/README.md",
            "primary evidence, main text", "pub_captions.py", "\\FDoursSkewLo",
            # the open items reported by the docs agent
            "roadmap (about line 28)", "Section 7.1", "roundoff floor", "Section 7.3", "left-skewed by a similar order of magnitude",
            # revision R3: the derivation document's Section 7.2 contradicts the caption's "not a direct measure"
            "Section 7.2", "a direct, quantitative readout of how close", "is dictated by the user",
            "a factor of about 3.4", "the deck it supports", "pub_evolution.py", "pub_extraction.py", "pub_quotes.py",
            "pub_consistency.py", "(deck numbering)", "pubfig_realised_compute.py", "RAW (unclipped) density",
            "keeps its section order (A1, 1, A2)", "negatively asymmetric", "1.5e-4 of peak on average"):
        assert needle in section, needle
    bullets = [ln for ln in section.splitlines() if ln.startswith("- ")]
    assert sum(ln.startswith("- **[open]**") for ln in bullets) == 8                  # R3: + Section 7.2 of the derivation document
    assert sum(ln.startswith("- **[fixed]**") for ln in bullets) == 1


def test_figures_md_realised_domains_and_notes(figures_md):
    sec = figures_md.split("### Figure 5:")[1].split("### Figure A1:")[0]
    assert "\u22120.420 on the full support (K = 100-15000)" in sec
    assert "\u22120.039 truncated to the trained box (3600 \u2264 K \u2264 10000)" in sec
    assert "\u22120.084 truncated to its own quoted range (3600-9000)" in sec
    assert "5% quantile lies below its lowest quote (5% quantile minus lowest quote: \u221220 points, inside the 250-point margin)" in sec
    assert "no statistical comparison is implied" in sec and "0.993" in sec
    # the per-maturity table: the column labels say "clipped", the raw column is added, tau = 0.123 raw is positive
    header = next(ln for ln in sec.splitlines() if ln.startswith("| tau |"))
    assert header.count("clipped") >= 4 and "raw (unclipped)" in header and "quantile skewness (plotted density, clipped)" in header
    assert "moment skewness, clipped, full support K = 100-15000" in header
    assert re.search(r"\| 0\.871 \| 3600-9000 \| \u22120\.148 \| \u22120\.420 \| \u22120\.039 \| \u22120\.084 \| \u22120\.38 \| 138 \|", sec)
    assert re.search(r"\| 0\.123 \| 3800-8400 \| \u22120\.161 \| \u22120\.766 \| \u22120\.589 \| \u22120\.566 \| 0\.82 \| 1222 \|", sec)
    # revision R2: "Does not establish" that the implied densities anticipated the 2002 fall
    dne = re.search(r"\*\*Does not establish:\*\* (.*)", sec).group(1)
    assert "the implied densities anticipated the 2002 fall" in dne and "as far as this figure can show" in dne
    # the horizon caveat with the aligned numbers, the discount rate, the mixture and bandwidth caveats
    for needle in ("The 221 closes up to that expiry give a 5/50/95% quantile skewness of \u22120.27", "a quartile skewness of only \u22120.02",
                   "lag-1 autocorrelation 0.968", "34% peak to trough and 26% start to end", "All 67 closes more than one standard deviation",
                   "at 4.0% the full-window quantile skewness is \u22120.556", "time-mixture of terminal densities", "Scott's bandwidth",
                   "\u22120.29 at the model's 4.0% rate"):
        assert needle in sec, needle
    assert "3.4" not in sec and "supporting-table" not in sec
    # last batch: tail effect, not a body effect; the tau = 0.123 sign is not confirmed by the quotes; the moment sign flip
    assert "(\u22120.48 over the full window): over the option horizon the realised asymmetry is a tail effect, not a body effect" in sec
    assert ("the negative sign of the implied curve (\u22120.161, clipped) is not confirmed by the quotes: their first differences give "
            "\u22120.01 with a resolution interval [\u22120.09, 0.11] that spans zero, and Figure 4 excludes that maturity") in sec
    assert "flips sign with the clipping, +0.82 on the raw density against \u22120.77 on the clipped one (full support)" in sec
    assert ("At \u03c4 = 0.123 the moment skewness changes sign with the clipping: +0.82 on the raw density, "
            "\u22120.77 on the clipped one (full support).") in sec


def test_figures_md_other_required_notes(figures_md):
    f4 = figures_md.split("### Figure 4:")[1].split("### Figure 5:")[0]
    assert "\u22120.1463 to \u22120.1693" in f4 or "\u22120.1463" in f4
    assert "5% quantile lies below its lowest quote" in f4 and "250-point margin" in f4
    assert "nearest quote is K = 4600" in f4 and "\u22124.12 vol points" in f4 and "1.14 index points per vol point" in f4
    assert "\u22123.69 index points" in f4 and "thousands of times the 0.001 reporting step" in f4
    assert "h = 10" in f4 and "float32 round-off" in f4 and "not truncation" in f4 and "6.2\u00d710\u207b\u2075 at \u03c4 = 0.603" in f4
    assert "h = 5 against 10" in f4 and "h = 10 and h = 20 agree to 1\u00d710\u207b\u2075" in f4
    f1 = figures_md.split("### Figure 1:")[1].split("### Figure 2:")[0]
    assert "never generalise it" in f1 and "0.46-1.02" in f1 and "1.41" in f1
    a1 = figures_md.split("### Figure A1:")[1].split("### Figure A2:")[0]
    assert "631%" in a1 and "seed scatter" in a1 and "roughly flat at 0.93-1.63%" in a1 and "seed 1, fixed in advance" in a1
    assert "Gaussian, additive in implied volatility, with a standard deviation equal to the stated level, unrounded" in a1
    assert "about 73 times the DAX rounding bound" in a1 and "within 0.037 index points" in a1 and "typical" in a1
    assert "No scenario with piecewise-linear, rounded synthetic prices" in a1
    a2 = figures_md.split("### Figure A2:")[1].split("## 3. Regeneration")[0]
    assert "fitted on only 4 points for h \u2264 1 and 3 points for h \u2265 200" in a2
    f3 = figures_md.split("### Figure 3:")[1].split("### Figure 4:")[0]
    assert "at most 0.044 vol points (\u03c4 = 0.123, K = 4100)" in f3 and "at most 6.3\u00d710\u207b\u2074 index points" in f3
    assert "float32 evaluation-noise floor" in f3
    assert "C \u2212 (S<sub>0</sub> \u2212 K e<sup>\u2212r\u03c4</sup>) = e<sup>\u2212r\u03c4</sup>\u222b<sub>0</sub><sup>K</sup> Q(S \u2264 k) dk" in f3
    assert "from K = 7200 (x \u2248 0.21, 18 prices" in f3 and "32-656% above the market price" in f3
    assert "piecewise linear (collinear to rounding over K = 7100-7400 and 7500-7800)" in f3 and "is 7.6 index points" in f3
    assert "only 0.7 s.d. of the float32 noise" in f3 and "at least 16 s.d." in f3


def test_template_bound_words_use_bound_macros(nums):
    tpl = open(TEMPLATE, encoding="utf-8").read()
    ph = lambda words: rf"(?:{words})\s+\{{\{{(PF[A-Za-z]+)\}}\}}"                  # noqa: E731
    upper = re.findall(ph("at most|up to|no more than|within"), tpl)
    lower = re.findall(ph("at least|down to"), tpl) + re.findall(r"over\s+\{\{(PF[A-Za-z]+)\}\}%", tpl)
    assert len(upper) >= 15 and {"PFIvsArbQminA", "PFSelfFracOutsidePct", "PFIvsArbQminOverNoiseMin", "PFXRealisedMomGapMin"} <= set(lower)
    for name in upper:
        assert _is_bound(nums, name, "upper"), name
    for name in lower:
        assert _is_bound(nums, name, "lower"), name


def _prose_without_old_claims(text):
    """FIGURES.md / template prose outside sections 6 and 8 (which quote the retired claims on purpose) and outside the
    blockquoted captions (checked separately)."""
    before6, rest = text.split("## 6. Old claims", 1)
    after6 = "## 7." + rest.split("## 7.", 1)[1].split("## 8.", 1)[0]
    keep = [ln for ln in (before6 + after6).splitlines() if not ln.startswith(">")]
    return "\n".join(keep)


def test_template_prose_avoids_forbidden_phrases(figures_md):
    tpl = open(TEMPLATE, encoding="utf-8").read()
    for name, text in (("template", tpl), ("FIGURES.md", figures_md)):
        prose = norm(_prose_without_old_claims(text).replace("\n", " "))
        assert forbidden_hits(prose) == [], (name, forbidden_hits(prose)[:3])


# ============================================================ revision R2: disclosures, claims, section 7 ====
def _built(figures_md_report):
    text, dropped = figures_md_report
    return text, {n for d in dropped for n in d["missing"]}


@pytest.fixture(scope="module")
def md_report():
    return MF.build_report()


def test_no_optional_piece_is_left_in_the_template_and_none_is_dropped(md_report, nums):
    """Phase 2: every macro the optional pieces waited for exists, so the pieces are required text now."""
    text, dropped = md_report
    tpl = open(TEMPLATE, encoding="utf-8").read()
    assert "[[" not in tpl and "]]" not in tpl and "[[" not in text and "]]" not in text
    assert dropped == []
    for name in set(re.findall(r"\{\{(PF[A-Za-z]+)\}\}", tpl)):                   # every placeholder macro is defined
        assert name in nums, name


def test_optional_piece_mechanism():
    ctx = MF.Ctx()
    dropped = []
    out = MF.fill("keep {{PFTauC}}[[ and {{PFNoSuchMacro}}]] end.\n- [[only {{PFNoSuchMacro}}]]\n- item [[{{PFTauA}}]]\n"
                  "[[{{PFTauB}} and {{PFNoSuchOther}}]]", ctx, dropped)
    assert out == "keep 0.373 end.\n- item 0.123"
    assert [d["missing"] for d in dropped] == [["PFNoSuchMacro"], ["PFNoSuchMacro"], ["PFNoSuchOther"]]
    assert [d["line"] for d in dropped] == [1, 2, 4]
    with pytest.raises(ValueError, match="unresolved placeholders"):            # a required placeholder still fails
        MF.fill("a {{PFNoSuchMacro}} [[b]]", ctx)
    with pytest.raises(ValueError, match="unresolved placeholders"):            # only MACROS are optional
        MF.fill("[[{{caption:Nope}}]]", ctx)


def test_new_r2_macros_resolve(nums):
    assert nums["PFXSelfMaxGapProdPct"]["plain"] == "2.48" and nums["PFSelfMaxGapPctThree"]["plain"] == "0.8"
    assert nums["PFXSelfIidMedian"]["plain"] == "0.0041" and nums["PFXSelfIidQNinetyFive"]["plain"] == "0.0068"
    assert (nums["PFXBsbMarginLine"]["plain"], nums["PFXBsbTolLine"]["plain"], nums["PFXBsbFdPrimary"]["plain"]) == ("40", "43", "10")
    assert (nums["PFXIvsUndefKLo"]["plain"], nums["PFXIvsUndefKHi"]["plain"]) == ("3800", "4000")
    assert nums["PFXRealisedQskewRFourTab"]["plain"] == "\u22120.556"


def test_figures_md_deviations_and_disclosures_r2(md_report):
    text, dropped = md_report
    sec = text.split("**Deviations and disclosures (R2).**")[1].split("**No retraining.**")[0]
    missing = {n for d in dropped for n in d["missing"]}
    assert "Figure 2(a) now plots the 16-run mean with two bands" in sec
    assert "light band is \u00b12 s.d." in sec and "dark band is \u00b12 s.e." in sec
    assert "seed-42 production run" in sec and "2.48% of the peak" in sec
    assert "uses the market at-the-money-forward implied volatility (two-point interpolation in log-moneyness), not the network's" in sec
    assert "central difference (step h = 10 index points)" in sec and "not automatic differentiation" in sec
    assert "discounted at 4.5%; the model uses 4.0%" in sec
    assert "clipped at zero and renormalised in Figures 2 and 5; Figures 1, 3 and 4 use the raw, unclipped density" in sec
    assert "dotted connector" in sec and "was removed" in sec
    assert "violates static no-arbitrage in the far extrapolated left tail" in sec and "slightly negative" in sec
    assert "below the lower bound S<sub>0</sub> \u2212 K e<sup>\u2212r\u03c4</sup>" in sec and "3 \u03c4 = 0.123 prices (K = 3800-4000)" in sec
    assert "reported prices, not quotes in the tick sense" in sec and "reported to 0.001 index points" in sec
    assert "collinear to within that reporting step" in sec and "interpolated or settlement prices" in sec
    assert "lower bound on the price uncertainty" in sec and "covers rounding only" in sec
    assert "250-point support margin (line 40)" in sec and "3-vol-point fit tolerance (line 43)" in sec
    assert "never committed" in sec and "expected_failed_taus" in sec and '"predefined" cannot be verified from git history' in sec
    assert "retained verbatim" in sec and "flagged for the user" in sec
    # the pieces that waited for figure-agent macros are required now
    assert missing == set()
    assert "the network's is 0.06-0.84 vol points higher" in sec
    assert "at 4.0% the full-window quantile skewness is \u22120.556 (against \u22120.553 at 4.5%)" in sec
    assert "runs 4.4 months past the longest expiry" in sec and "every close more than one standard deviation below the mean falls after it" in sec
    assert "(down to \u22123.0\u00d710\u207b\u2074, at strikes below the quoted strikes)" in sec
    # new R2 items of the final round
    assert "Notation." in sec and '"T = \u03c4" is stated once, in the Figure 4 caption' in sec
    assert "dotted beyond x \u2248 0.21" in sec and "defined at \u03c4 = 0.123, 0.373 and 0.603; only an upper bound at \u03c4 = 0.200 and 0.871" in sec
    assert "the 16-run mean's is at most 0.79%" in sec


def test_figures_md_claims_to_revise_r2(md_report):
    text, dropped = md_report
    sec = text.split("### Earlier drafts of this figure set")[1].split("## 7.")[0]
    for needle in (
            '"\u03c4 = 0.200 is borderline"', "7 of 16 runs above the 95th percentile, run mean 0.0045",
            '"the two curves differ by at most 0.8%"', "true for the 16-run mean (at most 0.79%), not for the plotted seed-42 curve (2.48%)",
            '"beyond K = 8200, at tiny prices"', "the shortfall starts well below K = 8200", "from K = 7200 at \u03c4 = 0.373, with NN prices 33 to 99% below the market",
            '"matched ATM volatility"', "market at-the-money-forward implied volatility (two-point interpolation)",
            '"wherever the smile is fitted"', "an extrapolation and the 95% quantile lies in the misfit wing",
            '"about 3.4 times smaller in magnitude"', "an artefact of the window; deleted",
            '"the longest-maturity moment skewness depends partly on the extrapolated lower tail"', "at every maturity",
            '"the step h matters only for this cross-check"', "also uses a finite difference",
            '"quoted to 0.001" / "quotation step"', "reported to 0.001", "dictated by the user", '"reported to 0.001 index points"',
            '"Ground-truth accuracy: Figure A1"', "tests i.i.d. implied-volatility noise, not piecewise-linear prices",
            '"NN density: nowhere negative inside the quoted strikes"', "static-arbitrage disclosure",
            # the entries added in the final round
            '"the grey band, \u00b12 standard deviations across the runs"', "the light band \u00b12 s.d. of a single run, the dark band \u00b12 s.e. of the 16-run mean",
            "at its upper edge at \u03c4 = 0.200", "no difference clearly resolved in single runs",
            '"median NN error 0.9-1.6%"', "one decimal understates the upper end of the range",
            '"exact Dupire-PDE prices"', "about 73 times the DAX rounding bound",
            '"exceeds the predefined 3-vol-point tolerance"', "stays only in the user's verbatim footnote"):
        assert needle in sec, needle
    assert sec.count("\n- \"") + sec.count("\n- ") >= 16
    for where in ("earlier Figure 2 caption", "earlier Figure 3 caption", "earlier Figure 4 caption", "earlier Figure 5 caption",
                  "earlier Figure A2 caption", "earlier Figure 1 caption", "earlier Figure A1 caption", "earlier `FIGURES.md`"):
        assert where in sec, where                                              # each entry says where it appeared


def test_figures_md_section_7_limitations(md_report):
    text, dropped = md_report
    sec = text.split("## 7. Limitations and out-of-scope follow-ups")[1]
    missing = {n for d in dropped for n in d["missing"]}
    for needle in ("Seed or ensemble bands for the network", "SVI or spline price-surface baseline", "\u03c3<sub>loc</sub>",
                   "piecewise-linear, rounded synthetic prices", "needs new training, so it is out of scope",
                   "A DAX-like synthetic density", "resampling-based KS reference for Figure 2",
                   "(median 0.0041, 95th percentile 0.0068; `reference_iid` in `data/selfconsistency.json`)",
                   "would put every run mean below its 95th percentile", "reflects the antithetic sampling actually used",
                   "static no-arbitrage in the network's far tails", "time-mixture of terminal densities",
                   "Scott's KDE bandwidth", "AR(1) effective sample size is 1.2 for 316 closes", "no retraining"):
        assert needle in sec, needle
    assert "arbitrage-free" not in sec
    assert missing == set()
    assert "A horizon-aligned Figure 5: closes up to the last expiry, n = 221, quantile skewness \u22120.27." in sec and "the user's decision" in sec


def test_r2_disclosure_facts_hold_in_the_data(metas):
    """The numbers typed into the prose of the disclosures are pinned here."""
    import numpy as np
    from paper_figures import data_io
    arr, _ = data_io.load_data("ivsmile")
    P, K, tau = arr["q_P"], arr["q_K"], arr["q_tau"]
    assert len(P) == 217
    assert np.allclose(P * 1000, np.round(P * 1000), atol=1e-6)                 # reported to 0.001 index points
    assert P.min() == 0.001 and int((P <= 0.01).sum()) == 6                      # "as small as 0.001; 6 are 0.01 or less"
    # 8 consecutive prices at the money, tau = 0.373, K = 5850..6200: collinear to within the reporting step
    sel = (tau == 0.373) & (K >= 5850) & (K <= 6200)
    order = np.argsort(K[sel])
    p = P[sel][order]
    assert sel.sum() == 8 == metas["dax_rawfd"]["rep"]["longest_run_within"]["n_quotes_collinear"]
    d2 = p[2:] - 2 * p[1:-1] + p[:-2]
    assert np.allclose(np.abs(d2), 0.001, atol=1e-9) and (np.sign(d2[1:]) == -np.sign(d2[:-1])).all()
    assert {round(-float(x), 3) for x in np.diff(p)} == {21.724, 21.725}        # a rounded straight line
    # far upside at tau = 0.123: shorter runs, also collinear to within the reporting step
    for lo, hi in ((7100, 7400), (7500, 7800)):
        m = (tau == 0.123) & (K >= lo) & (K <= hi)
        q = P[m][np.argsort(K[m])]
        assert m.sum() == 4 and np.abs(q[2:] - 2 * q[1:-1] + q[:-2]).max() <= 0.0011
    # the constants of the W2 analysis code, and that it was never committed
    rule = metas["bsbench"]["acceptance"]["rule"]["w2"]
    w2 = os.path.join(M.PF, rule["file"])
    lines = open(w2, encoding="utf-8").read().splitlines()
    assert lines[rule["support_margin"]["line"] - 1].startswith("SUPPORT_MARGIN = 250.0")
    assert lines[rule["fit_tolerance"]["line"] - 1].startswith("FIT_ERR_TOL_VOLPTS = 3.0")
    assert (rule["support_margin"]["line"], rule["fit_tolerance"]["line"]) == (40, 43)
    assert metas["bsbench"]["acceptance"]["expected_failed_taus"] == [0.123]
    status = json.load(open(os.path.join(M.PF, "provenance", "PROVENANCE.json")))["sources"]["ivbs_W2"]["status_short"]
    assert any(ln.startswith("A ") and ln.endswith("pub_ivbs_analysis.py") for ln in status.splitlines())
    # F2: seed 42 against the 16-run mean; the i.i.d. Kolmogorov reference against the run means
    sc = metas["selfconsistency"]
    assert round(sc["derived"]["per_tau"][2]["max_gap_rel_peak_seed42_pct"], 2) == 2.48
    assert round(sc["derived"]["per_tau"][2]["max_gap_rel_peak_pct"], 3) == 0.781
    assert max(p_["ks_mean"] for p_ in sc["per_tau"]) < sc["reference_iid"]["q95"] and sc["reference_iid"]["M"] == 40000
    # the AR(1) effective sample size quoted in section 7
    assert round(metas["realised"]["realised"]["n_eff_ar1"], 1) == 1.2 and metas["realised"]["realised"]["n"] == 316


def test_figures_md_r2_figure_sections_cover_the_referee_items(figures_md):
    """REVISION_R2.md section 5 and the final notes: every item is in the figure section it belongs to."""
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]                          # noqa: E731
    f1, f2 = sec("### Figure 1:", "### Figure 2:"), sec("### Figure 2:", "### Figure 3:")
    f4 = sec("### Figure 4:", "### Figure 5:")
    # F1: per-tau counts (table), choice of tau, reporting step and collinearity, the sensitivity example in sentence 3, arbitrage
    assert "| 0.373 (plotted) | 62 | 6400 | 60 | 30 | 15 (0 beyond the bound) | 5.5 | 2.1 |" in f1
    assert "widest quoted strike range and the lowest RMS misfit" in f1 and "reported to 0.001 index points" in f1
    sentences = re.search(r"\*\*Proposed manuscript sentences\.\*\*\n\n((?:\d\. .*\n)+)", f1).group(1).splitlines()
    assert len(sentences) == 4 and "1.41 times the NN peak at this maturity" in sentences[2]
    assert "implied distribution function dips slightly below zero" in sentences[3] and "i.i.d. noise, not piecewise-linear prices" in sentences[3]
    assert "no second difference that is exactly zero" in f1 and "lower bound on the price uncertainty" in f1
    # F2: two bands, per-run exceedances with Welch t, n above the reference maximum, the interpolated 95th percentile,
    #     the i.i.d. reference, pooled against scaled (orientation only), clipping with its direction, the ladder margin, route A
    assert "The plotted curve is the 16-run mean" in f2 and "half-width of at most 2.22% of the peak and the dark band of at most 0.56%" in f2
    assert "(Welch t = 7.3)" in f2 and "(t = 5.4)" in f2 and "t = 1.8, 1.0 and 0.9" in f2
    assert "11, 1, 1, 1 and 2 of 16" in f2 and "interpolates between its two largest values" in f2
    assert "would put every run mean below its 95th percentile" in f2 and "orientation only" in f2
    assert "(Z − 1)(1 − F<sub>A</sub>) ≤ 3.5×10⁻⁴" in f2 and "so clipping can only inflate the reported distances" in f2
    assert "its lowest value is 0.5 s.d. above the reference's 95th percentile" in f2
    assert "clipped, renormalised and smoothed (bandwidth h = 109 index points" in f2 and "its peak differs from that of the NN density of Figure 1" in f2
    est = re.search(r"\*\*Establishes:\*\* (.*)", f2).group(1)
    assert "close at every maturity" in est and "a resolved difference at τ = 0.123 and, less strongly, at τ = 0.200" in est
    assert "from the pooled paths, a small systematic difference suggested at every maturity" in est and "resolved difference at every" not in est
    assert "indication of smaller" not in est
    # polish round: "do not clearly resolve" everywhere in the Figure 2 section (R3: "suggests a small systematic difference" replaces "indicates");
    # no significance from single runs at tau >= 0.373
    assert "single runs do not clearly resolve one at τ ≥ 0.373 (4, 1 and 3 of 16 runs above the 95th percentile)" in f2
    assert "single runs do not clearly resolve a difference (4 of 16 runs above the 95th percentile at τ = 0.373, 1 at 0.603 and 3 at 0.871), and no significance is claimed there" in f2
    assert "Pooling all 640,000 paths suggests a small systematic difference at every maturity" in f2
    assert "indicates" not in f2 and "indicated" not in f2 and "indication" not in f2
    assert "which is 1.2 to 3.2 times the 95th percentile of the reference scaled by 1/√16 (the \"scaled reference\" below), a comparison for orientation only" in f2
    # last batch: Welch t indicative; tau = 0.2 also resolved, less strongly; the clipping share scoped; the 1/sqrt(16) scaling stated
    assert "the Welch t is indicative only, because the run statistics and the leave-one-out reference are computed from the same runs" in f2
    assert "so τ = 0.200 is also resolved, less strongly than τ = 0.123 (Welch t 5.4; 7 of 16 runs above the 95th percentile, against 15 of 16)" in f2
    assert "it accounts for 18-21% of the pooled KS at τ ≥ 0.373 (8.1% and 9.3% at τ = 0.123 and 0.200)" in f2
    assert "The \"scaled reference\" (of this file, not of the caption) is the reference's 95th percentile times 1/√16" in f2
    assert "which is why the caption says \"suggests\", not \"resolves\"" in f2
    assert "so no difference of the means is clearly resolved there" in f2
    assert "a chance probability of about 0.10 per run, 4 or more of 16 has a probability of about 0.07" in f2
    dne2 = re.search(r"\*\*Does not establish:\*\* (.*)", f2).group(1)
    assert "either a difference or its absence at τ ≥ 0.373 (single runs do not clearly resolve one)" in dne2
    for bad in ("resolves smaller", "no difference resolved", "do not resolve a difference", "smaller resolved difference"):
        assert bad not in f2, bad
    f3 = sec("### Figure 3:", "### Figure 4:")
    # polish round, Figure 3: the logical argument for the caption's "because" and the referee's numerical check
    assert "The exp_k ansatz fixes C<sub>NN</sub>(0, τ) = S<sub>0</sub> at every maturity" in f3
    assert ("the caption's \"the price minus discounted intrinsic value is the discounted integral of that function up to the strike\" "
            "is exactly this identity (the price minus the bound is negative exactly when the integral is)") in f3
    assert "price deficit" not in f3
    assert "A price below the bound at K = 3800-4000 therefore requires Q < 0 somewhere below K, and the data locate it below K ≈ 3400" in f3
    assert "| 3800 | −0.334 | −0.304 | 0.030 |" in f3 and "| 3900 | −0.266 | −0.236 | 0.030 |" in f3 and "| 4000 | −0.161 | −0.131 | 0.030 |" in f3
    assert "the part of the identity that lies in [0, 100]" in f3
    # F4: the Establishes sentence names the market at-the-money-forward volatility and the threshold inside the quotes
    est4 = re.search(r"\*\*Establishes:\*\* (.*)", f4).group(1)
    assert "market at-the-money-forward volatility" in est4 and "inside the quoted strikes" in est4 and "wherever the smile is fitted" not in f4
    assert "predefined" not in "\n".join(ln for ln in f4.splitlines() if not ln.startswith(">"))      # only the caption (user's footnote)
    assert "0.06-0.84 vol points higher" in f4
    assert "10.6 (an extrapolation: 0.8 F<sub>T</sub> lies below the lowest quoted strike), 3.5, 1.5 and 0.4 vol points at τ = 0.200, 0.373, 0.603 and 0.871" in f4
    assert "Where the threshold lies inside the quotes (τ ≥ 0.373) the excess is clearest at the intermediate maturities, 3.5 and 1.5 against 0.4 vol points at τ = 0.871" in f4
    assert "| 0.200 | 20.2 | 21.0 | 3.54 | 0.76 | 2.8 | 0.26 | 10.6 | accepted, extrapolation (threshold below the lowest quote) |" in f4
    assert "Q = 7.0% at K = 4850" in f4 and "against the network's 5.9%" in f4 and "at K = 4785, 15 points below the lowest quoted strike" in f4
    assert "minus the lowest quote is −20 points" in f4 and "x = 0.18, 0.23 and 0.27" in f4
    assert "every tolerance from 0.6 up to (not including) 4.1 vol points" in f4 and "1/17 of the smallest accepted difference" in f4
    assert "central difference" in f4 and "Figure 5 quotes the clipped, renormalised version" in f4 and "NN density (unclipped)" in f4
    assert "recovered" not in f4.lower()                                       # R3: one name for the density
    assert "| 0.373 | −0.13 | [−0.21, −0.09] | −0.16 | defined |" in f4 and "| 0.871 | not defined | upper bounds −0.15" in f4
    assert "| 0.123 | −0.01 | [−0.09, 0.11] |" in f4 and "| 0.871 | 21.8 | 21.9 | 16.53 | 16.03 | 0.5 | 1.34 | 0.4 | accepted |" in f4
    # last batch -- F1: the plotted maturity is the most favourable one; the caption's per-maturity counts cover the rest
    assert ("the plotted maturity, τ = 0.373, is the most favourable of the five (the widest quoted strike range and the lowest RMS misfit: "
            "2.1 index points, against 3.2 at the worst maturity); the per-maturity counts in the caption (33 of 56 at τ = 0.123 to 6 of 31 at τ = 0.871) "
            "and the table cover the rest") in f1
    # F4: the quotes bound the extrapolated probability at tau = 0.2 from above; the tau = 0.373 skewness note; the upper-bound logic;
    #     the skew table is labelled "unclipped"; the Establishes/Claim wording follows the caption
    assert ("Since a distribution function is non-decreasing, the quotes bound the extrapolated probability from above, to the accuracy of the "
            "one-interval first difference: Q(S<sub>T</sub> < 4639) ≤ Q<sub>quotes</sub>(4850) = 7.0%; the NN's 3.5% lies between the "
            "Black-Scholes 0.8% and that bound") in f4
    assert ("At τ = 0.373 the NN skewness (−0.164) is more negative than the quote-based value (−0.13), though it lies inside the "
            "quote-based resolution interval [−0.21, −0.09]. This is consistent with the upside shortfall thinning the right tail of the "
            "NN density") in f4 and "it is a note, not a claim" in f4
    assert ("S = (q<sub>95</sub> + q<sub>05</sub> − 2 q<sub>50</sub>)/(q<sub>95</sub> − q<sub>05</sub>) is non-decreasing in q<sub>05</sub> and in "
            "q<sub>95</sub> and non-increasing in q<sub>50</sub>") in f4
    assert "clamping q<sub>05</sub> there gives a skewness at least as large as the true one (−0.09 at τ = 0.200, −0.15 at τ = 0.871)" in f4
    assert "(the two bracketing midpoints), so putting q<sub>50</sub> at the lower and q<sub>95</sub> at the upper end of its interval" in f4
    assert "the caption relies on these weaker bounds, and both are negative" in f4 and "(−0.02 at τ = 0.200, −0.12 at τ = 0.871)" in f4
    tab4 = next(ln for ln in f4.splitlines() if ln.startswith("| tau | NN Q (%) | Black-Scholes Q (%) | ratio"))
    assert "quantile skewness, NN density (unclipped)" in tab4
    assert "| 0.200 | not defined | upper bounds −0.09 (5% quantile clamped at the lowest midpoint) and −0.02 (over the resolution intervals of the 50% and 95% quantiles) |" in f4
    assert "clearest, among the accepted maturities whose threshold lies inside the quotes, at the intermediate ones" in f4
    assert "every accepted maturity (−0.13 and −0.15 where it is defined, at τ = 0.373 and 0.603; upper bounds of −0.02 at τ = 0.2 and −0.12 at τ = 0.871)" in f4
    # A2: the meaning of h*
    a2 = sec("### Figure A2:", "## 3. Regeneration")
    assert ("The grid minimum at h = 50 is the smallest value on the step grid, where float32 round-off and truncation error roughly balance "
            "for the smooth network; it is not a fitted optimum (the difference curve may dip lower between neighbouring grid steps). It is not "
            "a recommendation for differencing quotes, and it says nothing about the 0.001 reporting precision of the prices") in a2
    assert "that the grid minimum at h = 50 is an optimum (it is the smallest value on the step grid, not a fitted minimum" in a2
    # section 5: the dotted lines and the style notes S3 and S4
    s5 = sec("## 5. Role table and style deviations", "## 6. Old claims")
    assert "- **S3:** Figure 2 is 7.0 × 3.2 in (the manifest value), taller than the 2.6-2.7 in of Figures 1, 4 and A1" in s5
    assert M.size("selfconsistency") == (7.0, 3.2) and [M.size(k)[1] for k in ("dax_rawfd", "bsbench", "synth_benchmark")] == [2.7, 2.6, 2.6]
    # revision R3: dotted has ONE meaning (style note S4 retired), the two hatches differ, one name for the density
    assert "- **S4:**" not in s5 and "Style note S4, which let dotted also mean the calibration-misfit wing of Figure 4(a), is retired" in s5
    assert '- **Dotted** means one thing only: "outside the quoted or trained strike range"' in s5 and "that wing is hatched since R3" in s5
    assert "- **S1:**" in s5 and "- **S2:**" in s5 and "- **Hatching** has two meanings in two figures, with two different patterns" in s5
    assert "- **Naming convention:** the density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² is the \"NN density\" everywhere" in s5
    hp = MF.hatch_patterns(MF.Ctx())                                               # read from render/*.py without importing them
    assert hp["ivsmile"] != hp["bsbench"] and f"`{hp['ivsmile']}`" in s5 and f"`{hp['bsbench']}`" in s5
    assert "price below discounted intrinsic value (no implied vol)" in s5 and "quoted strikes, NN >= 33% below market" in s5


def test_last_batch_prose_claims_hold_in_the_data(metas, nums):
    """The numbers and relations typed into the FIGURES.md notes of the last batch are pinned here."""
    sc, bsb, real = metas["selfconsistency"], metas["bsbench"], metas["realised"]
    # F2: the clipping share of the pooled KS: 18-21% at tau >= 0.373 (registry), 8.1% and 9.3% at tau = 0.123 and 0.200
    share = [100.0 * p["clip_cdf_shift"] / p["ks_pooled"] for p in sc["per_tau"]]
    assert (round(share[0], 1), round(share[1], 1)) == (8.1, 9.3)
    assert nums["PFXSelfClipShareA"]["plain"] == "8.1" and nums["PFXSelfClipShareB"]["plain"] == "9.3"
    assert abs(min(share[2:]) - sc["derived"]["aggregate"]["clip_share_pct_lo"]) < 1e-9
    assert abs(max(share[2:]) - sc["derived"]["aggregate"]["clip_share_pct_hi"]) < 1e-9
    assert (nums["PFSelfClipShareLoPct"]["plain"], nums["PFSelfClipShareHiPct"]["plain"]) == ("18", "21")
    assert max(share[:2]) < min(share[2:])                                       # the share is scoped to tau >= 0.373 on purpose
    # F2: tau = 0.200 is also resolved, less strongly than tau = 0.123
    pt = sc["per_tau"]
    assert pt[1]["welch_t"] > 2 and pt[1]["welch_t"] < pt[0]["welch_t"] and pt[1]["n_above_q95"] < pt[0]["n_above_q95"]
    assert (round(pt[1]["welch_t"], 1), pt[1]["n_above_q95"], pt[0]["n_above_q95"]) == (5.4, 7, 15)
    # F4, tau = 0.2: Q(S_T < 0.8F) <= Q_quotes(lowest midpoint) because a distribution function is non-decreasing; 3.5% lies between 0.8% and 7.0%
    b = bsb["per_tau"][1]
    assert b["K_star"] < b["quote_low_mid"]["K"] < 4900.0 and b["K_star"] < 4800.0
    assert b["Q_bs_pct"] < b["Q_rec_pct"] < b["quote_low_mid"]["Q_quote_pct"]
    assert (round(b["Q_bs_pct"], 1), round(b["Q_rec_pct"], 1), round(b["quote_low_mid"]["Q_quote_pct"], 1)) == (0.8, 3.5, 7.0)
    # F4, tau = 0.373: the recovered skewness is more negative than the quote-based one
    c = bsb["per_tau"][2]
    assert c["qskew_rec"] < c["quote_qskew"]["skew"] < 0 and (round(c["qskew_rec"], 3), round(c["quote_qskew"]["skew"], 2)) == (-0.164, -0.13)
    assert c["quote_qskew"]["lo_bound"] <= c["qskew_rec"] <= c["quote_qskew"]["hi_bound"]            # inside the quote-based interval
    # F4: the monotonicity behind the quote-based upper bounds, S = (q95 + q05 - 2 q50) / (q95 - q05):
    # non-decreasing in q05 and in q95, non-increasing in q50, for any ordered quantiles
    skew = lambda q05, q50, q95: (q95 + q05 - 2 * q50) / (q95 - q05)             # noqa: E731
    grid = [(a, b_, c_) for a in (4000.0, 4500.0) for b_ in (5700.0, 5900.0) for c_ in (6500.0, 7500.0)]
    for q05, q50, q95 in grid:
        eps = 1.0
        assert skew(q05 + eps, q50, q95) >= skew(q05, q50, q95) - 1e-15
        assert skew(q05, q50, q95 + eps) >= skew(q05, q50, q95) - 1e-15
        assert skew(q05, q50 + eps, q95) <= skew(q05, q50, q95) + 1e-15
    # ... so clamping q05 at the lowest midpoint (above the true q05) and taking q50 low / q95 high bounds S from above
    q05_true, q05_clamp, q50, q95 = 4600.0, 4850.0, 5800.0, 6600.0
    assert skew(q05_clamp, q50, q95) >= skew(q05_true, q50, q95)
    assert skew(q05_clamp, q50 - 50.0, q95 + 50.0) >= skew(q05_clamp, q50, q95)
    for i in (1, 4):                                                               # the two upper bounds of tau = 0.2 and 0.871 are ordered
        q = bsb["per_tau"][i]["quote_qskew"]
        assert q["skew_ub_bound"] < q["hi_ub_bound"] < 0 and bsb["per_tau"][i]["quote_qskew"]["skew_q05_at_lowest_quote"] < 0
    # F5: over the option horizon the realised asymmetry is a tail effect (quartile skewness small, 5/50/95 skewness large);
    #     the tau = 0.123 sign is not confirmed by the quotes (interval spans zero); the moment skewness flips sign with the clipping
    al = real["aligned"]
    assert abs(al["bowley_quartile"]) < 0.05 < 0.25 < abs(al["qskew"]) and abs(real["realised"]["bowley_quartile"]) > 0.4
    qa = bsb["per_tau"][0]["quote_qskew"]
    assert qa["defined"] and qa["lo_bound"] < 0 < qa["hi_bound"] and abs(qa["skew"]) < 0.02 and real["per_tau"][0]["qskew_clipped"] < -0.15
    assert real["per_tau"][0]["skew_moment_raw"] > 0 > real["per_tau"][0]["skew_moment"]
    assert [p["skew_moment_raw"] > 0 for p in real["per_tau"]] == [True, False, False, False, False]
    assert real["derived"]["skew_moment_raw_positive_taus"] == [0.123]


def test_figures_md_closure_table(figures_md, nums):
    sec = figures_md.split("## 8. Referee findings: closure table (R2)")[1]
    ref, rest = sec.split("### Cold reader\n", 1)
    cold, rest2 = rest.split("### Cold reader 2 (final booklet)", 1)
    cold2, notdone = rest2.split("### Not done in R3", 1)
    rows = [ln for ln in ref.splitlines() if re.match(r"\| \d+ \|", ln)]
    assert [int(re.match(r"\| (\d+) \|", ln).group(1)) for ln in rows] == list(range(1, 26))            # findings 1-25, in order
    sev = [ln.split("|")[2].strip() for ln in rows]
    assert sev.count("critical") == 1 and sev.count("major") == 11 and sev.count("minor") == 13 and sev[0] == "critical"
    assert all(ln.count("|") == 6 for ln in rows)                                                          # five columns each
    assert "| # | Severity | Finding | Resolution | Where |" in ref
    # outcomes actually used for the conditional resolutions
    r = {int(re.match(r"\| (\d+) \|", ln).group(1)): ln for ln in rows}
    assert "outcome used: true, all 67 of 67" in r[1] and "runs past every implied horizon" in r[1] and "4.4 months" in r[1]
    assert "outcome used: all three booleans true" in r[8] and "the same negative sign at every accepted maturity, as upper bounds at τ = 0.2 and 0.871" in r[8]
    assert "0.373-0.871" not in r[8] and "the logic of the upper bounds" in r[8]
    assert "outcome used: true, the smallest full-minus-quoted gap is 0.19" in r[11]
    assert "outcome used: both booleans true" in r[13]
    assert "not clearly resolved per run (outcome used: 4, 1 and 3 of 16 runs above the 95th percentile, Welch t = 1.8, 1.0, 0.9;" in r[3]
    assert "no significance is claimed" in r[3] and 'suggested ("suggests a small systematic difference"), not "resolved", at every τ' in r[3]
    assert "indicated" not in r[3] and "orientation-only" in r[3]
    assert '"borderline" is forbidden' in r[3] and '"quotation step" is forbidden' in r[6]
    assert "0.0363" in r[21] and "would be false" in r[21] and "0.93-1.63%" in r[20]
    # finding 24 lists what was fixed in FIGURES.md
    assert all(f"({c})" in r[24] for c in "abcdefghijk") and "Fixed, in the figure sections of this file" in r[24]
    assert "wherever the smile is fitted" in r[24] and "−20 points (clipped, Figure 5)" in r[24]
    # cold-reader rows
    crows = [ln for ln in cold.splitlines() if ln.startswith("| ") and not ln.startswith("| Item") and not ln.startswith("|---")]
    assert len(crows) == 8 and any(ln.startswith("| Booklet |") for ln in crows) and any(ln.startswith("| A2 |") for ln in crows)
    assert "outcome used: true" in next(ln for ln in crows if ln.startswith("| A2 |"))
    # revision R3: the second cold reader (final booklet), 11 findings, and what is not done
    c2rows = [ln for ln in cold2.splitlines() if ln.startswith("| ") and not ln.startswith("| Finding") and not ln.startswith("|---")]
    assert len(c2rows) == 11 and all(ln.count("|") == 3 for ln in c2rows)                      # two columns each
    items = [ln.split("|")[1].strip() for ln in c2rows]
    assert items == ['F4(a) dotting read as "not quoted"', 'F2 read as "agrees within noise"', "No uncertainty shown in F4(b)",
                     "Five names for the density", "F2 model undefined", "F1 cross-reference switches maturity",
                     'A2 "h*" read as an optimum', "F5 role unclear", f"\u03c4 = {nums['PFTauA']['plain']} shown in F5 although Figure 4 excludes it",
                     '"Indicates" vague', "F3 legend and caption used different terms"]
    text2 = " ".join(c2rows)
    for needle in ("The wing is hatched", "the NN line is solid throughout", "style note S4 retired",
                   "outcome used: it never leaves the \u00b12 s.d. band of a single run", "Model-free quote brackets",
                   "outcome used: the brackets lie above Black-Scholes at \u03c4 = 0.373, 0.603 and 0.871", "within 0.2 percentage points",
                   'One name, "NN density"', "FIGURES F2 adds", "outcome used: true at all five maturities", 'the "grid minimum"',
                   "shown for completeness", '"Suggests a small systematic difference"', '"Reconstructed" in legend, caption and FIGURES'):
        assert needle in text2, needle
    assert all(w in notdone for w in ("Ensemble or seed bands", "piecewise-linear", "appendix", "hollow marker", "user decision"))
    assert "{{" not in sec and "[[" not in sec


def test_figures_md_r3_sections(figures_md, nums):
    """Revision R3 (second cold reader): the FIGURES.md text on the model-free brackets, the model of Figure 2, Figure 5 and A2."""
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]                          # noqa: E731
    f1, f2, f4 = sec("### Figure 1:", "### Figure 2:"), sec("### Figure 2:", "### Figure 3:"), sec("### Figure 4:", "### Figure 5:")
    f5, a2 = sec("### Figure 5:", "### Figure A1:"), sec("### Figure A2:", "## 3. Regeneration")
    # F1: the K range of the static-arbitrage statement belongs to the plotted maturity
    assert "far below them (K ≈ 540-1990 at this maturity) its implied distribution function dips slightly below zero" in f1
    assert ("Static no-arbitrage at this maturity: the NN's implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is below "
            "−10<sup>−5</sup> over K = 540-1990 at τ = 0.373, all of it far below the lowest quoted strike (3600)") in f1
    # F2: model definition, the strip, the conclusion; "suggests a small systematic difference"
    assert "whose price network and local-volatility network η are trained jointly, η through the Dupire-equation residual (a soft loss, not an exact constraint)" in f2
    assert ("Model definition (the caption's \"the local-volatility network trained with it through the Dupire equation\"): the network η is "
            "trained jointly with the price network, the Dupire equation entering the training loss as a residual penalty (a soft loss") in f2
    assert ("it leaves the dark band (±2 standard errors of the 16-run mean, the Monte Carlo error of the plotted mean) over 25% of the "
            "plotted strikes, so the 16-run mean resolves it there, but it stays inside the light band (±2 standard deviations of a single "
            "run, the sampling variability of one run, not a confidence interval) throughout, so it is within single-run variability") in f2
    assert "Reading of the strip (the conclusion the caption states)" in f2 and "The strip legend names both bands, and neither is a confidence interval." in f2
    claim2 = re.search(r"\*\*Claim supported.\*\* (.*)", f2).group(1)
    assert "resolves that difference over 25% of the plotted strikes, but it stays within single-run variability" in claim2
    assert "NN density (read from the curvature of the learned price surface)" in claim2
    assert "at τ = 0.373 the 16-run mean leaves its ±2 s.e. band over 25% of the window but the difference stays inside the ±2 s.d. band of a single run" in f2
    assert "<!--" not in f2 and "price-curvature" not in f2 and "recovered" not in f2.lower()
    # F4: brackets in the Claim, the Limitation, sentence 2, Establishes and the notes; the third supporting table; hatching instead of dotting
    claim4 = re.search(r"\*\*Claim supported.\*\* (.*)", f4).group(1)
    assert ("for those the first differences of the quotes alone, without the network, bracket the probability above the Black-Scholes value "
            "(7.5-7.6% against 4.7% at τ = 0.373, 12.4-15.5% against 10.4% at τ = 0.603), and the NN lies within 0.2 percentage points of the brackets.") in claim4
    lim4 = re.search(r"\*\*Limitation.\*\* (.*)", f4).group(1)
    assert ("the quote brackets are first differences over one or two strike intervals and not confidence intervals (they assume a monotone "
            "distribution function between adjacent midpoints and collapse to a point where the prices are collinear, as at τ = 0.373)") in lim4
    sent4 = re.search(r"\*\*Proposed manuscript sentences\.\*\*\n\n((?:\d\. .*\n)+)", f4).group(1).splitlines()
    assert len(sent4) == 4
    assert ("The first differences of the quotes bracket the same probability without the network: the lower end of the bracket exceeds the "
            "Black-Scholes value at τ = 0.373, 0.603 and 0.871 (7.5/12.4/16.1% against 4.7/10.4/16.0%), at τ = 0.2 the quotes give only an "
            "upper bound (at most 7.1%), and the NN lies within 0.2 percentage points of the brackets.") in sent4[1]
    assert "confirm the negative sign at every accepted maturity" in sent4[2] and "the NN value there (1.29%) lies below the bracket of the quotes (1.57-1.66%)" in sent4[3]
    est4 = re.search(r"\*\*Establishes:\*\* (.*)", f4).group(1)
    assert "as the first-difference brackets of the quotes alone also show" in est4 and est4.count(";") <= 1 and not re.search(r"\. [A-Z]", est4)
    dne4 = re.search(r"\*\*Does not establish:\*\* (.*)", f4).group(1)
    assert "(the quote bracket there clears Black-Scholes by only 0.10 percentage points)" in dne4 and "a confidence interval for the probability (the quote brackets are not one)" in dne4
    for needle in ("- Quote brackets. Rule: Q<sub>j</sub> = 1 + e<sup>rτ</sup>(P<sub>j+1</sub> − P<sub>j</sub>)/(K<sub>j+1</sub> − K<sub>j</sub>) at the strike midpoints",
                   "which assumes a monotone distribution function between the midpoints", "moves one Q by at most 1.1×10⁻⁵ (a probability), far below every margin below",
                   "by 2.86, 2.00 and 0.10 percentage points (the lower end of the bracket minus the Black-Scholes value)",
                   "so the caption's \"the brackets alone show it\" refers to the intermediate maturities, where the margins are 2.86 and 2.00",
                   "The NN lies outside its bracket at τ = 0.373 (0.13 percentage points above it) and at τ = 0.603 (0.17 below its lower end) and inside it at τ = 0.871",
                   "the caption's \"within 0.2 percentage points\" (rounded up)",
                   "At τ = 0.123 (excluded) the NN value (1.29%) lies 0.28 percentage points below its bracket (1.57-1.66%), consistent with the exclusion",
                   "At τ = 0.2 the quotes give only Q ≤ 7.1% (rounded up): the NN and Black-Scholes values both lie below that bound",
                   "- Degenerate bracket at τ = 0.373: both neighbouring first differences give 7.59% because the three prices around K* are collinear",
                   "a zero width signals piecewise-linear prices, not precision",
                   "- Hatching of panel (a): the quoted strikes from x ≈ 0.21 (K = 7200)", "In R2 this wing was dotted, which a cold reader took for \"not quoted\""):
        assert needle in f4, needle
    for row in ("| 0.123 | 4550 and 4650 | 1.57 to 1.66 | 1.29 | 0.06 | 1.51 | 0.28 below the lower end | excluded (fit criterion) |",
                "| 0.200 | below 4850 | at most 7.01 (upper bound only: 0.8 F_T lies below the first midpoint) | 3.54 | 0.76 | - | inside (3.47 below the bound) | "
                "accepted, extrapolation (threshold below the lowest quote) |",
                "| 0.373 | 4650 and 4750 | 7.59 to 7.59 (degenerate: the two neighbouring first differences coincide, collinear prices) | 7.71 | 4.73 | 2.86 | "
                "0.13 above the upper end | accepted |",
                "| 0.603 | 4700 and 4900 | 12.44 to 15.44 | 12.27 | 10.44 | 2.00 | 0.17 below the lower end | accepted |",
                "| 0.871 | 4700 and 4900 | 16.13 to 18.56 | 16.53 | 16.03 | 0.10 | inside | accepted |"):
        assert row in f4, row
    assert "| tau | adjacent strike midpoints around 0.8 F_T | quote bracket of Q (%): lower to upper end | NN Q (%) | Black-Scholes Q (%) |" in f4
    assert "(third supporting table below)" in f4 and "(second supporting table below)" in f4 and "in the first supporting table below" in f4
    assert "Dotting of panel (a)" not in f4 and "dotted beyond" not in f4 and "dot only from" not in f4
    # F5: the lead question, tau = 0.123 shown for completeness, the numbers behind "they nearly coincide"
    assert ("Role of the figure (the caption's lead question): do the realised DAX path (P) and the option-implied densities (Q) share the "
            "sign of their asymmetry? A shape comparison only") in f5
    assert "τ = 0.123 is shown although Figure 4 excludes it (it fails the 3-vol-point fit criterion there); the caption says so" in f5
    assert ("the largest pairwise gap between two of them is at most 5.7% of their common peak, whereas the closest of them to N(0,1) is at "
            "least 14.5% of that peak away") in f5
    assert "five option-implied NN densities" in f5 and "five risk-neutral terminal NN densities" in f5
    # A2: the grid minimum is not an optimum
    claim_a2 = re.search(r"\*\*Claim supported.\*\* (.*)", a2).group(1)
    assert "the smallest mean difference on the step grid (the grid minimum), 1.5×10⁻⁴ of the peak, at h = 50" in claim_a2
    assert "with the smallest difference on the step grid, 1.5×10⁻⁴, at h = 50 (the grid minimum)" in a2
    assert "- The grid minimum sits at h = 50, which equals the at-the-money strike spacing" in a2 and "optimal for anything but" in a2
    # section 4: the R3 bullets; section 7: what is left to the user
    s4 = sec("## 4. Provenance", "## 5. Role table")
    for needle in ("- **Revision R3, appearance (after the second cold reader).**", "- **Naming (R3).** One name for e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K²",
                   "- **Figure 2 model (R3).**", "- **Figure 4(a) hatching and the quote-based cross-checks.** In R2 panel (a) was dotted beyond x ≈ 0.21; since R3"):
        assert needle in s4, needle
    s7 = figures_md.split("## 7. Limitations and out-of-scope follow-ups")[1].split("## 8.")[0]
    assert "- Moving Figure 5 to the appendix, or choosing its window otherwise" in s7 and "a user decision" in s7
    assert "- A hollow marker for the extrapolated τ = 0.2 point of Figure 4(b): rejected by a user decision (the filled marker with the † footnote stays)." in s7
    assert "Seed or ensemble bands for the network" in s7 and "An A1 scenario with piecewise-linear" in s7 and "A horizon-aligned Figure 5" in s7


def test_one_name_for_the_density(figures_md, caps):
    """R3: 'NN density' is the only name of e^{r tau} d^2C_NN/dK^2 in the captions and the FIGURES.md prose; 'recovered' (as a name) and
    'price-curvature density' survive only in quoted old text (sections 6 and 8) and in the sentence that retires them."""
    retired = re.compile(r"\brecovered\b|price-curvature|curvature density|network density", re.IGNORECASE)
    for key, text in caps.items():
        assert not retired.search(text), (key, retired.search(text).group(0))
    prose = _prose_without_old_claims(figures_md)
    prose = "\n".join(ln for ln in prose.splitlines() if not ln.startswith("- **Naming (R3).**"))       # the bullet that retires the names
    hits = [(m.group(0), prose[max(0, m.start() - 60):m.end() + 40]) for m in retired.finditer(prose)]
    assert hits == [], hits[:3]
    assert "NN density" in prose and prose.count("NN density") >= 40
    # the generated tables use it too
    ctx = MF.Ctx()
    for name in ("bsb", "bsbskew", "bsbsens", "sources", "bracket"):
        assert not retired.search(MF.TABLES[name](ctx)), name
    for text in (MF.PURPOSE["ivsmile"], MF.PURPOSE["bsbench"], MF.PURPOSE["selfconsistency"]):
        assert not retired.search(text) and "NN density" in text


def test_figures_md_prose_uses_the_current_legend_vocabulary(figures_md, caps):
    """Final R3: the role table and the prose use the legends' words (style.LABELS: 'within rounding bound of zero', 'NN density',
    automatic differentiation), not the retired 'quote precision', 'autodiff' or 'h*' (these survive only in the quoted old text of
    sections 6 and 8 and in the closure rows)."""
    from paper_figures import style as S                                             # noqa: PLC0415
    assert S.LABELS["raw_fd_faded"].strip() == "within rounding bound of zero" and S.LABELS["nn_density"] == "NN density"
    row = next(ln for ln in figures_md.splitlines() if ln.startswith("| `raw_fd_faded` |"))
    assert "the same, faded: within rounding bound of zero" in row and "quote precision" not in row
    nn = next(ln for ln in figures_md.splitlines() if ln.startswith("| `nn` |"))
    assert "NN route (automatic differentiation): NN density, NN price surface" in nn and "autodiff" not in nn
    assert "automatic differentiation against finite differences" in MF.PURPOSE["extraction_check"]
    prose = "\n".join(ln for ln in _prose_without_old_claims(figures_md).splitlines() if not ln.startswith("- **Naming (R3).**"))
    for stale in (r"autodiff\b", r"quote[- ]precision", r"\bh\*", r"within quote"):
        assert not re.search(stale, prose, flags=re.IGNORECASE), (stale, re.search(stale, prose, flags=re.IGNORECASE).group(0))
    for key, text in caps.items():
        assert not re.search(r"autodiff\b|quote[- ]precision|\bh\*", text, flags=re.IGNORECASE), key
    for text in MF.PURPOSE.values():
        assert "autodiff" not in text and "quote precision" not in text


def test_r3_generator_tables_and_calcs():
    """The bracket table is read from data/bsbench.json, the hatch table from the renderers' syntax trees, the calcs from the arrays."""
    ctx = MF.Ctx()
    tab = MF.table_bracket(ctx)
    assert tab.count("\n") == 6 and "7.59 to 7.59 (degenerate" in tab and "at most 7.01 (upper bound only" in tab
    hp = MF.hatch_patterns(ctx)
    assert hp["ivsmile"] == "////" and hp["bsbench"] != hp["ivsmile"] and set(hp) == {"ivsmile", "bsbench"}
    ht = MF.table_hatch(ctx)
    assert f"`{hp['ivsmile']}` (diagonal lines)" in ht and f"`{hp['bsbench']}`" in ht and "the NN line stays solid" in ht
    assert "(no implied vol)" in ht and "33-99% below the market" in ht
    assert MF._const_eval(__import__("ast").parse('x = "\\\\" * 4').body[0].value) == "\\\\\\\\"          # a string times an integer, as in render/bsbench.py
    assert MF._const_eval(__import__("ast").parse('x = "ab" + "c"').body[0].value) == "abc"
    with pytest.raises(ValueError, match="not a constant expression"):
        MF._const_eval(__import__("ast").parse("x = f()").body[0].value)
    assert MF._directed(5.627314300997149, "up") == "5.7" and MF._directed(14.529057665147082, "down") == "14.5"
    assert MF._directed(5.7, "up") == "5.7" and MF._directed(14.5, "down") == "14.5"                 # float noise does not push the rounding
    assert MF.fill("{{calc:real_coincide_pct_ub}}|{{calc:real_gauss_pct_lb}}", ctx) == "5.7|14.5"
    with pytest.raises(ValueError, match="unresolved placeholders"):
        MF.fill("{{calc:nope}}", ctx)


def test_renderer_labels_match_the_figures_md_statements():
    """The R3 appearance statements of FIGURES.md section 4 (legends) rest on constants of the render modules (read as syntax trees)."""
    ctx = MF.Ctx()
    c = lambda key, name: MF._renderer_constant(ctx, key, name)                    # noqa: E731
    assert c("extraction_check", "LABEL_GRID_MIN") == "Grid minimum"
    assert c("ivsmile", "LABEL_REC").startswith("calls reconstructed from NN density") and c("ivsmile", "LABEL_DENS_NN").startswith("reconstructed")
    assert "price below discounted intrinsic value" in c("ivsmile", "LABEL_UNDEFINED")
    assert "s.e." in c("selfconsistency", "LABEL_BAND_SE") and "s.d." in c("selfconsistency", "LABEL_BAND_SD_STRIP")      # the strip legend names both bands
    assert c("bsbench", "DIGITAL_LABEL") == "NN (digital identity)"
    from paper_figures import style as S                                             # noqa: PLC0415
    assert S.LABELS["nn_density"] == "NN density"
    for key in ("dax_rawfd", "selfconsistency", "ivsmile", "bsbench", "realised", "extraction_check"):
        text = open(os.path.join(ctx.pf, "render", key + ".py"), encoding="utf-8").read()
        for m in re.finditer(r'^(LABEL\w*)\s*=\s*r?"([^"]*)"', text, flags=re.M):
            assert "recovered" not in m.group(2).lower(), (key, m.group(1))


def test_generator_rejects_unresolved_placeholders(tmp_path):
    ctx = MF.Ctx()
    with pytest.raises(ValueError, match="unresolved placeholders"):
        MF.fill("a {{PFNoSuchMacro}} b {{caption:Nope}} c {{table:nope}}", ctx)
    assert MF.fill("{{PFTauC}} / {{words:Dax}}", ctx).startswith("0.373 / ")


def test_figures_md_is_deterministic():
    assert MF.build() == MF.build()


def test_no_training_calls_in_the_new_modules():
    from paper_figures import prov
    assert prov.static_no_training_guard() == []
    for name in ("make_numbers.py", "caption_extras.py", "captions_text.py", "make_figures_md.py", "build_all.py"):
        text = open(os.path.join(M.PF, name), encoding="utf-8").read()
        assert not re.search(prov._TRAIN_PATTERN, text), name                  # noqa: SLF001
        assert "import tensorflow" not in text and "import keras" not in text


def test_render_stays_tensorflow_free_with_the_new_modules():
    from paper_figures import prov
    assert prov.assert_render_tf_free()["tensorflow_imported"] is False
