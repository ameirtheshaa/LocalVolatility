"""Integrator tests: numbers macros, final captions, booklet, build driver and FIGURES.md.

Covers make_numbers.py (formatting, hard failures, round trip to data/*.json, bounds), captions.tex (macros,
percent signs, word budget, bare digits, verbatim sentences, forbidden phrases), booklet.tex (structure,
deterministic build), build_all.py (dry run, refusal, --check) and FIGURES.md (up to date, complete).
Everything that depends on a LaTeX or poppler binary is skipped when it is missing.
"""
import hashlib   # figure 6: sha256 of data/realised.npz, computed here and compared with the one the data record
import json
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from paper_figures import build_all as B
from paper_figures import caption_extras as X
from paper_figures import captions_text as C
from paper_figures import make_figures_md as MF
from paper_figures import make_numbers as N
from paper_figures import manifest as M

# Archive split: every test carries @pytest.mark.archive (it reads only files inside paper_figures/) except five that stay
# repository-only: the two that read the deck, the derivation note and the density README (outside paper_figures/), the two that
# call prov.check_model_dirs through build_all.preflight_models, and the --extract dry run that lists the excluded extracts.
# The tests that start pdflatex / poppler or copy os.environ for SOURCE_DATE_EPOCH, TZ and LC_ALL are hermetic and marked.

HAVE_LATEX = shutil.which("pdflatex") is not None
HAVE_POPPLER = shutil.which("pdftoppm") is not None and shutil.which("pdftotext") is not None

CAPTIONS_TEX = os.path.join(M.PF, "captions.tex")
BOOKLET_TEX = os.path.join(M.PF, "booklet.tex")
TABLE_TEX = os.path.join(M.PF, "table5.tex")
TEMPLATE = os.path.join(M.PF, "FIGURES.template.md")
FIGURES_MD = os.path.join(M.PF, "FIGURES.md")
SUFFIXES = ["Dax", "Self", "Ivs", "Bsb", "Real", "Option", "Synth", "Ext", "RealExt"]      # figure 6: Option (Figure 6) after Real; + the supplementary Figure S1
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
@pytest.mark.archive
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
@pytest.mark.archive
def test_format_value_rejects(value, fmt):
    with pytest.raises(ValueError):
        N.format_value(value, fmt)


@pytest.mark.archive
def test_percent_sign_is_rejected():
    with pytest.raises(ValueError, match="percent"):
        N.format_value(0.5, "{:.1%}")


@pytest.mark.archive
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


@pytest.mark.archive
def test_plain_text_rendering():
    assert N.plain_text("-0.17") == MINUS + "0.17"
    assert N.plain_text("6.3\\times10^{-4}") == "6.3\u00d710\u207b\u2074"
    assert N.plain_text("40{,}000") == "40,000"
    assert N.plain_text("+1.90") == "+1.90"


# ============================================================================ hard failures ====
def _entry(macro, path="a.b", fmt="{:.2f}", key="k", **kw):
    return dict(key=key, macro=macro, path=path, fmt=fmt, desc="d", origin="registry", **kw)


META = {"k": {"a": {"b": 1.234, "c": [10, 20, 30], "n": None, "t": "text", "nan": float("nan")}}}


@pytest.mark.archive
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
@pytest.mark.archive
def test_build_macros_hard_failures(entries, needle):
    _, problems = N.build_macros(entries, META)
    assert problems and any(needle in p for p in problems), problems


@pytest.mark.archive
def test_bound_violation_is_a_hard_failure(monkeypatch):
    monkeypatch.setitem(X.BOUNDS, "PFTight", "upper")
    meta = {"k": {"a": {"b": 2.2102e-3}}}
    _, problems = N.build_macros([_entry("PFTight", "a.b", "sci1")], meta)         # 2.2e-3 < 2.2102e-3
    assert problems and "true upper bound" in problems[0]
    _, ok = N.build_macros([_entry("PFTight", "a.b", "sci1", bound="upper")], meta)  # directed rounding
    assert ok == []


@pytest.mark.archive
def test_cli_fails_cleanly_on_missing_data(tmp_path, capsys):
    assert N.main(["--out-dir", str(tmp_path), "--data-dir", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().err
    assert not (tmp_path / "paper_numbers.tex").exists()


@pytest.mark.archive
def test_cli_writes_both_files(tmp_path):
    assert N.main(["--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "paper_numbers.tex").read_text() == N.render_tex(N.make())
    assert (tmp_path / "paper_numbers.json").read_text() == N.render_json(N.make())


# ============================================================================== registries ====
@pytest.mark.archive
def test_every_macro_is_defined_exactly_once_with_a_letters_only_name(macros):
    names = [m["macro"] for m in macros]
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"PF[A-Za-z]+", n) for n in names)
    tex = N.render_tex(macros)
    defined = re.findall(r"^\\newcommand\{\\(PF[A-Za-z]+)\}\{", tex, flags=re.M)
    assert defined == names and len(defined) == len(set(defined))


@pytest.mark.archive
def test_macro_count_is_the_sum_of_the_parts(macros):
    entries = N.collect_entries()
    assert len(macros) == len(entries)
    n_registry = sum(len(N._load_registry(os.path.join(M.PF, "pfnumbers", k + ".py"), k))
                     for k in N.registry_keys())
    n_general = len(X.GENERAL) + len(X.FIGURE_NUMBER_MACROS)
    assert len(macros) == n_registry + n_general + len(X.EXTRAS)
    assert N.registry_keys() == KEYS                                  # one registry per figure, paper order


@pytest.mark.archive
def test_registry_entries_are_well_formed():
    for key in KEYS:
        for e in N._load_registry(os.path.join(M.PF, "pfnumbers", key + ".py"), key):
            assert set(e) >= {"macro", "path", "fmt", "desc"} and e["desc"].strip(), (key, e)
            assert re.fullmatch(r"PF[A-Za-z]+", e["macro"]), e


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
def test_formatted_bodies_are_latex_safe(macros):
    for m in macros:
        body = m["formatted"]
        assert "%" not in body and body.count("{") == body.count("}"), m["macro"]
        if m["kind"] == "math":
            rest = re.sub(r"\\times10\^\{-?\d+\}", "", body).replace("{,}", "")
            assert re.fullmatch(r"[-+]?\d+(\.\d+)?", rest), (m["macro"], body)


@pytest.mark.archive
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


@pytest.mark.archive
def test_json_record_fields(macros):
    rec = json.loads(N.render_json(macros))
    assert set(rec) == {m["macro"] for m in macros}
    for name, r in rec.items():
        assert {"value", "formatted", "source", "path", "desc", "kind"} <= set(r), name
        assert r["desc"].strip() and r["source"] and r["path"], name
        assert not (isinstance(r["value"], float) and math.isnan(r["value"])), name


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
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
    assert bq[1]["Q_ub_pct_bound"] >= bq[1]["Q_ub_pct"]
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(bq[1]["Q_ub_pct"], 100.0 * bq[1]["Q_ub"], rtol=1e-14, atol=1e-15)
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


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
def test_float_noise_does_not_break_a_bound():
    """13.200000000000001 (an exact 13.2%) must print 13.2 as an upper bound, not 13.3."""
    plain, tex, shown = N.format_value(13.200000000000001, "{:.1f}", bound="upper")
    assert plain == "13.2" and N.is_upper_bound(shown, 13.200000000000001)
    assert N.format_value(13.200000000000001, "{:.1f}", bound="lower")[0] == "13.2"
    assert not N.is_upper_bound(13.2, 13.21) and not N.is_lower_bound(13.21, 13.2)


@pytest.mark.archive
def test_consistency_with_manifest_is_enforced(metas, monkeypatch):
    assert N.consistency_problems(metas) == []
    bad = json.loads(json.dumps(metas))
    bad["dax_rawfd"]["S0"] = 1.0
    assert any("S0" in p for p in N.consistency_problems(bad))


@pytest.mark.archive
def test_out_paper_numbers_are_up_to_date(macros):
    tex, js = os.path.join(M.PF, "out", N.TEX_NAME), os.path.join(M.PF, "out", N.JSON_NAME)
    if not (os.path.isfile(tex) and os.path.isfile(js)):
        pytest.skip("out/paper_numbers.* not built yet (python -m paper_figures.build_all)")
    assert open(tex, encoding="utf-8").read() == N.render_tex(macros)
    assert open(js, encoding="utf-8").read() == N.render_json(macros)


# ================================================================================= captions ====
@pytest.mark.archive
def test_captions_define_exactly_the_nine_macros(src):   # figure 6: nine captions (the eight of the figure set and S1); the name said eight
    raw = C.read_captions()
    assert sorted(raw) == sorted("PFcap" + s for s in SUFFIXES)
    assert [m for m, *_ in C.CAPTION_MACROS.values()] == ["PFcap" + s for s in SUFFIXES]
    assert re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", src) == ["PFcap" + s for s in SUFFIXES]


@pytest.mark.archive
def test_every_pf_macro_used_in_the_captions_is_defined(src, nums):
    used = set(re.findall(r"\\(PF[A-Za-z]+)", src)) - {"PF" + "cap" + s for s in SUFFIXES}
    assert used and not (used - set(nums)), sorted(used - set(nums))


@pytest.mark.archive
def test_no_unescaped_percent_sign(src):
    assert not re.search(r"(?<!\\)%", src)
    assert "\\%" in src


@pytest.mark.archive
def test_macros_are_never_followed_by_whitespace(src):
    """TeX swallows the space after a control word: every macro is followed by {}, punctuation or math."""
    assert not re.search(r"\\PF[A-Za-z]+\s", src)
    assert not re.search(r"\\PF[A-Za-z]+$", src, flags=re.M)


@pytest.mark.archive
def test_only_the_known_figure_labels_are_referenced(src):
    labels = set(re.findall(r"\\ref\{([^}]*)\}", src))
    assert set(C.LABELS) == {"fig:dax", "fig:self", "fig:ivs", "fig:bsb", "fig:real", "fig:option", "fig:synth", "fig:ext", "fig:realext"}   # figure 6: fig:option added
    assert C.TABLE_LABELS == {"tab:real": "5"}                          # Table 5, the values behind Figures 5 and S1 (table5.tex)
    assert labels and labels <= set(C.LABELS) | set(C.TABLE_LABELS) and "tab:real" in labels
    assert "\\label" not in src and "\\cite" not in src
    raw = C.read_captions()
    assert "\\ref{fig:synth}" in raw["PFcapDax"] and "\\ref{fig:ivs}" in raw["PFcapBsb"]


CAPTION_WORDS = (70, 225)                         # revision R3: was 70-140, 70-185, 70-190, 70-200, 70-210, 70-220


@pytest.mark.archive
def test_caption_word_budget_is_70_to_225(caps):
    lo, hi = CAPTION_WORDS
    for key, text in caps.items():
        tokens, words = C.word_counts(text)
        assert lo <= tokens <= hi and lo <= words <= hi, (key, tokens, words)
    assert len(caps) == 9                                  # figure 6: nine captions, the eight of the figure set and the supplementary Figure S1 (was 8)


@pytest.mark.archive
def test_template_states_the_current_caption_budget():
    tpl = open(TEMPLATE, encoding="utf-8").read()
    assert "Each caption has 70 to 225 words." in tpl
    assert tpl.count("**Left out of the caption for length (70-225 words).**") == 8                    # figure 6: eight figures (was 7); Figure S1 has no such block
    for old in ("70-140", "70 to 140", "70-185", "70 to 185", "70-190", "70 to 190", "70-200", "70 to 200",
                "70-210", "70 to 210", "70-220", "70 to 220"):
        assert old not in tpl, old
    src = open(CAPTIONS_TEX, encoding="utf-8").read()
    assert "Word budget: 70 to 225 words each" in src
    for old in ("70 to 140", "70 to 185", "70 to 190", "70 to 200", "70 to 210", "70 to 220"):
        assert old not in src, old


@pytest.mark.archive
def test_captions_have_no_bare_digits(src):
    s = re.sub(r"\\iffalse.*?\\fi", "", src, flags=re.S)
    s = re.sub(r"\\newcommand\{\\PFcap[A-Za-z]+\}", "", s)
    s = re.sub(r"\\ref\{[^}]*\}|\\PF[A-Za-z]+", "", s)
    allowed = [r"\^\{?[+-]?2\}?", r"\^1", r"_\{?[012]\}?", r"4\\epsilon", r"5/50/95", r"95th", r"\\pm2",
               r"N\(0,1\)", r"float32", r"lag-1", r"eq\.~4\.1", r"1\+e", r"1/\\sqrt", r"25/50/75"]
    for a in allowed:
        s = re.sub(a, "", s)
    assert re.findall(r"\d+", s) == []


@pytest.mark.archive
def test_captions_expand_to_clean_text(caps):
    for text in caps.values():
        assert not re.search(r"[\\{}$]", text)
        assert text == norm(text) and "~" not in text and "--" not in text


@pytest.mark.archive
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


# correction pass v2: "adopted" replaces "predefined" (the margin was never committed, so "predefined" cannot be verified)
VERBATIM_FOOTNOTE = ("At \u03c4 = 0.2, 0.8F_T = 4639, which is 161 points below the lowest quoted strike K = 4800, "
                     "within the adopted 250-point support margin.")
# the canonical unit-mass sentence (correction pass v2): the exact text of the deck, FIGURES, the derivation note and the density README
CANONICAL_UNIT_MASS = ("The exp_k ansatz fixes the K = 0 call value and slope, and hence the left-boundary contribution to density "
                       "normalization, by construction. Unit mass follows when the far-tail call slope vanishes, which the ansatz does "
                       "not enforce on its own; it also does not enforce C(K) \u2192 0 as K \u2192 \u221e. On the finite numerical grid, "
                       "0.9995\u20130.9996 of the density mass is retained.")
VERBATIM_IVS = ("At \u03c4 = 0.123, the network genuinely underprices several deep-in-the-money calls. Their "
                "unusually large implied-volatility errors are amplified by the very low vega in this region; three "
                "reconstructed prices fall slightly below discounted intrinsic value and therefore have no defined "
                "implied volatility.")


@pytest.mark.archive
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
           "lowest quoted strike $K=\\PFBsbLowB$, within the adopted \\PFBsbMargin-point support margin." in flat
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


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
def test_bound_word_checker_logic(nums):
    assert re.findall(UPPER_WORDS, r"at most \PFXSelfMaxGapMeanPct\% and up to $\PFIvsMaxCfCnn$ within the bound") == \
        ["PFXSelfMaxGapMeanPct", "PFIvsMaxCfCnn"]
    assert re.findall(OVER_PERCENT, r"over \PFSelfFracOutsidePct\% of the window, pooled over \PFDaxNTau{} maturities") == \
        ["PFSelfFracOutsidePct"]
    assert not _is_bound(nums, "PFDaxNTau", "upper") and _is_bound(nums, "PFXSelfMaxGapMeanPct", "upper")


@pytest.mark.archive
def test_caption_facts_come_from_the_macros(caps, nums):
    """Revision R3 captions: every number below is the printed value of a macro (pinned here by wording)."""
    re_s1 = caps["realised_extended"]
    d, sf, iv, bs, rl, sy, ex = (caps[k] for k in ("dax_rawfd", "selfconsistency", "ivsmile", "bsbench", "realised",
                                                   "synth_benchmark", "extraction_check"))
    # Figure 1: the maturity is named with its selection reason; the K range of the static-arbitrage statement is the one of THIS maturity
    # second cold read: the notation (S₀, r, the forward, τ in years) and the source of the prices (undocumented) are in the first sentences
    # cold read 3: T = τ and the forward F_T are defined once, Q next to the NN density; for the 225-token budget the misfit clause, the "0.001",
    # "of the prices", "The" before 62 and "τ =" before 0.871 are gone (the lowest misfit is stated in the notes of FIGURES.md)
    # redesign 2026-11-02: the caption names the legend words of the redesigned Figure 1 ("Market", "NN fit", "NN", "Finite difference")
    assert d.startswith("DAX calls, 7 August 2001; S₀ = 5752.51, r = 0.04; T = τ, the time to expiry in years; forward F_T = S₀e^(rT); "
                        "τ = 0.373 (widest quoted strike range). (a) Market: 62 reported prices (source not documented in the data); "   # redesign 2026-11-02:
                        "NN fit: price curve. (b) NN density e^(rτ)∂²C_NN/∂K² (Q, the risk-neutral measure; automatic differentiation); "   # redesign 2026-11-02:
                        "Finite difference: three-point second differences, lighter within the rounding bound e^(rτ)4ε/(h₁h₂) of zero")   # redesign 2026-11-02:
    assert "automatic differentiation)" in d and "autodiff" not in d
    assert "shaded" not in d and "faded" not in d and "(dotted outside)" in d      # redesign 2026-11-02: no shading; the lighter diamonds; the dotted ends
    assert "(h₁, h₂ adjacent strike spacings; ε = 0.0005, half the reporting step), covering rounding only" in d
    assert "largest 5.5× the NN peak; 2.7–6.9× across maturities) between within-bound values" in d
    assert "(30 of 60 here; 33 of 56 at τ = 0.123 to 6 of 31 at 0.871)" in d
    assert "Over all maturities 36 of 207 are negative, none beyond the bound: unresolved in sign, not a negative probability." in d
    assert "(8 collinear to rounding, K = 5850–6200), so curvature collects at the kinks and prices alone do not determine the density at this spacing." in d
    assert ("The NN density, one smooth estimate fitting them to 2.1 index points RMS, is non-negative inside the quoted strikes "
            "(dotted outside); far below them (K ≈ 540–1990 at τ = 0.373; the same sign at every maturity) its implied "      # redesign 2026-11-02:
            "distribution function dips slightly below zero, a static-arbitrage violation (Figure 3).") in d
    assert d.endswith("Figure A1 tests accuracy under i.i.d. noise, not piecewise-linear prices.")
    # Figure 2: the model, both bands, the explicit conclusion, "suggests a small systematic difference"
    # redesign 2026-11-02: the legend words of the redesigned Figure 2 are "From prices", "From volatility", "Simulation variation", "Difference"
    assert sf.startswith("(a) τ = 0.373. From prices: NN density (price-curvature density; clipped at zero, renormalised), dotted outside the "   # redesign 2026-11-02:
                         "trained range; From volatility: terminal law simulated from the local-volatility network trained with it through "   # redesign 2026-11-02:
                         "the Dupire equation (16-run mean, 40,000 antithetic Euler paths each); both smoothed with the same Gaussian kernel.")   # redesign 2026-11-02:
    assert ("Simulation variation: ±2 s.d. of a single run (empirical sampling variability, not a confidence interval).") in sf   # redesign 2026-11-02: the user's required wording: "empirical sampling variability"
    assert ("The densities differ by at most 0.79% of the peak; the 16-run mean resolves the difference (beyond ±2 s.e., its Monte Carlo error) "   # redesign 2026-11-02:
            "over 25% of the plotted strikes, though within the simulation variation.") in sf   # redesign 2026-11-02: the residual strip is gone: the claim is in words
    assert ("(b) Difference: Kolmogorov–Smirnov distance between each run's paths and the NN density's distribution function, averaged over "   # redesign 2026-11-02:
            "runs, at the five maturities (not to scale). Simulation variation: median to 95th percentile of each run's distance from the other "   # redesign 2026-11-02:
            "15 pooled, a Monte Carlo reference that cannot detect bias shared by all runs.") in sf   # redesign 2026-11-02:
    assert ("Distances are small (0.0034–0.0057) but exceed the reference at τ = 0.123 (15 of 16 runs above its 95th percentile, "   # redesign 2026-11-02:
            "also with an 8-fold smaller step) and less strongly at τ = 0.200 (7 of 16).") in sf
    for gone in ("Upper:", "Lower:", "Light band", "Shading", "dots", "diamonds", "boxes", "ticks", "dark", "strip"):   # redesign 2026-11-02: the removed elements are not described
        assert gone not in sf, gone   # redesign 2026-11-02:
    assert ("Single runs do not clearly resolve a difference at τ ≥ 0.373; pooling all 640,000 paths suggests a small systematic "
            "difference at every maturity (pooled KS 1.6×10⁻³–3.5×10⁻³).") in sf
    assert sf.endswith("KS is not a direct measure of the Dupire-equation residual.")
    assert "indicates" not in sf and "indication" not in sf and "significan" not in sf          # never a significance claim from single runs
    assert "recovered" not in sf and "scaled reference" not in sf and "1/√" not in sf
    # correction pass v2: the one allowed use of "price-curvature" in a caption is the gloss at the first mention of the NN density
    assert sf.count("price-curvature") == 1 and "NN density (price-curvature density; clipped at zero, renormalised)" in sf
    # Figure 3 ("reconstructed", pooled over all five maturities, the identity as an exact sentence)
    # redesign 2026-11-02: the legend words of the redesigned Figure 3 are "Market", "From density" (top row) and "Difference" (bottom row); the
    # redesign 2026-11-02: crosses, the reconstructed-minus-NN line and the hatching are gone, so the float32 claim is stated in words
    assert iv.startswith("(a)–(c) Top: Market, the observed implied volatilities (dots), and From density, those of calls reconstructed from "   # redesign 2026-11-02:
                         "the NN density (line). Bottom: Difference, From density minus Market (vol points), in-sample (RMSE 1.77 vol "   # redesign 2026-11-02:
                         "points pooled over all five maturities; 214 of 217 defined); the reconstruction reproduces the NN call prices "   # redesign 2026-11-02:
                         "within float32 noise (at most 6.3×10⁻⁴ index points).")   # redesign 2026-11-02:
    for gone in ("crosses", "Hatching", "hatch", "reconstructed minus NN", "NN minus market"):   # redesign 2026-11-02: the removed elements are not described
        assert gone not in iv, gone   # redesign 2026-11-02:
    # second cold read: the maturity of the K range is stated ("here below K ≈ 3400" did not say which panel; 540–1990 is the τ = 0.373 range of Figure 1)
    assert ("Such prices violate static no-arbitrage: at every maturity the network's implied distribution function "   # redesign 2026-11-02: "Hatching marks them." is gone
            "1+e^(rτ)∂C_NN/∂K is slightly negative below the quoted strikes (down to −3.0×10⁻⁴; below K ≈ 3400 at τ = 0.123 "
            "(at τ = 0.373, K ≈ 540–1990; Figure 1)), and the price minus "
            "discounted intrinsic value is the discounted integral of that function up to the strike.") in iv
    assert "here below" not in iv
    assert "deficit" not in iv                                         # the identity is stated exactly: price minus discounted intrinsic value
    assert ("(τ = 0.373: from K = 7200, x ≈ 0.21, NN prices 33–99% below the market, −1.1 to −3.9 vol points; "
            "τ = 0.871: from K = 8400, −0.9 to −2.4 vol points) is a calibration misfit inherited by the density, "
            "not an extraction error;") in iv
    assert "at τ = 0.123 the far-upside error, on market prices up to 0.24 index points, has opposite sign." in iv      # cold read 3: two function words for the budget
    assert "tiny" not in iv and "8200" not in iv and "recovered" not in iv                  # the old "beyond K = 8200, at tiny prices"
    # Figure 4 (redesign 2026-11-02: the legend words "Recovered" and "Black–Scholes"; the hatching, the bracket bars and the arrow are gone, so the
    # redesign 2026-11-02: right tail and the model-free brackets are stated in words; "NN" naming, verbatim footnote)
    assert bs.startswith("(a) T = τ = 0.373, density of x = log(S_T/F_T): Recovered, the NN density (unclipped), against Black–Scholes at the market "   # redesign 2026-11-02:
                         "at-the-money-forward implied volatility (21.0%); heavier left tail below x ≈ −0.26. The right tail is not interpreted "   # redesign 2026-11-02:
                         "(upside shortfall, Figure 3).")   # redesign 2026-11-02:
    assert ("(b) Q(S_T < 0.8F_T): Recovered, the NN digital 1+e^(rτ)∂C_NN/∂K at K = 0.8F_T (central difference), against Black–Scholes N(−d₂). "   # redesign 2026-11-02:
            "First differences of the quotes give model-free brackets (at τ = 0.2 an upper bound).") in bs   # redesign 2026-11-02:
    for gone in ("hatch", "black bars", "arrow", "digital identity", "quote first differences"):   # redesign 2026-11-02: the removed elements are not described
        assert gone not in bs, gone   # redesign 2026-11-02:
    assert ("Among accepted maturities whose threshold lies inside the quotes, the excess is clearest at intermediate ones: "
            "7.7% against 4.7% (τ = 0.373) and 12.3% against 10.4% (τ = 0.603). The brackets alone show it; the NN lies within "
            "0.2 percentage points of them, just below the τ = 0.603 bracket.") in bs
    assert ("At τ = 0.871 (16.5% against 16.0%) the excess equals the effect of a 0.4-vol-point change in at-the-money volatility; "
            "at τ = 0.2† it rests on extrapolation (3.5% against 0.8%).") in bs
    assert "Open marker: τ = 0.123, excluded (nearest-quote implied-volatility error 4.12 vol points, above the 3-vol-point tolerance)." in bs
    assert "predefined" not in bs and bs.endswith("within the adopted 250-point support margin.")
    assert ("Quantile skewness of S_T (5/50/95%, τ ≥ 0.2): NN −0.17 to −0.15, Black–Scholes +0.07 to +0.17; first differences of the "
            "quotes confirm the negative sign at every accepted maturity.") in bs
    assert bs.count("T = τ") == 1 and "S_τ" not in bs and "F_τ" not in bs         # "T = tau" is stated once
    assert "dotted" not in bs and "recovered" not in bs      # redesign 2026-11-02: "Recovered" is now allowed (below), "recovered" in lower case never
    # redesign 2026-11-02: "Recovered" is the Figure 4 legend word (design brief): twice, once per panel, always glossed (the NN density; the NN digital)
    assert bs.count("Recovered") == 2 and "Recovered, the NN density (unclipped)" in bs and "Recovered, the NN digital" in bs   # redesign 2026-11-02:
    # Figure 5 (the lead question, "NN densities", tau = 0.123 shown for completeness)
    # (correction pass v2: the horizon-aligned window at the model rate; the same 5/50/95% statistic for both curves; the quartile form
    #  is named but no quartile number is quoted; the full window is Figure S1)
    assert rl.startswith("Do the realised DAX path (P) and the option-implied densities (Q) share the sign of their asymmetry? Realised: "
                         "kernel density of the 221 daily closes from 7 Aug 2001 to 21 Jun 2002, discounted at 4.0% and standardised; the "
                         "occupation distribution of one serially dependent path under the physical measure P. Implied: the five NN terminal "
                         "densities of 7 August 2001 under Q, light to dark with maturity (they nearly coincide; τ = 0.123, excluded from "
                         "Figure 4, is shown for completeness), each standardised by its own mean and s.d.")
    assert "(clipped mass at most 7.51×10⁻⁴)" in rl and "≤" not in rl
    assert "Both are negatively asymmetric on the 5/50/95% quantile measure: realised −0.29, implied −0.17 to −0.15." in rl
    assert ("The 25/50/75 quartile form is near zero for the realised curve and larger in magnitude for the implied curves; its values are in "
            "Table 5.") in rl and "FIGURES.md" not in rl and "also negative" not in rl          # cold read 3: near zero, not "also negative"
    assert "The window ends at the longest expiry; the full 316-close window (Figure S1) runs 4.4 months further." in rl
    assert ("A shape comparison only: P and Q differ; the realised curve is one path with lag-1 autocorrelation 0.97, the effective sample size "
            "is 3.6 (Table 5) and no sampling interval is given; standardisation hides its 34% peak-to-trough fall; and no forecast or "
            "goodness-of-fit is implied.") in rl                                # cold read 3: the effective sample size and the missing interval
    assert "3.4" not in rl and "recovered" not in rl and "Bowley" not in rl and "0.993" not in rl and "316 daily closes" not in rl
    # the supplementary Figure S1: the full window at the original rate, the aligned value at the same rate and the main value at the model rate
    # second cold read: the rate is stated in words, with the same-rate comparison and the 4.0% value; cold read 3: it is the rate of "the earlier
    # version of this figure" (not "the original analysis"), and the shape of the realised curve is named (a shoulder on its left flank, no z value)
    assert re_s1.startswith("Sensitivity to the realised window. Same construction as Figure 5, but the realised window runs from 7 Aug 2001 "
                            "to 1 Nov 2002 (316 closes), which extends 4.4 months beyond the longest expiry. Discounted at 4.5%, the rate of "
                            "the earlier version of this figure; Figure 5 uses the model rate, 4.0%.")
    assert ("The additional observations strengthen the negative realised skew: 5/50/95% quantile skewness −0.55 here, against −0.27 for "
            "the aligned window at the same 4.5% rate (−0.29 in Figure 5 at 4.0%); at 4.0% the full-window value is −0.56 (Table 5). "
            "The realised curve's shape also departs from the implied curves, with a shoulder on its left flank. "
            "A sensitivity result, not the main comparison.") in re_s1
    assert "recovered" not in re_s1 and "Bowley" not in re_s1
    # Figure A1 (unchanged by R3)
    assert "(within 0.037 index points of the fine-grid truth), plus independent Gaussian implied-volatility noise (unrounded)" in sy
    assert "(b) is the pre-specified realisation (seed 1), which happens to give the largest finite-difference error of the 10 cases " \
           "at this level (631%; median 269%); NN 0.88% (median 0.93%); triangles: 41 off-scale values." in sy
    assert "(bars: min–max over 5 maturities × 2 seeds)" in sy
    assert "(0.19% against 1.08%; truncation error of the three-point stencil) but degrade with noise (111%, 269%, 825%; 77, 138 and 188 of 414 values negative)" in sy
    assert sy.startswith("Known-density benchmark: the paper's synthetic local volatility, eq. 4.1, on the 7 August 2001 DAX strike ladder;")
    assert "The NN stays at 0.93–1.63% median (worst 3.55%)" in sy
    assert "(τ = 0.123: up to 13.2% of points, negative mass up to 1.3×10⁻³)" in sy
    # Figure A2 ("grid minimum": the smallest value on the step grid, not an optimum)
    assert "−1.97 (h ≤ 1, 4 points) and +1.90 (h ≥ 200, 3 points)" in ex
    assert "for the DAX price network of Figure 1, where AD is the nested automatic second derivative" in ex      # cold read 3
    assert ("The smallest difference on the step grid, 1.5×10⁻⁴, is at h = 50 (vertical line), which is also the at-the-money strike "
            "spacing of the quotes: differencing the smooth network at that spacing agrees with automatic differentiation") in ex
    assert "so the spikes of Figure 1(b) come from the prices, not from finite differencing as such." in ex
    assert "Figure 4's digital probability uses a first difference of the network prices." in ex
    assert "optimum" not in ex and "h*" not in ex
    # the two-decimal ranges are the registry's bounds-safe values
    assert nums["PFRealisedQskewImpliedLo"]["plain"] == "−0.17" and nums["PFBsbQskewRecAccMin"]["plain"] == "−0.17"
    assert "paired excess" not in " ".join(caps.values()).lower()
    # revision R3: one name for the density in every caption; correction pass v2: the one gloss "(price-curvature density; ...)" at the
    # first mention in the Figure 2 caption is the only use of "price-curvature", and it never replaces the name
    for key, text in caps.items():
        low = text.lower()
        assert "recovered density" not in low and "network density" not in low, key
        assert low.count("price-curvature") == (1 if key == "selfconsistency" else 0), key


@pytest.mark.archive
def test_conditional_caption_claims_follow_the_data(caps, metas, nums):
    """A claim that holds only while a figure agent's boolean is true is tested twice: the caption must carry the claim
    exactly when the boolean is true, and the boolean must be true (the test fails if it ever becomes false)."""
    dax, bsb, real, ext = metas["dax_rawfd"], metas["bsbench"], metas["realised"], metas["extraction_check"]
    # F1: "widest quoted strike range" (cold read 3: the caption keeps this reason only; "lowest price misfit of the five maturities" is stated in the
    # notes of FIGURES.md, for the 225-token budget, and still holds)
    assert dax["rep_is_widest_quoted_range"] is True and dax["rmse_rep_is_lowest"] is True
    assert ("(widest quoted strike range)" in caps["dax_rawfd"]) == dax["rep_is_widest_quoted_range"]
    assert "lowest price misfit" not in caps["dax_rawfd"]
    widths = [p["quoted_width"] for p in dax["per_tau"]]                      # recomputed, independent of the boolean
    assert widths.index(max(widths)) == dax["i_rep"] and dax["tau_rep"] == 0.373 and widths.count(max(widths)) == 1
    rmses = [p["nn_price_rmse"] for p in dax["per_tau"]]
    assert rmses.index(min(rmses)) == dax["i_rep"] and abs(min(rmses) - dax["rep"]["nn_price_rmse"]) < 1e-12
    # F1 (R3): the K range of the static-arbitrage statement belongs to THIS maturity: negative only far below the quoted strikes
    sa = metas["ivsmile"]["static_arbitrage"]
    sa_rep = sa["per_tau"][dax["i_rep"]]
    assert sa_rep["all_neg_outside_quoted"] is True and sa_rep["n_neg_inside_quoted"] == 0 and sa_rep["q_min"] < 0
    assert sa_rep["K_neg_hi_r10"] < sa_rep["lowest_quote"] and sa_rep["gap_neg_hi_to_lowest_quote"] > 1000          # "far below"
    # cold read 3: "(K ≈ 540–1990 at τ = 0.373; the same sign at every maturity)" -- the sign is recomputed over all five maturities
    neg_all_maturities = len(sa["per_tau"]) == 5 and all(
        q["n_neg"] > 0 and q["q_min"] < 0 and q["all_neg_outside_quoted"] and q["n_neg_inside_quoted"] == 0 and q["K_neg_hi"] < q["lowest_quote"]
        for q in sa["per_tau"])
    assert neg_all_maturities
    assert ("far below them (K ≈ 540–1990 at τ = 0.373; the same sign at every maturity) its implied distribution function dips slightly "
            "below zero" in caps["dax_rawfd"]) == (sa_rep["all_neg_outside_quoted"] and sa_rep["K_neg_hi_r10"] < sa_rep["lowest_quote"]
                                                  and neg_all_maturities)
    # ... and "is non-negative inside the quoted strikes" holds while the pooled count of negative NN grid points inside the quoted strikes is 0
    assert nums["PFDaxNNnegQuoted"]["value"] == 0 == dax["pooled"]["nn_neg_quoted"]
    assert ("is non-negative inside the quoted strikes" in caps["dax_rawfd"]) == (nums["PFDaxNNnegQuoted"]["value"] == 0)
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
    # redesign 2026-11-02: the residual strip with its s.e. band is gone; the same conditional claim is stated in words in the caption
    assert (("the 16-run mean resolves the difference (beyond ±2 s.e., its Monte Carlo error) over 25% of the plotted strikes, though "   # redesign 2026-11-02:
             "within the simulation variation") in caps["selfconsistency"]) == (resolved_by_mean and within_single_run)   # redesign 2026-11-02:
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
            assert b["kind"] == "upper_bound" and abs(b["Q_ub_pct"] - 100.0 * qj[0]) < 1e-9, tau
            # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
            np.testing.assert_allclose(b["m_b"], mid[0], rtol=1e-14, atol=1e-15, err_msg=str(tau))
            assert bsb["per_tau"][i]["Q_rec_pct"] < b["Q_ub_pct"] and bsb["per_tau"][i]["Q_bs_pct"] < b["Q_ub_pct"]
            continue
        ia = int(np.searchsorted(mid, kstar, side="right") - 1)
        lo, hi = 100.0 * min(qj[ia], qj[ia + 1]), 100.0 * max(qj[ia], qj[ia + 1])
        assert b["kind"] == "bracket", tau
        np.testing.assert_allclose((b["m_a"], b["m_b"]), (mid[ia], mid[ia + 1]), rtol=1e-14, atol=1e-15, err_msg=str(tau))   # tolerance as above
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
    assert abs(pp[ia - 1] - 2.0 * pp[ia] + pp[ia + 1]) <= 0.0011
    # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
    np.testing.assert_allclose(kk[ia + 1] - kk[ia], kk[ia] - kk[ia - 1], rtol=1e-14, atol=1e-15)
    # ... the margin at tau = 0.871 is small (0.10 percentage points) but far above the rounding half-width of one first difference
    assert abs(bq[4]["Q_lo_pct"] - bq[4]["bs_pct"] - 0.10) < 0.005 and bq[4]["Q_lo_pct"] - bq[4]["bs_pct"] > 50 * bq[4]["rounding_halfwidth_pp"]
    assert nums["PFBsbBrRoundMax"]["bound"] == "upper" and bq[1]["rounding_halfwidth"] <= qs["rounding_halfwidth_max_bound"] == 1.1e-5
    # F4 (R3): at tau = 0.123 (excluded) the NN lies below its bracket, "consistent with the exclusion"
    assert bq[0]["nn_inside"] is False and bq[0]["nn_minus_lo_pp"] < 0 and bsb["acceptance"]["failed_taus"] == [0.123]
    # redesign 2026-11-02: F4 (final): "model-free brackets (at tau = 0.2 an upper bound)": only tau = 0.2 has an upper bound alone.
    # redesign 2026-11-02: the brackets are not drawn any more (no black bars, no grey bracket for the excluded tau = 0.123, no arrow): the renderer reads
    # redesign 2026-11-02: no b_br_* array, the data keep them, and ROLE["zero"] is the thin 0.8 F_T line of panel (a) only; the claim is stated in words
    rsrc = open(os.path.join(M.PF, "render", "bsbench.py"), encoding="utf-8").read()   # redesign 2026-11-02:
    arrays_read = set(re.findall(r'arrays\["(\w+)"\]', rsrc))   # redesign 2026-11-02:
    assert arrays_read and not any(n.startswith("b_br_") for n in arrays_read) and bsb["acceptance"]["failed_taus"] == [0.123]   # redesign 2026-11-02:
    from paper_figures import data_io as _dio_b   # redesign 2026-11-02:
    assert {"b_br_lo", "b_br_hi", "b_br_ub"} <= set(_dio_b.load_data("bsbench")[0])   # redesign 2026-11-02: the brackets stay in data/bsbench.npz
    assert ("(at τ = 0.2 an upper bound)" in caps["bsbench"]) == ([b["kind"] for b in bq] == ["bracket", "upper_bound", "bracket", "bracket", "bracket"])
    # F4 (second cold read): "just below the τ = 0.603 bracket": the largest distance of the NN from its bracket over the accepted maturities with the
    # threshold inside the quotes is at τ = 0.603, and there the NN lies below the lower end (at τ = 0.373 it lies above the degenerate bracket)
    assert qs["nn_within_bracket_tol_pp_tau"] == 0.603 and bq[3]["nn_inside"] is False and bq[3]["nn_minus_lo_pp"] < 0 < bq[2]["nn_minus_lo_pp"]
    assert abs(bq[3]["nn_outside_pp"] - nums["PFXBsbNnOutD"]["value"]) < 1e-12 and nums["PFXBsbNnOutD"]["plain"] == "0.17"
    assert ("just below the τ = 0.603 bracket" in caps["bsbench"]) == (qs["nn_within_bracket_tol_pp_tau"] == 0.603 and bq[3]["nn_minus_lo_pp"] < 0)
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
    # F5 (correction pass v2): the full-window facts (all 67 closes more than one s.d. below the mean fall after the expiry; the moment skewness
    # depends on the extrapolated lower tail at every maturity) are statements of FIGURES.md and of the Figure S1 notes, no longer of the caption
    al = real["aligned"]
    assert al["all_zlow_after_expiry"] is True and al["n_zlow_after_expiry"] == al["n_zlow_full"] == 67
    assert "every close more than one s.d. below the mean falls after it" not in caps["realised"]
    assert nums["PFRealisedZlowAfterN"]["value"] == nums["PFRealisedZlowN"]["value"]
    assert real["derived"]["moment_skew_extrapolation_dependent_all"] is True
    assert "depends on the extrapolated lower tail" not in caps["realised"]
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


@pytest.mark.archive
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


@pytest.mark.archive
def test_no_paired_excess_anywhere():
    for path in (CAPTIONS_TEX, BOOKLET_TEX, TEMPLATE, FIGURES_MD):
        if os.path.isfile(path):
            assert "paired excess" not in open(path, encoding="utf-8").read().lower(), path


# ============================================================ claims made in FIGURES.md prose ====
@pytest.mark.archive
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


@pytest.mark.archive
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
@pytest.mark.archive
def test_booklet_tex_structure():
    s = open(BOOKLET_TEX, encoding="utf-8").read()
    assert "\\pdfinfoomitdate=1" in s and "\\pdftrailerid{}" in s and "\\pdfsuppressptexinfo=-1" in s
    assert s.index("\\pdfinfoomitdate") < s.index("\\documentclass")
    assert "\\input{out/paper_numbers.tex}" in s and "\\input{captions.tex}" in s and "\\input{table5.tex}" in s
    assert "\\usepackage{booktabs}" in s
    assert "{\\large\\bfseries Figures and captions in paper order}" in s and "\\section*{Appendix}" in s
    assert "/Title (Figures and captions in paper order)" in s
    body = "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("%"))          # without comments
    assert "Forward-density" not in body and "Main Figures" not in body and "all numbers from" not in body
    assert "\\PFfignote" not in s                                     # no file-name notes under the figures
    assert s.count("\\footnotesize") == 9                            # figure 6: the nine captions (eight figures and S1) are set smaller (was 8)
    # cold read 3: Table 5 (column headers and the estimator note added, the Figure 5 caption longer) is in script size with rows at 0.9 of the line
    # figure 6: pitch, so that Figure 5, its caption and Table 5 still share page 3 (six pages now: Figure 6 has a page of its own after it)
    assert s.count("\\scriptsize") == 1 and "\\scriptsize\\renewcommand{\\arraystretch}{0.9}" in s
    # between the title and the first figure there is nothing but comments (no header paragraph)
    assert re.search(r"Figures and captions in paper order\}\\par\\vspace\{4pt\}\s*(?:%[^\n]*\s*)*\\begin\{figure\}", s)
    assert "\\renewcommand{\\thefigure}{A\\arabic{figure}}" in s
    assert s.index("\\section*{Appendix}") < s.index("\\setcounter{figure}{0}") < s.index("\\renewcommand{\\thefigure}")
    order = [re.search(r"out/pdf/([A-Za-z0-9_]+)\.pdf", m).group(1)
             for m in re.findall(r"\\includegraphics[^\n]*", s)]
    assert order == [f["out_stem"] for f in M.FIGURES + M.SUPPLEMENTARY]          # paper order, then the supplementary Figure S1
    caps = re.findall(r"\\caption\{\\(PFcap[A-Za-z]+)\}\\label\{(fig:[a-z]+)\}", s)
    assert caps == [(m, label) for m, label, _ in C.CAPTION_MACROS.values()]
    assert s.count("\\begin{figure}") == 9 == s.count("\\end{figure}")   # figure 6: nine figure environments (was 8)
    inch = lambda f: {"double": "\\linewidth", "single": "\\PFcolwidth", "single_wide": "\\PFwidecolwidth"}[f["width"]]        # figure 6: the third width class has its own length  # noqa: E731
    for f, inc in zip(M.FIGURES + M.SUPPLEMENTARY, re.findall(r"\\includegraphics\[width=([^\]]+)\]", s)):
        assert inc == inch(f), f["key"]
    assert "\\newcommand{\\PFcolwidth}{3.4in}" in s
    assert "\\newcommand{\\PFwidecolwidth}{3.6in}" in s and M.size("option_vs_dax")[0] == 3.6   # figure 6: the length of the Figure 6 page is the width of its manifest class
    # Figure 5 alone on its page, centred vertically (fill above and below the figure); the supplementary page after A2
    assert s.count("\\vspace*{\\fill}") == 4 and s.index("\\vspace*{\\fill}") < s.index("F5_realised.pdf") < s.rindex("\\vspace*{\\fill}") < s.index("\\section*{Appendix}")   # figure 6: four fills, two per centred page (was 2)
    fills = [m.start() for m in re.finditer(r"\\vspace\*\{\\fill\}", s)]   # figure 6: where the four fills are
    assert fills[0] < s.index("F5_realised.pdf") < s.index("\\end{table}") < fills[1] < fills[2] < s.index("F6_option_vs_dax.pdf") < fills[3] < s.index("\\section*{Appendix}")   # figure 6: Figure 6 is centred on a page of its own, after the Figure 5 page and before the appendix
    assert s.index("\\section*{Appendix}") < s.index("\\section*{Supplementary}") < s.index("F5S_realised_extended_window.pdf")
    assert "\\renewcommand{\\thefigure}{S\\arabic{figure}}" in s and s.count("\\clearpage") == 5   # figure 6: one more \clearpage, after the Figure 6 page (was 4)
    # Table 5 (second cold read): directly under Figure 5 on page 3, numbered 5, caption above it, labelled tab:real, from table5.tex
    assert s.count("\\begin{table}[H]") == 1 == s.count("\\end{table}") and len(re.findall(r"\\PFtabReal(?![A-Za-z])", body)) == 1
    assert s.index("F5_realised.pdf") < s.index("\\setcounter{table}{4}") < s.index("\\begin{table}[H]") < s.index("\\section*{Appendix}")
    assert "\\caption{\\PFtabRealCaption}\\label{tab:real}" in s
    assert s.index("\\begin{table}[H]") < s.index("\\caption{\\PFtabRealCaption}") < s.index("\\PFtabReal\n") < s.index("\\end{table}")
    assert s.index("\\end{table}") < s.rindex("\\vspace*{\\fill}") < s.index("\\section*{Appendix}")          # still centred, Table 5 included
    defined = set(re.findall(r"\\newcommand\{\\(PF[A-Za-z]+)\}", s))
    used = set(re.findall(r"\\(PF[A-Za-z]+)", s)) - defined
    nums_tex = N.render_tex(N.make())
    cap_src = open(CAPTIONS_TEX, encoding="utf-8").read()
    tab_src = open(TABLE_TEX, encoding="utf-8").read()
    known = set(re.findall(r"\\newcommand\{\\(PF[A-Za-z]+)\}", nums_tex + cap_src + tab_src))
    assert used <= known, sorted(used - known)


def _tex_env(tmp):
    return dict(os.environ, SOURCE_DATE_EPOCH="0", TZ="UTC", LC_ALL="C", TEXINPUTS=f"{tmp}:")


def _mini_tree(tmp_path):
    """A scratch copy of booklet.tex + captions.tex + table5.tex + fresh numbers + the figure PDFs."""
    pdfs = [os.path.join(M.OUT_PDF, f["out_stem"] + ".pdf") for f in M.FIGURES + M.SUPPLEMENTARY]
    if not all(os.path.isfile(p) for p in pdfs):
        pytest.skip("figure PDFs not built (python -m paper_figures.build_all)")
    root = tmp_path / "tree"
    (root / "out" / "pdf").mkdir(parents=True)
    for p in pdfs:
        shutil.copy(p, root / "out" / "pdf")
    shutil.copy(BOOKLET_TEX, root)
    shutil.copy(CAPTIONS_TEX, root)
    shutil.copy(TABLE_TEX, root)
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
@pytest.mark.archive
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
@pytest.mark.archive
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
    assert pages == 6 and "A4" in info and "Title:           Figures and captions in paper order" in info      # figure 6: six pages (was 5): two figures per page; Figure 5 with Table 5 under it, centred, on the third; Figure 6 alone, centred, on the fourth; Figure S1 on the sixth
    text = subprocess.run(["pdftotext", "-layout", pdf1, "-"], capture_output=True, text=True).stdout
    flat = norm(text)
    assert "Figures and captions in paper order" in flat and "Appendix" in flat
    assert "Forward-density" not in flat and "all numbers from" not in flat and "paper_numbers" not in flat
    assert "double column" not in flat and "natural size" not in flat      # the per-figure notes are gone
    for f in M.FIGURES + M.SUPPLEMENTARY:
        assert f["out_stem"].replace("_", "\\_") not in flat and f["out_stem"] + ".pdf" not in flat
    for label in ("Figure 1:", "Figure 2:", "Figure 3:", "Figure 4:", "Figure 5:", "Figure 6:", "Figure A1:", "Figure A2:", "Figure S1:"):   # figure 6: Figure 6 added
        assert label in flat, label
    # pdftotext breaks lines at hyphens ("deep-in-the-" / "money", "proba-" / "bility"): compare without white space and hyphens
    sq = lambda x: re.sub(r"[\s\-\u2010-\u2015\u00ad]+", "", x)           # noqa: E731
    assert sq(VERBATIM_IVS.split(", the network")[1]) in sq(flat)             # the required sentence is typeset in full
    # the required footnote (its math, tau and F_T, is not extractable as plain text; the rest is typeset in full)
    assert sq("which is 161 points below the lowest quoted strike") in sq(flat)
    assert sq("within the adopted 250-point support margin.") in sq(flat)
    assert sq("Figure A1 tests accuracy under i.i.d. noise") in sq(flat) and sq("a static-arbitrage violation (Figure 3)") in sq(flat)
    assert sq("The brackets alone show it") in sq(flat) and sq("within 0.2 percentage points of them") in sq(flat)      # R3: the model-free brackets
    assert sq("just below the τ = 0.603 bracket") in sq(flat) and sq("below K ≈ 3400 at τ = 0.123 (at τ = 0.373, K ≈ 540–1990; Figure 1)") in sq(flat)
    assert "FIGURES.md" not in flat and "predefined" not in flat.lower()                                            # the phrase sweep, on the typeset text
    # second cold read: Table 5 is on page 3, under the Figure 5 caption, with its three blocks; the caption of Figure 5 and S1 cite it
    page3 = norm(subprocess.run(["pdftotext", "-layout", "-f", "3", "-l", "3", pdf1, "-"], capture_output=True, text=True).stdout)
    assert page3.index("Figure 5:") < page3.index("Table 5:") and sq("its values are in Table 5") in sq(page3)
    for needle in ("Realised path (P), Figure 5: aligned window, to the longest expiry, discounted at 4.0%", "Implied (Q), Figures 5 and S1: the five NN densities",
                   "Realised path (P), Figure S1: full window, discounted at 4.5% unless stated", "quantile (5/50/95) skewness", "quartile (25/50/75) skewness"):
        assert sq(needle) in sq(page3), needle
    # cold read 3: the column-header rows and the estimator note are typeset on page 3, and Table 5 still sits under Figure 5 there
    assert sq("statistic value second value") in sq(page3) and sq("maturity τ (years)") in sq(page3)
    assert sq("Standard estimator: sample autocorrelation with the sample mean and the full-sum denominator (Box–Jenkins form); "
              "pairwise Pearson: correlation of consecutive standardised closes.") in sq(page3)
    assert sq("at 4.0% the full-window value is −0.56 (Table 5)") in sq(flat) and "Table 5:" not in norm(
        subprocess.run(["pdftotext", "-layout", "-f", "4", "-l", "6", pdf1, "-"], capture_output=True, text=True).stdout)   # figure 6: pages 4 to 6 (was 4 to 5): Table 5 is on page 3 only
    assert sq("suggests a small systematic difference at every maturity") in sq(flat) and sq("which is also the at-the-money strike spacing") in sq(flat)
    assert sq("so the spikes of Figure 1(b) come from the prices") in sq(flat)   # \ref resolved, with the A prefix
    assert sq("the full 316-close window (Figure S1) runs 4.4 months further") in sq(flat)      # \ref{fig:realext} resolved to S1
    assert "?" not in re.findall(r"Figure\s+\S+", flat).__str__()
    # figure 6: Figure 6 is alone on page 4 (centred, with its caption), the appendix starts on page 5
    page4 = norm(subprocess.run(["pdftotext", "-layout", "-f", "4", "-l", "4", pdf1, "-"], capture_output=True, text=True).stdout)   # figure 6: page 4
    assert "Figure 6: A broad reality check of asymmetry, not of level." in page4 and "Figure 5:" not in page4 and "Figure A1:" not in page4   # figure 6: only Figure 6 is on it
    assert "Realised DAX" in page4 and "Option-implied density" in page4 and "Discounted DAX index (7 Aug 2001)" in page4   # figure 6: the two legend entries and the x label of the artwork
    assert sq("A shape comparison only, not a forecast or a goodness-of-fit test.") in sq(page4)   # figure 6: the caption is typeset in full
    assert "Appendix" in norm(subprocess.run(["pdftotext", "-layout", "-f", "5", "-l", "5", pdf1, "-"], capture_output=True, text=True).stdout)   # figure 6: the appendix is page 5


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
@pytest.mark.archive
def test_committed_booklet_is_the_current_build(tmp_path):
    committed = os.path.join(M.PF, "out", "forward_density_figures.pdf")
    if not os.path.isfile(committed):
        pytest.skip("booklet not built yet")
    root = _mini_tree(tmp_path)
    fresh, _ = _pdflatex(root, str(tmp_path / "fresh"))
    assert open(committed, "rb").read() == open(fresh, "rb").read(), "out/forward_density_figures.pdf is stale: rebuild"


@pytest.mark.skipif(not HAVE_POPPLER, reason="poppler not installed")
@pytest.mark.archive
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
@pytest.mark.archive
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
    assert out.index("paper_figures.extract.realised") < out.index("paper_figures.extract.option_vs_dax") < out.index("paper_figures.extract.synth_benchmark")   # figure 6: its extract reads data/realised.npz, so it runs after the extract of Figure 5
    assert out.index("paper_figures.extract.option_vs_dax") < out.index("paper_figures.render.dax_rawfd") and "paper_figures.render.option_vs_dax" in out and "8 extractors" in out   # figure 6: before the first render; its render is listed; eight extractors, counted from the manifest (it said 7)


@pytest.mark.archive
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
@pytest.mark.archive
def test_build_all_check_reports_byte_identity(capsys):
    assert B.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "RESULT: byte-identical" in out
    for cat in ("out/pdf", "out/png", "data", "booklet"):
        assert re.search(rf"{re.escape(cat)}\s+A==B: yes", out), cat
    # figure 6: the figures and data reproduce: 9 figure PDFs, PNGs and gray proofs (8 + the supplementary S1) and 18 data files
    # figure 6: (the 14 of the first release + realised_aligned.npz and .json + option_vs_dax.npz and .json)
    assert "A==repository: 9/9" in out and "A==repository: 18/18" in out   # figure 6: was 8/8 and 16/16


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
@pytest.mark.archive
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


@pytest.mark.archive
def test_hash_helpers(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    assert B.hash_dir(str(tmp_path)) == {"a.txt": B.sha256(str(tmp_path / "a.txt"))}
    assert B.hash_dir(str(tmp_path / "missing")) == {}
    assert len(B.sha256(str(tmp_path / "a.txt"))) == 64


# =================================================================================== FIGURES.md ====
@pytest.fixture(scope="module")
def figures_md():
    return MF.build()


@pytest.mark.archive
def test_figures_md_is_up_to_date(figures_md):
    assert os.path.isfile(FIGURES_MD)
    assert open(FIGURES_MD, encoding="utf-8").read() == figures_md, "FIGURES.md is stale: python -m paper_figures.make_figures_md"


@pytest.mark.archive
def test_figures_md_has_no_unresolved_placeholders(figures_md):
    assert "{{" not in figures_md and "}}" not in figures_md
    leftovers = set(re.findall(r"\\PF[A-Za-z]*", figures_md)) - {"\\PFxxx"} - {"\\PFcap" + s for s in SUFFIXES}
    assert not leftovers, leftovers                                  # only the documented examples are LaTeX macros


@pytest.mark.archive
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
        assert f"`data/{key}.json`" in figures_md and all(f"`tests/{t}`" in figures_md for t in MF.TEST_FILES.get(key, (f"test_{key}.py",)))   # figure 6: Figure 6 has two test modules (extract and render)


@pytest.mark.archive
def test_figures_md_per_figure_blocks(figures_md):
    for label in ("**Claim supported.**", "**Limitation.**", "**Caption (final).**"):
        assert figures_md.count(label) == 9, label                             # figure 6: the eight figures and the supplementary Figure S1 (was 8)
    for label in ("**Proposed manuscript sentences.**", "**Establishes:**", "**Does not establish:**"):
        assert figures_md.count(label) == 8, label                             # figure 6: eight figures (was 7); Figure S1 has a claim and a limitation only
    blocks = re.split(r"\n### Figure ", figures_md.split("## 2. The figures")[1].split("## 3. Regeneration")[0])[1:]
    assert len(blocks) == 9 and blocks[8].startswith("S1: ") and blocks[5].startswith("6: ")   # figure 6: nine blocks (was 8), Figure 6 the sixth, S1 the ninth
    for part in ("Claim supported.", "Limitation."):
        sent = re.search(rf"\*\*{re.escape(part)}\*\* (.*)", blocks[8]).group(1)   # figure 6: S1 is blocks[8] now
        assert "\n" not in sent and sent.endswith(".")
    for b in blocks[:8]:   # figure 6: the eight figures, Figure 6 included (was blocks[:7])
        sentences = re.search(r"\*\*Proposed manuscript sentences\.\*\*\n\n((?:\d\. .*\n)+)", b)
        assert sentences and 2 <= len(sentences.group(1).strip().splitlines()) <= 4
        for part in ("Claim supported.", "Limitation."):
            sent = re.search(rf"\*\*{re.escape(part)}\*\* (.*)", b).group(1)
            assert "\n" not in sent and sent.endswith(".")
        for part in ("Establishes:", "Does not establish:"):                    # revision R2: one sentence each
            sent = re.search(rf"\*\*{re.escape(part)}\*\* (.*)", b).group(1)
            assert sent.endswith(".") and not re.search(r"\. [A-Z]", sent), (part, sent)
            assert sent.count(";") <= 1, (part, sent)


@pytest.mark.archive
def test_figures_md_regeneration_provenance_and_no_retraining(figures_md):
    for needle in ("python -m paper_figures.build_all", "--check", "--extract", "FWD_MODELS", "FIG1_RUNS",
                   "~/LocalVolatility-experiments/density_sweep_20260924/runs", "model_integrity_fig1_hpc.json",
                   "provenance/build_env.json", "D1", "D2", "D3", "main commit 54d7de9", "online-only placeholders",
                   "no hit", "4 distinct evaluations", "re-extraction after the baseline file's path field was blanked",
                   "72f94a0754a2a07e", "dad28bf4cce30f9c", "c1d58be9b62f273d", "54c64ae49b2218d7", "unchanged",
                   "S1:", "S2:", "grey dash-dot", "black dashed", "Black-Scholes benchmark (grey dashed)"):
        assert needle in figures_md, needle
    assert "HITS" not in figures_md and "CHANGED" not in figures_md


@pytest.mark.archive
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
    # correction pass v2: the derivation document's roadmap/Section 7, Section 7.2 and Section 7.3 items are fixed (3 of the 8 open items)
    assert sum(ln.startswith("- **[open]**") for ln in bullets) == 5
    assert sum(ln.startswith("- **[fixed]**") for ln in bullets) == 1 + 3


@pytest.mark.archive
def test_figures_md_realised_domains_and_notes(figures_md):
    sec = figures_md.split("### Figure 5:")[1].split("### Figure 6:")[0]   # figure 6: the Figure 5 section ends at the Figure 6 heading now (it ended at Figure A1)
    assert "\u22120.420 on the full support (K = 100-15000)" in sec
    assert "\u22120.039 truncated to the trained box (3600 \u2264 K \u2264 10000)" in sec
    assert "\u22120.084 truncated to its own quoted range (3600-9000)" in sec
    assert "5% quantile lies below its lowest quote (5% quantile minus lowest quote: \u221220 points, inside the 250-point margin)" in sec
    assert "no statistical comparison is implied" in sec and "lag-1 autocorrelation 0.97" in sec
    # the per-maturity table: the column labels say "clipped", the raw column is added, tau = 0.123 raw is positive
    header = next(ln for ln in sec.splitlines() if ln.startswith("| tau |"))
    assert header.count("clipped") >= 4 and "raw (unclipped)" in header and "quantile skewness (plotted density, clipped)" in header
    assert "moment skewness, clipped, full support K = 100-15000" in header
    assert re.search(r"\| 0\.871 \| 3600-9000 \| \u22120\.148 \| \u22120\.420 \| \u22120\.039 \| \u22120\.084 \| \u22120\.38 \| 138 \|", sec)
    assert re.search(r"\| 0\.123 \| 3800-8400 \| \u22120\.161 \| \u22120\.766 \| \u22120\.589 \| \u22120\.566 \| 0\.82 \| 1222 \|", sec)
    # revision R2: "Does not establish" that the implied densities anticipated the 2002 fall
    dne = re.search(r"\*\*Does not establish:\*\* (.*)", sec).group(1)
    assert "the implied densities anticipated the 2002 fall" in dne and "as far as Figure S1 can show" in dne
    assert "a matching body asymmetry (the realised quartile skewness is close to zero)" in dne
    # correction pass v2: the aligned window (n = 221, to the longest expiry, 4.0%), the quartile reading, the estimator note, the standardisation note
    for needle in ("the 221 closes dated on or before the longest option expiry, 21 Jun 2002 (\u03c4 = 0.871, 318 calendar days after 7 Aug 2001",
                   "the pairwise Pearson correlation of consecutive standardised closes (`np.corrcoef(z[:-1], z[1:])`), the value the caption quotes",
                   "The standard sample autocorrelation (Box\u2013Jenkins form, biased denominator) gives 0.94 for the same window at 4.0%",
                   "is 3.6 with the Pearson value and 6.6 with the standard estimator",
                   "each window is standardised on its own mean and standard deviation (ddof 1)",
                   "the full-window count of closes below z = \u22121 (67, all 67 of them after the expiry) is not the aligned count (36 of 221)",
                   "34% peak to trough and 26% start to end", "time-mixture of terminal densities", "Scott's bandwidth for the 221 closes",
                   "the 4.5% of the original analysis gives \u22120.27 for the same aligned window (\u22120.29 at 4.0%)",
                   "(\u22120.55; \u22120.56 at 4.0%)", "the 365.25-day rule of `extract/realised.py` gives the same longest expiry",
                   "not confirmed against the source"):
        assert needle in sec, needle
    # the quartile reading: close to zero for the realised path, larger in magnitude for the implied curves, never a matching body asymmetry
    assert ("the realised value, \u22120.02 (\u22120.02 at 4.0%), is close to zero, whereas the implied values, \u22120.08 to \u22120.06, are larger in magnitude"
            in sec)
    assert "cannot be read as a matching body asymmetry" in sec and "**Table 5.** Values behind Figures 5 and S1." in sec
    # Table 5 (table5.tex) is generated into this section: the realised rows, the five implied curves and the full window, one statistic per row
    for row in ("| quantile (5/50/95) skewness | −0.29 |  |", "| quartile (25/50/75) skewness | −0.02 |  |",
                "| lag-1 autocorrelation: pairwise Pearson, standard estimator | 0.97 | 0.94 |",
                "| AR(1) effective n: pairwise Pearson, standard estimator | 3.6 | 6.6 |", "| fall: peak to trough, start to end | 34% | 26% |",
                "| maturity τ (years) | 0.123 | 0.200 | 0.373 | 0.603 | 0.871 |",
                "| quantile (5/50/95) skewness | −0.161 | −0.171 | −0.166 | −0.158 | −0.148 |",
                "| quartile (25/50/75) skewness | −0.063 | −0.064 | −0.066 | −0.073 | −0.084 |",
                "| quantile (5/50/95) skewness, 4.5% | −0.55 |  |", "| quantile (5/50/95) skewness, 4.0% | −0.56 |  |",
                "| quartile (25/50/75) skewness, 4.5% | −0.48 |  |", "| months after the longest expiry | 4.4 |  |",
                "| quantile (5/50/95) skewness, aligned window of Figure 5, 4.5% | −0.27 |  |"):
        assert row in sec, row
    assert "Bowley" not in sec
    assert "3.4" not in sec and "supporting-table" not in sec
    # last batch: tail effect, not a body effect; the tau = 0.123 sign is not confirmed by the quotes; the moment sign flip
    assert "over the option horizon the realised asymmetry is a tail effect rather than a body effect (\u22120.29 on the quantile measure, \u22120.02 on the quartile measure)" in sec
    assert "In the full window the quartile skewness is \u22120.48 (4.5%)" in sec
    assert ("the negative sign of the implied curve (\u22120.161, clipped) is not confirmed by the quotes: their first differences give "
            "\u22120.01 with a resolution interval [\u22120.09, 0.11] that spans zero, and Figure 4 excludes that maturity") in sec
    assert "flips sign with the clipping, +0.82 on the raw density against \u22120.77 on the clipped one (full support)" in sec
    assert ("At \u03c4 = 0.123 the moment skewness changes sign with the clipping: +0.82 on the raw density, "
            "\u22120.77 on the clipped one (full support).") in sec


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
def test_no_optional_piece_is_left_in_the_template_and_none_is_dropped(md_report, nums):
    """Phase 2: every macro the optional pieces waited for exists, so the pieces are required text now."""
    text, dropped = md_report
    tpl = open(TEMPLATE, encoding="utf-8").read()
    assert "[[" not in tpl and "]]" not in tpl and "[[" not in text and "]]" not in text
    assert dropped == []
    for name in set(re.findall(r"\{\{(PF[A-Za-z]+)\}\}", tpl)):                   # every placeholder macro is defined
        assert name in nums, name


@pytest.mark.archive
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


@pytest.mark.archive
def test_new_r2_macros_resolve(nums):
    assert nums["PFXSelfMaxGapProdPct"]["plain"] == "2.48" and nums["PFSelfMaxGapPctThree"]["plain"] == "0.8"
    assert nums["PFXSelfIidMedian"]["plain"] == "0.0041" and nums["PFXSelfIidQNinetyFive"]["plain"] == "0.0068"
    assert (nums["PFXBsbMarginLine"]["plain"], nums["PFXBsbTolLine"]["plain"], nums["PFXBsbFdPrimary"]["plain"]) == ("40", "43", "10")
    assert (nums["PFXIvsUndefKLo"]["plain"], nums["PFXIvsUndefKHi"]["plain"]) == ("3800", "4000")
    assert nums["PFXRealisedQskewRFourTab"]["plain"] == "\u22120.556"


@pytest.mark.archive
def test_figures_md_deviations_and_disclosures_r2(md_report):
    text, dropped = md_report
    sec = text.split("**Deviations and disclosures (R2).**")[1].split("**No retraining.**")[0]
    missing = {n for d in dropped for n in d["missing"]}
    assert "Figure 2(a) plots the 16-run mean (two bands in R2 and R3, one since the redesign of 2026-11-02)" in sec   # redesign 2026-11-02:
    assert "light band is \u00b12 s.d." in sec and "dark band is \u00b12 s.e." in sec
    assert "the grey 'Simulation variation' band" in sec and "no longer drawn" in sec   # redesign 2026-11-02: the dark band is not drawn any more
    assert "seed-42 production run" in sec and "2.48% of the peak" in sec
    assert "uses the market at-the-money-forward implied volatility (two-point interpolation in log-moneyness), not the network's" in sec
    assert "central difference (step h = 10 index points)" in sec and "not automatic differentiation" in sec
    assert "The main Figure 5 is discounted at the model's 4.0% (aligned window: \u22120.29, against \u22120.27 at the original 4.5%)" in sec
    assert "clipped at zero and renormalised in Figures 2 and 5; Figures 1, 3 and 4 use the raw, unclipped density" in sec
    assert "dotted connector" in sec and "was removed" in sec
    assert "violates static no-arbitrage in the far extrapolated left tail" in sec and "slightly negative" in sec
    assert "below the lower bound S<sub>0</sub> \u2212 K e<sup>\u2212r\u03c4</sup>" in sec and "3 \u03c4 = 0.123 prices (K = 3800-4000)" in sec
    assert "reported prices, not quotes in the tick sense" in sec and "reported to 0.001 index points" in sec
    assert "collinear to within that reporting step" in sec and "interpolated or settlement prices" in sec
    assert "lower bound on the price uncertainty" in sec and "covers rounding only" in sec
    assert "250-point support margin (line 40)" in sec and "3-vol-point fit tolerance (line 43)" in sec
    assert "never committed" in sec and "expected_failed_taus" in sec and '"predefined" cannot be verified from git history' in sec
    # correction pass v2: the footnote says "adopted"; "predefined" is kept only to describe the earlier wording (2 mentions, both here)
    assert 'footnote therefore says "within the adopted 250-point support margin" (correction pass v2)' in sec
    assert "was the earlier wording and is mentioned only here and in the quoted old text of sections 6 and 8" in sec
    assert "retained verbatim" not in sec and "flagged for the user" in sec and sec.count("predefined") == 2
    # the pieces that waited for figure-agent macros are required now
    assert missing == set()
    assert "the network's is 0.06-0.84 vol points higher" in sec
    assert "at 4.0% the full-window quantile skewness is \u22120.556, against \u22120.553 at 4.5%" in sec
    assert "runs 4.4 months past the longest expiry" in sec and "every close more than one standard deviation below the mean of the full window falls after it" in sec
    assert "The window of the main Figure 5 ends at the longest expiry (221 closes, \u22120.29)" in sec
    assert "(down to \u22123.0\u00d710\u207b\u2074, at strikes below the quoted strikes)" in sec
    # new R2 items of the final round
    assert "Notation." in sec and '"T = \u03c4" is defined in the Figure 1 caption' in sec and "restated in the Figure 4 caption" in sec   # cold read 3
    assert "Q, the risk-neutral measure, is defined in the Figure 1 caption" in sec
    assert "dotted beyond x \u2248 0.21" in sec and "defined at \u03c4 = 0.123, 0.373 and 0.603; only an upper bound at \u03c4 = 0.200 and 0.871" in sec
    assert "the 16-run mean's is at most 0.79%" in sec


@pytest.mark.archive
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
            '"quoted to 0.001" / "quotation step"', "reported to 0.001", "dictated by the user", '"reported to 0.001 index point"',
            "replaced in correction pass v2 by",
            '"Ground-truth accuracy: Figure A1"', "tests i.i.d. implied-volatility noise, not piecewise-linear prices",
            '"NN density: nowhere negative inside the quoted strikes"', "static-arbitrage disclosure",
            # the entries added in the final round
            '"the grey band, \u00b12 standard deviations across the runs"', "the light band \u00b12 s.d. of a single run, the dark band \u00b12 s.e. of the 16-run mean",
            "at its upper edge at \u03c4 = 0.200", "no difference clearly resolved in single runs",
            '"median NN error 0.9-1.6%"', "one decimal understates the upper end of the range",
            '"exact Dupire-PDE prices"', "about 73 times the DAX rounding bound",
            '"exceeds the predefined 3-vol-point tolerance"', "correction pass v2 replaces it there too, with \"adopted\""):
        assert needle in sec, needle
    assert sec.count("\n- \"") + sec.count("\n- ") >= 16
    for where in ("earlier Figure 2 caption", "earlier Figure 3 caption", "earlier Figure 4 caption", "earlier Figure 5 caption",
                  "earlier Figure A2 caption", "earlier Figure 1 caption", "earlier Figure A1 caption", "earlier `FIGURES.md`"):
        assert where in sec, where                                              # each entry says where it appeared


@pytest.mark.archive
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
                   "Scott's KDE bandwidth", "AR(1) effective sample size is 3.6 (pairwise Pearson) or 6.6 (standard estimator) for 221 closes", "no retraining"):
        assert needle in sec, needle
    assert "arbitrage-free" not in sec
    assert missing == set()
    assert "Confirming the longest expiry (21 Jun 2002) against the source" in sec and "A horizon-aligned Figure 5" not in sec
    assert "The far-tail check of the exp_k ansatz" in sec and "was not run in this pass" in sec and "0-byte placeholders" in sec


@pytest.mark.archive
def test_r2_disclosure_facts_hold_in_the_data(metas, nums):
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
    # the aligned window of the main Figure 5: lag-1 autocorrelation and effective sample size by both estimators (section 7 and the Figure 5 notes)
    assert (nums["PFRealisedMainLagOne"]["plain"], nums["PFRealisedMainLagOneAcf"]["plain"]) == ("0.97", "0.94")
    assert (nums["PFRealisedMainNEff"]["plain"], nums["PFRealisedMainNEffAcf"]["plain"]) == ("3.6", "6.6")
    assert nums["PFRealisedMainN"]["value"] == 221 and nums["PFRealisedMainZlowN"]["value"] == 36 and nums["PFRealisedZlowN"]["value"] == 67
    # the full-window effective sample size of the committed analysis (the Figure S1 data)
    assert round(metas["realised"]["realised"]["n_eff_ar1"], 1) == 1.2 and metas["realised"]["realised"]["n"] == 316


@pytest.mark.archive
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
    assert CANONICAL_UNIT_MASS in f3                                            # correction pass v2: the canonical sentence, verbatim
    assert "The exp_k ansatz fixes C<sub>NN</sub>(0, τ)" not in f3
    assert "The fixed K = 0 call value gives C<sub>NN</sub>(0, τ) = S<sub>0</sub> at every maturity, so the gap" in f3
    assert ("the caption's \"the price minus discounted intrinsic value is the discounted integral of that function up to the strike\" "
            "is exactly this identity (the price minus the bound is negative exactly when the integral is)") in f3
    assert "price deficit" not in f3
    assert "A price below the bound at K = 3800-4000 therefore requires Q < 0 somewhere below K, and the data locate it below K ≈ 3400" in f3
    assert "| 3800 | −0.334 | −0.304 | 0.030 |" in f3 and "| 3900 | −0.266 | −0.236 | 0.030 |" in f3 and "| 4000 | −0.161 | −0.131 | 0.030 |" in f3
    assert "the part of the identity that lies in [0, 100]" in f3
    # F4: the Establishes sentence names the market at-the-money-forward volatility and the threshold inside the quotes
    est4 = re.search(r"\*\*Establishes:\*\* (.*)", f4).group(1)
    assert "market at-the-money-forward volatility" in est4 and "inside the quoted strikes" in est4 and "wherever the smile is fitted" not in f4
    assert "predefined" not in "\n".join(ln for ln in f4.splitlines() if not ln.startswith(">"))      # v2: the caption says "adopted" too
    assert "0.06-0.84 vol points higher" in f4
    assert "10.6 (an extrapolation: 0.8 F<sub>T</sub> lies below the lowest quoted strike), 3.5, 1.5 and 0.4 vol points at τ = 0.200, 0.373, 0.603 and 0.871" in f4
    assert "Where the threshold lies inside the quotes (τ ≥ 0.373) the excess is clearest at the intermediate maturities, 3.5 and 1.5 against 0.4 vol points at τ = 0.871" in f4
    assert "| 0.200 | 20.2 | 21.0 | 3.54 | 0.76 | 2.8 | 0.26 | 10.6 | accepted, extrapolation (threshold below the lowest quote) |" in f4
    assert "Q = 7.0% at K = 4850" in f4 and "against the network's 5.9%" in f4 and "at K = 4785, 15 points below the lowest quoted strike" in f4
    assert "minus the lowest quote is −20 points" in f4 and "x = 0.18, 0.23 and 0.27" in f4
    assert "every tolerance from 0.6 up to (not including) 4.1 vol points" in f4 and "1/17 of the smallest accepted difference" in f4
    assert "central difference" in f4 and "Figure 5 quotes the clipped, renormalised version" in f4 and "NN density (unclipped)" in f4
    # R3: one name for the density.  redesign 2026-11-02: "Recovered" is the Figure 4 legend word: allowed in the blockquoted caption and as the quoted legend word
    f4_prose = "\n".join(ln for ln in f4.splitlines() if not ln.startswith(">")).replace("'Recovered'", "")   # redesign 2026-11-02:
    assert "recovered" not in f4_prose.lower() and f4.count("'Recovered'") >= 2   # redesign 2026-11-02: the legend word is quoted in the notes, never a name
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
    # revision R3: dotted has ONE meaning (style note S4 retired), one name for the density; redesign 2026-11-02: no hatching and no shading any more
    assert "- **S4:**" not in s5 and "Style note S4, which let dotted also mean the calibration-misfit wing of Figure 4(a), is retired" in s5
    assert '- **Dotted** means one thing only: "outside the quoted or trained strike range"' in s5 and "that wing was hatched in R3" in s5   # redesign 2026-11-02:
    assert "the light shading that marked the same region is no longer drawn" in s5   # redesign 2026-11-02: the shading is gone
    assert "- **S1:**" in s5 and "- **S2:**" in s5 and "- **Hatching** is not used in the final set" in s5   # redesign 2026-11-02:
    assert "- **Naming convention:** the density e<sup>rτ</sup>∂²C<sub>NN</sub>/∂K² is the \"NN density\" everywhere" in s5
    hp = MF.hatch_patterns(MF.Ctx())                                               # read from render/*.py without importing them
    assert hp == {} and s5.count("none (`HATCH` is not defined in `render/") == 2   # redesign 2026-11-02: neither renderer defines a hatch any more
    assert "the market dot stays" in s5 and "the caption says that the right tail is not interpreted (upside shortfall, Figure 3)" in s5   # redesign 2026-11-02:


@pytest.mark.archive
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


@pytest.mark.archive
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


@pytest.mark.archive
def test_figures_md_r3_sections(figures_md, nums):
    """Revision R3 (second cold reader): the FIGURES.md text on the model-free brackets, the model of Figure 2, Figure 5 and A2."""
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]                          # noqa: E731
    f1, f2, f4 = sec("### Figure 1:", "### Figure 2:"), sec("### Figure 2:", "### Figure 3:"), sec("### Figure 4:", "### Figure 5:")
    f5, a2 = sec("### Figure 5:", "### Figure 6:"), sec("### Figure A2:", "## 3. Regeneration")   # figure 6: the Figure 5 section ends at the Figure 6 heading
    # F1: the K range of the static-arbitrage statement belongs to the plotted maturity
    assert "far below them (K ≈ 540-1990 at this maturity) its implied distribution function dips slightly below zero" in f1
    assert ("Static no-arbitrage at this maturity: the NN's implied distribution function 1 + e<sup>rτ</sup>∂C<sub>NN</sub>/∂K is below "
            "−10<sup>−5</sup> over K = 540-1990 at τ = 0.373, all of it far below the lowest quoted strike (3600)") in f1
    # redesign 2026-11-02: F2: model definition, the reading of the difference (the strip is gone), the conclusion; "suggests a small systematic difference"
    assert "whose price network and local-volatility network η are trained jointly, η through the Dupire-equation residual (a soft loss, not an exact constraint)" in f2
    assert ("Model definition (the caption's \"the local-volatility network trained with it through the Dupire equation\"): the network η is "
            "trained jointly with the price network, the Dupire equation entering the training loss as a residual penalty (a soft loss") in f2
    # redesign 2026-11-02: the strip and its two bands are gone; sentence 2 of the notes and the reading of the difference say it in words
    assert ("The difference leaves the ±2 standard errors of the 16-run mean (the Monte Carlo error of the plotted mean) over 25% of the "   # redesign 2026-11-02:
            "plotted strikes, so the 16-run mean resolves it there, but it stays inside ±2 standard deviations of a single "   # redesign 2026-11-02:
            "run (the grey 'Simulation variation' band, the sampling variability of one run, not a confidence interval) throughout, so it is within single-run variability") in f2   # redesign 2026-11-02:
    assert "Reading of the difference (the strip below panel (a) is no longer drawn" in f2 and "Neither band is a confidence interval." in f2   # redesign 2026-11-02:
    claim2 = re.search(r"\*\*Claim supported.\*\* (.*)", f2).group(1)
    assert "resolves that difference over 25% of the plotted strikes, but it stays within single-run variability" in claim2
    assert "NN density (read from the curvature of the learned price surface)" in claim2
    assert "at τ = 0.373 the 16-run mean leaves its ±2 s.e. band over 25% of the window but the difference stays inside the ±2 s.d. band of a single run" in f2
    f2_prose = "\n".join(ln for ln in f2.splitlines() if not ln.startswith(">"))        # the blockquoted caption carries the one v2 gloss
    assert "<!--" not in f2 and "price-curvature" not in f2_prose and "recovered" not in f2.lower()
    assert f2.count("price-curvature") == 1 and "NN density (price-curvature density; clipped at zero, renormalised)" in f2
    # F4: brackets in the Claim, the Limitation, sentence 2, Establishes and the notes; the third supporting table; redesign 2026-11-02: no hatching, no drawn brackets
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
                   "- Right tail (panel (a)): the quoted strikes from x ≈ 0.21 (K = 7200)", "In R2 this wing was dotted, which a cold reader took for \"not quoted\"",   # redesign 2026-11-02:
                   "Since the redesign of 2026-11-02 the brackets are not drawn: the caption states them in words"):   # redesign 2026-11-02:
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
                   "- **Figure 2 model (R3).**", "- **Figure 4(a) hatching and the quote-based cross-checks.** In R2 panel (a) was dotted beyond x ≈ 0.21; in R3"):   # redesign 2026-11-02:
        assert needle in s4, needle
    assert "Superseded for Figures 1 to 4 by the redesign of 2026-11-02 (section 8)" in s4   # redesign 2026-11-02: the R3 appearance bullet is history
    s7 = figures_md.split("## 7. Limitations and out-of-scope follow-ups")[1].split("## 8.")[0]
    assert "- Moving Figure 5 to the appendix (the cold reader found its role unclear" in s7 and "a user decision" in s7
    assert "the main figure uses the horizon-aligned window and the full window is the supplementary Figure S1" in s7
    assert "- A hollow marker for the extrapolated τ = 0.2 point of Figure 4(b): rejected by a user decision (the filled marker with the † footnote stays)." in s7
    assert "Seed or ensemble bands for the network" in s7 and "An A1 scenario with piecewise-linear" in s7 and "Confirming the longest expiry" in s7


@pytest.mark.archive
def test_one_name_for_the_density(figures_md, caps):
    """R3: 'NN density' is the only name of e^{r tau} d^2C_NN/dK^2 in the captions and the FIGURES.md prose; 'recovered' (as a name) and
    'price-curvature density' survive only in quoted old text (sections 6 and 8) and in the sentence that retires them; correction pass v2 adds
    the one gloss "NN density (price-curvature density; ...)" at the first mention in the Figure 2 caption."""
    retired = re.compile(r"\brecovered\b|price-curvature|curvature density|network density", re.IGNORECASE)
    for key, text in caps.items():
        if key == "selfconsistency":                       # the one allowed gloss, exactly once, at the first mention of the NN density
            assert text.count("NN density (price-curvature density; clipped at zero, renormalised)") == 1
            assert text.index("NN density (price-curvature density;") < text.index("NN density", text.index("renormalised)"))
            text = text.replace("(price-curvature density; ", "(", 1)
        if key == "bsbench":          # redesign 2026-11-02: "Recovered" is the Figure 4 legend word (design brief): twice, once per panel, each time glossed
            assert text.count("Recovered, the NN density (unclipped)") == 1 and text.count("Recovered, the NN digital") == 1   # redesign 2026-11-02:
            text = text.replace("Recovered, the NN density (unclipped)", "the NN density (unclipped)").replace("Recovered, the NN digital", "the NN digital")   # redesign 2026-11-02:
        assert not retired.search(text), (key, retired.search(text).group(0))
    prose = _prose_without_old_claims(figures_md)
    prose = "\n".join(ln for ln in prose.splitlines() if not ln.startswith("- **Naming (R3).**"))       # the bullet that retires the names
    prose = prose.replace("'Recovered'", "")       # redesign 2026-11-02: the quoted legend word of Figure 4 is not a name of the density
    hits = [(m.group(0), prose[max(0, m.start() - 60):m.end() + 40]) for m in retired.finditer(prose)]
    assert hits == [], hits[:3]
    assert "NN density" in prose and prose.count("NN density") >= 40
    # the generated tables use it too
    ctx = MF.Ctx()
    for name in ("bsb", "bsbskew", "bsbsens", "sources", "bracket"):
        assert not retired.search(MF.TABLES[name](ctx)), name
    for text in (MF.PURPOSE["ivsmile"], MF.PURPOSE["bsbench"], MF.PURPOSE["selfconsistency"]):
        assert not retired.search(text) and "NN density" in text


@pytest.mark.archive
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


@pytest.mark.archive
def test_r3_generator_tables_and_calcs():
    """The bracket table is read from data/bsbench.json, the hatch table from the renderers' syntax trees, the calcs from the arrays."""
    ctx = MF.Ctx()
    tab = MF.table_bracket(ctx)
    assert tab.count("\n") == 6 and "7.59 to 7.59 (degenerate" in tab and "at most 7.01 (upper bound only" in tab
    # redesign 2026-11-02: both hatches (Figure 3's strikes without an implied volatility, Figure 4(a)'s wing) were removed with their HATCH constants
    hp = MF.hatch_patterns(ctx)
    assert hp == {}   # redesign 2026-11-02: no renderer defines a hatch any more
    ht = MF.table_hatch(ctx)
    assert ht.count("none (`HATCH` is not defined in `render/") == 2 and "the market dot stays" in ht   # redesign 2026-11-02:
    assert "33-99% below the market" in ht and "upside shortfall, Figure 3" in ht   # redesign 2026-11-02:
    assert MF._const_eval(__import__("ast").parse('x = "\\\\" * 4').body[0].value) == "\\\\\\\\"          # a string times an integer, as in render/bsbench.py
    assert MF._const_eval(__import__("ast").parse('x = "ab" + "c"').body[0].value) == "abc"
    with pytest.raises(ValueError, match="not a constant expression"):
        MF._const_eval(__import__("ast").parse("x = f()").body[0].value)
    assert MF._directed(5.627314300997149, "up") == "5.7" and MF._directed(14.529057665147082, "down") == "14.5"
    assert MF._directed(5.7, "up") == "5.7" and MF._directed(14.5, "down") == "14.5"                 # float noise does not push the rounding
    assert MF.fill("{{calc:real_coincide_pct_ub}}|{{calc:real_gauss_pct_lb}}", ctx) == "5.7|14.5"
    with pytest.raises(ValueError, match="unresolved placeholders"):
        MF.fill("{{calc:nope}}", ctx)


@pytest.mark.archive
def test_renderer_labels_match_the_figures_md_statements():
    """The R3 appearance statements of FIGURES.md section 4 (legends) rest on constants of the render modules (read as syntax trees)."""
    ctx = MF.Ctx()
    c = lambda key, name: MF._renderer_constant(ctx, key, name)                    # noqa: E731
    assert c("extraction_check", "LABEL_GRID_MIN") == "Grid minimum"
    # redesign 2026-11-02: the legend words of the redesigned Figures 1 to 4 (design brief: short legends naming the objects)
    assert [c("dax_rawfd", n) for n in ("LABEL_MARKET", "LABEL_NN_FIT", "LABEL_NN", "LABEL_FD")] == ["Market", "NN fit", "NN", "Finite difference"]   # redesign 2026-11-02:
    assert ([c("selfconsistency", n) for n in ("LABEL_FROM_PRICES", "LABEL_FROM_VOL", "LABEL_VARIATION", "LABEL_DIFFERENCE")]   # redesign 2026-11-02:
            == ["From prices", "From volatility", "Simulation variation", "Difference"])   # redesign 2026-11-02:
    assert [c("ivsmile", n) for n in ("LABEL_MARKET", "LABEL_FROM_DENSITY", "LABEL_DIFFERENCE")] == ["Market", "From density", "Difference"]   # redesign 2026-11-02:
    assert c("bsbench", "LABEL_RECOVERED") == "Recovered" and c("bsbench", "LABEL_BS") == r"Black$\endash$Scholes"   # redesign 2026-11-02:
    # redesign 2026-11-02: the constants of the removed legend entries and of the two hatches are gone (the generator no longer reads them)
    for key, name in (("ivsmile", "LABEL_REC"), ("ivsmile", "LABEL_DENS_NN"), ("ivsmile", "LABEL_UNDEFINED"), ("ivsmile", "HATCH"),   # redesign 2026-11-02:
                      ("selfconsistency", "LABEL_BAND_SE"), ("selfconsistency", "LABEL_BAND_SD_STRIP"),   # redesign 2026-11-02:
                      ("bsbench", "DIGITAL_LABEL"), ("bsbench", "BRACKET_LABEL"), ("bsbench", "UPPER_BOUND_LABEL"), ("bsbench", "EXCLUDED_LABEL"),   # redesign 2026-11-02:
                      ("bsbench", "HATCH")):   # redesign 2026-11-02:
        with pytest.raises(MF.MissingConstant):   # redesign 2026-11-02:
            c(key, name)   # redesign 2026-11-02:
    from paper_figures import style as S                                             # noqa: PLC0415
    assert S.LABELS["nn_density"] == "NN density"
    for key in ("dax_rawfd", "selfconsistency", "ivsmile", "bsbench", "realised", "option_vs_dax", "extraction_check"):   # figure 6: the renderer of Figure 6 is checked too
        text = open(os.path.join(ctx.pf, "render", key + ".py"), encoding="utf-8").read()
        for m in re.finditer(r'^(LABEL\w*)\s*=\s*r?"([^"]*)"', text, flags=re.M):
            if (key, m.group(1)) == ("bsbench", "LABEL_RECOVERED"):   # redesign 2026-11-02: the Figure 4 legend word, glossed as the NN density in the caption
                assert m.group(2) == "Recovered"   # redesign 2026-11-02:
                continue   # redesign 2026-11-02:
            assert "recovered" not in m.group(2).lower(), (key, m.group(1))


@pytest.mark.archive
def test_generator_rejects_unresolved_placeholders(tmp_path):
    ctx = MF.Ctx()
    with pytest.raises(ValueError, match="unresolved placeholders"):
        MF.fill("a {{PFNoSuchMacro}} b {{caption:Nope}} c {{table:nope}}", ctx)
    assert MF.fill("{{PFTauC}} / {{words:Dax}}", ctx).startswith("0.373 / ")


@pytest.mark.archive
def test_figures_md_is_deterministic():
    assert MF.build() == MF.build()


@pytest.mark.archive
def test_no_training_calls_in_the_new_modules():
    from paper_figures import prov
    assert prov.static_no_training_guard() == []
    for name in ("make_numbers.py", "caption_extras.py", "captions_text.py", "make_figures_md.py", "build_all.py"):
        text = open(os.path.join(M.PF, name), encoding="utf-8").read()
        assert not re.search(prov._TRAIN_PATTERN, text), name                  # noqa: SLF001
        assert "import tensorflow" not in text and "import keras" not in text


@pytest.mark.archive
def test_render_stays_tensorflow_free_with_the_new_modules():
    from paper_figures import prov
    assert prov.assert_render_tf_free()["tensorflow_imported"] is False



# ========================================================== correction pass v2: unit mass, "adopted", the evidence structure ====
SDA = os.path.dirname(M.PF)
DECK_TEX = os.path.join(SDA, "presentation", "journal_forward_density.tex")
DERIVATION_MD = os.path.join(SDA, "docs", "EXP_K_ANSATZ_AND_FORWARD_DENSITY_DERIVATION.md")
DENSITY_README = os.path.join(SDA, "density_validation", "README.md")


def _squash(s):
    """No white space at all: a sentence is compared across line wraps and LaTeX spacing."""
    return re.sub(r"\s+", "", s)


def _deck_plain(tex):
    """The deck's LaTeX with the highlights and the few macros of the canonical sentence turned into plain text."""
    s = re.sub(r"\\gold\{([^{}]*)\}", r"\1", tex)
    for a, b in (("\\exp_k", "exp_k"), ("\\to", "\u2192"), ("\\infty", "\u221e"), ("--", "\u2013"), ("$", "")):
        s = s.replace(a, b)
    return s


@pytest.mark.archive
def test_canonical_unit_mass_sentence_is_in_the_figures_template(nums):
    """Archive-safe half of the unit-mass check: FIGURES.template.md carries the canonical sentence once, verbatim, and its numbers
    are the retained-mass macros of Figure A2 (the sentence is literal text so that the deck, the note and the template agree)."""
    tpl = open(TEMPLATE, encoding="utf-8").read()
    assert tpl.count(CANONICAL_UNIT_MASS) == 1
    lo, hi = nums["PFExtMassMin"]["plain"], nums["PFExtMassMax"]["plain"]
    assert f"{lo}\u2013{hi} of the density mass is retained." in CANONICAL_UNIT_MASS
    prose = _prose_without_old_claims(tpl)                         # outside the quoted old text of sections 6 and 8
    assert "hold by construction" not in prose and "unit mass hold" not in prose
    assert "fixes C<sub>NN</sub>(0, \u03c4) = S<sub>0</sub> at every maturity" not in prose
    # the canonical sentence separates what the ansatz fixes from what it does not: the far-tail slope and C(K) -> 0 are not claimed
    assert "which the ansatz does not enforce on its own" in CANONICAL_UNIT_MASS
    assert "also does not enforce C(K) \u2192 0 as K \u2192 \u221e" in CANONICAL_UNIT_MASS


def test_canonical_unit_mass_sentence_is_in_the_deck_the_derivation_note_and_the_readme():
    """Repository-only half (the deck, the note and the README are not part of the figure archive)."""
    for path in (DECK_TEX, DERIVATION_MD, DENSITY_README):
        if not os.path.isfile(path):
            pytest.skip(f"{os.path.relpath(path, SDA)} is not part of this tree (repository-only check)")
    deck_raw = open(DECK_TEX, encoding="utf-8").read()
    deck = _deck_plain(deck_raw)
    note = open(DERIVATION_MD, encoding="utf-8").read()
    readme = open(DENSITY_README, encoding="utf-8").read()
    canon = _squash(CANONICAL_UNIT_MASS)
    assert canon in _squash(deck)                                             # the mechanism frame (LaTeX math, normalised)
    assert _squash(deck).count(canon) == 1
    assert _squash(note).count(canon) == 3                                    # roadmap, Section 5 and Section 8
    assert _squash(readme).count(canon) == 2                                  # "Does NOT establish" 3 and "Claims to revise" 6
    # the retired claims are gone from all three
    for old in ("unit mass hold", "not as a fitted property", "trade away"):
        assert old not in deck, old
    for old in ("unit mass is a corollary", "exactly what makes", "(D.15)", "separately-bounded", "honestly small far-tail truncation"):
        assert old not in note, old
    assert "fixes C(0) = S0 and unit mass" not in readme
    # the deck keeps the "NN density" name only (no gloss anywhere in the deck source)
    assert "price-curvature" not in deck_raw


def test_derivation_note_correction_pass_v2():
    """Repository-only: Sections 3, 5, 6, 7 and 8 of the derivation document after correction pass v2."""
    if not os.path.isfile(DERIVATION_MD):
        pytest.skip("derivation document is not part of this tree (repository-only check)")
    flat = norm(open(DERIVATION_MD, encoding="utf-8").read())
    for gone in ("Three independent checks", "three independent", "independent validations", "direct, quantitative readout",
                 "similar order of magnitude", "quoted to 0.001", "Appendix D", "(3.9)\u2013(3.10)", "three validation checks",
                 "Unit mass is a corollary of the slope fix, not a separate check"):
        assert gone not in flat, gone
    # Section 3: the cites of WSPG25's ansatz are explicit; the note's own exp_k equations are (D.8)-(D.10)
    assert flat.count("WSPG25's (3.9)") == 3 and "\\tag{D.8}" in flat and "\\tag{D.9}" in flat and "\\tag{D.10}" in flat
    # Section 5: the new heading, the identity (D.14) is kept, (D.15) is gone
    assert "## 5. Unit mass: the left-boundary slope is fixed; the far-tail slope is not enforced by the ansatz" in flat
    assert "\\tag{D.14}" in flat and "\\tag{D.15}" not in flat
    # Section 6: "reported", and the dictated 36-of-207 sentence is untouched
    assert "the prices are reported to 0.001 index point and the quoted price curve is piecewise linear" in flat
    assert ("36 of 207 interior raw-FD estimates are slightly negative, but none exceeds the bound induced by quoted-price precision") in flat
    # Section 7: the evidence structure, the day count, 7.2 and 7.3 (no Figure 5 numbers in 7.3)
    assert "**Evidence structure.** Figure 1: raw finite differences are unsuitable on the quotes." in flat
    for item in ("Figure 2: internal price\u2013volatility consistency.", "Figure 4: economic interpretation against Black\u2013Scholes.",
                 "Figure 5: qualitative comparison of realised and implied asymmetry.", "Figure A1: controlled synthetic robustness to noise.",
                 "Figure A2: derivative-extraction check."):
        assert item in flat, item
    assert "Maturities \u03c4 are ACT/365 year fractions (calendar days divided by 365)" in flat
    assert "365.25-day year instead; that rule gives the same longest expiry, 21 June 2002." in flat
    assert flat.count("ACT/365") == 1                                         # stated once, in place
    assert ("The discrepancy between the NN density (price-curvature density) and the simulated local-volatility law measures their "
            "aggregate numerical disagreement. It contains residual price\u2013volatility inconsistency, Monte Carlo sampling error, "
            "time-discretization error and density-processing effects; it is not a direct measurement of the Dupire residual alone.") in flat
    assert flat.count("price-curvature") == 1 and flat.index("NN density") == flat.index("NN density (price-curvature density)")
    s73 = flat.split("### 7.3")[1].split("## 8.")[0]
    assert ("Both distributions exhibit negative asymmetry, but their detailed shapes and skewness magnitudes differ and depend on the "
            "realised observation window. The comparison is qualitative only") in s73
    assert "Figure S1, the planned supplementary figure" in s73 and "sensitivity result" in s73
    # Section 7.3 stays free of numerical values: only the exact figure labels (Figure 1-5, S1, A1, A2), the equation labels it cites
    # ((D.12), (D.19) and WSPG25's (1.1)) and the math may carry digits; any other digit fails
    s73_text = re.sub(r"\$\$.*?\$\$|\$[^$]*\$", "", s73)
    s73_text = re.sub(r"\((?:D\.12|D\.19|1\.1)\)", "", s73_text)
    s73_text = re.sub(r"Figures? (?:[1-5]|S1|A1|A2)\b", "", s73_text)
    assert not re.search(r"\d", s73_text), s73_text
    # Section 8 follows Section 7
    s8 = flat.split("## 8. Summary")[1]
    assert "three independent ways" not in s8 and "(Figure 5, with Figure S1 as a sensitivity result on the realised window)" in s8
    assert "(Figure A1)" in s8 and "(Figure A2)" in s8 and "none of it is a validation against a known density on market data" in s8


@pytest.mark.archive
def test_figure_4_footnote_wording_is_adopted_everywhere_it_is_pinned(src):
    """captions.tex, the data JSON and the extractor say "adopted"; "predefined" is not in the caption source at all."""
    assert "predefined" not in src and "within the adopted \\PFBsbMargin-point support margin." in norm(src)
    ext = os.path.join(M.PF, "extract", "bsbench.py")
    assert "predefined" not in open(ext, encoding="utf-8").read()                # worker X2's extractor wording (figure agent)


@pytest.mark.archive
def test_figures_md_correction_pass_v2_wording_items(figures_md):
    """Phase A rows of correction pass v2 in sections 6 and 8 (the Figure 5 / S1 rows are added later: only lower bounds here)."""
    s6 = figures_md.split("## 6. Old claims")[1].split("## 7.")[0].split("### Correction pass v2")[1]
    items = [ln for ln in s6.splitlines() if ln.startswith("- **[v2]**")]
    assert len(items) >= 8
    text = " ".join(items)
    for needle in ('"within the adopted 250-point support margin"', '"implied volatility from density-reconstructed calls"',
                   "the one canonical sentence, verbatim in each place", "WSPG25's (3.9)", '"reported to 0.001 index point"',
                   '"Three independent checks"', "ACT/365", "21 June 2002", "the one gloss of the name in any caption"):
        assert needle in text, needle
    s8 = figures_md.split("## 8. Referee findings")[1].split("### Correction pass v2")[1]
    assert "| # | Finding | Resolution | Where |" in s8
    rows = [ln for ln in s8.splitlines() if re.match(r"\| v2-\d+ \|", ln)]
    assert [int(re.match(r"\| v2-(\d+) \|", ln).group(1)) for ln in rows][:14] == list(range(1, 15))
    assert all(ln.count("|") == 5 for ln in rows)                              # four columns each
    body = " ".join(rows)
    for needle in ("The canonical sentence, verbatim", "within the adopted 250-point support margin",
                   "implied volatility from density-reconstructed calls", "WSPG25's (3.9)", "reported to 0.001 index point",
                   "not a direct measurement of the Dupire residual alone", "ACT/365", "parenthetical gloss of the name"):
        assert needle in body, needle
    assert "{{" not in s8 and "[[" not in s8
    # no price-curvature anywhere in the FIGURES prose or the closure table (the Figure 2 caption's blockquote is the one use)
    assert "price-curvature" not in "\n".join(ln for ln in figures_md.splitlines() if not ln.startswith(">"))



# ================================================== correction pass v2: Figure 5 (aligned window), Figure S1, quartile statistic ====
def _aligned_json():
    with open(os.path.join(M.DATA_DIR, "realised_aligned.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.archive
def test_quartile_clause_of_the_figure_5_caption_follows_the_data_and_quotes_no_quartile_number(caps, metas, nums):
    """Cold read 3: the clause 'near zero for the realised curve and larger in magnitude for the implied curves' holds only while both realised
    quartile skewnesses are below 0.05 in magnitude and at most half as large as the smallest implied one; the caption quotes no quartile number
    and does not call the realised value negative (the earlier 'also negative for both curves, but with magnitudes that differ' is withdrawn)."""
    al = _aligned_json()["aligned"]
    q_real = [al["model_rate"]["bowley_quartile"], al["original_rate"]["bowley_quartile"]]
    q_imp = [p["bowley_quartile_clipped"] for p in metas["realised"]["per_tau"]]
    near_zero = max(abs(q) for q in q_real) < 0.05
    differ = max(abs(q) for q in q_real) <= 0.5 * min(abs(q) for q in q_imp)
    assert near_zero and differ                         # measured: -0.021 and -0.018 realised against -0.063 ... -0.084 implied
    text = caps["realised"]
    clause = "The 25/50/75 quartile form is near zero for the realised curve and larger in magnitude for the implied curves"
    assert (clause in text) == (near_zero and differ)
    assert "also negative" not in text and "negative for both" not in text and "magnitudes that differ" not in text
    quartile_sentence = next(part for part in re.split(r"(?<=[.;])\s+", text) if "25/50/75" in part)
    assert "negative" not in quartile_sentence          # the realised value is not called negative
    names = ["PFRealisedMainQuartileModel", "PFRealisedMainQuartileOrig", "PFXRealisedQuartileImpliedLo", "PFXRealisedQuartileImpliedHi",
             "PFRealisedExtQuartileOrig"] + [f"PFXRealisedQuartileImplied{w}" for w in ("One", "Two", "Three", "Four", "Five")]
    for name in names:                                  # no quartile number, in any of its printed forms, in the caption
        assert nums[name]["plain"] not in text, name
    assert re.findall(r"25/50/75", text) == ["25/50/75"]                     # named once, as the statistic
    # the caption's own statistic: the 5/50/95% quantile skewness of the aligned window at the model rate, from the data
    assert al["model_rate"]["qskew"] < 0 and f"realised {nums['PFRealisedMainQskewModel']['plain']}," in text
    assert nums["PFRealisedMainQskewModel"]["plain"] == "−0.29" and round(al["model_rate"]["qskew"], 2) == -0.29


@pytest.mark.archive
def test_the_word_bowley_is_in_no_caption_and_no_template_prose(caps, src):
    """The macros whose names carry the older name of the quartile statistic are never used in the captions or in the template prose; the
    aliases (caption_extras.py) are."""
    for key, text in caps.items():
        assert "bowley" not in text.lower(), key
    assert "bowley" not in src.lower()                                        # captions.tex (the macro names are not used there)
    tpl = open(TEMPLATE, encoding="utf-8").read()
    prose = _prose_without_old_claims(tpl)                                    # outside the quoted old text of sections 6 and 8
    assert "bowley" not in prose.lower()
    assert not re.search(r"\{\{PF\w*Bowley\w*\}\}", tpl)                      # no placeholder with the name, anywhere in the template
    assert "PFXRealisedQuartileImpliedLo" in tpl and "PFXRealisedQuartileImpliedHi" in tpl
    ctx = MF.Ctx()
    for name in ("real", "tab5"):
        assert "bowley" not in MF.TABLES[name](ctx).lower(), name


@pytest.mark.archive
def test_quartile_aliases_equal_their_registry_targets(nums):
    """caption_extras.EXTRAS aliases: same data path and format as the registry macro they mirror, so the values cannot differ."""
    words = ("One", "Two", "Three", "Four", "Five")
    pairs = {"PFXRealisedQuartileImpliedLo": "PFRealisedQuartileBowleyImpliedLo", "PFXRealisedQuartileImpliedHi": "PFRealisedQuartileBowleyImpliedHi",
             **{f"PFXRealisedQuartileImplied{w}": f"PFRealisedQuartileBowleyImplied{w}" for w in words}}
    assert len(pairs) == 7
    for alias, target in pairs.items():
        assert alias in nums and target in nums and alias != target
        assert nums[alias]["plain"] == nums[target]["plain"] and nums[alias]["value"] == nums[target]["value"], alias
        assert nums[alias]["source"] == nums[target]["source"] == "realised"
    assert [nums[k]["plain"] for k in ("PFXRealisedQuartileImpliedLo", "PFXRealisedQuartileImpliedHi")] == ["−0.08", "−0.06"]
    # each alias is defined once, in caption_extras.py (the registry macros stay in pfnumbers/realised.py)
    defined = [e["macro"] for e in X.EXTRAS if e["macro"].startswith("PFXRealisedQuartileImplied")]
    assert sorted(defined) == sorted(pairs) and len(defined) == len(set(defined))


@pytest.mark.archive
def test_the_s1_caption_macro_resolves(caps, nums, src):
    """\\PFcapRealExt: defined once in captions.tex, expanded like the other captions, labelled fig:realext (Figure S1, a number from the
    manifest), within the word budget, and every number in it is a macro."""
    raw = C.read_captions()
    assert "PFcapRealExt" in raw and C.CAPTION_MACROS["realised_extended"] == ("PFcapRealExt", "fig:realext", None)
    assert C.LABELS["fig:realext"] == "realised_extended" and C.expand(r"Figure~\ref{fig:realext}", nums) == "Figure S1"
    assert M.figure("realised_extended")["number"] == "S1" == M.SUPPLEMENTARY[0]["number"]
    assert M.SUPPLEMENTARY[0]["out_stem"] == "F5S_realised_extended_window" and M.SUPPLEMENTARY[0]["placement"] == "supplementary"
    assert src.count("\\newcommand{\\PFcapRealExt}") == 1
    text = caps["realised_extended"]
    tokens, words = C.word_counts(text)
    assert 70 <= tokens <= 225 and 70 <= words <= 225
    used = set(re.findall(r"\\(PF[A-Za-z]+)", raw["PFcapRealExt"]))
    assert {"PFXRealisedStart", "PFXRealisedEnd", "PFRealisedN", "PFRealisedExtMonthsPast", "PFRealisedRatePct", "PFRealisedExtQskewOrig",
            "PFRealisedMainQskewOrig", "PFRealisedMainQskewModel", "PFRealisedModelRatePct", "PFRealisedExtQskewModel"} <= used <= set(nums)
    al = _aligned_json()
    # the three skewness values and the two rates of the S1 caption are the data's, at the rates the caption states in words
    assert round(al["full"]["original_rate"]["qskew"], 2) == -0.55 and al["full"]["original_rate"]["rate_pct"] == 4.5
    assert round(al["aligned"]["original_rate"]["qskew"], 2) == -0.27 and round(al["aligned"]["model_rate"]["qskew"], 2) == -0.29
    assert al["aligned"]["model_rate"]["rate_pct"] == 4.0 and al["full"]["n"] == 316 and al["full"]["months_past_expiry"] == 4.4
    assert "against −0.27 for the aligned window at the same 4.5% rate (−0.29 in Figure 5 at 4.0%); at 4.0% the full-window value is −0.56" in text
    assert round(al["full"]["model_rate"]["qskew"], 2) == -0.56 and al["full"]["model_rate"]["rate_pct"] == 4.0
    assert not re.search(r"effective sample size|autocorrelation", text)           # the S1 caption quotes no autocorrelation or sample size


@pytest.mark.archive
def test_figure_s1_section_labels_the_lag_one_value_and_quotes_no_effective_sample_size(figures_md):
    s1 = figures_md.split("### Figure S1:")[1].split("## 3. Regeneration")[0]
    assert "pairwise Pearson correlation of consecutive standardised closes" in s1 and "0.99" in s1
    assert "effective sample size" not in s1.lower() and "n_eff" not in s1 and "standard sample autocorrelation" not in s1
    assert "sensitivity result, not the main comparison" in s1 and "Bowley" not in s1 and "price-curvature" not in s1
    f5 = figures_md.split("### Figure 5:")[1].split("### Figure 6:")[0]   # figure 6: the Figure 5 section ends at the Figure 6 heading
    for needle in ("0.97", "0.94", "3.6", "6.6", "pairwise Pearson", "standard sample autocorrelation (Box–Jenkins form, biased denominator)"):
        assert needle in f5, needle


# ========================== second cold read of the final booklet: Table 5, the notation of Figure 1, the maturity of Figure 3, the rate of S1 ====
@pytest.mark.archive
def test_figure_5_and_s1_captions_cite_table_5_and_no_file(caps, src):
    """Finding 2: the Figure 5 caption cites Table 5 (printed in the booklet and the deck), not "the FIGURES.md supporting table"; the S1
    caption cites it for its 4.0% value; no caption names a file or a "supporting table"."""
    raw = C.read_captions()
    assert "its values are in Table~\\ref{tab:real}." in raw["PFcapReal"] and "(Table~\\ref{tab:real})" in raw["PFcapRealExt"]
    assert "its values are in Table 5." in caps["realised"] and "(Table 5)" in caps["realised_extended"]
    for key, text in caps.items():
        assert "FIGURES.md" not in text and "supporting table" not in text, key
    assert "FIGURES.md" not in src and "supporting table" not in src
    assert C.expand(r"Table~\ref{tab:real}", {}) == "Table 5"
    with pytest.raises(ValueError, match="unknown label"):
        C.expand(r"Table~\ref{tab:other}", {})


@pytest.mark.archive
def test_s1_caption_states_the_rate_and_the_4_0_percent_value(caps, nums):
    """Finding 5 (cold read 3: "the earlier version of this figure", not "the original analysis"): S1 differs from Figure 5 in the window AND the
    rate; the caption states 4.5% (the rate of the earlier version of this figure) and the model's 4.0%, keeps the
    same-rate comparison (full window against aligned window, both at 4.5%) and gives the full-window value at 4.0% (also in Table 5)."""
    s1 = caps["realised_extended"]
    assert "Discounted at 4.5%, the rate of the earlier version of this figure; Figure 5 uses the model rate, 4.0%." in s1
    assert "the original analysis" not in s1
    assert s1.count("4.5%") >= 2 and s1.count("4.0%") >= 2
    assert nums["PFRealisedExtQskewModel"]["plain"] == "−0.56" and nums["PFRealisedExtQskewOrig"]["plain"] == "−0.55"
    assert "at 4.0% the full-window value is −0.56 (Table 5)" in s1
    assert "−0.55 here, against −0.27 for the aligned window at the same 4.5% rate" in s1             # the same-rate comparison is kept
    al = _aligned_json()
    assert al["full"]["model_rate"]["rate_pct"] == 4.0 and al["full"]["original_rate"]["rate_pct"] == 4.5
    assert round(al["full"]["model_rate"]["qskew"], 2) == -0.56 and round(al["full"]["original_rate"]["qskew"], 2) == -0.55
    assert round(al["aligned"]["original_rate"]["qskew"], 2) == -0.27 and round(al["aligned"]["model_rate"]["qskew"], 2) == -0.29
    rows = {r[0]: r[1] for r in C.table_rows(nums)}                                                      # ... and Table 5 gives the 4.0% value
    assert rows["quantile (5/50/95) skewness, 4.0%"] == "−0.56" and rows["quantile (5/50/95) skewness, 4.5%"] == "−0.55"


@pytest.mark.archive
def test_figure_1_caption_defines_the_notation_and_the_source(caps, nums, metas):
    """Findings 1 and 10 (cold read 3: F_T and T = τ): S₀, r, T = τ and the forward F_T = S₀e^{rT} are defined in the Figure 1 caption, with the values of the data, and the
    prices are called reported prices of undocumented source."""
    d = caps["dax_rawfd"]
    assert (nums["PFSpot"]["plain"], nums["PFRate"]["plain"]) == ("5752.51", "0.04")
    assert metas["dax_rawfd"]["S0"] == M.S0 == 5752.51 and metas["dax_rawfd"]["r"] == M.R == 0.04
    assert "S₀ = 5752.51, r = 0.04; T = τ, the time to expiry in years; forward F_T = S₀e^(rT)" in d and "F_τ" not in d
    assert d.count("(source not documented in the data)") == 1 and "reported prices (source not documented in the data)" in d
    assert d.index("S₀ = 5752.51") < d.index("τ = 0.373") < d.index("(a)") < d.index("(source not documented in the data)") < d.index("(b)")
    assert "market quotes" not in d.lower()
    assert "F_T" in caps["bsbench"] and caps["bsbench"].count("T = τ") == 1             # Figure 4 writes F_T for the forward at T = τ


@pytest.mark.archive
def test_figure_3_caption_states_the_maturity_of_the_k_ranges(caps, nums, metas):
    """Finding 9: "below K ≈ 3400" is the τ = 0.123 range; the τ = 0.373 range 540–1990 is that of Figure 1."""
    iv = caps["ivsmile"]
    assert "below K ≈ 3400 at τ = 0.123 (at τ = 0.373, K ≈ 540–1990; Figure 1)" in iv and "here below" not in iv      # cold read 3
    sa = metas["ivsmile"]["static_arbitrage"]["per_tau"]
    assert sa[0]["K_neg_hi_r100"] == 3400 == nums["PFIvsArbKhiA"]["value"]                      # τ = 0.123
    assert (sa[2]["K_neg_lo_r10"], sa[2]["K_neg_hi_r10"]) == (540.0, 1990.0)                     # τ = 0.373
    assert (nums["PFIvsArbKloC"]["value"], nums["PFIvsArbKhiC"]["value"]) == (540.0, 1990.0)
    assert "(K ≈ 540–1990 at τ = 0.373;" in caps["dax_rawfd"]                                    # the same range in the Figure 1 caption
    assert VERBATIM_IVS in iv                                                                    # the verbatim sentence is untouched


@pytest.mark.archive
def test_figure_4_caption_says_the_nn_is_just_below_the_0603_bracket(caps, nums, metas):
    """Finding 6: "the NN lies within 0.2 percentage points of them, just below the τ = 0.603 bracket", the footnote verbatim."""
    bs = caps["bsbench"]
    assert "the NN lies within 0.2 percentage points of them, just below the τ = 0.603 bracket." in bs
    q = metas["bsbench"]["quote_bracket_summary"]
    b = [p["quote_bracket"] for p in metas["bsbench"]["per_tau"]]
    assert q["nn_within_bracket_tol_pp_tau"] == 0.603 and b[3]["nn_inside"] is False and b[3]["nn_minus_lo_pp"] < 0
    assert nums["PFXBsbNnOutD"]["plain"] == "0.17" and nums["PFBsbNnOutMaxPp"]["plain"] == "0.2"
    assert nums["PFBsbNnOutMaxPp"]["bound"] == "upper" and 0.1 < b[3]["nn_outside_pp"] <= nums["PFBsbNnOutMaxPp"]["value"]
    assert "\u2020" + VERBATIM_FOOTNOTE in bs and bs.endswith("within the adopted 250-point support margin.")


@pytest.mark.archive
def test_every_caption_is_within_225_tokens(caps, nums):
    """The nine captions, in whitespace tokens and in tokens with a letter or digit; the caption of Table 5 is shorter still."""   # figure 6: nine (the docstring said eight)
    assert len(caps) == 9   # figure 6: the eight figures and S1 (was 8)
    for key, text in caps.items():
        tokens, words = C.word_counts(text)
        assert tokens <= 225 and words <= 225, (key, tokens, words)
    assert C.word_counts(C.table_caption(nums))[0] <= 100


@pytest.mark.archive
def test_table_5_macros_resolve_and_every_entry_is_a_macro(nums, metas):
    """Table 5 (table5.tex, one source for the booklet, the deck and FIGURES.md): every macro it uses is defined, no entry is typed by hand, every
    skewness row names its statistic (quantile 5/50/95 or quartile 25/50/75, never both), and the values are the data's."""
    macros = C.read_table_macros()
    assert sorted(macros) == ["PFtabReal", "PFtabRealCaption"]
    used = set(re.findall(r"\\(PF[A-Za-z]+)", macros["PFtabReal"] + macros["PFtabRealCaption"]))
    assert len(used) >= 30 and used <= set(nums), sorted(used - set(nums))
    bare = re.sub(r"\\PF[A-Za-z]+|\\ref\{[^}]*\}|\\multicolumn\{\d+\}|\*\{5\}|\(5/50/95\)|\(25/50/75\)|AR\(1\)|lag-1", "", macros["PFtabReal"])
    assert re.findall(r"\d", bare) == [], bare                                                      # every entry is a macro
    assert not re.search(r"bowley", macros["PFtabReal"] + macros["PFtabRealCaption"], flags=re.IGNORECASE)    # the aliases, not the old names
    v = lambda name: nums[name]["plain"]                                                            # noqa: E731
    pad = lambda *cells: list(cells) + [""] * (6 - len(cells))                                      # noqa: E731
    words = ("One", "Two", "Three", "Four", "Five")
    rows = C.table_rows(nums)
    assert rows == [
        pad("Realised path (P), Figure 5: aligned window, to the longest expiry, discounted at 4.0%"),
        pad("statistic", "value", "second value"),                                                  # cold read 3: a column-header row in each realised block
        pad("closes", v("PFRealisedMainN")),
        pad("first close, last close", v("PFRealisedMainStart"), v("PFRealisedMainExpiry")),
        pad("quantile (5/50/95) skewness", v("PFRealisedMainQskewModel")),
        pad("quartile (25/50/75) skewness", v("PFRealisedMainQuartileModel")),
        pad("lag-1 autocorrelation: pairwise Pearson, standard estimator", v("PFRealisedMainLagOne"), v("PFRealisedMainLagOneAcf")),
        pad("AR(1) effective n: pairwise Pearson, standard estimator", v("PFRealisedMainNEff"), v("PFRealisedMainNEffAcf")),
        pad("fall: peak to trough, start to end", v("PFRealisedMainFallPct") + "%", v("PFRealisedMainEndFallPct") + "%"),
        pad("Implied (Q), Figures 5 and S1: the five NN densities"),
        pad("maturity τ (years)", *[v(f"PFTau{L}") for L in "ABCDE"]),
        pad("quantile (5/50/95) skewness", *[v(f"PFRealisedQskewImplied{w}") for w in words]),
        pad("quartile (25/50/75) skewness", *[v(f"PFXRealisedQuartileImplied{w}") for w in words]),
        pad("Realised path (P), Figure S1: full window, discounted at 4.5% unless stated"),
        pad("statistic", "value", "second value"),
        pad("closes", v("PFRealisedN")),
        pad("first close, last close", v("PFXRealisedStart"), v("PFXRealisedEnd")),
        pad("months after the longest expiry", v("PFRealisedExtMonthsPast")),
        pad("quantile (5/50/95) skewness, 4.5%", v("PFRealisedExtQskewOrig")),
        pad("quantile (5/50/95) skewness, 4.0%", v("PFRealisedExtQskewModel")),
        pad("quartile (25/50/75) skewness, 4.5%", v("PFRealisedExtQuartileOrig")),
        pad("lag-1 autocorrelation, pairwise Pearson, 4.5%", v("PFRealisedExtLagOne")),
        pad("quantile (5/50/95) skewness, aligned window of Figure 5, 4.5%", v("PFRealisedMainQskewOrig")),
    ]
    for r in rows:                                                                                  # one statistic per row, named
        if "skewness" in r[0]:
            assert ("quantile (5/50/95) skewness" in r[0]) != ("quartile (25/50/75) skewness" in r[0]), r[0]
    # the labelled statistic is the one the macro reads (the quartile of a curve is the smaller in magnitude) and the values are the data's
    per_tau = metas["realised"]["per_tau"]
    for j, w in enumerate(words):
        assert nums[f"PFRealisedQskewImplied{w}"]["value"] == per_tau[j]["qskew_clipped"]
        assert nums[f"PFXRealisedQuartileImplied{w}"]["value"] == per_tau[j]["bowley_quartile_clipped"]
        assert abs(per_tau[j]["bowley_quartile_clipped"]) < abs(per_tau[j]["qskew_clipped"])
    al = _aligned_json()
    assert al["aligned"]["end"] == al["aligned"]["expiry_date"] == "2002-06-21" and al["aligned"]["start"] == "2001-08-07"      # "last close" is the expiry
    assert al["full"]["start"] == "2001-08-07" and al["full"]["end"] == "2002-11-01" and (al["aligned"]["n"], al["full"]["n"]) == (221, 316)
    m, f4, f45 = al["aligned"]["model_rate"], al["full"]["model_rate"], al["full"]["original_rate"]
    assert (round(m["qskew"], 2), round(m["bowley_quartile"], 2), round(m["lag1_autocorr"], 2), round(m["lag1_acf_standard"], 2),
            round(m["n_eff_ar1"], 1), round(m["n_eff_acf"], 1)) == (-0.29, -0.02, 0.97, 0.94, 3.6, 6.6)
    assert (round(al["aligned"]["fall_peak_to_trough_pct"]), round(al["aligned"]["fall_start_to_end_pct"])) == (34, 26)
    assert (round(f45["qskew"], 2), round(f4["qskew"], 2), round(f45["bowley_quartile"], 2), round(f45["lag1_autocorr"], 2),
            al["full"]["months_past_expiry"]) == (-0.55, -0.56, -0.48, 0.99, 4.4)
    assert round(al["aligned"]["original_rate"]["qskew"], 2) == -0.27


@pytest.mark.archive
def test_table_reader_refuses_what_it_does_not_know(tmp_path, nums):
    """The Markdown reader of table5.tex is as strict as the caption expander: an undefined macro, an unknown command or text after a multicolumn
    cell is an error."""
    def table(body):
        f = tmp_path / "t.tex"
        f.write_text("\\newcommand{\\PFtabReal}{\\begin{tabular}{@{}lr@{}}\n" + body + "\n\\end{tabular}}\n\\newcommand{\\PFtabRealCaption}{c}\n")
        return str(f)
    assert C.table_rows(nums, path=table("a & \\PFTauA\\\\\n\\multicolumn{2}{l}{title}\\\\")) == [["a", "0.123"], ["title", ""]]
    with pytest.raises(ValueError, match="undefined number macro"):
        C.table_rows(nums, path=table("a & \\PFNoSuchMacro\\\\"))
    with pytest.raises(ValueError, match="unknown math command"):
        C.table_rows(nums, path=table("a & $\\frobnicate$\\\\"))
    with pytest.raises(ValueError, match="text after a multicolumn"):
        C.table_rows(nums, path=table("\\multicolumn{2}{l}{title} stray\\\\"))


@pytest.mark.archive
def test_phrase_sweep_of_captions_booklet_table_and_template(caps, src):
    """'FIGURES.md', 'predefined' and 'Bowley' are in no caption, in the booklet or in Table 5; 'price-curvature' is only in the Figure 2 caption
    source (and in Section 7.2 of the derivation note, checked with the other repository-only files); the template prose has neither
    'Bowley' nor 'price-curvature' (the quoted old text of sections 6 and 8 does; 'predefined' is disclosed in section 4 on purpose)."""
    booklet, table = (open(p, encoding="utf-8").read() for p in (BOOKLET_TEX, TABLE_TEX))
    for name, text in [("captions.tex", src), ("booklet.tex", booklet), ("table5.tex", table), *caps.items()]:
        low = text.lower()
        assert "FIGURES.md" not in text and "predefined" not in low and "bowley" not in low, name
    assert src.count("price-curvature") == 1 and "price-curvature" in C.read_captions()["PFcapSelf"]
    assert "price-curvature" not in booklet and "price-curvature" not in table
    prose = _prose_without_old_claims(open(TEMPLATE, encoding="utf-8").read())
    assert "bowley" not in prose.lower() and "price-curvature" not in prose


@pytest.mark.archive
def test_figures_md_table_5_is_the_latex_table_and_the_notes_follow_the_second_cold_read(figures_md, nums):
    """FIGURES.md: Table 5 generated from table5.tex into the Figure 5 section, the notes of the second cold read in the figure sections, the two
    section 7 follow-ups and the section 8 group with one row per finding."""
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]                          # noqa: E731
    f1, f2, f3 = sec("### Figure 1:", "### Figure 2:"), sec("### Figure 2:", "### Figure 3:"), sec("### Figure 3:", "### Figure 4:")
    f4, f5, s1 = sec("### Figure 4:", "### Figure 5:"), sec("### Figure 5:", "### Figure 6:"), sec("### Figure S1:", "## 3. Regeneration")   # figure 6: the Figure 5 section ends at the Figure 6 heading
    # the generator reads the cells of table5.tex: three blocks, the same rows, the title of each block in bold
    ctx = MF.Ctx()
    md = MF.table_tab5(ctx)
    assert md in figures_md and md.count("\n**") == 3 and md.startswith("**Table 5.** Values behind Figures 5 and S1.")
    assert [r[0] for r in C.table_rows(nums, markdown=True) if r[0] and not any(r[1:])] == [
        "Realised path (P), Figure 5: aligned window, to the longest expiry, discounted at 4.0%",
        "Implied (Q), Figures 5 and S1: the five NN densities",
        "Realised path (P), Figure S1: full window, discounted at 4.5% unless stated"]
    assert "**Table 5, the supporting table of Figures 5 and S1.**" in f5 and "one source (`table5.tex`)" in f5 and "every entry is a number macro" in f5
    assert "every skewness row names its statistic, and the two are never mixed" in f5
    # F1: the notation and the source of the prices
    assert "- Notation and source of the prices" in f1 and "the spot S<sub>0</sub> = 5752.51 and the rate r = 0.04 per year" in f1
    assert "F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>, with T = τ the ACT/365 year fraction of the maturity" in f1             # cold read 3
    assert "The data files do not document where the 217 prices come from, so the caption says so" in f1
    # F2: the kernel bandwidth and the dotted ends; F3: rate, forward and the maturity of each K range; F4: the NN against the 0.603 bracket (redesign 2026-11-02: not drawn)
    assert "bandwidth h = 109 index points at τ = 0.373; the caption says \"the same Gaussian kernel\" without the number" in f2
    assert "the shading of that region and its legend entry (second cold read, R4) were removed in the redesign of 2026-11-02" in f2   # redesign 2026-11-02:
    assert "- Rate, forward and the K ranges:" in f3 and "uses the rate r = 0.04 per year" in f3
    assert "below K ≈ 3400 at τ = 0.123 and K = 540-1990 at τ = 0.373 (the range of the Figure 1 caption)" in f3
    assert "- The NN against the τ = 0.603 bracket" in f4   # redesign 2026-11-02:
    assert "the grey bracket of the excluded τ = 0.123 (its NN value is the open marker, which stays and has no legend entry)" in f4   # redesign 2026-11-02:
    assert "the arrow of the upper bound at τ = 0.2 (Q ≤ 7.1%: the quotes give no lower end there)" in f4   # redesign 2026-11-02:
    assert ("the legend entries 'excluded (open; grey bracket)' and 'upper bound only' (R4, R5)" in f4   # redesign 2026-11-02:
            and "the brackets are not drawn since the redesign of 2026-11-02" in f4)   # redesign 2026-11-02:
    assert ("The NN lies 0.17 percentage points below the lower end of the τ = 0.603 bracket, the largest of the three distances (0.13 above "
            "the degenerate τ = 0.373 bracket, inside the τ = 0.871 bracket), and the caption's \"within 0.2 percentage points\" is that "
            "distance rounded up.") in f4
    # F5 and S1: the rate in words, Table 5, no interval, the follow-up
    assert "- Rate choice, in words: the realised curve of this figure is discounted at 4.0%, the rate of the calibrated model" in f5
    assert "Figure S1 is discounted at 4.5%, the rate of the original analysis, so that it reproduces that analysis' −0.55" in f5
    assert "- No interval is reported for the realised skewness" in f5
    assert "A block-bootstrap or rolling-start interval for the realised skewness is a follow-up, not done (section 7)." in f5
    assert "- Rate: Figure S1 is discounted at 4.5%, the rate of the original analysis" in s1 and "Figure S1 is not recomputed at 4.0%, because it must reproduce the original 4.5% result." in s1
    assert "Table 5 (in the Figure 5 section above; the booklet and the deck show it)" in s1 and "No interval is reported for the realised skewness" in s1
    # section 7: the interval follow-up and the approved design
    s7 = figures_md.split("## 7. Limitations and out-of-scope follow-ups")[1].split("## 8.")[0]
    assert "- A block-bootstrap or rolling-start interval for the realised quantile skewness of Figures 5 and S1" in s7
    assert "it is a follow-up (second cold read, finding 4)" in s7
    assert "- The Figure 2 palette and the dark ±2 s.e. band were the approved design and were not changed (second cold read, finding 7)" in s7   # redesign 2026-11-02:
    assert "the dark band, the shading of the out-of-range region and its legend entry are no longer drawn (section 8)" in s7   # redesign 2026-11-02: superseded by the design brief
    # section 8: the group, one row per finding, four columns, the outcome in the resolution
    grp = figures_md.split("### Second cold read (final booklet)")[1]
    rows = [ln for ln in grp.splitlines() if re.match(r"\| scr-\d+ \|", ln)]
    assert [int(re.match(r"\| scr-(\d+) \|", ln).group(1)) for ln in rows] == list(range(1, 11)) and all(ln.count("|") == 5 for ln in rows)
    assert "| # | Finding | Resolution | Where |" in grp and "{{" not in grp and "[[" not in grp
    outcome = [ln.split("|")[3].strip().split(":")[0] for ln in rows]
    assert [o.startswith("Fixed") for o in outcome] == [True, True, True, False, False, True, True, False, True, True]
    assert [o.startswith("Not adopted") for o in outcome] == [False, False, False, True, True, False, False, True, False, False]
    assert "Not adopted, with the reason: S1 is not recomputed at 4.0%, because it must reproduce the original 4.5% result (−0.55)" in rows[4]
    assert "Not adopted: the palette and the dark band are the approved design" in rows[6] and "Fixed in part (R4)" in rows[2] and "Fixed (R4)" in rows[6]
    assert "below K ≈ 3400 at τ = 0.123 (540-1990 at τ = 0.373; Figure 1)" in rows[8] and "just below the τ = 0.603 bracket" in rows[5]
    assert "reported prices (source not documented in the data)" in rows[0] and "Table 5" in rows[1] and "Table 5 defines P and Q" in rows[9]
    assert "price-curvature" not in "\n".join(ln for ln in figures_md.splitlines() if not ln.startswith(">"))


# ================================================== repository-only: the deck (outside the figure archive) ====
def test_deck_has_the_table_5_backup_frame_after_s1_and_no_stale_phrases():
    if not os.path.isfile(DECK_TEX):
        pytest.skip("presentation/journal_forward_density.tex is not part of this tree (repository-only check)")
    deck = open(DECK_TEX, encoding="utf-8").read()
    body = "\n".join(ln for ln in deck.splitlines() if not ln.lstrip().startswith("%"))
    assert "\\input{../paper_figures/table5.tex}" in body
    assert "FIGURES.md" not in deck and "predefined" not in deck.lower() and "price-curvature" not in deck and "bowley" not in deck.lower()
    assert "market quotes" not in deck.lower() and "also negative" not in deck and "the original analysis" not in deck       # cold read 3: phrase sweep
    assert "\\renewcommand{\\arraystretch}{0.88}\\resizebox{0.92\\linewidth}{!}{\\PFtabReal}" in body                # rows at 0.88 so that Table 5 fits its frame
    frames = re.findall(r"\\begin\{frame\}\{([^}]*)\}", body)
    assert len(frames) == 14 and frames[-2:] == ["Backup: sensitivity to the realised window", "Backup: values for Figure 5 and S1"]     # figure 6: 14 frames, 15 pages with the title (was 13 and 14)
    assert frames[frames.index("Against the path the index actually took") + 1] == "Is the asymmetry broadly the one the DAX showed?"   # figure 6: the Figure 6 frame follows the Figure 5 frame directly
    assert body.index("{fig:real}{\\PFcapReal}") < body.index("{fig:option}{\\PFcapOption}") < body.index("\\begin{frame}{The claim}")   # figure 6: and comes before the claim frames
    assert body.count("\\PFcapOption") == 1 and body.count("\\includegraphics[width=\\linewidth]{F6_option_vs_dax.pdf}") == 1   # figure 6: the caption macro and the figure, once each
    assert "Six questions, one figure each" in body and "(Figure~\\ref{fig:option})" in body   # figure 6: the question frame counts six questions, and the claim frame cites Figure 6
    assert len(re.findall(r"\\PFtabReal(?![A-Za-z])", body)) == 1 and body.count("\\PFtabRealCaption") == 1
    assert "\\resizebox{0.92\\linewidth}{!}{\\PFtabReal}" in body
    assert "\\newcounter{pTab}" in body and "\\setcounter{pTab}{4}" in body                     # the number printed is 5
    assert "\\refstepcounter{pTab}\\label{tab:real}" in body and "\\figcap[\\tiny]{Table~\\thepTab.}{\\PFtabRealCaption}" in body
    assert body.index("\\label{fig:realext}") < body.index("\\label{tab:real}") < body.index("\\end{document}")
    assert body.rindex("\\begin{frame}") > body.index("\\label{fig:realext}")                  # Table 5 is the last frame, after S1


@pytest.mark.skipif(not (HAVE_LATEX and HAVE_POPPLER), reason="pdflatex / poppler not installed")
def test_deck_builds_to_fifteen_pages_with_table_5_on_the_last(tmp_path):   # figure 6: fifteen pages (was fourteen); the name said fourteen
    if not os.path.isfile(DECK_TEX):
        pytest.skip("presentation/journal_forward_density.tex is not part of this tree (repository-only check)")
    pdfs = [os.path.join(M.OUT_PDF, f["out_stem"] + ".pdf") for f in M.FIGURES + M.SUPPLEMENTARY]
    if not all(os.path.isfile(p) for p in pdfs):
        pytest.skip("figure PDFs not built (python -m paper_figures.build_all)")
    pf, pres = tmp_path / "paper_figures", tmp_path / "presentation"
    (pf / "out" / "pdf").mkdir(parents=True)
    (pres / "figures").mkdir(parents=True)
    for p in pdfs:
        shutil.copy(p, pf / "out" / "pdf")
    shutil.copy(CAPTIONS_TEX, pf)
    shutil.copy(TABLE_TEX, pf)
    shutil.copy(DECK_TEX, pres)
    N.write(out_dir=str(pf / "out"))
    env = dict(os.environ, SOURCE_DATE_EPOCH="0", TZ="UTC", LC_ALL="C")
    for _ in range(2):
        proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "journal_forward_density.tex"], cwd=pres,
                              capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stdout[-1500:]
    log = open(pres / "journal_forward_density.log", encoding="utf-8", errors="replace").read()
    assert "Overfull" not in log and "Reference `" not in log and "undefined" not in log.lower().replace("undefined control", "")
    pdf = str(pres / "journal_forward_density.pdf")
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
    assert pages == 15   # figure 6: was 14
    last = norm(subprocess.run(["pdftotext", "-layout", "-f", "15", "-l", "15", pdf, "-"], capture_output=True, text=True).stdout)   # figure 6: Table 5 is on page 15 (was 14)
    squash = lambda x: re.sub(r"[\s\-\u2010-\u2015\u00ad]+", "", x)   # figure 6: white space and hyphens do not matter: the caption breaks lines at hyphens  # noqa: E731
    f6 = squash(subprocess.run(["pdftotext", "-f", "9", "-l", "9", pdf, "-"], capture_output=True, text=True).stdout)   # figure 6: the Figure 6 frame is page 9, after the Figure 5 frame; read in reading order, because the tick labels of the figure interleave with the caption in -layout mode
    assert all(squash(s) in f6 for s in ("Is the asymmetry broadly the one the DAX showed?", "Figure 6.", "Realised DAX:", "A shape comparison only, not a forecast or a goodness-of-fit test."))   # figure 6: title, number, legend words and the closing disclosure of the caption, in full
    for needle in ("Backup: values for Figure 5 and S1", "Table 5.", "quantile (5/50/95) skewness", "quartile (25/50/75) skewness", "maturity τ (years)"):
        assert needle in last, needle
    everything = norm(subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout)
    # the Figure 5 slide sets the caption beside the figure: in -layout mode the tick labels of the figure interleave with the caption lines
    # ("its values are / 2 4 / in Table 5"), so the citation is read in reading order (no -layout)
    reading_order = norm(subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout)
    assert "FIGURES.md" not in everything and "FIGURES.md" not in reading_order and "its values are in Table 5" in reading_order


# ============================================== cold read 3 (after the correction round): captions, Table 5, notes, sweeps ====
@pytest.mark.archive
def test_cold_read_3_caption_wording_of_figures_1_5_s1_and_a2(caps, nums, metas):
    """(a) Figure 1: F_T (not F_τ), T = τ defined once with its unit, Q defined next to the NN density, 'reported prices'; (b) Figure 5: the quartile form
    is 'near zero' for the realised curve, never 'also negative', and the effective sample size and the missing interval are stated; (c) S1: 'the
    earlier version of this figure'; (d) A2: 'the DAX price network of Figure 1'."""
    raw = C.read_captions()
    d, rl, s1, ex = caps["dax_rawfd"], caps["realised"], caps["realised_extended"], caps["extraction_check"]
    # (a)
    assert "F_T" in d and "F_τ" not in d and d.count("F_T =") == 1 and "F_\\tau" not in raw["PFcapDax"]
    assert d.count("T = τ") == 1 and "T = τ, the time to expiry in years; forward F_T = S₀e^(rT)" in d
    assert d.count("risk-neutral measure") == 1 and "(Q, the risk-neutral measure; automatic differentiation)" in d
    assert d.index("NN density") < d.index("Q, the risk-neutral measure") < d.index("Finite difference: three-point second differences")   # redesign 2026-11-02: Q is defined next to the density
    assert d.index("T = τ") < d.index("F_T") < d.index("τ = 0.373") < d.index("(a)")                                          # defined before use
    assert "reported prices (source not documented in the data)" in d and "market quotes" not in d.lower()
    assert (nums["PFSpot"]["plain"], nums["PFRate"]["plain"]) == ("5752.51", "0.04") and "\\PFSpot" in raw["PFcapDax"] and "\\PFRate" in raw["PFcapDax"]
    # (b)
    assert "The 25/50/75 quartile form is near zero for the realised curve and larger in magnitude for the implied curves; its values are in Table 5." in rl
    assert "also negative" not in rl and "also negative" not in raw["PFcapReal"]
    assert "the effective sample size is 3.6 (Table 5) and no sampling interval is given" in rl
    assert nums["PFRealisedMainNEff"]["plain"] == "3.6" and "\\PFRealisedMainNEff" in raw["PFcapReal"]
    assert round(_aligned_json()["aligned"]["model_rate"]["n_eff_ar1"], 1) == 3.6
    # (c)
    assert "the rate of the earlier version of this figure" in s1 and "the original analysis" not in s1 and "Figure 5 uses the model rate, 4.0%" in s1
    assert "at 4.0% the full-window value is −0.56 (Table 5)" in s1 and "−0.55 here, against −0.27 for the aligned window at the same 4.5% rate" in s1
    # (d)
    assert "for the DAX price network of Figure 1, where AD is" in ex and "same trained price network" not in ex


@pytest.mark.archive
def test_table_5_has_column_headers_and_the_estimator_note(nums):
    """Cold read 3: every block of Table 5 opens with its column headers (the realised blocks 'statistic | value | second value', the implied block its
    maturity row, which FIGURES.md uses as the Markdown header) and the caption defines the two estimators that the rows name."""
    rows = C.table_rows(nums)
    titles = [i for i, r in enumerate(rows) if r[0] and not any(r[1:])]
    assert len(titles) == 3
    pad = lambda *cells: list(cells) + [""] * (6 - len(cells))                                      # noqa: E731
    assert rows[titles[0] + 1] == pad("statistic", "value", "second value")
    assert rows[titles[1] + 1] == pad("maturity τ (years)", *[nums[f"PFTau{L}"]["plain"] for L in "ABCDE"])
    assert rows[titles[2] + 1] == pad("statistic", "value", "second value")
    md = MF.table_tab5(MF.Ctx())
    assert md.count("| statistic | value | second value |") == 2 and "| maturity τ (years) | 0.123 | 0.200 | 0.373 | 0.603 | 0.871 |" in md
    tex = open(TABLE_TEX, encoding="utf-8").read()
    assert tex.count("statistic & value & second value\\\\") == 2                                     # in the LaTeX table itself, not only in the Markdown
    note = C.table_caption(nums)
    assert ("Standard estimator: sample autocorrelation with the sample mean and the full-sum denominator (Box–Jenkins form); "
            "pairwise Pearson: correlation of consecutive standardised closes.") in note and note.endswith("closes.")
    labels = " ".join(r[0] for r in rows)
    assert "standard estimator" in labels and "pairwise Pearson" in labels                          # the two terms the note defines are the ones the rows use
    assert C.word_counts(note)[0] <= 100


@pytest.mark.archive
@pytest.mark.parametrize("key", list(C.CAPTION_MACROS))
def test_each_caption_is_within_225_tokens_after_cold_read_3(key, caps):
    tokens, words = C.word_counts(caps[key])
    assert 70 <= tokens <= 225 and 70 <= words <= 225, (key, tokens, words)


@pytest.mark.archive
def test_s1_caption_shoulder_on_the_left_flank_follows_the_arrays(caps):
    """Cold read 3: 'a shoulder on its left flank' (the caption gives no z value: a position read from a plot is not a macro) holds while the full-window
    realised kernel density flattens on its left flank between two steep stretches, which none of the five implied curves does."""
    ar = np.load(os.path.join(M.DATA_DIR, "realised.npz"))
    z, f = ar["kde_z"], ar["kde"]
    slope = np.gradient(f, z[1] - z[0])
    at = lambda z0: int(np.argmin(np.abs(z - z0)))                                                  # noqa: E731
    assert slope[at(-2.0)] > 0.14 and slope[at(-1.5)] < 0.06 and abs(slope[at(-0.8)]) < 0.01 and slope[at(-0.4)] > 0.13
    flank = (z >= -1.6) & (z <= -0.4)
    assert slope[flank].min() < 0.0 < slope[at(0.0)]                                                # the density stops rising, then rises steeply to the peak
    assert abs(z[int(np.argmax(f))] - 0.65) < 0.01 and 0.15 < f[at(-1.5)] < 0.18 and 0.15 < f[at(-0.8)] < 0.18
    grid = np.linspace(-1.6, -0.4, 241)
    for j in range(5):                                                                              # the implied curves keep rising through the same stretch
        g = np.interp(grid, ar["z"][j], ar["g"][j])
        assert np.gradient(g, grid[1] - grid[0]).min() > 0.1, j
    text = caps["realised_extended"]
    assert "The realised curve's shape also departs from the implied curves, with a shoulder on its left flank." in text
    assert not re.search(r"\bz\b", text) and not re.search(r"[−-]1\.5", text)                      # no bare number for the position


@pytest.mark.archive
def test_cold_read_3_phrase_sweep(caps, src):
    """'Market quotes' is in no caption, in the booklet or in Table 5; 'also negative' is not in the Figure 5 caption; 'the original analysis' is in no
    caption; 'F_τ' is in no caption (F_T is used); 'FIGURES.md' is in no caption and not in the booklet (the deck: see the deck test)."""
    booklet, table = (open(p, encoding="utf-8").read() for p in (BOOKLET_TEX, TABLE_TEX))
    raw = C.read_captions()
    for name, text in [("captions.tex", src), ("booklet.tex", booklet), ("table5.tex", table), *caps.items(), *raw.items()]:
        assert "market quotes" not in text.lower(), name
        assert "FIGURES.md" not in text, name
    for name, text in [("captions.tex", src), *caps.items(), *raw.items()]:
        assert "the original analysis" not in text, name
        assert "F_τ" not in text and "F_\\tau" not in text, name
    assert "also negative" not in caps["realised"] and "also negative" not in raw["PFcapReal"]


@pytest.mark.archive
def test_figures_md_cold_read_3_group_notes_and_follow_ups(figures_md, nums):
    """FIGURES.md after cold read 3: the Figure 1 conventions note, the Figure 4 legend entry and the definition of the 250-point support margin, the
    section 4 notation, the section 6 old wordings, the four section 7 follow-ups (each 'not done') and the section 8 group with one row per finding."""
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]                          # noqa: E731
    f1, f4, f5 = sec("### Figure 1:", "### Figure 2:"), sec("### Figure 4:", "### Figure 5:"), sec("### Figure 5:", "### Figure 6:")   # figure 6: the Figure 5 section ends at the Figure 6 heading
    a2, s1 = sec("### Figure A2:", "### Figure S1:"), sec("### Figure S1:", "## 3. Regeneration")
    # Figure 1: T = τ, F_T and S_T, Q, and the legend entry 'Reported prices'; the lowest misfit moved from the caption to the notes
    assert "- Conventions (cold read 3): T = τ is the time to expiry in years, F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup> the forward at T and S<sub>T</sub> the index level at T." in f1
    assert "Q is the risk-neutral measure and P the physical one" in f1 and "the Figure 1 caption defines Q next to the NN density" in f1
    assert "The panel (a) legend entry 'Market quotes' became 'Reported prices' (R5)" in f1   # redesign 2026-11-02:
    assert "since the redesign of 2026-11-02 it is 'Market'" in f1 and "the caption alone says that these are reported prices of undocumented source" in f1   # redesign 2026-11-02:
    assert "the lowest misfit, is stated here since cold read 3, to keep the caption within its 225-token budget" in f1
    assert "the lowest RMS misfit of the plotted maturity (cold read 3; see the choice-of-maturity note)" in f1
    assert "Since cold read 3 the caption also says that the sign is the same at every maturity (outcome used: true;" in f1
    # Figure 4: the legend entries of the grey bracket (redesign 2026-11-02: removed with the brackets) and the margin of the footnote (defined in one sentence; the footnote itself is verbatim)
    assert "the legend entries 'excluded (open; grey bracket)' and 'upper bound only' (R4, R5)" in f4   # redesign 2026-11-02:
    assert "the legend does not carry a separate entry for it" not in f4
    assert ("- The support margin of the footnote: the 250-point support margin is the distance, in index points, by which the threshold 0.8 F<sub>T</sub> may lie "
            "beyond the quoted strike range (below the lowest or above the highest quoted strike) for a maturity to be accepted") in f4
    assert "K* ∈ [max(3600, lowest quote − 250), min(10000, highest quote + 250)]" in f4 and "the footnote itself stays verbatim" in f4
    assert "At τ = 0.2 the threshold, 4639, is 161 points below the lowest quoted strike, 4800, which is inside the margin" in f4
    # Figure 5, Figure A2 and Figure S1
    assert "near zero for the realised curve and larger in magnitude for the implied curves" in f5 and "also negative for both" not in f5
    assert "Since cold read 3 the caption says so (\"no sampling interval is given\") and gives the effective sample size by the Pearson estimator, 3.6 (Table 5)." in f5
    assert "the effective sample size by the standard estimator (6.6; the caption gives the Pearson one, 3.6)" in f5
    assert "- Network: the caption's \"the DAX price network of Figure 1\" names the network that the sweep of Figure A2 uses" in a2 and "nbexpk7" in a2
    assert "- Wording of the rate (cold read 3): the caption calls the 4.5% \"the rate of the earlier version of this figure\"" in s1
    assert "- Shape of the realised curve (cold read 3): the caption says that the realised curve's shape also departs from the implied curves, with a shoulder on its left flank." in s1
    assert "effective sample size" not in s1.lower() and "n_eff" not in s1
    # section 4: the notation bullet
    s4 = sec("## 4. Provenance", "## 5. Role table")
    assert ('"T = \u03c4" is defined in the Figure 1 caption (T, the time to expiry in years, and the forward F<sub>T</sub> = S<sub>0</sub>e<sup>rT</sup>) '
            'and restated in the Figure 4 caption; Q, the risk-neutral measure, is defined in the Figure 1 caption') in s4
    # section 6: the old wordings and their replacements
    cr3 = figures_md.split("## 6. Old claims")[1].split("## 7.")[0].split("### Cold read 3 (the correction round)")[1]
    items = [ln for ln in cr3.splitlines() if ln.startswith("- **[cr3]**")]
    assert len(items) == 6
    text6 = " ".join(items)
    for needle in ('"Market quotes"', '"Reported prices" (R5)', '"The 25/50/75 quartile form is also negative for both curves, but with magnitudes that differ"',
                   '"near zero for the realised curve and larger in magnitude for the implied curves; its values are in Table 5"',
                   '"Discounted at 4.5%, the rate of the original analysis"', '"the rate of the earlier version of this figure"', "T = τ, the time to expiry in years; forward F<sub>T</sub>",
                   '"(widest quoted strike range)"', '"for the same trained price network"', '"for the DAX price network of Figure 1"'):
        assert needle in text6, needle
    # section 7: four follow-ups, each marked not done
    s7 = figures_md.split("## 7. Limitations and out-of-scope follow-ups")[1].split("## 8.")[0]
    tail = s7.split("Not done after cold read 3 (the correction round):")[1]
    bullets = [ln for ln in tail.splitlines() if ln.startswith("- (")]
    assert [b[:5] for b in bullets] == ["- (a)", "- (b)", "- (c)", "- (d)"] and all("not done" in b.lower() for b in bullets)
    assert "bootstrap interval for the realised quantile skewness" in bullets[0] and "Q-implied occupation comparison" in bullets[1]
    assert "piecewise-linear, rounded case" in bullets[2] and "noise level of 2 vol points" in bullets[2]
    assert "null distribution of the pooled KS statistic" in bullets[3]
    # section 8: the group, one row per finding of the second cold read, four columns, the outcome first in the resolution
    grp = figures_md.split("### Cold read 3 (final booklet, after the correction round)")[1]
    rows = [ln for ln in grp.splitlines() if re.match(r"\| cr3-\d+ \|", ln)]
    assert [int(re.match(r"\| cr3-(\d+) \|", ln).group(1)) for ln in rows] == list(range(1, 13)) and all(ln.count("|") == 5 for ln in rows)
    assert "| # | Finding | Resolution | Where |" in grp and "{{" not in grp and "[[" not in grp
    kind = lambda o: "Fixed in part" if o.startswith("Fixed in part") else "Fixed" if o.startswith("Fixed") else "Not adopted" if o.startswith("Not adopted") else "?"   # noqa: E731
    outcome = [kind(ln.split("|")[3].strip()) for ln in rows]
    assert outcome == ["Fixed", "Fixed", "Fixed in part", "Not adopted", "Fixed", "Not adopted", "Not adopted", "Fixed in part", "Fixed", "Fixed in part",
                       "Not adopted", "Fixed"]
    assert all(ln.split("|")[4].strip() for ln in rows)                                             # every row says where
    assert "Reported prices" in rows[0] and "near zero" in rows[1] and "no sampling interval is given" in rows[2] and "approved design" in rows[3]
    assert "excluded (open; grey bracket)" in rows[4] and "upper bound only" in rows[4] and "user's decision" in rows[5] and "a shape comparison only" in rows[6]
    assert "not recomputed at 4.0%" in rows[7] and "the sign is the same at every maturity" in rows[8] and "F<sub>T</sub>" in rows[9] and "x ≈ 0.21" in rows[9]
    assert "new training or new noise runs" in rows[10] and "the DAX price network of Figure 1" in rows[11]

# redesign 2026-11-02: ======= the redesign for the paper (design brief): legend words, the hatch reader, the Figure 3 RMSE, the closure group =======
@pytest.mark.archive   # redesign 2026-11-02:
def test_captions_use_the_legend_words_of_the_renderers(caps):   # redesign 2026-11-02:
    # each redesigned caption names its objects with the legend words of its renderer (the LABEL_* constants, read as syntax trees)   # redesign 2026-11-02:
    ctx = MF.Ctx()   # redesign 2026-11-02:
    names = {"dax_rawfd": ("LABEL_MARKET", "LABEL_NN_FIT", "LABEL_FD"),   # redesign 2026-11-02:
             "selfconsistency": ("LABEL_FROM_PRICES", "LABEL_FROM_VOL", "LABEL_VARIATION", "LABEL_DIFFERENCE"),   # redesign 2026-11-02:
             "ivsmile": ("LABEL_MARKET", "LABEL_FROM_DENSITY", "LABEL_DIFFERENCE"),   # redesign 2026-11-02:
             "bsbench": ("LABEL_RECOVERED", "LABEL_BS")}   # redesign 2026-11-02:
    for key, constants in names.items():   # redesign 2026-11-02:
        for name in constants:   # redesign 2026-11-02:
            word = MF._renderer_constant(ctx, key, name).replace("$\\endash$", "–")   # redesign 2026-11-02: the en dash of Black-Scholes goes through mathtext in the plot
            assert word in caps[key], (key, name, word)   # redesign 2026-11-02:
    assert MF._renderer_constant(ctx, "dax_rawfd", "LABEL_NN") == "NN" and "(b) NN density" in caps["dax_rawfd"]   # redesign 2026-11-02: the legend word "NN" is the start of "NN density"


@pytest.mark.archive   # redesign 2026-11-02:
def test_hatch_reader_reports_a_hatch_only_where_a_renderer_defines_one(tmp_path):   # redesign 2026-11-02:
    # the generator no longer reads the removed HATCH constants as if they existed: it reports a hatch only where a renderer defines one   # redesign 2026-11-02:
    ctx = MF.Ctx()   # redesign 2026-11-02:
    render = tmp_path / "render"   # redesign 2026-11-02:
    render.mkdir()   # redesign 2026-11-02:
    (render / "ivsmile.py").write_text('LABEL_MARKET = "Market"\n')   # redesign 2026-11-02:
    (render / "bsbench.py").write_text('LABEL_RECOVERED = "Recovered"\n')   # redesign 2026-11-02:
    ctx.pf = str(tmp_path)   # redesign 2026-11-02:
    assert MF.hatch_patterns(ctx) == {} and MF.table_hatch(ctx).count("none (`HATCH` is not defined in `render/") == 2   # redesign 2026-11-02:
    (render / "ivsmile.py").write_text('HATCH = "////"\n')   # redesign 2026-11-02:
    (render / "bsbench.py").write_text('HATCH = "\\\\" * 4\n')   # redesign 2026-11-02:
    assert MF.hatch_patterns(ctx) == {"ivsmile": "////", "bsbench": "\\" * 4}   # redesign 2026-11-02:
    table = MF.table_hatch(ctx)   # redesign 2026-11-02:
    assert "`////` (diagonal lines; still defined: update the notes)" in table and "none (`HATCH`" not in table   # redesign 2026-11-02:
    with pytest.raises(MF.MissingConstant):   # redesign 2026-11-02:
        MF._renderer_constant(ctx, "ivsmile", "NO_SUCH_CONSTANT")   # redesign 2026-11-02:
    (render / "ivsmile.py").write_text("HATCH = 3\n")   # redesign 2026-11-02:
    with pytest.raises(ValueError, match="not a string"):   # redesign 2026-11-02: a HATCH that is not a string is an error, not an absent hatch
        MF.hatch_patterns(ctx)   # redesign 2026-11-02:


@pytest.mark.archive   # redesign 2026-11-02:
def test_figure_3_caption_rmse_holds_for_the_plotted_difference(nums, metas):   # redesign 2026-11-02:
    # the bottom row draws From density minus Market; the caption's RMSE is that of the NN against the market: they round to the same value   # redesign 2026-11-02:
    from paper_figures import data_io as dio   # redesign 2026-11-02:
    a, _ = dio.load_data("ivsmile")   # redesign 2026-11-02:
    dens, nn, mkt = (100.0 * np.asarray(a[k], float) for k in ("q_iv_dens", "q_iv_nn", "q_iv_mkt"))   # redesign 2026-11-02:
    ok = np.isfinite(dens - mkt)   # redesign 2026-11-02:
    rmse = float(np.sqrt(np.mean((dens - mkt)[ok] ** 2)))   # redesign 2026-11-02:
    assert int(ok.sum()) == metas["ivsmile"]["overall"]["n_defined"] == 214   # redesign 2026-11-02:
    assert round(rmse, 2) == float(nums["PFIvsRmseAll"]["plain"]) == 1.77   # redesign 2026-11-02:
    assert float(np.nanmax(np.abs((dens - mkt) - (nn - mkt)))) <= nums["PFIvsMaxDensNn"]["value"]   # redesign 2026-11-02: the 0.044 vol points of the units note


@pytest.mark.archive   # redesign 2026-11-02:
def test_figures_md_redesign_group_and_the_figure_notes(figures_md):   # redesign 2026-11-02:
    # the closure group "Redesign for the paper (design brief, 2026-11-02)": one row per change, four columns; the redesign note of each figure section   # redesign 2026-11-02:
    head = "### Redesign for the paper (design brief, 2026-11-02)"   # redesign 2026-11-02:
    assert figures_md.index("### Cold read 3 (final booklet, after the correction round)") < figures_md.index(head)   # redesign 2026-11-02:
    grp = figures_md.split(head)[1]   # redesign 2026-11-02:
    rows = [ln for ln in grp.splitlines() if re.match(r"\| rd-\d+ \|", ln)]   # redesign 2026-11-02:
    assert [int(re.match(r"\| rd-(\d+) \|", ln).group(1)) for ln in rows] == list(range(1, 14)) and all(ln.count("|") == 5 for ln in rows)   # redesign 2026-11-02:
    assert "| # | Figure | What changed | Where it is now |" in grp and "{{" not in grp and "[[" not in grp   # redesign 2026-11-02:
    assert all(ln.split("|")[i].strip() for ln in rows for i in (2, 3, 4))   # redesign 2026-11-02: the figure, what changed, where it is now
    assert "The figure-level legend words changed in all four figures" in grp and "no longer in the artwork and is described in the text" in grp   # redesign 2026-11-02:
    for word in ("'Market'", "'NN fit'", "'NN'", "'Finite difference'", "'From prices'", "'From volatility'", "'Simulation variation'", "'Difference'",   # redesign 2026-11-02:
                 "'From density'", "'Recovered'", "'Black-Scholes'"):   # redesign 2026-11-02:
        assert word in rows[0], word   # redesign 2026-11-02:
    text = " ".join(rows)   # redesign 2026-11-02:
    for element in ("shaded regions", "rounding bound", "residual strip", "shading", "per-run dots", "boxes", "reference-mean ticks", "crosses",   # redesign 2026-11-02:
                    "reconstructed-minus-NN", "hatching", "hatched region", "quote-bracket bars", "upper-bound arrow", "'digital identity'",   # redesign 2026-11-02:
                    "'quote first differences'"):   # redesign 2026-11-02:
        assert element in text, element   # redesign 2026-11-02: every element of the brief is recorded as removed
    assert all(any(w in ln.split("|")[4].lower() for w in ("caption", "note", "make_figures_md")) for ln in rows)   # redesign 2026-11-02: each row says where the text is now
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]   # redesign 2026-11-02: # noqa: E731
    notes = {"Figure 1": (sec("### Figure 1:", "### Figure 2:"), ("'Market'", "'NN fit'", "'NN'", "'Finite difference'")),   # redesign 2026-11-02:
             "Figure 2": (sec("### Figure 2:", "### Figure 3:"), ("'From prices'", "'From volatility'", "'Simulation variation'", "'Difference'")),   # redesign 2026-11-02:
             "Figure 3": (sec("### Figure 3:", "### Figure 4:"), ("'Market'", "'From density'", "'Difference'")),   # redesign 2026-11-02:
             "Figure 4": (sec("### Figure 4:", "### Figure 5:"), ("'Recovered'", "'Black-Scholes'"))}   # redesign 2026-11-02:
    for fig, (section, words) in notes.items():   # redesign 2026-11-02:
        bullet = next(ln for ln in section.splitlines() if ln.startswith("- Redesign for the paper (2026-11-02)."))   # redesign 2026-11-02:
        assert all(w in bullet for w in words) and "Removed from the artwork:" in bullet and "Where it is now:" in bullet, fig   # redesign 2026-11-02:
    market = next(ln for ln in figures_md.splitlines() if ln.startswith("| `market` |"))   # redesign 2026-11-02: the role meaning follows the new legends
    assert "market prices (Figure 1) and market implied volatilities (Figure 3)" in market and "reported prices" not in market   # redesign 2026-11-02:


# figure 6: ======= Figure 6 (key option_vs_dax): the caption, the generator, FIGURES.md and the numbers typed into its notes =======
@pytest.mark.archive   # figure 6:
def test_figure_6_caption_names_the_two_legend_entries_and_carries_the_disclosures(caps, nums, src):   # figure 6: the legend words and the disclosures of the caption
    from paper_figures import style as S   # figure 6: the shared legend vocabulary
    text = caps["option_vs_dax"]   # figure 6: the resolved caption
    v = lambda name: nums[name]["plain"]   # figure 6: the printed value of a macro  # noqa: E731
    legend = [S.LABELS["realised"], MF._renderer_constant(MF.Ctx(), "option_vs_dax", "LABEL_IMPLIED")]   # figure 6: the two legend words, as the renderer defines them
    assert legend == ["Realised DAX", "Option-implied density"]   # figure 6: the two legend entries of the brief
    assert text.count("Realised DAX:") == 1 == text.count("Option-implied density:") and text.index("Realised DAX:") < text.index("Option-implied density:")   # figure 6: the caption names both, in the order of the legend
    # figure 6: the medians differ by about 1,100 index points, so the comparison concerns the asymmetry, not the level
    assert f"the medians differ (realised {v('PFOptRealMedian')}, implied {v('PFOptImplMedian')} index points)" in text   # figure 6: both medians, as printed macros
    gap = nums["PFOptImplMedian"]["value"] - nums["PFOptRealMedian"]["value"]   # figure 6: the gap between the stored medians
    assert round(gap, -2) == 1100 and "1100" not in text and "1,100" not in text   # figure 6: about 1,100 index points; the caption does not type the gap
    assert text.startswith("A broad reality check of asymmetry, not of level.")   # figure 6: the purpose, first
    # figure 6: both are negatively asymmetric on the 5/50/95% quantile measure, the realised path more strongly
    assert nums["PFOptSkewReal"]["value"] < nums["PFOptSkewImpl"]["value"] < 0 and v("PFOptSkewReal").startswith("\u2212") and v("PFOptSkewImpl").startswith("\u2212")   # figure 6: both negative, the realised one more
    assert f"on the 5/50/95% quantile measure, realised {v('PFOptSkewReal')} and implied {v('PFOptSkewImpl')}, so the realised path is more strongly skewed" in text   # figure 6: stated with the macros
    # figure 6: the shares beyond the lowest quoted strike: the realised closes below it and the extrapolated mass of the density
    assert f"{v('PFOptBelowQuotesReal')}% lie below the lowest quoted strike ({v('PFOptQuotedLo')} discounted)" in text   # figure 6: the 17% share, with the discounted strike
    assert f"a region where the density is extrapolated and holds {v('PFOptMassBelowQuotes')}% of its mass" in text   # figure 6: the 4% share, extrapolated
    assert (v("PFOptBelowQuotesReal"), v("PFOptMassBelowQuotes")) == ("17", "4")   # figure 6: the values of the brief (the extract test recomputes them from the arrays)
    assert nums["PFOptBelowQuotesReal"]["displayed"] == round(nums["PFOptBelowQuotesReal"]["value"]) and nums["PFOptMassBelowQuotes"]["displayed"] == round(nums["PFOptMassBelowQuotes"]["value"])   # figure 6: nearest rounding, no bound
    # figure 6: the window: the 316 closes of Figure S1, 4.4 months past the 21 Jun 2002 expiry of the longest maturity
    assert f"histogram of the {v('PFOptN')} daily closes from {v('PFOptFirstDate')} to {v('PFOptLastDate')} (the window of Figure S1, which runs {v('PFRealisedExtMonthsPast')} months past the {v('PFRealisedMainExpiry')} expiry of the longest maturity)" in text   # figure 6: window, months and expiry
    assert (v("PFOptFirstDate"), v("PFOptLastDate"), v("PFOptN")) == (v("PFXRealisedStart"), v("PFXRealisedEnd"), v("PFRealisedN"))   # figure 6: the window is that of S1, so the months macro of S1 describes it
    assert (v("PFRealisedExtMonthsPast"), v("PFRealisedMainExpiry")) == ("4.4", "21 Jun 2002")   # figure 6: the values of the brief
    # figure 6: the discounting, the clipping, the maturity and the measures
    assert f"index points discounted to {v('PFQuoteDate')} at {v('PFOptRate')}%" in text and f"at \u03c4 = {v('PFOptTau')}, the longest maturity" in text and v("PFOptTau") == v("PFTauE")   # figure 6: discounted at 4.0%, the longest maturity
    assert f"clipped at zero and renormalised (clipped mass {v('PFOptClipMass')})" in text and v("PFOptClipMass") == "7.3\u00d710\u207b\u2074"   # figure 6: the clipped mass, 7.3 x 10^-4
    assert "risk-neutral measure" in text and "one future date" in text and f"pools {v('PFOptN')} dates of one serially dependent path under the physical measure" in text   # figure 6: not expected to match: one date under Q against 316 dates of one path
    # figure 6: a shape comparison, not a forecast and not a goodness-of-fit test
    assert text.endswith("A shape comparison only, not a forecast or a goodness-of-fit test.")   # figure 6: the closing disclosure
    # figure 6: every number is a macro and no bound word stands before one of the PFOpt macros (each is rounded to nearest)
    raw = C.read_captions()["PFcapOption"]   # figure 6: the source of the caption
    assert src.count("\\PFcapOption") == 1 == src.count("\\newcommand{\\PFcapOption}")   # figure 6: defined once and used by no other caption
    assert not re.search(r"(?:at most|up to|no more than|within|at least|down to|over)\s+\$?\\PFOpt", norm(raw))   # figure 6: no bounding phrase before a PFOpt macro
    assert all(nums[m]["kind"] == "text" for m in ("PFOptFirstDate", "PFOptLastDate", "PFnumOption")) and v("PFnumOption") == "6"   # figure 6: dates and number are text macros
    assert "Figure~\\ref{fig:realext}" in raw and 70 <= C.word_counts(text)[0] <= 225   # figure 6: the cross-reference to S1 and the token budget


@pytest.mark.archive   # figure 6:
def test_figure_6_is_taken_from_the_manifest_by_the_build_driver():   # figure 6: build_all derives its key lists from the manifest
    assert B.KEYS == KEYS and B.KEYS.index("option_vs_dax") == B.KEYS.index("realised") + 1   # figure 6: Figure 6 follows Figure 5 in the render, gray-proof and check lists
    assert B.STEMS["option_vs_dax"] == B.ALL_STEMS["option_vs_dax"] == "F6_option_vs_dax" and len(B.ALL_STEMS) == 9   # figure 6: nine figures with a PDF, a PNG and a gray proof (8 + S1)
    assert N.registry_keys()[N.registry_keys().index("realised") + 1] == "option_vs_dax"   # figure 6: its macros follow those of Figure 5 in paper_numbers


@pytest.mark.archive   # figure 6:
def test_figures_md_figure_6_section_roles_provenance_and_closure_group(figures_md, nums, metas):   # figure 6: the FIGURES.md text of Figure 6
    ctx = MF.Ctx()   # figure 6: the generator's context
    sec = lambda a, b: figures_md.split(a)[1].split(b)[0]   # figure 6: the text between two headings  # noqa: E731
    f6 = sec("### Figure 6:", "### Figure A1:")   # figure 6: the section of Figure 6
    assert figures_md.index("### Figure 5:") < figures_md.index("### Figure 6:") < figures_md.index("### Figure A1:")   # figure 6: after Figure 5, before the appendix
    assert f"> {C.captions_text(nums, markdown=True)['option_vs_dax']}" in f6   # figure 6: the final caption, numbers resolved
    # figure 6: the manifest row, the file block with its two test modules and the number of its macros
    row = next(ln for ln in figures_md.splitlines() if ln.startswith("| Figure 6 | `out/pdf/"))   # figure 6: the row of the manifest table
    assert "`out/gray/F6_option_vs_dax.png`" in row and "| main | 3.6 x 2.7 in (single column, wide) |" in row   # figure 6: the files and the size
    assert "`tests/test_option_vs_dax_extract.py`, `tests/test_option_vs_dax_render.py`" in f6   # figure 6: both test modules
    assert "15 macros of `out/paper_numbers.json` come from `data/option_vs_dax.json`)" in f6 and len([m for m in nums.values() if m["source"] == "option_vs_dax"]) == 15   # figure 6: fifteen macros, none through the PFX entries
    assert "| Figure 6 | `\\PFcapOption` |" in figures_md   # figure 6: the budget table lists it
    # figure 6: the numbers typed into the notes are the data's and the renderer's
    w = metas["option_vs_dax"]["window"]   # figure 6: the plot window stored with the data
    from paper_figures.render import option_vs_dax as R   # figure 6: the renderer's constants
    assert f"the x axis runs from {w['x_lo']:.0f} to {w['x_hi']:.0f} index points with {R.N_BINS} equal-width bins" in f6   # figure 6: 2000 to 8500, 25 bins
    assert "e<sup>\u2212ri/252</sup>" in f6 and "exp(-r i/252)" in metas["option_vs_dax"]["conventions"]   # figure 6: the trading-day index over 252, as the extract records it
    d = metas["option_vs_dax"]["derived"]   # figure 6: the derived numbers
    assert MF.CALCS["option_median_gap"](ctx) == f"{d['median_impl'] - d['median_real']:.0f}" == "1134" and "1134 index points apart" in f6   # figure 6: the gap between the medians
    assert nums["PFOptSkewImpl"]["plain"] == "\u22120.15" and "The implied value, \u22120.15, is the value of Figure 5 at \u03c4 = 0.871 (\u22120.148, clipped)" in f6   # figure 6: the implied skewness is that of Figure 5
    assert nums["PFOptSkewReal"]["plain"] == nums["PFRealisedExtQskewModel"]["plain"] == "\u22120.56" and "is the full-window value of Table 5 at the model's 4.0% (\u22120.56)" in f6   # figure 6: the realised skewness is that of Table 5
    assert "the realised value of Figure 5, \u22120.29, is that of the horizon-aligned window of 221 closes" in f6   # figure 6: and Figure 5's own value is the aligned window's
    # figure 6: section 4, the provenance note: the source file, its sha256 and the discounting convention
    s4 = sec("## 4. Provenance", "## 5. Role table")   # figure 6: section 4
    sha = hashlib.sha256(open(os.path.join(M.DATA_DIR, "realised.npz"), "rb").read()).hexdigest()   # figure 6: the hash of the input file, computed here
    assert "**Figure 6 (added 2026-11-02): input, hash and discounting.**" in s4 and f"sha256 `{sha}`" in s4 and MF.CALCS["option_source_sha256"](ctx) == sha   # figure 6: the recorded and the computed hash agree
    assert "path `Synthetic_Data_Tensorflow_Advanced/paper_figures/data/realised.npz`" in s4 and "y<sub>i</sub> = S<sub>i</sub>e<sup>\u2212ri/252</sup>" in s4 and "g(y) = f(K)e<sup>r\u03c4</sup> at y = Ke<sup>\u2212r\u03c4</sup>" in s4   # figure 6: path and convention
    # figure 6: section 5, the legend roles of the two entries and the two style notes
    nn = next(ln for ln in figures_md.splitlines() if ln.startswith("| `nn` |"))   # figure 6: the role row of the NN curve
    real = next(ln for ln in figures_md.splitlines() if ln.startswith("| `realised` |"))   # figure 6: the role row of the realised distribution
    assert "'Option-implied density'" in nn and nn.endswith("| 1, 2, 3, 4, 6, A1 |") and "'Realised DAX'" in real and real.endswith("| 5, 6 |")   # figure 6: legend words and the figures that use the roles
    assert "- **S5:** Figure 6 is 3.6 \u00d7 2.7 in (the manifest value, width class `single_wide`)" in figures_md and "- **S6:** Figure 6 draws the `realised` role as histogram bars" in figures_md   # figure 6: the two style notes
    # figure 6: section 8, the closure group: one row per decision, four columns
    grp = figures_md.split("### Figure 6 (added 2026-11-02)")[1]   # figure 6: the last group of section 8
    rows = [ln for ln in grp.splitlines() if re.match(r"\| f6-\d+ \|", ln)]   # figure 6: its rows
    assert [int(re.match(r"\| f6-(\d+) \|", ln).group(1)) for ln in rows] == list(range(1, 13)) and all(ln.count("|") == 5 for ln in rows)   # figure 6: twelve rows, four columns each
    assert "| # | Decision | Resolution | Where |" in grp and "{{" not in grp and "[[" not in grp and all(ln.split("|")[i].strip() for ln in rows for i in (2, 3, 4))   # figure 6: header, no placeholder, no empty cell
    assert figures_md.index("### Redesign for the paper (design brief, 2026-11-02)") < figures_md.index("### Figure 6 (added 2026-11-02)")   # figure 6: after the redesign group
    assert 'called it "Figure 5"' in grp and "so it is Figure 6 here" in grp   # figure 6: the brief's own label and the placement decided afterwards
    assert "Number and place" in rows[0] and "Discounting" in rows[2] and "Level" in rows[6] and "Extrapolation" in rows[7] and "Generator and tests" in rows[11]   # figure 6: the decisions, in order
    assert f"the caption has {C.word_counts(C.captions_text(nums)['option_vs_dax'])[0]} tokens / {C.word_counts(C.captions_text(nums)['option_vs_dax'])[1]} words (budget 70-225)" in rows[10]   # figure 6: the budget row quotes the caption's own count
    assert "Figure 6 (added 2026-11-02) rests on the same single serially dependent path" in figures_md.split("## 7. Limitations")[1].split("## 8.")[0]   # figure 6: the section 7 follow-up covers it
