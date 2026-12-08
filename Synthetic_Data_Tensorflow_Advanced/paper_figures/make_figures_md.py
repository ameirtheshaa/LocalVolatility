"""Generate ``FIGURES.md``, the single figure manifest, from ``FIGURES.template.md``.

The template is prose with three kinds of placeholder, all resolved from the build products so that no
number in FIGURES.md is typed by hand and the file cannot drift from the captions:

    {{PFxxx}}        the value of a number macro of out/paper_numbers.json, as plain Unicode text
    {{caption:Dax}}  the final caption of captions.tex (Dax Self Ivs Bsb Real Option Synth Ext RealExt), numbers resolved
    {{table:name}}   a generated table (manifest, dax, self, ivs, arb, bsb, bsbsens, bsbskew, bracket, real, tab5, synth,
                     roles, hatch, sources, noretrain, deviations, env, budget); tab5 is Table 5 (table5.tex)
    {{calc:name}}    a value read or computed from data/ that no macro carries (real_coincide: how closely the five
                     standardised NN densities of Figure 5 coincide; option_median_gap, option_source_sha256: the
                     distance between the two medians of Figure 6 and the recorded hash of its input file)
    {{files:Dax}}    the files behind one figure (data, code, tests, macros)

An unknown placeholder, an undefined macro or a leftover ``{{`` is an error -- except inside an optional
piece ``[[ ... ]]`` (one line), which is left out of the output while a macro in it is still undefined (reported
by main()); a list item that was entirely optional disappears.  Run:

    python -m paper_figures.make_figures_md          (from Synthetic_Data_Tensorflow_Advanced)

``build()`` returns the text without writing (tests/test_numbers_captions.py compares it with FIGURES.md).
"""
import ast
import json
import os
import re
import sys

if __package__:
    from . import captions_text as C
    from . import make_numbers as N
    from . import manifest as M
else:
    import captions_text as C
    import make_numbers as N
    import manifest as M

TEMPLATE_NAME = "FIGURES.template.md"
OUTPUT_NAME = "FIGURES.md"

# figure key -> (caption suffix, macro prefix of its registry)
SUFFIX = {"dax_rawfd": "Dax", "selfconsistency": "Self", "ivsmile": "Ivs", "bsbench": "Bsb",
          "realised": "Real", "option_vs_dax": "Option", "synth_benchmark": "Synth", "extraction_check": "Ext"}
SUFFIX_ALL = {**SUFFIX, "realised_extended": "RealExt"}        # + the supplementary Figure S1 (caption PFcapRealExt)
BY_SUFFIX = {v: k for k, v in SUFFIX_ALL.items()}
PREFIX = {"dax_rawfd": "PFDax", "selfconsistency": "PFSelf", "ivsmile": "PFIvs", "bsbench": "PFBsb",
          "realised": "PFRealised", "option_vs_dax": "PFOpt", "synth_benchmark": "PFSynth", "extraction_check": "PFExt"}

# figure key -> the test modules of its code, where they are not the single tests/test_<key>.py
# (Figure 6 has one test module for its extract and macros and one for its renderer)
TEST_FILES = {"option_vs_dax": ("test_option_vs_dax_extract.py", "test_option_vs_dax_render.py")}

# manifest width class -> the words of the figure table
COLUMN_WORDS = {"double": "double column", "single": "single column", "single_wide": "single column, wide"}

PURPOSE = {
    "dax_rawfd": "Shows that second differences of the DAX call quotes are unresolved spikes while the NN density "
                 "is smooth and non-negative inside the quoted strikes.",
    "selfconsistency": "Checks that the NN density (read from the learned price surface) agrees with the terminal "
                       "law of the learned local-volatility model.",
    "ivsmile": "Shows that the implied volatilities of calls reconstructed from the NN density follow the market "
               "smile, and where they depart from it (the reconstruction reproduces the NN surface to float32 noise, "
               "stated in the caption).",
    "bsbench": "Interprets the smile: the NN density and the downside probability against a lognormal "
               "Black-Scholes benchmark (the model-free quote brackets are stated in the caption, not drawn).",
    "realised": "Qualitative comparison of the realised DAX distribution with the five implied densities "
                "(sign of the asymmetry only).",
    "option_vs_dax": "Broad reality check, in discounted index points: the option-implied density at the longest "
                     "maturity against the DAX closes observed afterwards (the asymmetry, not the level; a shape "
                     "comparison only).",
    "synth_benchmark": "Controlled test with a known density: NN density against raw second differences under "
                       "quote noise.",
    "extraction_check": "Implementation check of the derivative extraction: automatic differentiation against finite "
                        "differences as a function of the step.",
    "realised_extended": "Sensitivity of Figure 5 to the realised window: the committed full 316-close window, discounted "
                         "at 4.5%, against the same implied densities (supplementary, not the main comparison).",
}

ROLE_MEANING = {
    "nn": "NN route (automatic differentiation): NN density, NN price surface, curves derived from the network "
          "(legend words 'NN fit', 'NN', 'From prices', 'From density', 'Recovered', 'Option-implied density')",
    "nn_halo": "light underlay when the NN curve overlays the exact density",
    "raw_fd": "raw second differences of the quotes (markers; Figure 1 legend word 'Finite difference')",
    "raw_fd_faded": "the same, faded: within rounding bound of zero (drawn lighter, no legend entry)",
    # redesign 2026-11-02: the legend words of Figures 1 and 3 are 'Market'; the prices of Figure 1 are market prices
    "market": "market prices (Figure 1) and market implied volatilities (Figure 3); legend word 'Market'",
    "truth": "exact density / exact reference",
    "lv_sim": "simulated local-volatility model (Figure 2, legend word 'From volatility'); deviation S2",
    "band": "grey bands: Figure 2, legend word 'Simulation variation' (panel (a): +-2 s.d. of a single run; panel (b): "
            "median to 95th percentile of the simulation reference distance) or range over maturities (Figure A2)",
    "bs": "Black-Scholes benchmark",
    "realised": "realised DAX distribution (legend word 'Realised DAX' in Figures 5 and 6: the black line of Figure 5, "
                "the black histogram bars of Figure 6)",
    "zero": "zero line (Figures 1(b), 3 and A1); also the thin line at 0.8 F_T in Figure 4(a)",
    "shade": "light shading outside the quoted / trained strike range (not drawn in the final set since the redesign of "
             "2026-11-02: the dotted lines mark that region)",
    "excluded": "excluded maturity (open marker, no legend entry)",
    "ref_slope": "reference slopes proportional to h^2 and h^-2",
    "metric": "non-density error metric: the 'Difference' lines of Figures 2(b) and 3, Figure A2",
    "gauss_ref": "N(0,1) reference in standardised coordinates; deviation S1",
}


# ---------------------------------------------------------------------------------- context ----
class Ctx:
    """Everything a placeholder may refer to, built once per generation."""

    def __init__(self, pf=None):
        self.pf = os.path.abspath(pf or M.PF)
        macros = N.make(pf_dir=self.pf, data_dir=os.path.join(self.pf, "data"))
        self.nums = {m["macro"]: m for m in macros}
        cap_path = os.path.join(self.pf, "captions.tex")
        self.caps = C.captions_text(self.nums, path=cap_path, markdown=True)
        self.caps_plain = C.captions_text(self.nums, path=cap_path)
        self.meta = {}
        for key in SUFFIX:
            with open(os.path.join(self.pf, "data", key + ".json"), "r", encoding="utf-8") as fh:
                self.meta[key] = json.load(fh)
        prov_dir = os.path.join(self.pf, "provenance")
        self.provenance = _load(os.path.join(prov_dir, "PROVENANCE.json"))
        self.addendum = _load(os.path.join(prov_dir, "PROVENANCE_ADDENDUM.json"))
        self.baseline = _load(os.path.join(prov_dir, "model_integrity_baseline.json"))
        self.fig1_hpc = _load(os.path.join(prov_dir, "model_integrity_fig1_hpc.json"))
        self.build_env = _load(os.path.join(prov_dir, "build_env.json"))

    def v(self, name):
        if name not in self.nums:
            raise KeyError(f"undefined number macro {name!r}")
        return self.nums[name]["plain"]


def _load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _md_table(header, rows, align=None):
    align = align or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ----------------------------------------------------------------------------------- tables ----
def table_manifest(ctx):
    rows = []
    for f in M.FIGURES:
        stem = f["out_stem"]
        w, h = M.size(f["key"])
        col = COLUMN_WORDS[f["width"]]
        rows.append([f"Figure {f['number']}",
                     f"`out/pdf/{stem}.pdf`<br>`out/png/{stem}.png`<br>`out/gray/{stem}.png`",
                     f["placement"], f"{w:.1f} x {h:.1f} in ({col})", PURPOSE[f["key"]]])
    for f in M.SUPPLEMENTARY:
        stem = f["out_stem"]
        w, h = M.size(f["key"])
        col = COLUMN_WORDS[f["width"]]
        rows.append([f"Figure {f['number']}", f"`out/pdf/{stem}.pdf`<br>`out/png/{stem}.png`", f["placement"],
                     f"{w:.1f} x {h:.1f} in ({col})", PURPOSE[f["key"]]])
    return _md_table(["No.", "Files (PDF / PNG / grayscale proof)", "Placement", "Size", "Purpose"], rows)


def table_dax(ctx):
    """Per maturity: quotes, strike range, interior strikes, raw second differences within the rounding bound,
    negative ones (none beyond the bound), largest spike over the NN peak, RMS price misfit (all from data/)."""
    d = ctx.meta["dax_rawfd"]
    rows = []
    for t, p in zip(M.TAUS, d["per_tau"]):
        plotted = " (plotted)" if abs(t - d["tau_rep"]) < 1e-9 else ""
        rows.append([f"{t:.3f}{plotted}", p["n_quotes"], f"{p['quoted_width']:.0f}", p["n_interior"],
                     p["round"]["n_within"], f"{p['n_neg_raw']} ({p['round']['n_neg_beyond']} beyond the bound)",
                     f"{p['spike_ratio']:.1f}", f"{p['nn_price_rmse']:.1f}"])
    pooled = d["pooled"]
    rows.append(["all", d["n_calls"], "-", pooled["n_interior"], pooled["round"]["n_within"],
                 f"{pooled['n_neg_raw']} ({pooled['round']['n_neg_beyond']} beyond the bound)", "-", "-"])
    return _md_table(["tau", "quotes", "width of the quoted strike range", "interior strikes",
                      "raw second differences within the rounding bound (eps = 0.0005)",
                      "negative raw second differences",
                      "largest spike / NN peak", "RMS price misfit of the NN (index points)"], rows)


def table_self(ctx):
    v = ctx.v
    rows = []
    for w, L, t in zip(("One", "Two", "Three", "Four", "Five"), "ABCDE", M.TAUS):
        rows.append([f"{t:.3f}", v(f"PFSelfKsMean{w}"), v(f"PFSelfRefMean{L}"), v(f"PFSelfWelch{L}"),
                     v(f"PFSelfKsSd{w}"), v(f"PFSelfKsPooled{w}"),
                     f"{v(f'PFSelfRefMedian{w}')} to {v(f'PFSelfRefQNinetyFive{w}')}",
                     f"{v(f'PFSelfAboveRef{w}')} of {v('PFSelfRuns')}",
                     f"{v(f'PFSelfAboveMax{L}')} of {v('PFSelfRuns')}"])
    return _md_table(["tau", "KS, mean of runs", "reference mean", "Welch t (run mean against reference mean)",
                      "s.d. over runs", "KS, pooled paths", "sampling reference, median to 95th pct.",
                      "runs above the 95th pct.", "runs above the reference maximum"], rows)


def table_ivs(ctx):
    rows = []
    for L, t in zip("ABCDE", M.TAUS):
        v = ctx.v
        rows.append([f"{t:.3f}", v(f"PFIvsRmse{L}"), f"{v(f'PFIvsUpMean{L}')} (n = {v(f'PFIvsUpN{L}')})",
                     f"{v(f'PFIvsDownMean{L}')} (n = {v(f'PFIvsDownN{L}')})"])
    rows.append(["all", v("PFIvsRmseAll"), f"{v('PFIvsUpMeanAll')} (n = {v('PFIvsUpNAll')})",
                 f"{v('PFIvsDownMeanAll')} (n = {v('PFIvsDownNAll')})"])
    return _md_table(["tau", "RMSE, NN minus market (vol pts)", "mean error, upside wing x > 0.15 (vol pts)",
                      "mean error, downside wing x < -0.15 (vol pts)"], rows)


def _cumtrapz(y, x):
    """Cumulative trapezoid integral of y over x, starting at 0 (numpy only, deterministic)."""
    import numpy as np                                        # noqa: PLC0415
    return np.concatenate(([0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))))


def table_arb(ctx):
    """Numerical check of the static no-arbitrage argument at tau = 0.123.

    The call price satisfies C(K) - (S0 - K e^{-r tau}) = e^{-r tau} int_0^K Q(S <= k) dk.  Q is the price-implied
    distribution function: the mass q0 the network puts below K = 100 (1 minus the mass of the raw density on the
    grid K = 100..15000) plus the raw density integrated from K = 100.  The table compares e^{-r tau} int_100^K Q dk
    with the observed gap of each of the three undefined prices; the difference is the part in [0, 100]."""
    import numpy as np                                        # noqa: PLC0415
    realised = np.load(os.path.join(ctx.pf, "data", "realised.npz"))
    ivs = np.load(os.path.join(ctx.pf, "data", "ivsmile.npz"))
    k, f = realised["K"], realised["raw_f"][0]
    tau = float(realised["taus"][0])
    mass = _cumtrapz(f, k)
    q0 = 1.0 - mass[-1]
    big_f = q0 + mass                                         # price-implied distribution function on the grid
    integral = _cumtrapz(big_f, k)
    disc = float(np.exp(-M.R * tau))
    sel = (ivs["q_tau"] == tau) & ivs["q_undefined"]
    fmt = lambda x: f"{x:.3f}".replace("-", "\u2212")        # noqa: E731
    rows = []
    for kq, c_nn in zip(ivs["q_K"][sel], ivs["q_C_nn"][sel]):
        i = int(np.argmin(np.abs(k - kq)))
        check = disc * integral[i]
        gap = float(c_nn) - (M.S0 - float(kq) * disc)
        rows.append([f"{kq:.0f}", fmt(check), fmt(gap), fmt(gap - check)])
    return _md_table(["K (tau = 0.123)", "e^{-r tau} int from K = 100 of the price-implied distribution function",
                      "observed gap C_NN(K) - (S0 - K e^{-r tau})", "difference: the [0, 100] part"], rows)


def table_bsb(ctx):
    v = ctx.v
    rows = []
    for L, t in zip("ABCDE", M.TAUS):
        if L == "A":
            ratio, verdict = "not quoted", "excluded (fit criterion)"
        else:
            ratio, verdict = v(f"PFBsbRatio{L}"), "accepted"
        rows.append([f"{t:.3f}", v(f"PFBsbQrec{L}"), v(f"PFBsbQbs{L}"), ratio, v(f"PFBsbIvErr{L}"),
                     v(f"PFXBsbQskewRec{L}"), v(f"PFXBsbQskewBs{L}"), verdict])
    return _md_table(["tau", "NN Q (%)", "Black-Scholes Q (%)", "ratio", "IV error at nearest quote (vol pts)",
                      "quantile skewness, NN density (unclipped)", "quantile skewness, Black-Scholes", "status"], rows)


def table_bsbsens(ctx):
    """Sensitivity of the Black-Scholes benchmark to its volatility: the excess of the NN over the
    Black-Scholes downside probability in vol-point equivalents, at every accepted maturity."""
    v = ctx.v
    rows = []
    for L, t in zip("ABCDE", M.TAUS):
        if L == "A":
            equiv, slope, status = "-", "-", "excluded (fit criterion)"
        elif L == "B":                    # 0.8 F_T lies below the lowest quoted strike: the excess rests on extrapolation
            equiv, slope, status = v("PFBsbExcessVolB"), v("PFBsbDQdSigmaB"), "accepted, extrapolation (threshold below the lowest quote)"
        else:
            equiv, slope, status = v(f"PFBsbExcessVol{L}"), v(f"PFBsbDQdSigma{L}"), "accepted"
        rows.append([f"{t:.3f}", v(f"PFBsbSigma{L}"), v(f"PFBsbSigmaNn{L}"), v(f"PFBsbQrec{L}"), v(f"PFBsbQbs{L}"),
                     v(f"PFBsbDiffPp{L}"), slope, equiv, status])
    return _md_table(["tau", "market ATM-forward vol (%)", "network ATM-forward vol (%)", "NN Q (%)",
                      "Black-Scholes Q at the market vol (%)", "excess (percentage points)",
                      "dQ_BS/dsigma (points per vol point)", "excess as a change of the ATM vol (vol points)",
                      "status"], rows)


def table_bsbskew(ctx):
    """Quote-based 5/50/95% quantile skewness (first differences of the quotes) against the network's."""
    v = ctx.v
    rows = [
        [f"{M.TAUS[0]:.3f}", f"{v('PFBsbQskewQuoteA')}", f"[{v('PFBsbQskewQuoteRangeLoA')}, {v('PFBsbQskewQuoteRangeHiA')}]",
         v("PFBsbQskewRecA"), "defined; the interval includes 0"],
        [f"{M.TAUS[1]:.3f}", "not defined", f"upper bounds {v('PFBsbQskewQuoteUbB')} (5% quantile clamped at the lowest "
         f"midpoint) and {v('PFBsbQskewQuoteHiUbB')} (over the resolution intervals of the 50% and 95% quantiles)",
         v("PFBsbQskewRecB"),
         f"5% level not bracketed: the distribution function is already {v('PFBsbQquoteLowB')}% at K = "
         f"{v('PFBsbKlowMidB')}, the lowest midpoint above the 5% quantile"],
        [f"{M.TAUS[2]:.3f}", f"{v('PFBsbQskewQuoteC')}", f"[{v('PFBsbQskewQuoteRangeLoC')}, {v('PFBsbQskewQuoteRangeHiC')}]",
         v("PFBsbQskewRecC"), "defined"],
        [f"{M.TAUS[3]:.3f}", f"{v('PFBsbQskewQuoteD')}", f"[{v('PFBsbQskewQuoteRangeLoD')}, {v('PFBsbQskewQuoteRangeHiD')}]",
         v("PFBsbQskewRecD"), "defined"],
        [f"{M.TAUS[4]:.3f}", "not defined", f"upper bounds {v('PFBsbQskewQuoteUbE')} (5% quantile clamped at the lowest "
         f"midpoint) and {v('PFBsbQskewQuoteHiUbE')} (over the resolution intervals of the 50% and 95% quantiles)",
         v("PFBsbQskewRecE"), f"5% level not bracketed: the distribution function is already {v('PFBsbQuoteLowPctE')}% at the "
         "lowest midpoint"],
    ]
    return _md_table(["tau", "quote-based skewness", "resolution interval", "NN density (unclipped)", "note"],
                     rows)


def table_bracket(ctx):
    """Model-free brackets of Q(S_T < 0.8 F_T) from first differences of the quotes (data/bsbench.json,
    per_tau[i].quote_bracket), against the NN and Black-Scholes values; percent, 2 d.p. (nearest rounding)."""
    minus = lambda x: f"{x:.2f}".replace("-", "\u2212")                 # noqa: E731
    rows = []
    for t, p in zip(M.TAUS, ctx.meta["bsbench"]["per_tau"]):
        q = p["quote_bracket"]
        accepted = p["acc"]["ok"] if "ok" in p["acc"] else None
        if q["kind"] == "upper_bound":
            mids = f"below {q['m_b']:.0f}"
            bracket = f"at most {q['Q_ub_pct']:.2f} (upper bound only: 0.8 F_T lies below the first midpoint)"
            margin = "-"
            outside = f"inside ({-q['nn_minus_ub_pp']:.2f} below the bound)"
            status = "accepted, extrapolation (threshold below the lowest quote)"
        else:
            mids = f"{q['m_a']:.0f} and {q['m_b']:.0f}"
            bracket = f"{q['Q_lo_pct']:.2f} to {q['Q_hi_pct']:.2f}"
            if q["degenerate"]:
                bracket += " (degenerate: the two neighbouring first differences coincide, collinear prices)"
            margin = minus(q["Q_lo_pct"] - q["bs_pct"])
            if q["nn_inside"]:
                outside = "inside"
            elif q["nn_minus_lo_pp"] < 0:
                outside = f"{q['nn_outside_pp']:.2f} below the lower end"
            else:
                outside = f"{q['nn_outside_pp']:.2f} above the upper end"
            status = "excluded (fit criterion)" if abs(t - M.TAUS[0]) < 1e-9 else "accepted"
        rows.append([f"{t:.3f}", mids, bracket, f"{q['nn_pct']:.2f}", f"{q['bs_pct']:.2f}", margin, outside, status])
    return _md_table(["tau", "adjacent strike midpoints around 0.8 F_T", "quote bracket of Q (%): lower to upper end",
                      "NN Q (%)", "Black-Scholes Q (%)", "lower end minus Black-Scholes (percentage points)",
                      "NN outside the bracket (percentage points)", "status"], rows)


_HATCH_NAMES = {"/": "diagonal lines", "\\": "back-diagonal lines", "x": "crossed lines", "-": "horizontal lines",
                "|": "vertical lines", "+": "grid", "o": "circles", ".": "dots", "*": "stars"}


def _const_eval(node):
    """Value of a constant expression (a literal, or literals joined by * or +), without executing anything."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add)):
        left, right = _const_eval(node.left), _const_eval(node.right)
        return left * right if isinstance(node.op, ast.Mult) else left + right
    raise ValueError("not a constant expression")


class MissingConstant(ValueError):
    """A renderer defines no top-level constant of that name (a ValueError, as before)."""


def _renderer_constant(ctx, key, name):
    """The string constant `name = ...` at the top level of render/<key>.py, read from the syntax tree (the module
    is not imported or run; `"\\\\" * 4` and `"////"` both work)."""
    with open(os.path.join(ctx.pf, "render", key + ".py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = _const_eval(node.value)
            if not isinstance(value, str):
                raise ValueError(f"render/{key}.py: {name} is not a string")
            return value
    raise MissingConstant(f"render/{key}.py defines no top-level constant {name}")


# redesign 2026-11-02: the two hatches of the earlier set (Figure 3: the strikes without an implied volatility; Figure 4 panel (a):
# the upside-shortfall wing) were removed from the artwork, and with them the constants HATCH (render/bsbench.py) and LABEL_UNDEFINED
# (render/ivsmile.py).  The readers below report a hatch only where a renderer still defines one.
HATCH_FIGURES = ("ivsmile", "bsbench")


def hatch_patterns(ctx):
    """{figure key: hatch code} of the renderers that define a top-level HATCH.  Empty for the final set (no figure is hatched);
    a hatch that comes back is reported here, and table_hatch then says so."""
    found = {}
    for key in HATCH_FIGURES:
        try:
            found[key] = _renderer_constant(ctx, key, "HATCH")
        except MissingConstant:
            continue
    return found


def table_hatch(ctx):
    """The two hatches of the earlier set: whether a renderer still defines one (read from the renderers) and where the meaning
    of each is now (the caption or the notes; the hatching itself is not in the artwork any more)."""
    v = ctx.v
    hp = hatch_patterns(ctx)
    now = lambda key: (f"`{hp[key]}` ({_HATCH_NAMES.get(hp[key][:1], 'pattern')}; still defined: update the notes)"   # noqa: E731
                       if key in hp else f"none (`HATCH` is not defined in `render/{key}.py`)")
    rows = [
        [f"Figure {v('PFnumIvs')}, panels at tau = {v('PFTauA')}", now("ivsmile"),
         f"the {v('PFIvsNUndefinedAll')} quotes (K = {v('PFXIvsUndefKLo')}-{v('PFXIvsUndefKHi')}) whose reconstructed price lies "
         "below discounted intrinsic value, so that no implied volatility is defined: the market dot stays, the line of the "
         "reconstructed volatilities and the point of the Difference are absent there; the caption says so (\"three reconstructed "
         "prices ... have no defined implied volatility\")"],
        [f"Figure {v('PFnumBsb')}, panel (a)", now("bsbench"),
         f"the quoted strikes from x \u2248 {v('PFBsbXdotC')} (K = {v('PFIvsShortKC')}) on, where the network prices calls "
         f"{v('PFIvsShortRelMinC')}-{v('PFIvsShortRelMaxC')}% below the market; the caption says "
         f"that the right tail is not interpreted (upside shortfall, Figure {v('PFnumIvs')})"],
    ]
    return _md_table(["where (earlier set)", "hatch in render/*.py now", "what it marked, and where that is now"], rows)


def table_real(ctx):
    """Per maturity: the 5/50/95% quantile skewness and the moment skewness of the plotted (CLIPPED, renormalised)
    implied density on three integration domains, and of the raw (unclipped) density on the full support."""
    v = ctx.v
    words = ("One", "Two", "Three", "Four", "Five")
    rows = []
    for w, L, t in zip(words, "ABCDE", M.TAUS):
        rows.append([f"{t:.3f}", f"{v(f'PFXRealisedKLo{w}')}-{v(f'PFXRealisedKHi{w}')}", v(f"PFRealisedQskewImplied{w}"),
                     v(f"PFRealisedMomentSkewImplied{w}"), v(f"PFRealisedTruncTrained{w}"),
                     v(f"PFRealisedTruncQuoted{w}"), v(f"PFRealisedMomRaw{L}"),
                     v(f"PFRealisedQuantileLowMinusLowestQuote{w}")])
    rows.append(["realised, full window (Figure S1)", "-", v("PFRealisedQskewTab"), v("PFRealisedMomentSkewTab"), "-", "-", "-", "-"])
    return _md_table(
        ["tau", "quoted strikes K", "5/50/95% quantile skewness (plotted density, clipped)",
         f"moment skewness, clipped, full support K = {v('PFXRealisedKGridLo')}-{v('PFXRealisedKGridHi')}",
         f"moment skewness, clipped, truncated to the trained box {v('PFKTrainLo')} <= K <= {v('PFKTrainHi')}",
         "moment skewness, clipped, truncated to its own quoted range",
         "moment skewness, raw (unclipped), full support",
         "5% quantile minus lowest quoted strike (points)"], rows)


def table_tab5(ctx):
    """Table 5, the supporting table of Figures 5 and S1 (``table5.tex``): the same cells as the booklet and the deck, resolved by
    captions_text.table_rows.  A row that holds only a title opens a block; each block is one Markdown table under its title.  The
    header of a block is its first row when every column is filled in it (the maturities of the implied curves), else a generic one."""
    path = os.path.join(ctx.pf, "table5.tex")
    rows = C.table_rows(ctx.nums, path=path, markdown=True)
    blocks = []
    for r in rows:
        if r[0] and not any(r[1:]):
            blocks.append((r[0], []))
        elif blocks:
            blocks[-1][1].append(r)
        else:
            raise ValueError("Table 5 must start with a title row")
    out = [f"**Table {C.TABLE_LABELS['tab:real']}.** {C.table_caption(ctx.nums, path=path, markdown=True)}"]
    for title, body in blocks:
        n = 1 + max(max(i for i, c in enumerate(r) if c) for r in body)
        if n > 2 and all(body[0][:n]):
            header, body = body[0][:n], body[1:]
        else:
            header = ["statistic", "value", "second value"][:n]
        out.append(f"**{title}**\n\n" + _md_table(header, [r[:n] for r in body]))
    return "\n\n".join(out)


def table_synth(ctx):
    v = ctx.v
    rows = []
    for lv in ("Zero", "Low", "Mid", "High"):
        rows.append([v(f"PFSynthNoise{lv}"),
                     f"{v(f'PFSynthFDMed{lv}')} ({v(f'PFSynthFDMin{lv}')}-{v(f'PFSynthFDMax{lv}')})",
                     f"{v(f'PFXSynthNNMed{lv}')} ({v(f'PFSynthNNMin{lv}')}-{v(f'PFSynthNNMax{lv}')})",
                     f"{v(f'PFSynthFDNeg{lv}')} of {v('PFSynthFDNegTotal')}"])
    return _md_table(["noise (vol pts)", "raw second difference: median % (min-max)", "NN density: median % (min-max)",
                      "raw second-difference values below zero"], rows)


def _role_text(S, name, spec):
    parts = []
    col = spec.get("color", spec.get("facecolor"))
    if col is not None:
        parts.append("black" if col == "k" else f"`{col}`")
    if "marker" in spec:
        parts.append({"D": "diamond markers", "o": "circle markers"}.get(spec["marker"], f"marker {spec['marker']}"))
        if spec.get("mfc") == "white":
            parts[-1] = "open circle markers"
    ls = spec.get("ls")
    if ls is not None and ls != "none":
        if ls == "-":
            parts.append("solid")
        elif ls == S.DASHED:
            parts.append("dashed")
        elif ls == S.DOTTED:
            parts.append("dotted")
        elif isinstance(ls, tuple) and len(ls[1]) == 4:
            parts.append("dash-dot")
        elif isinstance(ls, tuple):
            parts.append("short dashes")
    if "lw" in spec:
        parts.append(f"{spec['lw']} pt")
    if "alpha" in spec:
        parts.append(f"alpha {spec['alpha']}")
    if "facecolor" in spec and "color" not in spec:
        parts.append("filled span")
    return ", ".join(parts)


def table_roles(ctx):
    sys.path.insert(0, os.path.dirname(ctx.pf))
    from paper_figures import style as S                    # noqa: PLC0415 (matplotlib only here)
    used = {}
    for f in M.FIGURES:
        text = open(os.path.join(ctx.pf, "render", f["key"] + ".py"), encoding="utf-8").read()
        for r in set(re.findall(r'ROLE\["(\w+)"\]', text)):
            used.setdefault(r, []).append(f["number"])
        if "shade_outside(" in text:                         # the helper applies ROLE["shade"]
            used.setdefault("shade", []).append(f["number"])
    rows = []
    for name, spec in S.ROLE.items():
        figs = ", ".join(sorted(used.get(name, []), key=lambda n: (n.startswith("A"), n))) or "(not used in the final set)"
        rows.append([f"`{name}`", ROLE_MEANING.get(name, ""), _role_text(S, name, spec), figs])
    return _md_table(["role", "meaning", "appearance (style.py)", "used in Figure(s)"], rows)


def table_sources(ctx):
    rec = ctx.provenance
    rows = []
    for name, s in rec["sources"].items():
        nbytes = sum(int(f.get("size") or 0) for f in s["files"])
        npaths = len([ln for ln in s["status_short"].splitlines() if ln.strip()])
        staged = ("nothing staged" if s.get("staged_patch_sha256", "").startswith("e3b0c442")
                  else "staged changes saved as a patch")
        purpose = re.sub("price" + r".curvature density", "NN density", s["purpose"])   # one name for the density (R3); the record itself is untouched
        rows.append([f"`{name}`", purpose, f"`{s['branch']}` @ `{s['head'][:7]}`",
                     f"{len(s['files'])} files, {nbytes:,} bytes",
                     f"{npaths} uncommitted path(s); {staged}; unstaged changes saved as a patch"])
    rows.append(["pinned caches (this branch)", "pub3/fig1_data.npz, fig2_data.npz, fig3_data.npz",
                 f"branch `{rec['target_branch']}` @ `{rec['target_head_before_snapshot'][:7]}` (head before the "
                 "snapshot import; includes the realised-skew merge)", f"{len(rec['w0_caches'])} files, sha256 pinned",
                 "pinned by sha256; re-hashed by prov.check_w0_caches()"])
    return _md_table(["source", "used for", "worktree branch @ head", "copied unmodified", "uncommitted state"], rows)


def table_deviations(ctx):
    text = {
        "D1": "A shared helper, d2surface.py, is not hash-identical: the copies in the two snapshots are identical to "
              "each other and differ from this branch's copy only in a comment reworded by main commit 54d7de9 "
              "(\"Make np.trapz calls numpy-2 safe\"); the syntax trees are identical.  forward_test.py and "
              "pubstyle.py are hash-identical.",
        "D2": "While the first snapshot was taken, a read-only `git status` (without --no-optional-locks) let git "
              "refresh that worktree's index stat cache.  Verified afterwards: index equal to HEAD, nothing staged, "
              "status unchanged, working tree untouched; the other worktree's index was not rewritten; "
              "snapshot_sources.py now passes --no-optional-locks.",
        "D3": "The synthetic A1 models in the main checkout were Dropbox online-only placeholders (56 empty files), so "
              "the first integrity baseline recorded empty-file hashes.  The original HPC training outputs were "
              "copied to a session-local cache outside Dropbox, verified file by file against sha256sum run on the "
              "HPC, and recorded as `model_integrity_fig1_hpc.json` before any inference; the A1 extractor checks "
              "it before and after inference.  The cached figure data (generated 2026-09-25, when those files were "
              "real copies) is linked to the HPC-verified weights by the s0.001 reproduction guard, which is "
              "bit-identical.",
    }
    rec = {d["id"]: d for d in ctx.addendum["deviations"]}
    missing = sorted(set(text) ^ set(rec))
    if missing:
        raise ValueError(f"PROVENANCE_ADDENDUM.json deviations {sorted(rec)} do not match the template text {sorted(text)}")
    rows = [[k, rec[k]["topic"], text[k]] for k in sorted(text)]
    return _md_table(["id", "topic (PROVENANCE_ADDENDUM.json)", "in plain words"], rows)


def table_noretrain(ctx):
    sys.path.insert(0, os.path.dirname(ctx.pf))
    from paper_figures import prov                           # noqa: PLC0415
    hits = prov.static_no_training_guard(ctx.pf)
    n_files = sum(1 for _ in prov._py_files(ctx.pf, ("provenance/snapshots", "tests")))   # noqa: SLF001
    nb = {r["rel"]: r["sha256"] for r in ctx.baseline["dirs"]["nbexpk7"]["files"]}
    if ctx.meta["selfconsistency"]["provenance"]["model_sha256"] != nb:
        raise ValueError("selfconsistency.json records different nbexpk7 hashes than model_integrity_baseline.json")
    dax = ctx.meta["dax_rawfd"]["inference"]
    syn = ctx.meta["synth_benchmark"]["inference"]
    guard = syn["guard"]
    rows = [
        ["nbexpk7 weights and metadata (evaluated for F1; the F2 simulation records the same three hashes)",
         "sha256 recorded before any evaluation (`model_integrity_baseline.json`) and re-checked after the F1 "
         "inference (`data/dax_rawfd.json`, status "
         f"`{dax['model_integrity_before']['nbexpk7']['status']}` before and "
         f"`{dax['model_integrity_after']['nbexpk7']['status']}` after): "
         f"`NN_phi_final.keras` `{nb['NN_phi_final.keras'][:16]}...`, `NN_eta_final.keras` `{nb['NN_eta_final.keras'][:16]}...`, "
         f"`metadata.json` `{nb['metadata.json'][:16]}...`",
         "unchanged"],
        ["synthetic A1 model tree (56 files, restored HPC copy)",
         f"tree sha256 `{syn['baseline_tree_sha256'][:16]}...` equals the baseline `model_integrity_fig1_hpc.json` "
         f"before (`{syn['before']['status']}`, {syn['before']['n_files']} files) and after (`{syn['after']['status']}`, "
         f"{syn['after']['n_files']} files) the inference",
         "unchanged" if syn["unchanged"] else "CHANGED"],
        ["static no-training guard",
         f"`prov.static_no_training_guard()` scans {n_files} source files of the package (snapshots and tests "
         "excluded) for Keras entry points that fit, compile, optimise, apply gradients, or save a model or its weights",
         "no hit" if not hits else f"HITS: {hits}"],
        ["inference-only evaluations",
         f"F1: 1 (price curve of nbexpk7 at tau = {ctx.v('PFDaxTau')}, {dax['n_points']} strikes, reproducing the cached "
         f"quote prices).  A1: {syn['n_evaluations']} (`s0.000_seed1` panel (a), `s0.003_seed1` panel (b), `s0.001_seed1` "
         f"reproduction guard against the cache: bit-identical, max |difference| {guard['max_abs_diff']:g}).  "
         "A1's three evaluations were run twice (the initial extraction, and a re-extraction after the baseline "
         "file's path field was blanked), both times bit-identical to the cache.  Total: 4 distinct evaluations.",
         "inference only"],
    ]
    return _md_table(["check", "evidence", "result"], rows)


def table_env(ctx):
    e = ctx.build_env
    fonts = ", ".join(f"{k} `{v[:10]}...`" for k, v in sorted(e["fonts"].items()))
    rows = [["python", e["python"]], ["platform", e["platform"]], ["numpy / scipy / matplotlib",
            f"{e['numpy']} / {e['scipy']} / {e['matplotlib']}"], ["tensorflow (extraction only)", e["tensorflow"]],
            ["pdflatex", e["pdflatex"]], ["matplotlib fonts (sha256 prefix)", fonts]]
    return _md_table(["item (provenance/build_env.json)", "pinned value"], rows)


def table_budget(ctx):
    rows = []
    for key, suf in SUFFIX_ALL.items():
        a, b = C.word_counts(ctx.caps_plain[key])
        rows.append([f"Figure {M.figure(key)['number']}", f"`\\PFcap{suf}`", a, b])
    return _md_table(["figure", "caption macro", "whitespace tokens", "words (tokens with a letter or digit)"], rows)


TABLES = {"manifest": table_manifest, "dax": table_dax, "self": table_self, "ivs": table_ivs, "arb": table_arb,
          "bsb": table_bsb,
          "bsbsens": table_bsbsens, "bsbskew": table_bsbskew, "bracket": table_bracket, "real": table_real, "tab5": table_tab5,
          "synth": table_synth, "roles": table_roles, "hatch": table_hatch, "sources": table_sources,
          "deviations": table_deviations, "noretrain": table_noretrain, "env": table_env, "budget": table_budget}


# ------------------------------------------------------------------------------------ calcs ----
def _real_curves(ctx):
    """(z grid, 5 x n array of the plotted standardised NN densities of Figure 5 on it, N(0,1) on it); NaN where a
    curve has no data.  Only numpy; the grid is the plotted window of Figure 5."""
    import numpy as np                                        # noqa: PLC0415
    a = np.load(os.path.join(ctx.pf, "data", "realised.npz"))
    zk = a["kde_z"]
    grid = np.linspace(float(zk[0]), float(zk[-1]), 2001)
    g = np.array([np.interp(grid, a["z"][j], a["g"][j], left=np.nan, right=np.nan) for j in range(a["g"].shape[0])])
    return grid, g, np.interp(grid, zk, a["gauss_ref"])


def real_coincide_pct(ctx):
    """Largest pairwise sup-distance between the five plotted standardised NN densities of Figure 5 over its window,
    in percent of their common peak (exact value)."""
    import itertools                                          # noqa: PLC0415
    import numpy as np                                        # noqa: PLC0415
    _, g, _ = _real_curves(ctx)
    peak = float(np.nanmax(g))
    return 100.0 * max(float(np.nanmax(np.abs(g[i] - g[j]))) for i, j in itertools.combinations(range(len(g)), 2)) / peak


def real_gauss_pct(ctx):
    """Smallest sup-distance of a plotted standardised NN density of Figure 5 from N(0,1), percent of the common peak."""
    import numpy as np                                        # noqa: PLC0415
    _, g, ref = _real_curves(ctx)
    peak = float(np.nanmax(g))
    return 100.0 * min(float(np.nanmax(np.abs(gj - ref))) for gj in g) / peak


def _directed(x, mode, nd=1):
    """x (percent) rounded UP or DOWN to nd decimals, as text; float noise is cleaned first."""
    import math                                               # noqa: PLC0415
    f = 10 ** nd
    y = round(float(x), 9) * f
    return f"{(math.ceil(y) if mode == 'up' else math.floor(y)) / f:.{nd}f}"


def option_median_gap(ctx):
    """Distance between the medians of the option-implied density and of the realised closes of Figure 6 (discounted index
    points, nearest integer): the caption gives both medians, this number is the gap between them."""
    d = ctx.meta["option_vs_dax"]["derived"]
    return f"{d['median_impl'] - d['median_real']:.0f}"


def option_source_sha256(ctx):
    """The sha256 of data/realised.npz that data/option_vs_dax.json records for its input (the extract test re-hashes the file)."""
    return ctx.meta["option_vs_dax"]["sources"]["realised_npz"]["sha256"]


CALCS = {
    "real_coincide_pct_ub": lambda ctx: _directed(real_coincide_pct(ctx), "up"),      # "at most X% of the peak"
    "real_gauss_pct_lb": lambda ctx: _directed(real_gauss_pct(ctx), "down"),          # "at least X% of the peak"
    "option_median_gap": option_median_gap,                                           # Figure 6: "differ by X index points"
    "option_source_sha256": option_source_sha256,                                      # Figure 6: section 4
}


def files_block_supplementary(ctx, key):
    """The file list of the supplementary Figure S1 (rendered from the committed 316-close arrays; no data file of its own)."""
    f = M.figure(key)
    stem = f["out_stem"]
    items = [
        f"figure: `out/pdf/{stem}.pdf`, `out/png/{stem}.png`; supplementary, outside the numbered sequence",
        "data and metrics: `data/realised.npz` (arrays), `data/realised.json` (the committed 316-close analysis, discounted at "
        "4.5%); the aligned-window reference is `data/realised_aligned.json`",
        "numbers: `pfnumbers/realised.py` (macros `PFRealisedExt...`, read from `data/realised_aligned.json`)",
        "code: `render/realised.py` (`render_extended`), `extract/realised.py`, `tests/test_realised.py`",
    ]
    for rel in ("data/realised.npz", "data/realised.json", "data/realised_aligned.json", "pfnumbers/realised.py",
                "render/realised.py", "extract/realised.py", "tests/test_realised.py"):
        if not os.path.isfile(os.path.join(ctx.pf, rel)):
            raise FileNotFoundError(f"FIGURES.md refers to {rel}, which does not exist")
    return "\n".join(f"- {s}" for s in items)


def files_block(ctx, suffix):
    key = BY_SUFFIX[suffix]
    if key == "realised_extended":
        return files_block_supplementary(ctx, key)
    stem = next(f["out_stem"] for f in M.FIGURES if f["key"] == key)
    n = sum(1 for m in ctx.nums.values() if m["source"] == key)
    via_extras = any(m["source"] == key and m["origin"] != "registry" for m in ctx.nums.values())
    tests = TEST_FILES.get(key, (f"test_{key}.py",))
    items = [
        f"figure: `out/pdf/{stem}.pdf`, `out/png/{stem}.png` (600 dpi), `out/gray/{stem}.png` (150 dpi proof)",
        f"data and metrics: `data/{key}.npz` (arrays), `data/{key}.json` (metrics, `sources` with sha256, `derived`)",
        f"numbers: `pfnumbers/{key}.py` (macros `{PREFIX[key]}...`; {n} macros of `out/paper_numbers.json` come from "
        f"`data/{key}.json`" + (", some through the `PFX...` entries of `caption_extras.py`)" if via_extras else ")"),
        f"code: `extract/{key}.py` (stage 1), `render/{key}.py` (stage 2), " + ", ".join(f"`tests/{t}`" for t in tests),
    ]
    for rel in (f"data/{key}.npz", f"data/{key}.json", f"pfnumbers/{key}.py", f"extract/{key}.py",
                f"render/{key}.py", *(f"tests/{t}" for t in tests)):
        if not os.path.isfile(os.path.join(ctx.pf, rel)):
            raise FileNotFoundError(f"FIGURES.md refers to {rel}, which does not exist")
    return "\n".join(f"- {s}" for s in items)


# ---------------------------------------------------------------------------------- filling ----
_PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")
# [[ ... ]] on one line: an optional piece.  It is left out while a number macro inside it is still undefined
# (the figure agents add macros in parallel); a line that is nothing but a list marker afterwards is dropped.
_OPTIONAL = re.compile(r"\[\[(.+?)\]\]")
_LIST_MARKER_ONLY = re.compile(r"^\s*(?:[-*]|\d+\.)?\s*$")


def _resolve(tag, ctx):
    """The text of one placeholder (raises KeyError for an undefined macro)."""
    if tag.startswith("caption:"):
        return ctx.caps[BY_SUFFIX[tag.split(":", 1)[1]]]
    if tag.startswith("table:"):
        return TABLES[tag.split(":", 1)[1]](ctx)
    if tag.startswith("calc:"):
        return CALCS[tag.split(":", 1)[1]](ctx)
    if tag.startswith("files:"):
        return files_block(ctx, tag.split(":", 1)[1])
    if tag.startswith("words:"):
        a, b = C.word_counts(ctx.caps_plain[BY_SUFFIX[tag.split(":", 1)[1]]])
        return f"{a} tokens / {b} words"
    return ctx.v(tag)


def _undefined_macros(piece, ctx):
    """Macro names inside `piece` that are not (yet) defined."""
    names = [t.strip() for t in _PLACEHOLDER.findall(piece)]
    return [n for n in names if re.fullmatch(r"PF[A-Za-z]+", n) and n not in ctx.nums]


def fill(template, ctx, dropped=None):
    """Substitute every placeholder.  `dropped` (a list, optional) receives one record per optional piece that
    was left out because a macro in it is undefined: {"line": n, "missing": [...], "text": first 60 chars}."""
    errors = []
    dropped = [] if dropped is None else dropped

    def sub(m):
        tag = m.group(1).strip()
        try:
            return _resolve(tag, ctx)
        except Exception as exc:                              # noqa: BLE001 - collect every problem
            errors.append(f"{{{{{tag}}}}}: {type(exc).__name__}: {exc}")
            return m.group(0)

    out_lines = []
    for n, line in enumerate(template.split("\n"), 1):
        if "[[" in line:
            gone = []

            def opt(m):
                missing = _undefined_macros(m.group(1), ctx)
                if missing:
                    gone.append(missing)
                    dropped.append({"line": n, "missing": missing, "text": m.group(1)[:60]})
                    return ""
                return m.group(1)

            line = _OPTIONAL.sub(opt, line)
            if gone and _LIST_MARKER_ONLY.match(line):
                continue                                      # the whole item was optional: drop the line
        out_lines.append(_PLACEHOLDER.sub(sub, line))
    out = "\n".join(out_lines)
    if errors:
        raise ValueError("FIGURES.md: unresolved placeholders:\n  " + "\n  ".join(errors))
    if "{{" in out or "}}" in out or "[[" in out or "]]" in out:
        raise ValueError("FIGURES.md: stray double braces or brackets left after substitution")
    return out


def build_report(pf=None):
    """(text of FIGURES.md, list of optional pieces that were left out) for the package at `pf`."""
    ctx = Ctx(pf)
    with open(os.path.join(ctx.pf, TEMPLATE_NAME), "r", encoding="utf-8") as fh:
        template = fh.read()
    dropped = []
    text = fill(template, ctx, dropped)
    return (text if text.endswith("\n") else text + "\n"), dropped


def build(pf=None):
    """The text of FIGURES.md for the package at `pf` (default: this one)."""
    return build_report(pf)[0]


def main(argv=None):
    text, dropped = build_report()
    path = os.path.join(M.PF, OUTPUT_NAME)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"make_figures_md: wrote {path} ({len(text.splitlines())} lines)")
    if dropped:
        names = sorted({n for d in dropped for n in d["missing"]})
        print(f"make_figures_md: {len(dropped)} optional piece(s) left out until these macros exist: "
              + ", ".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
