"""Build ``out/paper_numbers.tex`` and ``out/paper_numbers.json``: every number a caption, the deck or
FIGURES.md quotes, as a LaTeX macro resolved from the data files -- never typed by hand.

Sources, in this order of the output:

* the document-wide macros of ``caption_extras.GENERAL`` (quote date, spot, rate, call counts, the five
  maturities, trained strike range) and the figure numbers (``manifest.FIGURES``);
* for each figure in paper order, the ENTRIES of ``pfnumbers/<key>.py`` (frozen per-figure registries)
  followed by the integrator-level entries of ``caption_extras.EXTRAS`` for that key.

Each entry is a dot-path into the meta of ``data/<key>.json`` (integer components index lists); a registry
entry may carry its own ``key`` to read another data file (pfnumbers/realised.py reads realised_aligned.json
that way), and then the macro's ``source`` is that data key.  Every
macro is ``\\newcommand{\\PFxxx}{\\ensuremath{...}}`` so that a negative value gets a true minus; "sciN"
values are typeset ``a\\times10^{b}`` (0 prints as 0), thousands commas ``{,}`` so that "40,000" gets no
math spacing.  Text macros (the quote date, figure numbers, the realised-window dates) are plain text.
A macro followed by a space in running text needs ``{}`` (``\\PFxxx{} next``): TeX swallows the space
after a control word.  For every numeric macro paper_numbers.json
records ``displayed_ge_value`` / ``displayed_le_value``: whether the shown number is a true upper / lower
bound of the stored value (nearest rounding is one or the other), so "at most X" may only use a macro with
``displayed_ge_value`` -- and the macros listed in ``caption_extras.BOUNDS`` or flagged ``bound`` are verified.
A bound is judged up to float noise (relative 1e-12, ``is_upper_bound`` / ``is_lower_bound``), and directed rounding
first cleans the value to 12 significant digits: a stored percentage of 13.200000000000001 is the exact 13.2.

Hard failures (all reported together, exit code 1): a duplicate macro name; a name that is not letters
only or does not start with PF; a path that does not resolve; a NaN / null / non-finite value; a value
that does not fit its format; a percent sign in a value; a registry macro that a caption uses as a bound
(``caption_extras.BOUNDS``) whose formatted value is not still a true bound; a general constant that
disagrees with manifest.py.

Run:  python -m paper_figures.make_numbers   (from Synthetic_Data_Tensorflow_Advanced)
"""
import argparse
import datetime
import importlib.util
import json
import math
import os
import re
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

if __package__:
    from . import caption_extras as X
    from . import manifest as M
else:                                    # imported as a top-level module (PF on sys.path)
    import caption_extras as X
    import manifest as M

OUT_DIR = os.path.join(M.PF, "out")
TEX_NAME = "paper_numbers.tex"
JSON_NAME = "paper_numbers.json"

_NAME_RE = re.compile(r"PF[A-Za-z]*")                      # letters only, starts with PF
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_TEX_SPECIAL = set("\\{}$&#^_~%")
_SCI_RE = re.compile(r"sci([0-3])")
REL_TOL = 1e-12            # float noise of stored percentages (13.200000000000001) must not break a bound
_FIXED_RE = re.compile(r"\{:\.(\d+)f\}")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


class NumbersError(Exception):
    """Raised with every problem found (one per line)."""


# ------------------------------------------------------------------------ resolving ----
def resolve(meta, path):
    """Value at the dot-path `path` of `meta`; integer components index lists."""
    cur = meta
    for comp in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(comp)]
            except (ValueError, IndexError):
                raise KeyError(f"list index {comp!r} out of range / not an integer (len {len(cur)})") from None
        elif isinstance(cur, dict):
            if comp not in cur:
                raise KeyError(f"no key {comp!r} (have {sorted(cur)[:8]}{'...' if len(cur) > 8 else ''})")
            cur = cur[comp]
        else:
            raise KeyError(f"cannot descend into {type(cur).__name__} at {comp!r}")
    return cur


# ------------------------------------------------------------------------ formatting ----
def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_upper_bound(displayed, value):
    """True if `displayed` >= `value` up to float noise (relative 1e-12)."""
    return displayed >= value - REL_TOL * abs(value)


def is_lower_bound(displayed, value):
    """True if `displayed` <= `value` up to float noise (relative 1e-12)."""
    return displayed <= value + REL_TOL * abs(value)


def _directed_plain(value, fmt, mode):
    """Plain-format string of `value` rounded UP ("upper": ceiling) or DOWN ("lower": floor) at the
    precision of `fmt` ("{:.Nf}" or "sciN").  The value is first cleaned to 12 significant digits, so that
    float noise (13.200000000000001 for an exact 13.2) does not push the rounding one unit further."""
    rnd = ROUND_CEILING if mode == "upper" else ROUND_FLOOR
    d = Decimal(f"{float(value):.12g}")
    m = _FIXED_RE.fullmatch(fmt)
    if m:
        n = int(m.group(1))
        return format(d.quantize(Decimal(1).scaleb(-n), rounding=rnd), f".{n}f")
    m = _SCI_RE.fullmatch(fmt)
    if m:
        n = int(m.group(1))
        if d == 0:
            return "0"
        r = d.quantize(Decimal(1).scaleb(d.adjusted() - n), rounding=rnd)
        e = r.adjusted()
        return f"{format(r.scaleb(-e), f'.{n}f')}e{e:+03d}"
    raise ValueError(f"directed rounding supports '{{:.Nf}}' and 'sciN', not {fmt!r}")


def _sci_tex(plain):
    """'6.3e-04' -> '6.3\\times10^{-4}' (exponent 0 -> just the mantissa; '0' stays '0')."""
    m = re.fullmatch(r"(-?[\d.]+)e([+-]\d+)", plain)
    if m is None:
        return plain
    mant, exp = m.group(1), int(m.group(2))
    return mant if exp == 0 else f"{mant}\\times10^{{{exp}}}"


def format_value(value, fmt, bound=None, kind="math"):
    """Format `value`; returns (plain, tex, displayed).

    plain      what Python prints ("-0.17", "40,000", "6.3e-04", "7 Aug 2001");
    tex        its LaTeX body ("-0.17", "40{,}000", "6.3\\times10^{-4}");
    displayed  the number that is actually shown (float; None for text).
    `bound` ("upper"/"lower") rounds in that direction instead of to nearest.
    """
    if fmt == "date":
        d = datetime.date.fromisoformat(value)
        text = f"{d.day} {_MONTHS[d.month - 1]} {d.year}"
        return text, text, None
    if kind == "text":
        text = fmt.format(value)
        return text, text, None
    if value is None:
        raise ValueError("value is null (NaN in the data file)")
    if not _is_number(value):
        raise ValueError(f"expected a number, got {type(value).__name__} {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"non-finite value {value!r}")
    sci = _SCI_RE.fullmatch(fmt)
    if bound:
        plain = _directed_plain(value, fmt, bound)
        tex = _sci_tex(plain) if sci else _THOUSANDS_RE.sub("{,}", plain)
    elif sci:
        plain = "0" if value == 0 else f"{value:.{int(sci.group(1))}e}"
        tex = _sci_tex(plain)
    else:
        plain = fmt.format(value)
        tex = _THOUSANDS_RE.sub("{,}", plain)
    if "%" in plain:
        raise ValueError(f"formatted value {plain!r} contains a percent sign (write \\PFxxx\\% in LaTeX)")
    try:
        displayed = float(plain.replace(",", ""))
    except ValueError:
        raise ValueError(f"formatted value {plain!r} is not a plain number") from None
    if not math.isfinite(displayed):
        raise ValueError(f"formatted value {plain!r} is not finite")
    return plain, tex, displayed


_SUP = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")


def plain_text(tex):
    """Unicode rendering of a macro body for Markdown / plain text: true minus, x10^b with
    superscript digits, '{,}' -> ','."""
    s = tex.replace("{,}", ",")
    s = re.sub(r"\\times10\^\{(-?\d+)\}", lambda m: "\u00d710" + m.group(1).translate(_SUP), s)
    if s.startswith("-"):
        s = "\u2212" + s[1:]
    return s


# ------------------------------------------------------------------------- collecting ----
def _load_registry(path, key):
    spec = importlib.util.spec_from_file_location(f"_pfnumbers_{key}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "ENTRIES"):
        raise NumbersError(f"{path}: no ENTRIES list")
    return list(mod.ENTRIES)


def registry_keys(pf_dir=None):
    """Keys with a registry file pfnumbers/<key>.py, in manifest (paper) order, others after."""
    pf = M.PF if pf_dir is None else pf_dir
    d = os.path.join(pf, "pfnumbers")
    have = sorted(f[:-3] for f in os.listdir(d) if f.endswith(".py") and f != "__init__.py")
    order = [f["key"] for f in M.FIGURES]
    return [k for k in order if k in have] + [k for k in have if k not in order]


def collect_entries(pf_dir=None):
    """All entries, in output order, as dicts with key/macro/path/fmt/desc/kind/bound/fn/origin."""
    pf = M.PF if pf_dir is None else pf_dir
    out = []
    for g in X.GENERAL:
        out.append(dict(g, origin="general"))
    for macro, key in X.FIGURE_NUMBER_MACROS:
        out.append(dict(key="manifest", macro=macro, path=f"number.{key}", fmt="{}", kind="text",
                        desc=f"paper number of the {key} figure", origin="general"))
    keys = registry_keys(pf)
    for key in keys:
        for e in _load_registry(os.path.join(pf, "pfnumbers", key + ".py"), key):
            out.append({"key": key, **e, "origin": "registry"})     # an entry's own "key" names another data file
        for e in X.EXTRAS:
            if e["key"] == key:
                out.append(dict(e, origin="extra"))
    extra_keys = {e["key"] for e in X.EXTRAS}
    stray = sorted(extra_keys - set(keys))
    if stray:
        raise NumbersError(f"caption_extras.EXTRAS refers to data keys without a registry: {stray}")
    return out


def load_metas(entries, data_dir=None):
    """{key: meta} for every data key the entries use ("manifest" is synthesised from manifest.FIGURES)."""
    d = M.DATA_DIR if data_dir is None else data_dir
    metas = {}
    for key in sorted({e["key"] for e in entries}):
        if key == "manifest":
            metas[key] = {"number": {f["key"]: f["number"] for f in M.FIGURES}}
            continue
        p = os.path.join(d, key + ".json")
        if not os.path.isfile(p):
            raise NumbersError(f"{p}: data file missing (run build_all.py --extract, or restore data/)")
        with open(p, "r", encoding="utf-8") as fh:
            metas[key] = json.load(fh)
    return metas


def consistency_problems(metas):
    """Disagreements between the data files and the constants of manifest.py (empty list: consistent)."""
    P = []

    def chk(what, got, want):
        if got != want:
            P.append(f"{what}: data has {got!r}, manifest has {want!r}")

    dax = metas.get("dax_rawfd")
    if dax:
        chk("dax_rawfd.S0", dax.get("S0"), M.S0)
        chk("dax_rawfd.r", dax.get("r"), M.R)
        chk("dax_rawfd.quote_date", dax.get("quote_date"), M.QUOTE_DATE)
        chk("dax_rawfd.n_calls", dax.get("n_calls"), M.N_CALLS)
        chk("dax_rawfd.n_interior_total", dax.get("n_interior_total"), M.N_INTERIOR)
        chk("dax_rawfd.trained_range", tuple(dax.get("trained_range", ())), tuple(M.TRAINED_RANGE))
    sc = metas.get("selfconsistency")
    if sc:
        chk("selfconsistency.taus", tuple(sc.get("taus", ())), tuple(M.TAUS))
    for key, meta in metas.items():
        fig = meta.get("figure") if isinstance(meta, dict) else None
        want = next((f["number"] for f in M.FIGURES if f["key"] == key), None)
        if want is not None and fig is not None:
            got = fig.get("number") if isinstance(fig, dict) else fig
            chk(f"{key}.figure.number", str(got), str(want))
    return P


# ------------------------------------------------------------------------------ build ----
def build_macros(entries, metas):
    """-> (macros, problems).  macros: list of dicts in entry order; problems: list of strings."""
    macros, problems, seen = [], [], {}
    for e in entries:
        name = e.get("macro", "")
        where = f"{e.get('key')}:{name}"
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            problems.append(f"{where}: macro name must be letters only and start with PF")
            continue
        if name in seen:
            problems.append(f"{where}: duplicate macro name (first defined for {seen[name]})")
            continue
        seen[name] = e.get("key")
        kind = e.get("kind", "math")
        fmt, key = e.get("fmt"), e.get("key")
        bound = e.get("bound")
        try:
            meta = metas[key]
        except KeyError:
            problems.append(f"{where}: unknown data key {key!r}")
            continue
        try:
            value = e["fn"](meta) if e.get("fn") else resolve(meta, e["path"])
        except Exception as exc:                          # noqa: BLE001 - report every failure
            problems.append(f"{where}: path {e.get('path')!r} does not resolve: {exc}")
            continue
        try:
            plain, tex, displayed = format_value(value, fmt, bound=bound, kind=kind)
        except Exception as exc:                          # noqa: BLE001
            problems.append(f"{where}: cannot format {value!r} with {fmt!r}: {exc}")
            continue
        if kind == "text":
            bad = sorted(set(plain) & _TEX_SPECIAL)
            if bad:
                problems.append(f"{where}: text value {plain!r} contains TeX special characters {bad}")
                continue
        mode = bound or X.BOUNDS.get(name)
        if mode and displayed is not None:
            ok = is_upper_bound(displayed, value) if mode == "upper" else is_lower_bound(displayed, value)
            if not ok:
                problems.append(f"{where}: displayed {plain} is not a true {mode} bound of {value!r}")
                continue
        rec = dict(macro=name, value=value, formatted=tex, plain=plain_text(tex) if kind == "math" else tex,
                   source=key, path=e.get("path", ""), fmt=fmt, kind=kind, desc=e.get("desc", ""),
                   origin=e.get("origin", "registry"))
        if displayed is not None:
            rec["displayed"] = displayed
            # may the shown number stand in for "at most X" / "at least X"?  (a true bound of the stored value)
            rec["displayed_ge_value"] = bool(is_upper_bound(displayed, value))
            rec["displayed_le_value"] = bool(is_lower_bound(displayed, value))
        if mode:
            rec["bound"] = mode
        macros.append(rec)
    return macros, problems


def render_tex(macros):
    """Text of paper_numbers.tex."""
    lines = [
        "% paper_numbers.tex -- GENERATED by paper_figures/make_numbers.py from data/*.json; do not edit.",
        f"% {len(macros)} macros.  Math values are \\ensuremath{{}}: true minus, a\\times10^{{b}}, 40{{,}}000.",
        "% A macro followed by a space in running text needs {}:  \\PFxxx{} next.  Percent: \\PFxxx\\%.",
    ]
    group = None
    for m in macros:
        g = (m["origin"] if m["origin"] == "general" else m["source"])
        if g != group:
            group = g
            lines.append("")
            lines.append(f"% ---- {'document-wide' if g == 'general' else g} " + "-" * 40)
        body = m["formatted"] if m["kind"] == "text" else f"\\ensuremath{{{m['formatted']}}}"
        desc = re.sub(r"[^\x20-\x7e]", "?", m["desc"]).replace("\r", " ").replace("\n", " ")
        lines.append(f"\\newcommand{{\\{m['macro']}}}{{{body}}}% {desc}")
    return "\n".join(lines) + "\n"


def render_json(macros):
    """Text of paper_numbers.json: macro -> {value, formatted, plain, source, path, fmt, kind, desc, ...}."""
    out = {}
    for m in macros:
        rec = {k: v for k, v in m.items() if k != "macro"}
        out[m["macro"]] = rec
    return json.dumps(out, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def make(pf_dir=None, data_dir=None):
    """Build every macro; raises NumbersError listing all problems.  Returns the macro list."""
    entries = collect_entries(pf_dir)
    metas = load_metas(entries, data_dir)
    problems = consistency_problems(metas)
    macros, more = build_macros(entries, metas)
    problems += more
    if problems:
        raise NumbersError(f"{len(problems)} problem(s):\n  " + "\n  ".join(problems))
    return macros


def write(out_dir=None, pf_dir=None, data_dir=None):
    """Write paper_numbers.tex / .json into `out_dir` (default PF/out); returns (tex_path, json_path, n)."""
    macros = make(pf_dir, data_dir)
    out = OUT_DIR if out_dir is None else out_dir
    os.makedirs(out, exist_ok=True)
    tex_p, json_p = os.path.join(out, TEX_NAME), os.path.join(out, JSON_NAME)
    with open(tex_p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_tex(macros))
    with open(json_p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_json(macros))
    return tex_p, json_p, len(macros)


def load_numbers(path=None):
    """{macro: record} from out/paper_numbers.json."""
    with open(path or os.path.join(OUT_DIR, JSON_NAME), "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=None, help="output directory (default: paper_figures/out)")
    ap.add_argument("--data-dir", default=None, help="data directory (default: paper_figures/data)")
    args = ap.parse_args(argv)
    try:
        tex_p, json_p, n = write(args.out_dir, None, args.data_dir)
    except NumbersError as exc:
        print(f"make_numbers: FAILED, {exc}", file=sys.stderr)
        return 1
    print(f"make_numbers: {n} macros -> {tex_p}\n              {json_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
