"""Read ``captions.tex`` and render the final captions as plain text.

The nine captions (the eight of the figure set and the supplementary Figure S1) are ``\\newcommand{\\PFcapXxx}{...}`` bodies written with the ``\\PF...`` number
macros of ``out/paper_numbers.tex``, ``\\ref{fig:...}`` cross-references and a small, closed set of
LaTeX constructs.  This module expands them exactly as LaTeX would -- macro values from
``out/paper_numbers.json``, ``\\ref`` to the paper number of the figure, ``~`` to a space, ``--`` to an
en dash, math to Unicode -- and REFUSES (ValueError) anything it does not know, so a caption can never
leave a stray backslash, brace or dollar sign in FIGURES.md or in the word counts.

Used by tests/test_numbers_captions.py and by make_figures_md.py.

``table5.tex`` (Table 5, the values behind Figures 5 and S1) is read by the same expander: ``read_table`` splits its
``tabular`` into rows of cells and ``table_rows`` resolves every cell, so FIGURES.md shows exactly the table of the booklet
and the deck.
"""
import json
import os
import re

if __package__:
    from . import manifest as M
else:
    import manifest as M

CAPTIONS_TEX = os.path.join(M.PF, "captions.tex")
NUMBERS_JSON = os.path.join(M.PF, "out", "paper_numbers.json")

# figure key -> (caption macro, label, number macro); the supplementary figure S1 (manifest.SUPPLEMENTARY) has no
# number macro (None): its number is read from the manifest
CAPTION_MACROS = {
    "dax_rawfd": ("PFcapDax", "fig:dax", "PFnumDax"),
    "selfconsistency": ("PFcapSelf", "fig:self", "PFnumSelf"),
    "ivsmile": ("PFcapIvs", "fig:ivs", "PFnumIvs"),
    "bsbench": ("PFcapBsb", "fig:bsb", "PFnumBsb"),
    "realised": ("PFcapReal", "fig:real", "PFnumReal"),
    "option_vs_dax": ("PFcapOption", "fig:option", "PFnumOption"),
    "synth_benchmark": ("PFcapSynth", "fig:synth", "PFnumSynth"),
    "extraction_check": ("PFcapExt", "fig:ext", "PFnumExt"),
    "realised_extended": ("PFcapRealExt", "fig:realext", None),
}
LABELS = {label: key for key, (_, label, _) in CAPTION_MACROS.items()}

# Tables that the captions point to (not figures): label -> paper number.  Table 5 holds the values behind Figures 5 and S1
# (table5.tex); booklet.tex numbers it with \setcounter{table}{4}, the deck prints its number in the backup frame.
TABLE_LABELS = {"tab:real": "5"}
TABLE_TEX = os.path.join(M.PF, "table5.tex")

_GREEK = {"tau": "\u03c4", "Delta": "\u0394", "epsilon": "\u03b5", "varepsilon": "\u03b5", "sigma": "\u03c3",
          "mu": "\u03bc", "alpha": "\u03b1", "partial": "\u2202", "times": "\u00d7", "pm": "\u00b1",
          "le": "\u2264", "leq": "\u2264", "ge": "\u2265", "geq": "\u2265", "approx": "\u2248",
          "propto": "\u221d", "cdot": "\u00b7", "dagger": "\u2020", "to": "\u2192", "ldots": "\u2026",
          "log": "log", "max": "max", "min": "min", "lvert": "|", "rvert": "|", "infty": "\u221e",
          "sqrt": "\u221a"}
_SUP = {**{c: s for c, s in zip("0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")},
        "+": "\u207a", "-": "\u207b", "\u2212": "\u207b", "(": "\u207d", ")": "\u207e", "\u2020": "\u2020"}
_SUB = {c: s for c, s in zip("0123456789", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")}


# ----------------------------------------------------------------------------- reading ----
def _match_brace(s, i):
    """Index of the brace that closes the one at s[i] (escaped braces are skipped)."""
    depth = 0
    k = i
    while k < len(s):
        c = s[k]
        if c == "\\":
            k += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return k
        k += 1
    raise ValueError("unbalanced braces")


def read_captions(path=None):
    """{macro name: body tex} for every ``\\newcommand{\\PFcap...}{...}`` in captions.tex."""
    with open(path or CAPTIONS_TEX, "r", encoding="utf-8") as fh:
        src = fh.read()
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(PFcap[A-Za-z]+)\}\{", src):
        end = _match_brace(src, m.end() - 1)
        name = m.group(1)
        if name in out:
            raise ValueError(f"caption macro {name} defined twice")
        out[name] = src[m.end():end]
    return out


def load_numbers(path=None):
    with open(path or NUMBERS_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- expanding ----
# private-use markers for sub / superscripts that have no Unicode form; replaced at the very end of expand()
_SUB_O, _SUB_C, _SUP_O, _SUP_C = "\ue000", "\ue001", "\ue002", "\ue003"


def _sup(s):
    s = s.strip()
    return "".join(_SUP[c] for c in s) if s and all(c in _SUP for c in s) else f"{_SUP_O}{s}{_SUP_C}"


def _sub(s):
    s = s.strip()
    return "".join(_SUB[c] for c in s) if s and all(c in _SUB for c in s) else f"{_SUB_O}{s}{_SUB_C}"


_RELATIONS = "=<>\u2264\u2265\u2248\u221d\u2192"


def _math_to_text(m):
    """Unicode text of the body of one $...$ group (closed vocabulary); relations get single spaces
    around them, other source spaces vanish, as in TeX math."""
    s = m
    s = re.sub(r"\\(?:mathrm|text|mathit|operatorname)\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\left|\\right", "", s)
    s = s.replace("\\,", "\x00")                      # thin space: kept as a space in the text
    s = re.sub(r"\\[;:! ]", "", s)
    s = re.sub(r"\^(?:\{([^{}]*)\}|(\\[A-Za-z]+|.))",
               lambda mm: _sup(_math_args(mm.group(1) if mm.group(1) is not None else mm.group(2))), s)
    s = re.sub(r"_(?:\{([^{}]*)\}|(\\[A-Za-z]+|.))",
               lambda mm: _sub(_math_args(mm.group(1) if mm.group(1) is not None else mm.group(2))), s)

    def greek(mm):
        name = mm.group(1)
        if name not in _GREEK:
            raise ValueError(f"unknown math command \\{name} in ${m}$")
        return _GREEK[name]

    s = re.sub(r"\\([A-Za-z]+)", greek, s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", "", s)
    s = re.sub(f"([{re.escape(_RELATIONS)}])", r" \1 ", s)
    s = s.replace("-", "\u2212").replace("\x00", " ")
    return re.sub(r"\s+", " ", s).strip()


def _math_args(a):
    """Expand the commands inside a sub/superscript argument."""
    a = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", r" \1 ", a)
    return re.sub(r"\\([A-Za-z]+)", lambda mm: _GREEK.get(mm.group(1), mm.group(0)), a)


def expand(body, numbers=None, markdown=False):
    """Plain Unicode text of a caption body (macro values, \\ref, math, ties, dashes resolved).

    Sub / superscripts without a Unicode form come out as ``_x`` and ``^(x)`` (word counts, tests) or, with
    markdown=True, as ``<sub>x</sub>`` and ``<sup>x</sup>`` (FIGURES.md)."""
    nums = load_numbers() if numbers is None else numbers
    s = body

    def macro(mm):
        name = mm.group(1)
        if name not in nums:
            raise ValueError(f"undefined number macro \\{name}")
        return nums[name]["plain"]

    # \ref first (needs the label), then number macros (longest names first is automatic: letters)
    def ref(mm):
        label = mm.group(1)
        if label in TABLE_LABELS:
            return TABLE_LABELS[label]
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r} (allowed: {sorted(LABELS) + sorted(TABLE_LABELS)})")
        key = LABELS[label]
        number_macro = CAPTION_MACROS[key][2]
        return nums[number_macro]["plain"] if number_macro else M.figure(key)["number"]

    s = re.sub(r"\\ref\{([^{}]*)\}", ref, s)
    s = re.sub(r"\\(PF[A-Za-z]+)(?![A-Za-z])", macro, s)
    s = s.replace("\\%", "%").replace("\\ ", " ").replace("{}", "")
    s = re.sub(r"\\emph\{([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ").replace("---", "\u2014").replace("--", "\u2013")
    parts = re.split(r"(?<!\\)\$", s)
    if len(parts) % 2 == 0:
        raise ValueError("odd number of $ signs")
    out = []
    for i, part in enumerate(parts):
        out.append(_math_to_text(part) if i % 2 else part)
    s = "".join(out)
    s = re.sub(r"\s+", " ", s).strip()
    if markdown:
        s = s.replace(_SUB_O, "<sub>").replace(_SUB_C, "</sub>").replace(_SUP_O, "<sup>").replace(_SUP_C, "</sup>")
    else:
        s = s.replace(_SUB_O, "_").replace(_SUB_C, "").replace(_SUP_O, "^(").replace(_SUP_C, ")")
    leftover = sorted(set(re.findall(r"[\\{}$]", s)))
    if leftover:
        raise ValueError(f"unconverted LaTeX {leftover} in caption: ...{s[:200]}...")
    return s


def captions_text(numbers=None, path=None, markdown=False):
    """{figure key: plain-text caption} for the eight figures and the supplementary Figure S1."""
    raw = read_captions(path)
    nums = load_numbers() if numbers is None else numbers
    out = {}
    for key, (macro, _, _) in CAPTION_MACROS.items():
        if macro not in raw:
            raise ValueError(f"captions.tex does not define \\{macro}")
        out[key] = expand(raw[macro], nums, markdown=markdown)
    return out


def word_counts(text):
    """(whitespace tokens, tokens that contain a letter or digit)."""
    toks = text.split()
    return len(toks), sum(1 for t in toks if re.search(r"[A-Za-z0-9]", t))


# ----------------------------------------------------------------------------------- table ----
def _strip_comments(src):
    """The source without its comment lines and trailing comments (a literal percent sign is written \\%)."""
    return re.sub(r"(?<!\\)%[^\n]*", "", src)


def read_table_macros(path=None):
    """{macro name: body tex} for every ``\\newcommand{\\PFtab...}{...}`` of table5.tex (the table and its caption)."""
    with open(path or TABLE_TEX, "r", encoding="utf-8") as fh:
        src = _strip_comments(fh.read())
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(PFtab[A-Za-z]+)\}\{", src):
        end = _match_brace(src, m.end() - 1)
        if m.group(1) in out:
            raise ValueError(f"table macro {m.group(1)} defined twice")
        out[m.group(1)] = src[m.end():end]
    return out


def _braced_args(s, i, n):
    """The n brace groups that start at s[i] (after optional white space) and the index after the last one."""
    args = []
    for _ in range(n):
        while s[i].isspace():
            i += 1
        if s[i] != "{":
            raise ValueError(f"expected a brace group at {s[i:i + 30]!r}")
        j = _match_brace(s, i)
        args.append(s[i + 1:j])
        i = j + 1
    return args, i


def table_rows(numbers=None, path=None, markdown=False):
    """The rows of Table 5 (the ``tabular`` of ``\\PFtabReal``) as lists of resolved plain-text cells, every row padded to the
    same number of cells.  A ``\\multicolumn`` title is the first cell of its row (the others are empty); the rules are dropped.
    Every cell goes through expand(), so a macro that is undefined, a command that is not in the closed vocabulary or a stray
    brace is an error (ValueError), exactly as in a caption."""
    nums = load_numbers() if numbers is None else numbers
    body = read_table_macros(path)["PFtabReal"]
    start = body.index("\\begin{tabular}") + len("\\begin{tabular}")
    _, start = _braced_args(body, start, 1)                                  # skip the column specification
    inner = re.sub(r"\\(?:toprule|midrule|bottomrule)\b", "", body[start:body.index("\\end{tabular}")])
    rows = []
    for raw in inner.split("\\\\"):
        raw = raw.strip()
        if not raw:
            continue
        if raw.startswith("\\multicolumn"):
            (span, _, text), end = _braced_args(raw, len("\\multicolumn"), 3)
            if raw[end:].strip():
                raise ValueError(f"text after a multicolumn cell: {raw[end:][:30]!r}")
            cells = [text] + [""] * (int(span) - 1)
        else:
            cells = [c.strip() for c in raw.split("&")]
        rows.append([expand(c, nums, markdown=markdown) if c else "" for c in cells])
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


def table_caption(numbers=None, path=None, markdown=False):
    """The caption of Table 5 (``\\PFtabRealCaption``) as plain text."""
    nums = load_numbers() if numbers is None else numbers
    return expand(read_table_macros(path)["PFtabRealCaption"], nums, markdown=markdown)
