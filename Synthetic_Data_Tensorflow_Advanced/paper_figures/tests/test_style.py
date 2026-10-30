"""paper_figures.style: rcParams, role table, helpers, saving, and the rules it enforces."""
import ast
import io
import os
import re
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.colors import to_rgb, to_rgba        # noqa: E402
from PIL import Image                                # noqa: E402

from paper_figures import manifest as M              # noqa: E402
from paper_figures import style as S                 # noqa: E402


# archive: pure matplotlib / package-source tests.  test_save_strips_volatile_metadata sets and removes
# SOURCE_DATE_EPOCH itself (monkeypatch), so it does not depend on the caller's environment.
pytestmark = pytest.mark.archive


@pytest.fixture(autouse=True)
def _journal_style():
    S.use()
    yield
    plt.close("all")


def luminance(color):
    """Rec. 709 luma of an sRGB colour (weights applied to the gamma-encoded values)."""
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# ------------------------------------------------------------------- rcParams ----
def test_use_sets_the_journal_rcparams():
    rc = plt.rcParams
    assert rc["font.family"] == ["serif"] and rc["font.serif"] == ["cmr10"]
    assert rc["mathtext.fontset"] == "cm"
    assert rc["axes.formatter.use_mathtext"] is True and rc["axes.unicode_minus"] is False
    assert (rc["font.size"], rc["axes.labelsize"]) == (8, 8)
    assert (rc["xtick.labelsize"], rc["ytick.labelsize"], rc["legend.fontsize"]) == (7, 7, 7)
    assert rc["legend.frameon"] is False
    assert (rc["axes.linewidth"], rc["lines.linewidth"]) == (0.6, 1.1)
    for axis in ("xtick", "ytick"):
        assert rc[f"{axis}.direction"] == "in"
        assert (rc[f"{axis}.major.size"], rc[f"{axis}.minor.size"]) == (3, 1.5)
    assert rc["axes.spines.top"] is False and rc["axes.spines.right"] is False
    assert (rc["pdf.fonttype"], rc["savefig.dpi"], rc["figure.dpi"]) == (42, 600, 100)
    assert rc["savefig.bbox"] in (None, "standard")


def test_use_resets_foreign_settings_and_is_idempotent():
    plt.rcParams["axes.grid"] = True
    plt.rcParams["savefig.bbox"] = "tight"
    S.use()
    first = dict(plt.rcParams)
    S.use()
    assert plt.rcParams["axes.grid"] is False and plt.rcParams["savefig.bbox"] in (None, "standard")
    assert dict(plt.rcParams) == first


# ---------------------------------------------------------------------- roles ----
_ROLES = {
    "nn": dict(color="#1f4e8c", ls="-", lw=1.3),
    "nn_halo": dict(color="#a9c1e3", ls="-", lw=3.2),
    "raw_fd": dict(marker="D", ms=3.0, color="#d55e00", mec="#d55e00", ls="none"),
    "raw_fd_faded": dict(marker="D", ms=3.0, color="#d55e00", alpha=0.3, mew=0, ls="none"),
    "market": dict(marker="o", ms=2.6, color="k", mew=0, ls="none"),
    "truth": dict(color="k", ls="-", lw=0.9),
    "lv_sim": dict(color="k", ls=(0, (4, 2)), lw=1.0),
    "band": dict(facecolor="#d9d9d9", edgecolor="none"),
    "bs": dict(color="#7f7f7f", ls=(0, (4, 2)), lw=1.1),
    "realised": dict(color="k", lw=1.5),
    "zero": dict(color="#9a9a9a", lw=0.5),
    "shade": dict(facecolor="#efefef", edgecolor="none"),
    "excluded": dict(marker="o", mfc="white", mec="#1f4e8c", mew=0.9, ls="none"),
    "ref_slope": dict(color="#9a9a9a", ls=(0, (3, 2)), lw=0.8),
    "metric": dict(color="k", lw=1.1),
    "gauss_ref": dict(color="#7f7f7f", ls=(0, (5, 1.5, 1, 1.5)), lw=0.8),
}


def _lower(d):
    return {k: v.lower() if isinstance(v, str) and v.startswith("#") else v for k, v in d.items()}


def test_role_table_matches_the_specification():
    assert set(S.ROLE) == set(_ROLES)
    for role, want in _ROLES.items():
        assert _lower(S.ROLE[role]) == want, role


def test_faded_raw_fd_is_filled_and_excluded_is_open():
    faded = S.ROLE["raw_fd_faded"]
    assert faded["mew"] == 0 and "mfc" not in faded and faded["alpha"] == 0.3
    assert S.ROLE["excluded"]["mfc"] == "white"          # open marker = excluded only
    assert "mfc" not in S.ROLE["raw_fd"]


def test_fixed_legend_strings():
    assert S.LABELS == {
        "nn_density": "NN density",
        "nn_price": r"NN price $C_{\mathrm{NN}}$",
        "raw_fd": "Second difference of quotes",
        "raw_fd_faded": "  within rounding bound of zero",
        "market": "Market quotes",
        "truth": "Exact density",
        "lv_sim": "Simulated local-vol model",
        "bs": r"Black$\endash$Scholes (ATM vol)",     # U+2013 is not in cmr10: via mathtext
        "realised": "Realised DAX",
        "gauss": r"$N(0,1)$ reference",
        "qskew": "5/50/95% quantile skewness",
    }


def test_labels_and_tau_labels_have_no_missing_glyphs():
    fig, ax = plt.subplots(figsize=M.size("selfconsistency"))
    texts = list(S.LABELS.values()) + [S.tau_label(t) for t in M.TAUS]
    for i, text in enumerate(texts):
        ax.plot([0, 1], [i - 8, 8 - i], label=text)
    ax.set_xlabel(r"$K$"), ax.set_ylabel(r"$f_T(K)$")
    S.panel_label(ax, "(a)")
    ax.legend(ncol=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()                                   # Agg text path
        fig.savefig(io.BytesIO(), format="pdf")             # PDF text path
    assert [str(w.message) for w in caught if "missing" in str(w.message)] == []
    assert S._text_problems(fig) == []                      # and obeys the plain-text rule of save()


def test_save_refuses_a_glyph_cmr10_does_not_have(tmp_path, monkeypatch):
    """Second safety net: a 'Glyph ... missing from font' warning deletes the output again."""
    monkeypatch.setattr(S, "_text_problems", lambda fig: [])            # get past the text guard
    fig = plt.figure(figsize=M.size("extraction_check"))
    fig.text(0.5, 0.5, chr(0x3C4))                                       # Greek tau as plain text
    with pytest.raises(RuntimeError, match="cmr10"):
        S.save(fig, "bad", out_root=tmp_path)
    assert not (tmp_path / "pdf" / "bad.pdf").exists()
    assert not (tmp_path / "png" / "bad.png").exists()


# cmr10 is a raw TeX font: these either have no glyph or print a *different* one, silently
# (U+00B1 comes out as "ffi", "<" as an inverted exclamation mark, "_" as an accent).
_MISPRINTED = ["a_b", "x < y", "x > y", "|x|", "a^b", "{a}", "~", '"quoted"', "back" + chr(92) + "slash",
               chr(0xB1), chr(0xB0), chr(0xB2), chr(0xA3), chr(0x3C4), chr(0x2013), chr(0xE9),
               "mixed $f_T$ and a_b", "Q(S_T < 0.8 F_T)", "$" + chr(0x3C3) + "$"]
_FINE = ["f $x_T$ and $<$, $|x|$, $a^{2}$", r"Black$\endash$Scholes (ATM vol)", r"$\pm 2\sigma$ band",
         "(a) 'x' - 0.5 + 1 = 2 / 3 * 4 % 5 & 6 # 7 @ 8 [9] ; : ! ? , .", r"cost \$5 and \$6", "price $5",
         "two" + chr(10) + "lines", ""]


@pytest.mark.parametrize("text", _MISPRINTED)
def test_save_refuses_text_that_cmr10_would_misprint(text, tmp_path):
    fig = plt.figure(figsize=M.size("extraction_check"))
    fig.text(0.5, 0.5, text)
    with pytest.raises(RuntimeError, match="cannot typeset"):
        S.save(fig, "bad", out_root=tmp_path)
    assert list(tmp_path.rglob("*")) == []                              # nothing was written


def test_save_accepts_ascii_text_and_mathtext(tmp_path):
    fig = plt.figure(figsize=M.size("realised"))
    for i, text in enumerate(_FINE):
        fig.text(0.02, 0.92 - 0.11 * i, text)
    assert S._text_problems(fig) == []
    pdf, png = S.save(fig, "fine", out_root=tmp_path)
    assert os.path.getsize(pdf) > 0 and os.path.getsize(png) > 0


def test_text_guard_looks_at_tick_labels_and_legends_but_not_at_hidden_text(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="a_b")
    ax.legend()
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["K_1", "K_2"])
    hidden = fig.text(0.5, 0.5, "x|y")
    hidden.set_visible(False)
    found = " ".join(S._text_problems(fig))
    assert "a_b" in found and "K_1" in found and "x|y" not in found
    with pytest.raises(RuntimeError, match="K_1"):
        S.save(fig, "bad", out_root=tmp_path)


def test_text_without_math_parsing_is_all_plain():
    fig = plt.figure()
    fig.text(0.5, 0.5, "$a_b$", parse_math=False)               # printed literally, so "_" is misprinted
    assert "a_b" in " ".join(S._text_problems(fig))


def test_text_guard_sees_formatter_generated_tick_labels(tmp_path):
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"k_{x:.0f}"))     # exists only after a draw
    with pytest.raises(RuntimeError, match="k_0"):
        S.save(fig, "bad", out_root=tmp_path)


@pytest.mark.parametrize("s,parse_math,plain", [
    ("a_b", True, ["a_b"]),
    ("$a_b$", True, ["", ""]),
    ("x $a_b$ y_z", True, ["x ", " y_z"]),
    ("$a$ b $c$", True, ["", " b ", ""]),
    (r"\$5_0", True, ["$5_0"]),                  # escaped dollar: plain text, backslash dropped
    ("price $5 a_b", True, ["price $5 a_b"]),    # one dollar: not math
    ("$a_b$", False, ["$a_b$"]),                 # parse_math=False: everything is plain
])
def test_plain_text_segments_follow_matplotlibs_dollar_rule(s, parse_math, plain):
    assert S._plain_segments(s, parse_math) == plain


# --------------------------------------------------------------------- colours ----
def test_tau_colors_run_light_to_dark_over_the_blues_range():
    cols = S.tau_colors(5)
    lum = [luminance(c) for c in cols]
    assert len(cols) == 5 and all(a > b for a, b in zip(lum, lum[1:]))
    cmap = matplotlib.colormaps["Blues"]
    np.testing.assert_allclose(cols[0], cmap(0.40)[:3])
    np.testing.assert_allclose(cols[-1], cmap(0.95)[:3])
    assert len(S.tau_colors(1)) == 1 and len(S.tau_colors(3)) == 3
    with pytest.raises(ValueError):
        S.tau_colors(0)


_CO_OCCURRING = [("nn", "truth"), ("nn", "lv_sim"), ("nn", "bs"), ("raw_fd", "nn"),
                 ("market", "nn"), ("nn_halo", "truth")]


@pytest.mark.parametrize("a,b", _CO_OCCURRING)
def test_grayscale_separability(a, b):
    """Roles drawn in the same panel stay distinguishable in grayscale: different luma or style."""
    la, lb = luminance(S.ROLE[a]["color"]), luminance(S.ROLE[b]["color"])
    ls_a, ls_b = S.ROLE[a].get("ls", "-"), S.ROLE[b].get("ls", "-")
    assert abs(la - lb) >= 0.15 or ls_a != ls_b, (
        f"{a} vs {b}: luma {la:.3f} vs {lb:.3f}, linestyle {ls_a!r} vs {ls_b!r}")


# ---------------------------------------------------------------------- labels ----
@pytest.mark.parametrize("t,expect", [(0.2, r"$\tau = 0.200$"), (0.123, r"$\tau = 0.123$"),
                                      (0.6, r"$\tau = 0.600$"), (0.87149, r"$\tau = 0.871$"),
                                      (1, r"$\tau = 1.000$")])
def test_tau_label_always_has_three_decimals(t, expect):
    assert S.tau_label(t) == expect


def test_tau_label_for_every_manifest_maturity():
    for t in M.TAUS:
        assert re.fullmatch(r"\$\\tau = \d\.\d{3}\$", S.tau_label(t)), t


def test_panel_label_position_and_font():
    fig, ax = plt.subplots()
    t = S.panel_label(ax, "(a)")
    assert t.get_text() == "(a)" and t.get_position() == (-0.13, 1.04)
    assert t.get_transform() is ax.transAxes
    assert (t.get_ha(), t.get_va()) == ("left", "bottom")
    assert t.get_fontsize() == 8
    assert t.get_fontweight() == "normal" and t.get_fontstyle() == "normal"   # upright, not bold
    assert S.panel_label(ax, "(b)", dx=-0.2).get_position() == (-0.2, 1.04)


# ------------------------------------------------------------------ shade_outside ----
def _x_extent(ax, patch):
    pts = patch.get_window_extent().get_points()
    return ax.transData.inverted().transform(pts)[:, 0]


def test_shade_outside_covers_both_edges_behind_the_data():
    fig, ax = plt.subplots()
    ax.set_xlim(*M.GRID_RANGE)
    spans = S.shade_outside(ax, 3600., 10000.)
    assert len(spans) == 2
    np.testing.assert_allclose(_x_extent(ax, spans[0]), [100., 3600.], atol=1e-6)
    np.testing.assert_allclose(_x_extent(ax, spans[1]), [10000., 15000.], atol=1e-6)
    for s in spans:
        assert s.get_zorder() == 0
        np.testing.assert_allclose(s.get_facecolor(), to_rgba("#efefef"))
        assert s.get_edgecolor()[3] == 0
    assert ax.get_xlim() == M.GRID_RANGE                    # limits untouched


def test_shade_outside_skips_edges_that_are_inside_the_range():
    fig, ax = plt.subplots()
    ax.set_xlim(*M.GRID_RANGE)
    assert S.shade_outside(ax, 50., 20000.) == []
    assert len(S.shade_outside(ax, 3600., 20000.)) == 1


# -------------------------------------------------------------------- split_line ----
def _solid_and_dotted(lines):
    return ([l for l in lines if l.get_linestyle() == "-"],
            [l for l in lines if l.get_linestyle() != "-"])


def test_split_line_segments_share_only_the_boundary_sample():
    x = np.arange(100., 15000.1, 10.)
    y = np.sin(x / 700.)
    lo, hi = 3605., 9995.                                   # not on a sample
    fig, ax = plt.subplots()
    lines = S.split_line(ax, x, y, lo, hi, "k", 1.2, label="NN", zorder=3)
    assert len(lines) == 3
    left, mid, right = lines
    assert [l.get_linestyle() for l in lines] == ["--", "-", "--"]       # custom dash pattern, solid
    xl, xm, xr = (np.asarray(l.get_xdata()) for l in lines)
    # inside segment: exactly the samples with lo <= x <= hi
    np.testing.assert_array_equal(xm, x[(x >= lo) & (x <= hi)])
    # boundary samples are shared, and nothing else is
    assert xl[-1] == xm[0] and xr[0] == xm[-1]
    assert (xl[:-1] < lo).all() and (xr[1:] > hi).all()
    np.testing.assert_array_equal(np.concatenate([xl[:-1], xm, xr[1:]]), x)   # exact partition
    assert len(xl) + len(xm) + len(xr) == x.size + 2
    # the dotted x-ranges touch the solid one in a single point and never cover it
    assert xl.max() == xm.min() and xr.min() == xm.max()
    assert not (xl > xm.min()).any() and not (xr < xm.max()).any()
    # y values travel with their x
    for l in lines:
        # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
        np.testing.assert_allclose(l.get_ydata(), np.sin(np.asarray(l.get_xdata()) / 700.), rtol=1e-14, atol=1e-15)


def test_split_line_label_style_and_zorder():
    x = np.linspace(0., 10., 101)
    fig, ax = plt.subplots()
    lines = S.split_line(ax, x, x ** 2, 2., 8., S.ROLE["nn"]["color"], 1.3, label="NN", zorder=3)
    left, mid, right = lines
    assert mid.get_label() == "NN"
    assert left.get_label() == "_nolegend_" and right.get_label() == "_nolegend_"
    assert {l.get_zorder() for l in lines} == {3}
    assert {matplotlib.colors.to_hex(l.get_color()) for l in lines} == {"#1f4e8c"}
    assert {l.get_linewidth() for l in lines} == {1.3}
    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["NN"] and handles[0] is mid


def test_split_line_boundary_on_a_sample_and_one_sided_cases():
    x = np.arange(0., 11.)
    fig, ax = plt.subplots()
    # everything inside: one solid line and no dotted part
    lines = S.split_line(ax, x, x, 0., 20., "k", 1.0)
    assert len(lines) == 1 and lines[0].get_linestyle() == "-"
    # hi exactly on a sample: only a right-hand dotted part, sharing the sample x == 6
    lines = S.split_line(ax, x, x, 0., 6., "k", 1.0)
    assert [l.get_linestyle() for l in lines] == ["-", "--"]
    assert lines[0].get_xdata()[-1] == lines[1].get_xdata()[0] == 6.
    # lo exactly on a sample: only a left-hand dotted part, sharing the sample x == 4
    lines = S.split_line(ax, x, x, 4., 10., "k", 1.0)
    assert [l.get_linestyle() for l in lines] == ["--", "-"]
    assert lines[0].get_xdata()[-1] == lines[1].get_xdata()[0] == 4.


def test_split_line_with_nothing_inside_is_one_labelled_dotted_line():
    x = np.arange(0., 11.)
    fig, ax = plt.subplots()
    (line,) = S.split_line(ax, x, x, 20., 30., "k", 1.0, label="all outside")
    assert line.get_linestyle() == "--" and line.get_label() == "all outside"


def test_split_line_rejects_bad_input():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        S.split_line(ax, [0., 2., 1.], [0., 1., 2.], 0., 1., "k", 1.0)       # x not sorted
    with pytest.raises(ValueError):
        S.split_line(ax, [0., 1.], [0., 1., 2.], 0., 1., "k", 1.0)           # length mismatch
    with pytest.raises(ValueError):
        S.split_line(ax, [0., 1.], [0., 1.], 2., 1., "k", 1.0)               # lo > hi


# --------------------------------------------------------------- offscale_markers ----
def test_offscale_markers_mark_the_edge_and_return_the_count():
    x = np.arange(10.)
    y = np.array([-5., 0., 1., 2., 7., np.nan, 3., 9., -1., 0.])
    fig, ax = plt.subplots()
    ax.set_ylim(-2., 5.)
    n = S.offscale_markers(ax, x, y, -2., 5., "C1")
    assert n == 3                                           # 7 and 9 above, -5 below, NaN ignored
    up, down = ax.lines
    assert up.get_marker() == "^" and down.get_marker() == "v"
    np.testing.assert_array_equal(up.get_xdata(), [4., 7.])
    np.testing.assert_array_equal(up.get_ydata(), [5., 5.])
    np.testing.assert_array_equal(down.get_xdata(), [0.])
    np.testing.assert_array_equal(down.get_ydata(), [-2.])
    assert up.get_clip_on() is False and down.get_clip_on() is False
    assert up.get_linestyle() == "None" and ax.get_ylim() == (-2., 5.)
    assert matplotlib.colors.to_hex(up.get_color()) == matplotlib.colors.to_hex("C1")


def test_offscale_markers_noop_and_overrides():
    fig, ax = plt.subplots()
    assert S.offscale_markers(ax, [0., 1.], [0., 1.], -1., 2., "k") == 0 and len(ax.lines) == 0
    assert S.offscale_markers(ax, [0.], [9.], -1., 2., "k", ms=5.0, clip_on=True) == 1
    assert ax.lines[0].get_markersize() == 5.0 and ax.lines[0].get_clip_on() is False


# ------------------------------------------------------------------- new_figure ----
@pytest.mark.parametrize("key", [f["key"] for f in M.FIGURES])
def test_new_figure_has_the_manifest_size(key):
    fig, ax = S.new_figure(key)
    assert tuple(fig.get_size_inches()) == M.size(key)
    fig, axes = S.new_figure(key, ncols=2, sharey=True)
    assert len(axes) == 2 and tuple(fig.get_size_inches()) == M.size(key)


# ------------------------------------------------------------------------- save ----
def _pdf_media_box_in(path):
    data = open(path, "rb").read()
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    return float(m.group(1)) / 72., float(m.group(2)) / 72.


@pytest.mark.parametrize("key", [f["key"] for f in M.FIGURES])
def test_save_page_equals_figure_size(key, tmp_path):
    """No bbox_inches='tight': a long label sticks out, yet the page keeps the column width."""
    fig, ax = S.new_figure(key)
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("a deliberately very long x label " * 4)
    pdf, png = S.save(fig, M.figure(key)["out_stem"], out_root=tmp_path)
    w, h = M.size(key)
    pw, ph = _pdf_media_box_in(pdf)
    assert abs(pw - w) < 1e-3 and abs(ph - h) < 1e-3
    assert Image.open(png).size == (round(w * 600), round(h * 600))
    assert pdf.endswith(M.figure(key)["out_stem"] + ".pdf") and png.endswith(".png")
    assert os.path.dirname(pdf) == str(tmp_path / "pdf") and os.path.dirname(png) == str(tmp_path / "png")


def test_save_strips_volatile_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "123")          # so the env is restored afterwards
    monkeypatch.delenv("SOURCE_DATE_EPOCH")
    fig, ax = S.new_figure("realised")
    ax.plot([0, 1], [0, 1])
    pdf, png = S.save(fig, "meta", out_root=tmp_path)
    data = open(pdf, "rb").read()
    assert b"/Creator (paper_figures)" in data
    assert b"/CreationDate" not in data and b"/Producer" not in data and b"/ModDate" not in data
    assert b"Matplotlib" not in data
    im = Image.open(png)
    assert "Software" not in im.info and not getattr(im, "text", {})
    assert os.environ["SOURCE_DATE_EPOCH"] == "0"


def test_save_is_byte_reproducible(tmp_path):
    def build(root):
        fig, ax = S.new_figure("selfconsistency")
        x = np.linspace(0., 1., 50)
        S.split_line(ax, x, np.sin(6 * x) - 0.5, 0.2, 0.8, "k", 1.0, label=S.LABELS["truth"])
        ax.plot(x, np.cos(6 * x), **S.ROLE["nn"], label=S.tau_label(0.373))
        ax.legend()
        S.panel_label(ax, "(a)")
        out = S.save(fig, "repro", out_root=root)
        plt.close(fig)
        return out
    a, b = build(tmp_path / "a"), build(tmp_path / "b")
    for pa, pb in zip(a, b):
        assert open(pa, "rb").read() == open(pb, "rb").read(), pa


# ----------------------------------------------------------- rules for the package ----
def _package_sources():
    """The package's own .py files (not tests, not the frozen provenance/ tree)."""
    for base, dirs, files in os.walk(M.PF):
        dirs[:] = [d for d in dirs if d not in ("provenance", "tests", "__pycache__", "data", "out")]
        for f in sorted(files):
            if f.endswith(".py"):
                yield os.path.join(base, f)


def test_package_does_not_import_the_decks_styles():
    banned = {"pubstyle", "journal_style"}
    for path in _package_sources():
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            else:
                continue
            for name in names:
                assert not banned & set(name.split(".")), f"{path} imports {name}"


def test_colour_literals_live_only_in_style_py():
    for path in _package_sources():
        if os.path.basename(path) == "style.py":
            continue
        with open(path, encoding="utf-8") as fh:
            assert re.search(r"#[0-9a-fA-F]{6}\b", fh.read()) is None, (
                f"{path}: hex colour literal outside style.py (add a role to style.ROLE instead)")
