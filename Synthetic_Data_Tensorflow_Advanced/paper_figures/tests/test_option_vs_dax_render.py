"""Figure 6 (key option_vs_dax, stem F6_option_vs_dax): the renderer's legend, histogram, curve, text and output files."""  # figure 6: one-line module docstring
# figure 6: Reads data/option_vs_dax.npz only and writes into pytest's tmp_path.  The extract, the numbers registry and the manifest
# figure 6: entry of Figure 6 are tested elsewhere; nothing here needs TensorFlow, a model or the repository.
import os  # figure 6: file names
import pathlib  # figure 6: byte-for-byte file comparison

import numpy as np  # figure 6: array comparisons
import pytest  # figure 6: fixtures and markers
from matplotlib.colors import to_hex, to_rgb  # figure 6: colour comparison independent of how a colour is spelled
from matplotlib.text import Text  # figure 6: every text artist of the figure
from PIL import Image  # figure 6: PNG pixel size

from paper_figures import data_io as D  # figure 6: file hashes and data paths
from paper_figures import manifest as M  # figure 6: output folders
from paper_figures import style as S  # figure 6: the NN role, the page-size helper and PNG_DPI
from paper_figures.render import option_vs_dax as R  # figure 6: the renderer under test

import matplotlib.pyplot as plt  # figure 6: after style, which selects the Agg backend

pytestmark = pytest.mark.archive  # figure 6: reads data/ only and writes to tmp_path

STEM = "F6_option_vs_dax"  # figure 6: the expected file stem
LEGEND = ["Realised DAX", "Option-implied density"]  # figure 6: the two legend strings, in order
XLABEL, YLABEL = "Discounted DAX index (7 Aug 2001)", "Density (per index point)"  # figure 6: the two axis labels


# figure 6: ---- fixtures ----
@pytest.fixture(scope="module")  # figure 6: built once per module
def saved():  # figure 6: the stored data
    return D.load_data(R.KEY)  # figure 6: (arrays, meta) of data/option_vs_dax.{npz,json}


@pytest.fixture(scope="module")  # figure 6: built once per module
def arrays(saved):  # figure 6: the arrays alone
    return saved[0]  # figure 6: y_real, y_grid, g_dens, x_lo, x_hi, real_dates, tau, rate


@pytest.fixture(scope="module")  # figure 6: built once per module
def drawn(saved):  # figure 6: the figure as build_figure draws it
    fig, ax, info = R.build_figure(*saved)  # figure 6: draw from the arrays and the json metadata
    fig.canvas.draw()  # figure 6: lay out ticks, labels and legend
    yield fig, ax, info  # figure 6: read-only for the tests
    plt.close(fig)  # figure 6: release it


def _window(arrays):  # figure 6: the plot window as floats
    return float(arrays["x_lo"]), float(arrays["x_hi"])  # figure 6: (x_lo, x_hi)


# figure 6: ---- legend ----
def test_the_two_legend_strings_are_exactly_the_requested_ones(drawn):  # figure 6: wording
    _, ax, _ = drawn  # figure 6: the single axes
    assert ax.get_legend() is not None  # figure 6: there is a legend
    assert [t.get_text() for t in ax.get_legend().get_texts()] == LEGEND  # figure 6: the strings, in this order
    assert (R.LABEL_REALISED, R.LABEL_IMPLIED) == tuple(LEGEND)  # figure 6: the renderer's constants say the same


def test_the_legend_has_exactly_two_entries(drawn):  # figure 6: count
    _, ax, info = drawn  # figure 6: axes and artists
    leg = ax.get_legend()  # figure 6: the legend
    assert len(leg.get_texts()) == len(leg.legend_handles) == 2  # figure 6: two rows, two handles
    handles, labels = ax.get_legend_handles_labels()  # figure 6: every labelled artist of the axes
    assert labels == LEGEND and len(handles) == 2  # figure 6: nothing else carries a label
    assert handles[0] in (info["bars"], info["bars"].patches[0]) and handles[1] is info["line"]  # figure 6: the histogram (as matplotlib labels it), then the curve


def test_the_legend_is_upper_left_unframed_small_and_clear_of_the_data(drawn):  # figure 6: placement
    fig, ax, info = drawn  # figure 6: figure, axes and artists
    leg = ax.get_legend()  # figure 6: the legend
    assert leg.get_frame_on() is False  # figure 6: no frame
    assert all(6.5 <= t.get_fontsize() <= 7.0 for t in leg.get_texts())  # figure 6: the small legend font of the other figures
    bb, ab = leg.get_window_extent(fig.canvas.get_renderer()), ax.get_window_extent()  # figure 6: legend box and axes box (pixels)
    px_per_pt = fig.dpi / 72.0  # figure 6: pixels per point
    assert ab.x0 <= bb.x0 and bb.x1 <= ab.x1 and ab.y0 <= bb.y0 and bb.y1 <= ab.y1  # figure 6: inside the axes on all four sides
    assert bb.x0 - ab.x0 <= 8.0 * px_per_pt and ab.y1 - bb.y1 <= 8.0 * px_per_pt  # figure 6: in the upper-left corner
    for r in info["bars"].patches:  # figure 6: no bar reaches the legend box
        assert not bb.overlaps(r.get_window_extent()), r.get_x()  # figure 6: report the bar
    curve = info["line"].get_transform().transform_path(info["line"].get_path())  # figure 6: the curve in pixels
    assert not curve.intersects_bbox(bb, filled=False)  # figure 6: the curve does not cross the legend box
    assert info["clearance_pt"] >= R.MIN_CLEARANCE_PT  # figure 6: and the renderer measured a real gap


# figure 6: ---- histogram ----
def test_the_histogram_has_25_equal_bins_over_the_window_and_counts_sum_to_316(drawn, arrays):  # figure 6: bins and counts
    _, ax, info = drawn  # figure 6: axes and artists
    x_lo, x_hi = _window(arrays)  # figure 6: the plot window
    y_real = arrays["y_real"]  # figure 6: the realised closes
    rects = list(info["bars"].patches)  # figure 6: the bars
    assert len(rects) == len(ax.patches) == 25  # figure 6: 25 bars and nothing else filled
    left = np.array([r.get_x() for r in rects])  # figure 6: left edges
    width = np.array([r.get_width() for r in rects])  # figure 6: bar widths
    height = np.array([r.get_height() for r in rects])  # figure 6: bar heights, densities
    edges = np.append(left, left[-1] + width[-1])  # figure 6: the 26 bin edges
    np.testing.assert_allclose(edges, np.linspace(x_lo, x_hi, 26), rtol=0.0, atol=1e-9)  # figure 6: equal bins spanning [x_lo, x_hi]
    counts = height * width * y_real.size  # figure 6: density = count / (n * width)
    np.testing.assert_allclose(counts, np.rint(counts), rtol=0.0, atol=1e-6)  # figure 6: whole numbers, so density = True
    assert int(np.rint(counts).sum()) == y_real.size == 316  # figure 6: every one of the 316 closes is in a bar
    np.testing.assert_array_equal(np.rint(counts).astype(int), np.histogram(y_real, bins=25, range=(x_lo, x_hi))[0])  # figure 6: counts as numpy bins them
    assert float(np.sum(height * width)) == pytest.approx(1.0, abs=1e-12)  # figure 6: the bars have unit area


def test_the_bars_are_black_with_thin_white_edges(drawn):  # figure 6: look of the bars
    _, _, info = drawn  # figure 6: artists
    for r in info["bars"].patches:  # figure 6: every bar
        assert to_hex(r.get_facecolor()) == "#000000" == to_hex(S.ROLE["realised"]["color"])  # figure 6: black, from the realised role
        assert to_hex(r.get_edgecolor()) == "#ffffff"  # figure 6: white edge
        assert 0.0 < r.get_linewidth() <= 0.5  # figure 6: thin


# figure 6: ---- curve ----
def test_the_curve_has_the_nn_colour_and_is_clipped_to_the_window(drawn, arrays):  # figure 6: colour and clip
    _, ax, info = drawn  # figure 6: axes and artists
    line = info["line"]  # figure 6: the curve
    x_lo, x_hi = _window(arrays)  # figure 6: the plot window
    assert list(ax.lines) == [line]  # figure 6: the only line in the axes
    assert to_hex(line.get_color()) == to_hex(S.ROLE["nn"]["color"])  # figure 6: the NN colour of the package
    r, g, b = to_rgb(line.get_color())  # figure 6: and it is a blue
    assert b > max(r, g)  # figure 6: blue dominates
    assert line.get_linestyle() == "-" and line.get_linewidth() == S.ROLE["nn"]["lw"]  # figure 6: solid, at the role's width
    inside = (arrays["y_grid"] >= x_lo) & (arrays["y_grid"] <= x_hi)  # figure 6: grid points inside the window
    np.testing.assert_array_equal(line.get_xdata(), arrays["y_grid"][inside])  # figure 6: the grid inside the window, nothing outside
    np.testing.assert_array_equal(line.get_ydata(), arrays["g_dens"][inside])  # figure 6: the stored density, unchanged
    assert line.get_xdata().min() >= x_lo and line.get_xdata().max() <= x_hi  # figure 6: clipped to [x_lo, x_hi]
    assert ax.get_xlim() == (x_lo, x_hi) and ax.get_ylim()[0] == 0.0  # figure 6: the window on x, density zero at the bottom


def test_the_y_axis_leaves_headroom_above_every_bar_and_the_curve(drawn):  # figure 6: nothing touches the top of the axes
    _, ax, info = drawn  # figure 6: axes and artists
    tallest = max(max(r.get_height() for r in info["bars"].patches), float(np.max(info["line"].get_ydata())))  # figure 6: highest bar or curve point
    assert ax.get_ylim() == (0.0, info["ylim_top"]) and info["ylim_top"] >= 1.03 * tallest  # figure 6: at least 3% of the density scale above it


# figure 6: ---- text ----
def test_no_text_in_the_plot_besides_the_two_axis_labels_and_the_legend(drawn):  # figure 6: no other text
    fig, ax, _ = drawn  # figure 6: figure and axes
    assert len(fig.axes) == 1 and len(fig.texts) == 0 and fig.get_suptitle() == "" and len(ax.texts) == 0  # figure 6: one axes, no free text, no suptitle
    assert (ax.get_title(), ax.get_title("left"), ax.get_title("right")) == ("", "", "")  # figure 6: no titles
    assert (ax.get_xlabel(), ax.get_ylabel()) == (XLABEL, YLABEL)  # figure 6: the two axis labels
    assert ax.xaxis.get_offset_text().get_text() == "" == ax.yaxis.get_offset_text().get_text()  # figure 6: no 1e-4 style exponent text
    ticks = {t for axis in (ax.xaxis, ax.yaxis) for tick in axis.majorTicks + axis.minorTicks for t in (tick.label1, tick.label2)}  # figure 6: tick labels
    others = sorted(t.get_text() for t in fig.findobj(Text) if t not in ticks and t.get_visible() and t.get_text())  # figure 6: all other text
    assert others == sorted([XLABEL, YLABEL, *LEGEND])  # figure 6: exactly the two axis labels and the two legend entries


def test_every_label_is_inside_the_page(drawn):  # figure 6: axis labels complete
    fig, ax, _ = drawn  # figure 6: figure and axes
    texts = [ax.xaxis.label, ax.yaxis.label, *ax.get_legend().get_texts()]  # figure 6: labels and legend entries
    for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):  # figure 6: tick labels that are in view
        texts += [t for t, loc in zip(axis.get_ticklabels(), axis.get_ticklocs()) if lo <= loc <= hi]  # figure 6: collect them
    assert len(texts) > 6  # figure 6: both labels, two legend entries and several tick labels
    page = fig.bbox  # figure 6: the page in pixels
    for t in texts:  # figure 6: every string
        bb = t.get_window_extent(fig.canvas.get_renderer())  # figure 6: its box
        assert page.x0 <= bb.x0 and page.y0 <= bb.y0 and bb.x1 <= page.x1 and bb.y1 <= page.y1, t.get_text()  # figure 6: wholly on the page
    assert R.texts_too_close_to_edge(fig, ax, ax.get_legend()) == []  # figure 6: and not cramped against its edge


# figure 6: ---- files ----
def test_two_renders_give_byte_identical_pdf_and_png(tmp_path):  # figure 6: determinism
    first = R.render(out_root=tmp_path / "a")  # figure 6: first render, from the stored data
    second = R.render(out_root=tmp_path / "b")  # figure 6: second render
    for a, b in zip(first, second):  # figure 6: the PDF, then the PNG
        assert pathlib.Path(a).read_bytes() == pathlib.Path(b).read_bytes(), a  # figure 6: same bytes


def test_render_writes_the_pdf_and_png_with_the_expected_stems_and_size(tmp_path):  # figure 6: output files
    pdf, png = R.render(out_root=tmp_path)  # figure 6: render into tmp_path
    assert (os.path.relpath(pdf, tmp_path), os.path.relpath(png, tmp_path)) == (os.path.join("pdf", STEM + ".pdf"), os.path.join("png", STEM + ".png"))  # figure 6: stems
    assert R.OUT_STEM == STEM and os.path.isfile(pdf) and os.path.isfile(png)  # figure 6: both exist
    assert os.path.getsize(pdf) > 5000 and os.path.getsize(png) > 5000  # figure 6: not empty
    w, h = R.FIG_SIZE  # figure 6: the module's size in inches, whatever the manifest agent sets it to
    assert 0.0 < w <= M.DOUBLE_COL_IN and 0.0 < h <= M.DOUBLE_COL_IN  # figure 6: a plausible page: at most a double-column square
    assert all(abs(got - want * S.PNG_DPI) <= 1.0 for got, want in zip(Image.open(png).size, (w, h)))  # figure 6: PNG at 600 dpi (int() truncation)
    assert S._pdf_page_size_in(pdf) == pytest.approx((w, h), abs=0.01)  # figure 6: PDF page equals the figure


def test_delivered_files_exist_and_are_a_fresh_render_of_the_stored_data(tmp_path):  # figure 6: out/ is current
    pdf, png = os.path.join(M.OUT_PDF, STEM + ".pdf"), os.path.join(M.OUT_PNG, STEM + ".png")  # figure 6: the delivered files
    if not (os.path.isfile(pdf) and os.path.isfile(png)):  # figure 6: before the first render
        pytest.skip("out/pdf/F6_option_vs_dax.pdf not written yet (run python -m paper_figures.render.option_vs_dax)")  # figure 6: say how
    fresh = R.render(out_root=tmp_path)  # figure 6: render again
    assert D.sha256(fresh[0]) == D.sha256(pdf) and D.sha256(fresh[1]) == D.sha256(png)  # figure 6: the delivered files are that render


# figure 6: ---- guards ----
def test_a_window_that_would_drop_realised_closes_is_refused(arrays):  # figure 6: no silent renormalisation
    cut = dict(arrays, x_hi=np.float64(float(arrays["y_real"].max()) - 1.0))  # figure 6: a window that excludes the highest close
    with pytest.raises(ValueError, match="realised close"):  # figure 6: hist(range=...) would drop it and renormalise
        R.build_figure(cut)  # figure 6: refused


def test_a_json_of_another_figure_or_a_missing_array_is_refused(saved):  # figure 6: wrong inputs fail loudly
    arrays, meta = saved  # figure 6: the stored data
    with pytest.raises(ValueError, match="not 'option_vs_dax'"):  # figure 6: the metadata of another figure
        R.build_figure(arrays, dict(meta, key="realised"))  # figure 6: refused
    with pytest.raises(ValueError, match="lacks the arrays"):  # figure 6: an incomplete npz
        R.build_figure({k: v for k, v in arrays.items() if k != "g_dens"}, meta)  # figure 6: refused


def test_a_figure_that_fails_a_check_is_closed_not_leaked(arrays, monkeypatch):  # figure 6: no open figure left behind
    before = plt.get_fignums()  # figure 6: figures open now (the module's drawn figure)
    monkeypatch.setattr(R, "MIN_CLEARANCE_PT", 1e9)  # figure 6: a clearance no legend can have
    with pytest.raises(RuntimeError, match="too close"):  # figure 6: the legend check refuses
        R.build_figure(arrays)  # figure 6: draw
    assert plt.get_fignums() == before  # figure 6: and the refused figure was closed


def test_tick_steps_are_one_two_or_five_times_a_power_of_ten():  # figure 6: helpers
    assert R.nice_step(7000.0, 5) == 2000.0 and R.nice_step(1000.0, 5) == 200.0  # figure 6: x steps
    top, step = R.y_top_and_step(1.11e-3)  # figure 6: needed height 0.00111
    assert (top, step) == pytest.approx((1.2e-3, 2e-4)) and top >= 1.11e-3  # figure 6: 0, 0.0002, ..., 0.0012
