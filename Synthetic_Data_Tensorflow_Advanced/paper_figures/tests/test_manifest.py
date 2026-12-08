"""paper_figures.manifest: the figure table, constants, paths and the three lookup helpers."""
import os
import subprocess
import sys

import pytest

from paper_figures import manifest as M


# Archive split: the five tests above the subprocess helper read no environment variable and no
# repository file.  The two LV_MAIN / FWD_MODELS / FWD_DATA / FIG1_RUNS tests exercise the
# environment overrides of the model locations (repository mode) and stay unmarked.


@pytest.mark.archive
def test_figure_table():
    got = [(f["key"], f["number"], f["placement"], f["out_stem"], f["width"], f["height_in"])
           for f in M.FIGURES]
    assert got == [
        ("dax_rawfd", "1", "main", "F1_dax_rawfd", "double", 2.7),
        ("selfconsistency", "2", "main", "F2_selfconsistency", "double", 3.2),
        ("ivsmile", "3", "main", "F3_ivsmile", "double", 3.4),
        ("bsbench", "4", "main", "F4_bsbench", "double", 2.6),
        ("realised", "5", "main", "F5_realised", "single", 2.6),
        ("option_vs_dax", "6", "main", "F6_option_vs_dax", "single_wide", 2.7),   # figure 6: the sixth main figure, 3.6 x 2.7 in, after Figure 5 and before the appendix
        ("synth_benchmark", "A1", "appendix", "A1_synth_benchmark", "double", 2.6),
        ("extraction_check", "A2", "appendix", "A2_extraction_check", "single", 2.6),
    ]
    for f in M.FIGURES:
        assert set(f) == {"key", "number", "placement", "out_stem", "width", "height_in", "short_title"}
        assert f["short_title"] and f["short_title"].isascii()
    assert len({f["key"] for f in M.FIGURES}) == len({f["out_stem"] for f in M.FIGURES}) == 8   # figure 6: eight numbered figures (was 7)


@pytest.mark.archive
def test_constants():
    assert (M.DOUBLE_COL_IN, M.SINGLE_COL_IN) == (7.0, 3.4)
    assert M.SINGLE_WIDE_COL_IN == 3.6 and M.SINGLE_COL_IN < M.SINGLE_WIDE_COL_IN < M.DOUBLE_COL_IN   # figure 6: the third width class, Figure 6 only
    assert M.TAUS == (0.123, 0.200, 0.373, 0.603, 0.871) and M.REP_TAU == 0.373
    assert M.REP_TAU in M.TAUS and set(M.QUOTED_RANGE) == set(M.TAUS)
    assert M.QUOTED_RANGE[0.123] == (3800., 8400.) and M.QUOTED_RANGE[0.373] == (3600., 10000.)
    for lo, hi in M.QUOTED_RANGE.values():
        assert M.TRAINED_RANGE[0] <= lo < hi <= M.TRAINED_RANGE[1]
    assert M.TRAINED_RANGE == (3600., 10000.) and M.GRID_RANGE == (100., 15000.)
    assert (M.SUPPORT_MARGIN, M.EPS_ROUND, M.EPS_ROUND_CONSERVATIVE) == (250.0, 0.0005, 0.001)
    assert (M.S0, M.R, M.QUOTE_DATE, M.N_CALLS, M.N_INTERIOR) == (5752.51, 0.04, "7 August 2001", 217, 207)


@pytest.mark.archive
def test_size_and_figure_helpers():
    assert M.size("dax_rawfd") == (7.0, 2.7)
    assert M.size("ivsmile") == (7.0, 3.4)
    assert M.size("realised") == (3.4, 2.6)
    assert M.size("extraction_check") == (3.4, 2.6)
    assert M.size("option_vs_dax") == (3.6, 2.7)   # figure 6: the width class single_wide
    assert M.figure("bsbench")["number"] == "4"
    copy = M.figure("bsbench")
    copy["height_in"] = 99
    assert M.figure("bsbench")["height_in"] == 2.6            # the table itself is not exposed
    with pytest.raises(KeyError, match="nope"):
        M.figure("nope")
    with pytest.raises(KeyError):
        M.size("nope")


@pytest.mark.archive   # figure 6:
def test_figure_6_entry_follows_figure_5_and_matches_the_renderer():   # figure 6: the manifest entry of Figure 6 and the size its renderer draws
    from paper_figures.render import option_vs_dax as R   # figure 6: the renderer keeps its own FIG_SIZE; the manifest must agree with it
    keys = [f["key"] for f in M.FIGURES]   # figure 6: paper order
    assert keys.index("option_vs_dax") == keys.index("realised") + 1 == keys.index("synth_benchmark") - 1   # figure 6: after Figure 5, before Appendix A1
    f = M.figure("option_vs_dax")   # figure 6: the entry
    assert (f["number"], f["placement"], f["out_stem"], f["width"], f["height_in"]) == ("6", "main", "F6_option_vs_dax", "single_wide", 2.7)   # figure 6: main number 6
    assert f["short_title"] and f["short_title"].isascii()   # figure 6: a plain-ASCII working title, like the others
    assert M.size("option_vs_dax") == tuple(R.FIG_SIZE) == (M.SINGLE_WIDE_COL_IN, 2.7)   # figure 6: the manifest size is the renderer's FIG_SIZE
    assert (R.KEY, R.OUT_STEM) == (f["key"], f["out_stem"])   # figure 6: key and stem agree with the renderer


@pytest.mark.archive
def test_tau_key_returns_the_canonical_maturity():
    for t in M.TAUS:
        assert M.tau_key(t) == t
    assert M.tau_key(0.2) == 0.200 and M.tau_key(0.373 + 5e-10) == 0.373
    assert M.tau_key("0.603") == 0.603
    assert M.QUOTED_RANGE[M.tau_key(0.871 - 1e-10)] == (3600., 9000.)
    for bad in (0.25, 0.373 + 1e-6, float("nan"), -1):
        with pytest.raises(ValueError):
            M.tau_key(bad)


@pytest.mark.archive
def test_paths_are_resolved_from_the_file_location():
    assert os.path.basename(M.PF) == "paper_figures"
    assert os.path.basename(M.ADV) == "Synthetic_Data_Tensorflow_Advanced"
    assert M.ADV == os.path.dirname(M.PF) and M.W0 == os.path.dirname(M.ADV)
    assert os.path.isfile(os.path.join(M.PF, "manifest.py"))
    assert M.DATA_DIR == os.path.join(M.PF, "data")
    assert (M.OUT_PDF, M.OUT_PNG, M.OUT_GRAY) == tuple(os.path.join(M.PF, "out", s)
                                                       for s in ("pdf", "png", "gray"))
    assert os.path.isdir(M.SNAP_W1) and os.path.isdir(M.SNAP_W2)
    assert M.SNAP_W1.endswith(os.path.join("snapshots", "selfconsistency_W1"))
    assert M.SNAP_W2.endswith(os.path.join("snapshots", "ivbs_W2"))
    assert M.PUB3 == os.path.join(M.ADV, "presentation", "figures", "forward_density", "pub3")
    assert M.FT == os.path.join(M.ADV, "nn_boundary_deficit_results", "forward_test")
    assert set(M.MODEL_DIRS) == {"nbexpk7", "fig1_noise_sweep"}


def _manifest_env(**env):
    code = ("import sys; sys.path.insert(0, %r); from paper_figures import manifest as M; "
            "print('|'.join([M.MAIN, M.FWD_MODELS, M.FWD_DATA, M.FIG1_RUNS, M.MODEL_DIRS['nbexpk7']]))"
            % M.ADV)
    base = {k: v for k, v in os.environ.items() if k not in ("LV_MAIN", "FWD_MODELS", "FWD_DATA", "FIG1_RUNS")}
    out = subprocess.run([sys.executable, "-I", "-c", code], env={**base, **env},
                         capture_output=True, text=True, check=True).stdout.strip()
    return out.split("|")


def test_default_model_locations_follow_lv_main():
    main, models, data, runs, nb = _manifest_env(LV_MAIN="/x/main")
    adv = "/x/main/Synthetic_Data_Tensorflow_Advanced"
    assert main == "/x/main"
    assert models == adv + "/nn_boundary_deficit_results/dax_expk/models"
    assert data == adv + "/nn_boundary_deficit_results/dax_expk/data"
    assert runs == adv + "/models/runs/fig1_noise_sweep"
    assert nb == models + "/nbexpk7"


def test_explicit_environment_overrides_win():
    main, models, data, runs, nb = _manifest_env(
        LV_MAIN="/x/main", FWD_MODELS="/y/models", FWD_DATA="/y/data", FIG1_RUNS="/z/runs")
    assert (main, models, data, runs, nb) == ("/x/main", "/y/models", "/y/data", "/z/runs",
                                              "/y/models/nbexpk7")
