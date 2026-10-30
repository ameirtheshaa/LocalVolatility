import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)                  # .../paper_figures
ADV = os.path.dirname(PF)                   # .../Synthetic_Data_Tensorflow_Advanced

# ADV makes `import paper_figures.style` work (what the tests use); PF makes the same modules
# importable as plain top-level modules (`import style`), the convention of the sibling
# density_validation package.  ADV goes first so this worktree's copy always wins.
for p in (PF, ADV):
    if p not in sys.path:
        sys.path.insert(0, p)


def pytest_configure(config):
    # `python -m pytest -q -m archive paper_figures/tests` runs exactly the tests that carry this marker.
    # The snapshot copies under provenance/snapshots are never collected (provenance/conftest.py).
    config.addinivalue_line(
        "markers",
        "archive: runs from a clean extraction of the v2 archive; needs no repository, model or upstream file")


# ------------------------------------------------------------------ float comparison helpers ----
# Policy: a derived floating-point value that a test recomputes (numpy, scipy or a loop) is compared with
# np.testing.assert_allclose(rtol=1e-14, atol=1e-15); float64 eps is 2.2e-16, so this allows a few tens of ulp of
# round-off.  Exact comparison stays for file hashes, byte-copied arrays, snapshot checks, JSON round-trips of
# stored values and outputs that must be bit-identical within one build.  Only this platform has been tested.
def _arrays_close(got, want, what=""):
    """Two {name: array} dicts: the same names; float arrays through assert_allclose, all other dtypes exactly."""
    assert set(got) == set(want), f"{what}array names differ: {sorted(set(got) ^ set(want))}"
    for name, w in want.items():
        w = np.asarray(w)
        if w.dtype.kind == "f":
            # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
            np.testing.assert_allclose(got[name], w, rtol=1e-14, atol=1e-15, err_msg=f"{what}{name}")
        else:
            np.testing.assert_array_equal(got[name], w, err_msg=f"{what}{name}")


def _is_float_pair(got, want):
    real = (int, float)
    return (isinstance(got, real) and isinstance(want, real) and not isinstance(got, bool)
            and not isinstance(want, bool) and (isinstance(got, float) or isinstance(want, float)))


def _tree_close(got, want, where="meta"):
    """Two JSON-like trees: equal key sets, lengths, strings, booleans, None and integers exactly; floats (also an
    int against a float) through assert_allclose."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), f"{where}: keys differ"
        for key in want:
            _tree_close(got[key], want[key], f"{where}.{key}")
    elif isinstance(want, (list, tuple)):
        assert isinstance(got, (list, tuple)) and len(got) == len(want), f"{where}: length differs"
        for i, (g, w) in enumerate(zip(got, want)):
            _tree_close(g, w, f"{where}[{i}]")
    elif _is_float_pair(got, want):
        # tolerance: float64 round-off of recomputed derived values; cross-platform differences are not tested here
        np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15, err_msg=where)
    else:
        assert got == want, where


@pytest.fixture
def assert_arrays_close():
    """assert_arrays_close(stored, recomputed): the data-currency comparison of two {name: array} dicts."""
    return _arrays_close


@pytest.fixture
def assert_tree_close():
    """assert_tree_close(stored, recomputed): the data-currency comparison of two JSON-like metadata trees."""
    return _tree_close
