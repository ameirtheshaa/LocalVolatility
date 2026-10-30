"""paper_figures.prov: integrity checks pass on the real provenance data, and fail on tampering."""
import json
import os
import shutil
import warnings

import pytest

from paper_figures import data_io as D
from paper_figures import manifest as M
from paper_figures import prov as P


# Archive split: marked are the tests that check the package's own snapshots, build environment and
# source, and the tmp_path fixtures of the snapshot / placeholder checks.  check_w0_caches() and
# check_no_placeholders() without arguments read repository paths, and every call of
# check_model_dirs() / model_dir_listing() is a model check (model directories, FIG1_RUNS): all unmarked.


def _write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# ===================================================== real provenance data ====
@pytest.mark.archive
def test_check_snapshots_passes():
    with open(P.PROVENANCE_JSON, encoding="utf-8") as fh:
        rec = json.load(fh)
    summary = P.check_snapshots()
    assert summary["sources"] == {k: len(v["files"]) for k, v in rec["sources"].items()}
    assert summary["files"] == sum(summary["sources"].values()) > 0
    assert summary["patches"] == 2 * len(rec["sources"]) and summary["bytes"] > 0


def test_check_w0_caches_passes():
    with open(P.PROVENANCE_JSON, encoding="utf-8") as fh:
        n = len(json.load(fh)["w0_caches"])
    assert n > 0 and P.check_w0_caches() == {"files": n}


def test_check_model_dirs_passes_or_skips():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = P.check_model_dirs()                      # raises AssertionError on any difference
    assert set(summary) == {"nbexpk7", "fig1_noise_sweep"}
    # the original fig1_noise_sweep baseline hashed Dropbox placeholders (PROVENANCE_ADDENDUM D3):
    # it must report "superseded", never "ok"
    assert summary["fig1_noise_sweep"]["status"] == "superseded"
    summary = {k: v for k, v in summary.items() if k != "fig1_noise_sweep"}
    assert {v["status"] for v in summary.values()} <= {"ok", "skipped"}
    skipped = sorted(k for k, v in summary.items() if v["status"] == "skipped")
    for name in skipped:                                    # a skip is never silent
        assert any(name in str(w.message) for w in caught), name
    if len(skipped) == len(summary):
        pytest.skip("no frozen model directory exists on this machine: " + ", ".join(skipped))
    for v in summary.values():
        if v["status"] == "ok":
            assert os.path.isdir(v["path"]) and v["n_files"] > 0


@pytest.mark.archive
def test_check_build_env_reports_differences_instead_of_raising():
    diffs = P.check_build_env()
    assert isinstance(diffs, dict)
    if diffs:
        pytest.skip(f"toolchain differs from provenance/build_env.json (figure bytes may differ): {diffs}")


@pytest.mark.archive
def test_static_guard_finds_nothing_in_the_package():
    assert P.static_no_training_guard() == []


@pytest.mark.archive
def test_assert_render_tf_free_passes_on_the_package():
    result = P.assert_render_tf_free()
    assert result["tensorflow_imported"] is False
    for name in ("paper_figures", "paper_figures.manifest", "paper_figures.style",
                 "paper_figures.data_io", "paper_figures.render"):
        assert name in result["modules"]


# ================================================================ snapshots ====
def _snapshot_fixture(tmp_path):
    root = tmp_path / "root"
    a = _write(root / "snap" / "a.txt", "hello")
    b = _write(root / "snap" / "b.txt", "world!")
    staged = _write(root / "patches" / "s.patch", "staged")
    unstaged = _write(root / "patches" / "u.patch", "")
    rec = {"sources": {"S": {
        "files": [{"copy": "snap/a.txt", "sha256": D.sha256(a), "size": 5},
                  {"copy": "snap/b.txt", "sha256": D.sha256(b), "size": 6}],
        "staged_patch": "patches/s.patch", "staged_patch_sha256": D.sha256(staged),
        "unstaged_patch": "patches/u.patch", "unstaged_patch_sha256": D.sha256(unstaged)}},
        "w0_caches": [{"path": "snap/a.txt", "sha256": D.sha256(a), "size": 5}]}
    pj = tmp_path / "PROVENANCE.json"
    pj.write_text(json.dumps(rec))
    return root, str(pj)


@pytest.mark.archive
def test_check_snapshots_accepts_an_untouched_tree(tmp_path):
    root, pj = _snapshot_fixture(tmp_path)
    assert P.check_snapshots(pj, root) == {"files": 2, "bytes": 11, "patches": 2, "sources": {"S": 2}}
    assert P.check_w0_caches(pj, root) == {"files": 1}


@pytest.mark.parametrize("damage,expected", [
    (lambda r: (r / "snap" / "a.txt").write_text("jello"), r"sha256 .*snap/a\.txt"),     # same size
    (lambda r: (r / "snap" / "b.txt").write_text("world"), r"size 5 != recorded 6.*snap/b\.txt"),
    (lambda r: (r / "snap" / "b.txt").unlink(), r"missing: snap/b\.txt"),
    (lambda r: (r / "patches" / "s.patch").write_text("tampered"), r"sha256 .*patches/s\.patch"),
    (lambda r: (r / "patches" / "u.patch").unlink(), r"missing: patches/u\.patch"),
])
@pytest.mark.archive
def test_check_snapshots_detects_tampering(tmp_path, damage, expected):
    root, pj = _snapshot_fixture(tmp_path)
    damage(root)
    with pytest.raises(AssertionError, match=expected):
        P.check_snapshots(pj, root)


@pytest.mark.archive
def test_check_w0_caches_detects_tampering(tmp_path):
    root, pj = _snapshot_fixture(tmp_path)
    (root / "snap" / "a.txt").write_text("jello")
    with pytest.raises(AssertionError, match=r"snap/a\.txt"):
        P.check_w0_caches(pj, root)


# =============================================================== model dirs ====
def _model_fixture(tmp_path):
    d = tmp_path / "models" / "run1"
    _write(d / "NN.keras", "model-bytes")
    _write(d / "sub" / "metadata.json", "{}")
    _write(d / "empty.npz", "")
    bj = tmp_path / "baseline.json"
    bj.write_text(json.dumps({"dirs": {"run1": {"path": str(d), "files": P.model_dir_listing(str(d))}}}))
    return d, str(bj)


def test_model_dir_listing_is_sorted_posix_with_hashes(tmp_path):
    d, _ = _model_fixture(tmp_path)
    listing = P.model_dir_listing(str(d))
    assert [r["rel"] for r in listing] == ["NN.keras", "empty.npz", "sub/metadata.json"]
    assert listing[0] == {"rel": "NN.keras", "size": 11, "sha256": D.sha256(d / "NN.keras")}
    assert listing[1]["size"] == 0
    assert listing[1]["sha256"] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_check_model_dirs_accepts_an_untouched_directory(tmp_path):
    d, bj = _model_fixture(tmp_path)
    assert P.check_model_dirs(bj) == {"run1": {"status": "ok", "path": str(d), "n_files": 3, "ignored": []}}


@pytest.mark.parametrize("damage,expected", [
    (lambda d: (d / "NN.keras").write_text("model-bytez"), r"(?s)changed \(1\).*NN\.keras"),    # same size
    (lambda d: (d / "NN.keras").write_text("model"), r"(?s)changed \(1\).*size 11 -> 5"),
    (lambda d: (d / "sub" / "metadata.json").unlink(), r"(?s)missing \(1\).*sub/metadata\.json"),
    (lambda d: _write(d / "NN_final.keras", "x"), r"(?s)new \(1\).*NN_final\.keras"),
    (lambda d: _write(d / "sub" / "deep" / "x.npz", "x"), r"(?s)new \(1\).*sub/deep/x\.npz"),
])
def test_check_model_dirs_detects_every_kind_of_difference(tmp_path, damage, expected):
    d, bj = _model_fixture(tmp_path)
    damage(d)
    with pytest.raises(AssertionError, match=expected):
        P.check_model_dirs(bj)


def test_check_model_dirs_ignores_os_folder_cruft_but_reports_it(tmp_path):
    d, bj = _model_fixture(tmp_path)
    _write(d / ".DS_Store", "x")
    _write(d / "sub" / "._metadata.json", "x")
    summary = P.check_model_dirs(bj)
    assert summary["run1"]["status"] == "ok"
    assert summary["run1"]["ignored"] == [".DS_Store", "sub/._metadata.json"]


def test_check_model_dirs_skips_an_absent_directory_with_a_warning(tmp_path):
    bj = tmp_path / "baseline.json"
    bj.write_text(json.dumps({"dirs": {"ghost": {"path": str(tmp_path / "nowhere"), "files": []}}}))
    with pytest.warns(RuntimeWarning, match="ghost"):
        summary = P.check_model_dirs(str(bj))
    assert summary["ghost"]["status"] == "skipped" and summary["ghost"]["path"] is None
    assert "NOT verified" in summary["ghost"]["message"]


def test_check_model_dirs_follows_the_environment_relocation(tmp_path, monkeypatch):
    d, bj = _model_fixture(tmp_path)
    moved = tmp_path / "elsewhere" / "run1"
    shutil.copytree(d, moved)
    shutil.rmtree(d)                                        # recorded path is gone
    monkeypatch.setitem(M.MODEL_DIRS, "run1", str(moved))   # what FWD_MODELS / FIG1_RUNS do
    summary = P.check_model_dirs(bj)
    assert summary["run1"]["status"] == "ok" and summary["run1"]["path"] == str(moved)


# ====================================================== static training guard ====
@pytest.mark.archive
def test_static_guard_flags_training_calls_and_nothing_else(tmp_path):
    root = tmp_path / "pkg"
    _write(root / "extract" / "bad_compile.py", "net.compile(optimizer='adam')\n")
    _write(root / "extract" / "bad_fit.py", "x = 1\nhist = model.fit(X, y)\n")
    _write(root / "extract" / "bad_grad.py", "opt.apply_gradients(zip(g, v))\n")
    _write(root / "extract" / "bad_opt.py", "import tensorflow as tf\nopt = tf.keras.optimizers.Adam()\n")
    _write(root / "render" / "bad_save.py", "model.save('m.keras')\nnet.save_weights('w.h5')\n")
    _write(root / "render" / "tests" / "nested.py", "model.fit(x)\n")           # only top-level tests/ is skipped
    # none of these is a training call
    _write(root / "render" / "ok.py", "\n".join([
        "import re", "p = re.compile('x')", "fig.savefig('a.pdf')", "S.save(fig, 'x')",
        "fig.save_it()", "df.fitness = 1", "prefit(x)", "np.polyfit(x, y, 1)", ""]))
    # skipped sub-trees
    _write(root / "tests" / "t.py", "model.fit(x)\n")
    _write(root / "provenance" / "snapshots" / "W" / "s.py", "model.fit(x)\n")
    _write(root / "provenance" / "snapshot_sources.py", "ok = 1\n")             # the rest of provenance/ is scanned
    expected = ["extract/bad_compile.py:1", "extract/bad_fit.py:2", "extract/bad_grad.py:1",
                "extract/bad_opt.py:2", "render/bad_save.py:1", "render/bad_save.py:2",
                "render/tests/nested.py:1"]
    assert sorted(P.static_no_training_guard(str(root))) == expected
    _write(root / "provenance" / "oops.py", "m.fit(x)\n")
    assert "provenance/oops.py:1" in P.static_no_training_guard(str(root))


# ============================================================ render TF-free ====
def _fake_package(tmp_path, render_modules, name="fakepkg"):
    pkg = tmp_path / name
    _write(pkg / "__init__.py")
    _write(pkg / "render" / "__init__.py")
    for rel, src in render_modules.items():
        _write(pkg / "render" / rel, src)
    return name, str(tmp_path)


@pytest.mark.archive
def test_render_check_imports_every_module_including_subpackages(tmp_path):
    name, root = _fake_package(tmp_path, {"clean.py": "import json\n", "sub/__init__.py": "",
                                          "sub/inner.py": "import math\n"})
    result = P.assert_render_tf_free(name, root)
    assert result["tensorflow_imported"] is False
    assert set(result["modules"]) == {"fakepkg", "fakepkg.render", "fakepkg.render.clean",
                                      "fakepkg.render.sub", "fakepkg.render.sub.inner"}


@pytest.mark.archive
def test_render_check_catches_tensorflow_in_sys_modules(tmp_path):
    name, root = _fake_package(tmp_path, {
        "a_clean.py": "import json\n",
        "b_leaky.py": "import sys, types\nsys.modules.setdefault('tensorflow', types.ModuleType('tensorflow'))\n"})
    with pytest.raises(AssertionError, match=r"TensorFlow was imported.*fakepkg\.render\.b_leaky"):
        P.assert_render_tf_free(name, root)


@pytest.mark.archive
def test_render_check_catches_a_hidden_tensorflow_import(tmp_path):
    name, root = _fake_package(tmp_path, {"lazy.py": "def f():\n    import tensorflow as tf\n    return tf\n"})
    with pytest.raises(AssertionError, match=r"tensorflow / keras import statements: render/lazy\.py:2"):
        P.assert_render_tf_free(name, root)


@pytest.mark.archive
def test_render_check_reports_modules_that_do_not_import(tmp_path):
    name, root = _fake_package(tmp_path, {"broken.py": "raise RuntimeError('boom')\n"})
    with pytest.raises(AssertionError, match="(?s)importing the render modules failed.*boom"):
        P.assert_render_tf_free(name, root)


# ============================================ Dropbox placeholders (D3) ====
def test_pipeline_inputs_contain_no_empty_or_placeholder_files():
    # 38 snapshot copies + 3 pinned caches + 2 merged realised files + 3 stats + synthetic quotes/truth
    assert P.check_no_placeholders()["files"] >= 50


@pytest.mark.archive
def test_placeholder_screen_catches_empty_files(tmp_path):
    good = _write(tmp_path / "a.npz", "data")
    empty = _write(tmp_path / "b.npz", "")
    assert P.placeholder_files([str(good), str(empty)]) == [str(empty)]
    with pytest.raises(AssertionError, match="empty/placeholder"):
        P.check_no_placeholders([str(good), str(empty)])


def test_an_all_empty_baseline_is_superseded_never_ok(tmp_path):
    d = tmp_path / "run"
    _write(d / "NN.keras", "")
    bj = tmp_path / "b.json"
    bj.write_text(json.dumps({"dirs": {"run": {"path": str(d), "files": [
        {"rel": "NN.keras", "size": 0, "sha256": P.EMPTY_SHA256}]}}}))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert P.check_model_dirs(str(bj))["run"]["status"] == "superseded"


def test_fig1_models_match_the_corrected_hpc_baseline():
    bj = os.path.join(M.PF, "provenance", "model_integrity_fig1_hpc.json")
    rec = json.load(open(bj))["dirs"]["fig1_noise_sweep"]
    assert len(rec["files"]) == 56 and all(r["size"] > 0 for r in rec["files"])
    if not (os.environ.get("FIG1_RUNS") and os.path.isdir(os.environ["FIG1_RUNS"])):
        pytest.skip("FIG1_RUNS not set to a local copy of the HPC models (session-local cache)")
    assert P.check_model_dirs(bj)["fig1_noise_sweep"]["status"] == "ok"
