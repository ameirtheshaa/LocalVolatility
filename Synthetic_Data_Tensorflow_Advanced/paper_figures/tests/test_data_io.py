"""paper_figures.data_io: byte-deterministic npz + json cache."""
import hashlib
import json
import zipfile

import numpy as np
import pytest

from paper_figures import data_io as D
from paper_figures import manifest as M


# archive: every test works in tmp_path
pytestmark = pytest.mark.archive


def _payload():
    rng = np.random.default_rng(7)
    f = rng.normal(size=(4, 5))
    f[1, 2] = np.nan
    arrays = {"k": np.linspace(3600., 10000., 11), "f": f, "n": np.arange(7, dtype=np.int64),
              "flag": np.array([True, False]), "label": np.array(["a", "bc"]),
              "scalar": np.float64(3.5), "empty": np.zeros((0, 3))}
    meta = {"b": np.float64(2.5), "a": [np.int64(1), np.float32(0.5), (2, 3)],
            "nan": float("nan"), "np_nan": np.float64("nan"), "tau": 0.373,
            "nested": {"z": 1, "y": np.bool_(True), "arr": np.array([1.5, np.nan])},
            "text": "caf\u00e9", "none": None}
    return arrays, meta


_NORMALISED_META = {"a": [1, 0.5, [2, 3]], "b": 2.5, "nan": None, "nested": {"arr": [1.5, None],
                    "y": True, "z": 1}, "none": None, "np_nan": None, "tau": 0.373, "text": "caf\u00e9"}


def _bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def test_identical_inputs_give_byte_identical_files(tmp_path):
    arrays, meta = _payload()
    a = D.save_data("fig", arrays, meta, data_dir=tmp_path / "a")
    b = D.save_data("fig", arrays, meta, data_dir=tmp_path / "b")
    assert _bytes(a[0]) == _bytes(b[0])
    assert _bytes(a[1]) == _bytes(b[1])
    again = D.save_data("fig", arrays, meta, data_dir=tmp_path / "a")           # overwrite in place
    assert D.sha256(again[0]) == D.sha256(b[0]) and D.sha256(again[1]) == D.sha256(b[1])


def test_insertion_order_and_memory_layout_do_not_matter(tmp_path):
    arrays, meta = _payload()
    shuffled = dict(reversed(list(arrays.items())))
    fortran = dict(arrays, f=np.asfortranarray(arrays["f"]))                      # same values, F order
    big_endian = dict(arrays, k=arrays["k"].astype(">f8"))                        # same values, other byte order
    base = D.save_data("fig", arrays, meta, data_dir=tmp_path / "base")[0]
    for name, variant in (("shuffled", shuffled), ("fortran", fortran), ("big_endian", big_endian)):
        other = D.save_data("fig", variant, dict(reversed(list(meta.items()))), data_dir=tmp_path / name)[0]
        assert _bytes(other) == _bytes(base), name


def test_zip_members_are_sorted_fixed_date_and_deflated(tmp_path):
    arrays, meta = _payload()
    npz, _ = D.save_data("fig", arrays, meta, data_dir=tmp_path)
    with zipfile.ZipFile(npz) as zf:
        infos = zf.infolist()
        assert [i.filename for i in infos] == [f"{k}.npy" for k in sorted(arrays)]
        for i in infos:
            assert i.date_time == (1980, 1, 1, 0, 0, 0)
            assert i.compress_type == zipfile.ZIP_DEFLATED
            assert i.create_system == 3
        assert zf.testzip() is None


def test_numpy_reads_the_file_and_roundtrip_is_exact(tmp_path):
    arrays, meta = _payload()
    D.save_data("fig", arrays, meta, data_dir=tmp_path)
    with np.load(tmp_path / "fig.npz", allow_pickle=False) as z:                  # plain numpy can read it
        assert sorted(z.files) == sorted(arrays)
    got_arrays, got_meta = D.load_data("fig", data_dir=tmp_path)
    assert sorted(got_arrays) == sorted(arrays)
    for name, want in arrays.items():
        want = np.asarray(want)
        assert got_arrays[name].dtype == want.dtype and got_arrays[name].shape == want.shape, name
        np.testing.assert_array_equal(got_arrays[name], want)                    # NaN == NaN here
    assert got_arrays["scalar"].ndim == 0 and got_arrays["empty"].shape == (0, 3)
    assert got_meta == _NORMALISED_META


def test_json_text_is_canonical(tmp_path):
    arrays, meta = _payload()
    _, js = D.save_data("fig", arrays, meta, data_dir=tmp_path)
    text = _bytes(js).decode("utf-8")
    assert text == json.dumps(_NORMALISED_META, sort_keys=True, indent=2) + "\n"
    assert "NaN" not in text and "Infinity" not in text
    assert text.index('"a"') < text.index('"b"') < text.index('"nan"')              # sorted keys


def test_float_keys_become_strings(tmp_path):
    D.save_data("k", {}, {"by_tau": {0.373: 1, np.float64(0.2): 2}, 5: "five"}, data_dir=tmp_path)
    _, meta = D.load_data("k", data_dir=tmp_path)
    assert meta == {"by_tau": {"0.373": 1, "0.2": 2}, "5": "five"}


def test_default_directory_is_manifest_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DATA_DIR", str(tmp_path / "data"))
    npz, js = D.save_data("fig", {"x": [1, 2, 3]}, {"n": 3})
    assert npz == str(tmp_path / "data" / "fig.npz") and js == str(tmp_path / "data" / "fig.json")
    arrays, meta = D.load_data("fig")
    np.testing.assert_array_equal(arrays["x"], [1, 2, 3])
    assert meta == {"n": 3}


def test_no_temporary_files_are_left_behind(tmp_path):
    D.save_data("fig", {"x": [1.0]}, {}, data_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fig.json", "fig.npz"]


@pytest.mark.parametrize("key", ["", "../evil", "a/b", ".hidden", "sp ace", "a\\b", None, 3])
def test_bad_keys_are_rejected(key, tmp_path):
    with pytest.raises(ValueError):
        D.save_data(key, {}, {}, data_dir=tmp_path)


def test_bad_arrays_and_meta_are_rejected_before_anything_is_written(tmp_path):
    with pytest.raises(TypeError):
        D.save_data("fig", {"o": np.array([object()])}, {}, data_dir=tmp_path)
    with pytest.raises(ValueError):
        D.save_data("fig", {"a/b": [1]}, {}, data_dir=tmp_path)
    with pytest.raises(ValueError, match="infinite"):
        D.save_data("fig", {"x": [1]}, {"hi": float("inf")}, data_dir=tmp_path)
    with pytest.raises(ValueError, match="infinite"):
        D.save_data("fig", {"x": [1]}, {"deep": {"l": [np.float64("-inf")]}}, data_dir=tmp_path)
    with pytest.raises(TypeError):
        D.save_data("fig", {"x": [1]}, {"s": {1, 2}}, data_dir=tmp_path)
    with pytest.raises(TypeError):
        D.save_data("fig", [1, 2], {}, data_dir=tmp_path)
    assert not list(tmp_path.iterdir())                                           # nothing half-written


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "blob.bin"
    blob = bytes(range(256)) * 5000                                               # 1.28 MB: more than one 1 MiB read
    p.write_bytes(blob)
    assert D.sha256(p) == hashlib.sha256(blob).hexdigest()
    (tmp_path / "empty").write_bytes(b"")
    assert D.sha256(tmp_path / "empty") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
