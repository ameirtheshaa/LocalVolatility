"""Deterministic on-disk cache between the extract and render stages.

``save_data(key, arrays, meta)`` writes ``<data_dir>/<key>.npz`` (numeric arrays) and
``<data_dir>/<key>.json`` (metadata).  For identical inputs both files are byte-identical
from run to run (same Python / numpy / zlib build):

* the npz is written member by member with ``zipfile`` -- sorted names, a fixed 1980-01-01
  timestamp, a fixed "created on Unix" flag, deflate -- instead of ``np.savez``, which stamps
  the current time into every member header;
* arrays are stored C-contiguous and native-endian, so memory layout never leaks into the file;
* the JSON has sorted keys, NaN stored as null, no NaN / Infinity tokens, numpy scalars
  converted to Python scalars, and a trailing newline.

Files are written to a temporary name and renamed into place, so an interrupted write never
leaves a half-written cache behind.
"""
import hashlib
import json
import math
import os
import re
import zipfile

import numpy as np

if __package__:
    from . import manifest as M
else:                                   # imported as a top-level module (PF on sys.path)
    import manifest as M

_ZIP_DATE = (1980, 1, 1, 0, 0, 0)       # earliest timestamp a zip entry can carry
_KEY_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.\-]*"


def sha256(path):
    """Hex SHA-256 of the file at `path` (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_paths(key, data_dir=None):
    """(npz_path, json_path) for `key`; `data_dir` defaults to manifest.DATA_DIR."""
    if not isinstance(key, str) or re.fullmatch(_KEY_PATTERN, key) is None:
        raise ValueError(f"data key {key!r} must match {_KEY_PATTERN} (it becomes a file name)")
    d = M.DATA_DIR if data_dir is None else os.fspath(data_dir)
    return os.path.join(d, key + ".npz"), os.path.join(d, key + ".json")


# ------------------------------------------------------------------- arrays ----
def _canonical_array(name, value):
    if not isinstance(name, str) or not name or any(c in name for c in "/\\\0"):
        raise ValueError(f"array name {name!r} must be a non-empty string without path separators")
    arr = np.asarray(value, order="C")          # C-contiguous; keeps 0-d arrays 0-d
    if arr.dtype.hasobject:
        raise TypeError(f"array {name!r}: object arrays are not allowed (pickle-free cache)")
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    return arr


def _write_npz(path, arrays):
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3              # zipfile would otherwise record the host OS
            info.external_attr = 0o644 << 16
            with zf.open(info, "w", force_zip64=True) as member:    # same as np.savez
                np.lib.format.write_array(member, arrays[name], allow_pickle=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------- json ----
def _key_to_str(k, where):
    if isinstance(k, np.generic):
        k = k.item()
    if isinstance(k, str):
        return k
    if isinstance(k, bool):
        return "true" if k else "false"
    if isinstance(k, int):
        return str(int(k))
    if isinstance(k, float) and math.isfinite(k):
        return repr(float(k))
    raise TypeError(f"{where}: dict key {k!r} must be a str, an int or a finite float")


def _jsonable(obj, where):
    """Plain-Python, JSON-safe copy of `obj`: numpy -> Python, NaN -> None, +-inf -> error."""
    if isinstance(obj, np.generic):             # first: np.float64 subclasses float, np.str_ str
        return _jsonable(obj.item(), where)
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            raise ValueError(f"{where}: an infinite value cannot be stored in the JSON "
                             f"metadata (store it as an array or as a string)")
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist(), where)
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ks = _key_to_str(k, where)
            if ks in out:
                raise ValueError(f"{where}: duplicate key {ks!r} after conversion to str")
            out[ks] = _jsonable(v, f"{where}[{ks!r}]")
        return out
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v, f"{where}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"{where}: {type(obj).__name__} is not JSON-serialisable")


def _json_text(meta):
    clean = _jsonable({} if meta is None else meta, "meta")
    if not isinstance(clean, dict):
        raise TypeError("meta must be a dict")
    return json.dumps(clean, sort_keys=True, indent=2, allow_nan=False) + "\n"


# ---------------------------------------------------------------- public API ----
def save_data(key, arrays, meta, data_dir=None):
    """Write ``<key>.npz`` + ``<key>.json`` byte-deterministically; return (npz, json) paths.

    arrays: {name: array-like} (no object dtype); meta: JSON-able dict (numpy scalars and
    arrays allowed, NaN becomes null, +-inf raises).  `data_dir` defaults to manifest.DATA_DIR.
    """
    npz_path, json_path = data_paths(key, data_dir)
    if not isinstance(arrays, dict):
        raise TypeError("arrays must be a dict {name: array}")
    canon = {name: _canonical_array(name, v) for name, v in arrays.items()}
    text = _json_text(meta)                     # validate everything before touching the disk
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    _write_npz(npz_path, canon)
    tmp = json_path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(text.encode("utf-8"))
    os.replace(tmp, json_path)
    return npz_path, json_path


def load_data(key, data_dir=None):
    """Read what save_data wrote: ``(arrays: {name: ndarray}, meta: dict)``."""
    npz_path, json_path = data_paths(key, data_dir)
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    with open(json_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return arrays, meta
