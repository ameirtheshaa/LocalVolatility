"""Provenance and integrity guards for the figure pipeline.

Named ``prov`` (not ``provenance``) so it cannot clash with the ``provenance/`` folder that
holds the frozen snapshots next to it.  Everything here is read-only: it hashes, scans and
reports, and never writes into provenance/.

    check_snapshots()           every copied file listed in PROVENANCE.json still has its hash
    check_w0_caches()           the pinned pub3/fig*_data.npz caches still have their hash
    check_model_dirs()          the frozen model directories are byte-identical to the baseline
    check_build_env()           toolchain / font versions versus provenance/build_env.json
    static_no_training_guard()  no training or model-saving calls anywhere in the package
    assert_render_tf_free()     render/ can be imported without ever loading TensorFlow
"""
import json
import os
import platform
import re
import subprocess
import sys
import warnings
from importlib import metadata

if __package__:
    from . import manifest as M
    from .data_io import sha256
else:                                    # imported as a top-level module (PF on sys.path)
    import manifest as M
    from data_io import sha256           # noqa: F401  (re-exported: prov.sha256)

PROV_DIR = os.path.join(M.PF, "provenance")
PROVENANCE_JSON = os.path.join(PROV_DIR, "PROVENANCE.json")
BASELINE_JSON = os.path.join(PROV_DIR, "model_integrity_baseline.json")
BUILD_ENV_JSON = os.path.join(PROV_DIR, "build_env.json")

_MAX_LISTED = 25                                    # per category in an error message
_OS_CRUFT = {".DS_Store", "Thumbs.db", "desktop.ini"}

# Keras training / model-saving entry points.  (`\.save\(` alone would also hit fig.save...;
# `re.<fn>(` is excluded from the compile-call pattern.  The gradient-step name is spelled with
# a character class so that this very line does not match its own pattern.)
_TRAIN_PATTERN = (r"\.fit\(|(?<!\bre)\.compile\(|optimizers\.|apply_gradient[s]|"
                  r"model\.save\(|\.save_weights\(")
_TF_IMPORT_PATTERN = r"^\s*(?:import|from)\s+(?:tensorflow|keras)\b"


def _load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _listed(items):
    shown = "\n".join("      " + s for s in items[:_MAX_LISTED])
    if len(items) > _MAX_LISTED:
        shown += f"\n      ... and {len(items) - _MAX_LISTED} more"
    return shown


def _verify_file(path, want_sha, want_size, label, problems):
    """Append a problem string if `path` is missing or differs from the recorded hash/size."""
    if not os.path.isfile(path):
        problems.append(f"missing: {label}")
        return
    if want_size is not None and os.path.getsize(path) != want_size:
        problems.append(f"size {os.path.getsize(path)} != recorded {want_size}: {label}")
    got = sha256(path)
    if got != want_sha:
        problems.append(f"sha256 {got[:12]}.. != recorded {want_sha[:12]}..: {label}")


# ---------------------------------------------------------------- snapshots ----
def check_snapshots(provenance_json=None, root=None):
    """Re-hash every copied file (and saved patch) listed in PROVENANCE.json.

    Paths are the `copy` entries, relative to `root` (default: the paper_figures folder).
    Raises AssertionError listing every missing / resized / re-hashed file; otherwise returns
    {"files", "bytes", "patches", "sources": {name: n_files}}.
    """
    rec = _load_json(provenance_json or PROVENANCE_JSON)
    root = M.PF if root is None else root
    problems, per_source = [], {}
    n_files = n_bytes = n_patches = 0
    for name, src in rec["sources"].items():
        per_source[name] = len(src["files"])
        for f in src["files"]:
            _verify_file(os.path.join(root, f["copy"]), f["sha256"], f.get("size"),
                         f["copy"], problems)
            n_files += 1
            n_bytes += int(f.get("size") or 0)
        for kind in ("staged", "unstaged"):
            rel = src.get(f"{kind}_patch")
            if rel:
                _verify_file(os.path.join(root, rel), src[f"{kind}_patch_sha256"], None,
                             rel, problems)
                n_patches += 1
    if problems:
        raise AssertionError(f"snapshot integrity check failed ({len(problems)} problem(s) "
                             f"against {provenance_json or PROVENANCE_JSON}):\n" + _listed(problems))
    return {"files": n_files, "bytes": n_bytes, "patches": n_patches, "sources": per_source}


def check_w0_caches(provenance_json=None, root=None):
    """Re-hash the pinned caches (`w0_caches` in PROVENANCE.json; paths relative to the worktree).

    Raises AssertionError on any difference; otherwise returns {"files": n}.
    """
    rec = _load_json(provenance_json or PROVENANCE_JSON)
    root = M.W0 if root is None else root
    problems = []
    for c in rec["w0_caches"]:
        _verify_file(os.path.join(root, c["path"]), c["sha256"], c.get("size"), c["path"], problems)
    if problems:
        raise AssertionError(f"pinned-cache check failed ({len(problems)} problem(s)):\n"
                             + _listed(problems))
    return {"files": len(rec["w0_caches"])}


# ------------------------------------------------------ Dropbox placeholders ----
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_PLACEHOLDER_XATTR = "com.dropbox.placeholder"


def _has_placeholder_xattr(path):
    """True if `path` carries Dropbox's online-only placeholder xattr (macOS `xattr`)."""
    try:
        out = subprocess.run(["xattr", path], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return False                                   # no xattr tool: size check still applies
    return _PLACEHOLDER_XATTR in out.split()


def placeholder_files(root_or_paths):
    """Empty or Dropbox-placeholder files under a directory (or in a list of paths).

    An online-only Dropbox file reads as 0 bytes, so it would pass any copy-then-hash check
    trivially (source and copy both empty).  Every pipeline input must be screened with this.
    """
    if isinstance(root_or_paths, (str, os.PathLike)) and os.path.isdir(root_or_paths):
        paths = [os.path.join(b, f) for b, _, fs in os.walk(root_or_paths) for f in fs
                 if not _is_os_cruft(f)]
    else:
        paths = list(root_or_paths)
    return sorted(p for p in paths
                  if os.path.isfile(p) and (os.path.getsize(p) == 0 or _has_placeholder_xattr(p)))


def pipeline_input_paths():
    """Every upstream file the figure set is extracted from (snapshots, pinned caches, merged
    realised-figure files, synthetic quote/truth files) -- the scope of check_no_placeholders."""
    rec = _load_json(PROVENANCE_JSON)
    paths = [os.path.join(M.PF, f["copy"]) for s in rec["sources"].values() for f in s["files"]]
    paths += [os.path.join(M.W0, c["path"]) for c in rec["w0_caches"]]
    for stem in ("pubfig_realised_data.npz", "pubfig_realised_stats.json"):
        paths.append(os.path.join(M.FT, stem))
    for stem in ("fig1_stats.json", "fig2_stats.json", "fig3_stats.json"):
        paths.append(os.path.join(M.PUB3, stem))
    dv = os.path.join(M.ADV, "density_validation", "fig1_data")
    if os.path.isdir(dv):
        paths += [os.path.join(dv, f) for f in sorted(os.listdir(dv)) if f.endswith(".npz")]
    return paths


def check_no_placeholders(paths=None):
    """Raise if any pipeline input is empty or a Dropbox online-only placeholder."""
    paths = pipeline_input_paths() if paths is None else list(paths)
    missing = sorted(p for p in paths if not os.path.isfile(p))
    bad = placeholder_files([p for p in paths if os.path.isfile(p)])
    if bad or missing:
        raise AssertionError("pipeline-input screen failed:\n"
                             + (("    empty/placeholder:\n" + _listed(bad) + "\n") if bad else "")
                             + (("    missing:\n" + _listed(missing)) if missing else ""))
    return {"files": len(paths)}


# -------------------------------------------------------------- model dirs ----
def model_dir_listing(path):
    """Every file under `path`: ``[{"rel", "size", "sha256"}, ...]`` sorted by rel (posix)."""
    out = []
    for base, dirs, files in os.walk(path):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            out.append({"rel": os.path.relpath(p, path).replace(os.sep, "/"),
                        "size": os.path.getsize(p), "sha256": sha256(p)})
    return sorted(out, key=lambda r: r["rel"])


def _is_os_cruft(rel):
    name = rel.rsplit("/", 1)[-1]
    return name in _OS_CRUFT or name.startswith("._")


def _candidate_dirs(name, recorded):
    out = []
    for c in (M.MODEL_DIRS.get(name), recorded):    # env-relocatable path first, then recorded
        if c and c not in out:
            out.append(c)
    return out


def check_model_dirs(baseline_json=None):
    """Compare each frozen model directory with provenance/model_integrity_baseline.json.

    Same file set, same size and sha256 for every file, no new files (macOS / Windows folder
    cruft such as .DS_Store is reported under "ignored", not treated as new).  A directory
    that does not exist on this machine is *skipped* with a RuntimeWarning and a
    ``status == "skipped"`` entry -- it is not verified, not failed.  Raises AssertionError
    describing every difference; otherwise returns ``{name: {"status", "path", ...}}``.
    """
    base = _load_json(baseline_json or BASELINE_JSON)
    summary, problems = {}, []
    for name, rec in base["dirs"].items():
        want = {r["rel"]: r for r in rec["files"]}
        empties = [rel for rel, r in want.items() if r["size"] == 0 or r["sha256"] == EMPTY_SHA256]
        if want and len(empties) == len(want):
            # A baseline of empty files certifies nothing: it was taken from Dropbox online-only
            # placeholders (PROVENANCE_ADDENDUM D3).  It can never "pass".
            msg = (f"baseline for model dir {name!r} records only empty files ({len(empties)}) -- a "
                   f"Dropbox-placeholder baseline, SUPERSEDED (see provenance/PROVENANCE_ADDENDUM.json "
                   f"D3); verify this directory with its corrected baseline instead "
                   f"(e.g. model_integrity_fig1_hpc.json)")
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            summary[name] = {"status": "superseded", "path": rec.get("path"), "message": msg}
            continue
        cands = _candidate_dirs(name, rec.get("path"))
        path = next((c for c in cands if os.path.isdir(c)), None)
        if path is None:
            msg = (f"model dir {name!r} is not on this machine (looked in {cands}); integrity "
                   f"NOT verified -- point LV_MAIN / FWD_MODELS / FIG1_RUNS at it to check")
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            summary[name] = {"status": "skipped", "path": None, "message": msg}
            continue
        # Dropbox online-only files carry an xattr; empty files that SHOULD be non-empty are
        # caught below by the size comparison.
        placeholders = sorted(os.path.join(b, f) for b, _, fs in os.walk(path) for f in fs
                              if not _is_os_cruft(f) and _has_placeholder_xattr(os.path.join(b, f)))
        if placeholders:
            problems.append(f"model dir {name!r} ({path}) contains {len(placeholders)} empty / "
                            f"Dropbox online-only placeholder file(s); restore the real files (see "
                            f"PROVENANCE_ADDENDUM D3) before trusting it:\n" + _listed(placeholders))
            summary[name] = {"status": "FAILED", "path": path, "n_files": len(want), "ignored": []}
            continue
        have_all = {r["rel"]: r for r in model_dir_listing(path)}
        ignored = sorted(rel for rel in have_all if _is_os_cruft(rel))
        have = {rel: r for rel, r in have_all.items() if rel not in ignored}
        missing = sorted(set(want) - set(have))
        new = sorted(set(have) - set(want))
        changed = [f"{rel}  (sha256 {want[rel]['sha256'][:12]}.. -> {have[rel]['sha256'][:12]}..,"
                   f" size {want[rel]['size']} -> {have[rel]['size']})"
                   for rel in sorted(set(want) & set(have))
                   if (want[rel]["sha256"], want[rel]["size"]) != (have[rel]["sha256"], have[rel]["size"])]
        ok = not (missing or new or changed)
        summary[name] = {"status": "ok" if ok else "FAILED", "path": path,
                         "n_files": len(want), "ignored": ignored}
        if not ok:
            parts = [f"model dir {name!r} ({path}) differs from the baseline:"]
            for title, items in (("changed", changed), ("missing", missing), ("new", new)):
                if items:
                    parts.append(f"    {title} ({len(items)}):\n" + _listed(items))
            problems.append("\n".join(parts))
    if problems:
        raise AssertionError("model integrity check failed:\n" + "\n".join(problems))
    return summary


# ------------------------------------------------------------- build env ----
def check_build_env(build_env_json=None):
    """Differences between this interpreter / matplotlib fonts and provenance/build_env.json.

    Returns ``{item: (pinned, current)}`` -- empty when the toolchain is the one the pinned
    figures were built with.  Informational: it never raises (a different matplotlib or
    FreeType can change PNG / PDF bytes without anything being wrong).
    """
    import matplotlib
    pinned = _load_json(build_env_json or BUILD_ENV_JSON)

    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    current = {"python": platform.python_version(), "numpy": version("numpy"),
               "scipy": version("scipy"), "matplotlib": matplotlib.__version__}
    diffs = {k: (pinned.get(k), v) for k, v in current.items() if pinned.get(k) != v}
    fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    for fname, want in pinned.get("fonts", {}).items():
        p = os.path.join(fdir, fname)
        got = sha256(p) if os.path.isfile(p) else None
        if got != want:
            diffs[f"font:{fname}"] = (want, got)
    return diffs


# -------------------------------------------------------- static guards ----
def _py_files(root, skip_rel):
    """Yield (rel_path, abs_path) of every .py under `root`, minus the skipped sub-trees."""
    skip = {s.strip("/") for s in skip_rel}
    for base, dirs, files in os.walk(root):
        rel_base = os.path.relpath(base, root).replace(os.sep, "/")
        rel_base = "" if rel_base == "." else rel_base
        dirs[:] = sorted(d for d in dirs
                         if d not in ("__pycache__", ".git", ".pytest_cache")
                         and (rel_base + "/" + d).strip("/") not in skip)
        for f in sorted(files):
            if f.endswith(".py"):
                yield (rel_base + "/" + f).strip("/"), os.path.join(base, f)


def static_no_training_guard(root=None):
    """Lines (``"rel/path.py:LINE"``) that call a Keras training / model-saving entry point.

    Scans every .py under `root` (default: the paper_figures folder), skipping
    provenance/snapshots/ (frozen copies of other worktrees) and tests/.  An empty list means
    the package never trains, compiles or saves a model.
    """
    root = M.PF if root is None else root
    hits = []
    for rel, path in _py_files(root, skip_rel=("provenance/snapshots", "tests")):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                if re.search(_TRAIN_PATTERN, line):
                    hits.append(f"{rel}:{lineno}")
    return hits


_CHILD = """\
import importlib, json, sys
sys.path.insert(0, {root!r})
tf_after = {{}}
for name in {mods!r}:
    importlib.import_module(name)
    tf_after[name] = "tensorflow" in sys.modules
print("RESULT:" + json.dumps({{"tf_after": tf_after, "tensorflow_imported": "tensorflow" in sys.modules}}))
"""


def assert_render_tf_free(package="paper_figures", root=None):
    """Import every render module in a fresh interpreter and require that TensorFlow stays out.

    The child runs in isolated mode (-I) and imports `package`, its manifest / style /
    data_io modules (those that exist), `package.render` and every module below render/;
    afterwards "tensorflow" must not be in sys.modules.  A static scan of render/*.py also
    rejects import statements for tensorflow or keras, which would hide inside a function
    body and so escape the import-time check.  `root` is the directory that contains the
    package (default: Synthetic_Data_Tensorflow_Advanced).  Returns
    ``{"modules": [...], "tensorflow_imported": False}``; raises AssertionError otherwise.
    """
    root = M.ADV if root is None else root
    pkg_dir = os.path.join(root, package)
    render_dir = os.path.join(pkg_dir, "render")
    mods = [package]
    mods += [f"{package}.{m}" for m in ("manifest", "style", "data_io")
             if os.path.isfile(os.path.join(pkg_dir, m + ".py"))]
    mods.append(f"{package}.render")
    for base, dirs, files in os.walk(render_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        rel = os.path.relpath(base, render_dir)
        parts = [] if rel == "." else rel.split(os.sep)
        if parts and "__init__.py" not in files:        # a plain folder, not a package
            dirs[:] = []
            continue
        dotted = ".".join([package, "render", *parts])
        if parts:
            mods.append(dotted)
        mods += [f"{dotted}.{f[:-3]}" for f in sorted(files)
                 if f.endswith(".py") and f != "__init__.py"]

    proc = subprocess.run([sys.executable, "-I", "-c", _CHILD.format(root=root, mods=mods)],
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError("importing the render modules failed:\n" + proc.stderr[-2000:])
    line = next((s for s in proc.stdout.splitlines() if s.startswith("RESULT:")), None)
    if line is None:
        raise AssertionError("no result from the import probe:\n" + proc.stdout[-500:])
    result = json.loads(line[len("RESULT:"):])
    if result["tensorflow_imported"]:
        culprit = next((m for m in mods if result["tf_after"].get(m)), mods[-1])
        raise AssertionError(f"TensorFlow was imported (first seen after importing {culprit!r}); "
                             f"render/ must be TensorFlow-free")

    static = []
    for rel, path in _py_files(render_dir, skip_rel=()):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            static += [f"render/{rel}:{n}" for n, s in enumerate(fh, 1)
                       if re.match(_TF_IMPORT_PATTERN, s)]
    if static:
        raise AssertionError("render/ contains tensorflow / keras import statements: "
                             + ", ".join(static))
    return {"modules": mods, "tensorflow_imported": False}
