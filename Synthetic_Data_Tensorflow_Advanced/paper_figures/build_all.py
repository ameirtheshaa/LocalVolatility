"""One-command build of the journal figure set: Main Figures 1-6 and Appendix Figures A1-A2, and the
supplementary Figure S1 (manifest.SUPPLEMENTARY).

    python -m paper_figures.build_all             # render 8 figures + S1, numbers, booklet, gray proofs, FIGURES.md
    python -m paper_figures.build_all --extract   # first re-run the stage-1 extractors (frozen models needed)
    python -m paper_figures.build_all --check     # build twice into temp copies and compare sha256
    python -m paper_figures.build_all --dry-run   # print the commands, run nothing

(run from Synthetic_Data_Tensorflow_Advanced).  Steps, in order, each timed:

    extract     python -m paper_figures.extract.<key>   only with --extract; refuses clearly if the frozen
                models are missing: F1 needs nbexpk7 (FWD_MODELS), A1 needs the restored synthetic runs
                (FIG1_RUNS, restored from the HPC and verified against provenance/model_integrity_fig1_hpc.json);
                F6 reads data/realised.npz only and is extracted after F5, which writes that file
    render      python -m paper_figures.render.<key>    the 8 figures -> out/pdf, out/png (parallel); S1 is written by
                                                        render.realised together with Figure 5 and is checked as well
    numbers     make_numbers.py                         -> out/paper_numbers.{tex,json}
    booklet     pdflatex x2 (SOURCE_DATE_EPOCH=0, TZ=UTC, LC_ALL=C, built in a temp dir)
                                                        -> out/forward_density_figures.pdf
    gray        pdftoppm -gray -r 150                   -> out/gray/<out_stem>.png (the 8 figures and S1)
    figures_md  make_figures_md.py                      -> FIGURES.md

Nothing here trains, compiles or saves a model.  The render step re-draws the figures from data/ only; the
byte hashes of out/pdf and out/png before and after are compared and any difference is reported.

--check copies the package twice (out/ excluded), runs the build in each copy and compares the sha256 of
out/pdf, out/png, out/gray, data, the booklet (and the other generated files) between the copies and with the
repository; the PDF, PNG and gray proof of every figure of the manifest, S1 included, must exist in both copies.
If a PDF differs it also compares the extracted text (pdftotext) and the page sizes (pdfinfo).

Exit status: 0 success, 1 failure or non-identical --check, 2 --extract refused (models missing).
"""
import argparse
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import manifest as M
else:                                        # run as a script: make `paper_figures` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from paper_figures import manifest as M  # noqa: E402

KEYS = [f["key"] for f in M.FIGURES]
STEMS = {f["key"]: f["out_stem"] for f in M.FIGURES}
# Supplementary figures (S1) sit outside the numbered sequence: KEYS stays the eight main and appendix figures, so no
# extractor or render command is added for them (render.realised writes S1 together with Figure 5).  The render check,
# the grayscale proofs and the --check comparison cover them through these two names.
SUPP_KEYS = [f["key"] for f in M.SUPPLEMENTARY]
SUPP_STEMS = {f["key"]: f["out_stem"] for f in M.SUPPLEMENTARY}
ALL_STEMS = {**STEMS, **SUPP_STEMS}                 # out_stem of every figure that has a PDF, a PNG and a gray proof
BOOKLET_STEM = "forward_density_figures"
ALL_STEPS = ("extract", "render", "numbers", "booklet", "gray", "figures_md")


class BuildError(Exception):
    """A step failed (the message has the tail of the tool output)."""


class Refusal(Exception):
    """--extract was asked for but a frozen model is missing or altered."""


# ------------------------------------------------------------------------------ helpers ----
class Tree:
    """The paths of one copy of the package (the repository, or a temp copy for --check)."""

    def __init__(self, adv):
        self.adv = adv
        self.pf = os.path.join(adv, "paper_figures")
        self.out = os.path.join(self.pf, "out")
        self.pdf = os.path.join(self.out, "pdf")
        self.png = os.path.join(self.out, "png")
        self.gray = os.path.join(self.out, "gray")
        self.data = os.path.join(self.pf, "data")
        self.booklet_pdf = os.path.join(self.out, BOOKLET_STEM + ".pdf")


def build_env(extra=None):
    """Deterministic environment for every child process."""
    env = dict(os.environ)
    env.update(SOURCE_DATE_EPOCH="0", TZ="UTC", LC_ALL="C", PYTHONHASHSEED="0",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    if extra:
        env.update(extra)
    return env


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_dir(path, suffixes=None):
    """{file name: sha256} of the regular files directly inside `path` (missing dir: {})."""
    if not os.path.isdir(path):
        return {}
    return {f: sha256(os.path.join(path, f)) for f in sorted(os.listdir(path))
            if os.path.isfile(os.path.join(path, f)) and (suffixes is None or f.endswith(suffixes))}


def run(cmd, cwd, env=None, what=None, dry=False, tail=1800):
    """Run a command; BuildError (with the output tail) on a non-zero exit status."""
    shown = " ".join(cmd)
    if dry:
        print(f"    [dry-run] (cd {cwd}) {shown}")
        return ""
    proc = subprocess.run(cmd, cwd=cwd, env=env or build_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        out = (proc.stdout or "") + (proc.stderr or "")
        raise BuildError(f"{what or shown} failed (exit {proc.returncode}):\n{out[-tail:]}")
    return (proc.stdout or "") + (proc.stderr or "")


def which(tool):
    p = shutil.which(tool)
    if p is None:
        raise BuildError(f"required tool {tool!r} not found on PATH")
    return p


# ------------------------------------------------------------------------------- extract ----
def _short(text, lines=5):
    """First `lines` lines of a long message, with a count of the rest."""
    rows = text.strip().splitlines()
    return "\n".join(rows[:lines]) + (f"\n      ... ({len(rows) - lines} more lines)" if len(rows) > lines else "")


def preflight_models():
    """Raise Refusal unless the frozen models of Figures 1 and A1 are present and unaltered."""
    problems = []
    sys.path.insert(0, M.ADV)
    from paper_figures import prov                     # noqa: PLC0415 (lazy: not needed without --extract)
    import warnings

    def verify(baseline, name, hint):
        where = M.MODEL_DIRS[name]
        if not os.path.isdir(where):
            problems.append(f"{name}: {where!r} does not exist.\n      {hint}")
            return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                summary = prov.check_model_dirs(baseline)
            except AssertionError as exc:
                problems.append(f"{name}: {_short(str(exc))}\n      {hint}")
                return
        status = summary.get(name, {}).get("status")
        if status != "ok":
            why = "; ".join(str(w.message) for w in caught if name in str(w.message)) or f"status {status!r}"
            problems.append(f"{name}: {_short(why)}\n      {hint}")

    verify(None, "nbexpk7",
           "F1 needs the frozen DAX network nbexpk7: set FWD_MODELS to the folder that contains nbexpk7/ "
           "(default <main checkout>/Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/dax_expk/models).")
    fig1 = os.path.join(prov.PROV_DIR, "model_integrity_fig1_hpc.json")
    verify(fig1, "fig1_noise_sweep",
           "A1 needs the restored synthetic runs: set FIG1_RUNS to a copy of the HPC folder "
           "~/LocalVolatility-experiments/density_sweep_20260924/runs (NTU HPC), verified against "
           "provenance/model_integrity_fig1_hpc.json.  The copies in the main checkout are Dropbox online-only "
           "placeholders (0 bytes) and cannot be used.")
    if problems:
        raise Refusal("build_all --extract refuses to run (nothing was extracted):\n  " + "\n  ".join(problems))


def step_extract(tree, dry):
    if not dry:
        preflight_models()
    for key in KEYS:
        run([sys.executable, "-m", f"paper_figures.extract.{key}"], tree.adv, what=f"extract {key}", dry=dry)
    return f"{len(KEYS)} extractors"


# --------------------------------------------------------------------------------- render ----
def step_render(tree, jobs, dry):
    before = {**hash_dir(tree.pdf), **hash_dir(tree.png)}
    cmds = [[sys.executable, "-m", f"paper_figures.render.{key}"] for key in KEYS]
    if dry:
        for c in cmds:
            run(c, tree.adv, dry=True)
        return "dry run"
    errors = []

    def one(cmd):
        try:
            run(cmd, tree.adv, what=" ".join(cmd[2:]))
            return None
        except BuildError as exc:
            return str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        errors = [e for e in ex.map(one, cmds) if e]
    if errors:
        raise BuildError("\n".join(errors))
    after = {**hash_dir(tree.pdf), **hash_dir(tree.png)}
    changed = sorted(f for f in after if before.get(f) != after[f])
    missing = [f"{ALL_STEMS[k]}.{ext}" for k in KEYS + SUPP_KEYS for ext in ("pdf", "png")
               if f"{ALL_STEMS[k]}.{ext}" not in after]
    if missing:
        raise BuildError(f"render finished but these outputs are missing: {missing}")
    if not before:
        status = "new files"
    elif changed:
        status = f"BYTES CHANGED vs previous build: {', '.join(changed)}"
    else:
        status = "byte-identical to the previous build"
    return f"{len(KEYS)} figures + {len(SUPP_KEYS)} supplementary, {jobs} jobs; {status}"


# -------------------------------------------------------------------------------- numbers ----
def step_numbers(tree, dry):
    out = run([sys.executable, "-m", "paper_figures.make_numbers"], tree.adv, what="make_numbers", dry=dry)
    m = re.search(r"(\d+) macros", out)
    return f"{m.group(1)} macros" if m else "dry run"


# -------------------------------------------------------------------------------- booklet ----
def step_booklet(tree, dry):
    which("pdflatex")
    tmp = tempfile.mkdtemp(prefix="pf_booklet_")
    try:
        cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
               f"-output-directory={tmp}", f"-jobname={BOOKLET_STEM}", "booklet.tex"]
        if dry:
            run(cmd, tree.pf, dry=True)
            run(cmd, tree.pf, dry=True)
            return "dry run"
        passes = 0
        log = ""
        for passes in (1, 2, 3):
            run(cmd, tree.pf, what=f"pdflatex pass {passes}")
            with open(os.path.join(tmp, BOOKLET_STEM + ".log"), "r", encoding="utf-8", errors="replace") as fh:
                log = fh.read()
            if passes >= 2 and "Rerun to get" not in log and "may have changed" not in log:
                break
        if re.search(r"LaTeX Warning: (Reference|Citation).*undefined|There were undefined references", log):
            raise BuildError("booklet: undefined references:\n" + "\n".join(
                s for s in log.splitlines() if "undefined" in s)[:1500])
        os.makedirs(tree.out, exist_ok=True)
        shutil.copyfile(os.path.join(tmp, BOOKLET_STEM + ".pdf"), tree.booklet_pdf)
        boxes = len(re.findall(r"^(?:Over|Under)full \\[hv]box", log, flags=re.M))
        pages = re.search(r"\((\d+) pages?, \d+ bytes\)", log)
        return f"{pages.group(1) if pages else '?'} pages, {passes} passes, {boxes} over/underfull boxes"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------------- gray ----
def step_gray(tree, jobs, dry):
    which("pdftoppm")
    os.makedirs(tree.gray, exist_ok=True)

    def one(key):
        stem = ALL_STEMS[key]
        cmd = ["pdftoppm", "-gray", "-r", "150", "-png", "-singlefile",
               os.path.join(tree.pdf, stem + ".pdf"), os.path.join(tree.gray, stem)]
        run(cmd, tree.pf, what=f"pdftoppm {stem}", dry=dry)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(one, KEYS + SUPP_KEYS))
    return f"{len(KEYS) + len(SUPP_KEYS)} proofs at 150 dpi"


# ------------------------------------------------------------------------------ figures_md ----
def step_figures_md(tree, dry):
    run([sys.executable, "-m", "paper_figures.make_figures_md"], tree.adv, what="make_figures_md", dry=dry)
    return "FIGURES.md"


# --------------------------------------------------------------------------------- driver ----
def run_build(tree, steps, jobs, dry=False, label=""):
    """Run the selected steps on `tree`; returns [(step, seconds, note), ...]."""
    rows = []
    for name in ALL_STEPS:
        if name not in steps:
            continue
        t0 = time.perf_counter()
        if name == "extract":
            note = step_extract(tree, dry)
        elif name == "render":
            note = step_render(tree, jobs, dry)
        elif name == "numbers":
            note = step_numbers(tree, dry)
        elif name == "booklet":
            note = step_booklet(tree, dry)
        elif name == "gray":
            note = step_gray(tree, jobs, dry)
        else:
            note = step_figures_md(tree, dry)
        rows.append((name, time.perf_counter() - t0, note))
        print(f"  {label}{name:<11s}{rows[-1][1]:6.1f} s  {note}", flush=True)
    return rows


def print_times(rows):
    total = sum(r[1] for r in rows)
    print("\nstep times:")
    for name, sec, _ in rows:
        print(f"  {name:<11s}{sec:6.1f} s")
    print(f"  {'total':<11s}{total:6.1f} s")


# ---------------------------------------------------------------------------------- check ----
def clone_tree(dst_root, tag):
    """Copy the package (without out/, __pycache__, the frozen provenance snapshots) to dst_root/tag."""
    adv = os.path.join(dst_root, tag, "Synthetic_Data_Tensorflow_Advanced")
    pf = os.path.join(adv, "paper_figures")
    ignore = shutil.ignore_patterns("__pycache__", ".pytest_cache", "out", "snapshots", "patches", ".DS_Store")
    shutil.copytree(M.PF, pf, ignore=ignore)
    return Tree(adv)


def _pdf_text(path):
    if shutil.which("pdftotext") is None:
        return None
    return subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, text=True).stdout


def _pdf_page_sizes(path):
    if shutil.which("pdfinfo") is None:
        return None
    out = subprocess.run(["pdfinfo", "-f", "1", "-l", "999", path], capture_output=True, text=True).stdout
    return re.findall(r"Page\s+\d+ size:\s+(.*)", out) or re.findall(r"Page size:\s+(.*)", out)


def compare_trees(a, b, repo):
    """Print the sha256 comparison; returns True if A and B are byte-identical in every category."""
    cats = [("out/pdf", lambda t: hash_dir(t.pdf)),
            ("out/png", lambda t: hash_dir(t.png)),
            ("data", lambda t: hash_dir(t.data)),
            ("booklet", lambda t: {BOOKLET_STEM + ".pdf": sha256(t.booklet_pdf)}
             if os.path.isfile(t.booklet_pdf) else {}),
            ("out/gray", lambda t: hash_dir(t.gray)),
            ("numbers", lambda t: {f: h for f, h in hash_dir(t.out).items()
                                   if f.startswith("paper_numbers.")}),
            ("FIGURES.md", lambda t: {"FIGURES.md": sha256(os.path.join(t.pf, "FIGURES.md"))}
             if os.path.isfile(os.path.join(t.pf, "FIGURES.md")) else {})]
    # every figure of the manifest, supplementary ones included, must have its PDF, PNG and gray proof in both copies:
    # a file missing from both would otherwise compare equal
    expected = {"out/pdf": [s + ".pdf" for s in ALL_STEMS.values()],
                "out/png": [s + ".png" for s in ALL_STEMS.values()],
                "out/gray": [s + ".png" for s in ALL_STEMS.values()]}
    ok = True
    print("\nbyte-identity of the two temp builds (A, B) and of A against the repository:")
    for name, fn in cats:
        ha, hb, hr = fn(a), fn(b), fn(repo)
        absent = sorted(f for f in expected.get(name, []) if f not in ha or f not in hb)
        same_ab = bool(ha) and ha == hb and not absent
        diff_ab = sorted(f for f in set(ha) | set(hb) if ha.get(f) != hb.get(f))
        diff_ar = sorted(f for f in set(ha) if hr.get(f) != ha.get(f))
        ok &= same_ab
        print(f"  {name:<9s} A==B: {'yes' if same_ab else 'NO '}  ({len(ha)} files)   "
              f"A==repository: {len(ha) - len(diff_ar)}/{len(ha)}")
        for f in absent:
            print(f"      expected output missing from a temp build: {f}")
        for f in diff_ab:
            print(f"      A and B differ: {f}")
            if f.endswith(".pdf"):
                pa, pb = os.path.join(_dir_of(a, name), f), os.path.join(_dir_of(b, name), f)
                ta, tb = _pdf_text(pa), _pdf_text(pb)
                sa, sb = _pdf_page_sizes(pa), _pdf_page_sizes(pb)
                print(f"        extracted text identical: {None if ta is None else ta == tb}; "
                      f"page sizes identical: {None if sa is None else sa == sb}")
        for f in diff_ar:
            print(f"      differs from the repository copy: {f}")
    return ok


def _dir_of(tree, cat):
    return {"out/pdf": tree.pdf, "out/png": tree.png, "data": tree.data, "booklet": tree.out,
            "out/gray": tree.gray, "numbers": tree.out}.get(cat, tree.pf)


def do_check(steps, jobs):
    """Build twice into temp copies; True if A and B are byte-identical."""
    tmp = tempfile.mkdtemp(prefix="pf_check_")
    print(f"--check: two temp copies under {tmp}")
    try:
        trees, rows_all = [], []
        for tag in ("A", "B"):
            tree = clone_tree(tmp, tag)
            print(f"build {tag}:")
            rows_all.append(run_build(tree, steps, jobs, label=f"{tag}: "))
            trees.append(tree)
        ok = compare_trees(trees[0], trees[1], Tree(M.ADV))
        print_times([r for rows in rows_all for r in rows])
        print("\nRESULT: " + ("byte-identical" if ok else "NOT byte-identical (see above)"))
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="also run the stage-1 extractors first (models needed)")
    ap.add_argument("--check", action="store_true", help="build twice into temp copies and compare sha256")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--jobs", type=int, default=min(7, os.cpu_count() or 2), help="parallel render / proof jobs")
    ap.add_argument("--skip", default="", help="comma-separated steps to skip: " + ",".join(ALL_STEPS))
    args = ap.parse_args(argv)
    skip = {s for s in args.skip.split(",") if s}
    unknown = skip - set(ALL_STEPS)
    if unknown:
        ap.error(f"unknown step(s) to skip: {sorted(unknown)}")
    steps = [s for s in ALL_STEPS if s not in skip and (s != "extract" or args.extract)]
    t0 = time.perf_counter()
    try:
        if args.check:
            if "extract" in steps:
                print("note: --check does not repeat the extractors (they read the frozen models and caches "
                      "of this repository); it checks the stages downstream of data/.")
                steps.remove("extract")
            return 0 if do_check(steps, args.jobs) else 1
        print(f"build_all: steps {', '.join(steps)}" + ("  [dry run]" if args.dry_run else ""))
        rows = run_build(Tree(M.ADV), steps, args.jobs, dry=args.dry_run)
        print_times(rows)
        print(f"wall time {time.perf_counter() - t0:.1f} s")
        return 0
    except Refusal as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except BuildError as exc:
        print(f"\nbuild_all: FAILED\n{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
