#!/usr/bin/env python3
r"""Copy (never move) the uncommitted figure inputs of two other worktrees into this branch,
with full provenance, and pin this branch's own ignored caches.

Read-only towards the source worktrees: the only git commands run there are
`branch --show-current`, `rev-parse`, `status --short`, `diff`, `diff --cached`,
`ls-files`, `hash-object` (without -w) and `check-ignore`.

For every copied file the record holds: source path, git status class, HEAD blob, index blob,
working-tree blob, sha256 (before copy, after copy, of the copy), size and mtime.  The
WORKING-TREE bytes are the authoritative copied version; a staged-then-modified file's index
version is preserved through its blob hash and the saved `git diff --cached` patch.

Atomicity: hash -> copy -> re-hash source and copy -> abort on any change; after all copies
the source worktrees' `git status --short` and every source hash are re-checked.

Also writes build_env.json (toolchain + font hashes) and model_integrity_baseline.json (full
recursive file list + sha256 of the frozen model directories).

Run from anywhere:  python snapshot_sources.py
"""
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)                                   # .../paper_figures
ADV = os.path.dirname(PF)                                    # .../Synthetic_Data_Tensorflow_Advanced
W0 = os.path.dirname(ADV)                                    # this worktree root
MAIN = os.environ.get("LV_MAIN", "/Users/ameirshaa/Dropbox/School/Graduate/CERN/Temp_Files/"
                      "Temp_Stuff/Git/LocalVolatility")
WT = os.path.join(MAIN, ".claude", "worktrees")
FT = "Synthetic_Data_Tensorflow_Advanced/nn_boundary_deficit_results/forward_test"
FIGS = "Synthetic_Data_Tensorflow_Advanced/presentation/figures/forward_density"
PRES = "Synthetic_Data_Tensorflow_Advanced/presentation"

SOURCES = {
    "selfconsistency_W1": dict(
        root=os.path.join(WT, "nn-d2-diagnostic-redesign-fe4ce1"),
        purpose="Paper Figure 2 (price-curvature density vs simulated local-vol terminal law)",
        files=[f"{FT}/pub_selfconsistency.py", f"{FT}/pub_selfconsistency_compute.py",
               f"{FT}/selfconsistency_stats.py", f"{FT}/tests/test_selfconsistency_stats.py",
               f"{FT}/pub_all.py", f"{FT}/selfconsistency_data.json",
               f"{FT}/selfconsistency_curves.csv",
               f"{FIGS}/fig_selfconsistency.pdf", f"{FIGS}/fig_selfconsistency.png",
               f"{FIGS}/figS_selfconsistency_all.pdf", f"{FIGS}/figS_selfconsistency_all.png",
               f"{FIGS}/fig_selfconsistency_numbers.tex"],
        shared=[f"{FT}/forward_test.py", f"{FT}/d2surface.py", f"{FT}/pubstyle.py",
                f"{FIGS}/fig6_selfconsistency.pdf", f"{FIGS}/fig6_selfconsistency.png"]),
    "ivbs_W2": dict(
        root=os.path.join(WT, "forward-density-analyses-11678e"),
        purpose="Paper Figures 3-4 (density-reconstructed IV smile; Black-Scholes benchmark)",
        files=[f"{FT}/ivbs_core.py", f"{FT}/pub_ivsmile.py", f"{FT}/pub_bsbench.py",
               f"{FT}/pub_compute_ivbs.py", f"{FT}/pub_ivbs_analysis.py",
               f"{FT}/pub_captions.py", f"{FT}/pub_all.py",
               f"{FT}/data/ivbs_arrays.npz", f"{FT}/data/ivbs_metrics.json",
               f"{FT}/data/ivbs_provenance.json", f"{FT}/data/iv_reconstruction_by_quote.csv",
               f"{FT}/data/iv_metrics_by_maturity.csv", f"{FT}/data/moments_quantiles_tails.csv",
               f"{FT}/data/bs_benchmark_params.csv", f"{FT}/data/density_diagnostics.csv",
               f"{FT}/data/excluded_quotes.csv", f"{FT}/data/grid_convergence.csv",
               "tests/test_ivbs_core.py",
               "Synthetic_Data_Tensorflow_Advanced/docs/FORWARD_DENSITY_IV_BS.md",
               f"{PRES}/journal_forward_density.tex", f"{PRES}/journal_forward_density.pdf",
               f"{FIGS}/fd_numbers.tex",
               f"{FIGS}/fig7_ivsmile.pdf", f"{FIGS}/fig7_ivsmile.png",
               f"{FIGS}/fig8_bsbench.pdf", f"{FIGS}/fig8_bsbench.png"],
        shared=[f"{FT}/forward_test.py", f"{FT}/d2surface.py", f"{FT}/pubstyle.py",
                f"{FT}/data/dax_gdaxi_close.csv"]),
}

W0_CACHES = [
    dict(path=f"{FIGS}/pub3/fig1_data.npz",
         script="Synthetic_Data_Tensorflow_Advanced/density_validation/fig1_eval.py",
         command="cd Synthetic_Data_Tensorflow_Advanced/density_validation && "
                 "FIG1_RUNS=<MAIN>/Synthetic_Data_Tensorflow_Advanced/models/runs/fig1_noise_sweep "
                 "python fig1_eval.py --plot",
         env=["FIG1_RUNS", "FIG1_DIR (default density_validation/fig1_data)"],
         models="fig1_noise_sweep"),
    dict(path=f"{FIGS}/pub3/fig2_data.npz",
         script="Synthetic_Data_Tensorflow_Advanced/density_validation/fig2_dax.py",
         command="cd Synthetic_Data_Tensorflow_Advanced/density_validation && "
                 "FWD_MODELS=<MAIN>/.../dax_expk/models FWD_DATA=<MAIN>/.../dax_expk/data "
                 "python fig2_dax.py",
         env=["FWD_MODELS", "FWD_DATA"], models="nbexpk7"),
    dict(path=f"{FIGS}/pub3/fig3_data.npz",
         script="Synthetic_Data_Tensorflow_Advanced/density_validation/fig3_extraction.py",
         command="cd Synthetic_Data_Tensorflow_Advanced/density_validation && "
                 "FWD_MODELS=<MAIN>/.../dax_expk/models FWD_DATA=<MAIN>/.../dax_expk/data "
                 "python fig3_extraction.py",
         env=["FWD_MODELS", "FWD_DATA"], models="nbexpk7"),
]
W0_GEN_COMMIT = "8222fd8"

MODEL_DIRS = {
    "nbexpk7": os.path.join(MAIN, "Synthetic_Data_Tensorflow_Advanced", "nn_boundary_deficit_results",
                            "dax_expk", "models", "nbexpk7"),
    "fig1_noise_sweep": os.path.join(MAIN, "Synthetic_Data_Tensorflow_Advanced", "models", "runs",
                                     "fig1_noise_sweep"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(root, *args, check=True):
    r = subprocess.run(["git", "--no-optional-locks", "-C", root, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {root}: {r.stderr.strip()}")
    return r.stdout


def git_opt(root, *args):
    r = subprocess.run(["git", "--no-optional-locks", "-C", root, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def classify(root, rel):
    tracked = git_opt(root, "ls-files", "--error-unmatch", "--", rel) is not None
    head_blob = git_opt(root, "rev-parse", f"HEAD:{rel}")
    idx = git_opt(root, "ls-files", "-s", "--", rel)
    index_blob = idx.split()[1] if idx else None
    wt_blob = git(root, "hash-object", "--", rel).strip()      # no -w: nothing is written
    if not tracked:
        ignored = subprocess.run(["git", "--no-optional-locks", "-C", root, "check-ignore", "-q", "--", rel]).returncode == 0
        status = "gitignored" if ignored else "untracked"
    elif head_blob is None:
        status = "staged-new" if index_blob == wt_blob else "staged-new+modified"
    elif head_blob == index_blob == wt_blob:
        status = "committed"
    elif head_blob != index_blob and index_blob == wt_blob:
        status = "staged"
    elif head_blob != index_blob:
        status = "staged+modified"
    else:
        status = "unstaged-modified"
    return dict(status=status, head_blob=head_blob, index_blob=index_blob,
                worktree_blob=wt_blob, authoritative="working-tree bytes")


def iso(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat()


def dir_listing(d):
    out = []
    for base, _, files in os.walk(d):
        for f in sorted(files):
            p = os.path.join(base, f)
            out.append(dict(rel=os.path.relpath(p, d), size=os.path.getsize(p), sha256=sha256(p)))
    return sorted(out, key=lambda r: r["rel"])


def build_env():
    import matplotlib
    import numpy
    import scipy
    env = dict(python=sys.version.split()[0], platform=platform.platform(),
               numpy=numpy.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    try:
        import tensorflow as tf  # noqa: F401  (version only)
        env["tensorflow"] = tf.__version__
    except Exception as exc:  # noqa: BLE001
        env["tensorflow"] = f"unavailable: {exc!r}"
    r = subprocess.run(["pdflatex", "--version"], capture_output=True, text=True)
    env["pdflatex"] = r.stdout.splitlines()[0] if r.returncode == 0 else "unavailable"
    fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    env["fonts"] = {f: sha256(os.path.join(fdir, f)) for f in sorted(os.listdir(fdir))
                    if f.startswith(("cmr10", "cmmi10", "cmsy10", "cmex10", "cmb10", "DejaVuSans."))}
    env["font_dir"] = fdir
    return env


def main():
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    snap_root = os.path.join(HERE, "snapshots")
    patch_dir = os.path.join(HERE, "patches")
    os.makedirs(patch_dir, exist_ok=True)
    prov = dict(created_utc=now, target_worktree=W0,
                target_branch=git(W0, "branch", "--show-current").strip(),
                target_head_before_snapshot=git(W0, "rev-parse", "HEAD").strip(),
                policy="copy (never move); working-tree bytes authoritative; sources not modified",
                sources={}, w0_caches=[], shared_dependency_checks={})

    for name, spec in SOURCES.items():
        root = spec["root"]
        status_before = git(root, "status", "--short")
        rec = dict(worktree=root, purpose=spec["purpose"],
                   branch=git(root, "branch", "--show-current").strip(),
                   head=git(root, "rev-parse", "HEAD").strip(),
                   status_short=status_before, files=[])
        for kind, args in (("staged", ("diff", "--cached")), ("unstaged", ("diff",))):
            fn = os.path.join(patch_dir, f"{name}_{kind}.patch")
            with open(fn, "w") as fh:
                fh.write(git(root, *args))
            rec[f"{kind}_patch"] = os.path.relpath(fn, PF)
            rec[f"{kind}_patch_sha256"] = sha256(fn)
        with open(os.path.join(patch_dir, f"{name}_status_short.txt"), "w") as fh:
            fh.write(status_before)

        for rel in spec["files"]:
            src = os.path.join(root, rel)
            if not os.path.isfile(src):
                raise FileNotFoundError(src)
            cls = classify(root, rel)
            st = os.stat(src)
            h_before = sha256(src)
            dst = os.path.join(snap_root, name, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            h_after, h_copy = sha256(src), sha256(dst)
            if not (h_before == h_after == h_copy):
                raise RuntimeError(f"ABORT: {src} changed during copy "
                                   f"({h_before} / {h_after} / copy {h_copy})")
            rec["files"].append(dict(source_path=src, rel=rel,
                                     copy=os.path.relpath(dst, PF), sha256=h_before,
                                     size=st.st_size, mtime_utc=iso(st.st_mtime), **cls))
        prov["sources"][name] = rec

        shared = []
        for rel in spec["shared"]:
            s, t = os.path.join(root, rel), os.path.join(W0, rel)
            shared.append(dict(rel=rel, source_sha256=sha256(s),
                               w0_sha256=sha256(t) if os.path.isfile(t) else None,
                               identical=os.path.isfile(t) and sha256(s) == sha256(t),
                               source_status=classify(root, rel)["status"]))
        prov["shared_dependency_checks"][name] = shared

    # post-copy atomicity check on the sources
    for name, rec in prov["sources"].items():
        if git(rec["worktree"], "status", "--short") != rec["status_short"]:
            raise RuntimeError(f"ABORT: git status of {rec['worktree']} changed during snapshot")
        for f in rec["files"]:
            if sha256(f["source_path"]) != f["sha256"]:
                raise RuntimeError(f"ABORT: {f['source_path']} changed after copy")
        rec["post_copy_check"] = "status and all source hashes unchanged"

    models = {k: dir_listing(v) for k, v in MODEL_DIRS.items()}
    for c in W0_CACHES:
        p = os.path.join(W0, c["path"])
        st = os.stat(p)
        blob = subprocess.run(["git", "-C", W0, "show", f"{W0_GEN_COMMIT}:{c['script']}"],
                              capture_output=True).stdout
        prov["w0_caches"].append(dict(
            path=c["path"], sha256=sha256(p), size=st.st_size, mtime_utc=iso(st.st_mtime),
            git_status="gitignored (force-added by the provenance commit)",
            generating_script=c["script"], generating_commit=W0_GEN_COMMIT,
            generating_script_sha256_at_commit=hashlib.sha256(blob).hexdigest(),
            generating_script_sha256_now=sha256(os.path.join(W0, c["script"])),
            generation_command=c["command"], env_inputs=c["env"],
            model_dir=c["models"], model_dir_path=MODEL_DIRS[c["models"]]))

    out = dict(provenance=prov)
    with open(os.path.join(HERE, "PROVENANCE.json"), "w") as fh:
        json.dump(prov, fh, indent=2)
    with open(os.path.join(HERE, "model_integrity_baseline.json"), "w") as fh:
        json.dump(dict(created_utc=now, dirs={k: dict(path=MODEL_DIRS[k], files=v)
                                              for k, v in models.items()}), fh, indent=2)
    with open(os.path.join(HERE, "build_env.json"), "w") as fh:
        json.dump(build_env(), fh, indent=2)
    n = sum(len(r["files"]) for r in prov["sources"].values())
    print(f"copied {n} files; sources unchanged; wrote PROVENANCE.json, "
          f"model_integrity_baseline.json, build_env.json")
    for name, rec in prov["sources"].items():
        print(f"  {name}: {rec['branch']} @ {rec['head'][:10]}")
        for f in rec["files"]:
            print(f"    {f['status']:20s} {f['sha256'][:12]}  {f['rel']}")
    for name, sh in prov["shared_dependency_checks"].items():
        for s in sh:
            print(f"  shared[{name}] identical={s['identical']}  {s['rel']}")
    return out


if __name__ == "__main__":
    main()
