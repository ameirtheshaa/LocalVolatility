# Repository layout (consolidated 2026-12-08)

Single checkout on `main`, no worktrees. Branches merged during consolidation:
`claude/research-brief-implementation-8bee67` (research/sine_closure),
`claude/forward-density-validation-figs-d4c052` (paper_figures pipeline),
`claude/forward-density-analyses-11678e` (IV/BS analysis; deck conflict kept at main, other side saved as
`Synthetic_Data_Tensorflow_Advanced/presentation/journal_forward_density.iv_bs_branch.patch`),
`claude/nn-d2-diagnostic-redesign-fe4ce1` (pub_all render list).
Not merged: `claude/nn-boundary-condition-deficit-671d56` (10 add/add code conflicts in mz_spectral/dupire_pipeline; its exp_k ansatz fix is already ported on main).

Top level:
- `DAX_Tensorflow/`, `SPX_Tensorflow/`, `Synthetic_Data_Tensorflow/`, `Synthetic_Data_PyTorch/`: published-paper code (paths cited; fixed).
- `Synthetic_Data_Tensorflow_Advanced/`: current pipeline, tests, paper_figures, presentation decks.
- `research/`: self-contained experiments (see `research/README.md`).
- `docs/`: project documentation.
- `FIGURE_PROVENANCE_CAVEAT.md`, `jcf_privault_online_early.pdf`: left at root (referenced by relative path / published paper).

Tests: `Synthetic_Data_Tensorflow_Advanced/tests` (pytest.ini there), `research/*/tests`, `Synthetic_Data_Tensorflow_Advanced/paper_figures/tests`.
