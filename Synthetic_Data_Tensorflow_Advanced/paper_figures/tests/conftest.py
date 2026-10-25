import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)                  # .../paper_figures
ADV = os.path.dirname(PF)                   # .../Synthetic_Data_Tensorflow_Advanced

# ADV makes `import paper_figures.style` work (what the tests use); PF makes the same modules
# importable as plain top-level modules (`import style`), the convention of the sibling
# density_validation package.  ADV goes first so this worktree's copy always wins.
for p in (PF, ADV):
    if p not in sys.path:
        sys.path.insert(0, p)
