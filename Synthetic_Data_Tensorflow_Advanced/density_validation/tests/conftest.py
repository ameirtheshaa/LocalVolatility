import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)                       # .../density_validation
ADV_DIR = os.path.dirname(PKG_DIR)                     # .../Synthetic_Data_Tensorflow_Advanced

# density_validation modules (derivs, truth, nn_synth) import each other as plain top-level
# modules (matching the sys.path.insert convention used elsewhere in this repo, e.g.
# nn_boundary_deficit_results/forward_test/d2surface.py), so PKG_DIR must be on sys.path.
# ADV_DIR is needed for nn_synth.py to reach dupire_pipeline.py and config.py.
for p in (PKG_DIR, ADV_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
