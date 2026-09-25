#!/usr/bin/env python3
r"""Train ONE exp_k calibration on a pre-generated synthetic quote set (Fig 1 noise sweep).

The quote file (made by fig1_make_datasets.py) is the ONLY data the network sees.  The same file
is later differenced directly for the raw-quote FD estimator, so both estimators start from
identical observations.  Hyper-parameters are those of the recovered exp_k synthetic run
(expk_fix/train_box.py, case 'nonconst': lr 1e-3, 30k epochs, 3 residual blocks x 64 tanh),
only the data, scaling constants and the (reporting-only) true sigma differ.

Usage (run from Synthetic_Data_Tensorflow_Advanced/):
    python density_validation/train_noise_case.py --dataset DS.npz --out OUTDIR --seed 1
"""
import argparse
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np

ADV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ADV)

import tensorflow as tf                                             # noqa: E402
from config import DupirePipelineConfig, VolatilityConfig          # noqa: E402
from dupire_pipeline import DupirePipeline                          # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=30000)
    a = p.parse_args()

    ds = np.load(a.dataset)
    meta = json.loads(str(ds["meta"]))
    tf.keras.utils.set_random_seed(a.seed)

    c = DupirePipelineConfig()
    assert c.ansatz == "exp_k", c.ansatz
    c.S0, c.r = meta["S0"], meta["r"]
    c.K_min, c.K_max, c.T_max = meta["K_min"], meta["K_max"], meta["T_max"]
    c.volatility_config = VolatilityConfig.dupire_exact(**meta["sigma"])   # reporting only
    c.lr_phi = c.lr_eta = 1e-3
    # Reproduce the recipe the existing exp_k models (nbexpk7, synthetic_expk_nonconst_dupire)
    # were trained with: eta at lr/10 and collocation over the data bounding box.  Main's
    # defaults changed to (1.0, 'unit') after those models were trained (PR #7).
    c.lr_eta_ratio = 0.1
    c.collocation_domain = "data_bbox"
    c.num_epochs = a.epochs
    c.print_epochs = 1000
    c.data_generation = False       # never regenerate: the quote file is the data
    c.analysis = False
    c.plot_config.enable_training_plots = False
    c.output_dir = a.out
    os.makedirs(a.out, exist_ok=True)

    # The pipeline's loader expects S_matrix/t_all keys (used only by MC analysis, disabled here).
    np.savez(os.path.join(a.out, "training_data.npz"),
             T=ds["T"].reshape(-1, 1), K=ds["K"].reshape(-1, 1), phi=ds["C_obs"].reshape(-1, 1),
             S_matrix=np.zeros((2, 1)), t_all=np.zeros((2, 1)))
    shutil.copy(a.dataset, os.path.join(a.out, "quotes_source.npz"))
    print(f"[train_noise_case] {os.path.basename(a.dataset)} seed={a.seed} n={ds['T'].size} "
          f"S0={c.S0} K=[{c.K_min},{c.K_max}] T_max={c.T_max} epochs={c.num_epochs}", flush=True)
    DupirePipeline(c).run()
    print("[train_noise_case] DONE", flush=True)


if __name__ == "__main__":
    main()
