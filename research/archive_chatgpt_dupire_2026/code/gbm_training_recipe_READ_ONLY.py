import argparse, sys, os
try:
    sys.stdout.reconfigure(line_buffering=True)  # real-time progress in captured logs
except Exception:
    pass
import matplotlib
matplotlib.use('Agg')  # headless
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import DupirePipelineConfig, VolatilityConfig
from dupire_pipeline import DupirePipeline

BUNDLE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../input


def constant_vol(t, x):
    return 1.0  # const-sigma=1 case (paper section 4.1)


def build_config(case):
    c = DupirePipelineConfig()  # ansatz='exp_k' by default
    name = {'smoke': 'smoke_expk_box',
            'const': 'expk_const_sigma1',
            'nonconst': 'expk_nonconst_dupire',
            'nonconst_legacy': 'legacy_nonconst'}[case]
    c.output_dir = os.path.join(BUNDLE_ROOT, 'runs_out', name)
    if case == 'smoke':
        c.num_epochs = 80
        c.M_train = 2000
        c.print_epochs = 20
    elif case == 'const':
        c.volatility_config = VolatilityConfig.custom(constant_vol)
        c.lr_phi = 1e-3
        c.lr_eta = 1e-3
        c.M_train = 2 * 10 ** 5   # memory-safe on CPU; ample for mean/density statistics
        c.print_epochs = 1000
    elif case == 'nonconst':
        # default volatility_config = dupire_exact: sigma = 0.3 + y*exp(-y)
        c.lr_phi = 1e-3
        c.lr_eta = 1e-3
        c.M_train = 2 * 10 ** 5
        c.print_epochs = 1000
    elif case == 'nonconst_legacy':
        # identical setup to 'nonconst' but the OLD ansatz (controlled before/after);
        # seed-42 MC => same training data, only the ansatz differs
        c.ansatz = 'one_minus_exp'
        c.lr_phi = 1e-3
        c.lr_eta = 1e-3
        c.M_train = 2 * 10 ** 5
        c.print_epochs = 1000
    return c


def run_case(case):
    c = build_config(case)
    print("[train_box] START case=%s ansatz=%s S0=%s r=%s K=[%s,%s] M_train=%s epochs=%s lr=%s out=%s"
          % (case, c.ansatz, c.S0, c.r, c.K_min, c.K_max, c.M_train, c.num_epochs,
             c.lr_phi, c.output_dir), flush=True)
    DupirePipeline(c).run()
    print("[train_box] DONE case=%s output=%s" % (case, c.output_dir), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--case', required=True, choices=['smoke', 'const', 'nonconst', 'both', 'nonconst_legacy'])
    a = p.parse_args()
    cases = ['const', 'nonconst'] if a.case == 'both' else [a.case]
    for cs in cases:
        run_case(cs)
    print("[train_box] ALL DONE cases=%s" % cases, flush=True)
