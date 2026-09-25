r"""Loader for synthetic exp_k Dupire NN models (e.g. synthetic_expk_nonconst_dupire).

Rebuild-then-load_weights, because this Mac's Keras cannot tf.keras.models.load_model(...)
these .keras files ('quantization_config' error) -- see
nn_boundary_deficit_results/forward_test/forward_test.py::load_models and
nn_boundary_deficit_results/synthetic_density/synth_eta_vs_truth.py for the precedent.

All the actual math (the exp_k price map, the autodiff second derivative, the k~<->K chain
rule) is the pipeline's own: this module builds a PDFAnalyzer around the rebuilt nn_phi and
calls PDFAnalyzer.phi_tilde_from_nn / PDFAnalyzer._raw_model_density, exactly as
nn_boundary_deficit_results/forward_test/d2surface.py does for the DAX-calibrated models. No
formula is hand-copied here.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Synthetic_Data_Tensorflow_Advanced
from config import DupirePipelineConfig  # noqa: E402
from dupire_pipeline import PDFAnalyzer  # noqa: E402


def _resblock(t, units=64, activation='tanh'):
    d = tf.keras.layers.Dense(units, use_bias=False)(t)
    b = tf.keras.layers.BatchNormalization()(d)
    a = tf.keras.layers.Activation(activation)(b)
    d = tf.keras.layers.Dense(units, use_bias=False)(a)
    b = tf.keras.layers.BatchNormalization()(d)
    a = tf.keras.layers.Activation(activation)(b)
    return tf.keras.layers.Add()([t, a])


def _build_phi_arch(num_res_blocks=3, units=64, activation='tanh'):
    """Same architecture as DupireNeuralModel.net_phi_tilde(ansatz='exp_k'): linear output."""
    inp = tf.keras.Input(shape=(2,))
    x = tf.keras.layers.GaussianNoise(0.5)(inp)  # inert at inference; value doesn't matter
    x = tf.keras.layers.Dense(units, activation=activation, use_bias=False)(x)
    for _ in range(num_res_blocks):
        x = _resblock(x, units, activation)
    x = tf.keras.layers.Dense(units, activation=activation, use_bias=True)(x)
    out = tf.keras.layers.Dense(1, activation=None, use_bias=True)(x)  # exp_k: linear raw H
    return tf.keras.models.Model(inp, out)


def _build_eta_arch(num_res_blocks=3, units=64, activation='tanh'):
    inp = tf.keras.Input(shape=(2,))
    x = tf.keras.layers.GaussianNoise(0.5)(inp)
    x = tf.keras.layers.Dense(units, activation='tanh', use_bias=False)(x)
    for _ in range(num_res_blocks):
        x = _resblock(x, units, activation)
    x = tf.keras.layers.Dense(units, activation=activation, use_bias=True)(x)
    out = tf.keras.layers.Dense(1, activation='softplus', use_bias=True)(x)
    return tf.keras.models.Model(inp, out)


@dataclass
class SynthModel:
    """Loaded synthetic exp_k model, wrapping a PDFAnalyzer around the rebuilt nn_phi."""
    analyzer: PDFAnalyzer
    nn_phi: tf.keras.Model
    nn_eta: tf.keras.Model
    S0: float
    r: float
    K_min: float
    K_max: float
    T_max: float
    metadata: dict

    def call(self, T: float, K: np.ndarray) -> np.ndarray:
        """C_NN(T,K) in currency units = S0 * phi_tilde_from_nn."""
        K = np.asarray(K, dtype=float)
        t_tilde, k_tilde = self.analyzer.prepare_data_for_nn(float(T), K)
        phi_tilde = self.analyzer.phi_tilde_from_nn(t_tilde, k_tilde)
        return (self.S0 * phi_tilde).numpy().flatten().astype(float)

    def d2_autodiff(self, T: float, K: np.ndarray) -> np.ndarray:
        """d^2 C_NN/dK^2 (DISCOUNTED, i.e. no e^{rT}) via nested tf.GradientTape.

        Equal to PDFAnalyzer._raw_model_density(T, K) with the e^{rT} factor stripped back
        off (that method returns the discounted quantity multiplied by e^{rT}; see
        d2surface.d2_autodiff for the identical pattern on the DAX-calibrated models).
        """
        K = np.asarray(K, dtype=float)
        raw_density = self.analyzer._raw_model_density(float(T), K)  # = e^{rT} * d2C/dK2
        return raw_density * np.exp(-self.r * float(T))

    def density(self, T: float, K: np.ndarray) -> np.ndarray:
        """f(K,T) = e^{rT} * d2C/dK2 (Breeden-Litzenberger), from the autodiff route."""
        return self.analyzer._raw_model_density(float(T), np.asarray(K, dtype=float))


def load_synth(run_dir: str) -> SynthModel:
    """Load a synthetic exp_k model from `run_dir` (must contain NN_phi_final.keras,
    NN_eta_final.keras, metadata.json). Asserts ansatz == 'exp_k'.
    """
    meta_path = os.path.join(run_dir, 'metadata.json')
    with open(meta_path) as f:
        metadata = json.load(f)

    ansatz = metadata.get('ansatz')
    if ansatz != 'exp_k':
        raise ValueError(f"load_synth only supports ansatz='exp_k', got {ansatz!r} in {meta_path}")

    mc = metadata['config']
    num_res_blocks = mc.get('num_res_blocks', 3)
    units = mc.get('units', 64)
    activation = mc.get('activation', 'tanh')

    nn_phi = _build_phi_arch(num_res_blocks, units, activation)
    nn_phi.load_weights(os.path.join(run_dir, 'NN_phi_final.keras'))

    nn_eta = _build_eta_arch(num_res_blocks, units, activation)
    nn_eta.load_weights(os.path.join(run_dir, 'NN_eta_final.keras'))

    scaling = metadata['scaling']
    S0 = float(scaling['S0'])
    r = float(scaling['r'])
    K_min = float(scaling['k_min'])
    K_max = float(scaling['k_max'])
    T_max = float(scaling['t_max'])

    cfg = DupirePipelineConfig(S0=S0, r=r, K_min=K_min, K_max=K_max, T_max=T_max)
    analyzer = PDFAnalyzer(nn_phi=nn_phi, nn_eta=nn_eta, config=cfg, metadata=metadata,
                            phi_mapping=None)
    assert analyzer.phi_mapping == 'exp_k', (
        f"metadata ansatz={ansatz!r} resolved to phi_mapping={analyzer.phi_mapping!r}, "
        f"expected 'exp_k'")

    return SynthModel(analyzer=analyzer, nn_phi=nn_phi, nn_eta=nn_eta, S0=S0, r=r,
                       K_min=K_min, K_max=K_max, T_max=T_max, metadata=metadata)
