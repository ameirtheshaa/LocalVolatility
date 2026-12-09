"""Inference-only loading and differentiation of the original frozen Keras files."""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight_hash(model):
    h = hashlib.sha256()
    for w in model.weights:
        a = w.numpy()
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_frozen(path):
    """Remove only inactive serialization fields, without rewriting model files.

    Keras 3.14.1 wrote fields unsupported by the installed Keras. Null
    quantization and disabled batch renormalization have no inference effect.
    Any active or unfamiliar value fails closed. Never call training code.
    """
    import tensorflow as tf
    before = file_hash(path)
    edits = []
    with zipfile.ZipFile(path) as z:
        cfg = json.loads(z.read('config.json'))
        assert cfg['class_name'] == 'Functional'
        allowed = {'InputLayer', 'GaussianNoise', 'Dense', 'BatchNormalization',
                   'Activation', 'Add'}
        for layer in cfg['config']['layers']:
            assert layer['class_name'] in allowed, layer['class_name']
            c = layer['config']
            if 'quantization_config' in c:
                assert c.pop('quantization_config') is None
                edits.append(c['name'] + ': quantization_config=null')
            if 'renorm' in c:
                assert c.pop('renorm') is False
                assert c.pop('renorm_clipping') is None
                assert c.pop('renorm_momentum') == .99
                edits.append(c['name'] + ': disabled renorm fields')
        cfg['compile_config'] = None
        model = tf.keras.models.model_from_json(json.dumps(cfg))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'model.weights.h5'
            p.write_bytes(z.read('model.weights.h5'))
            model.load_weights(p)
    assert file_hash(path) == before
    return model, dict(file_sha256=before, weights_sha256=weight_hash(model),
                       inactive_config_fields_removed=edits)


def evaluate(model, metadata, K, T):
    """Return C, C_K, f=e^(rT) C_KK. No clipping or normalization."""
    import tensorflow as tf
    s = metadata['scaling']
    S0, r, Kmax, Tmax = (s[k] for k in ('S0', 'r', 'k_max', 't_max'))
    assert metadata.get('ansatz') in ('exp_k', None)
    k = tf.constant((np.asarray(K) * np.exp(-r*T) / Kmax)[:, None], tf.float32)
    t = tf.ones_like(k) * (T / Tmax)
    with tf.GradientTape() as outer:
        outer.watch(k)
        with tf.GradientTape() as inner:
            inner.watch(k)
            raw = model(tf.concat([t, k], axis=1), training=False)
            if metadata.get('ansatz') == 'exp_k':
                a = Kmax / S0 + np.log1p(-np.exp(-Kmax / S0))
                C = S0 * tf.exp(-k * tf.nn.softplus(a + k * raw))
            else:
                C = -S0 * tf.math.expm1(-raw)
        dk = inner.gradient(C, k)
    dkk = outer.gradient(dk, k)
    jac = np.exp(-r*T) / Kmax
    return (C.numpy().ravel().astype(float), dk.numpy().ravel().astype(float)*jac,
            dkk.numpy().ravel().astype(float)*jac**2*np.exp(r*T))
