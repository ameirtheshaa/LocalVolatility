"""Stage 1: evaluate frozen models / pinned caches and write paper_figures/data/<key>.npz + .json.

Forward evaluation only (TensorFlow is allowed here); nothing in this package may train,
compile or save a model -- see prov.static_no_training_guard().
"""
