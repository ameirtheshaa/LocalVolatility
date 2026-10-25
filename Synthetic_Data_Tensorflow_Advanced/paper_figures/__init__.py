"""Journal figure set: extract (frozen models/caches -> data/*.npz) then render (data -> pdf/png).

Layout: manifest.py (constants), style.py (the only module with colours), data_io.py
(deterministic data cache), prov.py (provenance / integrity guards), extract/ (stage 1),
render/ (stage 2, must stay TensorFlow-free), provenance/ (frozen snapshots, do not edit).
"""
