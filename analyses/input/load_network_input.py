"""load_network.py
Utility loader used by the analyses scripts.

Exports:
  - matrix:               numpy ndarray (adjacency matrix)
  - ids:                  list[str] of exemplar identifiers (from metadata)
  - meta:                 pandas DataFrame of metadata (or None)
  - OUT_DIR:              directory where analyses outputs should be written
  - feature_contributions: dict[str, np.ndarray] mapping each feature
    (Subject, Verb, DO, AO, Argument order) to its full (n × n) contribution
    matrix, exactly as embedded in `matrix` by the builder (imperative
    subject credit already included in the Subject matrix).

The loader is resilient to the output filename suffixes produced by the
generator script (e.g. exemplar_network_input.npy, exemplar_network_chi.npy).
"""
import os
import glob
import numpy as np
import pandas as pd


OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root assumed two levels up from analyses/input
PROJECT_ROOT = os.path.dirname(os.path.dirname(OUT_DIR))
GEN_DIR = os.path.join(PROJECT_ROOT, "generating_network")
NETWORK_SUFFIX = os.environ.get("NETWORK_SUFFIX", "_input")

if not os.path.isdir(GEN_DIR):
    raise FileNotFoundError(f"generating_network directory not found at: {GEN_DIR}")

# Prefer an explicitly requested suffix; otherwise fall back to tagged files.
preferred = os.path.join(GEN_DIR, f"exemplar_network{NETWORK_SUFFIX}.npy")
if os.path.exists(preferred):
    npy_path = preferred
else:
    npy_candidates = sorted(glob.glob(os.path.join(GEN_DIR, "exemplar_network_*.npy")))
    if not npy_candidates:
        fallback = os.path.join(GEN_DIR, "exemplar_network.npy")
        if os.path.exists(fallback):
            npy_path = fallback
        else:
            raise FileNotFoundError("No exemplar_network .npy file found in generating_network/")
    else:
        # prefer input, then chi, then last found
        inp = [p for p in npy_candidates if p.endswith("_input.npy")]
        chi = [p for p in npy_candidates if p.endswith("_chi.npy")]
        if inp:
            npy_path = inp[-1]
        elif chi:
            npy_path = chi[-1]
        else:
            npy_path = npy_candidates[-1]

# Load matrix
matrix = np.load(npy_path)

# Try to find matching metadata CSV
meta_path = os.path.join(GEN_DIR, os.path.basename(npy_path).replace("exemplar_network", "exemplar_metadata").replace('.npy', '.csv'))
if not os.path.exists(meta_path):
    meta_candidates = sorted(glob.glob(os.path.join(GEN_DIR, "exemplar_metadata_*.csv")))
    if meta_candidates:
        meta_path = meta_candidates[0]
    else:
        fallback_meta = os.path.join(GEN_DIR, "exemplar_metadata.csv")
        meta_path = fallback_meta if os.path.exists(fallback_meta) else None

if meta_path:
    meta = pd.read_csv(meta_path, sep=';', dtype=str)
    id_col = next((c for c in meta.columns if c and c.strip().lower().endswith('id')), None)
    if id_col is None:
        raise KeyError(f"No identifier column ending with 'ID' found in metadata: {meta_path}")
    ids = meta[id_col].astype(str).tolist()
else:
    meta = None
    ids = [str(i) for i in range(1, matrix.shape[0] + 1)]

# Load the precomputed per-feature contribution matrices saved by the builder
# (same suffix as the network matrix itself).
contrib_path = os.path.join(GEN_DIR, f"exemplar_feature_contributions{NETWORK_SUFFIX}.npz")
if not os.path.exists(contrib_path):
    contrib_candidates = sorted(glob.glob(os.path.join(GEN_DIR, "exemplar_feature_contributions_*.npz")))
    contrib_path = contrib_candidates[0] if contrib_candidates else None

if contrib_path and os.path.exists(contrib_path):
    with np.load(contrib_path) as _npz:
        feature_contributions = {key: _npz[key] for key in _npz.files}
else:
    feature_contributions = None

__all__ = ["matrix", "ids", "meta", "OUT_DIR", "NETWORK_SUFFIX", "feature_contributions"]

