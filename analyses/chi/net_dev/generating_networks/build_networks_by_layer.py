"""
build_networks_by_layer.py
===========================
Builds four separate exemplar-similarity networks for the child data
(data/leo.csv), one per "network_layer" category (n1, n2, n3, n4).

Each network is built exactly like generating_network/build_exemplar_network.py
(same 4-step procedure: word-pair cosine similarity → scale to 0–0.2 →
sum over feature slots → + word-order bonus), but restricted to only the
exemplars whose "network_layer" column equals that layer. Word vocabularies
and similarities are (re)derived from just that subset of exemplars, so each
of the four networks is fully self-contained.

  STEP 1 – Word-pair cosine similarities (within the layer's exemplars only)
  STEP 2 – Normalise to 0–0.2 scale
  STEP 3 – Exemplar-pair similarity (sum over Subject/Verb/DO/AO slots,
           + imperative-subject credit)
  STEP 4 – Add word-order bonus (+0.2 if same Argument order) → clip to [0,1]

Output (per layer, written into analyses/chi/net_dev/<layer>/):
  exemplar_network.npy                 – raw numpy float32 adjacency matrix
  exemplar_network.pkl                 – pandas DataFrame (index/cols = IDs)
  exemplar_feature_contributions.npz   – per-feature (n × n) contribution matrices
  exemplar_metadata.csv                – metadata sidecar for that layer's exemplars
"""

import csv
import os
import pickle
import numpy as np
import pandas as pd

# ── configuration ───────────────────────────────────────────────────────────
GEN_NETWORKS_DIR = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR = os.path.dirname(GEN_NETWORKS_DIR)
CHI_DIR     = os.path.dirname(NET_DEV_DIR)
ANALYSES_DIR = os.path.dirname(CHI_DIR)
BASE_DIR    = os.path.dirname(ANALYSES_DIR)

DATA_PATH = os.path.join(BASE_DIR, "data", "leo.csv")
VEC_PATH  = os.path.join(BASE_DIR, "corpus_vectors", "corpus_vectors_chi", "corpus_vectors.vec")

LAYERS   = ["n1", "n2", "n3", "n4"]
FEATURES = ["Subject", "Verb", "DO", "AO"]
SCALE            = 0.2   # normalisation factor (Step 2)
WORD_ORDER_BONUS = 0.2   # same-word-order reward (Step 4)
IMPERATIVE_SUBJECT_MARKERS = {"[2s:imp]", "[imp:2s]"}
ENABLE_IMPERATIVE_BONUS = True


def normalize_token(token: str) -> str:
    """Strip a token, preserving its original casing (bracketed markers untouched)."""
    return token.strip()


def lookup_vector(token: str, vectors: dict) -> np.ndarray | None:
    """Case-insensitive vector lookup (exact, then lowercase, then Capitalised)."""
    if token in vectors:
        return vectors[token]
    lower = token.lower()
    if lower in vectors:
        return vectors[lower]
    if token:
        capitalized = token[:1].upper() + token[1:]
        if capitalized in vectors:
            return vectors[capitalized]
    return None


def load_vectors(vec_path: str) -> dict:
    print("Loading word vectors …")
    vectors: dict[str, np.ndarray] = {}
    with open(vec_path, encoding="utf-8") as fh:
        fh.readline()  # skip header line ("N dim")
        for line in fh:
            parts = line.rstrip().split(" ")
            word  = parts[0]
            vec   = np.array(parts[1:], dtype=np.float32)
            norm  = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors[word] = vec
    print(f"  Loaded {len(vectors):,} word vectors (300-dim, L2-normalised).")
    return vectors


def build_network_for_layer(layer: str, exemplars: list[dict], vectors: dict, out_dir: str) -> None:
    n = len(exemplars)
    print("\n" + "=" * 60)
    print(f"Building network for layer '{layer}' ({n} exemplars)")
    print("=" * 60)

    identifier_column = next(
        (col for col in exemplars[0].keys() if col and col.strip().lower().endswith("id")),
        None,
    )
    if identifier_column is None:
        raise KeyError("Could not find an identifier column ending in 'ID' in leo.csv")
    exemplar_ids = [row[identifier_column] for row in exemplars]

    # ── STEP 1 – word-pair cosine similarities (vocab from this layer only) ──
    unique_words_per_feature: dict[str, set] = {feat: set() for feat in FEATURES}
    for row in exemplars:
        for feat in FEATURES:
            word = normalize_token(row[feat])
            if word:
                unique_words_per_feature[feat].add(word)

    for feat, words in unique_words_per_feature.items():
        in_vocab = sum(1 for w in words if lookup_vector(w, vectors) is not None)
        print(f"  {feat}: {len(words):>4} unique tokens, "
              f"{in_vocab} in vocab, {len(words) - in_vocab} truly OOV (→ sim=0)")

    all_unique_words = sorted({w for ws in unique_words_per_feature.values() for w in ws})

    cosine_sim_wordpairs: dict[tuple[str, str], float] = {}
    for i, w1 in enumerate(all_unique_words):
        v1 = lookup_vector(w1, vectors)
        cosine_sim_wordpairs[(w1, w1)] = 1.0 if v1 is not None else 0.0
        for j in range(i + 1, len(all_unique_words)):
            w2 = all_unique_words[j]
            v2 = lookup_vector(w2, vectors)
            if v1 is None or v2 is None:
                sim = 0.0
            else:
                sim = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            cosine_sim_wordpairs[(w1, w2)] = sim
            cosine_sim_wordpairs[(w2, w1)] = sim

    # ── STEP 2 – normalise to 0–0.2 scale ──
    normalized_cosine_sim_wordpairs = {
        pair: sim * SCALE for pair, sim in cosine_sim_wordpairs.items()
    }

    # ── STEP 3 – exemplar-pair similarity (sum over feature slots) ──
    cosine_sim_exemplars = np.zeros((n, n), dtype=np.float32)
    feature_contributions: dict[str, np.ndarray] = {}

    for feat in FEATURES:
        words_per_exemplar = [normalize_token(row[feat]) for row in exemplars]
        unique_words = sorted({w for w in words_per_exemplar if w})
        m = len(unique_words)
        word_to_idx = {w: i + 1 for i, w in enumerate(unique_words)}  # 0 = null/empty

        word_sim = np.zeros((m, m), dtype=np.float32)
        for i, w1 in enumerate(unique_words):
            word_sim[i, i] = normalized_cosine_sim_wordpairs.get((w1, w1), 0.0)
            for j in range(i + 1, m):
                w2 = unique_words[j]
                sim = normalized_cosine_sim_wordpairs.get(
                    (w1, w2), normalized_cosine_sim_wordpairs.get((w2, w1), 0.0))
                word_sim[i, j] = sim
                word_sim[j, i] = sim

        if feat == "Subject" and ENABLE_IMPERATIVE_BONUS:
            imp_indices = [i for i, w in enumerate(unique_words) if w in IMPERATIVE_SUBJECT_MARKERS]
            if imp_indices:
                for i in imp_indices:
                    for j in imp_indices:
                        word_sim[i, j] = SCALE

        word_sim_padded = np.zeros((m + 1, m + 1), dtype=np.float32)
        word_sim_padded[1:, 1:] = word_sim

        idx = np.array([word_to_idx.get(w, 0) for w in words_per_exemplar], dtype=np.int32)
        contrib = word_sim_padded[np.ix_(idx, idx)]
        feature_contributions[feat] = contrib
        cosine_sim_exemplars += contrib

    # ── STEP 4 – add word-order bonus → final adjacency matrix ──
    word_orders = np.array([row["Argument order"].strip() for row in exemplars])
    same_order = (word_orders[:, None] == word_orders[None, :])
    feature_contributions["Argument order"] = same_order.astype(np.float32) * WORD_ORDER_BONUS

    raw = cosine_sim_exemplars + same_order.astype(np.float32) * WORD_ORDER_BONUS
    exemplar_network = np.clip(raw, 0.0, 1.0).astype(np.float32)

    ii, jj = np.triu_indices(n, k=1)
    upper = exemplar_network[ii, jj]
    print(f"  Final matrix — min={upper.min():.4f} max={upper.max():.4f} mean={upper.mean():.4f}")

    # ── save output ──
    os.makedirs(out_dir, exist_ok=True)

    npy_path = os.path.join(out_dir, "exemplar_network.npy")
    np.save(npy_path, exemplar_network)

    df = pd.DataFrame(exemplar_network, index=exemplar_ids, columns=exemplar_ids)
    pkl_path = os.path.join(out_dir, "exemplar_network.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)

    contrib_path = os.path.join(out_dir, "exemplar_feature_contributions.npz")
    np.savez_compressed(contrib_path, **feature_contributions)

    meta_df = pd.DataFrame(exemplars)
    if identifier_column != "ID":
        meta_df = meta_df.rename(columns={identifier_column: "ID"})
    cols = ["ID"] + [c for c in meta_df.columns if c != "ID"]
    meta_df = meta_df[cols]
    meta_path = os.path.join(out_dir, "exemplar_metadata.csv")
    meta_df.to_csv(meta_path, index=False, sep=";")

    print(f"  → {npy_path}")
    print(f"  → {pkl_path}")
    print(f"  → {contrib_path}")
    print(f"  → {meta_path}")


def main() -> None:
    vectors = load_vectors(VEC_PATH)

    print("Loading exemplars …")
    with open(DATA_PATH, encoding="utf-8") as fh:
        all_exemplars = list(csv.DictReader(fh, delimiter=";"))
    print(f"  Loaded {len(all_exemplars):,} exemplars total.")

    for layer in LAYERS:
        layer_exemplars = [row for row in all_exemplars if row["network_layer"].strip() == layer]
        if not layer_exemplars:
            print(f"\nWARNING: no exemplars found for layer '{layer}' — skipping.")
            continue
        out_dir = os.path.join(GEN_NETWORKS_DIR, layer)
        build_network_for_layer(layer, layer_exemplars, vectors, out_dir)

    print("\nDone. All four layer networks are ready.")


if __name__ == "__main__":
    main()
