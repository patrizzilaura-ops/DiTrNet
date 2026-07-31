"""
build_exemplar_network.py
=========================
Builds the semantic similarity network for all exemplars in input.csv.

The script proceeds in four steps:

  STEP 1 – Word-pair cosine similarities
          For each of the four feature slots (Subject, Verb type, DO, AO),
          look up the FastText vectors from corpus_vectors.vec and compute
          the cosine similarity for every unique word pair within the same
          slot. Words absent from the vocabulary receive similarity = 0.

  STEP 2 – Normalise to 0–0.2 scale
          Multiply every cosine similarity by 0.2, so that two identical
          lexical items contribute exactly 0.2 to the exemplar score.

  STEP 3 – Exemplar-pair similarity (cosine_sim_exemplars)
          For every pair of exemplars, sum the normalised feature-slot
          similarities:
            score = sim(subj_i, subj_j) + sim(verb_i, verb_j)
                  + sim(do_i, do_j)   + sim(ao_i, ao_j)
          Maximum possible score at this stage: 4 × 0.2 = 0.8
          ADD: check for imperatives in the subj-slot; if both exemplars
          contain imperatives, add 0.2 for subj. 

  STEP 4 – Add word-order bonus (final adjacency matrix)
          If two exemplars share the same argument order, add 0.2.
          Maximum possible score for two fully identical exemplars: 1.0

Output
  generating_network/exemplar_network.pkl   – pandas DataFrame (ex1…exN)
  generating_network/exemplar_network.npy   – raw numpy float32 array
"""

import csv
import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path


# ── configuration ──────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_TAG  = os.environ.get("NETWORK_TAG", "input")
DATA_PATH = os.environ.get(
    "DATA_PATH",
    os.path.join(BASE_DIR, "data", f"{'leo.csv' if DATA_TAG == 'chi' else 'input.csv'}"),
)
VEC_PATH  = os.environ.get(
    "VEC_PATH",
    os.path.join(
        BASE_DIR,
        "corpus_vectors",
        "corpus_vectors_chi" if DATA_TAG == "chi" else "corpus_vectors_input",
        "corpus_vectors.vec",
    ),
)
OUT_DIR   = os.path.join(BASE_DIR, "generating_network")
OUT_SUFFIX = os.environ.get("OUT_SUFFIX", f"_{DATA_TAG}")
ENABLE_IMPERATIVE_BONUS = os.environ.get("ENABLE_IMPERATIVE_BONUS", "1").strip().lower() not in {"0", "false", "no"}

FEATURES         = ["Subject", "Verb", "DO", "AO"]
SCALE            = 0.2   # normalisation factor (Step 2)
WORD_ORDER_BONUS = 0.2   # same-word-order reward (Step 4)
IMPERATIVE_SUBJECT_MARKERS = {"[2s:imp]", "[imp:2s]"}


def normalize_token(token: str) -> str:
    """Strip a token, preserving its original casing.

    Bracketed markers (e.g. "[2s:imp]") are left untouched. Casing is kept
    as-is (rather than forced lowercase) because different .vec vocabularies
    use different conventions — e.g. corpus_vectors_input.vec is all-lowercase,
    while corpus_vectors_chi.vec preserves natural German capitalisation
    (nouns capitalised, verbs/pronouns lowercase). lookup_vector() below
    handles the case-insensitive matching against whichever vocabulary is
    loaded.
    """
    return token.strip()


def lookup_vector(token: str, vectors: dict) -> np.ndarray | None:
    """Case-insensitive vector lookup.

    Tries the token exactly as given, then all-lowercase, then with just the
    first letter capitalised (the German-noun convention) — whichever form
    matches the loaded .vec vocabulary.
    """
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


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – Word-pair cosine similarities
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1 – Word-pair cosine similarities")
print("=" * 60)

# Load and L2-normalise word vectors
print("Loading word vectors …")
vectors: dict[str, np.ndarray] = {}
with open(VEC_PATH, encoding="utf-8") as fh:
    fh.readline()                            # skip header line ("1027 300")
    for line in fh:
        parts = line.rstrip().split(" ")
        word  = parts[0]                     # stored lowercase in the .vec file
        vec   = np.array(parts[1:], dtype=np.float32)
        norm  = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            print(f"  WARNING: zero-norm vector for '{word}' — skipping normalisation.")
        vectors[word] = vec
print(f"  Loaded {len(vectors):,} word vectors (300-dim, L2-normalised).")

# Load exemplars
print("Loading exemplars …")
exemplars: list[dict] = []
with open(DATA_PATH, encoding="utf-8") as fh:
    for row in csv.DictReader(fh, delimiter=";"):
        exemplars.append(row)
n = len(exemplars)
print(f"  Loaded {n:,} exemplars.")

# Read permanent identifiers from the CSV's identifier column.
identifier_column = next(
    (col for col in exemplars[0].keys() if col and col.strip().lower().endswith("id")),
    None,
)
if identifier_column is None:
    raise KeyError("Could not find an identifier column ending in 'ID' in input.csv")
exemplar_ids = [row[identifier_column] for row in exemplars]
print(f"  Identifiers: {exemplar_ids[0]} … {exemplar_ids[-1]}")

# Collect unique (lowercased) words per feature slot
unique_words_per_feature: dict[str, set] = {feat: set() for feat in FEATURES}
for row in exemplars:
    for feat in FEATURES:
        word = normalize_token(row[feat])
        if word:
            unique_words_per_feature[feat].add(word)

for feat, words in unique_words_per_feature.items():
    in_vocab = sum(1 for w in words if lookup_vector(w, vectors) is not None)
    print(f"  {feat}: {len(words):>4} unique tokens, "
          f"{in_vocab} in vocab, {len(words)-in_vocab} truly OOV (→ sim=0)")

# Compute cosine similarity for all unique word pairs
all_unique_words = sorted({w for ws in unique_words_per_feature.values() for w in ws})
print(f"\nComputing cosine similarity for {len(all_unique_words):,} unique tokens …")

cosine_sim_wordpairs: dict[tuple[str, str], float] = {}
oov_pairs = 0
for i, w1 in enumerate(all_unique_words):
    v1 = lookup_vector(w1, vectors)
    cosine_sim_wordpairs[(w1, w1)] = 1.0 if v1 is not None else 0.0
    for j in range(i + 1, len(all_unique_words)):
        w2  = all_unique_words[j]
        v2  = lookup_vector(w2, vectors)
        if v1 is None or v2 is None:
            sim = 0.0
            oov_pairs += 1
        else:
            sim = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        cosine_sim_wordpairs[(w1, w2)] = sim
        cosine_sim_wordpairs[(w2, w1)] = sim

print(f"  {len(cosine_sim_wordpairs):,} word-pair entries "
      f"({oov_pairs:,} set to 0 due to OOV).")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – Normalise cosine similarities to 0–0.2 scale
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2 – Normalise cosine similarities (× 0.2)")
print("=" * 60)

normalized_cosine_sim_wordpairs = {
    pair: sim * SCALE
    for pair, sim in cosine_sim_wordpairs.items()
}
print(f"  Scaled {len(normalized_cosine_sim_wordpairs):,} word-pair similarities.")
print(f"  Check: identical words → {normalized_cosine_sim_wordpairs.get(('geben','geben'), '?'):.2f}  "
      f"| geben/zeigen → {normalized_cosine_sim_wordpairs.get(('geben','zeigen'), '?'):.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – Exemplar-pair similarity matrix (cosine_sim_exemplars)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3 – Exemplar-pair similarity (sum over 4 feature slots)")
print("=" * 60)

cosine_sim_exemplars = np.zeros((n, n), dtype=np.float32)

# Full (n × n) contribution matrix per feature, saved alongside the network so
# downstream analyses can read the final per-feature contributions (imperative
# subject credit already included) instead of recomputing them.
feature_contributions: dict[str, np.ndarray] = {}

for feat in FEATURES:
    print(f"  Processing feature: {feat} …")

    words_per_exemplar = [normalize_token(row[feat]) for row in exemplars]
    unique_words       = sorted({w for w in words_per_exemplar if w})
    m                  = len(unique_words)
    word_to_idx        = {w: i + 1 for i, w in enumerate(unique_words)}  # 0 = null/empty

    # Build compact (m × m) word-similarity sub-matrix
    word_sim = np.zeros((m, m), dtype=np.float32)
    for i, w1 in enumerate(unique_words):
        word_sim[i, i] = normalized_cosine_sim_wordpairs.get((w1, w1), 0.0)
        for j in range(i + 1, m):
            w2  = unique_words[j]
            sim = normalized_cosine_sim_wordpairs.get(
                    (w1, w2), normalized_cosine_sim_wordpairs.get((w2, w1), 0.0))
            word_sim[i, j] = sim
            word_sim[j, i] = sim

    # Imperative subject markers are OOV for the vector model. Treat matching
    # imperative subjects as an in-slot subject match so the contribution
    # remains part of subject connectivity (not a separate post-hoc component).
    if feat == "Subject" and ENABLE_IMPERATIVE_BONUS:
        imp_indices = [i for i, w in enumerate(unique_words) if w in IMPERATIVE_SUBJECT_MARKERS]
        if imp_indices:
            for i in imp_indices:
                for j in imp_indices:
                    word_sim[i, j] = SCALE

    # Pad: row/col 0 is the empty-slot sentinel (all zeros)
    word_sim_padded = np.zeros((m + 1, m + 1), dtype=np.float32)
    word_sim_padded[1:, 1:] = word_sim

    idx = np.array([word_to_idx.get(w, 0) for w in words_per_exemplar], dtype=np.int32)
    contrib = word_sim_padded[np.ix_(idx, idx)]
    feature_contributions[feat] = contrib
    cosine_sim_exemplars += contrib

# Count how many exemplar pairs received in-slot imperative subject credit.
if ENABLE_IMPERATIVE_BONUS:
    imperative_subject = np.array(
        [normalize_token(row["Subject"]) in IMPERATIVE_SUBJECT_MARKERS for row in exemplars],
        dtype=bool,
    )
    count = int(np.triu(np.outer(imperative_subject, imperative_subject), k=1).sum())
    if count > 0:
        print(f"  Applied imperative subject subject-slot credit (+{SCALE:.1f}) to {count:,} exemplar pairs.")
else:
    print("  Imperative subject subject-slot credit disabled by ENABLE_IMPERATIVE_BONUS=0.")

upper = cosine_sim_exemplars[np.triu_indices(n, k=1)]
print(f"\n  cosine_sim_exemplars — range: [{upper.min():.4f}, {upper.max():.4f}]  "
      f"mean: {upper.mean():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 – Add word-order bonus → final adjacency matrix
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 4 – Add word-order bonus (+0.2 if same argument order)")
print("=" * 60)

word_orders = np.array([row["Argument order"].strip() for row in exemplars])
same_order  = (word_orders[:, None] == word_orders[None, :])   # (n × n) bool
feature_contributions["Argument order"] = same_order.astype(np.float32) * WORD_ORDER_BONUS

raw = cosine_sim_exemplars + same_order.astype(np.float32) * WORD_ORDER_BONUS
if raw.min() < 0.0 or raw.max() > 1.0:
    print(f"  WARNING: values out of [0, 1] range before clipping! "
          f"min={raw.min():.6f}, max={raw.max():.6f}")
else:
    print(f"  OK: all values in [0, 1] range (min={raw.min():.4f}, max={raw.max():.4f}) — clip had no effect.")
exemplar_network = np.clip(raw, 0.0, 1.0).astype(np.float32)

# ── save final output ──────────────────────────────────────────────────────────
print("\nSaving exemplar_network …")

output_stem = f"exemplar_network{OUT_SUFFIX}"
metadata_stem = f"exemplar_metadata{OUT_SUFFIX}"

# numpy array
npy_path = os.path.join(OUT_DIR, f"{output_stem}.npy")
np.save(npy_path, exemplar_network)

# pandas DataFrame with ex1…exN labels (most useful for downstream work)
df = pd.DataFrame(exemplar_network, index=exemplar_ids, columns=exemplar_ids)
pkl_path = os.path.join(OUT_DIR, f"{output_stem}.pkl")
with open(pkl_path, "wb") as fh:
    pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)

print(f"  → {npy_path}")
print(f"  → {pkl_path}  (pandas DataFrame, index & columns = {exemplar_ids[0]}…{exemplar_ids[-1]})")

# Per-feature contribution matrices (imperative subject credit already applied
# to the Subject slot) — lets downstream analyses read the final, correct
# per-feature breakdown directly instead of recomputing it every time.
contrib_path = os.path.join(OUT_DIR, f"exemplar_feature_contributions{OUT_SUFFIX}.npz")
np.savez_compressed(contrib_path, **feature_contributions)
print(f"  → {contrib_path}  (per-feature contribution matrices: {', '.join(feature_contributions)})")

# metadata sidecar: input_all columns + ID, one row per exemplar
meta_path = os.path.join(OUT_DIR, f"{metadata_stem}.csv")
meta_df   = pd.DataFrame(exemplars)
if identifier_column != "ID":
    meta_df = meta_df.rename(columns={identifier_column: "ID"})
cols      = ["ID"] + [c for c in meta_df.columns if c != "ID"]
meta_df   = meta_df[cols]
meta_df.to_csv(meta_path, index=False, sep=";")
print(f"  → {meta_path}  (metadata sidecar, {len(meta_df)} rows)")

# ── summary stats ──────────────────────────────────────────────────────────────
ii, jj  = np.triu_indices(n, k=1)
upper   = exemplar_network[ii, jj]
tol     = 1e-5

print(f"\nFinal matrix stats (upper triangle, {len(upper):,} pairs):")
print(f"  min  = {upper.min():.4f}")
print(f"  max  = {upper.max():.4f}")
print(f"  mean = {upper.mean():.4f}")
print(f"\n  Pairs with score = 1.0 (fully identical incl. word order): "
      f"{np.sum(upper >= 1.0 - tol):,}")
print(f"  Pairs with score = 0.8 (identical lexis, different word order): "
      f"{np.sum(np.abs(upper - 0.8) < tol):,}")
print(f"  Pairs that received the +0.2 word-order bonus: "
      f"{int(same_order[ii, jj].sum()):,} ({100*same_order[ii,jj].mean():.2f}%)")

print("\nDone. exemplar_network is ready for network construction.")
