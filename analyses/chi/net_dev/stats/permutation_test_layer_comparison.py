"""
permutation_test_layer_comparison.py
=====================================
Tests whether the mean exemplar-pair similarity (= mean edge weight) differs
significantly between the four developmental-layer networks (n1, n2, n3, n4)
built in ../generating_networks/.

Why a node-label permutation test (and not a t-test / ANOVA / Kruskal-Wallis
on the raw edge weights, and not an edge-label permutation test either):

  Each network's edge weights are NOT independent observations: every
  exemplar (node) participates in many edges (n-1 of them), so edges that
  share a node are statistically dependent ("dyadic dependency" /
  pseudo-replication, see Krackhardt 1987; Snijders & Borgatti 1999). Any
  test that treats individual edges as independent samples - whether
  parametric (t-test, ANOVA) or a naive non-parametric edge-shuffling
  permutation test - drastically overstates the effective sample size and
  is anti-conservative (inflated Type-I error).

  A valid test must resample at the level of the NODE (exemplar), not the
  edge. This script:
    1. Builds ONE combined exemplar-pair similarity matrix across ALL 402
       exemplars (all four layers pooled), using exactly the same 4-step
       procedure as ../generating_networks/build_networks_by_layer.py
       (word-pair cosine similarity -> scale to 0-0.2 -> sum over
       Subject/Verb/DO/AO slots (+ imperative-subject bonus) -> + word-order
       bonus -> clip to [0,1]). This value is invariant to which "layer" an
       exemplar is nominally labelled with, so it can be reused for any
       regrouping of exemplars.
    2. For each of the 6 pairwise layer comparisons (n1-n2, n1-n3, n1-n4,
       n2-n3, n2-n4, n3-n4), pools the two layers' exemplars and computes
       the observed difference in mean within-group edge weight.
    3. Builds a null distribution for that difference by randomly
       re-partitioning the pooled exemplars into two groups of the same
       sizes as the original layers, 10,000 times, recomputing the
       difference in means each time directly from the precomputed
       similarity matrix (no re-computation of similarities needed, since
       they do not depend on group membership).
    4. Reports a two-sided permutation p-value (with the standard add-one
       correction, Phipson & Smyth 2010), a standardized effect size, and
       Holm-corrected p-values across the 6-comparison family.

Output (written into ./):
  layer_comparison_results.csv  - one row per pairwise comparison
  documentation.txt             - methods write-up for an academic paper

This script does not modify any file in ../generating_networks/.
"""

import csv
import os
from itertools import combinations

import numpy as np
import pandas as pd

# ── configuration (mirrors ../generating_networks/build_networks_by_layer.py) ──
STATS_DIR        = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR      = os.path.dirname(STATS_DIR)
CHI_DIR          = os.path.dirname(NET_DEV_DIR)
ANALYSES_DIR     = os.path.dirname(CHI_DIR)
BASE_DIR         = os.path.dirname(ANALYSES_DIR)
GEN_NETWORKS_DIR = os.path.join(NET_DEV_DIR, "generating_networks")

DATA_PATH = os.path.join(BASE_DIR, "data", "leo.csv")
VEC_PATH  = os.path.join(BASE_DIR, "corpus_vectors", "corpus_vectors_chi", "corpus_vectors.vec")

LAYERS   = ["n1", "n2", "n3", "n4"]
FEATURES = ["Subject", "Verb", "DO", "AO"]
SCALE            = 0.2
WORD_ORDER_BONUS = 0.2
IMPERATIVE_SUBJECT_MARKERS = {"[2s:imp]", "[imp:2s]"}
ENABLE_IMPERATIVE_BONUS = True

N_PERMUTATIONS = 10_000
RANDOM_SEED    = 42


def normalize_token(token: str) -> str:
    return token.strip()


def lookup_vector(token: str, vectors: dict) -> np.ndarray | None:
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
        fh.readline()
        for line in fh:
            parts = line.rstrip().split(" ")
            word  = parts[0]
            vec   = np.array(parts[1:], dtype=np.float32)
            norm  = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors[word] = vec
    print(f"  Loaded {len(vectors):,} word vectors.")
    return vectors


def build_similarity_matrix(exemplars: list[dict], vectors: dict) -> np.ndarray:
    """Replicates STEPS 1-4 of build_networks_by_layer.py over an arbitrary
    (here: pooled, cross-layer) list of exemplars, returning the n x n
    exemplar-pair similarity ("edge weight") matrix."""
    n = len(exemplars)

    unique_words_per_feature: dict[str, set] = {feat: set() for feat in FEATURES}
    for row in exemplars:
        for feat in FEATURES:
            word = normalize_token(row[feat])
            if word:
                unique_words_per_feature[feat].add(word)
    all_unique_words = sorted({w for ws in unique_words_per_feature.values() for w in ws})

    cosine_sim_wordpairs: dict[tuple[str, str], float] = {}
    for i, w1 in enumerate(all_unique_words):
        v1 = lookup_vector(w1, vectors)
        cosine_sim_wordpairs[(w1, w1)] = 1.0 if v1 is not None else 0.0
        for j in range(i + 1, len(all_unique_words)):
            w2 = all_unique_words[j]
            v2 = lookup_vector(w2, vectors)
            sim = 0.0 if (v1 is None or v2 is None) else float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            cosine_sim_wordpairs[(w1, w2)] = sim
            cosine_sim_wordpairs[(w2, w1)] = sim

    normalized_cosine_sim_wordpairs = {pair: sim * SCALE for pair, sim in cosine_sim_wordpairs.items()}

    exemplar_sim = np.zeros((n, n), dtype=np.float32)
    for feat in FEATURES:
        words_per_exemplar = [normalize_token(row[feat]) for row in exemplars]
        unique_words = sorted({w for w in words_per_exemplar if w})
        m = len(unique_words)
        word_to_idx = {w: i + 1 for i, w in enumerate(unique_words)}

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
            for i in imp_indices:
                for j in imp_indices:
                    word_sim[i, j] = SCALE

        word_sim_padded = np.zeros((m + 1, m + 1), dtype=np.float32)
        word_sim_padded[1:, 1:] = word_sim
        idx = np.array([word_to_idx.get(w, 0) for w in words_per_exemplar], dtype=np.int32)
        exemplar_sim += word_sim_padded[np.ix_(idx, idx)]

    word_orders = np.array([row["Argument order"].strip() for row in exemplars])
    same_order = (word_orders[:, None] == word_orders[None, :]).astype(np.float32)

    return np.clip(exemplar_sim + same_order * WORD_ORDER_BONUS, 0.0, 1.0).astype(np.float32)


def mean_upper_triangle(matrix: np.ndarray) -> float:
    n = matrix.shape[0]
    ii, jj = np.triu_indices(n, k=1)
    return float(matrix[ii, jj].mean())


def validate_against_existing(all_exemplars: list[dict], combined_matrix: np.ndarray,
                               layer_indices: dict[str, np.ndarray]) -> None:
    """Sanity check: slicing the pooled matrix down to one layer's exemplars
    must reproduce ../generating_networks/<layer>/exemplar_network.npy."""
    print("\nValidating pooled similarity matrix against existing per-layer networks …")
    for layer in LAYERS:
        existing_path = os.path.join(GEN_NETWORKS_DIR, layer, "exemplar_network.npy")
        if not os.path.exists(existing_path):
            print(f"  {layer}: no existing matrix found, skipping check.")
            continue
        existing = np.load(existing_path)
        idx = layer_indices[layer]
        sliced = combined_matrix[np.ix_(idx, idx)]
        max_abs_diff = float(np.max(np.abs(sliced - existing)))
        status = "OK" if max_abs_diff < 1e-5 else "MISMATCH"
        print(f"  {layer}: max abs diff = {max_abs_diff:.2e}  [{status}]")


def permutation_test(matrix: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray,
                      n_perm: int, rng: np.random.Generator) -> dict:
    n_a, n_b = len(idx_a), len(idx_b)
    pooled_idx = np.concatenate([idx_a, idx_b])
    n_pool = len(pooled_idx)

    sub = matrix[np.ix_(pooled_idx, pooled_idx)]  # pooled similarity matrix, shape (n_pool, n_pool)
    diag = np.diag(sub)

    # observed statistic (true group membership = first n_a / last n_b entries)
    mean_a_obs = mean_upper_triangle(sub[:n_a, :n_a])
    mean_b_obs = mean_upper_triangle(sub[n_a:, n_a:])
    observed_diff = mean_a_obs - mean_b_obs

    # null distribution: random re-partitions of the pooled nodes into groups
    # of size n_a / n_b, vectorised via a quadratic-form trick so all
    # n_perm permutations are evaluated with a single matrix multiply.
    rand_vals = rng.random((n_perm, n_pool))
    ranks = np.argsort(np.argsort(rand_vals, axis=1), axis=1)
    label_a = (ranks < n_a).astype(np.float32)          # (n_perm, n_pool), n_a ones per row

    sl = label_a @ sub                                   # (n_perm, n_pool)
    quad_a = np.sum(sl * label_a, axis=1)                # label_a^T . sub . label_a
    diag_a = label_a @ diag
    sum_offdiag_a = 0.5 * (quad_a - diag_a)
    pairs_a = n_a * (n_a - 1) / 2
    mean_a_perm = sum_offdiag_a / pairs_a

    label_b = 1.0 - label_a
    sl_b = label_b @ sub
    quad_b = np.sum(sl_b * label_b, axis=1)
    diag_b = label_b @ diag
    sum_offdiag_b = 0.5 * (quad_b - diag_b)
    pairs_b = n_b * (n_b - 1) / 2
    mean_b_perm = sum_offdiag_b / pairs_b

    diff_perm = mean_a_perm - mean_b_perm

    # two-sided permutation p-value with add-one correction (Phipson & Smyth 2010)
    p_value = (1 + np.sum(np.abs(diff_perm) >= np.abs(observed_diff))) / (n_perm + 1)
    null_std = float(np.std(diff_perm, ddof=1))
    standardized_effect = observed_diff / null_std if null_std > 0 else float("nan")

    return {
        "n_A": n_a,
        "n_B": n_b,
        "mean_edge_weight_A": mean_a_obs,
        "mean_edge_weight_B": mean_b_obs,
        "observed_difference_A_minus_B": observed_diff,
        "n_permutations": n_perm,
        "p_value_two_sided": p_value,
        "null_mean": float(np.mean(diff_perm)),
        "null_std": null_std,
        "standardized_effect_size": standardized_effect,
        "null_2.5pct": float(np.percentile(diff_perm, 2.5)),
        "null_97.5pct": float(np.percentile(diff_perm, 97.5)),
    }


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm (1979) step-down Bonferroni correction."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        raw = p_values[i] * (m - rank)
        running_max = max(running_max, raw)
        adjusted[i] = min(running_max, 1.0)
    return adjusted.tolist()


def main() -> None:
    vectors = load_vectors(VEC_PATH)

    print("Loading exemplars …")
    with open(DATA_PATH, encoding="utf-8") as fh:
        all_exemplars = list(csv.DictReader(fh, delimiter=";"))
    print(f"  Loaded {len(all_exemplars):,} exemplars total.")

    pooled_exemplars = [row for row in all_exemplars if row["network_layer"].strip() in LAYERS]
    print(f"  {len(pooled_exemplars):,} exemplars belong to layers {LAYERS}.")

    print("\nBuilding combined (all-layers-pooled) exemplar-pair similarity matrix …")
    combined_matrix = build_similarity_matrix(pooled_exemplars, vectors)

    layer_indices = {
        layer: np.array([i for i, row in enumerate(pooled_exemplars)
                          if row["network_layer"].strip() == layer])
        for layer in LAYERS
    }
    for layer in LAYERS:
        print(f"  {layer}: {len(layer_indices[layer])} exemplars")

    validate_against_existing(pooled_exemplars, combined_matrix, layer_indices)

    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for layer_a, layer_b in combinations(LAYERS, 2):
        print(f"\nPermutation test: {layer_a} vs {layer_b} ({N_PERMUTATIONS:,} permutations) …")
        result = permutation_test(
            combined_matrix, layer_indices[layer_a], layer_indices[layer_b],
            N_PERMUTATIONS, rng,
        )
        row = {"layer_A": layer_a, "layer_B": layer_b, **result}
        rows.append(row)
        print(f"  mean({layer_a})={result['mean_edge_weight_A']:.4f}  "
              f"mean({layer_b})={result['mean_edge_weight_B']:.4f}  "
              f"diff={result['observed_difference_A_minus_B']:+.4f}  "
              f"p={result['p_value_two_sided']:.4f}")

    p_values = [r["p_value_two_sided"] for r in rows]
    holm_p = holm_correction(p_values)
    for row, hp in zip(rows, holm_p):
        row["p_value_holm_corrected"] = hp

    df = pd.DataFrame(rows)
    column_order = [
        "layer_A", "layer_B", "n_A", "n_B",
        "mean_edge_weight_A", "mean_edge_weight_B", "observed_difference_A_minus_B",
        "n_permutations", "p_value_two_sided", "p_value_holm_corrected",
        "standardized_effect_size", "null_mean", "null_std", "null_2.5pct", "null_97.5pct",
    ]
    df = df[column_order]
    float_cols = df.select_dtypes(include="float").columns
    df[float_cols] = df[float_cols].round(6)
    out_csv = os.path.join(STATS_DIR, "layer_comparison_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
