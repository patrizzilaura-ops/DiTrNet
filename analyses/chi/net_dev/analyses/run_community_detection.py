"""
run_community_detection.py
============================
Runs Leiden community detection (modularity optimisation) on each of the
four "network_layer" child networks (n1, n2, n3, n4).

Method
------
  - Each exemplar network is a fully weighted, undirected graph (edge weight
    = pairwise similarity score in [0, 1]).
  - Communities are detected with the Leiden algorithm
    (leidenalg.ModularityVertexPartition, weighted by edge weight, seed=42).
  - Overall partition modularity (Q) is computed with igraph's weighted
    modularity function.
  - Because every network here is ~100% dense, a *count* of edges leaving a
    community would simply track community sizes and carry no structural
    information. "Connections to exemplars outside the community" are
    therefore measured as the *sum of edge weights* (total similarity
    strength) from a community to the rest of the network — consistent with
    how "node strength" is defined elsewhere in this project (sum of edge
    weights). The community summary reports, for each community, its total
    external edge-weight and which other community it is most strongly
    connected to (by summed edge weight), as a percentage of that total.

Only communities with >= MIN_COMMUNITY_SIZE exemplars are included in the
per-community feature/connection summary (the per-exemplar CSV lists every
exemplar's community regardless of size).

Network source (per layer)
  ../generating_networks/<layer>/exemplar_network.npy
  ../generating_networks/<layer>/exemplar_metadata.csv

Output (per layer, written into ./<layer>/community detection/)
  <layer>_exemplars_with_community.csv  – every exemplar (like leo.csv) + "Community" column
  <layer>_community_summary.csv         – per-community size, modularity, top
                                           feature per slot, external connections
"""

import os
from collections import Counter

import numpy as np
import pandas as pd
import igraph as ig
import leidenalg as la

ANALYSES_DIR = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR  = os.path.dirname(ANALYSES_DIR)
GEN_DIR      = os.path.join(NET_DEV_DIR, "generating_networks")

LAYERS = ["n1", "n2", "n3", "n4"]
FEATURE_SLOTS = ["Subject", "Verb", "DO", "AO", "Argument order"]
MIN_COMMUNITY_SIZE = 10
SEED = 42


def load_layer_network(layer: str):
    layer_gen_dir = os.path.join(GEN_DIR, layer)
    matrix = np.load(os.path.join(layer_gen_dir, "exemplar_network.npy"))
    meta = pd.read_csv(os.path.join(layer_gen_dir, "exemplar_metadata.csv"), sep=";", dtype=str)
    return matrix, meta


def detect_communities(matrix: np.ndarray) -> tuple[list[int], float]:
    """Runs Leiden (modularity) on the weighted adjacency matrix.

    Returns (membership, modularity) where membership[i] is the 0-indexed
    community id of node i, and modularity is the overall weighted Q value.
    """
    n = matrix.shape[0]
    mat = matrix.copy()
    np.fill_diagonal(mat, 0.0)

    g = ig.Graph.Weighted_Adjacency(mat.tolist(), mode="undirected", attr="weight", loops="ignore")

    partition = la.find_partition(
        g, la.ModularityVertexPartition, weights="weight", seed=SEED, n_iterations=-1,
    )
    membership = partition.membership
    modularity = g.modularity(membership, weights="weight")
    return membership, modularity


def most_frequent_value(values: list) -> tuple[str, int]:
    """Returns (most_frequent_value, count), ignoring blank/empty entries."""
    cleaned = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    if not cleaned:
        return "", 0
    counter = Counter(cleaned)
    value, count = counter.most_common(1)[0]
    return value, count


def build_community_summary(
    meta: pd.DataFrame, membership: list[int], matrix: np.ndarray, modularity: float,
) -> pd.DataFrame:
    n = matrix.shape[0]
    membership_arr = np.array(membership)
    community_ids = sorted(set(membership))
    sizes = {cid: int(np.sum(membership_arr == cid)) for cid in community_ids}

    total_communities_all = len(community_ids)
    reported_ids = [cid for cid in community_ids if sizes[cid] >= MIN_COMMUNITY_SIZE]
    total_communities_reported = len(reported_ids)

    rows = []
    for cid in sorted(reported_ids, key=lambda c: -sizes[c]):
        member_mask = membership_arr == cid
        member_idx = np.where(member_mask)[0]
        size = sizes[cid]

        row = {
            "Community": cid + 1,  # 1-indexed for readability
            "Size": size,
            "Modularity": round(modularity, 6),
            "Total_communities_detected": total_communities_all,
            "Total_communities_reported": total_communities_reported,
        }

        for feat in FEATURE_SLOTS:
            col = "Verb" if feat == "Verb" else feat
            values = meta.iloc[member_idx][col].tolist()
            top_value, top_count = most_frequent_value(values)
            pct = (top_count / size * 100) if size else 0.0
            feat_key = feat.replace(" ", "")
            row[f"Most_frequent_{feat_key}"] = top_value
            row[f"{feat_key}_count"] = top_count
            row[f"{feat_key}_pct"] = round(pct, 1)

        # ── external connections (sum of edge weight to nodes outside cid) ──
        external_mask = ~member_mask
        # sum of weights from every member of this community to every node
        # outside it (matrix is symmetric, so summing rows is equivalent to
        # summing the cut between the two node sets).
        sub = matrix[np.ix_(member_idx, np.where(external_mask)[0])]
        total_external_weight = float(sub.sum())

        weight_per_target_community: dict[int, float] = {}
        for other_cid in community_ids:
            if other_cid == cid:
                continue
            other_idx = np.where(membership_arr == other_cid)[0]
            if len(other_idx) == 0:
                continue
            w = float(matrix[np.ix_(member_idx, other_idx)].sum())
            weight_per_target_community[other_cid] = w

        if weight_per_target_community and total_external_weight > 0:
            top_target_cid, top_target_weight = max(
                weight_per_target_community.items(), key=lambda kv: kv[1]
            )
            top_target_pct = top_target_weight / total_external_weight * 100
            summary_str = (
                f"{total_external_weight:.2f} connections outside of community, of which "
                f"{top_target_weight:.2f} ({top_target_pct:.1f}%) to community {top_target_cid + 1}"
            )
        else:
            top_target_cid = None
            top_target_weight = 0.0
            top_target_pct = 0.0
            summary_str = f"{total_external_weight:.2f} connections outside of community"

        row["External_connections_total_weight"] = round(total_external_weight, 2)
        row["Most_connected_community"] = (top_target_cid + 1) if top_target_cid is not None else ""
        row["Most_connected_weight"] = round(top_target_weight, 2)
        row["Most_connected_pct"] = round(top_target_pct, 1)
        row["External_connections_summary"] = summary_str

        rows.append(row)

    return pd.DataFrame(rows)


def process_layer(layer: str) -> None:
    print("\n" + "#" * 65)
    print(f"# Layer '{layer}'")
    print("#" * 65)

    matrix, meta = load_layer_network(layer)
    membership, modularity = detect_communities(matrix)

    membership_arr = np.array(membership)
    sizes = Counter(membership)
    n_communities = len(sizes)
    n_reported = sum(1 for c, s in sizes.items() if s >= MIN_COMMUNITY_SIZE)

    print(f"  Nodes                 : {matrix.shape[0]}")
    print(f"  Communities detected  : {n_communities}")
    print(f"  Communities >= {MIN_COMMUNITY_SIZE} members: {n_reported}")
    print(f"  Modularity (Q)        : {modularity:.6f}")
    print(f"  Community sizes       : {sorted(sizes.values(), reverse=True)}")

    out_dir = os.path.join(ANALYSES_DIR, layer, "community detection")
    os.makedirs(out_dir, exist_ok=True)

    # ── CSV 1: every exemplar + its community ──
    exemplars_out = meta.copy()
    exemplars_out["Community"] = membership_arr + 1  # 1-indexed
    exemplars_path = os.path.join(out_dir, f"{layer}_exemplars_with_community.csv")
    exemplars_out.to_csv(exemplars_path, index=False, sep=";", encoding="utf-8")
    print(f"  -> {exemplars_path}")

    # ── CSV 2: community summary (size >= MIN_COMMUNITY_SIZE only) ──
    summary_df = build_community_summary(meta, membership, matrix, modularity)
    summary_path = os.path.join(out_dir, f"{layer}_community_summary.csv")
    summary_df.to_csv(summary_path, index=False, sep=";", encoding="utf-8")
    print(f"  -> {summary_path}")


def main() -> None:
    for layer in LAYERS:
        process_layer(layer)
    print("\nDone. Community detection complete for all four layers.")


if __name__ == "__main__":
    main()
