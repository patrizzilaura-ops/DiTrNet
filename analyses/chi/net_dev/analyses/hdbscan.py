"""
hdbscan.py
==========
Runs HDBSCAN clustering on each of the four "network_layer" child networks
(n1, n2, n3, n4), as an alternative to the Leiden community detection in
run_community_detection.py.

Method
------
  - HDBSCAN works on distances, not similarities, so each exemplar-similarity
    matrix (values in [0, 1], higher = more similar) is converted to a
    distance matrix as `distance = 1 - similarity` (higher similarity ->
    smaller distance).
  - sklearn.cluster.HDBSCAN is run with metric="precomputed" directly on
    that distance matrix.
  - min_cluster_size=10 (mirrors the >=10-exemplar threshold used for the
    Leiden community summaries). min_samples is set explicitly to 2
    (sklearn's default sets min_samples = min_cluster_size, which was found
    to be too strict here and left 3 of the 4 layers with zero clusters).
  - Points that HDBSCAN doesn't assign to any cluster are labelled "noise"
    (cluster = -1) and are reported separately, not folded into a cluster.

Output (per layer, written into ./<layer>/HDBSCAN/)
  <layer>_exemplars_by_cluster.csv        – every exemplar (like leo.csv) + "Cluster" column (1-indexed, "Noise" for -1) + "Membership_Probability".
                                             Also, treating noise as its own group exactly like a cluster: "Node_strength" (total incoming
                                             edge weight from the whole network, including noise), "Within_cluster_strength"
                                             (incoming edge weight from other nodes in the same group), "Avg_within_cluster_edge_weight"
                                             (Within_cluster_strength / (group size - 1)), "Avg_outside_cluster_edge_weight"
                                             (incoming edge weight from nodes outside the group / number of such nodes), and
                                             "Within_minus_outside_avg" (the difference between the two averages). The whole
                                             file is sorted by Avg_within_cluster_edge_weight (descending).
  <layer>_cluster_summary.csv             – per-cluster size, avg. membership probability, intra-cluster edge-weight mean/median/SD, most frequent feature per slot; plus a "Full network" row with the same edge-weight/feature stats for the entire layer network
  <layer>_hdbscan_edge_weight_boxplot.png – intra-cluster edge-weight distributions vs. that layer's own full network (baseline)
  <layer>_hdbscan_network_visualization.png – network layout coloured by cluster; edges below EDGE_WEIGHT_THRESHOLD are hidden, edge width scales with weight
"""

import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import networkx as nx
from sklearn.cluster import HDBSCAN

ANALYSES_DIR = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR  = os.path.dirname(ANALYSES_DIR)
GEN_DIR      = os.path.join(NET_DEV_DIR, "generating_networks")

LAYERS = ["n1", "n2", "n3", "n4"]
FEATURE_SLOTS = ["Subject", "Verb", "DO", "AO", "Argument order"]
MIN_CLUSTER_SIZE = 10
MIN_SAMPLES = 2

# Edges with weight below this (i.e. distance = 1 - weight > 0.79) are hidden
# in the network visualization.
EDGE_WEIGHT_THRESHOLD = 0.2

# Per-layer rotation (degrees, counter-clockwise) applied to the network
# layout only (not the legend/title) in the cluster visualization.
LAYER_ROTATION_DEGREES = {"n2": 270}

# Shared y-axis scale across all four boxplots (edge weights are similarity
# scores in [0, 1]).
Y_MIN, Y_MAX = 0.0, 1.0


def load_layer_network(layer: str):
    layer_gen_dir = os.path.join(GEN_DIR, layer)
    matrix = np.load(os.path.join(layer_gen_dir, "exemplar_network.npy"))
    meta = pd.read_csv(os.path.join(layer_gen_dir, "exemplar_metadata.csv"), sep=";", dtype=str)
    return matrix, meta


def run_hdbscan(matrix: np.ndarray) -> np.ndarray:
    """Converts similarity -> distance (1 - similarity) and clusters with HDBSCAN.

    Returns labels array: -1 = noise, 0..k-1 = cluster ids (sklearn convention).
    """
    n = matrix.shape[0]
    distance = 1.0 - matrix
    np.fill_diagonal(distance, 0.0)
    distance = np.clip(distance, 0.0, None)

    clusterer = HDBSCAN(metric="precomputed", min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES)
    labels = clusterer.fit_predict(distance)
    return labels, clusterer


def most_frequent_value(values: list) -> tuple[str, int]:
    """Returns (most_frequent_value, count), ignoring blank/empty entries."""
    cleaned = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    if not cleaned:
        return "", 0
    counter = Counter(cleaned)
    value, count = counter.most_common(1)[0]
    return value, count


def upper_triangle_values(matrix: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
    sub = matrix if idx is None else matrix[np.ix_(idx, idx)]
    n = sub.shape[0]
    ii, jj = np.triu_indices(n, k=1)
    return sub[ii, jj]


def build_cluster_summary(meta: pd.DataFrame, matrix: np.ndarray, labels: np.ndarray, clusterer: HDBSCAN) -> pd.DataFrame:
    n_noise = int(np.sum(labels == -1))
    cluster_ids = sorted(c for c in set(labels) if c != -1)
    n_total = matrix.shape[0]

    def edge_weight_stats(idx: np.ndarray | None) -> dict:
        edge_weights = upper_triangle_values(matrix, idx)
        return {
            "Edge_Weight_Mean": round(float(np.mean(edge_weights)), 6) if edge_weights.size else "",
            "Edge_Weight_Median": round(float(np.median(edge_weights)), 6) if edge_weights.size else "",
            "Edge_Weight_SD": round(float(np.std(edge_weights, ddof=1)), 6) if edge_weights.size > 1 else "",
        }

    def feature_slot_columns(idx: np.ndarray, size: int) -> dict:
        cols = {}
        values_by_feat = meta.iloc[idx] if idx is not None else meta
        for feat in FEATURE_SLOTS:
            values = values_by_feat[feat].tolist()
            top_value, top_count = most_frequent_value(values)
            pct = (top_count / size * 100) if size else 0.0
            feat_key = feat.replace(" ", "")
            cols[f"Most_frequent_{feat_key}"] = top_value
            cols[f"{feat_key}_count"] = top_count
            cols[f"{feat_key}_pct"] = round(pct, 1)
        return cols

    rows = []
    for cid in cluster_ids:
        idx = np.where(labels == cid)[0]
        size = len(idx)
        # sklearn's HDBSCAN doesn't expose cluster_persistence_; use the mean
        # per-point membership probability instead (1.0 = solidly in the
        # cluster's core, lower = closer to the cluster's boundary/noise).
        avg_probability = float(np.mean(clusterer.probabilities_[idx]))

        row = {
            "Cluster": cid + 1,  # 1-indexed for readability
            "Size": size,
            "Avg_Membership_Probability": round(avg_probability, 6),
            **edge_weight_stats(idx),
            **feature_slot_columns(idx, size),
        }
        rows.append(row)

    # Append a "Noise" row so outlier count stays visible without treating it as a cluster.
    if n_noise > 0:
        idx = np.where(labels == -1)[0]
        row = {
            "Cluster": "Noise",
            "Size": n_noise,
            "Avg_Membership_Probability": "",
            **edge_weight_stats(idx),
            **feature_slot_columns(idx, n_noise),
        }
        rows.append(row)

    # Append a "Full network" row summarizing the entire layer network (all exemplars, not just this cluster/noise split).
    row = {
        "Cluster": "Full network",
        "Size": n_total,
        "Avg_Membership_Probability": "",
        **edge_weight_stats(None),
        **feature_slot_columns(None, n_total),
    }
    rows.append(row)

    return pd.DataFrame(rows)


def plot_edge_weight_boxplot(layer: str, matrix: np.ndarray, labels: np.ndarray, out_dir: str) -> None:
    cluster_ids = sorted(c for c in set(labels) if c != -1)

    box_data, box_labels = [], []
    for cid in cluster_ids:
        idx = np.where(labels == cid)[0]
        box_data.append(upper_triangle_values(matrix, idx))
        box_labels.append(f"Cluster {cid + 1}\n(n={len(idx)})")

    n_noise = int(np.sum(labels == -1))
    if n_noise > 0:
        idx = np.where(labels == -1)[0]
        box_data.append(upper_triangle_values(matrix, idx))
        box_labels.append(f"Noise\n(n={n_noise})")

    n_full = matrix.shape[0]
    box_data.append(upper_triangle_values(matrix))
    box_labels.append(f"Full network ({layer})\n(n={n_full})")

    fig, ax = plt.subplots(figsize=(2.2 * len(box_data) + 2, 6))
    bp = ax.boxplot(box_data, tick_labels=box_labels, patch_artist=True, showfliers=True)

    colors = plt.cm.tab10(np.linspace(0, 1, len(cluster_ids)))
    for i, patch in enumerate(bp["boxes"][:len(cluster_ids)]):
        patch.set_facecolor(colors[i])
        patch.set_alpha(0.7)
    if n_noise > 0:
        bp["boxes"][len(cluster_ids)].set_facecolor("darkgrey")
        bp["boxes"][len(cluster_ids)].set_alpha(0.7)
    bp["boxes"][-1].set_facecolor("lightgrey")
    bp["boxes"][-1].set_alpha(0.9)

    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_ylabel("Edge weight (similarity score)", fontsize=12)
    ax.set_title(
        f"Intra-cluster edge weight distribution (HDBSCAN) — Child ({layer})\n"
        f"vs. full {layer} network",
        fontsize=13,
    )
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), fontsize=9)
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"{layer}_hdbscan_edge_weight_boxplot.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  -> {out_path}")


def plot_network_by_cluster(layer: str, matrix: np.ndarray, ids: list, labels: np.ndarray,
                             probabilities: np.ndarray, out_dir: str) -> None:
    n_nodes = matrix.shape[0]
    mat = matrix.copy()
    np.fill_diagonal(mat, 0.0)

    G = nx.Graph()
    for idx, node_id in enumerate(ids):
        G.add_node(node_id)

    rows, cols = np.triu_indices(n_nodes, k=1)
    weights = mat[rows, cols]
    keep = weights >= EDGE_WEIGHT_THRESHOLD
    kept_rows, kept_cols, kept_weights = rows[keep], cols[keep], weights[keep]
    for r, c, w in zip(kept_rows, kept_cols, kept_weights):
        G.add_edge(ids[r], ids[c], weight=float(w))

    cluster_ids = sorted(c for c in set(labels) if c != -1)
    n_clusters = len(cluster_ids)
    label_by_node = {node_id: int(lab) for node_id, lab in zip(ids, labels)}

    # Layout-only edge weights: since the underlying graph is near-fully
    # dense, a plain spring_layout on raw similarity weights pulls every
    # node towards the same centre. To make clusters visually separate,
    # boost the attraction of intra-cluster edges and suppress edges that
    # cross clusters (or touch noise) for layout purposes only — the
    # original weights are still used for drawing edge width/alpha below.
    for r, c, w in zip(kept_rows, kept_cols, kept_weights):
        u, v = ids[r], ids[c]
        same_cluster = label_by_node[u] == label_by_node[v] and label_by_node[u] != -1
        G[u][v]["layout_weight"] = float(w) * (4.0 if same_cluster else 0.05)

    # Seed the layout with each cluster anchored to its own point on a
    # circle (noise anchored at the centre) so spring_layout has a strong
    # starting bias to keep same-cluster nodes grouped together.
    rng = np.random.default_rng(42)
    radius = max(3.0, n_clusters * 1.5)
    anchor = {}
    for i, cid in enumerate(cluster_ids):
        angle = 2 * np.pi * i / max(n_clusters, 1)
        anchor[cid] = np.array([radius * np.cos(angle), radius * np.sin(angle)])
    anchor[-1] = np.array([0.0, 0.0])

    pos_init = {node_id: anchor[int(lab)] + rng.normal(scale=0.5, size=2)
                for node_id, lab in zip(ids, labels)}

    pos = nx.spring_layout(G, pos=pos_init, weight="layout_weight",
                            k=1.0 / np.sqrt(n_nodes), iterations=100, seed=42)
    pos_arr = np.array([pos[node_id] for node_id in ids])

    # Rotate the layout only (legend/title are unaffected) for layers that
    # need a different orientation to display more clearly.
    rotation_degrees = LAYER_ROTATION_DEGREES.get(layer, 0)
    if rotation_degrees:
        theta = np.radians(rotation_degrees)
        rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                                     [np.sin(theta), np.cos(theta)]])
        pos_arr = pos_arr @ rotation_matrix.T

    palette = plt.cm.tab10(np.linspace(0, 1, max(len(cluster_ids), 1)))
    color_map = {cid: palette[i] for i, cid in enumerate(cluster_ids)}
    node_colors = [color_map[c] if c != -1 else (0.6, 0.6, 0.6, 1.0) for c in labels]

    # Exemplars with a membership probability of exactly 1 (solidly core to
    # their cluster) are highlighted: drawn larger, with a thicker black
    # ring, on top of the rest.
    is_core = probabilities >= 1.0
    core_mask = np.asarray(is_core)
    other_mask = ~core_mask

    fig, ax = plt.subplots(figsize=(16, 16))

    segments = np.stack([pos_arr[kept_rows], pos_arr[kept_cols]], axis=1)
    # Edge width scales directly with similarity weight (stronger edge -> thicker line).
    edge_lc = LineCollection(segments, colors="grey", linewidths=kept_weights * 4.0, alpha=0.15)
    ax.add_collection(edge_lc)

    node_colors_arr = np.array(node_colors)
    ax.scatter(pos_arr[other_mask, 0], pos_arr[other_mask, 1], s=40, c=node_colors_arr[other_mask],
               linewidths=0.4, edgecolors="black", zorder=3)
    ax.scatter(pos_arr[core_mask, 0], pos_arr[core_mask, 1], s=140, c=node_colors_arr[core_mask],
               linewidths=1.8, edgecolors="black", zorder=4)

    cluster_sizes = Counter(int(lab) for lab in labels if lab != -1)
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=color_map[cid],
               markeredgecolor="black", markersize=10, label=f"Cluster {cid + 1} (n={cluster_sizes[cid]})")
        for cid in cluster_ids
    ]
    n_noise = int(np.sum(labels == -1))
    if n_noise > 0:
        legend_handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.6, 0.6, 0.6, 1.0),
                   markeredgecolor="black", markersize=10, label=f"Noise (n={n_noise})")
        )
    ax.legend(handles=legend_handles, loc="upper right", fontsize=33)

    ax.set_title(f"HDBSCAN clusters — Child ({layer})", fontsize=42)
    ax.axis("off")
    ax.autoscale()
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{layer}_hdbscan_network_visualization.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"  -> {out_path}")


def compute_cluster_edge_stats(matrix: np.ndarray, labels: np.ndarray) -> dict:
    """Per-node edge-weight statistics relative to group membership.

    Noise (label -1) is treated as just another group here, exactly like any
    HDBSCAN cluster: "within-group" means within the noise set, and
    "outside-group" means every non-noise node.

    For every node (row index into `matrix`), computes:
      - Node_strength           : total incoming edge weight from the whole
                                   network (including noise), self excluded.
      - Within_cluster_strength : incoming edge weight from other nodes in
                                   the same group (cluster, or noise) only.
      - Avg_within_cluster_edge_weight  : Within_cluster_strength divided by
                                   the number of *other* nodes in the same
                                   group.
      - Avg_outside_cluster_edge_weight : incoming edge weight from nodes
                                   outside the group, divided by the number
                                   of such nodes.
      - Within_minus_outside_avg       : the difference between the two
                                   averages above.
    """
    n = matrix.shape[0]
    mat = matrix.copy()
    np.fill_diagonal(mat, 0.0)
    total_strength = mat.sum(axis=1)

    within_strength = np.full(n, np.nan)
    avg_within = np.full(n, np.nan)
    avg_outside = np.full(n, np.nan)

    for gid in sorted(set(labels)):
        idx = np.where(labels == gid)[0]
        size = len(idx)
        group_sum = mat[np.ix_(idx, idx)].sum(axis=1)  # includes self (0), so this is within-group strength
        outside_sum = total_strength[idx] - group_sum
        within_strength[idx] = group_sum
        if size > 1:
            avg_within[idx] = group_sum / (size - 1)
        if n > size:
            avg_outside[idx] = outside_sum / (n - size)

    diff = avg_within - avg_outside

    return {
        "Node_strength": total_strength,
        "Within_cluster_strength": within_strength,
        "Avg_within_cluster_edge_weight": avg_within,
        "Avg_outside_cluster_edge_weight": avg_outside,
        "Within_minus_outside_avg": diff,
    }


def process_layer(layer: str) -> None:
    print("\n" + "#" * 65)
    print(f"# Layer '{layer}'")
    print("#" * 65)

    matrix, meta = load_layer_network(layer)
    ids = meta["ID"].astype(str).tolist()

    labels, clusterer = run_hdbscan(matrix)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))

    print(f"  Nodes                 : {matrix.shape[0]}")
    print(f"  Clusters found         : {n_clusters}")
    print(f"  Noise points           : {n_noise}")
    print(f"  Cluster sizes          : {sorted(Counter(labels[labels != -1]).values(), reverse=True)}")

    out_dir = os.path.join(ANALYSES_DIR, layer, "HDBSCAN")
    os.makedirs(out_dir, exist_ok=True)

    # ── CSV 1: every exemplar + its cluster ──
    # Use the same 1-indexed cluster numbers (and "Noise" string for -1) as
    # build_cluster_summary() so both CSVs are directly cross-referenceable.
    # Noise is treated exactly like any cluster for the edge-weight stats
    # below ("within" = within the noise set, "outside" = every non-noise
    # node). The whole file is then sorted by Avg_within_cluster_edge_weight
    # (descending).
    edge_stats = compute_cluster_edge_stats(matrix, labels)

    exemplars_out = meta.copy()
    exemplars_out["Cluster"] = ["Noise" if l == -1 else l + 1 for l in labels]
    exemplars_out["Membership_Probability"] = [round(float(p), 6) for p in clusterer.probabilities_]
    exemplars_out["Node_strength"] = [round(float(v), 6) for v in edge_stats["Node_strength"]]
    exemplars_out["Within_cluster_strength"] = [round(float(v), 6) for v in edge_stats["Within_cluster_strength"]]
    exemplars_out["Avg_within_cluster_edge_weight"] = [
        round(float(v), 6) for v in edge_stats["Avg_within_cluster_edge_weight"]
    ]
    exemplars_out["Avg_outside_cluster_edge_weight"] = [
        round(float(v), 6) for v in edge_stats["Avg_outside_cluster_edge_weight"]
    ]
    exemplars_out["Within_minus_outside_avg"] = [
        round(float(v), 6) for v in edge_stats["Within_minus_outside_avg"]
    ]

    exemplars_out["_sort_key"] = edge_stats["Avg_within_cluster_edge_weight"]
    exemplars_out = exemplars_out.sort_values("_sort_key", ascending=False).drop(columns="_sort_key")
    exemplars_out = exemplars_out.reset_index(drop=True)

    exemplars_path = os.path.join(out_dir, f"{layer}_exemplars_by_cluster.csv")
    exemplars_out.to_csv(exemplars_path, index=False, sep=";", encoding="utf-8")
    print(f"  -> {exemplars_path}")

    # ── CSV 2: cluster summary (most frequent feature per slot) ──
    summary_df = build_cluster_summary(meta, matrix, labels, clusterer)
    summary_path = os.path.join(out_dir, f"{layer}_cluster_summary.csv")
    summary_df.to_csv(summary_path, index=False, sep=";", encoding="utf-8")
    print(f"  -> {summary_path}")

    # ── Figures ──
    plot_edge_weight_boxplot(layer, matrix, labels, out_dir)
    plot_network_by_cluster(layer, matrix, ids, labels, clusterer.probabilities_, out_dir)


def main() -> None:
    for layer in LAYERS:
        process_layer(layer)

    print("\nDone. HDBSCAN clustering complete for all four layers.")


if __name__ == "__main__":
    main()
