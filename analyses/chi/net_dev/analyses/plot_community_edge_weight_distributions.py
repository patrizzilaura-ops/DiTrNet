"""
plot_community_edge_weight_distributions.py
=============================================
For each of the four "network_layer" child networks (n1, n2, n3, n4), plots
the distribution of intra-community edge weights (one box per community, in
that layer's own network) alongside the edge-weight distribution of the full
combined child network (all ~403 exemplars, all layers) as a reference.

Community assignments are read from the CSVs produced by
run_community_detection.py, so community numbering/composition matches
those outputs exactly.

Network sources
  ../generating_networks/<layer>/exemplar_network.npy
  ./<layer>/community detection/<layer>_exemplars_with_community.csv
  ../../../../generating_network/exemplar_network_chi.npy   (full combined network)

Output (per layer, written into ./<layer>/community detection/)
  <layer>_community_edge_weight_boxplot.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt

ANALYSES_DIR = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR  = os.path.dirname(ANALYSES_DIR)
GEN_DIR      = os.path.join(NET_DEV_DIR, "generating_networks")
CHI_DIR      = os.path.dirname(NET_DEV_DIR)
DITRNET_DIR  = os.path.dirname(os.path.dirname(CHI_DIR))
FULL_NETWORK_PATH = os.path.join(DITRNET_DIR, "generating_network", "exemplar_network_chi.npy")

LAYERS = ["n1", "n2", "n3", "n4"]

# Shared y-axis scale across all four plots (edge weights are similarity
# scores in [0, 1]).
Y_MIN, Y_MAX = 0.0, 1.0


def upper_triangle_values(matrix: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
    """Edge weights among the given node indices (or all nodes if idx is None),
    upper triangle only (no self-pairs, no duplicates)."""
    sub = matrix if idx is None else matrix[np.ix_(idx, idx)]
    n = sub.shape[0]
    ii, jj = np.triu_indices(n, k=1)
    return sub[ii, jj]


def plot_layer(layer: str, full_network_values: np.ndarray, n_full: int) -> None:
    print(f"Layer '{layer}' …")

    matrix = np.load(os.path.join(GEN_DIR, layer, "exemplar_network.npy"))
    community_csv = os.path.join(
        ANALYSES_DIR, layer, "community detection", f"{layer}_exemplars_with_community.csv"
    )
    community_df = pd.read_csv(community_csv, sep=";", dtype=str)
    communities = community_df["Community"].astype(int).to_numpy()

    community_ids = sorted(set(communities))

    box_data = []
    box_labels = []
    for cid in community_ids:
        idx = np.where(communities == cid)[0]
        values = upper_triangle_values(matrix, idx)
        box_data.append(values)
        box_labels.append(f"Community {cid}\n(n={len(idx)})")

    box_data.append(full_network_values)
    box_labels.append(f"Full network\n(all exemplars, n={n_full})")

    fig, ax = plt.subplots(figsize=(2.2 * len(box_data) + 2, 6))
    bp = ax.boxplot(
        box_data, tick_labels=box_labels, patch_artist=True, showfliers=True,
    )

    colors = plt.cm.tab10(np.linspace(0, 1, len(community_ids)))
    for patch, color in zip(bp["boxes"][:-1], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    bp["boxes"][-1].set_facecolor("lightgrey")
    bp["boxes"][-1].set_alpha(0.9)

    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_ylabel("Edge weight (similarity score)", fontsize=12)
    ax.set_title(
        f"Intra-community edge weight distribution — Child ({layer})\n"
        f"vs. full combined network (all layers)",
        fontsize=13,
    )
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), fontsize=9)
    plt.tight_layout()

    out_dir = os.path.join(ANALYSES_DIR, layer, "community detection")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{layer}_community_edge_weight_boxplot.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  -> {out_path}")


def main() -> None:
    full_matrix = np.load(FULL_NETWORK_PATH)
    full_network_values = upper_triangle_values(full_matrix)
    print(f"Full combined network: {full_matrix.shape[0]} exemplars, "
          f"{full_network_values.shape[0]} edges (upper triangle)")

    for layer in LAYERS:
        plot_layer(layer, full_network_values, full_matrix.shape[0])

    print("\nDone. Community edge-weight boxplots saved for all four layers.")


if __name__ == "__main__":
    main()
