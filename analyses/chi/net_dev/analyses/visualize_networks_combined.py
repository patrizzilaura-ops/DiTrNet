"""
visualize_networks_combined.py
================================
Combines the four "network_layer" child network visualizations (n1, n2, n3,
n4) into a single 2x2 figure:

    n1 (top-left)     n2 (top-right)
    n3 (bottom-left)  n4 (bottom-right)

Uses the same drawing style as visualize_networks_by_layer.py (edge width
scales with edge weight, node size/color scale with node strength), but with
a single shared scale/colorbar pair for the whole figure so the four panels
are directly comparable. Each panel is labelled with only its layer name.

Network source (per layer)
  ../generating_networks/<layer>/exemplar_network.npy
  ../generating_networks/<layer>/exemplar_metadata.csv

Output
  ./network_visualization_combined.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
import networkx as nx
import pandas as pd

ANALYSES_DIR = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR  = os.path.dirname(ANALYSES_DIR)
GEN_DIR      = os.path.join(NET_DEV_DIR, "generating_networks")

# top-left, top-right, bottom-left, bottom-right
LAYOUT = [["n1", "n2"], ["n3", "n4"]]

# Fixed node-strength scale shared across all four panels.
STRENGTH_VMIN = 1
STRENGTH_VMAX = 55

# Edge weights are similarity scores in [0, 1]; share this scale too.
EDGE_VMIN = 0.0
EDGE_VMAX = 1.0


def load_layer_network(layer: str):
    layer_gen_dir = os.path.join(GEN_DIR, layer)
    matrix = np.load(os.path.join(layer_gen_dir, "exemplar_network.npy"))

    meta = pd.read_csv(os.path.join(layer_gen_dir, "exemplar_metadata.csv"), sep=";", dtype=str)
    id_col = next((c for c in meta.columns if c and c.strip().lower().endswith("id")), None)
    if id_col is None:
        raise KeyError(f"No identifier column ending with 'ID' found in metadata for layer {layer}")
    ids = meta[id_col].astype(str).tolist()

    return matrix, ids


def draw_layer(ax, layer: str):
    print(f"Layer '{layer}' …")
    matrix, ids = load_layer_network(layer)
    n_nodes = matrix.shape[0]

    np.fill_diagonal(matrix, 0)
    strength = matrix.sum(axis=1)

    G = nx.Graph()
    for idx, node_id in enumerate(ids):
        G.add_node(node_id, strength=strength[idx])

    rows, cols = np.triu_indices(n_nodes, k=1)
    weights = matrix[rows, cols]
    keep = weights > 0
    kept_rows, kept_cols, kept_weights = rows[keep], cols[keep], weights[keep]

    for r, c, w in zip(kept_rows, kept_cols, kept_weights):
        G.add_edge(ids[r], ids[c], weight=float(w))

    isolated = list(nx.isolates(G))
    if isolated:
        raise RuntimeError(
            f"{len(isolated)} isolated node(s) found in layer '{layer}'; the fast "
            "numpy-based drawing path assumes none exist."
        )

    print(f"  Nodes (with edges): {G.number_of_nodes()} / {n_nodes}  |  Edges drawn: {G.number_of_edges()}")

    pos = nx.spring_layout(G, k=0.3, seed=42, weight="weight")
    pos_arr = np.array([pos[node_id] for node_id in ids])
    node_strength = strength

    segments = np.stack([pos_arr[kept_rows], pos_arr[kept_cols]], axis=1)
    edge_lc = LineCollection(
        segments, array=kept_weights, cmap=cm.viridis,
        norm=plt.Normalize(vmin=EDGE_VMIN, vmax=EDGE_VMAX),
        linewidths=0.3 + kept_weights * 2.5, alpha=0.35,
    )
    ax.add_collection(edge_lc)

    strength_clipped = np.clip(node_strength, STRENGTH_VMIN, STRENGTH_VMAX)
    size_norm = (strength_clipped - STRENGTH_VMIN) / (STRENGTH_VMAX - STRENGTH_VMIN)
    nodes_drawing = ax.scatter(
        pos_arr[:, 0], pos_arr[:, 1],
        s=15 + 45 * size_norm,
        c=node_strength, cmap=cm.plasma, vmin=STRENGTH_VMIN, vmax=STRENGTH_VMAX,
        linewidths=0.3, edgecolors="black", zorder=3,
    )

    ax.set_title(layer, fontsize=20, fontweight="bold")
    ax.axis("off")
    ax.autoscale()

    return edge_lc, nodes_drawing


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(24, 24))

    edge_lc = nodes_drawing = None
    for row_idx, row in enumerate(LAYOUT):
        for col_idx, layer in enumerate(row):
            edge_lc, nodes_drawing = draw_layer(axes[row_idx][col_idx], layer)

    fig.suptitle("Child Networks by Developmental Layer — all exemplar pairs with similarity > 0", fontsize=18)

    cbar_edges = fig.colorbar(edge_lc, ax=axes, fraction=0.02, pad=0.02, shrink=0.6)
    cbar_edges.set_label("Edge weight (similarity)")

    cbar_nodes = fig.colorbar(nodes_drawing, ax=axes, fraction=0.02, pad=0.06, shrink=0.6)
    cbar_nodes.set_label("Node strength (sum of all edge weights)")

    out_path = os.path.join(ANALYSES_DIR, "network_visualization_combined.png")
    print(f"Saving figure to {out_path} …")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
