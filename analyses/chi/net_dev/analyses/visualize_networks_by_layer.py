"""
visualize_networks_by_layer.py
================================
Visualizes each of the four "network_layer" child networks (n1, n2, n3, n4),
exactly like ../visualization.py does for the full child network.

Every edge with weight > 0 is drawn (no thresholding). Node size and color
reflect each exemplar's total strength (sum of all edge weights).

Network source (per layer)
  ../generating_networks/<layer>/exemplar_network.npy
  ../generating_networks/<layer>/exemplar_metadata.csv

Output (per layer, written into ./<layer>/)
  network_visualization.png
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

LAYERS = ["n1", "n2", "n3", "n4"]

# Fixed node-strength scale shared across all four layer plots, so node
# size/color are directly comparable between networks.
STRENGTH_VMIN = 1
STRENGTH_VMAX = 55


def load_layer_network(layer: str):
    layer_gen_dir = os.path.join(GEN_DIR, layer)
    matrix = np.load(os.path.join(layer_gen_dir, "exemplar_network.npy"))

    meta = pd.read_csv(os.path.join(layer_gen_dir, "exemplar_metadata.csv"), sep=";", dtype=str)
    id_col = next((c for c in meta.columns if c and c.strip().lower().endswith("id")), None)
    if id_col is None:
        raise KeyError(f"No identifier column ending with 'ID' found in metadata for layer {layer}")
    ids = meta[id_col].astype(str).tolist()

    return matrix, ids


def visualize_layer(layer: str, out_dir: str) -> None:
    print("\n" + "#" * 65)
    print(f"# Layer '{layer}'")
    print("#" * 65)

    matrix, ids = load_layer_network(layer)
    os.makedirs(out_dir, exist_ok=True)
    n_nodes = matrix.shape[0]

    # -------------------------------------------------------------------
    # Node strength from the FULL matrix (all pairs), used for size/color.
    # -------------------------------------------------------------------
    np.fill_diagonal(matrix, 0)
    strength = matrix.sum(axis=1)

    # -------------------------------------------------------------------
    # Build graph with every edge that has weight > 0 (no thresholding).
    # -------------------------------------------------------------------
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
            "numpy-based drawing path assumes none exist. Update the script to "
            "re-derive `ids`/kept_rows/kept_cols after removing isolates before drawing."
        )

    print(f"Nodes (with edges)    : {G.number_of_nodes()} / {n_nodes}")
    print(f"Edges drawn           : {G.number_of_edges()}")

    # -------------------------------------------------------------------
    # Layout
    # -------------------------------------------------------------------
    print("Computing layout …")
    pos = nx.spring_layout(G, k=0.3, seed=42, weight="weight")

    pos_arr = np.array([pos[node_id] for node_id in ids])
    node_strength = strength

    print("Building plot …")
    fig, ax = plt.subplots(figsize=(20, 20))

    # Edge width scales with edge weight (similarity score, 0-1), so
    # stronger edges are visibly fatter than weak ones.
    segments = np.stack([pos_arr[kept_rows], pos_arr[kept_cols]], axis=1)
    edge_lc = LineCollection(
        segments, array=kept_weights, cmap=cm.viridis,
        linewidths=0.3 + kept_weights * 2.5, alpha=0.35,
    )
    ax.add_collection(edge_lc)

    # Node size/color use a fixed strength scale (shared across all four
    # layer networks) so the plots are directly comparable.
    strength_clipped = np.clip(node_strength, STRENGTH_VMIN, STRENGTH_VMAX)
    size_norm = (strength_clipped - STRENGTH_VMIN) / (STRENGTH_VMAX - STRENGTH_VMIN)
    nodes_drawing = ax.scatter(
        pos_arr[:, 0], pos_arr[:, 1],
        s=15 + 45 * size_norm,
        c=node_strength, cmap=cm.plasma, vmin=STRENGTH_VMIN, vmax=STRENGTH_VMAX,
        linewidths=0.3, edgecolors="black", zorder=3,
    )

    ax.set_title(
        f"Child Network ({layer}) — all exemplar pairs with similarity > 0\n"
        f"({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)",
        fontsize=14,
    )
    ax.axis("off")
    ax.autoscale()

    cbar_edges = fig.colorbar(edge_lc, ax=ax, fraction=0.03, pad=0.02)
    cbar_edges.set_label("Edge weight (similarity)")

    cbar_nodes = fig.colorbar(nodes_drawing, ax=ax, fraction=0.03, pad=0.06)
    cbar_nodes.set_label("Node strength (sum of all edge weights)")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "network_visualization.png")
    print(f"Saving figure to {out_path} …")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Saved to: {out_path}")


def main() -> None:
    for layer in LAYERS:
        out_dir = os.path.join(ANALYSES_DIR, layer)
        visualize_layer(layer, out_dir)
    print("\nDone. All four layer visualizations are complete.")


if __name__ == "__main__":
    main()
