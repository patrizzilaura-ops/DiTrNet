"""
visualization.py
=================
Visualizes the input (adult) exemplar network and saves it as a PNG.

Every edge with weight > 0 is drawn (no thresholding) so the picture is a
fully accurate representation of the network. The full network is
near-complete (≈100% density, ~4.14M edges across 2,879 nodes), so the
result will look like a dense "hairball" — that's expected and intentional.

Node size and color reflect each exemplar's total strength (sum of all
edge weights), so the plot still communicates which exemplars are most
central/typical overall, even though individual edges are hard to
distinguish visually at this density.

Location: analyses/input/

Network source
--------------
  ../../generating_network/exemplar_network_input.npy  – 2879 × 2879 float32 adjacency matrix
  ../../generating_network/exemplar_metadata_input.csv – per-exemplar metadata

Output
------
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
from load_network_input import matrix, ids, OUT_DIR

n_nodes = matrix.shape[0]

# -----------------------------------------------------------------------
# Node strength from the FULL matrix (all pairs), used for size/color.
# -----------------------------------------------------------------------
np.fill_diagonal(matrix, 0)
strength = matrix.sum(axis=1)

# -----------------------------------------------------------------------
# Build graph with every edge that has weight > 0 (no thresholding).
# -----------------------------------------------------------------------
G = nx.Graph()
for idx, node_id in enumerate(ids):
    G.add_node(node_id, strength=strength[idx])

rows, cols = np.triu_indices(n_nodes, k=1)
weights = matrix[rows, cols]
keep = weights > 0
kept_rows, kept_cols, kept_weights = rows[keep], cols[keep], weights[keep]

for r, c, w in zip(kept_rows, kept_cols, kept_weights):
    G.add_edge(ids[r], ids[c], weight=float(w))

# Drop isolated nodes (zero-strength exemplars), if any. In practice this
# network has none (min strength > 0), but the numpy-based drawing below
# assumes G's node order still matches `ids`, so fail loudly if that ever
# stops being true rather than silently misaligning nodes and edges.
isolated = list(nx.isolates(G))
if isolated:
    raise RuntimeError(
        f"{len(isolated)} isolated node(s) found; the fast numpy-based "
        "drawing path assumes none exist. Update the script to re-derive "
        "`ids`/kept_rows/kept_cols after removing isolates before drawing."
    )

print(f"Nodes (with edges)    : {G.number_of_nodes()} / {n_nodes}")
print(f"Edges drawn           : {G.number_of_edges()}")

# -----------------------------------------------------------------------
# Layout
# -----------------------------------------------------------------------
print("Computing layout (this can take a while for a dense graph) …")
pos = nx.spring_layout(G, k=0.3, seed=42, weight="weight")

# No nodes were dropped as isolates (every exemplar has strength > 0), so
# `ids`/`kept_rows`/`kept_cols` line up directly with G's node order. This
# lets us build the edge/node arrays with numpy instead of looping in
# pure Python, which matters at this edge count (~4.1M).
pos_arr = np.array([pos[node_id] for node_id in ids])
node_strength = strength

print("Building plot …")
fig, ax = plt.subplots(figsize=(20, 20))

segments = np.stack([pos_arr[kept_rows], pos_arr[kept_cols]], axis=1)
edge_lc = LineCollection(
    segments, array=kept_weights, cmap=cm.viridis,
    linewidths=0.3, alpha=0.12,
)
ax.add_collection(edge_lc)

nodes_drawing = ax.scatter(
    pos_arr[:, 0], pos_arr[:, 1],
    s=15 + 45 * (node_strength / node_strength.max()),
    c=node_strength, cmap=cm.plasma,
    linewidths=0.3, edgecolors="black", zorder=3,
)

ax.set_title(
    f"Input Network — all exemplar pairs with similarity > 0\n"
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
out_path = os.path.join(OUT_DIR, "network_visualization.png")
print(f"Saving figure to {out_path} …")
fig.savefig(out_path, dpi=200)
plt.close(fig)

print(f"\nSaved to: {out_path}")
