"""
build_multilayer_network.py
============================
Builds a multilayer network out of the four "network_layer" child networks
(n1, n2, n3, n4), stacked chronologically with n1 at the bottom and n4 at
the top.

Intra-layer edges (within n1, within n2, ...)
    Taken as-is from each layer's own self-contained similarity network
    (../../generating_networks/<layer>/exemplar_network.npy), exactly as
    used by hdbscan.py / run_community_detection.py. Clusters and edges
    inside a layer are left completely untouched.

Inter-layer edges (n1<->n2, n2<->n3, n3<->n4)
    Every exemplar has a stable, globally unique ID (1-403) that is shared
    with the full corpus network built from all of leo.csv:
        DiTrNet/generating_network/exemplar_network_chi.npy
        DiTrNet/generating_network/exemplar_metadata_chi.csv
    Row/column `i` of exemplar_network_chi.npy corresponds to the exemplar
    with ID = i + 1 (verified: n1 IDs 1-100, n2 101-200, n3 201-300,
    n4 301-403 - contiguous and in ID order). This lets us look up the
    similarity between ANY exemplar in one layer and ANY exemplar in the
    next layer directly from the big network, without having to recompute
    anything.
    Because exemplar_network_chi.npy is fully dense (every pair has some
    nonzero cosine-derived similarity, since it draws on a single shared
    vocabulary), only inter-layer pairs with weight >= EDGE_WEIGHT_THRESHOLD
    are kept as edges in the graph / edge-list CSVs / visualization (the
    same threshold already used for intra-layer edges in hdbscan.py).
    The cluster-to-cluster connectivity tables, however, are computed from
    the FULL (unthresholded) weights, so they aren't biased by that display
    cutoff.

Cluster labels
    Per-exemplar cluster assignments (from the existing HDBSCAN results)
    are pulled in from:
        ../<layer>/HDBSCAN/<layer>_exemplars_by_cluster.csv
    and attached to each node as-is ("1", "2", ... or "Noise").

Output (written into this folder)
    multilayer_network.pkl                   - pickled networkx.Graph (nodes = "<layer>_<ID>")
    intra_layer_edges.csv                     - every kept intra-layer edge (Layer, Source/Target ID + cluster, Weight)
    inter_layer_edges.csv                     - every kept inter-layer edge (Layer_pair, Source/Target layer+ID+cluster, Weight), sorted by weight desc.
    <a>_<b>_cluster_mean_weight.csv           - for each adjacent layer pair (n1_n2, n2_n3, n3_n4): mean inter-layer edge weight between every source-cluster x target-cluster combination (rows=source clusters incl. Noise, cols=target clusters incl. Noise)
    <a>_<b>_cluster_weight_share.csv          - same layout, but each row is normalised to sum to 100: the % share of a source cluster's total inter-layer similarity that goes to each target cluster/noise group in the next layer
    multilayer_network_visualization.png      - 3D plot, layers stacked n1 (bottom) -> n4 (top), nodes coloured by cluster, grey = intra-layer edges, red-orange = inter-layer edges
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import networkx as nx

MULTILAYER_DIR       = os.path.dirname(os.path.abspath(__file__))
NET_DEV_ANALYSES_DIR = os.path.dirname(MULTILAYER_DIR)                       # .../net_dev/analyses
NET_DEV_DIR          = os.path.dirname(NET_DEV_ANALYSES_DIR)                 # .../net_dev
CHI_DIR              = os.path.dirname(NET_DEV_DIR)                          # .../chi
ANALYSES_ROOT_DIR    = os.path.dirname(CHI_DIR)                              # .../analyses
BASE_DIR             = os.path.dirname(ANALYSES_ROOT_DIR)                    # DiTrNet root

PER_LAYER_GEN_DIR = os.path.join(NET_DEV_DIR, "generating_networks")         # per-layer, self-contained networks
BIG_NETWORK_DIR   = os.path.join(BASE_DIR, "generating_network")             # full-corpus network (all 403 exemplars)

LAYERS = ["n1", "n2", "n3", "n4"]
LAYER_PAIRS = [("n1", "n2"), ("n2", "n3"), ("n3", "n4")]
LAYER_Z = {"n1": 0, "n2": 1, "n3": 2, "n4": 3}

# Same convention as hdbscan.py: edges below this weight are hidden from the
# graph/edge-list/visualization (the cluster connectivity tables use the
# full, unthresholded weights instead).
EDGE_WEIGHT_THRESHOLD = 0.2

# The full-corpus network is fully dense, so even after EDGE_WEIGHT_THRESHOLD
# there are tens of thousands of inter-layer edges - far too many to draw
# legibly. The 3D visualization only shows the strongest INTER_LAYER_TOP_N
# inter-layer edges per adjacent layer pair (n1-n2, n2-n3, n3-n4).
INTER_LAYER_TOP_N = 150

# Per-layer rotation (degrees) applied to that layer's 2D layout only, before
# it is placed into the 3D plot (purely cosmetic - does not affect the graph
# data, edges, or any of the saved CSVs).
LAYER_ROTATION_DEGREES = {"n2": 180, "n4": 180}

# Fixed colour per layer + cluster (overrides the default tab10 palette).
# Noise nodes are always grey regardless of layer.
_BRIGHT_BLUE = "dodgerblue"
_DARK_BLUE = "navy"
_DARK_RED = "darkred"
CLUSTER_COLORS = {
    "n1": {"1": _BRIGHT_BLUE, "2": _DARK_BLUE},
    "n2": {"1": _DARK_RED, "2": _DARK_BLUE},
    "n3": {"1": _BRIGHT_BLUE, "2": _DARK_BLUE, "3": _DARK_RED},
    "n4": {"1": _DARK_BLUE, "2": _BRIGHT_BLUE},
}


def load_layer(layer: str):
    """Loads a layer's own similarity matrix, metadata, and HDBSCAN cluster assignments."""
    layer_gen_dir = os.path.join(PER_LAYER_GEN_DIR, layer)
    matrix = np.load(os.path.join(layer_gen_dir, "exemplar_network.npy"))
    meta = pd.read_csv(os.path.join(layer_gen_dir, "exemplar_metadata.csv"), sep=";", dtype=str)

    cluster_path = os.path.join(NET_DEV_ANALYSES_DIR, layer, "HDBSCAN", f"{layer}_exemplars_by_cluster.csv")
    cluster_df = pd.read_csv(cluster_path, sep=";", dtype=str).set_index("ID")

    return matrix, meta, cluster_df


def load_big_network():
    matrix = np.load(os.path.join(BIG_NETWORK_DIR, "exemplar_network_chi.npy"))
    meta = pd.read_csv(os.path.join(BIG_NETWORK_DIR, "exemplar_metadata_chi.csv"), sep=";", dtype=str)
    return matrix, meta


def cluster_label(layer: str, raw: str) -> str:
    """Row/column label for the cluster connectivity tables, e.g. "n1_cluster1" or "n1_noise"."""
    return f"{layer}_noise" if raw == "Noise" else f"{layer}_cluster{raw}"


def build_graph(layer_data: dict, big_matrix: np.ndarray) -> nx.Graph:
    G = nx.Graph()

    # ── nodes + intra-layer edges ───────────────────────────────────────────
    for layer in LAYERS:
        matrix, meta, cluster_df = layer_data[layer]
        ids = meta["ID"].tolist()

        for gid in ids:
            row = cluster_df.loc[gid]
            G.add_node(
                f"{layer}_{gid}",
                layer=layer,
                id=int(gid),
                verb=row["Verb"], subject=row["Subject"], do=row["DO"], ao=row["AO"],
                argument_order=row["Argument order"],
                cluster=row["Cluster"],
                membership_probability=float(row["Membership_Probability"]),
            )

        mat = matrix.copy()
        np.fill_diagonal(mat, 0.0)
        n = mat.shape[0]
        rows_idx, cols_idx = np.triu_indices(n, k=1)
        weights = mat[rows_idx, cols_idx]
        keep = weights > 0
        for r, c, w in zip(rows_idx[keep], cols_idx[keep], weights[keep]):
            G.add_edge(f"{layer}_{ids[r]}", f"{layer}_{ids[c]}",
                       weight=float(w), edge_type="intra", layer=layer)

    # ── inter-layer edges (thresholded) ─────────────────────────────────────
    for a, b in LAYER_PAIRS:
        matrix_a, meta_a, _ = layer_data[a]
        matrix_b, meta_b, _ = layer_data[b]
        ids_a = meta_a["ID"].tolist()
        ids_b = meta_b["ID"].tolist()
        idx_a = [int(i) - 1 for i in ids_a]
        idx_b = [int(i) - 1 for i in ids_b]
        block = big_matrix[np.ix_(idx_a, idx_b)]

        rows_idx, cols_idx = np.where(block >= EDGE_WEIGHT_THRESHOLD)
        for r, c in zip(rows_idx, cols_idx):
            G.add_edge(f"{a}_{ids_a[r]}", f"{b}_{ids_b[c]}",
                       weight=float(block[r, c]), edge_type="inter", layer=f"{a}-{b}")

    return G


def save_edge_lists(G: nx.Graph, out_dir: str) -> None:
    intra_rows, inter_rows = [], []
    for u, v, data in G.edges(data=True):
        u_layer, u_id = G.nodes[u]["layer"], G.nodes[u]["id"]
        v_layer, v_id = G.nodes[v]["layer"], G.nodes[v]["id"]
        if data["edge_type"] == "intra":
            intra_rows.append({
                "Layer": data["layer"],
                "Source_ID": u_id, "Source_Cluster": G.nodes[u]["cluster"],
                "Target_ID": v_id, "Target_Cluster": G.nodes[v]["cluster"],
                "Weight": round(data["weight"], 6),
            })
        else:
            # store consistently ordered by chronological layer (earlier layer first)
            if LAYER_Z[u_layer] > LAYER_Z[v_layer]:
                u_layer, u_id, v_layer, v_id = v_layer, v_id, u_layer, u_id
            inter_rows.append({
                "Layer_pair": f"{u_layer}-{v_layer}",
                "Source_Layer": u_layer, "Source_ID": u_id, "Source_Cluster": G.nodes[f"{u_layer}_{u_id}"]["cluster"],
                "Target_Layer": v_layer, "Target_ID": v_id, "Target_Cluster": G.nodes[f"{v_layer}_{v_id}"]["cluster"],
                "Weight": round(data["weight"], 6),
            })

    pd.DataFrame(intra_rows).sort_values(["Layer", "Weight"], ascending=[True, False]).to_csv(
        os.path.join(out_dir, "intra_layer_edges.csv"), sep=";", index=False)
    pd.DataFrame(inter_rows).sort_values("Weight", ascending=False).to_csv(
        os.path.join(out_dir, "inter_layer_edges.csv"), sep=";", index=False)
    print(f"  -> intra_layer_edges.csv ({len(intra_rows)} edges), inter_layer_edges.csv ({len(inter_rows)} edges)")


def cluster_connectivity(big_matrix: np.ndarray, layer_data: dict, a: str, b: str):
    """Mean inter-layer weight and row-normalised % share, per source-cluster x target-cluster pair."""
    _, meta_a, cluster_df_a = layer_data[a]
    _, meta_b, cluster_df_b = layer_data[b]
    ids_a = meta_a["ID"].tolist()
    ids_b = meta_b["ID"].tolist()
    idx_a = [int(i) - 1 for i in ids_a]
    idx_b = [int(i) - 1 for i in ids_b]
    block = big_matrix[np.ix_(idx_a, idx_b)]

    clusters_a = [cluster_df_a.loc[i, "Cluster"] for i in ids_a]
    clusters_b = [cluster_df_b.loc[i, "Cluster"] for i in ids_b]

    def sort_key(c):
        return (c == "Noise", int(c) if c != "Noise" else 0)

    labels_a = sorted(set(clusters_a), key=sort_key)
    labels_b = sorted(set(clusters_b), key=sort_key)

    mean_weight = pd.DataFrame(index=[cluster_label(a, c) for c in labels_a],
                                columns=[cluster_label(b, c) for c in labels_b], dtype=float)
    total_weight = mean_weight.copy()

    for la in labels_a:
        rows_idx = [i for i, c in enumerate(clusters_a) if c == la]
        for lb in labels_b:
            cols_idx = [j for j, c in enumerate(clusters_b) if c == lb]
            sub = block[np.ix_(rows_idx, cols_idx)]
            mean_weight.loc[cluster_label(a, la), cluster_label(b, lb)] = sub.mean()
            total_weight.loc[cluster_label(a, la), cluster_label(b, lb)] = sub.sum()

    share = total_weight.div(total_weight.sum(axis=1), axis=0) * 100
    return mean_weight.round(4), share.round(2)


def layer_pair_mean_weight(big_matrix: np.ndarray, layer_data: dict, a: str, b: str) -> float:
    """Overall mean edge weight between ALL exemplars of layer `a` and layer `b`
    (full, unthresholded weights from the big corpus network - same convention
    as cluster_connectivity)."""
    _, meta_a, _ = layer_data[a]
    _, meta_b, _ = layer_data[b]
    idx_a = [int(i) - 1 for i in meta_a["ID"].tolist()]
    idx_b = [int(i) - 1 for i in meta_b["ID"].tolist()]
    block = big_matrix[np.ix_(idx_a, idx_b)]
    return float(block.mean())


def layer_layout(matrix: np.ndarray, ids: list, clusters: list) -> np.ndarray:
    """2D spring layout for one layer, with same-cluster nodes pulled together (mirrors hdbscan.py)."""
    n = matrix.shape[0]
    mat = matrix.copy()
    np.fill_diagonal(mat, 0.0)

    G = nx.Graph()
    for node_id in ids:
        G.add_node(node_id)

    rows_idx, cols_idx = np.triu_indices(n, k=1)
    weights = mat[rows_idx, cols_idx]
    keep = weights >= EDGE_WEIGHT_THRESHOLD
    kept_rows, kept_cols, kept_weights = rows_idx[keep], cols_idx[keep], weights[keep]
    for r, c, w in zip(kept_rows, kept_cols, kept_weights):
        G.add_edge(ids[r], ids[c], weight=float(w))

    label_by_node = dict(zip(ids, clusters))
    cluster_ids = sorted({c for c in clusters if c != "Noise"}, key=int)
    n_clusters = len(cluster_ids)

    for r, c, w in zip(kept_rows, kept_cols, kept_weights):
        u, v = ids[r], ids[c]
        same_cluster = label_by_node[u] == label_by_node[v] and label_by_node[u] != "Noise"
        G[u][v]["layout_weight"] = float(w) * (4.0 if same_cluster else 0.05)

    rng = np.random.default_rng(42)
    radius = max(3.0, n_clusters * 1.5)
    anchor = {}
    for i, cid in enumerate(cluster_ids):
        angle = 2 * np.pi * i / max(n_clusters, 1)
        anchor[cid] = np.array([radius * np.cos(angle), radius * np.sin(angle)])
    anchor["Noise"] = np.array([0.0, 0.0])

    pos_init = {node_id: anchor[lab] + rng.normal(scale=0.5, size=2) for node_id, lab in zip(ids, clusters)}
    pos = nx.spring_layout(G, pos=pos_init, weight="layout_weight",
                            k=1.0 / np.sqrt(n), iterations=100, seed=42)
    return np.array([pos[node_id] for node_id in ids])


def rotate_layout(pos2d: np.ndarray, degrees: float) -> np.ndarray:
    """Rotates a 2D layout (in the xy-plane) counter-clockwise by `degrees`."""
    theta = np.radians(degrees)
    rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                                 [np.sin(theta), np.cos(theta)]])
    return pos2d @ rotation_matrix.T


def plot_multilayer(G: nx.Graph, layer_data: dict, out_path: str) -> None:
    fig = plt.figure(figsize=(20, 20))
    ax = fig.add_subplot(111, projection="3d")
    # By default mplot3d re-sorts all artists by camera distance every draw,
    # which ignores the zorder set below. Turning this off makes Axes3D draw
    # artists in ascending zorder like a normal 2D axes, so we can guarantee
    # nodes are always drawn after (on top of) intra-layer edges.
    ax.computed_zorder = False

    positions = {}
    for layer in LAYERS:
        matrix, meta, cluster_df = layer_data[layer]
        ids = meta["ID"].tolist()
        clusters = [cluster_df.loc[i, "Cluster"] for i in ids]
        pos2d = layer_layout(matrix, ids, clusters)
        rotation_degrees = LAYER_ROTATION_DEGREES.get(layer, 0)
        if rotation_degrees:
            pos2d = rotate_layout(pos2d, rotation_degrees)
        z = LAYER_Z[layer]
        for i, gid in enumerate(ids):
            positions[f"{layer}_{gid}"] = (pos2d[i, 0], pos2d[i, 1], z)

    # intra-layer edges (grey)
    intra_segments, intra_weights = [], []
    for u, v, data in G.edges(data=True):
        if data["edge_type"] == "intra":
            intra_segments.append([positions[u], positions[v]])
            intra_weights.append(data["weight"])
    if intra_segments:
        intra_weights = np.array(intra_weights)
        lc = Line3DCollection(intra_segments, colors="grey",
                               linewidths=0.3 + intra_weights * 2.0, alpha=0.12)
        lc.set_zorder(1)
        ax.add_collection3d(lc)

    # Inter-layer edges (red-orange, intensity scales with weight). The
    # underlying full-corpus network is fully dense, so even after the
    # EDGE_WEIGHT_THRESHOLD cut there are far too many inter-layer edges to
    # display legibly (tens of thousands). For the plot only, keep just the
    # INTER_LAYER_TOP_N strongest inter-layer edges per adjacent layer pair;
    # the complete, unthresholded data is still available in
    # inter_layer_edges.csv and the cluster connectivity tables.
    inter_by_pair: dict = {}
    for u, v, data in G.edges(data=True):
        if data["edge_type"] == "inter":
            inter_by_pair.setdefault(data["layer"], []).append((u, v, data["weight"]))

    inter_segments, inter_weights = [], []
    for pair, edges in inter_by_pair.items():
        edges.sort(key=lambda e: e[2], reverse=True)
        for u, v, w in edges[:INTER_LAYER_TOP_N]:
            inter_segments.append([positions[u], positions[v]])
            inter_weights.append(w)
    if inter_segments:
        inter_weights = np.array(inter_weights)
        norm = plt.Normalize(vmin=EDGE_WEIGHT_THRESHOLD, vmax=inter_weights.max())
        colors = cm.autumn_r(norm(inter_weights))
        lc2 = Line3DCollection(inter_segments, colors=colors,
                                linewidths=0.4 + inter_weights * 3.0, alpha=0.55)
        # Drawn after (on top of) the nodes: inter-layer edges are allowed to
        # cover nodes, they just must not be hidden behind intra-layer edges.
        lc2.set_zorder(3)
        ax.add_collection3d(lc2)

    # nodes, coloured by fixed per-layer/per-cluster colours (see CLUSTER_COLORS), grey = noise
    for layer in LAYERS:
        matrix, meta, cluster_df = layer_data[layer]
        ids = meta["ID"].tolist()
        clusters = [cluster_df.loc[i, "Cluster"] for i in ids]
        layer_colors = CLUSTER_COLORS.get(layer, {})
        node_colors = [to_rgba(layer_colors.get(c, "grey")) if c != "Noise" else (0.6, 0.6, 0.6, 1.0) for c in clusters]

        xs = [positions[f"{layer}_{gid}"][0] for gid in ids]
        ys = [positions[f"{layer}_{gid}"][1] for gid in ids]
        zs = [positions[f"{layer}_{gid}"][2] for gid in ids]
        # zorder=2: above intra-layer edges (1) so nodes are never hidden by
        # their own layer's edges; below inter-layer edges (3), which are
        # allowed to pass in front of nodes.
        ax.scatter(xs, ys, zs, s=40, c=node_colors, edgecolors="black",
                   linewidths=0.5, depthshade=False, zorder=2)

    # cluster labels ("Cluster 1", "Cluster 2", ...), placed at each cluster's
    # centroid so clusters can be identified at a glance. zorder=4: drawn on
    # top of everything else (nodes=2, inter-layer edges=3).
    for layer in LAYERS:
        matrix, meta, cluster_df = layer_data[layer]
        ids = meta["ID"].tolist()
        clusters = [cluster_df.loc[i, "Cluster"] for i in ids]
        cluster_ids = sorted({c for c in clusters if c != "Noise"}, key=int)
        z = LAYER_Z[layer]
        for cid in cluster_ids:
            member_ids = [gid for gid, c in zip(ids, clusters) if c == cid]
            cx = np.mean([positions[f"{layer}_{gid}"][0] for gid in member_ids])
            cy = np.mean([positions[f"{layer}_{gid}"][1] for gid in member_ids])
            # Hover slightly above the layer's own plane so the label doesn't
            # sit directly on top of (and get confused with) the nodes.
            ax.text(cx, cy, z + 0.3, f"Cluster {cid}", fontsize=13, fontweight="bold",
                     color="black", ha="center", va="center", zorder=4,
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75))

    ax.set_zticks([0, 1, 2, 3])
    ax.set_zticklabels(["n1", "n2", "n3", "n4"], fontsize=18)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_box_aspect((1, 1, 1.4))

    legend_handles = [
        Line2D([0], [0], color="grey", lw=3, alpha=0.5, label="Intra-layer edge"),
        Line2D([0], [0], color=cm.autumn_r(0.7), lw=3, alpha=0.8, label="Inter-layer edge"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.6, 0.6, 0.6, 1.0),
               markeredgecolor="black", markersize=10, label="Noise (any layer)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=16)
    ax.set_title("Multilayer exemplar network — Child (n1 bottom → n4 top)\n"
                 "node colour = HDBSCAN cluster (within its own layer); "
                 f"intra-layer edges >= {EDGE_WEIGHT_THRESHOLD}, "
                 f"top {INTER_LAYER_TOP_N} inter-layer edges per layer pair shown", fontsize=20)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  -> {out_path}")


def main() -> None:
    out_dir = MULTILAYER_DIR

    print("Loading per-layer networks + HDBSCAN cluster assignments …")
    layer_data = {layer: load_layer(layer) for layer in LAYERS}

    print("Loading full-corpus network (generating_network/exemplar_network_chi.npy) …")
    big_matrix, _ = load_big_network()

    print("Building multilayer graph (intra-layer edges as-is, inter-layer edges from the full-corpus network) …")
    G = build_graph(layer_data, big_matrix)
    n_intra = sum(1 for *_, d in G.edges(data=True) if d["edge_type"] == "intra")
    n_inter = sum(1 for *_, d in G.edges(data=True) if d["edge_type"] == "inter")
    print(f"  Nodes: {G.number_of_nodes()}  |  Intra-layer edges: {n_intra}  |  Inter-layer edges: {n_inter}")

    with open(os.path.join(out_dir, "multilayer_network.pkl"), "wb") as f:
        pickle.dump(G, f)
    print("  -> multilayer_network.pkl")

    print("Saving edge lists …")
    save_edge_lists(G, out_dir)

    print("Computing cluster-to-cluster connectivity between adjacent layers …")
    for a, b in LAYER_PAIRS:
        mean_weight, share = cluster_connectivity(big_matrix, layer_data, a, b)
        mean_weight.to_csv(os.path.join(out_dir, f"{a}_{b}_cluster_mean_weight.csv"), sep=";")
        share.to_csv(os.path.join(out_dir, f"{a}_{b}_cluster_weight_share.csv"), sep=";")
        print(f"  -> {a}_{b}_cluster_mean_weight.csv, {a}_{b}_cluster_weight_share.csv")

    print("Computing overall mean edge weight between consecutive layers …")
    pair_rows = [{"Layer_pair": f"{a}-{b}", "Mean_Weight": round(layer_pair_mean_weight(big_matrix, layer_data, a, b), 4)}
                 for a, b in LAYER_PAIRS]
    pd.DataFrame(pair_rows).to_csv(os.path.join(out_dir, "layer_pair_mean_weight.csv"), sep=";", index=False)
    print("  -> layer_pair_mean_weight.csv")

    print("Drawing 3D visualization …")
    plot_multilayer(G, layer_data, os.path.join(out_dir, "multilayer_network_visualization.png"))

    print("Done. Multilayer network built for n1 -> n2 -> n3 -> n4.")


if __name__ == "__main__":
    main()
