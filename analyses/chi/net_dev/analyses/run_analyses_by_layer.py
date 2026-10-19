"""
run_analyses_by_layer.py
=========================
Runs the same set of network analyses as ../analyses_chi.py, once for each
of the four "network_layer" networks (n1, n2, n3, n4).

Network source (per layer)
  ../generating_networks/<layer>/exemplar_network.npy
  ../generating_networks/<layer>/exemplar_metadata.csv
  ../generating_networks/<layer>/exemplar_feature_contributions.npz

Output (per layer, written into ./<layer>/)
  q04_edge_weight_distribution.png
  q05_qq_plot.png
  q07_node_strength_distribution.png
  q08_top100_nodes.csv / q08_bottom100_nodes.csv  (or fewer if layer has <100 nodes)
  q09_feature_contributions.csv
  q10_strength_assortativity.png
  results.csv
"""

import csv
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
from scipy import stats

ANALYSES_DIR = os.path.dirname(os.path.abspath(__file__))
NET_DEV_DIR  = os.path.dirname(ANALYSES_DIR)
GEN_DIR      = os.path.join(NET_DEV_DIR, "generating_networks")

LAYERS = ["n1", "n2", "n3", "n4"]


def load_layer_network(layer: str):
    layer_gen_dir = os.path.join(GEN_DIR, layer)
    matrix = np.load(os.path.join(layer_gen_dir, "exemplar_network.npy"))

    meta = pd.read_csv(os.path.join(layer_gen_dir, "exemplar_metadata.csv"), sep=";", dtype=str)
    id_col = next((c for c in meta.columns if c and c.strip().lower().endswith("id")), None)
    if id_col is None:
        raise KeyError(f"No identifier column ending with 'ID' found in metadata for layer {layer}")
    ids = meta[id_col].astype(str).tolist()

    contrib_path = os.path.join(layer_gen_dir, "exemplar_feature_contributions.npz")
    with np.load(contrib_path) as npz:
        feature_contributions = {key: npz[key] for key in npz.files}

    return matrix, ids, meta, feature_contributions


def run_analyses(layer: str, out_dir: str) -> None:
    print("\n" + "#" * 65)
    print(f"# Layer '{layer}'")
    print("#" * 65)

    matrix, ids, meta, feature_contributions = load_layer_network(layer)
    os.makedirs(out_dir, exist_ok=True)

    _results: list[tuple] = []

    # =========================================================================
    # Question 1: nodes, edges, density
    # =========================================================================
    n_nodes = matrix.shape[0]
    all_rows, all_cols = np.triu_indices(n_nodes, k=1)
    all_values = matrix[all_rows, all_cols]

    n_edges     = int(np.sum(all_values > 0))
    n_potential = n_nodes * (n_nodes - 1) // 2
    density     = n_edges / n_potential

    print("=" * 55)
    print("Question 1: Nodes and Edges")
    print("=" * 55)
    print(f"  Nodes                      : {n_nodes:>10,}")
    print(f"  Edges (weight > 0)         : {n_edges:>10,}")
    print(f"  Potential edges (max)      : {n_potential:>10,}")
    print(f"  Density (edges / potential): {density:>13.6f}")
    print(f"  Density (%)                : {density * 100:>10.2f} %")
    print()

    _results.append((
        1,
        "How many nodes and edges are there in the network? For the edges, how many "
        "are there as a ratio of the number of potential edges if every node was "
        "connected to every other node (network density)?",
        f"Nodes: {n_nodes:,} | Edges (weight > 0): {n_edges:,} | "
        f"Potential edges: {n_potential:,} | Density: {density:.6f} ({density*100:.2f}%)",
    ))

    # =========================================================================
    # Question 2: zero-similarity pairs
    # =========================================================================
    zero_mask = all_values == 0
    z_rows = all_rows[zero_mask]
    z_cols = all_cols[zero_mask]

    print("=" * 55)
    print("Question 2: Exemplar pairs with similarity = 0")
    print("=" * 55)
    print(f"  Number of zero-similarity pairs: {len(z_rows)}")
    print()

    _pair_strs = " | ".join(f"{ids[r]} \u2013 {ids[c]}" for r, c in zip(z_rows, z_cols))
    _results.append((
        2,
        "Which exemplar pairs share no edge (similarity = 0)? Report the ID numbers of the exemplars.",
        _pair_strs,
    ))

    # =========================================================================
    # Question 3: descriptive statistics of edge weights
    # =========================================================================
    ew_mean   = float(np.mean(all_values))
    ew_median = float(np.median(all_values))
    ew_std    = float(np.std(all_values))
    ew_mode_result = stats.mode(np.round(all_values, 4), keepdims=True)
    ew_mode   = float(ew_mode_result.mode[0])
    ew_mode_count = int(ew_mode_result.count[0])

    print("=" * 55)
    print("Question 3: Descriptive statistics of edge weights")
    print("=" * 55)
    print(f"  Mean              : {ew_mean:.6f}")
    print(f"  Median            : {ew_median:.6f}")
    print(f"  Mode              : {ew_mode:.4f}  (occurs {ew_mode_count:,} times)")
    print(f"  Std. deviation    : {ew_std:.6f}")
    print()

    _results.append((
        3,
        "What are the median, mean, mode and standard deviation of the edge weights?",
        f"Mean: {ew_mean:.6f} | Median: {ew_median:.6f} | "
        f"Mode: {ew_mode:.4f} (occurs {ew_mode_count:,} times) | "
        f"Std. deviation: {ew_std:.6f}",
    ))

    # =========================================================================
    # Question 4: distribution of edge weights (histogram)
    # =========================================================================
    print("=" * 55)
    print("Question 4: Distribution of edge weights (histogram)")
    print("=" * 55)

    fig, ax = plt.subplots(figsize=(10, 5))
    counts, bins, patches = ax.hist(all_values, bins=20, range=(0.0, 1.0),
                                     color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(ew_mean,   color="crimson",    linestyle="--", linewidth=1.5,
               label=f"Mean ({ew_mean:.3f})")
    ax.axvline(ew_median, color="darkorange", linestyle=":",  linewidth=1.5,
               label=f"Median ({ew_median:.3f})")
    ax.axvline(ew_mode,   color="seagreen",   linestyle="-.", linewidth=1.5,
               label=f"Mode ({ew_mode:.2f})")
    ax.set_xlabel("Edge weight (pairwise similarity score)", fontsize=12)
    ax.set_ylabel("Frequency (count of edges)", fontsize=12)
    ax.set_title(f"Distribution of Edge Weights \u2014 Child ({layer})", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0.0, 1.0)
    plt.tight_layout()

    plot_path = os.path.join(out_dir, "q04_edge_weight_distribution.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  Histogram saved to: {plot_path}")
    print()

    _results.append((
        4,
        "Plot the distribution of edge weights.",
        "Histogram with 20 bins (width 0.05). Saved as q04_edge_weight_distribution.png",
    ))

    # =========================================================================
    # Question 5: normality test (Shapiro-Wilk + Q-Q plot)
    # =========================================================================
    print("=" * 55)
    print("Question 5: Normality test (Shapiro-Wilk + Q-Q plot)")
    print("=" * 55)

    np.random.seed(42)
    sample_size = min(5000, len(all_values))
    sample = np.random.choice(all_values, size=sample_size, replace=False)

    stat, p_value = stats.shapiro(sample)
    print(f"  Shapiro-Wilk test (n={sample_size}):")
    print(f"    Test statistic : {stat:.6f}")
    print(f"    p-value        : {p_value:.2e}")
    result_str = "REJECT normality (p < 0.05)" if p_value < 0.05 else "FAIL TO REJECT normality (p >= 0.05)"
    print(f"    Result         : {result_str}")
    print()

    fig, ax = plt.subplots(figsize=(8, 6))
    stats.probplot(all_values, dist="norm", plot=ax)
    ax.set_title(f"Q-Q Plot: Edge Weights vs Normal Distribution ({layer})", fontsize=13)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    qq_path = os.path.join(out_dir, "q05_qq_plot.png")
    fig.savefig(qq_path, dpi=150)
    plt.close(fig)
    print(f"  Q-Q plot saved to: {qq_path}")
    print()

    _results.append((
        5,
        "Test whether edge weights follow a normal distribution (Shapiro-Wilk + Q-Q plot).",
        f"Statistic: {stat:.6f}, p-value: {p_value:.2e} \u2192 {result_str}. See q05_qq_plot.png for visualization.",
    ))

    # =========================================================================
    # Question 6: exemplar pairs at specific similarity ranges
    # =========================================================================
    print("=" * 55)
    print("Question 6: Exemplar pairs at specific similarity ranges")
    print("=" * 55)

    def find_pairs_in_range(values, rows, cols, min_val, max_val, n_pairs=10):
        mask = (values >= min_val) & (values <= max_val)
        matched_rows = rows[mask]
        matched_cols = cols[mask]
        matched_vals = values[mask]
        if len(matched_rows) == 0:
            return []
        idx = np.random.choice(len(matched_rows), size=min(n_pairs, len(matched_rows)), replace=False)
        return [(matched_rows[i], matched_cols[i], matched_vals[i]) for i in idx]

    np.random.seed(42)
    pairs_03 = find_pairs_in_range(all_values, all_rows, all_cols, 0.25, 0.35, 10)
    pairs_01 = find_pairs_in_range(all_values, all_rows, all_cols, 0.05, 0.15, 10)
    pairs_08 = find_pairs_in_range(all_values, all_rows, all_cols, 0.80, 1.01, 10)

    pairs_03_str = " | ".join(f"{ids[r]}-{ids[c]}" for r, c, _ in pairs_03)
    pairs_01_str = " | ".join(f"{ids[r]}-{ids[c]}" for r, c, _ in pairs_01)
    pairs_08_str = " | ".join(f"{ids[r]}-{ids[c]}" for r, c, _ in pairs_08)
    print(f"  ~0.3 pairs found: {len(pairs_03)} | ~0.1 pairs found: {len(pairs_01)} | >0.8 pairs found: {len(pairs_08)}")
    print()

    _results.append((
        6,
        "Find exemplar pairs at similarity ranges: ~0.3, ~0.1, and >0.8",
        f"~0.3: {pairs_03_str} | ~0.1: {pairs_01_str} | >0.8: {pairs_08_str}",
    ))

    # =========================================================================
    # Question 7: distribution of node strength
    # =========================================================================
    print("=" * 55)
    print("Question 7: Distribution of node strength")
    print("=" * 55)

    node_strength = matrix.sum(axis=1) - np.diag(matrix)

    ns_mean   = float(np.mean(node_strength))
    ns_median = float(np.median(node_strength))
    ns_std    = float(np.std(node_strength))
    ns_min    = float(np.min(node_strength))
    ns_max    = float(np.max(node_strength))

    print(f"  Min    : {ns_min:.4f}")
    print(f"  Max    : {ns_max:.4f}")
    print(f"  Mean   : {ns_mean:.4f}")
    print(f"  Median : {ns_median:.4f}")
    print(f"  Std    : {ns_std:.4f}")
    print()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(node_strength, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(ns_mean,   color="crimson",    linestyle="--", linewidth=1.5,
               label=f"Mean ({ns_mean:.1f})")
    ax.axvline(ns_median, color="darkorange", linestyle=":",  linewidth=1.5,
               label=f"Median ({ns_median:.1f})")
    ax.set_xlabel("Node strength (sum of edge weights)", fontsize=12)
    ax.set_ylabel("Frequency (number of nodes)", fontsize=12)
    ax.set_title(f"Distribution of Node Strength \u2014 Child ({layer})", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()

    ns_plot_path = os.path.join(out_dir, "q07_node_strength_distribution.png")
    fig.savefig(ns_plot_path, dpi=150)
    plt.close(fig)
    print(f"  Histogram saved to: {ns_plot_path}")
    print()

    _results.append((
        7,
        "What is the distribution of node strength (sum of edge weights per node)?",
        f"Min: {ns_min:.4f} | Max: {ns_max:.4f} | Mean: {ns_mean:.4f} | "
        f"Median: {ns_median:.4f} | Std: {ns_std:.4f} | See q07_node_strength_distribution.png",
    ))

    # =========================================================================
    # Question 8: top/bottom nodes by strength (100, or fewer if layer smaller)
    # =========================================================================
    print("=" * 55)
    print("Question 8: Top and bottom nodes by strength")
    print("=" * 55)

    top_n = min(100, n_nodes)

    strength_df = meta.copy()
    strength_df["Node_strength"]            = node_strength
    strength_df["Node_strength_normalised"] = node_strength / (n_nodes - 1)

    top_df    = strength_df.nlargest(top_n,  "Node_strength").reset_index(drop=True)
    bottom_df = strength_df.nsmallest(top_n, "Node_strength").reset_index(drop=True)
    top_df["Rank"]    = range(1, top_n + 1)
    bottom_df["Rank"] = range(1, top_n + 1)

    col_order = ["Rank", "Node_strength", "Node_strength_normalised",
                 "ID", "Speaker", "Utterance",
                 "Verb", "Subject", "DO", "AO", "Argument order", "File"]

    top_out    = top_df[[c for c in col_order if c in top_df.columns]]
    bottom_out = bottom_df[[c for c in col_order if c in bottom_df.columns]]

    top_path    = os.path.join(out_dir, f"q08_top{top_n}_nodes.csv")
    bottom_path = os.path.join(out_dir, f"q08_bottom{top_n}_nodes.csv")
    top_out.to_csv(top_path,    index=False, sep=";", encoding="utf-8")
    bottom_out.to_csv(bottom_path, index=False, sep=";", encoding="utf-8")

    print(f"  Top {top_n} saved to   : {top_path}")
    print(f"  Bottom {top_n} saved to: {bottom_path}")
    print()

    _results.append((
        8,
        f"Which are the {top_n} nodes with highest and lowest node strength?",
        f"Top {top_n} saved to {os.path.basename(top_path)} \u00b7 Bottom {top_n} saved to {os.path.basename(bottom_path)}",
    ))

    # =========================================================================
    # Question 9: feature contributions to edge weights
    # =========================================================================
    print("=" * 55)
    print("Question 9: Feature contributions to edge weights")
    print("=" * 55)

    _SCALE = 0.2
    _ii, _jj = all_rows, all_cols
    _total_pairs = len(_ii)

    _feature_results = []
    for _feat, _contrib in feature_contributions.items():
        _upper_contrib = _contrib[_ii, _jj]
        _total_weight  = float(_upper_contrib.sum())
        _n_edges       = int((_upper_contrib > 0).sum())
        if _feat == "Argument order":
            _sub02_weight  = 0.0
            _n_sub02_edges = 0
        else:
            _sub02_mask    = (_upper_contrib > 0) & (_upper_contrib < _SCALE)
            _sub02_weight  = float(_upper_contrib[_sub02_mask].sum())
            _n_sub02_edges = int(_sub02_mask.sum())

        _feature_results.append({
            "Feature":                   _feat,
            "Total_weight_contribution": _total_weight,
            "N_edges_with_contribution": _n_edges,
            "Weight_from_sub0.2":        _sub02_weight,
            "N_sub02_edges":             _n_sub02_edges,
        })
        print(f"    {_feat}: total weight {_total_weight:,.4f}  |  contributing edges {_n_edges:,}")

    _df_feat = pd.DataFrame(_feature_results)

    _grand_weight = _df_feat["Total_weight_contribution"].sum()
    _df_feat["Pct_of_total_weight"] = (
        _df_feat["Total_weight_contribution"] / _grand_weight * 100
    ).round(2)
    _df_feat["Pct_of_all_edges"] = (
        _df_feat["N_edges_with_contribution"] / _total_pairs * 100
    ).round(2)
    _df_feat["Mean_contribution_per_contributing_edge"] = (
        _df_feat["Total_weight_contribution"] / _df_feat["N_edges_with_contribution"]
    ).round(6)
    _df_feat["Pct_weight_from_sub0.2"] = (
        _df_feat["Weight_from_sub0.2"] / _df_feat["Total_weight_contribution"] * 100
    ).round(2)
    _df_feat["Mean_contribution_sub02_edges"] = (
        _df_feat["Weight_from_sub0.2"] / _df_feat["N_sub02_edges"].replace(0, float("nan"))
    ).round(6)

    _grand_sub02   = _df_feat["Weight_from_sub0.2"].sum()
    _grand_n_sub02 = _df_feat["N_sub02_edges"].sum()
    _totals_row = pd.DataFrame([{
        "Feature":                                   "TOTAL",
        "Total_weight_contribution":                 _grand_weight,
        "N_edges_with_contribution":                 "-",
        "Pct_of_total_weight":                       100.0,
        "Pct_of_all_edges":                          "-",
        "Mean_contribution_per_contributing_edge":   "-",
        "Weight_from_sub0.2":                        _grand_sub02,
        "N_sub02_edges":                             _grand_n_sub02,
        "Pct_weight_from_sub0.2":                    round(_grand_sub02 / _grand_weight * 100, 2) if _grand_weight else 0.0,
        "Mean_contribution_sub02_edges":             round(_grand_sub02 / _grand_n_sub02, 6) if _grand_n_sub02 > 0 else float("nan"),
    }])
    _df_feat_out = pd.concat([_df_feat, _totals_row], ignore_index=True)

    print()
    _feat_path = os.path.join(out_dir, "q09_feature_contributions.csv")
    _df_feat_out.to_csv(_feat_path, index=False, sep=";", encoding="utf-8")
    print(f"  Saved to: {_feat_path}")
    print()

    _results.append((
        9,
        "How much does each feature contribute to establishing edges in the network?",
        "See q09_feature_contributions.csv \u2014 "
        + (
            f"{_df_feat.loc[_df_feat['Pct_of_total_weight'].idxmax(),'Feature']} largest weight contributor "
            f"({_df_feat['Pct_of_total_weight'].max():.1f}%); "
            f"{_df_feat.loc[_df_feat['Pct_of_total_weight'].idxmin(),'Feature']} smallest "
            f"({_df_feat['Pct_of_total_weight'].min():.1f}%)"
        ),
    ))

    # =========================================================================
    # Question 10: strength assortativity
    # =========================================================================
    print("=" * 55)
    print("Question 10: Strength assortativity")
    print("=" * 55)

    s_i = node_strength[all_rows]
    s_j = node_strength[all_cols]
    w   = all_values

    def _weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        wn       = weights / weights.sum()
        mean_x   = float(np.dot(wn, x))
        mean_y   = float(np.dot(wn, y))
        dx, dy   = x - mean_x, y - mean_y
        cov      = float(np.dot(wn, dx * dy))
        var_x    = float(np.dot(wn, dx ** 2))
        var_y    = float(np.dot(wn, dy ** 2))
        denom    = np.sqrt(var_x * var_y)
        return cov / denom if denom > 0 else float("nan")

    r_unw, p_unw = stats.pearsonr(s_i, s_j)
    r_w = _weighted_pearson(s_i, s_j, w)
    avg_s = (s_i + s_j) / 2.0
    r_ws, p_ws = stats.pearsonr(w, avg_s)

    print(f"  (a) Unweighted strength assortativity  r = {r_unw:+.6f}  (p = {p_unw:.2e})")
    print(f"  (b) Weighted   strength assortativity  r = {r_w:+.6f}")
    print(f"  (c) Edge weight vs. avg endpoint strength  r = {r_ws:+.6f}  (p = {p_ws:.2e})")
    print()

    if r_unw > 0.1:
        _interp_a = "assortative (high-strength nodes link to high-strength nodes)"
    elif r_unw < -0.1:
        _interp_a = "disassortative (high-strength nodes link to low-strength nodes)"
    else:
        _interp_a = "approximately neutral (no clear strength-based preference)"

    if r_ws > 0.1:
        _interp_c = "high-weight edges preferentially connect high-strength nodes"
    elif r_ws < -0.1:
        _interp_c = "high-weight edges preferentially connect low-strength nodes"
    else:
        _interp_c = "edge weight is largely independent of endpoint strength"
    print(f"  Interpretation (a): {_interp_a}")
    print(f"  Interpretation (c): {_interp_c}")
    print()

    np.random.seed(42)
    _n_sample = min(300_000, len(s_i))
    _idx_s    = np.random.choice(len(s_i), size=_n_sample, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    hb = axes[0].hexbin(s_i[_idx_s], s_j[_idx_s], gridsize=60, cmap="YlOrRd", mincnt=1)
    axes[0].set_xlabel("Strength of node i", fontsize=11)
    axes[0].set_ylabel("Strength of node j", fontsize=11)
    axes[0].set_title(
        f"Strength assortativity (hexbin) \u2014 {layer}\nr (unweighted) = {r_unw:+.4f}, "
        f"r (weighted) = {r_w:+.4f}",
        fontsize=11,
    )
    fig.colorbar(hb, ax=axes[0], label="Edge count")

    sc = axes[1].scatter(avg_s[_idx_s], w[_idx_s],
                          c=w[_idx_s], cmap="viridis", alpha=0.15, s=1,
                          vmin=w.min(), vmax=w.max())
    axes[1].set_xlabel("Average strength of endpoints  (s_i + s_j) / 2", fontsize=11)
    axes[1].set_ylabel("Edge weight (similarity score)", fontsize=11)
    axes[1].set_title(
        f"Edge weight vs. avg endpoint strength \u2014 {layer}\nr = {r_ws:+.4f}  (p = {p_ws:.2e})",
        fontsize=11,
    )
    fig.colorbar(sc, ax=axes[1], label="Edge weight")

    plt.tight_layout()
    assor_path = os.path.join(out_dir, "q10_strength_assortativity.png")
    fig.savefig(assor_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {assor_path}")
    print()

    _results.append((
        10,
        "Degree / strength assortativity: are nodes with high edge weights mostly "
        "connected to other high-strength nodes, or to lower-strength nodes? How is "
        "degree assortativity typically measured?",
        f"Measured as Pearson r of node strengths at both ends of each edge. "
        f"Unweighted r = {r_unw:+.6f} (p={p_unw:.2e}); "
        f"weighted r = {r_w:+.6f}; "
        f"edge-weight vs avg-endpoint-strength r = {r_ws:+.6f} (p={p_ws:.2e}). "
        f"Interpretation: {_interp_a}. "
        f"See q10_strength_assortativity.png.",
    ))

    # =========================================================================
    # Question 11: combined strength of the 10 strongest nodes
    # =========================================================================
    print("=" * 55)
    print("Question 11: Combined strength of the 10 strongest nodes")
    print("=" * 55)

    top10_n = min(10, n_nodes)
    top10_node_strength = np.sort(node_strength)[::-1][:top10_n]
    top10_strength_sum = float(top10_node_strength.sum())
    total_strength_sum = float(node_strength.sum())
    top10_strength_pct = top10_strength_sum / total_strength_sum * 100 if total_strength_sum else 0.0

    print(f"  Combined strength of top {top10_n} nodes  : {top10_strength_sum:.4f}")
    print(f"  Total strength across all {n_nodes} nodes : {total_strength_sum:.4f}")
    print(f"  Percentage of total                       : {top10_strength_pct:.2f} %")
    print()

    _results.append((
        11,
        "What is the combined node strength of the 10 strongest nodes, and what "
        "percentage of the total combined node strength across all nodes does this represent?",
        f"Combined strength of top {top10_n} nodes: {top10_strength_sum:.4f} "
        f"({top10_strength_pct:.2f}% of total {total_strength_sum:.4f} across all {n_nodes} nodes)",
    ))

    # =========================================================================
    # Question 12: combined weight of the 10 heaviest edges
    # =========================================================================
    print("=" * 55)
    print("Question 12: Combined weight of the 10 heaviest edges")
    print("=" * 55)

    top10_e = min(10, len(all_values))
    top10_edge_weights = np.sort(all_values)[::-1][:top10_e]
    top10_edge_sum = float(top10_edge_weights.sum())
    total_edge_sum = float(all_values.sum())
    top10_edge_pct = top10_edge_sum / total_edge_sum * 100 if total_edge_sum else 0.0

    print(f"  Combined weight of top {top10_e} edges         : {top10_edge_sum:.4f}")
    print(f"  Total edge weight across all {len(all_values)} pairs : {total_edge_sum:.4f}")
    print(f"  Percentage of total                            : {top10_edge_pct:.2f} %")
    print()

    _results.append((
        12,
        "What is the combined edge weight of the 10 heaviest edges, and what "
        "percentage of the total edge weight of the network does this represent?",
        f"Combined weight of top {top10_e} edges: {top10_edge_sum:.4f} "
        f"({top10_edge_pct:.2f}% of total {total_edge_sum:.4f})",
    ))

    # =========================================================================
    # Save results to CSV
    # =========================================================================
    _csv_path = os.path.join(out_dir, "results.csv")
    with open(_csv_path, "w", newline="", encoding="utf-8") as _f:
        _writer = csv.writer(_f)
        _writer.writerow(["number", "question", "answer", "script"])
        for _num, _q, _a in _results:
            _writer.writerow([_num, _q, _a, "run_analyses_by_layer.py"])
    print(f"Results written to: {_csv_path}")


def main() -> None:
    for layer in LAYERS:
        out_dir = os.path.join(ANALYSES_DIR, layer)
        run_analyses(layer, out_dir)
    print("\nDone. All four layer analyses are complete.")


if __name__ == "__main__":
    main()
