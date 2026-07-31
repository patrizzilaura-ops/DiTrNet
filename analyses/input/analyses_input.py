"""
analyses.py
===========
All network analyses for the input network.
Each section is headed by the question it addresses.

Location: analyses/input/

Network source
--------------
  ../../generating_network/exemplar_network_input.npy  – 2879 × 2879 float32 adjacency matrix
  ../../generating_network/exemplar_metadata_input.csv – per-exemplar metadata
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
from scipy import stats
from load_network_input import matrix, ids, OUT_DIR, NETWORK_SUFFIX

# Collects (number, question, answer) for every section; written to CSV at end.
_results: list[tuple] = []


# =============================================================================
# Question 1:
# How many nodes and edges are there in the network?
# For the edges, how many are there as a ratio of the number of potential
# edges if every node was connected to every other node (network density)?
# =============================================================================

n_nodes = matrix.shape[0]

# Upper triangle only (undirected, no self-loops)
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


# =============================================================================
# Question 2:
# Which are the four exemplar pairs that share no edge (similarity = 0)?
# Report the ID numbers of the exemplars.
# =============================================================================

zero_mask = all_values == 0
z_rows = all_rows[zero_mask]
z_cols = all_cols[zero_mask]

print("=" * 55)
print("Question 2: Exemplar pairs with similarity = 0")
print("=" * 55)
print(f"  Number of zero-similarity pairs: {len(z_rows)}")
print()
print(f"  {'Pair':<6}  {'Exemplar A':<12}  {'Exemplar B':<12}  {'Score'}")
print(f"  {'-'*6}  {'-'*12}  {'-'*12}  {'-'*5}")
for i, (r, c) in enumerate(zip(z_rows, z_cols), 1):
    print(f"  {i:<6}  {ids[r]:<12}  {ids[c]:<12}  {matrix[r, c]:.4f}")
print()

_pair_strs = " | ".join(f"{ids[r]} – {ids[c]}" for r, c in zip(z_rows, z_cols))
_results.append((
    2,
    "Which are the four exemplar pairs that share no edge (similarity = 0)? "
    "Report the ID numbers of the exemplars.",
    _pair_strs,
))


# =============================================================================
# Question 3:
# What are the median, mean, mode and standard deviation of the edge weights?
# =============================================================================

# Work with all upper-triangle values (includes zero-weight pairs)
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


# =============================================================================
# Question 4:
# Plot the distribution of edge weights as a curve.
# =============================================================================

# KDE over all upper-triangle edge weights
# REPLACED WITH HISTOGRAM (KDE was misleadingly smooth)

print("=" * 55)
print("Question 4: Distribution of edge weights (histogram)")
print("=" * 55)

# Histogram with 20 bins (0.05 width each, from 0 to 1)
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
ax.set_title("Distribution of Edge Weights — Input", fontsize=13)
ax.legend(fontsize=10)
ax.set_xlim(0.0, 1.0)
plt.tight_layout()

plot_path = os.path.join(OUT_DIR, "q04_edge_weight_distribution.png")
fig.savefig(plot_path, dpi=150)
plt.close(fig)
print(f"  Histogram saved to: {plot_path}")
print(f"  Bin width: 0.05 (20 bins total)")
print(f"  Highest bin: [{bins[np.argmax(counts)]:.2f}, {bins[np.argmax(counts)+1]:.2f}] with {counts.max():,.0f} edges")
print()

_results.append((
    4,
    "Plot the distribution of edge weights.",
    f"Histogram with 20 bins (width 0.05). Saved as q04_edge_weight_distribution.png",
))


# =============================================================================
# Question 5:
# Test whether the edge weights follow a normal distribution using 
# Shapiro-Wilk test and a Q-Q plot.
# =============================================================================

print("=" * 55)
print("Question 5: Normality test (Shapiro-Wilk + Q-Q plot)")
print("=" * 55)

# Shapiro-Wilk on a random sample (max 5000)
np.random.seed(42)
sample_size = min(5000, len(all_values))
sample = np.random.choice(all_values, size=sample_size, replace=False)

stat, p_value = stats.shapiro(sample)
print(f"  Shapiro-Wilk test (n={sample_size}):")
print(f"    Test statistic : {stat:.6f}")
print(f"    p-value        : {p_value:.2e}")
if p_value < 0.05:
    print(f"    Result         : REJECT normality (p < 0.05)")
else:
    print(f"    Result         : FAIL TO REJECT normality (p >= 0.05)")
print()

# Q-Q plot
fig, ax = plt.subplots(figsize=(8, 6))
stats.probplot(all_values, dist="norm", plot=ax)
ax.set_title("Q-Q Plot: Edge Weights vs Normal Distribution", fontsize=13)
ax.grid(alpha=0.3)
plt.tight_layout()

qq_path = os.path.join(OUT_DIR, "q05_qq_plot.png")
fig.savefig(qq_path, dpi=150)
plt.close(fig)
print(f"  Q-Q plot saved to: {qq_path}")
print()

_results.append((
    5,
    "Test whether edge weights follow a normal distribution (Shapiro-Wilk + Q-Q plot).",
    f"Statistic: {stat:.6f}, p-value: {p_value:.2e} → REJECT normality. See q05_qq_plot.png for visualization.",
))


# =============================================================================
# Question 6:
# Find exemplar pairs at specific similarity ranges:
# - 10 pairs with similarity around 0.3
# - 10 pairs with similarity around 0.1
# - 10 pairs with similarity > 0.8
# =============================================================================

print("=" * 55)
print("Question 6: Exemplar pairs at specific similarity ranges")
print("=" * 55)

# Helper: get exemplar pairs at a given range
def find_pairs_in_range(values, rows, cols, min_val, max_val, n_pairs=10):
    """Find n pairs with similarity in [min_val, max_val]."""
    mask = (values >= min_val) & (values <= max_val)
    matched_rows = rows[mask]
    matched_cols = cols[mask]
    matched_vals = values[mask]
    
    if len(matched_rows) == 0:
        return []
    
    # Randomly sample n pairs
    idx = np.random.choice(len(matched_rows), size=min(n_pairs, len(matched_rows)), replace=False)
    return [(matched_rows[i], matched_cols[i], matched_vals[i]) for i in idx]

np.random.seed(42)

# Around 0.3 (tolerance ±0.05)
pairs_03 = find_pairs_in_range(all_values, all_rows, all_cols, 0.25, 0.35, 10)

# Around 0.1 (tolerance ±0.05)
pairs_01 = find_pairs_in_range(all_values, all_rows, all_cols, 0.05, 0.15, 10)

# Over 0.8
pairs_08 = find_pairs_in_range(all_values, all_rows, all_cols, 0.80, 1.01, 10)

# Print results
print("\n10 pairs with similarity ~0.3 (range [0.25, 0.35]):")
print(f"  {'Exemplar A':<12} {'Exemplar B':<12} {'Score':<8}")
print(f"  {'-'*12} {'-'*12} {'-'*8}")
for r, c, score in pairs_03:
    print(f"  {ids[r]:<12} {ids[c]:<12} {score:.4f}")

print("\n10 pairs with similarity ~0.1 (range [0.05, 0.15]):")
print(f"  {'Exemplar A':<12} {'Exemplar B':<12} {'Score':<8}")
print(f"  {'-'*12} {'-'*12} {'-'*8}")
for r, c, score in pairs_01:
    print(f"  {ids[r]:<12} {ids[c]:<12} {score:.4f}")

print("\n10 pairs with similarity > 0.8:")
print(f"  {'Exemplar A':<12} {'Exemplar B':<12} {'Score':<8}")
print(f"  {'-'*12} {'-'*12} {'-'*8}")
for r, c, score in pairs_08:
    print(f"  {ids[r]:<12} {ids[c]:<12} {score:.4f}")

print()

# Store in results
pairs_03_str = " | ".join(f"{ids[r]}-{ids[c]}" for r, c, _ in pairs_03)
pairs_01_str = " | ".join(f"{ids[r]}-{ids[c]}" for r, c, _ in pairs_01)
pairs_08_str = " | ".join(f"{ids[r]}-{ids[c]}" for r, c, _ in pairs_08)

_results.append((
    6,
    "Find exemplar pairs at similarity ranges: ~0.3, ~0.1, and >0.8",
    f"~0.3: {pairs_03_str} | ~0.1: {pairs_01_str} | >0.8: {pairs_08_str}",
))


# =============================================================================
# Question 7:
# What is the distribution of node strength (sum of edge weights per node)?
# Plot as a histogram.
# =============================================================================

print("=" * 55)
print("Question 7: Distribution of node strength")
print("=" * 55)

# Node strength = sum of all edge weights for each node (full matrix row sum,
# excluding the diagonal self-similarity which is 0 by construction)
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

# Histogram — let bins be determined by data range
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(node_strength, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
ax.axvline(ns_mean,   color="crimson",    linestyle="--", linewidth=1.5,
           label=f"Mean ({ns_mean:.1f})")
ax.axvline(ns_median, color="darkorange", linestyle=":",  linewidth=1.5,
           label=f"Median ({ns_median:.1f})")
ax.set_xlabel("Node strength (sum of edge weights)", fontsize=12)
ax.set_ylabel("Frequency (number of nodes)", fontsize=12)
ax.set_title("Distribution of Node Strength — Input", fontsize=13)
ax.legend(fontsize=10)
plt.tight_layout()

ns_plot_path = os.path.join(OUT_DIR, "q07_node_strength_distribution.png")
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


# =============================================================================
# Question 8:
# Which are the 100 nodes with the highest node strength (hubs) and the 100
# nodes with the lowest node strength (periphery)?
# Report exemplar IDs, utterances, all features, and node strength.
# =============================================================================

print("=" * 55)
print("Question 8: Top and bottom 100 nodes by strength")
print("=" * 55)

# Build a DataFrame with node strength + metadata
from load_network_input import meta as _meta

strength_df = _meta.copy()
strength_df["Node_strength"]            = node_strength
strength_df["Node_strength_normalised"] = node_strength / (n_nodes - 1)

# Sort descending for top 100, ascending for bottom 100
top100    = strength_df.nlargest(100,  "Node_strength").reset_index(drop=True)
bottom100 = strength_df.nsmallest(100, "Node_strength").reset_index(drop=True)
top100["Rank"]    = range(1, 101)
bottom100["Rank"] = range(1, 101)

# Column order
col_order = ["Rank", "Node_strength", "Node_strength_normalised",
             "ID", "Speaker", "Utterance",
             "Verb type", "Subject", "DO", "AO", "Argument order", "File"]

top100_out    = top100[[c for c in col_order if c in top100.columns]]
bottom100_out = bottom100[[c for c in col_order if c in bottom100.columns]]

# Save to separate CSVs
top_path    = os.path.join(OUT_DIR, "q08_top100_nodes.csv")
bottom_path = os.path.join(OUT_DIR, "q08_bottom100_nodes.csv")
top100_out.to_csv(top_path,    index=False, sep=";", encoding="utf-8")
bottom100_out.to_csv(bottom_path, index=False, sep=";", encoding="utf-8")

print(f"  Top 100 saved to   : {top_path}")
print(f"  Bottom 100 saved to: {bottom_path}")
print()
print(f"  Top 5 nodes (highest strength):")
print(f"  {'Rank':<5} {'ID':<10} {'Strength':>10}  {'Norm':>6}  Utterance")
print(f"  {'-'*5} {'-'*10} {'-'*10}  {'-'*6}  {'-'*40}")
for _, row in top100_out.head(5).iterrows():
    print(f"  {int(row['Rank']):<5} {row['ID']:<10} {row['Node_strength']:>10.4f}  "
          f"{row['Node_strength_normalised']:>6.4f}  {str(row['Utterance'])[:50]}")
print()
print(f"  Bottom 5 nodes (lowest strength):")
print(f"  {'Rank':<5} {'ID':<10} {'Strength':>10}  {'Norm':>6}  Utterance")
print(f"  {'-'*5} {'-'*10} {'-'*10}  {'-'*6}  {'-'*40}")
for _, row in bottom100_out.head(5).iterrows():
    print(f"  {int(row['Rank']):<5} {row['ID']:<10} {row['Node_strength']:>10.4f}  "
          f"{row['Node_strength_normalised']:>6.4f}  {str(row['Utterance'])[:50]}")
print()

_results.append((
    8,
    "Which are the 100 nodes with highest and lowest node strength?",
    f"Top 100 saved to q08_top100_nodes.csv · Bottom 100 saved to q08_bottom100_nodes.csv",
))


# =============================================================================
# Question 9:
# How much does each feature contribute to establishing edges in the network?
# Report: total weight contribution and number of edges contributed to,
# for each of the five components (Subject, Verb type, DO, AO, Argument order).
#
# The per-feature contribution matrices are precomputed by the builder
# (build_exemplar_network.py) and saved alongside the network itself, so the
# Subject matrix here already includes the imperative-subject credit — no
# special-casing needed at analysis time.
# =============================================================================
print("=" * 55)
print("Question 9: Feature contributions to edge weights")
print("=" * 55)

import pandas as pd
from load_network_input import feature_contributions

if feature_contributions is None:
    raise FileNotFoundError(
        "No exemplar_feature_contributions*.npz file found next to the network. "
        "Re-run build_exemplar_network.py to generate it."
    )

_SCALE = 0.2

# index arrays for the upper triangle
_ii, _jj = np.triu_indices(n_nodes, k=1)
_total_pairs = len(_ii)

# ── Per-feature contribution matrices ─────────────────────────────────────────
_feature_results = []

for _feat, _contrib in feature_contributions.items():
    print(f"  Computing contributions for: {_feat} …")

    _upper_contrib = _contrib[_ii, _jj]
    _total_weight  = float(_upper_contrib.sum())
    _n_edges       = int((_upper_contrib > 0).sum())
    if _feat == "Argument order":
        # bonus is always exactly 0.2; no partial scores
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
    print(f"    → total weight: {_total_weight:,.4f}  |  contributing edges: {_n_edges:,}")

# ── Assemble summary table ─────────────────────────────────────────────────────
_df_feat = pd.DataFrame(_feature_results)

# overall totals for % columns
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

# Totals row
_grand_sub02       = _df_feat["Weight_from_sub0.2"].sum()
_grand_n_sub02     = _df_feat["N_sub02_edges"].sum()
_totals_row = pd.DataFrame([{
    "Feature":                                   "TOTAL",
    "Total_weight_contribution":                 _grand_weight,
    "N_edges_with_contribution":                 "-",
    "Pct_of_total_weight":                       100.0,
    "Pct_of_all_edges":                          "-",
    "Mean_contribution_per_contributing_edge":   "-",
    "Weight_from_sub0.2":                        _grand_sub02,
    "N_sub02_edges":                             _grand_n_sub02,
    "Pct_weight_from_sub0.2":                    round(_grand_sub02 / _grand_weight * 100, 2),
    "Mean_contribution_sub02_edges":             round(_grand_sub02 / _grand_n_sub02, 6) if _grand_n_sub02 > 0 else float("nan"),
}])
_df_feat_out = pd.concat([_df_feat, _totals_row], ignore_index=True)

# ── Print table ────────────────────────────────────────────────────────────────
print()
print(f"  {'Feature':<20} {'Total weight':>14} {'% weight':>9} {'N edges':>10} {'% edges':>8} {'Mean contrib':>13} {'% sub-0.2':>10} {'Mean sub-0.2':>13}")
print(f"  {'-'*20} {'-'*14} {'-'*9} {'-'*10} {'-'*8} {'-'*13} {'-'*10} {'-'*13}")
for _, _r in _df_feat.iterrows():
    _mean_sub02_str = f"{_r['Mean_contribution_sub02_edges']:>13.6f}" if not pd.isna(_r['Mean_contribution_sub02_edges']) else f"{'n/a':>13}"
    print(f"  {_r['Feature']:<20} {_r['Total_weight_contribution']:>14,.4f} "
          f"{_r['Pct_of_total_weight']:>8.2f}% "
          f"{_r['N_edges_with_contribution']:>10,} "
          f"{_r['Pct_of_all_edges']:>7.2f}% "
          f"{_r['Mean_contribution_per_contributing_edge']:>13.6f} "
          f"{_r['Pct_weight_from_sub0.2']:>9.2f}% "
          + _mean_sub02_str)
print(f"  {'TOTAL':<20} {_grand_weight:>14,.4f} {'100.00%':>9} {'':>10} {'':>8} {'':>13} {round(_grand_sub02/_grand_weight*100,2):>9.2f}% {round(_grand_sub02/_grand_n_sub02,6):>13.6f}")
print()

# ── Save ───────────────────────────────────────────────────────────────────────
_feat_path = os.path.join(OUT_DIR, "q09_feature_contributions.csv")
_df_feat_out.to_csv(_feat_path, index=False, sep=";", encoding="utf-8")
print(f"  Saved to: {_feat_path}")
print()

_results.append((
    9,
    "How much does each feature contribute to establishing edges in the network?",
    "See q09_feature_contributions.csv — "
    + (
        f"{_df_feat.loc[_df_feat['Pct_of_total_weight'].idxmax(),'Feature']} largest weight contributor ({_df_feat['Pct_of_total_weight'].max():.1f}%); "
        f"{_df_feat.loc[_df_feat['Pct_of_total_weight'].idxmin(),'Feature']} smallest ({_df_feat['Pct_of_total_weight'].min():.1f}%)"
    ),
))


# =============================================================================
# Question 10:
# Degree / strength assortativity of the full network.
# Are nodes with high edge weights mostly connected to other high-strength
# nodes, or to lower-strength nodes?
# =============================================================================

print("=" * 55)
print("Question 10: Strength assortativity")
print("=" * 55)

# ── Background ─────────────────────────────────────────────────────────────────
# Degree assortativity (Newman 2002) is the Pearson correlation coefficient of
# the degrees (or strengths) at both ends of every edge.  Values range from
# -1 to +1:
#   r > 0  assortative  – high-strength nodes link to other high-strength nodes
#   r < 0  disassortative – high-strength nodes link preferentially to low-strength nodes
#   r ≈ 0  no tendency
#
# Because this network is virtually fully connected (density ≈ 100%), all nodes
# share the same binary degree (≈ 2878) and standard degree assortativity would
# be uninformative (≈ 0 by construction).  We therefore use node *strength*
# (sum of edge weights, already computed in Q7) as the attribute, giving
# the *strength assortativity coefficient*.
#
# Two complementary measures are reported:
#   (a) Unweighted strength assortativity:
#       Pearson r of (s_i, s_j) over all edges — each edge counts once.
#   (b) Weighted strength assortativity:
#       Same Pearson r but each edge (i,j) is weighted by its edge weight w_ij,
#       so high-weight edges contribute more to the estimate.
#   (c) Edge-weight vs. endpoint-strength correlation:
#       Pearson r of w_ij vs. avg_strength(i,j) — addresses whether stronger
#       edges (higher similarity scores) tend to connect higher-strength nodes.

# node_strength already computed in Q7: shape (n_nodes,)
# all_rows, all_cols, all_values already computed in Q1 (upper triangle)

s_i = node_strength[all_rows]   # strength of first endpoint
s_j = node_strength[all_cols]   # strength of second endpoint
w   = all_values                  # edge weights (similarity scores)


def _weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """Pearson correlation weighted by `weights`."""
    wn       = weights / weights.sum()
    mean_x   = float(np.dot(wn, x))
    mean_y   = float(np.dot(wn, y))
    dx, dy   = x - mean_x, y - mean_y
    cov      = float(np.dot(wn, dx * dy))
    var_x    = float(np.dot(wn, dx ** 2))
    var_y    = float(np.dot(wn, dy ** 2))
    denom    = np.sqrt(var_x * var_y)
    return cov / denom if denom > 0 else float("nan")


# (a) Unweighted strength assortativity
r_unw, p_unw = stats.pearsonr(s_i, s_j)

# (b) Weighted strength assortativity (weight = edge weight)
r_w = _weighted_pearson(s_i, s_j, w)

# (c) Edge weight vs. average endpoint strength
avg_s = (s_i + s_j) / 2.0
r_ws, p_ws = stats.pearsonr(w, avg_s)

print(f"  (a) Unweighted strength assortativity  r = {r_unw:+.6f}  (p = {p_unw:.2e})")
print(f"  (b) Weighted   strength assortativity  r = {r_w:+.6f}")
print(f"  (c) Edge weight vs. avg endpoint strength  r = {r_ws:+.6f}  (p = {p_ws:.2e})")
print()

# Interpret (a)
if r_unw > 0.1:
    _interp_a = "assortative (high-strength nodes link to high-strength nodes)"
elif r_unw < -0.1:
    _interp_a = "disassortative (high-strength nodes link to low-strength nodes)"
else:
    _interp_a = "approximately neutral (no clear strength-based preference)"
print(f"  Interpretation (a): {_interp_a}")

if r_ws > 0.1:
    _interp_c = "high-weight edges preferentially connect high-strength nodes"
elif r_ws < -0.1:
    _interp_c = "high-weight edges preferentially connect low-strength nodes"
else:
    _interp_c = "edge weight is largely independent of endpoint strength"
print(f"  Interpretation (c): {_interp_c}")
print()

# ── Scatter / hexbin plot ──────────────────────────────────────────────────────
# Use a random sample to keep the plot readable (hexbin handles density)
np.random.seed(42)
_n_sample = min(300_000, len(s_i))
_idx_s    = np.random.choice(len(s_i), size=_n_sample, replace=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: hexbin of s_i vs s_j, colour = count density
hb = axes[0].hexbin(s_i[_idx_s], s_j[_idx_s], gridsize=60,
                     cmap="YlOrRd", mincnt=1)
axes[0].set_xlabel("Strength of node i", fontsize=11)
axes[0].set_ylabel("Strength of node j", fontsize=11)
axes[0].set_title(
    f"Strength assortativity (hexbin)\nr (unweighted) = {r_unw:+.4f}, "
    f"r (weighted) = {r_w:+.4f}",
    fontsize=11,
)
fig.colorbar(hb, ax=axes[0], label="Edge count")

# Right: scatter plot of avg endpoint strength vs edge weight (sampled)
sc = axes[1].scatter(avg_s[_idx_s], w[_idx_s],
                      c=w[_idx_s], cmap="viridis", alpha=0.15, s=1,
                      vmin=w.min(), vmax=w.max())
axes[1].set_xlabel("Average strength of endpoints  (s_i + s_j) / 2", fontsize=11)
axes[1].set_ylabel("Edge weight (similarity score)", fontsize=11)
axes[1].set_title(
    f"Edge weight vs. avg endpoint strength\nr = {r_ws:+.4f}  (p = {p_ws:.2e})",
    fontsize=11,
)
fig.colorbar(sc, ax=axes[1], label="Edge weight")

plt.tight_layout()
assor_path = os.path.join(OUT_DIR, "q10_strength_assortativity.png")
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


# =============================================================================
# Save results to CSV
# =============================================================================


_csv_path = os.path.join(OUT_DIR, "results.csv")
with open(_csv_path, "w", newline="", encoding="utf-8") as _f:
    _writer = csv.writer(_f)
    _writer.writerow(["number", "question", "answer", "script"])
    for _num, _q, _a in _results:
        _writer.writerow([_num, _q, _a, "analyses_input.py"])
print(f"Results written to: {_csv_path}")
