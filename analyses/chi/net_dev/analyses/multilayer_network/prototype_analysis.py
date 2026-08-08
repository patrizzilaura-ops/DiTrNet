"""
prototype_analysis.py
======================
Looks at how "prototypes" (the most typical exemplars of a cluster) connect
across the four consecutive child-language exemplar networks
(n1 -> n2 -> n3 -> n4).

Prototype definition
    For each real cluster (Noise excluded) in each layer, the N_PROTOTYPES (5)
    exemplars with the highest "Avg_within_cluster_edge_weight" - a metric
    already computed in ../<layer>/HDBSCAN/<layer>_exemplars_by_cluster.csv -
    i.e. the exemplars that are, on average, most similar to the OTHER members
    of their own cluster. This is the standard prototype-theory notion of
    "most typical category member" (highest average within-category
    similarity).

Outputs (written into this folder)
    <a>_<b>_exemplar_comparison.csv   - EVERY exemplar pair between the two
        consecutive layers (full cross product, full unthresholded weights
        from the big corpus network), sorted by similarity (descending).
        Columns: Exemplar_<a>, Cluster_<a>, Exemplar_<b>, Cluster_<b>,
        Similarity.
    <a>_<b>_exemplar_comparison.xlsx  - the same table, with the exemplar-ID
        cell shown in BOLD whenever that exemplar is one of the 5 prototypes
        of its cluster (bold formatting isn't representable in a .csv, hence
        the extra .xlsx).
    prototype_vs_all_next_layer.csv   - per source layer/cluster: prototypes
        vs. non-prototypes, mean edge weight to ALL exemplars of the
        neighbouring layer (both directions of every adjacent pair, so every
        layer's connections to each of its neighbours are covered), plus a
        Mann-Whitney U test (each source exemplar contributes one independent
        data point - its own mean weight to the target layer - so a
        standard two-group test is appropriate here).
    prototype_vs_target_cluster.csv   - same comparison, further broken down
        by which specific cluster (or Noise) in the neighbouring layer the
        weight is measured to.
    prototype_to_prototype_connectivity.csv - for each adjacent layer pair:
        mean edge weight for Prototype-Prototype / Prototype-Non-prototype /
        Non-prototype-Prototype / Non-prototype-Non-prototype connections
        (Noise excluded on both sides), plus a permutation p-value for
        whether Prototype-Prototype edges are stronger than the rest. Because
        individual EDGES are not independent observations (every edge shares
        an endpoint with many others), this is tested with a label-
        permutation test (reshuffle which nodes count as "prototype" within
        each layer, keeping cluster sizes and prototype counts fixed, and
        recompute the group-mean difference many times) rather than a
        standard parametric/rank test on raw edges.

Suggested statistical tests (see the printed summary and the accompanying
message for the full rationale):
    - Prototype vs. non-prototype mean edge weight to the whole neighbouring
      layer, or to a specific target cluster (prototype_vs_all_next_layer.csv,
      prototype_vs_target_cluster.csv): Mann-Whitney U test (used here) or a
      Welch's t-test if normality is plausible - both treat each SOURCE
      EXEMPLAR as one independent unit, which is valid since every exemplar
      contributes exactly one observation (its own mean weight).
    - Prototype-to-prototype vs. other connectivity
      (prototype_to_prototype_connectivity.csv): a naive t-test/Mann-Whitney
      on individual edge weights would violate independence (edges sharing a
      node are correlated), so a permutation/QAP-style test is used instead
      (used here); alternatively, a mixed-effects model with random
      intercepts for both the source and target exemplar would also account
      for this dependency structure.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from openpyxl import Workbook
from openpyxl.styles import Font

from build_multilayer_network import LAYERS, LAYER_PAIRS, load_layer, load_big_network

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_PROTOTYPES = 5
N_PERMUTATIONS = 2000
RNG_SEED = 42


def label_cluster(raw: str) -> str:
    return "Noise" if raw == "Noise" else f"Cluster {raw}"


def get_prototype_ids(cluster_df: pd.DataFrame, n: int = N_PROTOTYPES) -> set:
    """IDs of the n exemplars with the highest Avg_within_cluster_edge_weight
    in each real cluster of this layer (Noise excluded)."""
    prototypes = set()
    real = cluster_df[cluster_df["Cluster"] != "Noise"].copy()
    real["Avg_within_cluster_edge_weight"] = real["Avg_within_cluster_edge_weight"].astype(float)
    for _, group in real.groupby("Cluster"):
        top = group.sort_values("Avg_within_cluster_edge_weight", ascending=False).head(n)
        prototypes.update(top.index.tolist())
    return prototypes


def build_comparison_table(layer_info: dict, big_matrix: np.ndarray, a: str, b: str) -> pd.DataFrame:
    """Full cross product of every exemplar in layer a with every exemplar in
    layer b, with their (unthresholded) similarity from the big corpus
    network, sorted by similarity descending."""
    ids_a, ids_b = layer_info[a]["ids"], layer_info[b]["ids"]
    idx_a = [int(i) - 1 for i in ids_a]
    idx_b = [int(i) - 1 for i in ids_b]
    block = big_matrix[np.ix_(idx_a, idx_b)]

    clusters_a = [label_cluster(layer_info[a]["clusters"][i]) for i in ids_a]
    clusters_b = [label_cluster(layer_info[b]["clusters"][i]) for i in ids_b]
    n_a, n_b = len(ids_a), len(ids_b)

    df = pd.DataFrame({
        f"Exemplar_{a}": np.repeat(ids_a, n_b),
        f"Cluster_{a}": np.repeat(clusters_a, n_b),
        f"Exemplar_{b}": np.tile(ids_b, n_a),
        f"Cluster_{b}": np.tile(clusters_b, n_a),
        "Similarity": np.round(block.flatten(), 6),
    })
    return df.sort_values("Similarity", ascending=False).reset_index(drop=True)


def save_comparison_files(df: pd.DataFrame, a: str, b: str, layer_info: dict) -> None:
    csv_path = os.path.join(OUT_DIR, f"{a}_{b}_exemplar_comparison.csv")
    df.to_csv(csv_path, sep=";", index=False)

    proto_a, proto_b = layer_info[a]["prototypes"], layer_info[b]["prototypes"]
    xlsx_path = os.path.join(OUT_DIR, f"{a}_{b}_exemplar_comparison.xlsx")
    wb = Workbook()
    ws = wb.active
    ws.title = f"{a}_{b}"
    ws.append(list(df.columns))
    for cell in ws[1]:
        cell.font = Font(bold=True)

    bold_font = Font(bold=True)
    col_a, col_b = 1, 3  # Exemplar_a, Exemplar_b column positions
    for row_i, row in enumerate(df.itertuples(index=False), start=2):
        ws.append(list(row))
        if row[0] in proto_a:
            ws.cell(row=row_i, column=col_a).font = bold_font
        if row[2] in proto_b:
            ws.cell(row=row_i, column=col_b).font = bold_font
    wb.save(xlsx_path)
    print(f"  -> {os.path.basename(csv_path)}, {os.path.basename(xlsx_path)}"
          f" (prototype exemplars in bold, {len(df)} rows)")


def prototype_vs_all_next_layer(layer_info: dict, big_matrix: np.ndarray) -> pd.DataFrame:
    """For every adjacent-layer direction (both ways), per source cluster:
    prototypes vs. non-prototypes mean edge weight to ALL exemplars of the
    neighbouring layer, with a Mann-Whitney U test."""
    rows = []
    directions = [(a, b) for a, b in LAYER_PAIRS] + [(b, a) for a, b in LAYER_PAIRS]
    for src, tgt in directions:
        ids_src = layer_info[src]["ids"]
        idx_src = [int(i) - 1 for i in ids_src]
        idx_tgt = [int(i) - 1 for i in layer_info[tgt]["ids"]]
        block = big_matrix[np.ix_(idx_src, idx_tgt)]
        row_means = block.mean(axis=1)

        clusters_src = [layer_info[src]["clusters"][i] for i in ids_src]
        proto_src = layer_info[src]["prototypes"]
        real_clusters = sorted({c for c in clusters_src if c != "Noise"}, key=int)

        for cid in real_clusters:
            member_idx = [i for i, c in enumerate(clusters_src) if c == cid]
            proto_mask = np.array([ids_src[i] in proto_src for i in member_idx])
            proto_vals = row_means[member_idx][proto_mask]
            nonproto_vals = row_means[member_idx][~proto_mask]

            p_value = np.nan
            if len(proto_vals) > 1 and len(nonproto_vals) > 1:
                _, p_value = mannwhitneyu(proto_vals, nonproto_vals, alternative="two-sided")

            rows.append({
                "Direction": f"{src}->{tgt}",
                "Source_Cluster": f"Cluster {cid}",
                "N_Prototypes": len(proto_vals),
                "Mean_Weight_Prototypes": round(float(proto_vals.mean()), 4) if len(proto_vals) else np.nan,
                "N_NonPrototypes": len(nonproto_vals),
                "Mean_Weight_NonPrototypes": round(float(nonproto_vals.mean()), 4) if len(nonproto_vals) else np.nan,
                "Mean_Diff_Proto_minus_NonProto": round(
                    float(proto_vals.mean() - nonproto_vals.mean()), 4
                ) if len(proto_vals) and len(nonproto_vals) else np.nan,
                "MannWhitneyU_p_value": round(float(p_value), 4) if not np.isnan(p_value) else np.nan,
            })
    return pd.DataFrame(rows)


def prototype_vs_target_cluster(layer_info: dict, big_matrix: np.ndarray) -> pd.DataFrame:
    """Same comparison as prototype_vs_all_next_layer, but broken down by
    which specific cluster (or Noise) in the neighbouring layer is targeted."""
    rows = []
    directions = [(a, b) for a, b in LAYER_PAIRS] + [(b, a) for a, b in LAYER_PAIRS]
    for src, tgt in directions:
        ids_src = layer_info[src]["ids"]
        ids_tgt = layer_info[tgt]["ids"]
        idx_src = [int(i) - 1 for i in ids_src]
        idx_tgt = [int(i) - 1 for i in ids_tgt]
        block = big_matrix[np.ix_(idx_src, idx_tgt)]

        clusters_src = [layer_info[src]["clusters"][i] for i in ids_src]
        clusters_tgt = [layer_info[tgt]["clusters"][i] for i in ids_tgt]
        proto_src = layer_info[src]["prototypes"]
        real_clusters_src = sorted({c for c in clusters_src if c != "Noise"}, key=int)
        target_groups = sorted({c for c in clusters_tgt if c != "Noise"}, key=int) + \
            (["Noise"] if "Noise" in clusters_tgt else [])

        for cid in real_clusters_src:
            member_idx = [i for i, c in enumerate(clusters_src) if c == cid]
            proto_mask = np.array([ids_src[i] in proto_src for i in member_idx])

            for tgroup in target_groups:
                col_idx = [j for j, c in enumerate(clusters_tgt) if c == tgroup]
                sub = block[np.ix_(member_idx, col_idx)]
                row_means = sub.mean(axis=1)
                proto_vals = row_means[proto_mask]
                nonproto_vals = row_means[~proto_mask]

                p_value = np.nan
                if len(proto_vals) > 1 and len(nonproto_vals) > 1:
                    _, p_value = mannwhitneyu(proto_vals, nonproto_vals, alternative="two-sided")

                rows.append({
                    "Direction": f"{src}->{tgt}",
                    "Source_Cluster": f"Cluster {cid}",
                    "Target_Cluster": label_cluster(tgroup),
                    "N_Prototypes": len(proto_vals),
                    "Mean_Weight_Prototypes": round(float(proto_vals.mean()), 4) if len(proto_vals) else np.nan,
                    "N_NonPrototypes": len(nonproto_vals),
                    "Mean_Weight_NonPrototypes": round(float(nonproto_vals.mean()), 4) if len(nonproto_vals) else np.nan,
                    "Mean_Diff_Proto_minus_NonProto": round(
                        float(proto_vals.mean() - nonproto_vals.mean()), 4
                    ) if len(proto_vals) and len(nonproto_vals) else np.nan,
                    "MannWhitneyU_p_value": round(float(p_value), 4) if not np.isnan(p_value) else np.nan,
                })
    return pd.DataFrame(rows)


def prototype_to_prototype_connectivity(layer_info: dict, big_matrix: np.ndarray) -> pd.DataFrame:
    """For each adjacent layer pair: mean edge weight for the four
    Prototype/Non-prototype x Prototype/Non-prototype combinations (Noise
    excluded on both sides), plus a label-permutation p-value testing whether
    Prototype-Prototype edges are stronger than the rest of the (clustered)
    connections."""
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for a, b in LAYER_PAIRS:
        ids_a = [i for i in layer_info[a]["ids"] if layer_info[a]["clusters"][i] != "Noise"]
        ids_b = [i for i in layer_info[b]["ids"] if layer_info[b]["clusters"][i] != "Noise"]
        idx_a = [int(i) - 1 for i in ids_a]
        idx_b = [int(i) - 1 for i in ids_b]
        block = big_matrix[np.ix_(idx_a, idx_b)]

        proto_a_mask = np.array([i in layer_info[a]["prototypes"] for i in ids_a])
        proto_b_mask = np.array([i in layer_info[b]["prototypes"] for i in ids_b])
        n_proto_a, n_proto_b = proto_a_mask.sum(), proto_b_mask.sum()

        def group_mean(row_mask, col_mask):
            sub = block[np.ix_(row_mask, col_mask)]
            return sub, sub.mean() if sub.size else np.nan

        pp, pp_mean = group_mean(proto_a_mask, proto_b_mask)
        pn, pn_mean = group_mean(proto_a_mask, ~proto_b_mask)
        np_, np_mean = group_mean(~proto_a_mask, proto_b_mask)
        nn, nn_mean = group_mean(~proto_a_mask, ~proto_b_mask)

        # Label-permutation test: reshuffle which nodes count as "prototype"
        # within each layer (same counts as observed), recompute the
        # Proto-Proto vs. rest-of-clustered-connections mean difference, and
        # see how extreme the real difference is relative to that null
        # distribution. This keeps the real edge-weight matrix (and thus the
        # network's correlation structure) intact - only the group labels
        # are randomised - which is the appropriate way to test a group
        # difference when individual edges aren't independent observations.
        total_sum, total_n = block.sum(), block.size
        pp_sum, pp_n = pp.sum(), pp.size
        observed_diff = (pp_sum / pp_n) - ((total_sum - pp_sum) / (total_n - pp_n))

        n_a, n_b = len(ids_a), len(ids_b)
        null_diffs = np.empty(N_PERMUTATIONS)
        for k in range(N_PERMUTATIONS):
            perm_rows = rng.choice(n_a, size=n_proto_a, replace=False)
            perm_cols = rng.choice(n_b, size=n_proto_b, replace=False)
            row_mask = np.zeros(n_a, dtype=bool)
            row_mask[perm_rows] = True
            col_mask = np.zeros(n_b, dtype=bool)
            col_mask[perm_cols] = True
            perm_pp_sum = block[np.ix_(row_mask, col_mask)].sum()
            perm_pp_n = row_mask.sum() * col_mask.sum()
            null_diffs[k] = (perm_pp_sum / perm_pp_n) - ((total_sum - perm_pp_sum) / (total_n - perm_pp_n))

        p_value = (np.sum(null_diffs >= observed_diff) + 1) / (N_PERMUTATIONS + 1)

        rows.append({
            "Layer_pair": f"{a}-{b}",
            "N_edges_Proto-Proto": int(pp.size), "Mean_Proto-Proto": round(float(pp_mean), 4),
            "N_edges_Proto-NonProto": int(pn.size), "Mean_Proto-NonProto": round(float(pn_mean), 4),
            "N_edges_NonProto-Proto": int(np_.size), "Mean_NonProto-Proto": round(float(np_mean), 4),
            "N_edges_NonProto-NonProto": int(nn.size), "Mean_NonProto-NonProto": round(float(nn_mean), 4),
            "Permutation_p_value_ProtoProto_vs_Rest": round(float(p_value), 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    print("Loading per-layer networks + HDBSCAN cluster assignments …")
    layer_info = {}
    for layer in LAYERS:
        _, meta, cluster_df = load_layer(layer)
        ids = meta["ID"].tolist()
        layer_info[layer] = {
            "ids": ids,
            "clusters": cluster_df["Cluster"].to_dict(),
            "prototypes": get_prototype_ids(cluster_df),
        }
        n_clusters = len({c for c in layer_info[layer]["clusters"].values() if c != "Noise"})
        print(f"  {layer}: {len(ids)} exemplars, {n_clusters} clusters, "
              f"{len(layer_info[layer]['prototypes'])} prototypes ({N_PROTOTYPES} per cluster)")

    print("Loading full-corpus network (generating_network/exemplar_network_chi.npy) …")
    big_matrix, _ = load_big_network()

    print("Building full exemplar-pair comparison tables (all exemplars, unthresholded) …")
    for a, b in LAYER_PAIRS:
        df = build_comparison_table(layer_info, big_matrix, a, b)
        save_comparison_files(df, a, b, layer_info)

    print("Comparing prototypes vs. non-prototypes: mean edge weight to the whole neighbouring layer …")
    df_all = prototype_vs_all_next_layer(layer_info, big_matrix)
    df_all.to_csv(os.path.join(OUT_DIR, "prototype_vs_all_next_layer.csv"), sep=";", index=False)
    print("  -> prototype_vs_all_next_layer.csv")

    print("Comparing prototypes vs. non-prototypes: mean edge weight per target cluster …")
    df_target = prototype_vs_target_cluster(layer_info, big_matrix)
    df_target.to_csv(os.path.join(OUT_DIR, "prototype_vs_target_cluster.csv"), sep=";", index=False)
    print("  -> prototype_vs_target_cluster.csv")

    print("Comparing Prototype-Prototype vs. other connectivity (with permutation test) …")
    df_pp = prototype_to_prototype_connectivity(layer_info, big_matrix)
    df_pp.to_csv(os.path.join(OUT_DIR, "prototype_to_prototype_connectivity.csv"), sep=";", index=False)
    print("  -> prototype_to_prototype_connectivity.csv")

    print("Done.")


if __name__ == "__main__":
    main()
