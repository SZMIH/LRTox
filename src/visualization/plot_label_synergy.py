"""
LRTox Label Query Synergy v2 - Visualization Only

只读取已保存的数据文件进行可视化，不触发模型推理。

Input directory should contain:
  - pair_evidence_table.csv
  - label_prevalence.csv
  - synergy_matrices.npz (optional but recommended)
"""

import argparse
import json
import os
from typing import List
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


LABEL_IDS = [
    "KW-0528",
    "KW-1199",
    "KW-1213",
    "KW-0872",
    "KW-0123",
    "KW-1217",
    "KW-1216",
    "KW-1061",
    "KW-0260",
    "KW-0959",
    "KW-1255",
]

EXPORT_DPI = 600


def matrix_from_pairs(pair_df: pd.DataFrame, value_col: str, diagonal_value: float = np.nan) -> np.ndarray:
    n = len(LABEL_IDS)
    mat = np.full((n, n), np.nan, dtype=float)
    for i in range(n):
        mat[i, i] = diagonal_value
    for row in pair_df.itertuples(index=False):
        i = int(getattr(row, "i_idx"))
        j = int(getattr(row, "j_idx"))
        val = float(getattr(row, value_col))
        mat[i, j] = val
        mat[j, i] = val
    return mat


def plot_heatmap(
    matrix: np.ndarray,
    labels: List[str],
    title: str,
    save_path: str,
    cmap: str = "coolwarm",
    center: float = None,
    fmt: str = ".2f",
    annotate: bool = True,
) -> None:
    plt.figure(figsize=(12.8, 10.4))
    ax = sns.heatmap(
        matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap=cmap,
        center=center,
        square=True,
        annot=annotate,
        fmt=fmt,
        annot_kws={"fontsize": 10},
        cbar_kws={"shrink": 0.8},
    )
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    if ax.collections and ax.collections[0].colorbar:
        ax.collections[0].colorbar.ax.tick_params(labelsize=11)
    plt.title(title, fontsize=15)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=EXPORT_DPI)
    plt.close()


def plot_prevalence(prevalence_df: pd.DataFrame, save_path: str) -> None:
    plt.figure(figsize=(12.8, 5.4))
    order = prevalence_df.sort_values("prevalence", ascending=False)
    sns.barplot(data=order, x="label_id", y="prevalence", color="#4C72B0")
    plt.title("Label Prevalence in Validation Set", fontsize=15)
    plt.xlabel("Label", fontsize=13)
    plt.ylabel("Prevalence", fontsize=13)
    plt.xticks(rotation=45, ha="right", fontsize=11)
    plt.yticks(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=EXPORT_DPI)
    plt.close()


def plot_network(pair_df: pd.DataFrame, save_path: str, top_k: int = 20) -> None:
    plot_df = pair_df.sort_values("consensus_score", key=np.abs, ascending=False).head(top_k)
    if "consensus_relation" in plot_df.columns:
        plot_df = plot_df[plot_df["consensus_relation"] != "neutral"]

    plt.figure(figsize=(12.8, 12.8))
    graph = nx.Graph()
    graph.add_nodes_from(LABEL_IDS)
    for row in plot_df.itertuples(index=False):
        graph.add_edge(row.label_i, row.label_j, score=float(row.consensus_score))

    pos = nx.circular_layout(graph)
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_size=3000,
        node_color="#F2F2F2",
        edgecolors="#444444",
        linewidths=1.0,
    )
    nx.draw_networkx_labels(graph, pos, font_size=13)

    edges = list(graph.edges(data=True))
    if edges:
        for u, v, data in edges:
            score = float(data["score"])
            color = "#C0392B" if score > 0 else "#1F77B4"
            width = 1.0 + 3.0 * min(abs(score), 2.5) / 2.5
            style = "solid" if score > 0 else "dashed"
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=[(u, v)],
                edge_color=color,
                width=width,
                style=style,
                alpha=0.75,
            )
        title = "Consensus Toxicity Synergy Network (Circular Layout, Top |score| edges)"
    else:
        title = "Consensus Toxicity Synergy Network (Circular Layout, no non-neutral edges)"

    legend_handles = [
        Line2D([0], [0], color="#C0392B", lw=2.5, linestyle="solid", label="Positive consensus (synergy)"),
        Line2D([0], [0], color="#1F77B4", lw=2.5, linestyle="dashed", label="Negative consensus (antagonism)"),
        Line2D([0], [0], color="#444444", lw=2.0, linestyle="solid", label="Edge width proportional to |consensus score|"),
    ]
    plt.title(title, pad=14, fontsize=15)
    plt.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
        fontsize=11,
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=EXPORT_DPI)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize LRTox label-relation analysis results")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory produced by label_query_analyze_v2.py",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for figures (default: <input_dir>/figs)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Top |consensus_score| edges to draw in synergy network",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir if args.output_dir else os.path.join(input_dir, "figs")
    os.makedirs(output_dir, exist_ok=True)

    pair_csv = os.path.join(input_dir, "pair_evidence_table.csv")
    prevalence_csv = os.path.join(input_dir, "label_prevalence.csv")
    npz_path = os.path.join(input_dir, "synergy_matrices.npz")
    run_cfg = os.path.join(input_dir, "run_config.json")

    if not os.path.exists(pair_csv):
        raise FileNotFoundError(f"Missing file: {pair_csv}")
    if not os.path.exists(prevalence_csv):
        raise FileNotFoundError(f"Missing file: {prevalence_csv}")

    pair_df = pd.read_csv(pair_csv)
    prevalence_df = pd.read_csv(prevalence_csv)

    if os.path.exists(npz_path):
        z = np.load(npz_path, allow_pickle=False)
        lift = z["lift"]
        phi = z["phi"]
        model_delta_directed = z["model_delta_directed"]
        model_delta_sym = z["model_delta_sym"]
        attn_last_directed = z["attn_last_directed"]
        attn_last_excess_sym = z["attn_last_excess_sym"]
        consensus_score = z["consensus_score"]
    else:
        lift = matrix_from_pairs(pair_df, "lift", diagonal_value=1.0)
        phi = matrix_from_pairs(pair_df, "phi", diagonal_value=1.0)
        model_delta_directed = matrix_from_pairs(pair_df, "model_delta_i_to_j", diagonal_value=np.nan)
        model_delta_sym = matrix_from_pairs(pair_df, "model_delta_sym", diagonal_value=0.0)
        attn_last_directed = matrix_from_pairs(pair_df, "attn_last_i_to_j", diagonal_value=np.nan)
        attn_last_excess_sym = matrix_from_pairs(pair_df, "attn_last_excess_sym", diagonal_value=0.0)
        consensus_score = matrix_from_pairs(pair_df, "consensus_score", diagonal_value=0.0)

    plot_prevalence(prevalence_df, os.path.join(output_dir, "label_prevalence.png"))
    plot_heatmap(
        lift,
        LABEL_IDS,
        "Observed Co-occurrence Lift (True Labels)",
        os.path.join(output_dir, "heatmap_lift.png"),
        cmap="YlOrRd",
        center=1.0,
        annotate=True,
    )
    plot_heatmap(
        phi,
        LABEL_IDS,
        "Phi Correlation (True Labels)",
        os.path.join(output_dir, "heatmap_phi.png"),
        cmap="RdBu_r",
        center=0.0,
        annotate=True,
    )
    plot_heatmap(
        model_delta_directed,
        LABEL_IDS,
        "Model Conditional Gain: E[p(j)|y_i=1]-E[p(j)|y_i=0]",
        os.path.join(output_dir, "heatmap_model_delta_directed.png"),
        cmap="RdBu_r",
        center=0.0,
        annotate=True,
    )
    plot_heatmap(
        model_delta_sym,
        LABEL_IDS,
        "Model Symmetric Coupling (Conditional Gain)",
        os.path.join(output_dir, "heatmap_model_delta_sym.png"),
        cmap="RdBu_r",
        center=0.0,
        annotate=True,
    )
    plot_heatmap(
        attn_last_directed,
        LABEL_IDS,
        "Decoder Last-Layer Label Self-Attention (Directed)",
        os.path.join(output_dir, "heatmap_attention_last_directed.png"),
        cmap="YlGnBu",
        center=None,
        annotate=True,
    )
    plot_heatmap(
        attn_last_excess_sym,
        LABEL_IDS,
        "Symmetric Excess Self-Attention (Last Layer)",
        os.path.join(output_dir, "heatmap_attention_last_excess_sym.png"),
        cmap="RdBu_r",
        center=0.0,
        annotate=True,
    )
    plot_heatmap(
        consensus_score,
        LABEL_IDS,
        "Consensus Synergy Score",
        os.path.join(output_dir, "heatmap_consensus_score.png"),
        cmap="RdBu_r",
        center=0.0,
        annotate=True,
    )
    plot_network(pair_df, os.path.join(output_dir, "synergy_network.png"), top_k=args.top_k)

    if os.path.exists(run_cfg):
        with open(run_cfg, "r") as f:
            cfg = json.load(f)
        print(f"[INFO] Visualization done. Source run samples: {cfg.get('num_samples')} | labels: {cfg.get('num_labels')}")
    else:
        print("[INFO] Visualization done.")
    print(f"[INFO] Output dir: {output_dir}")


if __name__ == "__main__":
    main()
