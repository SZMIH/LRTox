"""Draw the paper-facing LRTox label-relation figures from saved matrices."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


DEFAULT_INPUT_DIR = Path(
    "data/models/label_query_transformer/"
    "20260517_M3Warmup_esm2_heavyLora_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_seed42/"
    "synergy_analysis"
)
DEFAULT_MODEL_OUTPUT = Path("论文/img/图 5：模型内部标签关系热力图.png")
DEFAULT_PHI_OUTPUT = Path("论文/img/图 6：真实标签Phi相关系数热力图.png")
DEFAULT_NETWORK_OUTPUT = Path("论文/img/图 7：毒性标签协同拮抗网络.png")
DEFAULT_COMBINED_OUTPUT = Path("论文/img/图 5：毒性标签关系热力图与协同拮抗网络.png")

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

TOKENS = {
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "panel": "#FFFFFF",
}

def configure_fonts() -> None:
    path = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
    if not path.exists():
        raise FileNotFoundError(f"Times New Roman font not found: {path}")
    fm.fontManager.addfont(str(path))
    family = fm.FontProperties(fname=str(path)).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 17,
            "axes.titlesize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
        }
    )


def load_inputs(input_dir: Path) -> tuple[list[str], dict[str, np.ndarray], pd.DataFrame]:
    npz_path = input_dir / "synergy_matrices.npz"
    pair_path = input_dir / "pair_evidence_table.csv"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing matrix file: {npz_path}")
    if not pair_path.exists():
        raise FileNotFoundError(f"Missing pair evidence table: {pair_path}")

    matrices_raw = np.load(npz_path, allow_pickle=True)
    labels = [str(label) for label in matrices_raw["labels"].tolist()]
    matrices = {
        "attn_last_excess_sym": matrices_raw["attn_last_excess_sym"].astype(float),
        "model_delta_sym": matrices_raw["model_delta_sym"].astype(float),
        "phi": matrices_raw["phi"].astype(float),
    }
    pair_df = pd.read_csv(pair_path)
    return labels, matrices, pair_df


def symmetric_limits(matrix: np.ndarray, floor: float = 0.05) -> tuple[float, float]:
    max_abs = max(floor, float(np.nanmax(np.abs(matrix))))
    return -max_abs, max_abs


def draw_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    labels: list[str],
    cmap: str,
    center: float,
    vmin: float | None,
    vmax: float | None,
    cbar_shrink: float = 0.78,
    annotation_font_size: float = 14,
    tick_font_size: float = 16,
    colorbar_font_size: float = 15,
) -> None:
    def format_value(value: float) -> str:
        if not np.isfinite(value):
            return "NA"
        normalized = 0.0 if abs(float(value)) < 0.005 else float(value)
        return f"{normalized:.2f}"

    annotations = np.vectorize(format_value, otypes=[str])(matrix)
    sns.heatmap(
        matrix,
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        cmap=cmap,
        center=center,
        vmin=vmin,
        vmax=vmax,
        square=True,
        annot=annotations,
        fmt="",
        annot_kws={"fontsize": annotation_font_size},
        linewidths=0.25,
        linecolor="#F0F2F6",
        cbar=True,
        cbar_kws={"shrink": cbar_shrink, "pad": 0.03},
    )
    ax.tick_params(axis="x", labelrotation=45, labelsize=tick_font_size, length=0)
    ax.tick_params(axis="y", labelrotation=0, labelsize=tick_font_size, length=0)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(labelsize=colorbar_font_size)
    ax.set_xlabel("")
    ax.set_ylabel("")


def draw_network(
    ax: plt.Axes,
    pair_df: pd.DataFrame,
    labels: list[str],
    top_k: int,
    *,
    node_size: float = 1650,
    node_font_size: float = 14,
    legend_font_size: float = 13,
    edge_width_base: float = 0.8,
    edge_width_scale: float = 2.5,
    position_scale: float = 1.0,
    position_y_offset: float = 0.0,
) -> None:
    plot_df = pair_df.sort_values("consensus_score", key=np.abs, ascending=False).head(top_k)
    plot_df = plot_df[plot_df["consensus_relation"] != "neutral"].copy()

    graph = nx.Graph()
    graph.add_nodes_from(labels)
    for row in plot_df.itertuples(index=False):
        graph.add_edge(
            row.label_i,
            row.label_j,
            score=float(row.consensus_score),
            relation=str(row.consensus_relation),
        )

    pos = nx.circular_layout(graph, scale=1.12)
    # Spread the longest neighboring labels so they remain legible after Word scaling.
    pos["KW-0872"] += np.array([-0.15, 0.08])
    pos["KW-1213"] += np.array([0.15, 0.08])
    pos["KW-0260"] += np.array([-0.05, 0.02])
    pos["KW-0959"] += np.array([0.08, -0.06])
    if position_scale != 1.0:
        for coordinates in pos.values():
            coordinates *= position_scale
    if position_y_offset:
        for coordinates in pos.values():
            coordinates[1] += position_y_offset
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_size,
        node_color="#F7F8FA",
        edgecolors="#464C55",
        linewidths=0.8,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        ax=ax,
        font_size=node_font_size,
        font_family="Times New Roman",
        font_color=TOKENS["ink"],
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.58, "pad": 0.12},
    )

    max_score = max((abs(float(data["score"])) for _, _, data in graph.edges(data=True)), default=1.0)
    for u, v, data in graph.edges(data=True):
        score = float(data["score"])
        is_positive = score > 0
        color = "#D95F5F" if is_positive else "#3F8FCB"
        style = "solid" if is_positive else "dashed"
        width = edge_width_base + edge_width_scale * abs(score) / max_score
        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax,
            edgelist=[(u, v)],
            edge_color=color,
            width=width,
            style=style,
            alpha=0.88,
        )

    handles = [
        Line2D([0], [0], color="#D95F5F", lw=2.0, linestyle="solid", label="Synergy"),
        Line2D([0], [0], color="#3F8FCB", lw=2.0, linestyle="dashed", label="Antagonism"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        fontsize=legend_font_size,
    )
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(-1.52, 1.52)
    ax.set_ylim(-1.52, 1.52)


def add_panel_caption(ax: plt.Axes, text: str, y: float, font_size: float = 15) -> None:
    ax.text(
        0.5,
        y,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=font_size,
        fontweight="bold",
        color=TOKENS["ink"],
    )


def save_model_heatmaps(
    labels: list[str],
    matrices: dict[str, np.ndarray],
    output: Path,
    dpi: int,
) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.8, 6.5))
    for ax, key in (
        (ax_a, "attn_last_excess_sym"),
        (ax_b, "model_delta_sym"),
    ):
        draw_heatmap(
            ax,
            matrices[key],
            labels,
            cmap="RdBu_r",
            center=0.0,
            vmin=-0.60,
            vmax=0.60,
            cbar_shrink=0.82,
            annotation_font_size=9,
            tick_font_size=12,
            colorbar_font_size=11,
        )
    add_panel_caption(ax_a, "(a) Symmetric excess self-attention", y=-0.29, font_size=15)
    add_panel_caption(ax_b, "(b) Model symmetric coupling", y=-0.29, font_size=15)
    fig.subplots_adjust(left=0.055, right=0.97, top=0.97, bottom=0.25, wspace=0.28)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_phi_heatmap(
    labels: list[str],
    matrix: np.ndarray,
    output: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 7.1))
    draw_heatmap(
        ax,
        matrix,
        labels,
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.55,
        vmax=1.0,
        cbar_shrink=0.84,
        annotation_font_size=12,
        tick_font_size=14,
        colorbar_font_size=13,
    )
    fig.subplots_adjust(left=0.15, right=0.94, top=0.98, bottom=0.20)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_network(
    labels: list[str],
    pair_df: pd.DataFrame,
    output: Path,
    dpi: int,
    top_k: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    draw_network(ax, pair_df, labels, top_k=top_k)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.89, bottom=0.04)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_combined_figure(
    labels: list[str],
    matrices: dict[str, np.ndarray],
    pair_df: pd.DataFrame,
    output: Path,
    dpi: int,
    top_k: int,
) -> None:
    """Save the four-panel label-relation figure at journal full-page width."""
    fig, axes = plt.subplots(2, 2, figsize=(7.48, 7.05))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    for ax, key in (
        (ax_a, "attn_last_excess_sym"),
        (ax_b, "model_delta_sym"),
    ):
        draw_heatmap(
            ax,
            matrices[key],
            labels,
            cmap="RdBu_r",
            center=0.0,
            vmin=-0.60,
            vmax=0.60,
            cbar_shrink=0.79,
            annotation_font_size=7.6,
            tick_font_size=8.5,
            colorbar_font_size=8.5,
        )

    draw_heatmap(
        ax_c,
        matrices["phi"],
        labels,
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.55,
        vmax=1.0,
        cbar_shrink=0.79,
        annotation_font_size=7.6,
        tick_font_size=8.5,
        colorbar_font_size=8.5,
    )
    draw_network(
        ax_d,
        pair_df,
        labels,
        top_k=top_k,
        node_size=1150,
        node_font_size=8.6,
        legend_font_size=9.0,
        edge_width_base=0.8,
        edge_width_scale=2.3,
        position_scale=0.96,
        position_y_offset=-0.08,
    )
    ax_d.set_xlim(-1.46, 1.52)
    ax_d.set_ylim(-1.54, 1.36)

    caption_rel_y = -0.31
    add_panel_caption(ax_a, "(a) Symmetric excess self-attention", y=caption_rel_y, font_size=10.5)
    add_panel_caption(ax_b, "(b) Model symmetric coupling", y=caption_rel_y, font_size=10.5)
    add_panel_caption(ax_c, "(c) Phi correlation of true labels", y=caption_rel_y, font_size=10.5)

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.975,
        bottom=0.085,
        wspace=0.31,
        hspace=0.62,
    )
    # Panel (d) has no color bar, so expand it into the empty lower-left region
    # (toward panel c and the bottom margin) to enlarge the network drawing.
    d_box = ax_d.get_position()
    ax_d.set_position(
        [d_box.x0 - 0.100, d_box.y0 - 0.115, d_box.width + 0.100, d_box.height + 0.140]
    )
    # Align the (d) caption with the (c) caption at the same absolute height,
    # regardless of panel (d)'s enlarged box.
    c_pos = ax_c.get_position()
    d_pos = ax_d.get_position()
    caption_abs_y = c_pos.y0 + caption_rel_y * c_pos.height
    d_caption_rel_y = (caption_abs_y - d_pos.y0) / d_pos.height
    add_panel_caption(
        ax_d,
        "(d) Toxicity label synergy/antagonism network",
        y=d_caption_rel_y,
        font_size=10.5,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_figures(
    input_dir: Path,
    model_output: Path,
    phi_output: Path,
    network_output: Path,
    combined_output: Path,
    dpi: int,
    top_k: int,
) -> None:
    sns.set_theme(style="white")
    configure_fonts()
    labels, matrices, pair_df = load_inputs(input_dir)
    save_model_heatmaps(labels, matrices, model_output, dpi)
    save_phi_heatmap(labels, matrices["phi"], phi_output, dpi)
    save_network(labels, pair_df, network_output, dpi, top_k)
    save_combined_figure(labels, matrices, pair_df, combined_output, dpi, top_k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw paper-facing LRTox label-relation figures.")
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--model_output", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--phi_output", type=Path, default=DEFAULT_PHI_OUTPUT)
    parser.add_argument("--network_output", type=Path, default=DEFAULT_NETWORK_OUTPUT)
    parser.add_argument("--combined_output", type=Path, default=DEFAULT_COMBINED_OUTPUT)
    parser.add_argument("--dpi", type=int, default=1000)
    parser.add_argument("--top_k", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_figures(
        args.input_dir,
        args.model_output,
        args.phi_output,
        args.network_output,
        args.combined_output,
        args.dpi,
        args.top_k,
    )
    print(f"Saved: {args.model_output}")
    print(f"Saved: {args.phi_output}")
    print(f"Saved: {args.network_output}")
    print(f"Saved: {args.combined_output}")


if __name__ == "__main__":
    main()
