"""
Draw paper-facing ablation figures for LRTox.

The script uses three data sources:
1. Overall ablation metrics confirmed for the paper table.
2. Imported ProToxin per-label F1 values for historical ablation radar panels.
3. Benchmark prediction CSV files for the Mixup-only delta panel.

It intentionally excludes threshold optimization because the current paper
protocol reports fixed threshold 0.5.
"""

from __future__ import annotations

import argparse
import csv
import os
from math import pi
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np


KW_LABELS = [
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

TRUE_C_LABELS = [f"C{i}" for i in range(1, 12)]
TIMES_NEW_ROMAN_PATH = Path(
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
)


def configure_paper_font() -> None:
    if not TIMES_NEW_ROMAN_PATH.exists():
        raise FileNotFoundError(
            f"Times New Roman font not found: {TIMES_NEW_ROMAN_PATH}"
        )
    fm.fontManager.addfont(str(TIMES_NEW_ROMAN_PATH))
    family = fm.FontProperties(fname=str(TIMES_NEW_ROMAN_PATH)).get_name()
    plt.rcParams.update({"font.family": family, "mathtext.fontset": "stix"})

DEFAULT_TRUE_CSV = Path("data/dataset/lrtox/test.csv")
DEFAULT_NOMIX_PRED_CSV = Path(
    "data/models/label_query_transformer/"
    "20260514_esm2_heavyLora_BCE0.8_SoftJ0.2_seed42/"
    "infer/benchmark_infer_res.csv"
)
DEFAULT_MIXUP_PRED_CSV = Path(
    "data/models/label_query_transformer/"
    "20260517_M3Warmup_esm2_heavyLora_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_seed42/"
    "infer/benchmark_infer_res.csv"
)

OVERALL_ABLATION = {
    "LRTox": {
        "Hamming": 0.979,
        "Jaccard": 0.888,
        "Subset": 0.811,
        "Macro-F1": 0.910,
        "Micro-F1": 0.922,
    },
    "w/o Mixup": {
        "Hamming": 0.977,
        "Jaccard": 0.879,
        "Subset": 0.795,
        "Macro-F1": 0.887,
        "Micro-F1": 0.917,
    },
    "w/o Soft-Jaccard": {
        "Hamming": 0.977,
        "Jaccard": 0.875,
        "Subset": 0.793,
        "Macro-F1": 0.909,
        "Micro-F1": 0.915,
    },
    "w/o LQA Decoder": {
        "Hamming": 0.971,
        "Jaccard": 0.856,
        "Subset": 0.757,
        "Macro-F1": 0.839,
        "Micro-F1": 0.897,
    },
    "w/o LoRA-SFT": {
        "Hamming": 0.978,
        "Jaccard": 0.887,
        "Subset": 0.809,
        "Macro-F1": 0.891,
        "Micro-F1": 0.920,
    },
    "Baseline CNN + one-hot": {
        "Hamming": 0.920,
        "Jaccard": 0.671,
        "Subset": 0.457,
        "Macro-F1": 0.533,
        "Micro-F1": 0.754,
    },
}

MODEL_ROOT = Path("data/models/label_query_transformer")
CNN_ROOT = Path("data/models/cnn_baseline")

PER_LABEL_PREDICTION_GROUPS = {
    "LRTox": [
        MODEL_ROOT / "20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed42/infer/benchmark_infer_res.csv",
        MODEL_ROOT / "20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed2026/infer/benchmark_infer_res.csv",
        MODEL_ROOT / "20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed3407/infer/benchmark_infer_res.csv",
    ],
    "w/o Mixup": [
        MODEL_ROOT / "20260514_esm2_heavyLora_BCE0.8_SoftJ0.2_seed42/infer/benchmark_infer_res.csv",
        MODEL_ROOT / "20260518_esm2_heavyLora_BCE0.8_SoftJ0.2_noMix_seed2026/infer/benchmark_infer_res.csv",
        MODEL_ROOT / "20260518_esm2_heavyLora_BCE0.8_SoftJ0.2_noMix_seed1337/infer/benchmark_infer_res.csv",
    ],
    "w/o Soft-Jaccard": [
        MODEL_ROOT / f"20260618_Ablation_woSoftJ_esm2_heavyLora_BCE1.0_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed{seed}/infer/benchmark_infer_res.csv"
        for seed in (42, 2026, 1337)
    ],
    "w/o LQA Decoder": [
        MODEL_ROOT / f"20260621_Ablation_woLQADecoder_MeanPoolLinear_esm2_heavyLora_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed{seed}/infer/benchmark_infer_res.csv"
        for seed in (42, 2026, 1337)
    ],
    "w/o LoRA-SFT": [
        MODEL_ROOT / f"20260622_Ablation_woLoRASFT_FrozenESM2_LQADecoder_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed{seed}/infer/benchmark_infer_res.csv"
        for seed in (42, 2026, 1337)
    ],
    "Baseline CNN + one-hot": [
        CNN_ROOT / f"20260623_BaselineCNN_onehot_BCE0.8_SoftJ0.2_noSampler_posWeight_ep50_seed{seed}/infer/benchmark_infer_res.csv"
        for seed in (42, 2026, 1337)
    ],
}

# Shared paper palette used by Figs. 2-4. LRTox is always deep blue.
COLORS = {
    "LRTox": "#4C78A8",
    "w/o Mixup": "#76A5D5",
    "w/o Soft-Jaccard": "#59A14F",
    "w/o LQA Decoder": "#B07AA1",
    "w/o LoRA-SFT": "#F28E2B",
    "Baseline CNN + one-hot": "#BAB0AC",
    "Subset": "#4C78A8",
    "Macro-F1": "#59A14F",
    "Micro-F1": "#F28E2B",
    "negative": "#E15759",
    "unchanged": "#B8871B",
}

# Preserve the earlier, slightly deeper palette in the radar panel. Its
# translucent fills need more tonal separation than the bar charts.
RADAR_COLORS = {
    "LRTox": "#F2B705",
    "w/o Mixup": "#5E81B5",
    "w/o Soft-Jaccard": "#72B043",
    "w/o LQA Decoder": "#B35C9E",
    "w/o LoRA-SFT": "#E07A35",
    "Baseline CNN + one-hot": "#9A9A9A",
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_true_columns(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        raise ValueError("Ground-truth CSV is empty.")
    columns = set(rows[0].keys())
    if all(label in columns for label in KW_LABELS):
        return KW_LABELS
    if all(label in columns for label in TRUE_C_LABELS):
        return TRUE_C_LABELS
    raise ValueError("Ground truth must contain either KW-* columns or C1-C11 columns.")


def align_prediction_rows(
    pred_rows: list[dict[str, str]],
    true_rows: list[dict[str, str]],
    true_cols: list[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if len(pred_rows) == len(true_rows) and all(
        pred.get("sequence") == true.get("sequence") for pred, true in zip(pred_rows, true_rows)
    ):
        return pred_rows, true_rows

    if pred_rows and true_rows and "sequence" in pred_rows[0] and "sequence" in true_rows[0]:
        true_by_sequence = {row["sequence"]: row for row in true_rows}
        aligned_pred = []
        aligned_true = []
        for pred in pred_rows:
            sequence = pred.get("sequence")
            if sequence in true_by_sequence:
                aligned_pred.append(pred)
                aligned_true.append(true_by_sequence[sequence])
        if not aligned_pred:
            raise ValueError("Prediction and ground-truth CSV files have no matching sequences.")
        return aligned_pred, aligned_true

    raise ValueError("Prediction and ground-truth CSV files cannot be aligned.")


def prediction_value(row: dict[str, str], label: str) -> int:
    pred_col = f"pred_{label}"
    prob_col = f"prob_{label}"
    if pred_col in row and row[pred_col] != "":
        return int(float(row[pred_col]))
    if prob_col in row and row[prob_col] != "":
        return int(float(row[prob_col]) >= 0.5)
    raise KeyError(f"Missing prediction column for {label}: expected {pred_col} or {prob_col}.")


def compute_per_label_f1(pred_csv: Path, true_csv: Path) -> np.ndarray:
    pred_rows = read_csv_rows(pred_csv)
    true_rows = read_csv_rows(true_csv)
    true_cols = resolve_true_columns(true_rows)
    pred_rows, true_rows = align_prediction_rows(pred_rows, true_rows, true_cols)

    scores = []
    for idx, label in enumerate(KW_LABELS):
        true_col = true_cols[idx]
        tp = fp = fn = 0
        for pred_row, true_row in zip(pred_rows, true_rows):
            y_true = int(float(true_row[true_col]))
            y_pred = prediction_value(pred_row, label)
            if y_pred == 1 and y_true == 1:
                tp += 1
            elif y_pred == 1 and y_true == 0:
                fp += 1
            elif y_pred == 0 and y_true == 1:
                fn += 1
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else (2 * tp) / denom)
    return np.array(scores, dtype=float)


def load_per_label_means(true_csv: Path) -> dict[str, np.ndarray]:
    means = {}
    for display_name, prediction_paths in PER_LABEL_PREDICTION_GROUPS.items():
        missing = [path for path in prediction_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing prediction files for {display_name}: {missing}")
        seed_scores = [compute_per_label_f1(path, true_csv) for path in prediction_paths]
        means[display_name] = np.mean(np.stack(seed_scores), axis=0)
    return means


def add_panel_caption(ax, text: str, y: float = -0.26) -> None:
    ax.text(
        0.5,
        y,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=13,
        fontweight="bold",
    )


def plot_overall(ax) -> None:
    configs = list(OVERALL_ABLATION.keys())
    config_labels = [
        "LRTox",
        "w/o\nMixup",
        "w/o\nSoft-Jaccard",
        "w/o LQA\nDecoder",
        "w/o\nLoRA-SFT",
        "CNN +\none-hot",
    ]
    metrics = ["Subset", "Macro-F1", "Micro-F1"]
    x = np.arange(len(configs))
    width = 0.22

    for idx, metric in enumerate(metrics):
        values = [OVERALL_ABLATION[name][metric] for name in configs]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=COLORS[metric],
            edgecolor="white",
            linewidth=0.7,
            label=metric,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                rotation=90,
                zorder=20,
                clip_on=False,
            )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.10)
    ax.set_xticks(x)
    ax.set_xticklabels(config_labels, fontsize=11)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(
        frameon=True,
        fontsize=11,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=3,
        borderaxespad=0.0,
    )


def plot_mixup_delta(ax, no_mixup_f1: np.ndarray, mixup_f1: np.ndarray) -> None:
    delta = mixup_f1 - no_mixup_f1
    x = np.arange(len(KW_LABELS))
    unchanged_mask = np.isclose(delta, 0.0, atol=1e-9)
    colors = np.where(delta >= 0, COLORS["LRTox"], COLORS["negative"])
    bars = ax.bar(x, delta, color=colors, edgecolor="white", linewidth=0.7, width=0.68)

    ax.axhline(0.0, color="#111827", linewidth=0.9)
    if np.any(unchanged_mask):
        ax.scatter(
            x[unchanged_mask],
            np.zeros(int(np.sum(unchanged_mask))),
            s=24,
            color=COLORS["unchanged"],
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
    ax.set_ylabel("ΔF1", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(KW_LABELS, rotation=58, ha="right", fontsize=8.2)
    for tick_label, value in zip(ax.get_xticklabels(), delta):
        if np.isclose(value, 0.0, atol=1e-9):
            tick_label.set_color(COLORS["unchanged"])
            tick_label.set_fontweight("bold")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:+.2f}")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    max_abs = max(0.08, float(np.max(np.abs(delta))) * 1.35)
    ax.set_ylim(-max_abs, max_abs)

    for bar, value in zip(bars, delta):
        if abs(value) < 0.015:
            continue
        va = "bottom" if value >= 0 else "top"
        offset = 0.006 if value >= 0 else -0.006
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.2f}",
            ha="center",
            va=va,
            fontsize=8.5,
        )

    ax.text(
        0.99,
        0.96,
        f"Mean ΔF1 = {float(np.mean(delta)):+.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
    )


def plot_radar(ax, per_label: dict[str, np.ndarray]) -> None:
    names = [
        "Baseline CNN + one-hot",
        "w/o LQA Decoder",
        "w/o Mixup",
        "w/o LoRA-SFT",
        "w/o Soft-Jaccard",
        "LRTox",
    ]
    angles = [idx / float(len(KW_LABELS)) * 2 * pi for idx in range(len(KW_LABELS))]
    angles += angles[:1]

    for idx, name in enumerate(names):
        values = per_label[name].tolist()
        values += values[:1]
        is_full = name == "LRTox"
        ax.plot(
            angles,
            values,
            "o-",
            linewidth=2.4 if is_full else 1.2,
            markersize=4.8 if is_full else 3.2,
            color=RADAR_COLORS[name],
            label=name,
            zorder=10 if is_full else idx + 1,
        )
        ax.fill(
            angles,
            values,
            color=RADAR_COLORS[name],
            alpha=0.28 if is_full else 0.04,
            zorder=10 if is_full else idx + 1,
        )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(KW_LABELS, fontsize=8.2)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    # Native polar tick labels can be painted beneath plotted artists. Draw
    # the labels manually after all series so they are guaranteed to remain
    # on the top visual layer.
    ax.set_yticklabels([])
    ax.set_rlabel_position(150)
    radial_angle = np.deg2rad(150)
    for radial_value in (0.2, 0.4, 0.6, 0.8, 1.0):
        display_radius = min(radial_value, 0.985)
        ax.text(
            radial_angle,
            display_radius,
            f"{radial_value:.1f}",
            ha="center",
            va="center",
            fontsize=7.8,
            zorder=1000,
            clip_on=False,
            bbox={
                "boxstyle": "square,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 1.0,
            },
        )
    ax.tick_params(axis="x", pad=7)
    ax.grid(True, linewidth=0.5, alpha=0.45)
    for gridline in [*ax.xaxis.get_gridlines(), *ax.yaxis.get_gridlines()]:
        gridline.set_zorder(0)


def plot_combined(
    true_csv: Path,
    no_mixup_pred_csv: Path,
    mixup_pred_csv: Path,
    output: Path,
    dpi: int,
) -> None:
    per_label = load_per_label_means(true_csv)
    no_mixup_f1 = compute_per_label_f1(no_mixup_pred_csv, true_csv)
    mixup_f1 = compute_per_label_f1(mixup_pred_csv, true_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_paper_font()

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 12,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    fig = plt.figure(figsize=(8.2, 7.6))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[0.78, 1.0],
        width_ratios=[1.05, 0.95],
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1], projection="polar")

    plot_overall(ax_a)
    plot_mixup_delta(ax_b, no_mixup_f1, mixup_f1)
    plot_radar(ax_c, per_label)

    fig.subplots_adjust(
        left=0.085,
        right=0.98,
        top=0.96,
        bottom=0.19,
        hspace=0.76,
        wspace=0.34,
    )

    add_panel_caption(ax_a, "(a) Overall ablation results", y=-0.27)

    # Use a shared figure-coordinate baseline so the lower panel captions are
    # exactly aligned even though panel (c) uses a polar projection.
    box_b = ax_b.get_position()
    box_c = ax_c.get_position()
    caption_y = min(box_b.y0, box_c.y0) - 0.125
    fig.text(
        (box_b.x0 + box_b.x1) / 2,
        caption_y,
        "(b) Per-label F1 difference (Mixup − no Mixup)",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.text(
        (box_c.x0 + box_c.x1) / 2,
        caption_y,
        "(c) Per-label ablation radar plot",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
    )

    handles, legend_labels = ax_c.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.005),
        fontsize=8.5,
        ncol=3,
        frameon=True,
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot paper-facing LRTox ablation figure.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("论文/img/图 3：消融实验与标签级性能分析.png"),
        help="Output figure path.",
    )
    parser.add_argument(
        "--true_csv",
        type=Path,
        default=DEFAULT_TRUE_CSV,
        help="Benchmark ground-truth CSV for the Mixup delta panel.",
    )
    parser.add_argument(
        "--no_mixup_pred_csv",
        type=Path,
        default=DEFAULT_NOMIX_PRED_CSV,
        help="Benchmark prediction CSV for the no-Mixup model in panel (b).",
    )
    parser.add_argument(
        "--mixup_pred_csv",
        type=Path,
        default=DEFAULT_MIXUP_PRED_CSV,
        help="Benchmark prediction CSV for the Mixup model in panel (b).",
    )
    parser.add_argument("--dpi", type=int, default=1000)
    args = parser.parse_args()

    plot_combined(
        args.true_csv,
        args.no_mixup_pred_csv,
        args.mixup_pred_csv,
        args.output,
        args.dpi,
    )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
