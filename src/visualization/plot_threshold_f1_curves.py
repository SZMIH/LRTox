import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


LABELS = [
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


def align_frames(pred_df: pd.DataFrame, true_df: pd.DataFrame, true_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if (
        "sequence" in pred_df.columns
        and "sequence" in true_df.columns
        and len(pred_df) == len(true_df)
        and pred_df["sequence"].equals(true_df["sequence"])
    ):
        return pred_df, true_df

    if "sequence" in pred_df.columns and "sequence" in true_df.columns:
        merged = pd.merge(
            pred_df,
            true_df[["sequence"] + true_cols],
            on="sequence",
            how="inner",
            sort=False,
        )
        return merged, merged

    if len(pred_df) != len(true_df):
        raise ValueError("Prediction and ground-truth rows are not aligned and cannot be merged by sequence.")

    return pred_df, true_df


def resolve_true_columns(true_df: pd.DataFrame) -> list[str]:
    c_labels = [f"C{i}" for i in range(1, 12)]
    if all(col in true_df.columns for col in LABELS):
        return LABELS
    if all(col in true_df.columns for col in c_labels):
        return c_labels
    raise ValueError("Ground truth must contain either KW-* columns or C1-C11 columns.")


def load_thresholds(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text())
    raw = payload.get("thresholds", payload)
    return {label: float(raw[label]) for label in LABELS}


def compute_curves(
    pred_df: pd.DataFrame,
    true_df: pd.DataFrame,
    true_cols: list[str],
    thresholds: dict[str, float],
    step: float,
) -> tuple[np.ndarray, list[np.ndarray], list[tuple[float, float]], list[int]]:
    grid = np.round(np.arange(0.0, 1.0 + step / 2, step), 6)
    curves = []
    best_points = []
    positive_counts = []

    for idx, label in enumerate(LABELS):
        prob = pred_df[f"prob_{label}"].to_numpy(dtype=float)
        truth = true_df[true_cols[idx]].to_numpy(dtype=int)
        positive_counts.append(int(truth.sum()))
        f1_values = np.array(
            [f1_score(truth, (prob >= threshold).astype(int), zero_division=0) for threshold in grid],
            dtype=float,
        )
        curves.append(f1_values)

        best_threshold = thresholds[label]
        best_idx = int(np.argmin(np.abs(grid - best_threshold)))
        best_points.append((best_threshold, float(f1_values[best_idx])))

    return grid, curves, best_points, positive_counts


def plot_curves(
    grid: np.ndarray,
    curves: list[np.ndarray],
    best_points: list[tuple[float, float]],
    positive_counts: list[int],
    out_png: Path,
    out_pdf: Path | None,
    y_max: float,
) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    fig, axes = plt.subplots(3, 4, figsize=(15.8, 10.8), sharex=False, sharey=False)
    axes = np.array(axes).reshape(-1)

    line_color = "#2F6DB3"
    marker_color = "#C83E4D"
    base_color = "#6B7280"
    grid_color = "#D1D5DB"

    for idx, label in enumerate(LABELS):
        ax = axes[idx]
        ax.plot(grid, curves[idx], color=line_color, linewidth=2.0)
        ax.axvline(0.5, color=base_color, linestyle="--", linewidth=1.0, alpha=0.65)

        best_threshold, best_f1 = best_points[idx]
        ax.scatter(
            [best_threshold],
            [best_f1],
            s=38,
            color=marker_color,
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
        )
        ax.annotate(
            f"t={best_threshold:.3f}\nF1={best_f1:.3f}",
            xy=(best_threshold, best_f1),
            xytext=(6, 10),
            textcoords="offset points",
            fontsize=7.4,
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E5E7EB", alpha=0.9),
        )

        ax.set_title(f"{label}  n+={positive_counts[idx]}", fontsize=10.5, pad=7)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, y_max)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, y_max, 5))
        ax.tick_params(axis="both", which="major", labelbottom=True, labelleft=True, length=3.5, width=0.8)
        ax.grid(color=grid_color, linestyle="-", linewidth=0.55, alpha=0.65)

    table_axis = axes[len(LABELS)]
    table_axis.axis("off")
    table_data = [
        [label, f"{best_points[idx][0]:.3f}", f"{best_points[idx][1]:.3f}", str(positive_counts[idx])]
        for idx, label in enumerate(LABELS)
    ]
    table = table_axis.table(
        cellText=table_data,
        colLabels=["Label", "Best t", "Best F1", "n+"],
        loc="center",
        cellLoc="center",
        colWidths=[0.36, 0.22, 0.22, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.0)
    table.scale(1.0, 1.25)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#E5E7EB")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#263B63")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F3F6FB")
        else:
            cell.set_facecolor("white")

    for extra_idx in range(len(LABELS) + 1, len(axes)):
        fig.delaxes(axes[extra_idx])

    fig.suptitle("Per-label F1 Curves for Threshold Selection", fontsize=16, fontweight="bold", y=0.982)
    fig.supxlabel("Decision threshold", fontsize=11, y=0.035)
    fig.supylabel("Validation F1 score", fontsize=11, x=0.032)
    fig.text(
        0.5,
        0.948,
        "Red marker: validation-selected threshold; dashed line: fixed threshold 0.5; n+ indicates validation positives.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    fig.tight_layout(rect=[0.045, 0.055, 0.995, 0.925])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=350, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot per-label threshold-F1 curves from validation predictions.")
    parser.add_argument("--pred_csv", type=Path, required=True)
    parser.add_argument("--true_csv", type=Path, required=True)
    parser.add_argument("--threshold_json", type=Path, required=True)
    parser.add_argument("--out_png", type=Path, required=True)
    parser.add_argument("--out_pdf", type=Path, default=None)
    parser.add_argument("--step", type=float, default=0.001)
    parser.add_argument("--y_max", type=float, default=1.2)
    args = parser.parse_args()

    pred_df = pd.read_csv(args.pred_csv)
    true_df = pd.read_csv(args.true_csv)
    true_cols = resolve_true_columns(true_df)
    pred_df, true_df = align_frames(pred_df, true_df, true_cols)
    thresholds = load_thresholds(args.threshold_json)
    grid, curves, best_points, positive_counts = compute_curves(
        pred_df=pred_df,
        true_df=true_df,
        true_cols=true_cols,
        thresholds=thresholds,
        step=args.step,
    )
    plot_curves(
        grid=grid,
        curves=curves,
        best_points=best_points,
        positive_counts=positive_counts,
        out_png=args.out_png,
        out_pdf=args.out_pdf,
        y_max=args.y_max,
    )


if __name__ == "__main__":
    main()
