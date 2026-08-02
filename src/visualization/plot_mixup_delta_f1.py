"""
Plot per-label F1 changes introduced by Mixup variants.

The figure is computed from benchmark prediction CSV files and the benchmark
ground-truth CSV, rather than from manually typed metric values.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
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

C_LABELS = [f"C{i}" for i in range(1, 12)]


def resolve_true_columns(df: pd.DataFrame) -> list[str]:
    if all(label in df.columns for label in LABELS):
        return LABELS
    if all(label in df.columns for label in C_LABELS):
        return C_LABELS
    raise ValueError("Ground truth must contain either KW-* columns or C1-C11 columns.")


def align_by_sequence(pred_df: pd.DataFrame, true_df: pd.DataFrame, true_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        if len(merged) == 0:
            raise ValueError("Prediction and ground truth have no matching sequences.")
        return merged, merged

    if len(pred_df) != len(true_df):
        raise ValueError("Prediction and ground truth row counts differ and cannot be aligned by sequence.")
    return pred_df, true_df


def load_thresholds(path: Path | None) -> dict[str, float] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text())
    raw = payload.get("thresholds", payload)
    return {label: float(raw[label]) for label in LABELS}


def prediction_matrix(pred_df: pd.DataFrame, thresholds: dict[str, float] | None) -> np.ndarray:
    columns = []
    for label in LABELS:
        if thresholds is None:
            pred_col = f"pred_{label}"
            if pred_col not in pred_df.columns:
                prob_col = f"prob_{label}"
                if prob_col not in pred_df.columns:
                    raise KeyError(f"Missing prediction column for {label}: expected {pred_col} or {prob_col}.")
                columns.append((pred_df[prob_col].to_numpy(dtype=float) >= 0.5).astype(int))
            else:
                columns.append(pred_df[pred_col].to_numpy(dtype=int))
        else:
            prob_col = f"prob_{label}"
            if prob_col not in pred_df.columns:
                raise KeyError(f"Missing probability column for thresholded evaluation: {prob_col}.")
            columns.append((pred_df[prob_col].to_numpy(dtype=float) >= thresholds[label]).astype(int))
    return np.array(columns, dtype=int).T


def per_label_f1(pred_csv: Path, true_df: pd.DataFrame, true_cols: list[str], thresholds: dict[str, float] | None) -> np.ndarray:
    pred_df = pd.read_csv(pred_csv)
    aligned_pred, aligned_true = align_by_sequence(pred_df, true_df, true_cols)
    y_true = aligned_true[true_cols].to_numpy(dtype=int)
    y_pred = prediction_matrix(aligned_pred, thresholds=thresholds)
    return np.array(
        [f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0) for idx in range(len(LABELS))],
        dtype=float,
    )


def plot_delta(
    baseline_f1: np.ndarray,
    variant_f1: np.ndarray,
    variant_label: str,
    output: Path,
    dpi: int,
    panel_label: str,
    title: str,
) -> None:
    delta = variant_f1 - baseline_f1
    colors = np.where(delta >= 0, "#2F6DB3", "#C83E4D")
    x = np.arange(len(LABELS))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 8,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars = ax.bar(x, delta, color=colors, edgecolor="white", linewidth=0.8, width=0.68)
    ax.axhline(0.0, color="#111827", linewidth=1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=45, ha="right")
    ax.set_ylabel("ΔF1")
    ax.set_xlabel("Toxicity label keywords")
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    max_abs = max(0.05, float(np.max(np.abs(delta))) * 1.3)
    ax.set_ylim(-max_abs, max_abs)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:+.2f}")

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
            fontsize=6.8,
            color="#111827",
        )

    positive_patch = plt.Rectangle((0, 0), 1, 1, color="#2F6DB3")
    negative_patch = plt.Rectangle((0, 0), 1, 1, color="#C83E4D")
    ax.legend(
        [positive_patch, negative_patch],
        ["Improved", "Reduced"],
        frameon=True,
        loc="upper left",
        fontsize=7,
    )

    macro_delta = float(np.mean(delta))
    ax.text(
        0.99,
        0.96,
        f"Mean ΔF1 = {macro_delta:+.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
    )

    if panel_label:
        ax.text(
            -0.09,
            1.08,
            panel_label,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
            ha="left",
        )

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    if output.suffix.lower() != ".pdf":
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot per-label F1 delta introduced by a Mixup variant.")
    parser.add_argument("--baseline_pred_csv", type=Path, required=True, help="Prediction CSV for the no-mixup baseline.")
    parser.add_argument("--variant_pred_csv", type=Path, required=True, help="Prediction CSV for the mixup variant.")
    parser.add_argument("--true_csv", type=Path, required=True, help="Benchmark ground-truth CSV.")
    parser.add_argument("--baseline_threshold_json", type=Path, default=None, help="Optional thresholds for baseline.")
    parser.add_argument("--variant_threshold_json", type=Path, default=None, help="Optional thresholds for mixup variant.")
    parser.add_argument("--variant_label", default="Mixup", help="Legend label for the mixup variant.")
    parser.add_argument("--panel_label", default="", help="Panel label, e.g. '(b)'. Empty by default.")
    parser.add_argument("--title", default="", help="Optional figure title. Empty by default.")
    parser.add_argument("--output", type=Path, default=Path("result/figures/mixup_delta_f1_panel_b.png"))
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    true_df = pd.read_csv(args.true_csv)
    true_cols = resolve_true_columns(true_df)

    baseline_f1 = per_label_f1(
        pred_csv=args.baseline_pred_csv,
        true_df=true_df,
        true_cols=true_cols,
        thresholds=load_thresholds(args.baseline_threshold_json),
    )
    variant_f1 = per_label_f1(
        pred_csv=args.variant_pred_csv,
        true_df=true_df,
        true_cols=true_cols,
        thresholds=load_thresholds(args.variant_threshold_json),
    )

    plot_delta(
        baseline_f1=baseline_f1,
        variant_f1=variant_f1,
        variant_label=args.variant_label,
        output=args.output,
        dpi=args.dpi,
        panel_label=args.panel_label,
        title=args.title,
    )

    print(f"Saved: {args.output}")
    if args.output.suffix.lower() != ".pdf":
        print(f"Saved: {args.output.with_suffix('.pdf')}")
    print("Per-label F1 delta:")
    for label, base, variant in zip(LABELS, baseline_f1, variant_f1):
        print(f"  {label}: baseline={base:.5f}, variant={variant:.5f}, delta={variant - base:+.5f}")


if __name__ == "__main__":
    main()
