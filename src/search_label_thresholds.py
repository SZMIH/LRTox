import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, fbeta_score, hamming_loss, jaccard_score


TOXICITY_LABELS = [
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


def _subset_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.all(y_true == y_pred, axis=1)))


def _multilabel_metrics(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    round_bits: int = 5,
) -> Dict[str, float]:
    hamming_loss_score = hamming_loss(true_labels, pred_labels)
    jaccard_score_score = jaccard_score(true_labels, pred_labels, average="samples", zero_division=0)
    f1_scores = []
    for i in range(true_labels.shape[1]):
        f1_scores.append(f1_score(true_labels[:, i], pred_labels[:, i], zero_division=0))

    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    micro_f1 = f1_score(true_labels, pred_labels, average="micro", zero_division=0)

    per_label_f1 = {
        TOXICITY_LABELS[i]: round(f1_scores[i], round_bits)
        for i in range(len(TOXICITY_LABELS))
    }

    return {
        "Hamming Accuracy": round(1 - hamming_loss_score, round_bits),
        "Jaccard Score": round(jaccard_score_score, round_bits),
        "Subset Accuracy": round(_subset_accuracy(true_labels, pred_labels), round_bits),
        "Macro F1": round(macro_f1, round_bits),
        "Micro F1": round(micro_f1, round_bits),
        **per_label_f1,
    }


def _align_frames(
    pred_df: pd.DataFrame,
    true_df: pd.DataFrame,
    sequence_column: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if sequence_column in pred_df.columns and sequence_column in true_df.columns:
        if len(pred_df) == len(true_df) and pred_df[sequence_column].equals(true_df[sequence_column]):
            print(f"Sequence alignment check: PASS (column='{sequence_column}')")
            return pred_df, true_df

        print(
            f"Warning: '{sequence_column}' present but not row-aligned. "
            f"Attempting inner-merge alignment."
        )
        true_subset_cols = [sequence_column] + [c for c in TOXICITY_LABELS if c in true_df.columns]
        true_subset = true_df[true_subset_cols]
        merged = pd.merge(
            pred_df,
            true_subset,
            on=sequence_column,
            how="inner",
            suffixes=("_predsrc", "_truesrc"),
            sort=False,
        )
        if len(merged) == 0:
            raise ValueError("No matching rows after merge on sequence column.")

        # Use merged for both prediction and truth column extraction.
        print(f"Aligned rows after merge: {len(merged)}")
        return merged, merged

    if len(pred_df) != len(true_df):
        raise ValueError(
            f"Row count mismatch ({len(pred_df)} vs {len(true_df)}) and no shared "
            f"'{sequence_column}' column for alignment."
        )

    print(
        f"Warning: no shared '{sequence_column}' column. "
        "Assuming prediction and ground truth are already row-aligned."
    )
    return pred_df, true_df


def _resolve_pred_prob_col(df: pd.DataFrame, label: str) -> str:
    candidates = [
        f"prob_{label}",
        f"{label}_predsrc",
        label,
    ]
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"Cannot find probability column for label '{label}'. "
        f"Expected one of: {candidates}"
    )


def _resolve_true_col(df: pd.DataFrame, label: str) -> str:
    candidates = [
        label,
        f"Y_{label}",
        f"{label}_truesrc",
        f"Y_{label}_truesrc",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"Cannot find ground-truth column for label '{label}'. "
        f"Expected one of: {candidates}"
    )


def _validate_binary(arr: np.ndarray, name: str) -> None:
    uniq = np.unique(arr)
    if not np.isin(uniq, [0, 1]).all():
        raise ValueError(f"{name} must be binary 0/1, got unique values: {uniq.tolist()}")


def _build_threshold_grid(t_min: float, t_max: float, t_step: float) -> np.ndarray:
    if not (0.0 <= t_min < t_max <= 1.0):
        raise ValueError("Threshold range must satisfy 0 <= min < max <= 1")
    if t_step <= 0:
        raise ValueError("threshold_step must be > 0")
    grid = np.arange(t_min, t_max + (t_step / 2), t_step, dtype=float)
    grid = np.clip(grid, 0.0, 1.0)
    return np.unique(np.round(grid, 10))


def _score_binary_label(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    beta: float,
) -> float:
    if metric == "f1":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric == "fbeta":
        return float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
    if metric == "jaccard":
        return float(jaccard_score(y_true, y_pred, zero_division=0))
    raise ValueError(f"Unsupported metric: {metric}")


def _search_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: List[str],
    metric: str,
    beta: float,
    grid: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    best_thresholds: Dict[str, float] = {}
    per_label_stats: Dict[str, Dict[str, float]] = {}

    for idx, label in enumerate(labels):
        y_t = y_true[:, idx]
        p_t = y_prob[:, idx]

        best_score = -1.0
        best_t = 0.5
        baseline_pred = (p_t >= 0.5).astype(int)
        baseline_score = _score_binary_label(y_t, baseline_pred, metric=metric, beta=beta)

        for t in grid:
            y_p = (p_t >= t).astype(int)
            score = _score_binary_label(y_t, y_p, metric=metric, beta=beta)
            if score > best_score + 1e-12:
                best_score = score
                best_t = float(t)
            elif abs(score - best_score) <= 1e-12:
                # Tie-breaker: prefer threshold closer to 0.5 for stability.
                if abs(float(t) - 0.5) < abs(best_t - 0.5):
                    best_t = float(t)

        best_thresholds[label] = best_t
        best_pred = (p_t >= best_t).astype(int)
        per_label_stats[label] = {
            "best_threshold": round(best_t, 6),
            "best_score": round(best_score, 6),
            "baseline_score_at_0.5": round(baseline_score, 6),
            "true_positive_rate": round(float(y_t.mean()), 6),
            "pred_positive_rate_at_best_threshold": round(float(best_pred.mean()), 6),
        }

    return best_thresholds, per_label_stats


def _compute_f1_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """
    Returns:
        f1_curves: [num_labels, num_thresholds]
    """
    num_labels = y_true.shape[1]
    f1_curves = np.zeros((num_labels, len(grid)), dtype=float)

    for idx in range(num_labels):
        y_t = y_true[:, idx]
        p_t = y_prob[:, idx]
        for g_idx, t in enumerate(grid):
            y_p = (p_t >= t).astype(int)
            f1_curves[idx, g_idx] = f1_score(y_t, y_p, zero_division=0)

    return f1_curves


def _plot_f1_curves(
    grid: np.ndarray,
    f1_curves: np.ndarray,
    labels: List[str],
    best_thresholds: Dict[str, float],
    save_path: str,
    mode: str = "subplots",
    dpi: int = 300,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install it in your runtime environment."
        ) from exc

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    if mode == "single":
        fig, ax = plt.subplots(figsize=(12, 7))
        for idx, label in enumerate(labels):
            ax.plot(grid, f1_curves[idx], linewidth=1.4, label=label)
            best_t = float(best_thresholds[label])
            best_idx = int(np.argmin(np.abs(grid - best_t)))
            best_f1 = float(f1_curves[idx, best_idx])
            ax.scatter([best_t], [best_f1], s=12)

        ax.set_title("Per-label F1 vs Threshold")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("F1")
        ax.set_xlim(float(grid[0]), float(grid[-1]))
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)
        ax.legend(ncol=2, fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return

    # Default: subplots (recommended for readability with 11 labels)
    n = len(labels)
    ncols = 4
    nrows = math.ceil((n + 1) / ncols)  # +1 for summary table cell
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), sharex=False, sharey=False)
    axes = np.array(axes).reshape(-1)

    tick_vals = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    for idx, label in enumerate(labels):
        ax = axes[idx]
        ax.plot(grid, f1_curves[idx], color="#1f77b4", linewidth=1.8)
        best_t = float(best_thresholds[label])
        best_idx = int(np.argmin(np.abs(grid - best_t)))
        best_f1 = float(f1_curves[idx, best_idx])
        ax.scatter([best_t], [best_f1], color="#d62728", s=24, zorder=5)
        ax.set_title(label, fontsize=10)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks(tick_vals)
        ax.set_yticks(tick_vals)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)

    # Fill the last cell with a summary table of best thresholds
    ax_table = axes[n]
    ax_table.axis("off")
    table_data = [[label, f"{best_thresholds[label]:.3f}"] for label in labels]
    table = ax_table.table(
        cellText=table_data,
        colLabels=["Label", "Threshold"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.15)
    # Style header row
    for col_idx in range(2):
        cell = table[0, col_idx]
        cell.set_facecolor("#4472C4")
        cell.set_text_props(color="white", fontweight="bold")
    # Alternate row shading for readability
    for row_idx in range(1, len(table_data) + 1):
        for col_idx in range(2):
            cell = table[row_idx, col_idx]
            if row_idx % 2 == 0:
                cell.set_facecolor("#D9E2F3")
            else:
                cell.set_facecolor("#FFFFFF")
    # ax_table.set_title("Best Thresholds", fontsize=10)

    # Remove any truly extra cells beyond the table cell
    for idx in range(n + 1, len(axes)):
        fig.delaxes(axes[idx])

    fig.supxlabel("Threshold")
    fig.supylabel("F1")
    fig.suptitle("Per-label F1 vs Threshold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Search per-label optimal thresholds on validation predictions."
    )
    parser.add_argument("--pred_csv", type=str, required=True, help="Prediction CSV with probability columns.")
    parser.add_argument("--true_csv", type=str, required=True, help="Ground-truth CSV with label columns.")
    parser.add_argument("--output_json", type=str, required=True, help="Path to save threshold JSON.")
    parser.add_argument(
        "--detail_csv",
        type=str,
        default=None,
        help="Optional path to save per-label threshold search summary CSV.",
    )
    parser.add_argument("--sequence_column", type=str, default="sequence", help="Column used for row alignment.")
    parser.add_argument(
        "--metric",
        type=str,
        default="f1",
        choices=["f1", "fbeta", "jaccard"],
        help="Label-wise optimization metric.",
    )
    parser.add_argument("--beta", type=float, default=1.0, help="Beta for F-beta metric.")
    parser.add_argument("--threshold_min", type=float, default=0.0, help="Grid search minimum threshold.")
    parser.add_argument("--threshold_max", type=float, default=1.0, help="Grid search maximum threshold.")
    parser.add_argument("--threshold_step", type=float, default=0.001, help="Grid search step.")
    parser.add_argument(
        "--plot_path",
        type=str,
        default=None,
        help="Optional image path to save F1-vs-threshold curves.",
    )
    parser.add_argument(
        "--plot_mode",
        type=str,
        default="subplots",
        choices=["subplots", "single"],
        help="Curve plot layout.",
    )
    parser.add_argument("--plot_dpi", type=int, default=300, help="DPI for curve image.")
    parser.add_argument(
        "--round_bits",
        type=int,
        default=5,
        help="Rounding digits for global metrics in output JSON.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.pred_csv):
        raise FileNotFoundError(f"Prediction file not found: {args.pred_csv}")
    if not os.path.exists(args.true_csv):
        raise FileNotFoundError(f"Ground truth file not found: {args.true_csv}")
    if args.metric == "fbeta" and args.beta <= 0:
        raise ValueError("beta must be > 0 when metric is fbeta")

    pred_df = pd.read_csv(args.pred_csv)
    true_df = pd.read_csv(args.true_csv)
    print(f"Loaded prediction rows: {len(pred_df)}")
    print(f"Loaded ground-truth rows: {len(true_df)}")

    pred_df_aligned, true_df_aligned = _align_frames(pred_df, true_df, args.sequence_column)

    y_probs = []
    y_true = []

    for label in TOXICITY_LABELS:
        prob_col = _resolve_pred_prob_col(pred_df_aligned, label)
        true_col = _resolve_true_col(true_df_aligned, label)

        probs = pred_df_aligned[prob_col].to_numpy(dtype=float)
        truth = true_df_aligned[true_col].to_numpy()

        y_probs.append(probs)
        y_true.append(truth)

    y_probs_arr = np.array(y_probs, dtype=float).T
    y_true_arr = np.array(y_true).T.astype(int)

    _validate_binary(y_true_arr, "Ground truth labels")
    if np.isnan(y_probs_arr).any():
        raise ValueError("Prediction probabilities contain NaN values.")
    if (y_probs_arr < 0).any() or (y_probs_arr > 1).any():
        raise ValueError("Prediction probabilities must be in [0, 1].")

    grid = _build_threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)
    print(f"Threshold grid size: {len(grid)}")
    print(
        f"Searching per-label thresholds using metric='{args.metric}'"
        + (f" (beta={args.beta})" if args.metric == "fbeta" else "")
    )

    best_thresholds, per_label_stats = _search_thresholds(
        y_true=y_true_arr,
        y_prob=y_probs_arr,
        labels=TOXICITY_LABELS,
        metric=args.metric,
        beta=args.beta,
        grid=grid,
    )

    thresholds_arr = np.array([best_thresholds[label] for label in TOXICITY_LABELS], dtype=float)
    y_pred_baseline = (y_probs_arr >= 0.5).astype(int)
    y_pred_optimized = (y_probs_arr >= thresholds_arr).astype(int)

    baseline_metrics = _multilabel_metrics(y_true_arr, y_pred_baseline, round_bits=args.round_bits)
    optimized_metrics = _multilabel_metrics(y_true_arr, y_pred_optimized, round_bits=args.round_bits)

    if args.plot_path:
        f1_curves = _compute_f1_curves(y_true=y_true_arr, y_prob=y_probs_arr, grid=grid)
        _plot_f1_curves(
            grid=grid,
            f1_curves=f1_curves,
            labels=TOXICITY_LABELS,
            best_thresholds=best_thresholds,
            save_path=args.plot_path,
            mode=args.plot_mode,
            dpi=args.plot_dpi,
        )

    output_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "search_config": {
            "pred_csv": args.pred_csv,
            "true_csv": args.true_csv,
            "sequence_column": args.sequence_column,
            "metric": args.metric,
            "beta": args.beta,
            "threshold_min": args.threshold_min,
            "threshold_max": args.threshold_max,
            "threshold_step": args.threshold_step,
            "grid_size": int(len(grid)),
            "plot_path": args.plot_path,
            "plot_mode": args.plot_mode if args.plot_path else None,
            "plot_dpi": args.plot_dpi if args.plot_path else None,
        },
        "labels": TOXICITY_LABELS,
        "thresholds": {label: round(float(best_thresholds[label]), 6) for label in TOXICITY_LABELS},
        "per_label_stats": per_label_stats,
        "global_metrics": {
            "baseline_threshold_0.5": baseline_metrics,
            "optimized_thresholds": optimized_metrics,
        },
    }

    os.makedirs(os.path.dirname(args.output_json) if os.path.dirname(args.output_json) else ".", exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(output_payload, f, indent=2)

    if args.detail_csv:
        detail_rows = []
        for label in TOXICITY_LABELS:
            row = {"label": label}
            row.update(per_label_stats[label])
            detail_rows.append(row)
        detail_df = pd.DataFrame(detail_rows)
        os.makedirs(os.path.dirname(args.detail_csv) if os.path.dirname(args.detail_csv) else ".", exist_ok=True)
        detail_df.to_csv(args.detail_csv, index=False)
        print(f"Saved detail CSV: {args.detail_csv}")

    if args.plot_path:
        print(f"Saved threshold curve plot: {args.plot_path}")
    print(f"Saved thresholds JSON: {args.output_json}")
    print("Global metrics at threshold=0.5:")
    print(json.dumps(baseline_metrics, indent=2))
    print("Global metrics after threshold optimization:")
    print(json.dumps(optimized_metrics, indent=2))


if __name__ == "__main__":
    main()
