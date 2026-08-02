"""Export local benchmark inference results into a Markdown table.

The report uses the paper's primary evaluation protocol: fixed threshold 0.5
on ``prob_KW-*`` columns against ``sp_benchmark.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_local import (  # noqa: E402
    DEFAULT_TRUTH,
    TOXICITY_LABELS,
    align,
    apply_threshold,
    load_pred,
    load_truth,
    metrics,
)


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def compact_name(model_dir: Path) -> str:
    try:
        return str(model_dir.relative_to(REPO_ROOT))
    except ValueError:
        return str(model_dir)


def group_name(model_dir: Path) -> str:
    parts = model_dir.parts
    if "by_hh" in parts:
        return "by_hh historical"
    if "label_query_transformer" in parts:
        return "label_query_transformer"
    return "other"


def best_validation_metrics(training_json: Path) -> dict[str, float | int | None]:
    if not training_json.is_file():
        return {
            "epoch": None,
            "subset": None,
            "macro": None,
            "micro": None,
        }
    try:
        data = json.loads(training_json.read_text(encoding="utf-8"))
    except Exception:
        return {
            "epoch": None,
            "subset": None,
            "macro": None,
            "micro": None,
        }
    if not isinstance(data, list) or not data:
        return {
            "epoch": None,
            "subset": None,
            "macro": None,
            "micro": None,
        }
    best = None
    best_subset = float("-inf")
    for row in data:
        metrics_row = row.get("metrics", {}) if isinstance(row, dict) else {}
        subset = metrics_row.get("Subset Accuracy")
        if subset is not None and float(subset) > best_subset:
            best = row
            best_subset = float(subset)
    if best is None:
        return {
            "epoch": None,
            "subset": None,
            "macro": None,
            "micro": None,
        }
    metrics_row = best.get("metrics", {})
    return {
        "epoch": best.get("epoch"),
        "subset": float(metrics_row.get("Subset Accuracy")),
        "macro": float(metrics_row.get("Macro F1")),
        "micro": float(metrics_row.get("Micro F1")),
    }


def evaluate_model_dir(model_dir: Path, truth_path: Path) -> dict:
    pred_csv = model_dir / "infer" / "benchmark_infer_res.csv"
    seq_pred, probs, preds = load_pred(str(pred_csv))
    seq_truth, y_true = load_truth(str(truth_path))
    probs, _ = align(seq_pred, probs, preds, seq_truth)
    pred_05 = apply_threshold(probs, [0.5] * len(TOXICITY_LABELS))
    test_metrics = metrics(y_true, pred_05)
    val_metrics = best_validation_metrics(model_dir / "training_result.json")
    return {
        "group": group_name(model_dir),
        "experiment": model_dir.name,
        "path": compact_name(model_dir),
        "test": test_metrics,
        "val": val_metrics,
    }


def discover_model_dirs(root: Path) -> list[Path]:
    return sorted(
        path.parent.parent
        for path in root.glob("**/infer/benchmark_infer_res.csv")
    )


def make_markdown(rows: list[dict], truth_path: Path) -> str:
    lines: list[str] = []
    lines.append("# 本地实验结果汇总\n")
    lines.append("## 说明\n")
    lines.append(
        "- 本表自动扫描 `data/models/**/infer/benchmark_infer_res.csv` 生成，只包含本地已经下载推理结果的实验。\n"
    )
    lines.append(
        "- 测试集口径统一为 `sp_benchmark.csv`，使用 `prob_* >= 0.5` 的固定阈值计算。\n"
    )
    lines.append(
        "- `Best Val` 列来自各实验的 `training_result.json`，表示验证集 Subset Accuracy 最高的 epoch；若缺少训练日志则记为 `-`。\n"
    )
    lines.append(
        "- `by_hh historical` 为历史实验目录，可能与当前主实验设置不完全一致，适合参考，不建议和最终主模型做严格同口径结论。\n"
    )
    lines.append(f"- Ground truth: `{compact_name(truth_path)}`\n")
    lines.append("\n## 总体指标\n")
    lines.append(
        "| # | Group | Experiment | Test Hamming | Test Jaccard | Test Subset | Test Macro-F1 | Test Micro-F1 | Best Val Epoch | Best Val Subset | Best Val Macro-F1 |\n"
    )
    lines.append(
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for i, row in enumerate(rows, 1):
        test = row["test"]
        val = row["val"]
        lines.append(
            "| "
            f"{i} | {row['group']} | `{row['experiment']}` | "
            f"{fmt(test['Hamming'])} | {fmt(test['Jaccard'])} | {fmt(test['Subset'])} | "
            f"{fmt(test['Macro F1'])} | {fmt(test['Micro F1'])} | "
            f"{val['epoch'] if val['epoch'] is not None else '-'} | "
            f"{fmt(val['subset'])} | {fmt(val['macro'])} |\n"
        )

    lines.append("\n## 逐标签 F1（固定阈值 0.5）\n")
    header = "| # | Experiment | " + " | ".join(TOXICITY_LABELS) + " |\n"
    sep = "|---:|---|" + "|".join(["---:"] * len(TOXICITY_LABELS)) + "|\n"
    lines.append(header)
    lines.append(sep)
    for i, row in enumerate(rows, 1):
        per_label = row["test"]["per_label_f1"]
        values = " | ".join(fmt(float(v)) for v in per_label)
        lines.append(f"| {i} | `{row['experiment']}` | {values} |\n")

    lines.append("\n## 实验路径\n")
    lines.append("| # | Experiment | Path |\n")
    lines.append("|---:|---|---|\n")
    for i, row in enumerate(rows, 1):
        lines.append(f"| {i} | `{row['experiment']}` | `{row['path']}` |\n")
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export benchmark experiment metrics to Markdown.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data/models")
    parser.add_argument("--truth", type=Path, default=REPO_ROOT / DEFAULT_TRUTH)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "论文/实验结果汇总.md")
    args = parser.parse_args()

    truth_path = args.truth if args.truth.is_absolute() else REPO_ROOT / args.truth
    model_dirs = discover_model_dirs(args.root if args.root.is_absolute() else REPO_ROOT / args.root)
    rows = [evaluate_model_dir(model_dir, truth_path) for model_dir in model_dirs]
    rows.sort(key=lambda row: (row["group"], row["experiment"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(make_markdown(rows, truth_path), encoding="utf-8")
    print(f"Exported {len(rows)} experiments to {args.output}")


if __name__ == "__main__":
    main()
