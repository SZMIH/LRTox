"""Local-only multi-label evaluation using nothing but the Python stdlib.

Designed for the LRTox workflow where the training/inference happens on a remote
server and only the ``benchmark_infer_res.csv`` files are downloaded for analysis.

Inputs
------
- ``benchmark_infer_res.csv`` from inference (must contain ``sequence``,
  ``pred_KW-*`` and ``prob_KW-*`` columns).
- ``sp_benchmark.csv`` ground truth (must contain ``sequence`` and either
  ``C1..C11`` or ``KW-*`` label columns, ordered to match TOXICITY_LABELS).

The script prints, for every model directory, the metrics under three threshold
modes (pred_*, fixed 0.5 on prob_*, and the thesis Table 4-4 per-label
thresholds) and a comparison row against the thesis target.

Run from project root:
    python3 eval_local.py
    python3 eval_local.py --dirs data/models/label_query_transformer/20260511_esm2_heavyLora_pureBCE
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

TOXICITY_LABELS = [
    "KW-0528", "KW-1199", "KW-1213", "KW-0872", "KW-0123",
    "KW-1217", "KW-1216", "KW-1061", "KW-0260", "KW-0959", "KW-1255",
]
C_LABELS = [f"C{i}" for i in range(1, 12)]

# Historical per-label thresholds retained for diagnostic comparisons.
THESIS_THRESHOLDS = {
    "KW-0528": 0.220, "KW-1199": 0.316, "KW-1213": 0.900, "KW-0872": 0.937,
    "KW-0123": 0.900, "KW-1217": 0.500, "KW-1216": 0.500, "KW-1061": 0.900,
    "KW-0260": 0.862, "KW-0959": 0.800, "KW-1255": 0.500,
}

# Historical thesis target metrics retained for quick delta calculation.
THESIS_TARGET = {"Subset": 0.805, "Macro F1": 0.895}

DEFAULT_TRUTH = "data/dataset/lrtox/test.csv"
DEFAULT_MODELS_ROOT = "data/models/label_query_transformer"


def load_pred(path: str):
    """Return (sequences, probs[N,L], preds[N,L])."""
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    seq = [row["sequence"] for row in rows]
    probs = [[float(row[f"prob_{label}"]) for label in TOXICITY_LABELS] for row in rows]
    preds = [[int(row[f"pred_{label}"]) for label in TOXICITY_LABELS] for row in rows]
    return seq, probs, preds


def load_truth(path: str):
    """Return (sequences, y_true[N,L]) using C1..C11 (or KW-*) columns."""
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty ground-truth file: {path}")
    if all(col in rows[0] for col in C_LABELS):
        cols = C_LABELS
    elif all(col in rows[0] for col in TOXICITY_LABELS):
        cols = TOXICITY_LABELS
    else:
        raise ValueError(
            "Ground truth file must contain either C1..C11 or KW-* columns. "
            f"Found columns: {list(rows[0].keys())}"
        )
    seq = [row["sequence"] for row in rows]
    y_true = [[int(row[c]) for c in cols] for row in rows]
    return seq, y_true


def align(seq_pred, probs, preds, seq_truth):
    """Reorder prediction rows to match ground-truth row order via sequence join."""
    if seq_pred == seq_truth:
        return probs, preds
    index = {s: i for i, s in enumerate(seq_pred)}
    missing = [s for s in seq_truth if s not in index]
    if missing:
        raise ValueError(
            f"{len(missing)} ground-truth sequences not found in prediction; "
            f"first missing: {missing[0][:40]}..."
        )
    order = [index[s] for s in seq_truth]
    return [probs[i] for i in order], [preds[i] for i in order]


def apply_threshold(probs, thresholds_list):
    return [
        [1 if p >= t else 0 for p, t in zip(row, thresholds_list)]
        for row in probs
    ]


def metrics(y_true, y_pred):
    n = len(y_true)
    if n == 0:
        raise ValueError("Empty evaluation set")
    label_count = len(y_true[0])

    subset = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n
    hamm = sum(
        int(yt[i] == yp[i])
        for yt, yp in zip(y_true, y_pred)
        for i in range(label_count)
    ) / (n * label_count)

    jaccards = []
    for yt, yp in zip(y_true, y_pred):
        inter = sum(1 for i in range(label_count) if yt[i] == 1 and yp[i] == 1)
        uni = sum(1 for i in range(label_count) if yt[i] == 1 or yp[i] == 1)
        jaccards.append(inter / uni if uni > 0 else 1.0)
    jaccard = sum(jaccards) / n

    per_label_f1 = []
    tp_tot = fp_tot = fn_tot = 0
    for j in range(label_count):
        tp = fp = fn = 0
        for i in range(n):
            yt_ij = y_true[i][j]
            yp_ij = y_pred[i][j]
            if yt_ij == 1 and yp_ij == 1:
                tp += 1
            elif yt_ij == 0 and yp_ij == 1:
                fp += 1
            elif yt_ij == 1 and yp_ij == 0:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_label_f1.append(f1)
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn

    macro = sum(per_label_f1) / label_count
    prec_mi = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) else 0.0
    rec_mi = tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) else 0.0
    micro = 2 * prec_mi * rec_mi / (prec_mi + rec_mi) if (prec_mi + rec_mi) else 0.0

    return {
        "Subset": subset,
        "Hamming": hamm,
        "Jaccard": jaccard,
        "Macro F1": macro,
        "Micro F1": micro,
        "per_label_f1": per_label_f1,
    }


def evaluate_dir(model_dir: Path, truth_path: Path):
    pred_csv = model_dir / "infer" / "benchmark_infer_res.csv"
    if not pred_csv.is_file():
        return None
    seq_pred, probs, preds = load_pred(str(pred_csv))
    seq_truth, y_true = load_truth(str(truth_path))
    probs, preds = align(seq_pred, probs, preds, seq_truth)

    thr_thesis = [THESIS_THRESHOLDS[label] for label in TOXICITY_LABELS]

    return {
        "pred_*": metrics(y_true, preds),
        "0.5": metrics(y_true, apply_threshold(probs, [0.5] * len(TOXICITY_LABELS))),
        "thesis": metrics(y_true, apply_threshold(probs, thr_thesis)),
    }


def fmt_row(name: str, thr: str, m: dict) -> str:
    per = m["per_label_f1"]
    return (
        f"{name:46s} {thr:7s} {m['Subset']:7.4f} {m['Macro F1']:8.4f} "
        f"{m['Micro F1']:8.4f} {m['Jaccard']:8.4f} {m['Hamming']:8.4f}  "
        f"L7={per[8]:.3f} L10={per[9]:.3f}"
    )


def discover_experiment_dirs(root: Path):
    if not root.is_dir():
        return []
    found = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "infer" / "benchmark_infer_res.csv").is_file():
            found.append(child)
    return found


def main():
    parser = argparse.ArgumentParser(
        description="Local stdlib-only multi-label evaluation for LRTox runs."
    )
    parser.add_argument(
        "--dirs", nargs="*", default=None,
        help="Specific experiment dirs to evaluate. Defaults to all under "
             "data/models/label_query_transformer/ that have an infer/ result.",
    )
    parser.add_argument(
        "--truth", default=DEFAULT_TRUTH,
        help="Ground-truth CSV path (default: %(default)s).",
    )
    parser.add_argument(
        "--only-thesis", action="store_true",
        help="Print only the thesis-threshold metrics (cleaner output for diff reviews).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    truth_path = (repo_root / args.truth).resolve() if not os.path.isabs(args.truth) else Path(args.truth)
    if not truth_path.is_file():
        print(f"Error: ground-truth file not found: {truth_path}", file=sys.stderr)
        sys.exit(1)

    if args.dirs:
        target_dirs = []
        for d in args.dirs:
            p = Path(d)
            if not p.is_absolute():
                p = (repo_root / d).resolve()
            target_dirs.append(p)
    else:
        target_dirs = discover_experiment_dirs(repo_root / DEFAULT_MODELS_ROOT)

    if not target_dirs:
        print("No experiment directories with inference results found.")
        sys.exit(0)

    print(
        f"{'experiment':46s} {'thr':7s} {'Subset':>7s} {'MacroF1':>8s} "
        f"{'MicroF1':>8s} {'Jaccard':>8s} {'Hamming':>8s}  per-label"
    )
    print("-" * 130)

    summary_rows = []
    for d in target_dirs:
        name = d.name
        result = evaluate_dir(d, truth_path)
        if result is None:
            print(f"{name:46s} (no inference CSV, skipped)")
            continue
        if args.only_thesis:
            print(fmt_row(name, "thesis", result["thesis"]))
        else:
            print(fmt_row(name, "pred_*", result["pred_*"]))
            print(fmt_row(name, "0.5",    result["0.5"]))
            print(fmt_row(name, "thesis", result["thesis"]))
            print()
        summary_rows.append((name, result["thesis"]))

    if not summary_rows:
        return

    print()
    print("=" * 130)
    print("Delta vs thesis target (Subset 0.805 / Macro F1 0.895) using thesis thresholds:")
    print(f"  {'experiment':46s} {'Subset':>9s} {'dSubset':>9s} {'MacroF1':>9s} {'dMacroF1':>9s}")
    for name, m in summary_rows:
        d_sub = m["Subset"] - THESIS_TARGET["Subset"]
        d_mac = m["Macro F1"] - THESIS_TARGET["Macro F1"]
        sub_sign = "+" if d_sub >= 0 else "-"
        mac_sign = "+" if d_mac >= 0 else "-"
        print(
            f"  {name:46s} {m['Subset']:9.4f} {sub_sign}{abs(d_sub):.4f}  "
            f"{m['Macro F1']:9.4f} {mac_sign}{abs(d_mac):.4f}"
        )


if __name__ == "__main__":
    main()
