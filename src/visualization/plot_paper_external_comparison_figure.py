"""
Draw the paper-facing reference comparison figure for external toxin predictors.

The figure computes per-label F1 from local prediction files using the
benchmark labels and fixed 0.5 LRTox outputs. Task compatibility is described
in the manuscript table, so this script only draws the performance figure.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import seaborn as sns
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
TRUE_COLS = [f"C{i}" for i in range(1, 12)]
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
MODEL_ROOT = Path("data/models/label_query_transformer")
DEFAULT_LRTOX_CSVS = [
    MODEL_ROOT / f"20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed{seed}/infer/benchmark_infer_res.csv"
    for seed in (42, 2026, 3407)
]
DEFAULT_MULTITOXPRED_CSV = Path("result/external_baselines/MultiToxPred/sp_benchmark_result_multihot.csv")
DEFAULT_NNTOX_CSV = Path("result/external_baselines/NNTox/NNTox_benchmark.csv")
DEFAULT_OUTPUT = Path("论文/img/图 4：参考性外部模型逐标签性能对比.png")
DEFAULT_VALUES_CSV = Path("result/picture/external_reference_comparison_f1_values.csv")

MODEL_COLORS = {
    "LRTox": "#4C78A8",
    "MultiToxPred 1.0": "#59A14F",
    "NNTox": "#B07AA1",
}

TOKENS = {
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
    "panel": "#FFFFFF",
}


def load_truth(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if all(label in df.columns for label in LABELS):
        return df[LABELS].astype(int)
    if all(col in df.columns for col in TRUE_COLS):
        return pd.DataFrame(df[TRUE_COLS].to_numpy(dtype=int), columns=LABELS)
    raise KeyError(f"Cannot find benchmark label columns in {path}")


def align_by_sequence(pred_df: pd.DataFrame, true_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if (
        "sequence" in pred_df.columns
        and len(pred_df) == len(true_df)
        and pred_df["sequence"].reset_index(drop=True).equals(true_df.get("sequence", pd.Series(dtype=str)).reset_index(drop=True))
    ):
        return pred_df.reset_index(drop=True), true_df.reset_index(drop=True)
    if "sequence" in pred_df.columns and "sequence" in true_df.columns:
        merged = pred_df.merge(true_df[["sequence"] + TRUE_COLS], on="sequence", how="inner", sort=False)
        if merged.empty:
            raise ValueError("Prediction and benchmark CSV files have no matching sequences.")
        pred_cols = [col for col in pred_df.columns if col != "sequence"]
        return merged[["sequence"] + pred_cols], merged[["sequence"] + TRUE_COLS]
    if len(pred_df) != len(true_df):
        raise ValueError("Prediction and benchmark CSV files differ in row count and cannot be aligned.")
    return pred_df.reset_index(drop=True), true_df.reset_index(drop=True)


def load_lrtox_predictions(path: Path, true_csv: Path) -> pd.DataFrame:
    pred_df = pd.read_csv(path)
    true_raw = pd.read_csv(true_csv)
    pred_df, _ = align_by_sequence(pred_df, true_raw)
    data = {}
    for label in LABELS:
        pred_col = f"pred_{label}"
        prob_col = f"prob_{label}"
        if pred_col in pred_df.columns:
            data[label] = pred_df[pred_col].astype(int).to_numpy()
        elif prob_col in pred_df.columns:
            data[label] = (pred_df[prob_col].astype(float).to_numpy() >= 0.5).astype(int)
        else:
            raise KeyError(f"Missing LRTox prediction column for {label}")
    return pd.DataFrame(data)


def load_multihot_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [label for label in LABELS if label not in df.columns]
    if missing:
        raise KeyError(f"{path} is missing mapped label columns: {missing}")
    return df[LABELS].astype(int)


def per_label_f1(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> list[float]:
    return [
        float(f1_score(y_true[label], y_pred[label], zero_division=0))
        for label in LABELS
    ]


def build_f1_table(true_csv: Path, lrtox_csvs: list[Path], multitoxpred_csv: Path, nntox_csv: Path) -> pd.DataFrame:
    y_true = load_truth(true_csv)
    lrtox_seed_scores = [
        per_label_f1(y_true, load_lrtox_predictions(path, true_csv))
        for path in lrtox_csvs
    ]
    values = {
        "LRTox": np.mean(np.asarray(lrtox_seed_scores, dtype=float), axis=0),
        "MultiToxPred 1.0": per_label_f1(y_true, load_multihot_predictions(multitoxpred_csv)),
        "NNTox": per_label_f1(y_true, load_multihot_predictions(nntox_csv)),
    }
    table = pd.DataFrame({"Label": LABELS, **values})
    return table


def draw_f1_panel(ax: plt.Axes, table: pd.DataFrame) -> None:
    x = np.arange(len(table))
    model_names = list(MODEL_COLORS)
    width = 0.24
    offsets = (np.arange(len(model_names)) - (len(model_names) - 1) / 2) * width

    for offset, model in zip(offsets, model_names):
        values = table[model].to_numpy(dtype=float)
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=model,
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.014,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=13,
                rotation=90,
                color=TOKENS["ink"],
                zorder=20,
                clip_on=False,
            )

    ax.set_ylabel("F1 score", fontsize=17)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(x)
    ax.set_xticklabels(table["Label"], rotation=42, ha="right", fontsize=16)
    ax.tick_params(axis="y", labelsize=16)
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, fontsize=16)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def plot_figure(table: pd.DataFrame, output: Path, dpi: int) -> None:
    configure_paper_font()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "xtick.color": TOKENS["ink"],
            "ytick.color": TOKENS["ink"],
        }
    )
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    draw_f1_panel(ax, table)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw paper-facing external reference comparison figure.")
    parser.add_argument("--true_csv", type=Path, default=DEFAULT_TRUE_CSV)
    parser.add_argument("--lrtox_csvs", type=Path, nargs="+", default=DEFAULT_LRTOX_CSVS)
    parser.add_argument("--multitoxpred_csv", type=Path, default=DEFAULT_MULTITOXPRED_CSV)
    parser.add_argument("--nntox_csv", type=Path, default=DEFAULT_NNTOX_CSV)
    parser.add_argument("--values_csv", type=Path, default=DEFAULT_VALUES_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = build_f1_table(args.true_csv, args.lrtox_csvs, args.multitoxpred_csv, args.nntox_csv)
    args.values_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.values_csv, index=False)
    plot_figure(table, args.output, args.dpi)
    print(f"Saved values: {args.values_csv}")
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main()
