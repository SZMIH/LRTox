"""Generate the paper-facing Pareto chart of toxicity-label combinations."""
import argparse
import os
from collections import Counter
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker

KW_LABELS = [
    "KW-0528", "KW-1199", "KW-1213", "KW-0872", "KW-0123",
    "KW-1217", "KW-1216", "KW-1061", "KW-0260", "KW-0959", "KW-1255",
]

# Shared paper palette used by Figs. 2-4.
COLORS = {"bar": "#4C78A8", "cumsum_line": "#F28E2B"}

BASE_FONT_SIZE = 16
ANNOTATION_FONT_SIZE = 13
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


def load_full_dataset(train_csv: str, val_csv: str, test_csv: str) -> pd.DataFrame:
    train = pd.read_csv(train_csv)
    val = pd.read_csv(val_csv)
    test = pd.read_csv(test_csv)
    return pd.concat([train, val, test], ignore_index=True)


def get_label_cols(df: pd.DataFrame) -> list:
    return sorted([c for c in df.columns if c.startswith("C") and c[1:].isdigit()],
                  key=lambda x: int(x[1:]))


def plot_combination_distribution(df: pd.DataFrame, save_path: str) -> None:
    label_cols = get_label_cols(df)
    total = len(df)
    configure_paper_font()

    plt.rcParams.update(
        {
            "font.size": BASE_FONT_SIZE,
            "axes.labelsize": BASE_FONT_SIZE,
            "xtick.labelsize": BASE_FONT_SIZE,
            "ytick.labelsize": BASE_FONT_SIZE,
            "legend.fontsize": BASE_FONT_SIZE,
            "axes.spines.top": False,
        }
    )

    fig, ax = plt.subplots(figsize=(9.6, 5.2))

    top_k = 8

    def row_to_label_set(row):
        names = [KW_LABELS[i] for i, c in enumerate(label_cols) if row[c] == 1]
        return " + ".join(names) if names else "No label"

    combo_names = df[label_cols].apply(row_to_label_set, axis=1)
    combo_counter = Counter(combo_names)
    top_combos = combo_counter.most_common(top_k)
    other_count = sum(c for _, c in combo_counter.most_common()[top_k:])

    combo_labels = [name for name, _ in top_combos]
    combo_values = [cnt for _, cnt in top_combos]
    if other_count > 0:
        combo_labels.append("Other\n({} types)".format(len(combo_counter) - top_k))
        combo_values.append(other_count)

    cum_pct = np.cumsum(combo_values) / total * 100

    bars = ax.bar(
        range(len(combo_labels)),
        combo_values,
        color=COLORS["bar"],
        edgecolor="white",
        linewidth=0.6,
        width=0.66,
    )
    ax.set_ylabel("Number of samples")
    ax.set_xlabel("Label combination")
    ax.set_xticks(range(len(combo_labels)))
    ax.set_xticklabels(combo_labels, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, max(combo_values) * 1.22)

    for bar, val in zip(bars, combo_values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(combo_values) * 0.014,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    ax2 = ax.twinx()
    x_positions = [b.get_x() + b.get_width() / 2 for b in bars]
    ax2.plot(
        x_positions,
        cum_pct,
        color=COLORS["cumsum_line"],
        marker="o",
        linewidth=2.2,
        markersize=6,
        zorder=5,
    )
    ax2.set_ylabel("Cumulative proportion")
    ax2.set_ylim(0, 105)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax2.axhline(y=80, color="#777777", linestyle="--", linewidth=0.9, alpha=0.65)

    for idx, (x, cp) in enumerate(zip(x_positions, cum_pct)):
        if idx % 2 == 0 or idx == len(cum_pct) - 1:
            ax2.annotate(
                f"{cp:.1f}%",
                (x, cp),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=ANNOTATION_FONT_SIZE,
                color=COLORS["cumsum_line"],
            )

    ax.grid(
        axis="y",
        color="#D8D8D8",
        linestyle="--",
        alpha=0.65,
        linewidth=0.6,
    )
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.10, right=0.89, top=0.94, bottom=0.37)
    fig.savefig(save_path, dpi=1000, bbox_inches="tight")
    fig.savefig(Path(save_path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot the distribution of major toxicity-label combinations."
    )
    parser.add_argument(
        "--train_csv",
        default="data/dataset/lrtox/train.csv",
        help="Training CSV with C1-C11 label columns.",
    )
    parser.add_argument(
        "--val_csv",
        default="data/dataset/lrtox/validation.csv",
        help="Validation CSV with C1-C11 label columns.",
    )
    parser.add_argument(
        "--test_csv",
        default="data/dataset/lrtox/test.csv",
        help="Test CSV with C1-C11 label columns.",
    )
    parser.add_argument(
        "--output",
        default="论文/img/图 2：主要毒性标签组合分布.png",
        help="Output figure path.",
    )
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    df = load_full_dataset(args.train_csv, args.val_csv, args.test_csv)
    plot_combination_distribution(df, str(output))


if __name__ == "__main__":
    main()
