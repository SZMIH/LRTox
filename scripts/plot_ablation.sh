#!/usr/bin/env bash
set -euo pipefail

# Paper-facing ablation figure for LRTox.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

ABLATION_JSON=${ABLATION_JSON:-result/ablation/ablation_results.json}
TRUE_CSV=${TRUE_CSV:-data/dataset/lrtox/test.csv}
NO_MIXUP_PRED_CSV=${NO_MIXUP_PRED_CSV:-data/models/label_query_transformer/20260514_esm2_heavyLora_BCE0.8_SoftJ0.2_seed42/infer/benchmark_infer_res.csv}
MIXUP_PRED_CSV=${MIXUP_PRED_CSV:-data/models/label_query_transformer/20260517_M3Warmup_esm2_heavyLora_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_seed42/infer/benchmark_infer_res.csv}
OUTPUT=${OUTPUT:-outputs/figures/ablation_results.png}
DPI=${DPI:-600}

python3 -m src.visualization.plot_paper_ablation_figure \
  --ablation_json "${ABLATION_JSON}" \
  --true_csv "${TRUE_CSV}" \
  --no_mixup_pred_csv "${NO_MIXUP_PRED_CSV}" \
  --mixup_pred_csv "${MIXUP_PRED_CSV}" \
  --output "${OUTPUT}" \
  --dpi "${DPI}"
