#!/usr/bin/env bash
set -euo pipefail

# Paper-facing external reference comparison figure for LRTox.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TRUE_CSV=${TRUE_CSV:-data/dataset/lrtox/test.csv}
LRTOX_CSVS=${LRTOX_CSVS:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed42/infer/benchmark_infer_res.csv}
MULTITOXPRED_CSV=${MULTITOXPRED_CSV:-result/external_baselines/MultiToxPred/sp_benchmark_result_multihot.csv}
NNTOX_CSV=${NNTOX_CSV:-result/external_baselines/NNTox/NNTox_benchmark.csv}
VALUES_CSV=${VALUES_CSV:-result/picture/external_reference_comparison_f1_values.csv}
OUTPUT=${OUTPUT:-outputs/figures/external_reference_comparison.png}
DPI=${DPI:-600}

# LRTOX_CSVS accepts a space-separated list of inference CSV files.
# shellcheck disable=SC2206
LRTOX_CSV_ARGS=(${LRTOX_CSVS})

python3 -m src.visualization.plot_paper_external_comparison_figure \
  --true_csv "${TRUE_CSV}" \
  --lrtox_csvs "${LRTOX_CSV_ARGS[@]}" \
  --multitoxpred_csv "${MULTITOXPRED_CSV}" \
  --nntox_csv "${NNTOX_CSV}" \
  --values_csv "${VALUES_CSV}" \
  --output "${OUTPUT}" \
  --dpi "${DPI}"
