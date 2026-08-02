#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# =========================================================
# LRTox label-relation visualization without model inference
#
# 使用步骤：
# 1) 修改下面“参数区”的变量
# 2) 执行：
#    bash scripts/plot_label_relations.sh
#
# 功能：
# - 读取已生成的 synergy_analysis 数据文件
# - 重绘所有图（含圆环布局的 synergy_network.png）
# - 不会重新跑模型推理
# =========================================================

# ==================== 参数区（按需修改） ====================

# Python 可执行文件
PYTHON_BIN="python"

# Final paper model by default. Override MODEL_DIR for other experiments.
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed42}"

# [必填] 输入目录（由 label_query_analyze_v2 生成）
# 目录下应包含：
# - pair_evidence_table.csv
# - label_prevalence.csv
# - synergy_matrices.npz（可选，建议保留）
INPUT_DIR="${MODEL_DIR}/synergy_analysis"

# [可选] 重绘输出目录
# 留空("")时默认输出到: ${INPUT_DIR}/figs
OUTPUT_DIR="${INPUT_DIR}/figs"

# [可选] 协同网络图只画 |consensus_score| 前 K 条边
TOP_K="20"

# [可选] 减少 matplotlib/font 缓存告警（建议保留）
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

# ==================== 参数区结束 ====================


if [[ -z "${INPUT_DIR}" ]]; then
  echo "[ERROR] INPUT_DIR 不能为空。" >&2
  exit 1
fi

if [[ ! -f "${INPUT_DIR}/pair_evidence_table.csv" ]]; then
  echo "[ERROR] 缺少文件: ${INPUT_DIR}/pair_evidence_table.csv" >&2
  exit 1
fi

if [[ ! -f "${INPUT_DIR}/label_prevalence.csv" ]]; then
  echo "[ERROR] 缺少文件: ${INPUT_DIR}/label_prevalence.csv" >&2
  exit 1
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="${INPUT_DIR}/figs"
fi
mkdir -p "${OUTPUT_DIR}" "${MPLCONFIGDIR}"

echo "[INFO] INPUT_DIR : ${INPUT_DIR}"
echo "[INFO] OUTPUT_DIR: ${OUTPUT_DIR}"
echo "[INFO] TOP_K     : ${TOP_K}"

MPLCONFIGDIR="${MPLCONFIGDIR}" \
"${PYTHON_BIN}" -m src.visualization.plot_label_synergy \
  --input_dir "${INPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --top_k "${TOP_K}"

echo "[INFO] Done. Figures saved to: ${OUTPUT_DIR}"
