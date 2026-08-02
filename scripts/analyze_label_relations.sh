#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# =========================================================
# Final LRTox label-relation analysis
#
# Run this script on the server directory that contains the final model
# checkpoints. It generates:
#   - synergy_analysis/pair_evidence_table.csv
#   - synergy_analysis/synergy_matrices.npz
#   - synergy_analysis/analysis_report.md
#   - synergy_analysis/figs/*.png
#
# Usage:
#   bash scripts/analyze_label_relations.sh
#
# Optional overrides:
#   MODEL_DIR=... DEVICE=cuda:0 BATCH_SIZE=4 bash scripts/analyze_label_relations.sh
# =========================================================

PYTHON_BIN="${PYTHON_BIN:-python}"

# Final paper model: ESM2 with QKV-only RS-LoRA, 50 epochs, seed42.
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed42}"

# Use the independent benchmark set for the paper-side biological explanation.
ANALYSIS_DATA="${ANALYSIS_DATA:-data/dataset/lrtox/test.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-${MODEL_DIR}/synergy_analysis}"

ENCODER_TYPE="${ENCODER_TYPE:-esm2}"
HGF_ENCODER_DIR="${HGF_ENCODER_DIR:-data/models/pre-trained/ESM2/esm2_t33_650M_UR50D}"

MAX_PROTEIN_LEN="${MAX_PROTEIN_LEN:-1024}"
BATCH_SIZE="${BATCH_SIZE:-4}"
N_HEADS="${N_HEADS:-8}"
D_FF="${D_FF:-2560}"
NUM_LAYERS="${NUM_LAYERS:-3}"

BOOTSTRAP_ITERS="${BOOTSTRAP_ITERS:-200}"
SEED="${SEED:-42}"
FDR_ALPHA="${FDR_ALPHA:-0.05}"
DEVICE="${DEVICE:-cuda}"

USE_LORA="${USE_LORA:-true}"
LORA_ADAPTER_DIR="${LORA_ADAPTER_DIR:-${MODEL_DIR}/checkpoints/encoder_lora_best}"

# The final model does not use the experimental label-graph prior.
USE_LABEL_GRAPH_PRIOR="${USE_LABEL_GRAPH_PRIOR:-false}"
LABEL_GRAPH_PRIOR_PATH="${LABEL_GRAPH_PRIOR_PATH:-${MODEL_DIR}/label_graph_prior.npy}"

PLOT_FIGURES="${PLOT_FIGURES:-true}"
TOP_K="${TOP_K:-20}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

DECODER_CKPT="${DECODER_CKPT:-${MODEL_DIR}/checkpoints/decoder_best.pt}"
if [[ ! -f "${DECODER_CKPT}" ]]; then
  ALT_DECODER_CKPT="${MODEL_DIR}/checkpoints/checkpoint_best.pt"
  if [[ -f "${ALT_DECODER_CKPT}" ]]; then
    echo "[WARN] decoder_best.pt not found; using ${ALT_DECODER_CKPT}"
    DECODER_CKPT="${ALT_DECODER_CKPT}"
  else
    echo "[ERROR] Missing decoder checkpoint: ${DECODER_CKPT}" >&2
    echo "        Run this on the server model directory, or download checkpoints first." >&2
    exit 1
  fi
fi

if [[ ! -f "${ANALYSIS_DATA}" ]]; then
  echo "[ERROR] Missing analysis data: ${ANALYSIS_DATA}" >&2
  exit 1
fi

if [[ "${USE_LORA}" == "true" && ! -d "${LORA_ADAPTER_DIR}" ]]; then
  echo "[ERROR] Missing LoRA adapter directory: ${LORA_ADAPTER_DIR}" >&2
  echo "        The final model needs checkpoints/encoder_lora_best for encoder loading." >&2
  exit 1
fi

if [[ "${USE_LABEL_GRAPH_PRIOR}" == "true" && ! -f "${LABEL_GRAPH_PRIOR_PATH}" ]]; then
  echo "[ERROR] Missing label graph prior: ${LABEL_GRAPH_PRIOR_PATH}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

CMD=(
  "${PYTHON_BIN}" -m src.label_query_analyze_v2
  --decoder_ckpt "${DECODER_CKPT}"
  --validation_data "${ANALYSIS_DATA}"
  --output_dir "${OUTPUT_DIR}"
  --encoder_type "${ENCODER_TYPE}"
  --hgf_encoder_dir "${HGF_ENCODER_DIR}"
  --max_protein_len "${MAX_PROTEIN_LEN}"
  --batch_size "${BATCH_SIZE}"
  --n_heads "${N_HEADS}"
  --d_ff "${D_FF}"
  --num_layers "${NUM_LAYERS}"
  --bootstrap_iters "${BOOTSTRAP_ITERS}"
  --seed "${SEED}"
  --fdr_alpha "${FDR_ALPHA}"
  --device "${DEVICE}"
)

if [[ "${USE_LORA}" == "true" ]]; then
  CMD+=(--lora --lora_adapter_dir "${LORA_ADAPTER_DIR}")
fi

if [[ "${USE_LABEL_GRAPH_PRIOR}" == "true" ]]; then
  CMD+=(--label_graph_prior_path "${LABEL_GRAPH_PRIOR_PATH}")
fi

echo "[INFO] MODEL_DIR    : ${MODEL_DIR}"
echo "[INFO] ANALYSIS_DATA: ${ANALYSIS_DATA}"
echo "[INFO] OUTPUT_DIR   : ${OUTPUT_DIR}"
echo "[INFO] DECODER_CKPT : ${DECODER_CKPT}"
echo "[INFO] DEVICE       : ${DEVICE}"
echo "[INFO] Running analysis..."
printf '  %q' "${CMD[@]}"
echo

"${CMD[@]}"

if [[ "${PLOT_FIGURES}" == "true" ]]; then
  echo "[INFO] Plotting figures..."
  mkdir -p "${OUTPUT_DIR}/figs" "${MPLCONFIGDIR}"
  MPLCONFIGDIR="${MPLCONFIGDIR}" "${PYTHON_BIN}" -m src.visualization.plot_label_synergy \
    --input_dir "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/figs" \
    --top_k "${TOP_K}"
fi

echo "[INFO] Key pairs for paper tables:"
"${PYTHON_BIN}" - "${OUTPUT_DIR}/pair_evidence_table.csv" <<'PY'
import csv
import sys

csv_path = sys.argv[1]
target_pairs = [
    ("KW-0528", "KW-0872"),
    ("KW-1199", "KW-1217"),
    ("KW-0528", "KW-1199"),
    ("KW-1199", "KW-0872"),
    ("KW-0872", "KW-1217"),
]

with open(csv_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

def same_pair(row, a, b):
    keys = ("label_i", "label_j")
    if all(k in row for k in keys):
        return {row["label_i"], row["label_j"]} == {a, b}
    return False

for a, b in target_pairs:
    hit = next((r for r in rows if same_pair(r, a, b)), None)
    if hit is None:
        print(f"{a} <-> {b}: NOT FOUND")
        continue
    def fmt(name):
        value = hit.get(name, "")
        if value == "":
            return ""
        try:
            return f"{float(value):+.4f}"
        except ValueError:
            return value
    print(
        f"{a} <-> {b}: "
        f"delta_sym={fmt('model_delta_sym')}, "
        f"CI=[{fmt('model_delta_sym_ci_low')}, {fmt('model_delta_sym_ci_high')}], "
        f"phi={fmt('phi')}, "
        f"q_pos={fmt('q_fisher_pos')}, "
        f"q_neg={fmt('q_fisher_neg')}, "
        f"relation={hit.get('consensus_relation', '')}"
    )
PY

echo "[INFO] Done."
echo "[INFO] Main table: ${OUTPUT_DIR}/pair_evidence_table.csv"
echo "[INFO] Report    : ${OUTPUT_DIR}/analysis_report.md"
echo "[INFO] Figures   : ${OUTPUT_DIR}/figs"
