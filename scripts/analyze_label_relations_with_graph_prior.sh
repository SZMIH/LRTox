#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# =========================================================
# Experimental LRTox label-graph-prior analysis
# 只需要修改下面这些变量，然后执行：
#   bash scripts/analyze_label_relations_with_graph_prior.sh
# 注意：本脚本只生成分析数据（CSV/NPZ/报告），不生成图片。
# 如需绘图，请运行：bash scripts/plot_label_relations.sh
# =========================================================

# Python 可执行文件
PYTHON_BIN="python"

# Experimental graph-prior model. Override MODEL_DIR when reproducing another run.
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260524_B2GraphPrior_esm2_heavyLora_BCE0.8_SoftJ0.2_softPairwiseMixup_trainPhiGate0.1_warm15_noES_ep50_seed42}"

# [必填] 训练好的 decoder checkpoint（.pt）
# 训练代码通常保存 decoder_best.pt；如果只有 checkpoint_best.pt，脚本也兼容。
DECODER_CKPT="${MODEL_DIR}/checkpoints/decoder_best.pt"

# [必填] 分析集 CSV（包含 sequence 和 11 个标签列）。
# 为了复现当前论文图，默认沿用 benchmark set；如果想完全避免测试集参与解释图，
# 可改成 data/dataset/lrtox/validation.csv。
VALIDATION_DATA="data/dataset/lrtox/test.csv"

# [必填] 输出目录（会自动创建），后续绘图脚本会读取这里。
OUTPUT_DIR="${MODEL_DIR}/synergy_analysis"

# [可选] Encoder 类型和预训练模型目录
ENCODER_TYPE="esm2"
HGF_ENCODER_DIR="data/models/pre-trained/ESM2/esm2_t33_650M_UR50D"

# [可选] 模型/分析参数（需与训练配置匹配）
MAX_PROTEIN_LEN="1024"
BATCH_SIZE="4"
N_HEADS="8"
D_FF="2560"
NUM_LAYERS="3"

# [可选] 统计参数
BOOTSTRAP_ITERS="200"
SEED="42"
FDR_ALPHA="0.05"

# [可选] 设备：cpu / cuda / cuda:0
DEVICE="cuda"

# [可选] 是否使用 LoRA（true/false）
USE_LORA="true"

# [可选] LoRA adapter 目录（USE_LORA=true 时必须填写）
LORA_ADAPTER_DIR="${MODEL_DIR}/checkpoints/encoder_lora_best"

# [可选] B2 Label-Graph Prior（graph-prior checkpoint 必须加载同一份 prior）
USE_LABEL_GRAPH_PRIOR="true"
LABEL_GRAPH_PRIOR_PATH="${MODEL_DIR}/label_graph_prior.npy"


# -------------------- 简单校验 --------------------
if [[ ! -f "${DECODER_CKPT}" ]]; then
  ALT_DECODER_CKPT="${MODEL_DIR}/checkpoints/checkpoint_best.pt"
  if [[ -f "${ALT_DECODER_CKPT}" ]]; then
    echo "[WARN] 未找到 ${DECODER_CKPT}，改用 ${ALT_DECODER_CKPT}"
    DECODER_CKPT="${ALT_DECODER_CKPT}"
  else
    echo "[ERROR] 缺少 decoder checkpoint: ${DECODER_CKPT}" >&2
    echo "        如果你只下载了结果文件，需要在服务器训练目录中运行本脚本，或把 checkpoints 目录也下载下来。" >&2
    exit 1
  fi
fi
if [[ ! -f "${VALIDATION_DATA}" ]]; then
  echo "[ERROR] 缺少分析数据: ${VALIDATION_DATA}" >&2
  exit 1
fi
if [[ "${USE_LORA}" == "true" && ! -d "${LORA_ADAPTER_DIR}" ]]; then
  echo "[ERROR] 缺少 LoRA adapter 目录: ${LORA_ADAPTER_DIR}" >&2
  echo "        如果你只下载了结果文件，需要在服务器训练目录中运行本脚本，或把 checkpoints/encoder_lora_best 下载下来。" >&2
  exit 1
fi
if [[ "${USE_LABEL_GRAPH_PRIOR}" == "true" && ! -f "${LABEL_GRAPH_PRIOR_PATH}" ]]; then
  echo "[ERROR] 缺少 Label Graph Prior: ${LABEL_GRAPH_PRIOR_PATH}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

CMD=(
  "${PYTHON_BIN}" -m src.label_query_analyze_v2
  --decoder_ckpt "${DECODER_CKPT}"
  --validation_data "${VALIDATION_DATA}"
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

echo "[INFO] Running:"
printf '  %q' "${CMD[@]}"
echo

"${CMD[@]}"
