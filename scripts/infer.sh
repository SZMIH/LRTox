#!/bin/bash
# ------------------------------------------------------------------
# LRTox inference entry point
# ------------------------------------------------------------------

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# ================= 配置区域 (Configuration) =================

# [Seed] — 与 train.sh 中 SEED 保持一致；下方 MODEL_DIR 默认会自动追加 _seed${SEED}。
# Environment override: SEED=2026 bash scripts/infer.sh
SEED="${SEED:-42}"

# [模型目录] — 修改这一个变量即可切换整套实验
# 默认匹配 train.sh 的 OUTPUT_DIR 命名约定（…_seed${SEED}）
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed${SEED}}"

# [模型权重路径]
DECODER_CKPT="${MODEL_DIR}/checkpoints/decoder_best.pt"

# [Encoder 类型]
# 必须与训练时使用的 encoder 一致
# - esm2: ESM2-650M (d_model=1280)
# - esmc: ESM-C 600M (d_model=1152)
ENCODER_TYPE="${ENCODER_TYPE:-esm2}"

# [模型结构参数]
# 必须与训练时的配置保持一致
# 注意: D_FF 应与 encoder d_model 匹配 (ESM2: 2560, ESM-C: 2304)
N_HEADS="${N_HEADS:-8}"
if [ -z "${D_FF:-}" ]; then
    if [ "${ENCODER_TYPE}" = "esmc" ]; then
        D_FF=2304
    else
        D_FF=2560
    fi
fi
NUM_LAYERS="${NUM_LAYERS:-3}"

# [LoRA 微调设置]
# 如果训练时使用了 LoRA，请将 USE_LORA 设为 true 并指定 adapter 路径
# 支持 ESM2 和 ESM-C 的 LoRA adapter
USE_LORA="${USE_LORA:-true}"
LORA_ADAPTER_DIR="${MODEL_DIR}/checkpoints/encoder_lora_best"

# [B2 Label-Graph Prior]
USE_LABEL_GRAPH_PRIOR=false
LABEL_GRAPH_PRIOR_PATH="${MODEL_DIR}/label_graph_prior.npy"

# [推理运行参数]
BATCH_SIZE="${BATCH_SIZE:-10}"
THRESHOLD="${THRESHOLD:-0.5}"

# 可选：逐标签阈值 JSON。若存在，将覆盖统一 THRESHOLD。
THRESHOLD_JSON="${MODEL_DIR}/thresholds/optimal_thresholds.json"

# [消融实验]
# 是否使用线性基线 Decoder 替换 Label Query Transformer
# - true: 使用单层线性作为 Decoder（消融实验: w/o Label Query）
# - false: 使用完整的 Label Query Transformer Decoder（默认）
USE_LINEAR_BASELINE=false

# 是否关闭标签到序列表征的 cross-attention
# - true: 保留标签查询和标签自注意力，但跳过 label-to-sequence cross-attention
#         （消融实验: w/o LQA Decoder）
# - false: 使用完整 Label Query Decoder（默认）
DISABLE_LQA_DECODER=false

# ================= 输入模式选择 (Input Selection) =================
# 请根据需要取消注释以下三种模式之一的变量设置

# --- 模式 1: 单条序列推理 ---
#MODE="single"
#SEQUENCE="MKTLLLFAAVLLLSLLAVALLASI"

# --- 模式 2/2b: CSV 批量推理 ---
# The paper pipeline uses MODE=csv for test-set inference.
# Validation inference is retained for diagnostic threshold analysis:
#   MODE=csv bash scripts/infer.sh
MODE="${MODE:-val_csv}"

if [ "$MODE" = "val_csv" ]; then
    INPUT_CSV="${INPUT_CSV:-data/dataset/lrtox/validation.csv}"
    OUTPUT_CSV="${OUTPUT_CSV:-${MODEL_DIR}/infer/validation_infer_res.csv}"
elif [ "$MODE" = "csv" ]; then
    INPUT_CSV="${INPUT_CSV:-data/dataset/lrtox/test.csv}"
    OUTPUT_CSV="${OUTPUT_CSV:-${MODEL_DIR}/infer/benchmark_infer_res.csv}"
fi

# --- 模式 3: FASTA 批量推理 ---
#MODE="fasta"
#INPUT_FASTA="data/dataset/lrtox/test.fasta"
#OUTPUT_JSON="outputs/predictions.json"

# ================= 脚本执行逻辑 (Execution) =================

# 确保在项目根目录下运行
# 获取脚本所在目录的上一级目录作为项目根目录假设
# 或者直接假设用户在根目录运行。这里不做强制切换，但输出提示。
echo "Working Directory: $(pwd)"
echo "Disable LQA Decoder: ${DISABLE_LQA_DECODER}"

BASE_CMD="python -m src.label_query_infer_api \
    --encoder_type $ENCODER_TYPE \
    --decoder_ckpt $DECODER_CKPT \
    --n_heads $N_HEADS \
    --d_ff $D_FF \
    --num_layers $NUM_LAYERS \
    --batch_size $BATCH_SIZE \
    --threshold $THRESHOLD"

if [ -n "$THRESHOLD_JSON" ] && [ -f "$THRESHOLD_JSON" ]; then
    echo "Note: THRESHOLD_JSON found at $THRESHOLD_JSON (apply during evaluation, not inference)"
fi

# 添加 LoRA 参数
if [ "$USE_LORA" = true ]; then
    if [ -z "$LORA_ADAPTER_DIR" ]; then
        echo "Error: LoRA enabled but LORA_ADAPTER_DIR is empty."
        exit 1
    fi
    BASE_CMD="$BASE_CMD --lora --lora_adapter_dir $LORA_ADAPTER_DIR"
fi

# 添加 Label Graph Prior 参数
if [ "$USE_LABEL_GRAPH_PRIOR" = true ]; then
    if [ ! -f "$LABEL_GRAPH_PRIOR_PATH" ]; then
        echo "Error: Label graph prior enabled but file not found: $LABEL_GRAPH_PRIOR_PATH"
        exit 1
    fi
    BASE_CMD="$BASE_CMD --label_graph_prior_path $LABEL_GRAPH_PRIOR_PATH"
fi

# 添加消融实验：线性基线 Decoder
if [ "$USE_LINEAR_BASELINE" = true ]; then
    BASE_CMD="$BASE_CMD --linear_baseline"
fi

# 添加消融实验：关闭 LQA Decoder
if [ "$DISABLE_LQA_DECODER" = true ]; then
    BASE_CMD="$BASE_CMD --disable_lqa_decoder"
fi

# 根据模式添加输入参数
if [ "$MODE" = "single" ]; then
    if [ -z "$SEQUENCE" ]; then
        echo "Error: Single mode selected but SEQUENCE is empty."
        exit 1
    fi
    CMD="$BASE_CMD --sequence \"$SEQUENCE\""

elif [ "$MODE" = "csv" ] || [ "$MODE" = "val_csv" ]; then
    if [ -z "$INPUT_CSV" ] || [ -z "$OUTPUT_CSV" ]; then
        echo "Error: CSV mode selected but input/output paths are missing."
        exit 1
    fi
    mkdir -p "$(dirname "$OUTPUT_CSV")"
    CMD="$BASE_CMD --input_csv \"$INPUT_CSV\" --output_csv \"$OUTPUT_CSV\""

elif [ "$MODE" = "fasta" ]; then
    if [ -z "$INPUT_FASTA" ] || [ -z "$OUTPUT_JSON" ]; then
        echo "Error: FASTA mode selected but input/output paths are missing."
        exit 1
    fi
    mkdir -p "$(dirname "$OUTPUT_JSON")"
    CMD="$BASE_CMD --input_fasta \"$INPUT_FASTA\" --output_json \"$OUTPUT_JSON\""

else
    echo "Error: Invalid MODE selected. Please choose 'single', 'csv', or 'fasta'."
    exit 1
fi

# 执行命令
echo "------------------------------------------------------------------"
echo "Starting Inference..."
echo "Command: $CMD"
echo "------------------------------------------------------------------"

eval $CMD
