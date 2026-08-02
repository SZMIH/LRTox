#!/bin/bash
# ------------------------------------------------------------------
# LRTox per-label threshold search - batch diagnostic
# 批量对多个实验目录执行阈值最优化搜索
# 每个实验目录需要已完成验证集推理（存在 infer/validation_infer_res.csv）
# ------------------------------------------------------------------

# ================= 实验列表 (Experiment List) =================
# 只有列在这里的实验目录才会被处理
# 如果某个实验还没跑完，不要加入列表

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BASE_DIR="${BASE_DIR:-data/models/label_query_transformer}"

EXPERIMENTS=(
    "20260209"
    "20260210"
    "20260210_wo_lora"
    "20260210_wo_mixup"
    "20260211_wo_loss"
    "20260217_wo_lqt"
    "20260225_esmc_wo_lora"
    "20260226_esmc_wo_mixup_wo_loss"
    # "20260228_esmc_wo_mixup_wo_bce"   # 未完成，暂不搜索
)

# ================= 共享搜索参数 =================

TRUE_CSV="data/dataset/lrtox/validation.csv"
SEQUENCE_COLUMN="sequence"
METRIC="f1"
BETA=1.0
THRESHOLD_MIN=0.0
THRESHOLD_MAX=1.0
THRESHOLD_STEP=0.001
PLOT_MODE="subplots"
PLOT_DPI=300
ROUND_BITS=5

# ================= 执行逻辑 =================

echo "Working Directory: $(pwd)"
echo "=================================================================="
echo "  Batch Threshold Search"
echo "  Experiments: ${#EXPERIMENTS[@]}"
echo "  Grid: [${THRESHOLD_MIN}, ${THRESHOLD_MAX}] step=${THRESHOLD_STEP}"
echo "  Metric: ${METRIC}"
echo "=================================================================="

# 检查真值文件
if [ ! -f "$TRUE_CSV" ]; then
    echo "Error: Ground-truth CSV not found: $TRUE_CSV"
    exit 1
fi

TOTAL=${#EXPERIMENTS[@]}
SUCCESS=0
SKIPPED=0
FAILED=0

IDX=0
for EXP in "${EXPERIMENTS[@]}"; do
    IDX=$((IDX + 1))
    MODEL_DIR="${BASE_DIR}/${EXP}"

    echo ""
    echo "[$IDX/$TOTAL] ==================== ${EXP} ===================="

    # 检查实验目录
    if [ ! -d "$MODEL_DIR" ]; then
        echo "  SKIP: Directory not found: $MODEL_DIR"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # 检查验证集推理文件
    PRED_CSV="${MODEL_DIR}/infer/validation_infer_res.csv"
    if [ ! -f "$PRED_CSV" ]; then
        echo "  SKIP: Validation inference CSV not found: $PRED_CSV"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # 输出路径
    OUTPUT_JSON="${MODEL_DIR}/thresholds/optimal_thresholds.json"
    DETAIL_CSV="${MODEL_DIR}/thresholds/per_label_detail.csv"
    PLOT_PATH="${MODEL_DIR}/thresholds/f1_vs_threshold.png"

    mkdir -p "${MODEL_DIR}/thresholds"

    echo "  Pred CSV   : $PRED_CSV"
    echo "  Output JSON: $OUTPUT_JSON"

    # 执行搜索
    python -m src.search_label_thresholds \
        --pred_csv "$PRED_CSV" \
        --true_csv "$TRUE_CSV" \
        --output_json "$OUTPUT_JSON" \
        --detail_csv "$DETAIL_CSV" \
        --plot_path "$PLOT_PATH" \
        --sequence_column "$SEQUENCE_COLUMN" \
        --metric "$METRIC" \
        --beta "$BETA" \
        --threshold_min "$THRESHOLD_MIN" \
        --threshold_max "$THRESHOLD_MAX" \
        --threshold_step "$THRESHOLD_STEP" \
        --plot_mode "$PLOT_MODE" \
        --plot_dpi "$PLOT_DPI" \
        --round_bits "$ROUND_BITS"

    if [ $? -eq 0 ]; then
        echo "  ✅ SUCCESS"
        SUCCESS=$((SUCCESS + 1))
    else
        echo "  ❌ FAILED"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "=================================================================="
echo "  Batch Complete"
echo "  Total: $TOTAL | Success: $SUCCESS | Skipped: $SKIPPED | Failed: $FAILED"
echo "=================================================================="
