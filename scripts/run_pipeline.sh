#!/bin/bash
# =============================================================================
# LRTox full pipeline
# 一键执行: 训练 → 测试集推理 → 固定阈值 0.5 评估
#
# 用法: bash scripts/run_pipeline.sh
# 支持 SEED 环境变量: SEED=2026 bash scripts/run_pipeline.sh
# =============================================================================

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

SEED="${SEED:-42}"
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed${SEED}}"
MIXUP_BCE_ONLY="${MIXUP_BCE_ONLY:-false}"

echo "======================================================================"
echo "  LRTox Full Pipeline - seed=${SEED}"
echo "  Model dir: ${MODEL_DIR}"
echo "  Mixed-sample BCE only: ${MIXUP_BCE_ONLY}"
echo "======================================================================"
echo ""

# ======================== Step 1: Training ========================
echo "######################################################################"
echo "  STEP 1/3: Training"
echo "######################################################################"
echo ""
SEED="${SEED}" OUTPUT_DIR="${MODEL_DIR}" MIXUP_BCE_ONLY="${MIXUP_BCE_ONLY}" \
    bash "${ROOT_DIR}/scripts/train.sh"
echo ""
echo ">>> Training completed."
echo ""

# ======================== Step 2: Test Inference ========================
echo "######################################################################"
echo "  STEP 2/3: Test Set Inference"
echo "######################################################################"
echo ""
SEED="${SEED}" MODEL_DIR="${MODEL_DIR}" MODE=csv bash "${ROOT_DIR}/scripts/infer.sh"
echo ""
echo ">>> Test inference completed."
echo ""

# ======================== Step 3: Evaluation ========================
echo "######################################################################"
echo "  STEP 3/3: Evaluation"
echo "######################################################################"
echo ""

echo "--- Baseline: threshold = 0.5 ---"
python -m src.evaluate_result \
    --pred_csv "${MODEL_DIR}/infer/benchmark_infer_res.csv" \
    --true_csv "data/dataset/lrtox/test.csv" 2>&1

echo ""
echo "======================================================================"
echo "  Pipeline Complete!"
echo "  Model: $MODEL_DIR"
echo "======================================================================"
echo ""
echo "Output files:"
echo "  Training results:  ${MODEL_DIR}/training_result.json"
echo "  Test predictions:  ${MODEL_DIR}/infer/benchmark_infer_res.csv"
echo ""
