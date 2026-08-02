#!/bin/bash
# =============================================================================
# Final-model backbone comparison: ESM-C 600M
#
# This entry changes only the protein encoder and the architecture-dependent
# decoder/LoRA dimensions. Loss, Mixup, training schedule, and evaluation stay
# aligned with the final ESM2 configuration.
# =============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

SEED="${SEED:-42}"
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260716_Final_ESMC_LoRALightFusedQKV_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed${SEED}}"
ESMC_WEIGHTS_MODEL_DIR="data/models/pre-trained/EvolutionaryScale/esmc-600m-2024-12/data/weights/esmc_600m_2024_12_v0.pth"
ESMC_WEIGHTS_LEGACY="data/weights/esmc_600m_2024_12_v0.pth"

export ENCODER_TYPE="esmc"
export NUM_LAYERS=3
export N_HEADS=8
export D_FF=2304
export EPOCHS=50
export BATCH_SIZE=10
export LR_DECODER=1e-4
export LR_ENCODER=5e-6
export MAX_PROTEIN_LEN=1024

# ESM-C uses a fused QKV projection. Targeting layernorm_qkv.1 is the closest
# single-variable counterpart to the final ESM2 model's query/key/value LoRA.
export USE_LORA=true
export LORA_R=4
export LORA_ALPHA=8
export LORA_DROPOUT=0.1
export LORA_TARGET_MODULES="layernorm_qkv.1"

# Keep the established final objective: mixed samples also use BCE+Soft-Jaccard.
export MIXUP_BCE_ONLY=false

echo "======================================================================"
echo "  ESM-C Final-Model Pipeline"
echo "  Seed: ${SEED}"
echo "  Model dir: ${MODEL_DIR}"
echo "  LoRA target: ${LORA_TARGET_MODULES} (fused QKV)"
echo "======================================================================"

if [ "${DRY_RUN:-false}" = true ]; then
    SEED="${SEED}" OUTPUT_DIR="${MODEL_DIR}" DRY_RUN=true \
        bash "${ROOT_DIR}/scripts/train.sh"
    exit 0
fi

if [ ! -f "${ESMC_WEIGHTS_MODEL_DIR}" ] && [ ! -f "${ESMC_WEIGHTS_LEGACY}" ]; then
    echo "Error: ESM-C weights not found. Checked:"
    echo "  - ${ESMC_WEIGHTS_MODEL_DIR}"
    echo "  - ${ESMC_WEIGHTS_LEGACY}"
    exit 1
fi

SEED="${SEED}" MODEL_DIR="${MODEL_DIR}" bash "${ROOT_DIR}/scripts/run_pipeline.sh"
