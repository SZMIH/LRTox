#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# CNN baseline for the current LRTox paper split.
# This baseline does not use ESM2, LoRA, label queries, or Mixup.

SEED=${SEED:-42}
EPOCH=${EPOCH:-50}
BATCH_SIZE=${BATCH_SIZE:-60}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
DROPOUT_RATE=${DROPOUT_RATE:-0.3}
MAX_PROTEIN_LEN=${MAX_PROTEIN_LEN:-1024}
BCE_LAMBDA=${BCE_LAMBDA:-0.8}
LOG_STEPS=${LOG_STEPS:-10}
DEVICE=${DEVICE:-}

USE_POS_WEIGHT=${USE_POS_WEIGHT:-true}
WEIGHTED_SAMPLER_MODE=${WEIGHTED_SAMPLER_MODE:-false}

TRAIN_DATA=${TRAIN_DATA:-data/dataset/lrtox/train.csv}
VALIDATION_DATA=${VALIDATION_DATA:-data/dataset/lrtox/validation.csv}
MODEL_DIR=${MODEL_DIR:-data/models/cnn_baseline/20260623_BaselineCNN_onehot_BCE0.8_SoftJ0.2_noSampler_posWeight_ep50_seed${SEED}}

RESULT="${MODEL_DIR}/training_result.json"
CKPT_DIR="${MODEL_DIR}/checkpoints"

mkdir -p "${CKPT_DIR}"

CMD="python -m src.baseline_train_api"
CMD="${CMD} --train_data ${TRAIN_DATA}"
CMD="${CMD} --validation_data ${VALIDATION_DATA}"
CMD="${CMD} --result ${RESULT}"
CMD="${CMD} --ckpt_save_dir ${CKPT_DIR}"
CMD="${CMD} --epoch ${EPOCH}"
CMD="${CMD} --batch_size ${BATCH_SIZE}"
CMD="${CMD} --lr ${LR}"
CMD="${CMD} --weight_decay ${WEIGHT_DECAY}"
CMD="${CMD} --dropout_rate ${DROPOUT_RATE}"
CMD="${CMD} --max_protein_len ${MAX_PROTEIN_LEN}"
CMD="${CMD} --bce_lambda ${BCE_LAMBDA}"
CMD="${CMD} --seed ${SEED}"
CMD="${CMD} --log_steps ${LOG_STEPS}"

if [ -n "${DEVICE}" ]; then
  CMD="${CMD} --device ${DEVICE}"
fi

if [ "${USE_POS_WEIGHT}" = true ]; then
  CMD="${CMD} --use_pos_weight"
else
  CMD="${CMD} --no_pos_weight"
fi

if [ "${WEIGHTED_SAMPLER_MODE}" = true ]; then
  CMD="${CMD} --use_weighted_sampler"
else
  CMD="${CMD} --no_weighted_sampler"
fi

echo "======================================================================"
echo "CNN Baseline Training"
echo "======================================================================"
echo "SEED=${SEED}"
echo "TRAIN_DATA=${TRAIN_DATA}"
echo "VALIDATION_DATA=${VALIDATION_DATA}"
echo "MODEL_DIR=${MODEL_DIR}"
echo "EPOCH=${EPOCH}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "LR=${LR}"
echo "BCE_LAMBDA=${BCE_LAMBDA}"
echo "USE_POS_WEIGHT=${USE_POS_WEIGHT}"
echo "WEIGHTED_SAMPLER_MODE=${WEIGHTED_SAMPLER_MODE}"
echo "======================================================================"
echo "${CMD}"
echo "======================================================================"

eval "${CMD}"
