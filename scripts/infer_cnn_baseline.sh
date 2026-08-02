#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Inference for the CNN baseline trained by scripts/train_cnn_baseline.sh.
# MODE=csv runs the benchmark split. MODE=val_csv runs the validation split.

SEED=${SEED:-42}
MODE=${MODE:-csv}
BATCH_SIZE=${BATCH_SIZE:-60}
MAX_PROTEIN_LEN=${MAX_PROTEIN_LEN:-1024}
DROPOUT_RATE=${DROPOUT_RATE:-0.3}
THRESHOLD=${THRESHOLD:-0.5}
DEVICE=${DEVICE:-}

MODEL_DIR=${MODEL_DIR:-data/models/cnn_baseline/20260623_BaselineCNN_onehot_BCE0.8_SoftJ0.2_noSampler_posWeight_ep50_seed${SEED}}
CKPT=${CKPT:-${MODEL_DIR}/checkpoints/decoder_best.pt}

if [ "${MODE}" = "csv" ]; then
  INPUT_CSV=${INPUT_CSV:-data/dataset/lrtox/test.csv}
  OUTPUT_CSV=${OUTPUT_CSV:-${MODEL_DIR}/infer/benchmark_infer_res.csv}
elif [ "${MODE}" = "val_csv" ]; then
  INPUT_CSV=${INPUT_CSV:-data/dataset/lrtox/validation.csv}
  OUTPUT_CSV=${OUTPUT_CSV:-${MODEL_DIR}/infer/validation_infer_res.csv}
else
  echo "Unsupported MODE=${MODE}. Use MODE=csv or MODE=val_csv." >&2
  exit 1
fi

mkdir -p "$(dirname "${OUTPUT_CSV}")"

CMD="python -m src.baseline_infer_api"
CMD="${CMD} --decoder_ckpt ${CKPT}"
CMD="${CMD} --input_csv ${INPUT_CSV}"
CMD="${CMD} --output_csv ${OUTPUT_CSV}"
CMD="${CMD} --batch_size ${BATCH_SIZE}"
CMD="${CMD} --threshold ${THRESHOLD}"
CMD="${CMD} --max_protein_len ${MAX_PROTEIN_LEN}"
CMD="${CMD} --dropout_rate ${DROPOUT_RATE}"

if [ -n "${DEVICE}" ]; then
  CMD="${CMD} --device ${DEVICE}"
fi

echo "======================================================================"
echo "CNN Baseline Inference"
echo "======================================================================"
echo "MODE=${MODE}"
echo "INPUT_CSV=${INPUT_CSV}"
echo "OUTPUT_CSV=${OUTPUT_CSV}"
echo "CKPT=${CKPT}"
echo "THRESHOLD=${THRESHOLD}"
echo "======================================================================"
echo "${CMD}"
echo "======================================================================"

eval "${CMD}"
