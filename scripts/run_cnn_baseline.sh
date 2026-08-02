#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Train CNN baseline, infer validation/benchmark CSVs, and print local metrics.

bash "${ROOT_DIR}/scripts/train_cnn_baseline.sh"
MODE=val_csv bash "${ROOT_DIR}/scripts/infer_cnn_baseline.sh"
MODE=csv bash "${ROOT_DIR}/scripts/infer_cnn_baseline.sh"
python3 eval_local.py --dirs "${MODEL_DIR:-data/models/cnn_baseline/20260623_BaselineCNN_onehot_BCE0.8_SoftJ0.2_noSampler_posWeight_ep50_seed${SEED:-42}}"
