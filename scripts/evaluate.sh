#!/bin/bash
# ------------------------------------------------------------------
# LRTox evaluation entry point
# 支持使用验证集搜索到的最优阈值重新二值化概率列
# ------------------------------------------------------------------

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# ================= 配置区域 (Configuration) =================

# [Seed] — 与 train.sh / infer.sh 中 SEED 保持一致；MODEL_DIR 默认会自动追加 _seed${SEED}。
# Environment override: SEED=2026 bash scripts/evaluate.sh
SEED="${SEED:-42}"

# [模型目录] — 修改这一个变量即可切换整套实验
MODEL_DIR="${MODEL_DIR:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed${SEED}}"

# [预测结果 CSV]
# 推理脚本在测试集上的输出，包含 prob_KW-xxxx（概率）和 pred_KW-xxxx（预测）列
PRED_CSV="${MODEL_DIR}/infer/benchmark_infer_res.csv"

# [真实标签 CSV]
# 测试集的 ground-truth，包含 KW-xxxx 或 C1-C11 二值标签列
TRUE_CSV="${TRUE_CSV:-data/dataset/lrtox/test.csv}"

# ================= 阈值设置 (Threshold) =================

# [阈值模式]
# - thesis: 直接使用论文 Table 4-4 的逐标签最优阈值（无需搜索）
# - search: 在验证集上搜索的最优阈值（诊断用途）
# - json:   使用 THRESHOLD_JSON 中的逐标签阈值（与 search 等价）
# - none:   直接使用推理时的 pred_* 列（默认阈值 0.5）
THRESHOLD_MODE="${THRESHOLD_MODE:-none}"

# [阈值 JSON 路径]（仅当 THRESHOLD_MODE=json 时使用）
# 由 scripts/search_thresholds.sh 在验证集上搜索得到
THRESHOLD_JSON="${MODEL_DIR}/thresholds/optimal_thresholds.json"

# ================= 脚本执行逻辑 (Execution) =================

echo "Working Directory: $(pwd)"

# 检查输入文件
if [ ! -f "$PRED_CSV" ]; then
    echo "Error: Prediction CSV not found: $PRED_CSV"
    exit 1
fi

if [ ! -f "$TRUE_CSV" ]; then
    echo "Error: Ground-truth CSV not found: $TRUE_CSV"
    exit 1
fi

# 构建命令
CMD="python -m src.evaluate_result \
    --pred_csv \"$PRED_CSV\" \
    --true_csv \"$TRUE_CSV\""

# 添加阈值参数
if [ "$THRESHOLD_MODE" = "thesis" ]; then
    CMD="$CMD --use_thesis_thresholds"
elif [ "$THRESHOLD_MODE" = "search" ] || [ "$THRESHOLD_MODE" = "json" ]; then
    if [ ! -f "$THRESHOLD_JSON" ]; then
        echo "Error: Threshold JSON not found: $THRESHOLD_JSON"
        echo "请先运行 scripts/search_thresholds.sh 在验证集上搜索最优阈值。"
        exit 1
    fi
    CMD="$CMD --threshold_json \"$THRESHOLD_JSON\""
fi

# 执行命令
echo "------------------------------------------------------------------"
echo "Starting Evaluation..."
echo "Prediction CSV : $PRED_CSV"
echo "Ground Truth   : $TRUE_CSV"
if [ "$THRESHOLD_MODE" = "thesis" ]; then
    echo "Threshold      : thesis Table 4-4 (per-label optimal)"
elif [ "$THRESHOLD_MODE" = "search" ] || [ "$THRESHOLD_MODE" = "json" ]; then
    echo "Threshold      : validation-searched (from $THRESHOLD_JSON)"
else
    echo "Threshold      : 0.5 (default, using pred_* columns)"
fi
echo "Command: $CMD"
echo "------------------------------------------------------------------"

eval $CMD
