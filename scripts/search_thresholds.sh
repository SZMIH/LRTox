#!/bin/bash
# ------------------------------------------------------------------
# LRTox diagnostic threshold search
# 在验证集预测结果上搜索最优逐标签阈值，保存 JSON 供推理/评估使用。
#
# 使用流程:
#   1. bash scripts/infer.sh （先用 val_csv 模式推理验证集）
#   2. bash scripts/search_thresholds.sh   （本脚本，搜索阈值）
#   3. MODE=csv bash scripts/infer.sh （再用 csv 模式推理测试集；阈值在 evaluate 阶段应用）
#   4. bash scripts/evaluate.sh           （评估）
# ------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# ================= 配置区域 (Configuration) =================

# [Seed]
SEED="${SEED:-42}"

# [模型目录] — 必须与 train.sh / infer.sh 的 MODEL_DIR 一致
MODEL_DIR="data/models/label_query_transformer/20260618_Ablation_woSoftJ_esm2_heavyLora_BCE1.0_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed${SEED}"

# [输入] 验证集推理结果（需先运行 MODE=val_csv 的 infer.sh）
VAL_PRED_CSV="${MODEL_DIR}/infer/validation_infer_res.csv"

# [真实标签] 验证集
VAL_TRUE_CSV="data/dataset/lrtox/validation.csv"

# [输出] 最优阈值 JSON 和阈值曲线图
THRESHOLD_JSON="${MODEL_DIR}/thresholds/optimal_thresholds.json"
THRESHOLD_PLOT="${MODEL_DIR}/thresholds/threshold_search_curves.png"
DETAIL_CSV="${MODEL_DIR}/thresholds/threshold_search_detail.csv"

# [搜索参数]
THRESHOLD_MIN=0.0
THRESHOLD_MAX=1.0
THRESHOLD_STEP=0.002
SEARCH_METRIC="f1"          # f1 | fbeta | jaccard
PLOT_DPI=600

# ================= 脚本执行逻辑 (Execution) =================

echo "Working Directory: $(pwd)"
echo ""

# 检查输入文件
if [ ! -f "$VAL_PRED_CSV" ]; then
    echo "Error: Validation prediction CSV not found: $VAL_PRED_CSV"
    echo ""
    echo "请先运行验证集推理："
    echo "  1. 在 scripts/infer.sh 中将 MODE 设为 val_csv"
    echo "  2. 确保 MODEL_DIR 与本脚本一致"
    echo "  3. 运行 bash scripts/infer.sh"
    exit 1
fi

if [ ! -f "$VAL_TRUE_CSV" ]; then
    echo "Error: Validation truth CSV not found: $VAL_TRUE_CSV"
    exit 1
fi

# 创建输出目录
mkdir -p "$(dirname "$THRESHOLD_JSON")"

echo "------------------------------------------------------------------"
echo "Starting Threshold Search on Validation Set..."
echo "Prediction CSV : $VAL_PRED_CSV"
echo "Ground Truth   : $VAL_TRUE_CSV"
echo "Threshold JSON : $THRESHOLD_JSON"
echo "Threshold Plot : $THRESHOLD_PLOT"
echo "Search Metric  : $SEARCH_METRIC"
echo "Grid: [$THRESHOLD_MIN, $THRESHOLD_MAX] step=$THRESHOLD_STEP"
echo "------------------------------------------------------------------"

# Handle C1-C11 column mapping for validation CSV
TMPDIR="${MODEL_DIR}/thresholds/.tmp"
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR"
VAL_TRUE_TMP="${TMPDIR}/val_true_renamed.csv"

python -c "
import pandas as pd
kw = ['KW-0528','KW-1199','KW-1213','KW-0872','KW-0123','KW-1217','KW-1216','KW-1061','KW-0260','KW-0959','KW-1255']
true = pd.read_csv('$VAL_TRUE_CSV')
c_cols = sorted([c for c in true.columns if c.startswith('C') and c[1:].isdigit()], key=lambda x: int(x[1:]))
if c_cols:
    rename_map = {c_cols[i]: kw[i] for i in range(len(kw))}
    true = true.rename(columns=rename_map)
    true.to_csv('$VAL_TRUE_TMP', index=False)
    print(f'Columns mapped: {c_cols} -> KW labels')
"

python -m src.search_label_thresholds \
    --pred_csv "$VAL_PRED_CSV" \
    --true_csv "$VAL_TRUE_TMP" \
    --output_json "$THRESHOLD_JSON" \
    --detail_csv "$DETAIL_CSV" \
    --plot_path "$THRESHOLD_PLOT" \
    --plot_mode subplots \
    --plot_dpi $PLOT_DPI \
    --metric "$SEARCH_METRIC" \
    --threshold_min $THRESHOLD_MIN \
    --threshold_max $THRESHOLD_MAX \
    --threshold_step $THRESHOLD_STEP

# Cleanup temp
rm -rf "$TMPDIR"

echo ""
echo "------------------------------------------------------------------"
echo "Threshold search completed."
echo "Thresholds saved to: $THRESHOLD_JSON"
echo "Search curves saved to: $THRESHOLD_PLOT"
echo ""
echo "下一步:"
echo "  1. 在 scripts/infer.sh 中将 MODE 改回 csv (测试集)"
echo "  2. 确保 THRESHOLD_JSON 存在，infer.sh 会自动检测并应用"
echo "  3. 运行 bash scripts/infer.sh (推理测试集)"
echo "  4. 运行 bash scripts/evaluate.sh (评估)"
echo "------------------------------------------------------------------"
