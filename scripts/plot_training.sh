#!/bin/bash
# ==============================================================================
# scripts/plot_training.sh
# 绘制训练曲线的便捷脚本
# 直接在此处修改参数, 然后运行: bash scripts/plot_training.sh
# ==============================================================================

# ======================== 在这里修改参数 ========================

# [必填] 训练日志目录 (包含 training_result.json 和 step_logs.csv)
LOG_DIR="data/models/label_query_transformer/20260511_esm2_heavyLora_pureBCE"

# [可选] 图片保存目录 (留空则默认保存到 LOG_DIR)
SAVE_DIR=""

# ================================================================

# ---------- 以下无需修改 ----------

# Resolve the repository root from scripts/.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "============================================"
echo "  Plot LRTox Training Curves"
echo "============================================"
echo "项目根目录: $PROJECT_ROOT"
echo "日志目录:   $LOG_DIR"
echo "保存目录:   ${SAVE_DIR:-<同日志目录>}"
echo "--------------------------------------------"

# 切换到项目根目录, 保证相对路径正确
cd "$PROJECT_ROOT" || exit 1

# 构建参数
ARGS=(--log-dir "$LOG_DIR")

if [ -n "$SAVE_DIR" ]; then
    ARGS+=(--save-dir "$SAVE_DIR")
fi

echo "执行命令: python -m src.visualization.plot_training_curves ${ARGS[*]}"
echo "--------------------------------------------"

# 执行
python -m src.visualization.plot_training_curves "${ARGS[@]}"
