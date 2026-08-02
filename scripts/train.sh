#!/bin/bash
# =============================================================================
# LRTox training entry point
# =============================================================================
# 
# 模型说明：
#   Label Query Transformer 是一种多标签分类解码器，专为蛋白质毒性预测设计。
#   核心创新：
#     1. 可学习的标签查询 (Label Queries): 每个毒性标签有独立的查询向量
#     2. 标签自注意力 (Label Self-Attention): 显式建模标签间的协同/互斥关系
#     3. 交叉注意力 (Cross-Attention): 每个标签独立查询蛋白质序列特征
#
# 使用方法：
#   1. 根据你的环境修改下方超参数
#   2. 确保数据集路径正确
#   3. Run: bash scripts/train.sh
#
# 输出文件：
#   - checkpoint_latest.pt: 最新的训练状态（可用于断点续训）
#   - checkpoint_best.pt: 最佳验证分数的训练状态
#   - decoder_best.pt: 最佳模型权重（用于推理）
#   - encoder_lora_best/: LoRA adapter 权重（如果启用）
#   - label_correlations_epoch_*.json: 标签关系分析结果
#   - result.json: 训练历史记录
#
# =============================================================================

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# =============================================================================
# 数据集路径配置
# =============================================================================
# 训练集 CSV 文件路径
TRAIN_DATA="${TRAIN_DATA:-data/dataset/lrtox/train.csv}"

# 验证集 CSV 文件路径
VAL_DATA="${VAL_DATA:-data/dataset/lrtox/validation.csv}"

# =============================================================================
# 随机种子配置（可复现性）
# =============================================================================
# 全局随机种子：python / numpy / torch / cuda / DataLoader sampler+shuffle 全部锁定。
# 用同一 SEED 跑两次应得到几乎一致的指标（cudnn deterministic 模式下）。
# Final reporting seeds: 42, 2026, 3407
# Environment override: SEED=2026 bash scripts/train.sh
SEED="${SEED:-42}"

# =============================================================================
# 输出路径配置
# =============================================================================
# 训练结果保存目录
# 注意：OUTPUT_DIR 末尾自动追加 _seed${SEED}，方便 multi-seed 实验直接拷贝脚本对比。
OUTPUT_DIR="${OUTPUT_DIR:-data/models/label_query_transformer/20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed${SEED}}"

# Checkpoint 保存目录
CKPT_DIR="${OUTPUT_DIR}/checkpoints"

# 训练结果 JSON 文件
RESULT_FILE="${OUTPUT_DIR}/training_result.json"

# =============================================================================
# Encoder 选择
# =============================================================================
# Encoder 类型
# - esm2: ESM2-650M (d_model=1280, HuggingFace)
# - esmc: ESM-C 600M (d_model=1152, EvolutionaryScale 原生模型)
ENCODER_TYPE="${ENCODER_TYPE:-esm2}"

# =============================================================================
# 模型架构超参数
# =============================================================================
# Decoder 层数
# - 建议值: 2-4
# - 更多层可以捕获更复杂的标签关系，但也更容易过拟合
NUM_LAYERS="${NUM_LAYERS:-3}"

# 注意力头数
# - 需要能被 d_model 整除: ESM2=1280, ESM-C=1152
# - ESM2 常用值: 4, 8, 10, 16 (1280 可被整除)
# - ESM-C 常用值: 4, 6, 8, 9, 12, 16, 18 (1152 可被整除)
N_HEADS="${N_HEADS:-8}"

# FFN 中间层维度
# - 一般设置为 d_model 的 2-4 倍
# - ESM2: d_model=1280, 推荐 D_FF=2560
# - ESM-C: d_model=1152, 推荐 D_FF=2304
if [ -z "${D_FF:-}" ]; then
    if [ "${ENCODER_TYPE}" = "esmc" ]; then
        D_FF=2304
    else
        D_FF=2560
    fi
fi

# =============================================================================
# 训练超参数
# =============================================================================
# 总训练轮数
# LoRA-light probe: keep the M3 recipe but use a gentler encoder adaptation
# than heavy LoRA, to test whether weaker QKV-only fine-tuning is more stable.
EPOCHS="${EPOCHS:-50}"

# 每批次样本数
# - 受限于 GPU 显存，ESM2-650M 较大
# - 单卡 24GB 建议: 2-4
# - 单卡 40GB+ 建议: 4-8
# - 多卡 DataParallel: 建议设为 GPU 数的整数倍，避免最后一张卡欠载
#   * 4 卡: 8 / 12 / 16 …
#   * 5 卡: 10 / 15 / 20 …（每卡 2/3/4 个样本，完全均衡）
BATCH_SIZE="${BATCH_SIZE:-10}"

# Decoder 学习率 (从头训练)
# - Decoder 是新模块，需要较大学习率
# - 推荐范围: 1e-4 ~ 5e-4
# - 默认值: 2e-4
LR_DECODER="${LR_DECODER:-1e-4}"

# Encoder (LoRA) 学习率 (微调预训练模型)
# - LoRA 是微调预训练权重，需要较小学习率避免破坏
# - 推荐范围: 1e-5 ~ 5e-5
# - 默认值: 2e-5
# - 典型比例: LR_DECODER / LR_ENCODER = 10x
LR_ENCODER="${LR_ENCODER:-5e-6}"

# =============================================================================
# LoRA 微调配置
# =============================================================================
# 是否启用 LoRA 微调编码器
# - true: 启用 LoRA，允许编码器参与训练（推荐，效果更好）
# - false: 冻结编码器，只训练解码器（速度更快，显存需求更低）
# 支持 ESM2 和 ESM-C
USE_LORA="${USE_LORA:-true}"

# LoRA 秩 (rank)
# - 控制 LoRA 矩阵的秩，即可训练参数量
# - 较小值 (4, 8): 参数少，训练快，适合小数据集
# - 较大值 (16, 32): 参数多，容量大，适合大数据集
# - 常用值: 4, 8, 16
LORA_R="${LORA_R:-4}"

# LoRA Alpha (缩放因子)
# - 控制 LoRA 更新的强度
# - 通常设置为 rank 的 2 倍或固定为 16
# - 实际缩放 = alpha / rank
LORA_ALPHA="${LORA_ALPHA:-8}"

# LoRA Dropout
# - LoRA 层的 dropout 率，用于正则化
# - 建议值: 0.05 ~ 0.1
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"

# LoRA Target Modules
# - 指定哪些类型的层应用 LoRA
# - ESM2 选项: query,key,value,dense,intermediate.dense,output.dense
#   ESM2 默认: "query,key,value" (仅 Attention QKV 投影)
# - ESM-C 选项: layernorm_qkv.1,out_proj,ffn.1,ffn.3
#   ESM-C 默认: "layernorm_qkv.1,out_proj" (融合 QKV + 注意力输出)
# - 留空: 根据 ENCODER_TYPE 自动使用默认值（推荐）
if [ -z "${LORA_TARGET_MODULES:-}" ]; then
    if [ "${ENCODER_TYPE}" = "esmc" ]; then
        LORA_TARGET_MODULES="layernorm_qkv.1"
    else
        LORA_TARGET_MODULES="query,key,value"
    fi
fi

# LoRA adapter 路径（用于断点续训）
# - 首次训练留空
# - 断点续训时填写上次保存的 LoRA adapter 目录
LORA_ADAPTER_DIR=""

# =============================================================================
# 断点续训配置
# =============================================================================
# Checkpoint 文件路径（用于断点续训）
# - 首次训练留空（默认）
# - 断点续训时填写 checkpoint_latest.pt 的完整路径
# 注意：multi-seed 实验切勿启用 resume，必须留空，否则会污染对照。
RESUME_CKPT=""

# =============================================================================
# 数据增强配置 (Mixup)
# =============================================================================
# 是否启用 Mixup 数据增强
# - true: 启用 Mixup，在特征空间混合样本，增加数据多样性
# - false: 禁用 Mixup
USE_MIXUP=true

# Mixup 混合样本数
# - 每次混合操作使用的样本数量
# - 默认值 2：将 2 个样本混合成 1 个新样本
# - 可选值: 2, 3, 4
# - 注意：soft_pairwise 策略固定使用 2 个样本，MIXUP_K 仅影响 union 策略
MIXUP_K=2

# Mixup 生成比例
# - 每个 batch 中生成的混合样本占原始样本的比例
# - 0.5 表示生成 batch_size * 0.5 个混合样本
# - 较大值：更多增强数据，但可能引入噪声
# - 较小值：更保守，保留更多原始数据特征
MIXUP_RATIO=0.2

# Mixup 策略
# - union: 旧版 hard-union 标签 Mixup（已知效果差，仅用于复现实验）
# - soft_pairwise: M1 修复版，两样本 Beta 插值，features/labels 使用同一个 lambda
MIXUP_STRATEGY="soft_pairwise"

# soft_pairwise Mixup 的 Beta(alpha, alpha) 参数
# alpha=0.2 会让 lambda 更靠近 0/1，减少过度模糊
MIXUP_ALPHA=0.2

# 混合样本 loss 权重（目标值）
# 真实样本 loss 与 mixed loss 分开计算：loss = real_loss + MIXUP_LOSS_WEIGHT * mixed_loss
MIXUP_LOSS_WEIGHT=0.3

# ====== Plan B: Gradual Warmup (替代 Curriculum) ======
# Mixup 全程开启，loss_weight 从 0 线性增长到 MIXUP_LOSS_WEIGHT，平滑过渡无突变
# - MIXUP_WARMUP_EPOCHS: warmup 持续的 epoch 数（0=关闭warmup，直接使用目标权重）
# 示例: WARMUP_EPOCHS=15 → ep1 权重≈0.02, ep15 起权重=0.3
# 对比 M1 (全程 0.3): 避免了早期 soft labels 干扰学习
# 对比 M2 (curriculum ep15-40): 无突变，不需要早停重置
MIXUP_WARMUP_EPOCHS=15

# [Legacy] Curriculum gating（仅 warmup_epochs=0 时生效）
MIXUP_CURRICULUM_START=0
MIXUP_CURRICULUM_END=999

# Rare-targeted Mixup（稀有标签定向混合，计划中 M4 实验）
# - false: 标准 soft_pairwise 策略（随机配对）
# - true:  每个混合样本必须包含至少一个稀有标签正样本
# 与 MIXUP_STRATEGY="soft_pairwise_rare" 搭配使用
MIXUP_RARE_TARGET=false

# 稀有标签索引（0-based，逗号分隔）
# 6=KW-1216(0.8%), 8=KW-0260(0.6%), 9=KW-0959(1.0%), 10=KW-1255(0.2%)
MIXUP_RARE_LABEL_INDICES="6,8,9,10"

# M5: 对 mixed samples 只在指定稀有标签列上计算 loss，真实样本仍计算全部 11 个标签。
MIXUP_MASKED_LOSS=false

# Soft-label compatibility ablation:
# true  -> original samples use BCE+Soft-Jaccard; mixed soft-label samples use BCE only
# false -> both original and mixed samples use BCE+Soft-Jaccard (legacy behavior)
MIXUP_BCE_ONLY="${MIXUP_BCE_ONLY:-false}"
MIXUP_LOSS_LABEL_INDICES="6,8,9,10"

# 加权采样器（采样频率增强）
# - auto: 跟随 mixup（USE_MIXUP=true 时启用，false 时禁用）
# - true: 强制启用
# - false: 强制禁用
# 当前 paired multi-seed 实验需要与 NoMix baseline 保持采样方式一致，所以强制关闭采样增强。
WEIGHTED_SAMPLER_MODE="false"

# =============================================================================
# 标签图先验配置 (B2 Label-Graph Prior)
# =============================================================================
# 从训练集标签计算 phi 相关矩阵，作为 label self-attention 的 additive bias。
# 注意：只使用 train labels，避免 test/val leakage；训练脚本会保存到 OUTPUT_DIR/label_graph_prior.npy。
USE_LABEL_GRAPH_PRIOR=false
LABEL_GRAPH_PRIOR_SOURCE="train_phi"
LABEL_GRAPH_PRIOR_PATH="${OUTPUT_DIR}/label_graph_prior.npy"
LABEL_GRAPH_PRIOR_KEY="phi"
LABEL_GRAPH_PRIOR_NORM="max_abs"
LABEL_GRAPH_PRIOR_INIT_GATE=0.1

# =============================================================================
# 损失函数配置
# =============================================================================
# Loss Type
# - bce_softjaccard: 历史组合损失，BCE + SoftJaccard
# - asl: Asymmetric Loss，多标签不平衡任务常用；本轮实验先关闭 Mixup 单独验证
LOSS_TYPE="bce_softjaccard"

# ASL 参数
# - gamma_neg: 下调大量 easy negatives 的贡献，常用 4
# - gamma_pos: 正样本聚焦参数；稀有正样本场景通常保持 0，避免进一步削弱正样本
# - clip: 对负类概率做 clipping，减少极易负样本主导 loss
ASL_GAMMA_NEG=4.0
ASL_GAMMA_POS=0.0
ASL_CLIP=0.05
ASL_EPS=1e-8

# BCE Lambda (仅 LOSS_TYPE=bce_softjaccard 时生效)
# - 损失 = BCE_LAMBDA × BCE + (1 - BCE_LAMBDA) × SoftJaccard
# - 较高值 (0.7-0.9): 更侧重逐标签分类准确性 (Hamming Accuracy)
# - 较低值 (0.1-0.3): 更侧重多标签整体匹配 (Subset Accuracy)
# - 默认 0.5: BCE 和 SoftJaccard 各占一半
BCE_LAMBDA=0.8

# 是否启用 BCE pos_weight（类别不平衡权重）
# - true: 启用（默认，和历史实验一致）
# - false: 关闭（用于损失函数消融）
USE_POS_WEIGHT=true

# Label Smoothing
# - 软化 BCE 的 hard target (0/1) → (α/2, 1-α/2)
# - 阻止模型过度自信，缓解 val_loss 发散
# - 历史实验中 >0.05 会杀训练；当前建议保持 0
# - 0: 关闭（默认）
LABEL_SMOOTHING=0

# =============================================================================
# 早停配置 (Early Stopping)
# =============================================================================
# 早停耐心（连续 N 个 epoch 无改善则终止训练）
# - 0: 禁用早停，跑满所有 epoch
# - M3 warmup/noES 实验禁用早停，保证和 seed42/2026 的 M3 配置一致。
EARLY_STOP_PATIENCE=0

# 最小改善阈值（Subset Accuracy 提升需超过此值才重置耐心计数）
# - 防止微小波动导致计数器错误重置
# - 建议值: 0.001-0.005
EARLY_STOP_MIN_DELTA=0.0001

# =============================================================================
# GPU 设备配置
# =============================================================================
# Encoder 设备
# - 留空或设置为 "cuda": 使用 cuda:0 + DataParallel (如果有多卡)
# - 设置为 "cuda:X": 使用指定 GPU，禁用 DataParallel
# - 示例:
#   - DEVICE_ENCODER=""          → 自动使用 cuda:0 + DataParallel (推荐，最快)
#   - DEVICE_ENCODER="cuda:3"    → 仅使用 cuda:3 (单卡模式)
DEVICE_ENCODER=""

# Decoder 设备 (Label Query Transformer)
# - 留空: 与 Encoder 使用同一设备
# - 设置为与 Encoder 相同: 单卡模式
# - 设置为与 Encoder 不同: Model Parallelism 模式
# - Model Parallelism 注意事项:
#   - 优点: 减少单卡显存占用
#   - 缺点: 增加约 10-20% 的通信开销
#   - 适用: 单卡显存不足的情况
# - 示例:
#   - DEVICE_DECODER="cuda:3"    → 单卡模式 (与 Encoder 同卡)
#   - DEVICE_DECODER="cuda:4"    → Model Parallel (Encoder cuda:3, Decoder cuda:4)
DEVICE_DECODER=""

# =============================================================================
# 消融实验配置
# =============================================================================
# 是否使用线性基线 Decoder 替换 Label Query Transformer
# - true: 使用单层线性作为 Decoder（消融实验: w/o Label Query）
# - false: 使用完整的 Label Query Transformer Decoder（默认）
USE_LINEAR_BASELINE=false

# 是否关闭标签到序列表征的 cross-attention
# - true: 保留标签查询和标签自注意力，但跳过 label-to-sequence cross-attention
#         （消融实验: w/o LQA Decoder）
# - false: 使用完整 Label Query Decoder（默认）
DISABLE_LQA_DECODER=false

# =============================================================================
# 其他配置
# =============================================================================
# 最大蛋白质序列长度
# - ESM2 原生支持最长 1024
# - ESM-C 支持更长序列
# - 超过会被截断
MAX_PROTEIN_LEN="${MAX_PROTEIN_LEN:-1024}"

# Step 级别日志记录间隔
# - 每隔多少个 step 记录一次训练损失和学习率
# - 日志保存到 step_logs.csv
LOG_STEPS=10

# =============================================================================
# 创建输出目录
# =============================================================================
echo "======================================================================"
echo "LRTox Training"
echo "======================================================================"
echo ""
echo "Encoder 配置:"
echo "  - Encoder 类型: ${ENCODER_TYPE}"
if [ "${ENCODER_TYPE}" = "esmc" ]; then
    echo "  - 模型: ESM-C 600M (d_model=1152)"
else
    echo "  - 模型: ESM2-650M (d_model=1280)"
fi
echo ""
echo "训练配置:"
echo "  - 训练集: ${TRAIN_DATA}"
echo "  - 验证集: ${VAL_DATA}"
echo "  - 输出目录: ${OUTPUT_DIR}"
echo ""
echo "模型架构:"
echo "  - Decoder 层数: ${NUM_LAYERS}"
echo "  - 注意力头数: ${N_HEADS}"
echo "  - FFN 维度: ${D_FF}"
echo ""
echo "训练参数:"
if [ "${EARLY_STOP_PATIENCE}" -gt 0 ]; then
    echo "  - Epochs: ${EPOCHS} (early stopping enabled, patience=${EARLY_STOP_PATIENCE})"
else
    echo "  - Epochs: ${EPOCHS} (early stopping disabled)"
fi
echo "  - Batch Size: ${BATCH_SIZE}"
echo "  - LR Decoder: ${LR_DECODER} (从头训练)"
echo "  - LR Encoder: ${LR_ENCODER} (LoRA微调)"
echo "  - Max Protein Len: ${MAX_PROTEIN_LEN}"
echo "  - Seed: ${SEED}"
echo ""
echo "GPU 配置:"
echo "  - Encoder Device: ${DEVICE_ENCODER}"
echo "  - Decoder Device: ${DEVICE_DECODER}"
if [ "${DEVICE_ENCODER}" != "${DEVICE_DECODER}" ]; then
    echo "  - Model Parallelism: 启用 (tensor 跨 GPU 传输)"
else
    echo "  - Model Parallelism: 禁用 (单卡模式)"
fi
echo ""
echo "LoRA 配置:"
echo "  - 启用 LoRA: ${USE_LORA}"
if [ "${USE_LORA}" = true ]; then
    echo "  - LoRA Rank: ${LORA_R}"
    echo "  - LoRA Alpha: ${LORA_ALPHA}"
    echo "  - LoRA Dropout: ${LORA_DROPOUT}"
    if [ -n "${LORA_TARGET_MODULES}" ]; then
        echo "  - LoRA Target Modules: ${LORA_TARGET_MODULES}"
    else
        echo "  - LoRA Target Modules: (自动根据 ${ENCODER_TYPE} 选择默认值)"
    fi
fi
echo ""
echo "数据增强 (Mixup):"
echo "  - 启用 Mixup: ${USE_MIXUP}"
if [ "${USE_MIXUP}" = true ]; then
    echo "  - Mixup K: ${MIXUP_K}"
    echo "  - Mixup Ratio: ${MIXUP_RATIO}"
    echo "  - Mixup Strategy: ${MIXUP_STRATEGY}"
    echo "  - Mixup Alpha: ${MIXUP_ALPHA}"
    echo "  - Mixup Loss Weight: ${MIXUP_LOSS_WEIGHT}"
    echo "  - Mixup Warmup Epochs: ${MIXUP_WARMUP_EPOCHS}"
    echo "  - Mixup Curriculum (legacy): ep${MIXUP_CURRICULUM_START}-${MIXUP_CURRICULUM_END}"
    echo "  - Mixup Rare Target: ${MIXUP_RARE_TARGET}"
    if [ "${MIXUP_RARE_TARGET}" = true ]; then
        echo "  - Rare Label Indices: ${MIXUP_RARE_LABEL_INDICES}"
    fi
    echo "  - Mixup Masked Loss: ${MIXUP_MASKED_LOSS}"
    echo "  - Mixup BCE Only: ${MIXUP_BCE_ONLY}"
    if [ "${MIXUP_MASKED_LOSS}" = true ]; then
        echo "  - Mixup Loss Label Indices: ${MIXUP_LOSS_LABEL_INDICES}"
    fi
fi
echo "  - Weighted Sampler: ${WEIGHTED_SAMPLER_MODE}"
echo ""
echo "标签图先验 (B2):"
echo "  - 启用 Label Graph Prior: ${USE_LABEL_GRAPH_PRIOR}"
if [ "${USE_LABEL_GRAPH_PRIOR}" = true ]; then
    echo "  - Prior Source: ${LABEL_GRAPH_PRIOR_SOURCE}"
    echo "  - Prior Path: ${LABEL_GRAPH_PRIOR_PATH}"
    echo "  - Prior Key: ${LABEL_GRAPH_PRIOR_KEY}"
    echo "  - Prior Norm: ${LABEL_GRAPH_PRIOR_NORM}"
    echo "  - Prior Init Gate: ${LABEL_GRAPH_PRIOR_INIT_GATE}"
fi
echo ""
echo "损失函数:"
echo "  - Loss Type: ${LOSS_TYPE}"
echo "  - BCE Lambda: ${BCE_LAMBDA}"
echo "  - BCE pos_weight: ${USE_POS_WEIGHT}"
echo "  - Label Smoothing: ${LABEL_SMOOTHING}"
if [ "${LOSS_TYPE}" = "asl" ]; then
    echo "  - ASL Gamma Neg: ${ASL_GAMMA_NEG}"
    echo "  - ASL Gamma Pos: ${ASL_GAMMA_POS}"
    echo "  - ASL Clip: ${ASL_CLIP}"
    echo "  - ASL Eps: ${ASL_EPS}"
    echo "  - 损失公式: Asymmetric Loss"
else
    echo "  - 损失公式: Loss = BCE_LAMBDA × BCE + (1 - BCE_LAMBDA) × SoftJaccard"
fi
echo ""
echo "消融实验:"
echo "  - Linear Baseline (w/o Label Query): ${USE_LINEAR_BASELINE}"
echo "  - Disable LQA Decoder: ${DISABLE_LQA_DECODER}"
echo ""

mkdir -p ${OUTPUT_DIR}
mkdir -p ${CKPT_DIR}

# =============================================================================
# 构建训练命令
# =============================================================================
CMD="python -m src.label_query_train_api \
    --encoder_type ${ENCODER_TYPE} \
    --train_data ${TRAIN_DATA} \
    --validation_data ${VAL_DATA} \
    --result ${RESULT_FILE} \
    --ckpt_save_dir ${CKPT_DIR} \
    --epoch ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --lr_decoder ${LR_DECODER} \
    --lr_encoder ${LR_ENCODER} \
    --num_layers ${NUM_LAYERS} \
    --n_heads ${N_HEADS} \
    --d_ff ${D_FF} \
    --max_protein_len ${MAX_PROTEIN_LEN} \
    --loss_type ${LOSS_TYPE} \
    --bce_lambda ${BCE_LAMBDA} \
    --label_smoothing ${LABEL_SMOOTHING} \
    --asl_gamma_neg ${ASL_GAMMA_NEG} \
    --asl_gamma_pos ${ASL_GAMMA_POS} \
    --asl_clip ${ASL_CLIP} \
    --asl_eps ${ASL_EPS} \
    --seed ${SEED} \
    --log_steps ${LOG_STEPS}"

# 添加设备参数 (仅当非空时)
if [ -n "${DEVICE_ENCODER}" ]; then
    CMD="${CMD} --device_encoder ${DEVICE_ENCODER}"
fi
if [ -n "${DEVICE_DECODER}" ]; then
    CMD="${CMD} --device_decoder ${DEVICE_DECODER}"
fi

# 添加 LoRA 标志和参数
if [ "${USE_LORA}" = true ]; then
    CMD="${CMD} --lora"
    CMD="${CMD} --lora_r ${LORA_R}"
    CMD="${CMD} --lora_alpha ${LORA_ALPHA}"
    CMD="${CMD} --lora_dropout ${LORA_DROPOUT}"
    
    # LoRA Target Modules
    if [ -n "${LORA_TARGET_MODULES}" ]; then
        CMD="${CMD} --lora_target_modules ${LORA_TARGET_MODULES}"
    fi
    
    # 如果提供了 LoRA adapter 路径（断点续训）
    if [ -n "${LORA_ADAPTER_DIR}" ]; then
        CMD="${CMD} --lora_adapter_dir ${LORA_ADAPTER_DIR}"
    fi
fi

# 添加 Label Graph Prior 参数
if [ "${USE_LABEL_GRAPH_PRIOR}" = true ]; then
    CMD="${CMD} --use_label_graph_prior"
    CMD="${CMD} --label_graph_prior_source ${LABEL_GRAPH_PRIOR_SOURCE}"
    CMD="${CMD} --label_graph_prior_path ${LABEL_GRAPH_PRIOR_PATH}"
    CMD="${CMD} --label_graph_prior_key ${LABEL_GRAPH_PRIOR_KEY}"
    CMD="${CMD} --label_graph_prior_norm ${LABEL_GRAPH_PRIOR_NORM}"
    CMD="${CMD} --label_graph_prior_init_gate ${LABEL_GRAPH_PRIOR_INIT_GATE}"
fi

# 添加 Mixup 数据增强参数
if [ "${USE_MIXUP}" = true ]; then
    CMD="${CMD} --mixup_k ${MIXUP_K}"
    CMD="${CMD} --mixup_ratio ${MIXUP_RATIO}"
    CMD="${CMD} --mixup_strategy ${MIXUP_STRATEGY}"
    CMD="${CMD} --mixup_alpha ${MIXUP_ALPHA}"
    CMD="${CMD} --mixup_loss_weight ${MIXUP_LOSS_WEIGHT}"
    CMD="${CMD} --mixup_warmup_epochs ${MIXUP_WARMUP_EPOCHS}"
    # Legacy: binary curriculum (only used when warmup=0)
    CMD="${CMD} --mixup_curriculum_start ${MIXUP_CURRICULUM_START}"
    CMD="${CMD} --mixup_curriculum_end ${MIXUP_CURRICULUM_END}"
    if [ "${MIXUP_RARE_TARGET}" = true ]; then
        CMD="${CMD} --mixup_rare_target"
    fi
    if [ -n "${MIXUP_RARE_LABEL_INDICES}" ]; then
        CMD="${CMD} --mixup_rare_label_indices ${MIXUP_RARE_LABEL_INDICES}"
    fi
    if [ "${MIXUP_MASKED_LOSS}" = true ]; then
        CMD="${CMD} --mixup_masked_loss"
    fi
    if [ -n "${MIXUP_LOSS_LABEL_INDICES}" ]; then
        CMD="${CMD} --mixup_loss_label_indices ${MIXUP_LOSS_LABEL_INDICES}"
    fi
    if [ "${MIXUP_BCE_ONLY}" = true ]; then
        CMD="${CMD} --mixup_bce_only"
    fi
else
    CMD="${CMD} --no_mixup"
fi

# 添加 Weighted Sampler 采样增强参数
if [ "${WEIGHTED_SAMPLER_MODE}" = "true" ]; then
    CMD="${CMD} --use_weighted_sampler"
elif [ "${WEIGHTED_SAMPLER_MODE}" = "false" ]; then
    CMD="${CMD} --no_weighted_sampler"
elif [ "${WEIGHTED_SAMPLER_MODE}" = "auto" ]; then
    # 交给 Python 默认逻辑：跟随 mixup 开关
    :
else
    echo "Error: Invalid WEIGHTED_SAMPLER_MODE=${WEIGHTED_SAMPLER_MODE}. Use auto/true/false."
    exit 1
fi

# 添加早停参数
if [ "${EARLY_STOP_PATIENCE}" -gt 0 ]; then
    CMD="${CMD} --early_stop_patience ${EARLY_STOP_PATIENCE}"
    CMD="${CMD} --early_stop_min_delta ${EARLY_STOP_MIN_DELTA}"
    echo "早停配置:"
    echo "  - Patience: ${EARLY_STOP_PATIENCE} epochs"
    echo "  - Min Delta: ${EARLY_STOP_MIN_DELTA}"
fi

# 添加 BCE pos_weight 开关
if [ "${USE_POS_WEIGHT}" = true ]; then
    CMD="${CMD} --use_pos_weight"
else
    CMD="${CMD} --no_pos_weight"
fi

# 添加断点续训
if [ -n "${RESUME_CKPT}" ]; then
    CMD="${CMD} --resume ${RESUME_CKPT}"
    echo "断点续训模式: ${RESUME_CKPT}"
fi

# 添加消融实验：线性基线 Decoder
if [ "${USE_LINEAR_BASELINE}" = true ]; then
    CMD="${CMD} --linear_baseline"
fi

# 添加消融实验：关闭 LQA Decoder
if [ "${DISABLE_LQA_DECODER}" = true ]; then
    CMD="${CMD} --disable_lqa_decoder"
fi

echo ""
echo "执行命令:"
echo "${CMD}"
echo ""
echo "======================================================================"

# =============================================================================
# 执行训练
# =============================================================================
if [ "${DRY_RUN:-false}" = true ]; then
    echo "DRY_RUN=true: command validated; training was not started."
    exit 0
fi

eval ${CMD}

echo ""
echo "======================================================================"
echo "训练完成！"
echo ""
echo "输出文件:"
echo "  - 训练结果: ${RESULT_FILE}"
echo "  - 最佳模型: ${CKPT_DIR}/decoder_best.pt"
if [ "${USE_LORA}" = true ]; then
    echo "  - LoRA Adapter: ${CKPT_DIR}/encoder_lora_best/"
fi
echo "  - 标签关系分析: ${CKPT_DIR}/label_correlations_epoch_*.json"
echo "  - Step级别日志: ${CKPT_DIR}/step_logs.csv"
echo ""
echo "下一步："
echo "  1. 使用推理 API 进行预测:"
echo "     python -m src.label_query_infer_api \\"
echo "         --decoder_ckpt ${CKPT_DIR}/decoder_best.pt \\"
echo "         --input_csv your_test.csv --output_csv predictions.csv"
echo ""
echo "  2. 分析标签协同关系:"
echo "     python -m src.label_query_analyze \\"
echo "         --decoder_ckpt ${CKPT_DIR}/decoder_best.pt \\"
echo "         --validation_data ${VAL_DATA} \\"
echo "         --output_dir ${OUTPUT_DIR}/label_analysis"
echo "======================================================================"
