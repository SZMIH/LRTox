"""
独立的标签关系分析脚本。
可在训练完成后，加载已训练模型，分析11种毒性标签之间的协同/互斥关系。

Usage:
    python -m src.label_query_analyze \
        --decoder_ckpt checkpoints/decoder_best.pt \
        --validation_data data/dataset/lrtox/validation.csv \
        --output_dir results/label_analysis
"""

import argparse
import json
import logging
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns

from src.dataset import ProteinMultiLabelDataset
from src.networks.encoders import ESM2Encoder, ESM2LoRATrain
from src.networks.label_query import LabelQueryDecoder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("LabelCorrelationAnalyzer")

# 11 类毒性标签名称（可根据实际情况修改）
TOXICITY_LABELS = [
    "Neurotoxin",
    "Hemostasis impairing toxin",
    "G-protein coupled receptor impairing toxin",
    "Ion channel impairing toxin",
    "Cardiotoxin",
    "Cell adhesion impairing toxin",
    "Complement system impairing toxin",
    "Dermonecrotic toxin",
    "Enterotoxin",
    "Myotoxin",
    "Viral exotoxin"
]

SHORT_LABELS = [
    "KW-0528",
    "KW-1199",
    "KW-1213",
    "KW-0872",
    "KW-0123",
    "KW-1217",
    "KW-1216",
    "KW-1061",
    "KW-0260",
    "KW-0959",
    "KW-1255",
]


class LabelCorrelationAnalyzer:
    """分析训练后模型的标签间注意力权重，揭示毒性协同关系"""
    
    def __init__(
        self,
        hgf_encoder_dir: str,
        max_protein_len: int = 1280,
        num_labels: int = 11,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.hgf_encoder_dir = hgf_encoder_dir
        self.max_protein_len = max_protein_len
        self.num_labels = num_labels
        self.device = device
        
        with open(os.path.join(hgf_encoder_dir, 'config.json'), 'r') as f:
            self.encoder_hidden_size = json.load(f)['hidden_size']
    
    def load_model(
        self,
        decoder_ckpt: str,
        n_heads: int = 4,
        d_ff: int = 1024,
        num_layers: int = 3,
        use_lora: bool = False,
        lora_adapter_dir: str = None
    ):
        """加载训练好的模型"""
        # Encoder
        if use_lora and lora_adapter_dir:
            self.encoder = ESM2LoRATrain(
                pretrained_model=self.hgf_encoder_dir,
                safetensors_dir=lora_adapter_dir
            )
        else:
            self.encoder = ESM2Encoder(self.hgf_encoder_dir)
        
        # Decoder
        self.decoder = LabelQueryDecoder(
            d_model=self.encoder_hidden_size,
            n_heads=n_heads,
            d_ff=d_ff,
            num_layers=num_layers,
            num_labels=self.num_labels
        )
        
        # Load decoder weights
        state_dict = torch.load(decoder_ckpt, map_location=self.device)
        self.decoder.load_state_dict(state_dict)
        
        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()
        
        logger.info(f"Model loaded from {decoder_ckpt}")
    
    def analyze_on_dataset(
        self,
        data_file: str,
        batch_size: int = 8,
        aggregate: str = "mean"
    ) -> dict:
        """
        在整个数据集上分析标签相关性。
        
        Args:
            data_file: 验证集CSV文件
            batch_size: 批次大小
            aggregate: 聚合方式 ("mean" 或 "max")
        
        Returns:
            包含各层注意力矩阵的字典
        """
        dataset = ProteinMultiLabelDataset(
            csv_file=data_file,
            max_protein_len=self.max_protein_len,
            hgf_pretrained_model=self.hgf_encoder_dir
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # 累积注意力权重
        num_layers = self.decoder.num_layers
        accumulated_self_attn = [[] for _ in range(num_layers)]
        accumulated_cross_attn = [[] for _ in range(num_layers)]
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['protein_input_ids'].to(self.device)
                mask = batch['protein_padding_mask'].to(self.device)
                
                enc_out = self.encoder(input_ids, mask)
                _ = self.decoder(enc_out, mask, need_weights=True)
                
                # 收集每层的注意力
                for i, layer in enumerate(self.decoder.layers):
                    if layer.last_self_attn_weights is not None:
                        # [B, num_labels, num_labels] -> 取均值 over batch
                        accumulated_self_attn[i].append(
                            layer.last_self_attn_weights.mean(dim=0).cpu().numpy()
                        )
                    if layer.last_cross_attn_weights is not None:
                        accumulated_cross_attn[i].append(
                            layer.last_cross_attn_weights.mean(dim=0).cpu().numpy()
                        )
        
        # 聚合
        results = {}
        for i in range(num_layers):
            if accumulated_self_attn[i]:
                stacked = np.stack(accumulated_self_attn[i], axis=0)  # [num_batches, 11, 11]
                if aggregate == "mean":
                    results[f"layer_{i}_self_attn"] = stacked.mean(axis=0)
                else:
                    results[f"layer_{i}_self_attn"] = stacked.max(axis=0)
        
        logger.info(f"Analysis completed on {len(dataset)} samples")
        return results
    
    def plot_correlation_heatmap(
        self,
        attn_matrix: np.ndarray,
        title: str,
        save_path: str,
        labels: list = None
    ):
        """绘制标签相关性热力图"""
        if labels is None:
            labels = SHORT_LABELS
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            attn_matrix,
            xticklabels=labels,
            yticklabels=labels,
            annot=True,
            fmt=".2f",
            cmap="YlOrRd",
            square=True,
            cbar_kws={"shrink": 0.8}
        )
        plt.title(title, fontsize=14)
        plt.xlabel("Key Labels (被关注的标签)", fontsize=12)
        plt.ylabel("Query Labels (发起关注的标签)", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Heatmap saved to {save_path}")
    
    def save_results(self, results: dict, output_dir: str):
        """保存分析结果为JSON和热力图"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存JSON
        json_results = {k: v.tolist() for k, v in results.items()}
        json_path = os.path.join(output_dir, "label_correlations.json")
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        logger.info(f"JSON results saved to {json_path}")
        
        # 绘制每层的热力图
        for key, matrix in results.items():
            if "self_attn" in key:
                layer_idx = key.split("_")[1]
                self.plot_correlation_heatmap(
                    matrix,
                    f"Label Self-Attention (Layer {layer_idx})",
                    os.path.join(output_dir, f"heatmap_{key}.png")
                )
        
        # 生成摘要报告
        self.generate_summary_report(results, output_dir)
    
    def generate_summary_report(self, results: dict, output_dir: str):
        """生成文本摘要报告，列出最强的协同关系"""
        report_lines = ["# 毒性标签协同关系分析报告\n\n"]
        
        # 取最后一层的自注意力（通常最有意义）
        last_layer_key = [k for k in results.keys() if "self_attn" in k][-1]
        attn = results[last_layer_key]
        
        # 找出前10强的协同对（排除对角线）
        pairs = []
        for i in range(self.num_labels):
            for j in range(self.num_labels):
                if i != j:
                    pairs.append((i, j, attn[i, j]))
        pairs.sort(key=lambda x: x[2], reverse=True)
        
        report_lines.append("## Top 10 协同关系 (Query → Key)\n\n")
        report_lines.append("| Rank | Query Label | Key Label | Attention Score |\n")
        report_lines.append("|------|-------------|-----------|------------------|\n")
        
        for rank, (i, j, score) in enumerate(pairs[:10], 1):
            report_lines.append(
                f"| {rank} | {SHORT_LABELS[i]} | {SHORT_LABELS[j]} | {score:.4f} |\n"
            )
        
        report_lines.append("\n## 解读\n\n")
        report_lines.append("- **高注意力分数**表示两种毒性在预测时存在强关联，可能代表生物学上的协同作用。\n")
        report_lines.append("- Query Label 在预测时会参考 Key Label 的信息。\n")
        
        report_path = os.path.join(output_dir, "analysis_report.md")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.writelines(report_lines)
        logger.info(f"Summary report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze label correlations from trained LabelQueryDecoder")
    parser.add_argument("--decoder_ckpt", type=str, required=True, help="Path to decoder checkpoint (.pt)")
    parser.add_argument("--validation_data", type=str, required=True, help="Path to validation CSV")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--lora", action="store_true", help="Whether model was trained with LoRA")
    parser.add_argument("--lora_adapter_dir", type=str, default=None, help="LoRA adapter directory")
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=2560)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    
    args = parser.parse_args()
    
    ESM_PATH = "data/models/pre-trained/ESM2/esm2_t33_650M_UR50D"
    
    analyzer = LabelCorrelationAnalyzer(
        hgf_encoder_dir=ESM_PATH,
        max_protein_len=1024
    )
    
    analyzer.load_model(
        decoder_ckpt=args.decoder_ckpt,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        use_lora=args.lora,
        lora_adapter_dir=args.lora_adapter_dir
    )
    
    results = analyzer.analyze_on_dataset(
        data_file=args.validation_data,
        batch_size=args.batch_size
    )
    
    analyzer.save_results(results, args.output_dir)


if __name__ == "__main__":
    main()
