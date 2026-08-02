"""
Label Query Transformer 推理 API。

支持：
1. 单条蛋白质序列推理
2. 批量CSV文件推理
3. FASTA文件推理

Usage:
    # 单条序列推理
    python -m src.label_query_infer_api \
        --decoder_ckpt checkpoints/decoder_best.pt \
        --sequence "MKTLLLFAAVLLLSLLA..."
    
    # 批量CSV推理
    python -m src.label_query_infer_api \
        --decoder_ckpt checkpoints/decoder_best.pt \
        --input_csv data/test.csv \
        --output_csv results/predictions.csv
"""

import argparse
import json
import logging
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from tqdm.auto import tqdm

from src.networks.encoders import ESM2Encoder, ESM2LoRATrain, ESMCEncoder, ESMCLoRATrain
from src.networks.label_query import LabelQueryDecoder
from src.networks.linear_baseline import LinearBaselineDecoder
from src.dataset import ProteinMultiLabelDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("LabelQueryInference")

# 毒性标签名称
TOXICITY_LABELS = [
    "KW-0528", "KW-1199", "KW-1213", "KW-0872", "KW-0123",
    "KW-1217", "KW-1216", "KW-1061", "KW-0260", "KW-0959", "KW-1255"
]


def load_thresholds(threshold_json_path: str) -> dict:
    """Load per-label thresholds in the same label order used by the model."""
    with open(threshold_json_path, "r") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("thresholds"), dict):
        raw_thresholds = payload["thresholds"]
    elif isinstance(payload, dict):
        raw_thresholds = payload
    else:
        raise ValueError("Invalid threshold json format.")

    thresholds = {}
    missing = []
    invalid = []
    for label in TOXICITY_LABELS:
        if label not in raw_thresholds:
            missing.append(label)
            continue
        try:
            val = float(raw_thresholds[label])
        except (TypeError, ValueError):
            invalid.append(label)
            continue
        if val < 0.0 or val > 1.0:
            invalid.append(label)
            continue
        thresholds[label] = val

    if missing:
        raise ValueError(f"Threshold json missing labels: {missing}")
    if invalid:
        raise ValueError(f"Threshold json has invalid thresholds for labels: {invalid}")

    return thresholds


def threshold_to_array(threshold) -> np.ndarray:
    """Convert either a scalar threshold or per-label mapping to [num_labels]."""
    if isinstance(threshold, dict):
        return np.array([float(threshold[label]) for label in TOXICITY_LABELS], dtype=float)
    return np.full(len(TOXICITY_LABELS), float(threshold), dtype=float)


def load_label_graph_prior(path: str) -> torch.Tensor:
    """Load a saved label graph prior matrix for graph-prior decoder checkpoints."""
    matrix = np.load(path)
    if matrix.shape != (len(TOXICITY_LABELS), len(TOXICITY_LABELS)):
        raise ValueError(f"Invalid label graph prior shape: {matrix.shape}")
    return torch.tensor(matrix, dtype=torch.float32)


class SingleSequenceDataset(Dataset):
    """用于单条或少量序列的简单Dataset"""
    
    def __init__(self, sequences: list, tokenizer, max_len: int):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        tokenized = self.tokenizer(
            seq,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_len,
            truncation=True,
            return_attention_mask=True
        )
        return {
            "protein_input_ids": tokenized["input_ids"].squeeze(0),
            "protein_padding_mask": tokenized["attention_mask"].squeeze(0)
        }


class LabelQueryInferencer:
    """Label Query Transformer 推理器"""
    
    def __init__(
        self,
        hgf_encoder_dir: str,
        encoder_type: str = 'esm2',
        max_protein_len: int = 1280,
        num_labels: int = 11,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.hgf_encoder_dir = hgf_encoder_dir
        self.encoder_type = encoder_type
        self.max_protein_len = max_protein_len
        self.num_labels = num_labels
        self.device = device
        
        # Encoder hidden size & tokenizer
        if encoder_type == 'esmc':
            self.encoder_hidden_size = ESMCEncoder.HIDDEN_SIZE  # 1152
            from esm.tokenization import get_esmc_model_tokenizers
            self.tokenizer = get_esmc_model_tokenizers()
            logger.info("Using ESM-C tokenizer")
        else:
            with open(os.path.join(hgf_encoder_dir, 'config.json'), 'r') as f:
                self.encoder_hidden_size = json.load(f)['hidden_size']
            self.tokenizer = AutoTokenizer.from_pretrained(hgf_encoder_dir)
        
        self.encoder = None
        self.decoder = None
    
    def load_model(
        self,
        decoder_ckpt: str,
        n_heads: int = 4,
        d_ff: int = 1024,
        num_layers: int = 3,
        use_lora: bool = False,
        lora_adapter_dir: str = None,
        use_linear_baseline: bool = False,
        disable_lqa_decoder: bool = False,
        label_graph_prior: torch.Tensor = None,
        label_graph_prior_init_gate: float = 0.0
    ):
        """
        加载训练好的模型。
        
        Args:
            decoder_ckpt: Path to decoder checkpoint
            n_heads: Number of attention heads in decoder
            d_ff: FFN intermediate dimension in decoder
            num_layers: Number of decoder layers
            use_lora: Whether to use LoRA adapter for encoder
            lora_adapter_dir: Path to pre-trained LoRA adapter
            use_linear_baseline: If True, use LinearBaselineDecoder (ablation: w/o Label Query)
            disable_lqa_decoder: If True, skip label-to-sequence cross-attention
                while keeping label queries/self-attention (w/o LQA Decoder)
            label_graph_prior: Optional prior matrix used by graph-prior checkpoints
            label_graph_prior_init_gate: Initial gate value; checkpoint overrides it
        """
        # Encoder
        if self.encoder_type == 'esmc':
            if use_lora and lora_adapter_dir:
                self.encoder = ESMCLoRATrain(
                    model_path=self.hgf_encoder_dir,
                    safetensors_dir=lora_adapter_dir
                )
                logger.info(f"Loaded ESM-C LoRA adapter from {lora_adapter_dir}")
            else:
                self.encoder = ESMCEncoder(self.hgf_encoder_dir)
                logger.info("Using ESM-C 600M as frozen encoder")
        elif use_lora and lora_adapter_dir:
            self.encoder = ESM2LoRATrain(
                pretrained_model=self.hgf_encoder_dir,
                safetensors_dir=lora_adapter_dir
            )
            logger.info(f"Loaded ESM2 LoRA adapter from {lora_adapter_dir}")
        else:
            self.encoder = ESM2Encoder(self.hgf_encoder_dir)
        
        # Decoder
        if use_linear_baseline:
            self.decoder = LinearBaselineDecoder(
                d_model=self.encoder_hidden_size,
                num_labels=self.num_labels
            )
            logger.info("[Ablation] Using LinearBaselineDecoder (w/o Label Query)")
        else:
            self.decoder = LabelQueryDecoder(
                d_model=self.encoder_hidden_size,
                n_heads=n_heads,
                d_ff=d_ff,
                num_layers=num_layers,
                num_labels=self.num_labels,
                label_graph_prior=label_graph_prior,
                label_graph_prior_init_gate=label_graph_prior_init_gate,
                disable_lqa_decoder=disable_lqa_decoder,
            )
            if label_graph_prior is not None:
                logger.info("Using LabelQueryDecoder with label graph prior")
            else:
                logger.info("Using LabelQueryDecoder")
            if disable_lqa_decoder:
                logger.info("[Ablation] LQA Decoder disabled: skipping label-to-sequence cross-attention")
        
        # Load decoder weights
        state_dict = torch.load(decoder_ckpt, map_location=self.device)
        self.decoder.load_state_dict(state_dict)
        
        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()
        
        logger.info(f"Model loaded. Decoder from: {decoder_ckpt}")
    
    def predict_single(
        self,
        sequence: str,
        threshold: float = 0.5,
        return_probs: bool = False
    ) -> dict:
        """
        对单条蛋白质序列进行预测。
        
        Args:
            sequence: 蛋白质氨基酸序列
            threshold: 二分类阈值
            return_probs: 是否返回概率值
        
        Returns:
            预测结果字典
        """
        if self.encoder is None or self.decoder is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Tokenize
        tokenized = self.tokenizer(
            sequence,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_protein_len,
            truncation=True,
            return_attention_mask=True
        )
        
        input_ids = tokenized["input_ids"].to(self.device)
        mask = tokenized["attention_mask"].to(self.device)
        
        with torch.no_grad():
            enc_out = self.encoder(input_ids, mask)
            logits = self.decoder(enc_out, mask)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        
        threshold_arr = threshold_to_array(threshold)
        predictions = (probs >= threshold_arr).astype(int)
        
        result = {
            "sequence_length": len(sequence),
            "predictions": {TOXICITY_LABELS[i]: int(predictions[i]) for i in range(self.num_labels)},
            "predicted_toxicities": [TOXICITY_LABELS[i] for i in range(self.num_labels) if predictions[i] == 1]
        }
        
        if return_probs:
            result["probabilities"] = {TOXICITY_LABELS[i]: float(probs[i]) for i in range(self.num_labels)}
        
        return result
    
    def predict_batch(
        self,
        sequences: list,
        batch_size: int = 8,
        threshold: float = 0.5
    ) -> list:
        """
        批量预测多条序列。
        
        Args:
            sequences: 序列列表
            batch_size: 批次大小
            threshold: 二分类阈值
        
        Returns:
            预测结果列表
        """
        dataset = SingleSequenceDataset(sequences, self.tokenizer, self.max_protein_len)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                input_ids = batch["protein_input_ids"].to(self.device)
                mask = batch["protein_padding_mask"].to(self.device)
                
                enc_out = self.encoder(input_ids, mask)
                logits = self.decoder(enc_out, mask)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)
        
        all_probs = np.vstack(all_probs)
        threshold_arr = threshold_to_array(threshold)
        predictions = (all_probs >= threshold_arr).astype(int)
        
        results = []
        for i, seq in enumerate(sequences):
            result = {
                "sequence_length": len(seq),
                "predictions": {TOXICITY_LABELS[j]: int(predictions[i, j]) for j in range(self.num_labels)},
                "probabilities": {TOXICITY_LABELS[j]: float(all_probs[i, j]) for j in range(self.num_labels)},
                "predicted_toxicities": [TOXICITY_LABELS[j] for j in range(self.num_labels) if predictions[i, j] == 1]
            }
            results.append(result)
        
        return results
    
    def predict_csv(
        self,
        input_csv: str,
        output_csv: str,
        sequence_column: str = "sequence",
        batch_size: int = 8,
        threshold: float = 0.5
    ):
        """
        从CSV文件读取序列，预测后保存结果。
        
        Args:
            input_csv: 输入CSV路径（需包含sequence列）
            output_csv: 输出CSV路径
            sequence_column: 序列所在列名
            batch_size: 批次大小
            threshold: 二分类阈值
        """
        df = pd.read_csv(input_csv)
        sequences = df[sequence_column].tolist()
        
        logger.info(f"Loaded {len(sequences)} sequences from {input_csv}")
        
        results = self.predict_batch(sequences, batch_size, threshold)
        
        # 构建输出DataFrame
        output_data = []
        for i, res in enumerate(results):
            row = {"sequence": sequences[i]}
            row.update({f"pred_{k}": v for k, v in res["predictions"].items()})
            row.update({f"prob_{k}": v for k, v in res["probabilities"].items()})
            output_data.append(row)
        
        output_df = pd.DataFrame(output_data)
        output_dir = os.path.dirname(output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        output_df.to_csv(output_csv, index=False)
        logger.info(f"Predictions saved to {output_csv}")
    
    def predict_fasta(
        self,
        input_fasta: str,
        output_json: str,
        batch_size: int = 8,
        threshold: float = 0.5
    ):
        """
        从FASTA文件读取序列，预测后保存结果为JSON。
        
        Args:
            input_fasta: 输入FASTA文件路径
            output_json: 输出JSON路径
            batch_size: 批次大小
            threshold: 二分类阈值
        """
        sequences = []
        headers = []
        
        with open(input_fasta, 'r') as f:
            current_seq = []
            current_header = None
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        sequences.append("".join(current_seq))
                        headers.append(current_header)
                    current_header = line[1:]
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_seq:
                sequences.append("".join(current_seq))
                headers.append(current_header)
        
        logger.info(f"Loaded {len(sequences)} sequences from {input_fasta}")
        
        results = self.predict_batch(sequences, batch_size, threshold)
        
        # 添加header信息
        for i, res in enumerate(results):
            res["header"] = headers[i]
            res["sequence"] = sequences[i][:50] + "..." if len(sequences[i]) > 50 else sequences[i]
        
        output_dir = os.path.dirname(output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_json, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Predictions saved to {output_json}")


def main():
    parser = argparse.ArgumentParser(description="LabelQuery Model Inference")
    parser.add_argument("--decoder_ckpt", type=str, required=True, help="Path to decoder checkpoint")
    parser.add_argument("--sequence", type=str, default=None, help="Single sequence to predict")
    parser.add_argument("--input_csv", type=str, default=None, help="Input CSV file")
    parser.add_argument("--output_csv", type=str, default=None, help="Output CSV file")
    parser.add_argument("--input_fasta", type=str, default=None, help="Input FASTA file")
    parser.add_argument("--output_json", type=str, default=None, help="Output JSON file")
    parser.add_argument("--lora", action="store_true", help="Use LoRA adapter")
    parser.add_argument("--lora_adapter_dir", type=str, default=None)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--threshold_json",
        type=str,
        default=None,
        help="Optional per-label threshold JSON generated by search_label_thresholds.py",
    )
    parser.add_argument("--label_graph_prior_path", type=str, default=None,
                        help="Optional .npy label graph prior used by graph-prior decoder checkpoints")
    parser.add_argument("--label_graph_prior_init_gate", type=float, default=0.0,
                        help="Initial graph-prior gate value; checkpoint overrides it")
    # Ablation: replace Label Query Decoder with linear baseline
    parser.add_argument("--linear_baseline", action="store_true", help="[Ablation] Use LinearBaselineDecoder (w/o Label Query)")
    parser.add_argument("--disable_lqa_decoder", action="store_true",
                        help="[Ablation] Disable label-to-sequence cross-attention while keeping label queries/self-attention (w/o LQA Decoder)")
    # Encoder type selection
    parser.add_argument("--encoder_type", type=str, default="esm2", choices=["esm2", "esmc"],
                        help="Encoder backbone: 'esm2' (ESM2-650M, default) or 'esmc' (ESM-C 600M)")
    
    args = parser.parse_args()
    
    # Encoder path based on encoder type
    ENCODER_PATHS = {
        'esm2': 'data/models/pre-trained/ESM2/esm2_t33_650M_UR50D',
        'esmc': 'data/models/pre-trained/EvolutionaryScale/esmc-600m-2024-12',
    }
    ESM_PATH = ENCODER_PATHS[args.encoder_type]
    
    inferencer = LabelQueryInferencer(
        hgf_encoder_dir=ESM_PATH,
        encoder_type=args.encoder_type,
        max_protein_len=1280
    )

    label_graph_prior = None
    if args.label_graph_prior_path:
        label_graph_prior = load_label_graph_prior(args.label_graph_prior_path)
        logger.info(f"Loaded label graph prior from {args.label_graph_prior_path}")
    
    inferencer.load_model(
        decoder_ckpt=args.decoder_ckpt,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        use_lora=args.lora,
        lora_adapter_dir=args.lora_adapter_dir,
        use_linear_baseline=args.linear_baseline,
        disable_lqa_decoder=args.disable_lqa_decoder,
        label_graph_prior=label_graph_prior,
        label_graph_prior_init_gate=args.label_graph_prior_init_gate,
    )

    threshold = args.threshold
    if args.threshold_json:
        threshold = load_thresholds(args.threshold_json)
        logger.info(f"Loaded per-label thresholds from {args.threshold_json}")
    
    # 单条序列推理
    if args.sequence:
        result = inferencer.predict_single(args.sequence, threshold=threshold, return_probs=True)
        print(json.dumps(result, indent=2))
    
    # CSV批量推理
    elif args.input_csv and args.output_csv:
        inferencer.predict_csv(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            batch_size=args.batch_size,
            threshold=threshold
        )
    
    # FASTA批量推理
    elif args.input_fasta and args.output_json:
        inferencer.predict_fasta(
            input_fasta=args.input_fasta,
            output_json=args.output_json,
            batch_size=args.batch_size,
            threshold=threshold
        )
    
    else:
        print("Please provide either --sequence, --input_csv/--output_csv, or --input_fasta/--output_json")


if __name__ == "__main__":
    main()
