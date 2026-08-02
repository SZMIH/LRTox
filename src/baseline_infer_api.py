"""
LRTox CNN Baseline 推理 API。

支持：
1. 单条蛋白质序列推理
2. 批量 CSV 文件推理
3. FASTA 文件推理
"""

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.networks.baseline import CNNBaseline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("CNNBaselineInference")


TOXICITY_LABELS = [
    "KW-0528", "KW-1199", "KW-1213", "KW-0872", "KW-0123",
    "KW-1217", "KW-1216", "KW-1061", "KW-0260", "KW-0959", "KW-1255",
]


class SingleSequenceOneHotDataset(Dataset):
    def __init__(self, sequences: list[str], max_len: int):
        self.sequences = sequences
        self.max_len = max_len
        self.amino_acids = "ACDEFGHIKLMNPQRSTVWYX"
        self.aa_to_idx = {aa: idx for idx, aa in enumerate(self.amino_acids)}

    def __len__(self):
        return len(self.sequences)

    def _seq_to_onehot(self, sequence: str) -> torch.Tensor:
        if len(sequence) > self.max_len:
            sequence = sequence[:self.max_len]

        onehot = np.zeros((self.max_len, 21), dtype=np.float32)
        for i, aa in enumerate(sequence):
            if aa in self.aa_to_idx:
                onehot[i, self.aa_to_idx[aa]] = 1.0
        return torch.tensor(onehot.T, dtype=torch.float32)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        return {
            "sample": self._seq_to_onehot(sequence),
        }


class BaselineInferencer:
    def __init__(
        self,
        max_protein_len: int = 1024,
        num_labels: int = 11,
        device: str = None,
    ):
        self.max_protein_len = max_protein_len
        self.num_labels = num_labels
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.model = None
        logger.info(f"Initialized BaselineInferencer on {self.device}")

    def load_model(self, decoder_ckpt: str, input_channels: int = 21, dropout_rate: float = 0.3):
        self.model = CNNBaseline(
            input_channels=input_channels,
            num_labels=self.num_labels,
            dropout_rate=dropout_rate,
        )
        state_dict = torch.load(decoder_ckpt, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()
        logger.info(f"Model loaded from: {decoder_ckpt}")

    def predict_single(self, sequence: str, threshold: float = 0.5, return_probs: bool = False) -> dict:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        dataset = SingleSequenceOneHotDataset([sequence], self.max_protein_len)
        batch = dataset[0]["sample"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        predictions = (probs >= threshold).astype(int)
        result = {
            "sequence_length": len(sequence),
            "predictions": {TOXICITY_LABELS[i]: int(predictions[i]) for i in range(self.num_labels)},
            "predicted_toxicities": [TOXICITY_LABELS[i] for i in range(self.num_labels) if predictions[i] == 1],
        }
        if return_probs:
            result["probabilities"] = {TOXICITY_LABELS[i]: float(probs[i]) for i in range(self.num_labels)}
        return result

    def predict_batch(self, sequences: list[str], batch_size: int = 8, threshold: float = 0.5) -> list[dict]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        dataset = SingleSequenceOneHotDataset(sequences, self.max_protein_len)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_probs = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                samples = batch["sample"].to(self.device)
                logits = self.model(samples)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)

        all_probs = np.vstack(all_probs)
        predictions = (all_probs >= threshold).astype(int)

        results = []
        for i, seq in enumerate(sequences):
            results.append(
                {
                    "sequence_length": len(seq),
                    "predictions": {TOXICITY_LABELS[j]: int(predictions[i, j]) for j in range(self.num_labels)},
                    "probabilities": {TOXICITY_LABELS[j]: float(all_probs[i, j]) for j in range(self.num_labels)},
                    "predicted_toxicities": [
                        TOXICITY_LABELS[j] for j in range(self.num_labels) if predictions[i, j] == 1
                    ],
                }
            )
        return results

    def predict_csv(
        self,
        input_csv: str,
        output_csv: str,
        sequence_column: str = "sequence",
        batch_size: int = 8,
        threshold: float = 0.5,
    ):
        df = pd.read_csv(input_csv)
        sequences = df[sequence_column].tolist()
        logger.info(f"Loaded {len(sequences)} sequences from {input_csv}")

        results = self.predict_batch(sequences, batch_size, threshold)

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
        threshold: float = 0.5,
    ):
        sequences = []
        headers = []

        with open(input_fasta, "r") as f:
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
        for i, res in enumerate(results):
            res["header"] = headers[i]
            res["sequence"] = sequences[i][:50] + "..." if len(sequences[i]) > 50 else sequences[i]

        output_dir = os.path.dirname(output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Predictions saved to {output_json}")


def main():
    parser = argparse.ArgumentParser(description="LRTox CNN Baseline Inference")
    parser.add_argument("--decoder_ckpt", type=str, required=True, help="Path to decoder checkpoint")
    parser.add_argument("--sequence", type=str, default=None, help="Single sequence to predict")
    parser.add_argument("--input_csv", type=str, default=None, help="Input CSV file")
    parser.add_argument("--output_csv", type=str, default=None, help="Output CSV file")
    parser.add_argument("--input_fasta", type=str, default=None, help="Input FASTA file")
    parser.add_argument("--output_json", type=str, default=None, help="Output JSON file")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max_protein_len", type=int, default=1024)
    parser.add_argument("--dropout_rate", type=float, default=0.3, help="Dropout rate used in model definition")
    parser.add_argument("--device", type=str, default=None, help="Inference device. Defaults to cuda > mps > cpu.")
    args = parser.parse_args()

    inferencer = BaselineInferencer(
        max_protein_len=args.max_protein_len,
        device=args.device,
    )
    inferencer.load_model(
        decoder_ckpt=args.decoder_ckpt,
        dropout_rate=args.dropout_rate,
    )

    if args.sequence:
        result = inferencer.predict_single(args.sequence, threshold=args.threshold, return_probs=True)
        print(json.dumps(result, indent=2))
    elif args.input_csv and args.output_csv:
        inferencer.predict_csv(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            batch_size=args.batch_size,
            threshold=args.threshold,
        )
    elif args.input_fasta and args.output_json:
        inferencer.predict_fasta(
            input_fasta=args.input_fasta,
            output_json=args.output_json,
            batch_size=args.batch_size,
            threshold=args.threshold,
        )
    else:
        print("Please provide either --sequence, --input_csv/--output_csv, or --input_fasta/--output_json")


if __name__ == "__main__":
    main()
