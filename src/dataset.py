import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


TOXICITY_LABELS = [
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
INTERNAL_LABEL_COLUMNS = [f"C{i}" for i in range(1, 12)]


def _resolve_label_columns(data: pd.DataFrame, csv_file: str) -> list[str]:
    if all(label in data.columns for label in TOXICITY_LABELS):
        return TOXICITY_LABELS
    if all(label in data.columns for label in INTERNAL_LABEL_COLUMNS):
        return INTERNAL_LABEL_COLUMNS
    raise ValueError(
        f"{csv_file} must contain either the 11 KW-* columns or C1-C11"
    )


class ProteinMultiLabelDataset(Dataset):
    """Tokenized protein sequences with the 11 LRTox binary targets."""

    def __init__(
        self,
        csv_file: str,
        max_protein_len: int,
        hgf_pretrained_model: str | None = None,
        tokenizer=None,
    ):
        self._data = pd.read_csv(csv_file)
        self._data.columns = self._data.columns.str.strip()

        if "sequence" not in self._data.columns:
            raise ValueError(f"Missing required 'sequence' column in {csv_file}")

        label_columns = _resolve_label_columns(self._data, csv_file)
        self.target_labels = TOXICITY_LABELS.copy()
        self._proteins = self._data["sequence"].astype(str).tolist()
        self._labels = self._data[label_columns].to_numpy(dtype=np.float32)
        self._max_length = max_protein_len
        self.protein_input_ids, self.protein_padding_mask = self._tokenize(
            hgf_pretrained_model,
            tokenizer,
        )

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        return {
            "protein_input_ids": self.protein_input_ids[idx],
            "protein_padding_mask": self.protein_padding_mask[idx],
            "labels": torch.tensor(self._labels[idx], dtype=torch.float32),
        }

    def _tokenize(self, hgf_pretrained_model=None, tokenizer=None):
        if tokenizer is None:
            if not hgf_pretrained_model:
                raise ValueError(
                    "hgf_pretrained_model is required when tokenizer is not provided"
                )
            tokenizer = AutoTokenizer.from_pretrained(hgf_pretrained_model)

        tokenized = tokenizer(
            self._proteins,
            return_tensors="pt",
            padding="max_length",
            max_length=self._max_length,
            truncation=True,
            return_attention_mask=True,
            add_special_tokens=True,
        )
        return tokenized["input_ids"], tokenized["attention_mask"]


class DatasetForCNNBaseline(Dataset):
    """One-hot sequence dataset used by the non-pretrained CNN baseline."""

    def __init__(self, csv_file: str, max_slen: int = 1024):
        data = pd.read_csv(csv_file)
        data.columns = data.columns.str.strip()

        if "sequence" not in data.columns:
            raise ValueError(f"Missing required 'sequence' column in {csv_file}")

        label_columns = _resolve_label_columns(data, csv_file)
        self.max_slen = max_slen
        self.seqs = data["sequence"].astype(str).tolist()
        self.labels = data[label_columns].to_numpy(dtype=np.float32)

    def _sequence_to_one_hot(self, sequence: str) -> np.ndarray:
        amino_acids = "ACDEFGHIKLMNPQRSTVWYX"
        aa_to_idx = {aa: idx for idx, aa in enumerate(amino_acids)}
        one_hot = np.zeros((self.max_slen, len(amino_acids)), dtype=np.float32)

        for position, residue in enumerate(sequence[: self.max_slen]):
            residue_index = aa_to_idx.get(residue)
            if residue_index is not None:
                one_hot[position, residue_index] = 1.0

        return one_hot

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)

        one_hot = self._sequence_to_one_hot(self.seqs[idx])
        return {
            "sample": torch.tensor(one_hot.T, dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }
