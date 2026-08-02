from typing import List
import numpy as np
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    jaccard_score,
)


def count_parameters(model):
    """For deep learning model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def subset_accuracy(y_true: np.ndarray | List[List[int]], y_pred: np.ndarray | List[List[int]]) -> float:
    """Multi-label subset accuracy (exact match ratio)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    exact_matches = np.all(y_true == y_pred, axis=1)
    return float(np.mean(exact_matches))


def multilabel_metrics(true_labels: np.ndarray, pred_labels: np.ndarray, round_bits=5) -> dict:
    hamming_loss_score = hamming_loss(true_labels, pred_labels)
    jaccard_score_score = jaccard_score(
        true_labels,
        pred_labels,
        average="samples",
        zero_division=0,
    )
    f1_scores = []
    for i in range(true_labels.shape[1]):
        f1_scores.append(f1_score(true_labels[:, i], pred_labels[:, i], zero_division=0))

    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    micro_f1 = f1_score(true_labels, pred_labels, average="micro", zero_division=0)

    return {
        "Hamming Accuracy": round(1 - hamming_loss_score, round_bits),
        "Jaccard Score"   : round(jaccard_score_score, round_bits),
        "Subset Accuracy" : round(subset_accuracy(true_labels, pred_labels), round_bits),
        "Macro F1"        : round(macro_f1, round_bits),
        "Micro F1"        : round(micro_f1, round_bits),
        "L1 F1 Score"     : round(f1_scores[0], round_bits),
        "L2 F1 Score"     : round(f1_scores[1], round_bits),
        "L3 F1 Score"     : round(f1_scores[2], round_bits),
        "L4 F1 Score"     : round(f1_scores[3], round_bits),
        "L5 F1 Score"     : round(f1_scores[4], round_bits),
        "L6 F1 Score"     : round(f1_scores[5], round_bits),
        "L7 F1 Score"     : round(f1_scores[6], round_bits),
        "L8 F1 Score"     : round(f1_scores[7], round_bits),
        "L9 F1 Score"     : round(f1_scores[8], round_bits),
        "L10 F1 Score"    : round(f1_scores[9], round_bits),
        "L11 F1 Score"    : round(f1_scores[10], round_bits)
    }
