import torch
import torch.nn as nn
import torch.nn.functional as F
from .jaccard import SoftJaccardLoss


class CombinedBCESoftJaccardLoss(nn.Module):
    def __init__(self, bce_lambda=0.5, pos_weight=None, reduction='mean', eps=1e-6, label_smoothing=0.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction=reduction)
        self.jaccard = SoftJaccardLoss(eps=eps)
        self.bce_lambda = bce_lambda
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def bce_only(self, logits, targets, label_indices=None):
        """Compute the BCE component alone, including weighting and smoothing."""
        targets = targets.float()
        pos_weight = self.bce.pos_weight

        if label_indices is not None:
            label_indices = torch.as_tensor(label_indices, device=logits.device, dtype=torch.long)
            logits = logits.index_select(dim=1, index=label_indices)
            targets = targets.index_select(dim=1, index=label_indices)
            if pos_weight is not None:
                pos_weight = pos_weight.to(logits.device).index_select(dim=0, index=label_indices)

        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
            reduction=self.reduction,
        )
        return bce_loss

    def forward(self, logits, targets, label_indices=None):
        bce_loss = self.bce_only(logits, targets, label_indices=label_indices)

        if label_indices is not None:
            label_indices = torch.as_tensor(label_indices, device=logits.device, dtype=torch.long)
            logits = logits.index_select(dim=1, index=label_indices)
            targets = targets.float().index_select(dim=1, index=label_indices)

        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        return self.bce_lambda * bce_loss + (1 - self.bce_lambda) * self.jaccard(logits, targets)
