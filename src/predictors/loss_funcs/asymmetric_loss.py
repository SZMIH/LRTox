import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for imbalanced multi-label classification.

    Reference behavior:
    - gamma_neg focuses learning away from easy negative labels.
    - gamma_pos is usually kept at 0 for rare-positive multi-label tasks.
    - clip raises negative probabilities slightly before log(), which reduces
      the impact of very easy negatives.
    """

    def __init__(
        self,
        gamma_neg=4.0,
        gamma_pos=0.0,
        clip=0.05,
        eps=1e-8,
        reduction="mean",
        label_smoothing=0.0,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets, label_indices=None):
        targets = targets.float()

        if label_indices is not None:
            label_indices = torch.as_tensor(label_indices, device=logits.device, dtype=torch.long)
            logits = logits.index_select(dim=1, index=label_indices)
            targets = targets.index_select(dim=1, index=label_indices)

        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        probs_pos = torch.sigmoid(logits)
        probs_neg = 1.0 - probs_pos

        if self.clip is not None and self.clip > 0:
            probs_neg = (probs_neg + self.clip).clamp(max=1.0)

        log_pos = torch.log(probs_pos.clamp(min=self.eps))
        log_neg = torch.log(probs_neg.clamp(min=self.eps))
        loss = targets * log_pos + (1.0 - targets) * log_neg

        pt = targets * probs_pos + (1.0 - targets) * probs_neg
        gamma = targets * self.gamma_pos + (1.0 - targets) * self.gamma_neg
        asymmetric_weight = torch.pow((1.0 - pt).clamp(min=0.0), gamma)
        loss = -loss * asymmetric_weight

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {self.reduction}")
