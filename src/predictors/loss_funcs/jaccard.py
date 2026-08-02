import torch
import torch.nn as nn


class SoftJaccardLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        """
        可微 Jaccard (IoU) 损失函数，适用于多标签二分类任务。
        :param eps: 防止除以0的小常数
        """
        super(SoftJaccardLoss, self).__init__()
        self.eps = eps

    def forward(self, logits, targets):
        """
        :param logits: 模型输出，shape = [batch_size, num_labels]，未 sigmoid
        :param targets: 标签，shape = [batch_size, num_labels]，0/1
        :return: scalar 损失值
        """
        targets = targets.float()
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1) - intersection
        jaccard = intersection / (union + self.eps)
        return 1.0 - jaccard.mean()
