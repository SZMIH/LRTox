"""
Linear Baseline Decoder for Label Query Transformer Ablation Study.

This module provides a minimal linear decoder that replaces the full 
Label Query Transformer Decoder (self-attention + cross-attention) with 
a single linear layer: MeanPool → Linear(d_model, num_labels).

Purpose:
    Ablation experiment to verify the contribution of the Label Query mechanism
    (label self-attention for inter-label correlation modeling + cross-attention 
    for label-specific sequence feature extraction).

Interface:
    Maintains identical forward signature to LabelQueryDecoder:
        Input:  enc_output [B, S, d_model], enc_mask [B, S], need_weights (ignored)
        Output: logits [B, num_labels]
"""

import torch
import torch.nn as nn
from typing import Optional


def masked_mean(enc_output: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute masked mean pooling over sequence dimension.
    
    Args:
        enc_output: [B, S, d_model] - Encoder output
        mask: [B, S] - Padding mask (1 for valid, 0 for pad)
    
    Returns:
        [B, d_model] - Mean-pooled representation
    """
    masked = enc_output * mask.unsqueeze(-1)
    sum_vec = masked.sum(dim=1)
    lens = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return sum_vec / lens


class LinearBaselineDecoder(nn.Module):
    """
    Ablation baseline: replaces LabelQueryDecoder with a single linear layer.
    
    Architecture:
        Encoder Output [B, S, d_model]
              ↓
        Masked Mean Pooling
              ↓
           [B, d_model]
              ↓
        nn.Linear(d_model, num_labels)
              ↓
           [B, num_labels]  ← logits
    
    This decoder treats all labels independently and uses the same global 
    pooled representation for all label predictions. It removes:
        1. Learnable label query embeddings
        2. Label self-attention (inter-label correlation modeling)
        3. Cross-attention (label-specific sequence feature extraction)
    
    Usage:
        # Drop-in replacement for LabelQueryDecoder
        decoder = LinearBaselineDecoder(d_model=640, num_labels=11)
        logits = decoder(enc_output, enc_mask)  # [B, 11]
    """
    
    def __init__(
        self, 
        d_model: int,
        num_labels: int = 11,
        # 以下参数仅为保持与 LabelQueryDecoder 的接口兼容，实际不使用
        n_heads: int = None,
        d_ff: int = None,
        num_layers: int = None,
        dropout: float = 0.1,
        use_label_embedding_init: bool = False,
        label_embedding_tensor: Optional[torch.Tensor] = None
    ):
        """
        Args:
            d_model: Model hidden dimension (should match encoder output dim)
            num_labels: Number of toxicity labels (default: 11)
            n_heads: (Ignored) For interface compatibility with LabelQueryDecoder
            d_ff: (Ignored) For interface compatibility with LabelQueryDecoder
            num_layers: (Ignored) For interface compatibility with LabelQueryDecoder
            dropout: Dropout probability (applied before linear layer)
            use_label_embedding_init: (Ignored) For interface compatibility
            label_embedding_tensor: (Ignored) For interface compatibility
        """
        super().__init__()
        self.d_model = d_model
        self.num_labels = num_labels
        
        self.dropout = nn.Dropout(dropout)
        # 单层线性映射：d_model → num_labels
        self.classifier = nn.Linear(d_model, num_labels)
    
    def forward(
        self, 
        enc_output: torch.Tensor,
        enc_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the Linear Baseline Decoder.
        
        Args:
            enc_output: [B, S, d_model] - ESM2 encoder output
            enc_mask: [B, S] - Padding mask (1=valid token, 0=padding)
            need_weights: (Ignored) For interface compatibility
        
        Returns:
            logits: [B, num_labels] - Raw logits for each toxicity label
        """
        # 1. Mean pooling over sequence dimension
        if enc_mask is not None:
            x = masked_mean(enc_output, enc_mask)  # [B, d_model]
        else:
            x = enc_output.mean(dim=1)  # [B, d_model]
        
        # 2. Dropout + Linear classification
        x = self.dropout(x)
        logits = self.classifier(x)  # [B, num_labels]
        
        return logits
    
    # --- 以下方法为接口兼容占位，均返回 None ---
    
    def get_label_correlation_matrix(self, layer_idx: int = -1) -> None:
        """Not available in linear baseline (no label self-attention)."""
        return None
    
    def get_label_sequence_attention(self, layer_idx: int = -1) -> None:
        """Not available in linear baseline (no cross-attention)."""
        return None
    
    def get_all_attention_weights(self) -> dict:
        """Not available in linear baseline (no attention layers)."""
        return {}
