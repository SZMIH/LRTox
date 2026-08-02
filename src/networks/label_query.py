"""
Label Query Transformer Decoder for Multi-label Protein Toxicity Prediction.

This module implements a Label Query Transformer that explicitly models
inter-label correlations through self-attention among learnable label queries.

Key innovations:
1. Learnable Label Query Embeddings: Each toxicity label has its own query vector
2. Label Self-Attention: Explicitly models label co-occurrence and mutual exclusion
3. Cross-Attention to Sequence: Each label independently attends to protein sequence
4. Extractable Label Correlation Matrix: For biological interpretability
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict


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


class LabelQueryDecoderLayer(nn.Module):
    """
    Single decoder layer with Label Self-Attention and Cross-Attention.
    
    Architecture:
        1. Label Self-Attention: Labels attend to each other
        2. Cross-Attention: Labels attend to protein sequence
        3. Feed-Forward Network
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        disable_cross_attention: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.disable_cross_attention = disable_cross_attention
        
        # Label Self-Attention (for modeling label correlations)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=n_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        # Cross-Attention (labels query the protein sequence)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=n_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        # Layer Normalization (Pre-LN style)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # Store attention weights for analysis
        self.last_self_attn_weights: Optional[torch.Tensor] = None
        self.last_cross_attn_weights: Optional[torch.Tensor] = None
    
    def forward(
        self, 
        label_queries: torch.Tensor,      # [B, num_labels, d_model]
        enc_output: torch.Tensor,         # [B, S, d_model]
        enc_mask: Optional[torch.Tensor] = None,  # [B, S]
        need_weights: bool = False,
        label_graph_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            label_queries: [B, num_labels, d_model] - Label query embeddings
            enc_output: [B, S, d_model] - Encoder output (protein sequence)
            enc_mask: [B, S] - Padding mask (1=valid, 0=pad)
            need_weights: Whether to store attention weights
            label_graph_attn_bias: Optional [num_labels, num_labels] additive
                bias injected into label self-attention logits.
        
        Returns:
            Updated label queries [B, num_labels, d_model]
        """
        # 1. Label Self-Attention
        x = self.norm1(label_queries)
        self_attn_out, self_attn_weights = self.self_attn(
            query=x, key=x, value=x, 
            attn_mask=label_graph_attn_bias,
            need_weights=need_weights, 
            average_attn_weights=True
        )
        if need_weights:
            self.last_self_attn_weights = self_attn_weights  # [B, num_labels, num_labels]
        x = label_queries + self.dropout(self_attn_out)
        
        # 2. Cross-Attention to protein sequence
        x2 = self.norm2(x)
        # key_padding_mask: True means the position should be masked (ignored)
        key_padding_mask = None
        if enc_mask is not None:
            key_padding_mask = ~enc_mask.bool()  # Convert 1=valid,0=pad to True=masked,False=valid
        
        if self.disable_cross_attention:
            if need_weights:
                self.last_cross_attn_weights = None
        else:
            cross_attn_out, cross_attn_weights = self.cross_attn(
                query=x2, key=enc_output, value=enc_output,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                average_attn_weights=True
            )
            if need_weights:
                self.last_cross_attn_weights = cross_attn_weights  # [B, num_labels, S]
            x = x + self.dropout(cross_attn_out)
        
        # 3. Feed-Forward Network
        x = x + self.dropout(self.ffn(self.norm3(x)))
        
        return x


class LabelQueryDecoder(nn.Module):
    """
    Label Query Transformer Decoder for multi-label protein toxicity prediction.
    
    Key Features:
    1. Learnable label query embeddings (one per toxicity class)
    2. Label self-attention for modeling inter-label correlations
    3. Cross-attention to protein sequence for feature extraction
    4. Per-label classification heads
    
    Usage:
        decoder = LabelQueryDecoder(d_model=640, n_heads=8, d_ff=1280, num_layers=3)
        logits = decoder(enc_output, enc_mask)  # [B, 11]
        
        # Extract label correlation matrix
        corr_matrix = decoder.get_label_correlation_matrix()  # [11, 11]
    """
    
    def __init__(
        self, 
        d_model: int,
        n_heads: int, 
        d_ff: int, 
        num_layers: int,
        num_labels: int = 11,
        dropout: float = 0.1,
        use_label_embedding_init: bool = False,
        label_embedding_tensor: Optional[torch.Tensor] = None,
        label_graph_prior: Optional[torch.Tensor] = None,
        label_graph_prior_init_gate: float = 0.0,
        disable_lqa_decoder: bool = False,
    ):
        """
        Args:
            d_model: Model hidden dimension (should match encoder output dim)
            n_heads: Number of attention heads
            d_ff: Feed-forward network intermediate dimension
            num_layers: Number of decoder layers
            num_labels: Number of toxicity labels (default: 11)
            dropout: Dropout probability
            use_label_embedding_init: If True, initialize label queries from external embeddings
            label_embedding_tensor: [num_labels, embed_dim] tensor for initialization
            label_graph_prior: Optional [num_labels, num_labels] matrix used as
                an additive bias in label self-attention. Positive values
                encourage attention; negative values discourage attention.
            label_graph_prior_init_gate: Initial value of the learnable scalar
                multiplying label_graph_prior.
            disable_lqa_decoder: If True, skip label-to-sequence cross-attention
                in each decoder layer for the w/o LQA Decoder ablation.
        """
        super().__init__()
        self.d_model = d_model
        self.num_labels = num_labels
        self.num_layers = num_layers
        self.use_label_graph_prior = label_graph_prior is not None
        self.disable_lqa_decoder = disable_lqa_decoder
        
        # Learnable Label Query Embeddings
        # Store projection layer as module attribute if dimension mismatch exists
        self.label_embedding_projection = None
        
        if use_label_embedding_init and label_embedding_tensor is not None:
            # Project external embeddings to d_model if needed
            embed_dim = label_embedding_tensor.size(-1)
            if embed_dim != d_model:
                # Keep projection layer as a persistent module for save/load
                self.label_embedding_projection = nn.Linear(embed_dim, d_model, bias=False)
                nn.init.xavier_uniform_(self.label_embedding_projection.weight)
                # Register the original embedding as a buffer (not trainable)
                self.register_buffer('_original_label_embedding', label_embedding_tensor.clone())
                # Initialize label_queries by projecting the external embeddings
                with torch.no_grad():
                    projected = self.label_embedding_projection(label_embedding_tensor)
                self.label_queries = nn.Parameter(projected)
            else:
                self.label_queries = nn.Parameter(label_embedding_tensor.clone())
        else:
            # Random initialization with Xavier uniform
            self.label_queries = nn.Parameter(torch.empty(num_labels, d_model))
            nn.init.xavier_uniform_(self.label_queries)
        
        # Stack of decoder layers
        self.layers = nn.ModuleList([
            LabelQueryDecoderLayer(
                d_model,
                n_heads,
                d_ff,
                dropout,
                disable_cross_attention=disable_lqa_decoder,
            )
            for _ in range(num_layers)
        ])

        # Optional fixed label-graph prior. The matrix is not persisted in
        # decoder state_dict so old checkpoints remain load-compatible; scripts
        # save/load the same prior explicitly for graph-prior experiments.
        if label_graph_prior is not None:
            if label_graph_prior.shape != (num_labels, num_labels):
                raise ValueError(
                    f"label_graph_prior must have shape ({num_labels}, {num_labels}), "
                    f"got {tuple(label_graph_prior.shape)}"
                )
            prior = label_graph_prior.float().clone()
            prior = torch.nan_to_num(prior, nan=0.0, posinf=0.0, neginf=0.0)
            prior.fill_diagonal_(0.0)
            self.register_buffer("label_graph_prior", prior, persistent=False)
            self.label_graph_prior_gate = nn.Parameter(torch.tensor(float(label_graph_prior_init_gate)))
        else:
            self.label_graph_prior = None
            self.register_parameter("label_graph_prior_gate", None)
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)
        
        # Per-label classification head: [d_model] -> [1]
        self.classifier = nn.Linear(d_model, 1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self, 
        enc_output: torch.Tensor,
        enc_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the Label Query Decoder.
        
        Args:
            enc_output: [B, S, d_model] - ESM2 encoder output
            enc_mask: [B, S] - Padding mask (1=valid token, 0=padding)
            need_weights: If True, store attention weights for later analysis
        
        Returns:
            logits: [B, num_labels] - Raw logits for each toxicity label
        """
        B = enc_output.size(0)
        
        # Expand label queries to batch dimension: [num_labels, d] -> [B, num_labels, d]
        x = self.label_queries.unsqueeze(0).expand(B, -1, -1)
        
        # Pass through decoder layers
        for layer in self.layers:
            label_graph_attn_bias = None
            if self.label_graph_prior is not None and self.label_graph_prior_gate is not None:
                label_graph_attn_bias = self.label_graph_prior.to(device=x.device, dtype=x.dtype)
                label_graph_attn_bias = self.label_graph_prior_gate.to(dtype=x.dtype) * label_graph_attn_bias
            x = layer(
                x,
                enc_output,
                enc_mask,
                need_weights=need_weights,
                label_graph_attn_bias=label_graph_attn_bias,
            )
        
        # Final normalization
        x = self.final_norm(x)  # [B, num_labels, d_model]
        
        # Classification: [B, num_labels, d_model] -> [B, num_labels, 1] -> [B, num_labels]
        logits = self.classifier(x).squeeze(-1)
        
        return logits
    
    def get_label_correlation_matrix(self, layer_idx: int = -1) -> Optional[torch.Tensor]:
        """
        Extract the label correlation matrix from self-attention weights.
        
        This matrix shows how each label attends to other labels,
        revealing potential co-occurrence or mutual exclusion patterns.
        
        Args:
            layer_idx: Which layer's attention to use (-1 for last layer)
        
        Returns:
            [num_labels, num_labels] correlation matrix, or None if weights not stored
        """
        layer = self.layers[layer_idx]
        if layer.last_self_attn_weights is not None:
            # Average over batch dimension
            return layer.last_self_attn_weights.mean(dim=0)  # [num_labels, num_labels]
        return None
    
    def get_label_sequence_attention(self, layer_idx: int = -1) -> Optional[torch.Tensor]:
        """
        Extract the label-to-sequence attention weights.
        
        This shows which sequence positions each label focuses on.
        
        Args:
            layer_idx: Which layer's attention to use (-1 for last layer)
        
        Returns:
            [B, num_labels, S] attention matrix, or None if weights not stored
        """
        layer = self.layers[layer_idx]
        return layer.last_cross_attn_weights
    
    def get_all_attention_weights(self) -> Dict[str, torch.Tensor]:
        """
        Get all attention weights from all layers.
        
        Returns:
            Dictionary with keys like 'layer_0_self_attn', 'layer_0_cross_attn', etc.
        """
        weights = {}
        for i, layer in enumerate(self.layers):
            if layer.last_self_attn_weights is not None:
                weights[f'layer_{i}_self_attn'] = layer.last_self_attn_weights
            if layer.last_cross_attn_weights is not None:
                weights[f'layer_{i}_cross_attn'] = layer.last_cross_attn_weights
        return weights


class LabelQueryDecoderWithPooledInit(nn.Module):
    """
    Variant of LabelQueryDecoder that initializes label queries from sequence pooling.
    
    Instead of purely learnable queries, this variant:
    1. Uses mean-pooled sequence representation as a base
    2. Adds learnable label-specific offsets
    
    This may help with training stability and faster convergence.
    """
    
    def __init__(
        self, 
        d_model: int, 
        n_heads: int, 
        d_ff: int, 
        num_layers: int,
        num_labels: int = 11,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_labels = num_labels
        
        # Learnable label-specific offsets
        self.label_offsets = nn.Parameter(torch.zeros(num_labels, d_model))
        nn.init.xavier_uniform_(self.label_offsets)
        
        # Projection to create label-specific queries from pooled representation
        self.query_projection = nn.Linear(d_model, num_labels * d_model)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            LabelQueryDecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)
    
    def forward(
        self, 
        enc_output: torch.Tensor, 
        enc_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False
    ) -> torch.Tensor:
        B, S, D = enc_output.shape
        
        # Global pooling as base representation
        if enc_mask is not None:
            pooled = masked_mean(enc_output, enc_mask)  # [B, d_model]
        else:
            pooled = enc_output.mean(dim=1)
        
        # Project to num_labels queries: [B, d_model] -> [B, num_labels * d_model]
        projected = self.query_projection(pooled)
        x = projected.view(B, self.num_labels, self.d_model)  # [B, num_labels, d_model]
        
        # Add label-specific offsets
        x = x + self.label_offsets.unsqueeze(0)
        
        # Pass through decoder layers
        for layer in self.layers:
            x = layer(x, enc_output, enc_mask, need_weights=need_weights)
        
        x = self.final_norm(x)
        logits = self.classifier(x).squeeze(-1)
        
        return logits


# Alias for backward compatibility
LabelQueryTransformer = LabelQueryDecoder
