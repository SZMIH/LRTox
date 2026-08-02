import math
import torch
import torch.nn as nn


def masked_mean(enc_output, mask):
    """
    :param enc_output: [B, S, d_model]
    :param mask: [B, S]
    :return:
    """
    masked = enc_output * mask.unsqueeze(-1) # 置 0 于 pad
    sum_vec = masked.sum(dim=1)              # [B, d_model]
    lens = mask.sum(dim=1, keepdim=True)     # [B, 1]
    return sum_vec / lens.clamp_min(1)       # 防 0 除


class MultiHeadAttention(nn.Module):
    """Decoder 模块的子层实现"""
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.query = nn.Linear(d_model, d_model)
        self.key   = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.fc    = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, mask: torch.Tensor=None):
        batch_size = query.size(0)

        # Linear projections
        Q = self.query(query).contiguous().view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.key(key).contiguous().view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.value(value).contiguous().view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention, [B, n_heads, 1, S] for seqQ decoder
        # scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # faster
        if mask is not None:
            if mask.dim() == 2:  # [B, S], for seqQ decoder
                # Key masking
                mask = mask.unsqueeze(1).unsqueeze(1)  # [B, n_heads, S, S]
            else:
                raise ValueError("mask must be 2-dimensional")

            scores.masked_fill_(mask == 0, float('-inf'))  # Inplace operation

        # attention: [B, n_heads, 1, S]
        attention = torch.softmax(scores, dim=-1)

        # Compute the output
        out = torch.matmul(attention, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)  # [B, label_num, d_model], no mask: [B, 1, d_model]
        return self.fc(out)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.enc_dec_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, enc_dec_mask=None):
        # Pre-norm
        x = self.norm1(x)
        attn_out = self.enc_dec_attn(x, enc_output, enc_output, enc_dec_mask)
        x = x + self.dropout(attn_out)

        x = self.norm2(x)
        ffn_out = self.ffn(x)
        x = x + self.dropout(ffn_out)
        return x


class SequenceQueryDecoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, num_layers, protein_len, num_labels=11, dropout=0.1):
        """
        :param d_model: 模型隐藏维度。
        :param n_heads: 多头注意力头数。
        :param d_ff: 前馈网络中间层维度。
        :param num_layers: Decoder 层数。
        :param num_labels: 预测的标签数（这里是 11）。
        :param dropout: Dropout 概率。
        """
        super(SequenceQueryDecoder, self).__init__()
        self.num_labels = num_labels

        # 多层 Transformer Decoder 层
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            self.dropout,
            nn.Linear(d_model * 2, protein_len),
            nn.ReLU(),
            self.dropout,
            nn.Linear(protein_len, self.num_labels)
        )

    def forward(self, enc_output, enc_dec_mask=None):
        """
        :param enc_output: Encoder 的输出，形状为 [B, seq_len, d_model]
        :param enc_dec_mask: [B, seq_len]
        :return: logits, [B, num_labels]
        """
        # x: [B, seq_len, d_model] -> [B, d_model]
        if enc_dec_mask is None:
            x = enc_output.mean(dim=1)
        else:
            x = masked_mean(enc_output, enc_dec_mask)

        x = x.unsqueeze(1)  # [B, 1, d_model]

        for layer in self.layers:
            x = layer(x, enc_output, enc_dec_mask)

        # 4. squeeze 掉查询维度，恢复为 [B, d_model]
        x = x.squeeze(1)

        logits = self.fc_out(x)
        return logits


class NoPseudoCrossAttnDecoder(nn.Module):
    """
    消融实验用的Decoder，移除了伪交叉注意力机制，只使用普通的FNN
    """
    def __init__(self, d_model, num_labels=11):
        """
        :param d_model: 模型隐藏维度
        :param num_labels: 预测的标签数（这里是 11）
        :param dropout: Dropout 概率
        """
        super(NoPseudoCrossAttnDecoder, self).__init__()
        self.num_labels = num_labels

        self.fnn = nn.Linear(d_model, num_labels)

    def forward(self, enc_output, enc_dec_mask=None):
        """
        :param enc_output: Encoder 的输出，形状为 [B, seq_len, d_model]
        :param enc_dec_mask: [B, seq_len] 掩码（可选）
        :return: logits, [B, num_labels]
        """
        # 使用masked_mean或普通mean来聚合序列信息
        if enc_dec_mask is None:
            # 如果没有掩码，直接对序列长度维度求均值
            x = enc_output.mean(dim=1)  # [B, seq_len, d_model] -> [B, d_model]
        else:
            # 如果有掩码，使用masked_mean函数
            x = masked_mean(enc_output, enc_dec_mask)  # [B, d_model]

        # 通过FNN得到最终的logits
        logits = self.fnn(x)  # [B, d_model] -> [B, num_labels]

        return logits
