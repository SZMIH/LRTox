import torch
import torch.nn as nn
import torch.nn.functional as F
from src.networks.sequence_query import MultiHeadAttention


class RNNDecoder(nn.Module):
    def __init__(self, hidden_size, num_labels=12, rnn_type='gru', num_layers=1, dropout=0.1):
        """
        Args:
            hidden_size: encoder 输出的隐藏维度（同时也是 RNN 的输入维度）。
            num_labels: 标签数，1 + 11
            rnn_type: 使用的 RNN 类型，可选 'gru' 或 'lstm'。
            num_layers: RNN 层数。
            dropout: 多层 RNN 时各层之间的 dropout 概率。
        """
        super(RNNDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.num_labels = num_labels
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()

        # 使用 batch_first=True, 则输入 shape 为 [batch_size, seq_len, hidden_size]
        if self.rnn_type == 'gru':
            self.rnn = nn.GRU(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        elif self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        else:
            raise ValueError("Unsupported rnn_type: choose either 'gru' or 'lstm'")

        # 全连接层：将 RNN 的最终隐藏状态映射到 num_labels 输出
        self.fc = nn.Linear(hidden_size, num_labels)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.RReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_size * 2, hidden_size // 4),
            nn.RReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size // 4, num_labels)
        )

    def forward(self, encoder_outputs):
        """
        Args:
            encoder_outputs: Tensor, shape [batch_size, seq_len, hidden_size]
        Returns:
            probs: Tensor, shape [batch_size, num_labels],
                   每个元素都是一个独立标签的概率，范围在 (0,1) 内。
        """
        # 使用 RNN 处理 encoder 的输出序列
        rnn_out, hidden = self.rnn(encoder_outputs)

        # 获取最后一层的最后一个隐藏状态作为全局表示
        if self.rnn_type == 'gru':
            final_hidden = hidden[-1]  # shape: [batch_size, hidden_size]
        else:  # LSTM 返回 (h, c)
            final_hidden = hidden[0][-1]  # shape: [batch_size, hidden_size]

        # 映射到 num_labels，得到 logits
        logits = self.fc(final_hidden)  # shape: [batch_size, num_labels]
        return logits


class DecoderLayerAutoRegress(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(DecoderLayerAutoRegress, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.enc_dec_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, self_mask=None, enc_dec_mask=None):
        # Masked Self-Attention
        _x = x
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask=self_mask)))

        # Encoder-Decoder Attention
        _x = x
        x = self.norm2(x + self.dropout(self.enc_dec_attn(x, enc_output, enc_output, mask=enc_dec_mask)))

        # Feed-Forward Network
        _x = x
        x = self.norm3(x + self.dropout(self.ffn(x)))

        return x


class BasicTransformerDecoder(nn.Module):
    """自回归体系输出毒性标签解码器"""
    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers, protein_len, dropout=0.1):
        """
        :param vocab_size: 目标语言的词汇表大小，即目标语言中所有不同单词的数量。它决定了模型输出的维度，表示每个 token 的可能类别数。
        :param d_model: 每个 token 的嵌入向量的维度。这个参数决定了模型表示的能力，通常设置为 512、1024 等常见值。它也是模型中各个层（如自注意力和前馈网络）的隐藏层维度。
        :param n_heads: 自注意力机制中使用的多头注意力（Multi-Head Attention）中的头数。通常取值如 8 或 16，增加头数可以提升模型的表现能力，但会增加计算量。
        :param d_ff: 前馈神经网络（Feed-Forward Network）的中间层维度。这个值通常比 `d_model` 大一些，例如设置为 2048 或 4096。它决定了模型在经过前馈网络时的扩展能力。
        :param num_layers: Decoder 中的层数，表示模型堆叠的 DecoderLayer 的数量。常见的设置为 6 或 12 层，每层都包含自注意力和与 Encoder 交互的注意力层。
        :param dropout: Dropout 的概率，防止过拟合。一般设为 0.1 或 0.3，用于丢弃神经网络中一部分不重要的连接。该参数适用于各个层，包括自注意力和前馈网络中的 dropout。
        """
        super(BasicTransformerDecoder, self).__init__()

        # 1. 目标词汇表的嵌入层 (Embedding Layer)
        self.embedding = nn.Embedding(vocab_size, d_model)

        # 2. 位置嵌入层 (Positional Embedding Layer)
        self.pos_embedding = nn.Embedding(5000, d_model)  # 假设最多5000个位置

        # 3. Decoder 层 (由多个 DecoderLayer 组成)
        self.layers = nn.ModuleList([DecoderLayerAutoRegress(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])

        # 4. 输出层 (将 Decoder 输出映射到词汇表大小)
        self.fc_out = nn.Sequential(
            nn.Linear(d_model, protein_len),  # d_model=1280
            nn.RReLU(),
            nn.Linear(protein_len, d_model // 2),
            nn.RReLU(),
            nn.Linear(d_model // 2, vocab_size)
        )

        # 5. Dropout 层 (用于防止过拟合)
        self.dropout = nn.Dropout(dropout)

    def forward(self, target_ids, target_padding_mask, target_attn_mask, enc_output, enc_dec_mask):
        """
        :param target_ids: 目标序列的token ID，形状为 [batch_size, target_seq_len]
        :param target_padding_mask: 目标序列的padding mask，形状为 [batch_size, target_seq_len]
        :param enc_output: Encoder 的输出，形状为 [batch_size, source_seq_len, d_model]
        :param target_attn_mask: 目标序列的自注意力掩码 (Self-Attention Mask)三角矩阵，形状为 [batch_size, target_seq_len, target_seq_len]
        :param enc_dec_mask: 编码器-解码器掩码 (Encoder-Decoder Mask)，形状为 [batch_size, target_seq_len, source_seq_len]
        :return:
        """
        batch_size, target_len = target_ids.size()

        # Add embeddings
        positions = torch.arange(0, target_len).unsqueeze(0).expand(batch_size, target_len).to(target_ids.device)
        x = self.dropout(self.embedding(target_ids) + self.pos_embedding(positions))

        # 在训练阶段应用 Padding Mask
        if target_padding_mask is not None:
            x = x * target_padding_mask.unsqueeze(-1).float()  # 对填充位置进行屏蔽

        # Pass through Decoder layers
        for layer in self.layers:
            x = layer(x, enc_output, self_mask=target_attn_mask, enc_dec_mask=enc_dec_mask)

        # Output logits
        logits = self.fc_out(x)
        return logits  # [batch_size, target_seq_len, vocab_size]


class AttnDecoderRNN(nn.Module):
    def __init__(self, hidden_size, output_size, dropout_p=0.1, max_length=11):
        super(AttnDecoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dropout_p = dropout_p
        self.max_length = max_length

        self.embedding = nn.Embedding(self.output_size, self.hidden_size)
        self.attn = nn.Linear(self.hidden_size * 2, self.max_length)
        self.attn_combine = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.dropout = nn.Dropout(self.dropout_p)
        self.gru = nn.GRU(self.hidden_size, self.hidden_size)
        self.out = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, target_seq_input, hidden, encoder_outputs):
        embedded = self.embedding(target_seq_input).view(1, 1, -1)
        embedded = self.dropout(embedded)

        attn_weights = F.softmax(self.attn(torch.cat((embedded[0], hidden[0]), 1)), dim=1)
        attn_applied = torch.bmm(attn_weights.unsqueeze(0), encoder_outputs.unsqueeze(0))

        output = torch.cat((embedded[0], attn_applied[0]), 1)
        output = self.attn_combine(output).unsqueeze(0)

        output = F.relu(output)
        output, hidden_state = self.gru(output, hidden)

        output = F.log_softmax(self.out(output[0]), dim=1)
        return output, hidden_state, attn_weights


class MLPDecoder(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, output_dim=11):
        super(MLPDecoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, encoder_output):
        # 全局平均池化：压缩序列维度
        pooled = encoder_output.mean(dim=1)  # [batch_size, embed_dim]
        output = self.mlp(pooled)  # [batch_size, 11]
        return output
