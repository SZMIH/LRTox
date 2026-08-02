import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBaseline(nn.Module):
    """
    CNN神经网络基线模型（轻量版，用于消融实验）
    
    设计原则：
      - 使用3层轻量卷积提取局部序列模式
      - 通道数适度提升 (32 -> 64 -> 128)，避免过强欠拟合
      - 仍不使用 BatchNorm / 残差结构，保持 baseline 简洁
      - 总参数量约 4.1 万，远低于 LQT 系列模型
    
    输入: one-hot编码矩阵，形状 (batch_size, 21, max_slen)
         其中 21 = 20种标准氨基酸 + X
    输出: 长度为11的logits向量
    """

    def __init__(self, input_channels=21, num_labels=11, dropout_rate=0.3):
        """
        初始化简化版CNN模型

        Args:
            input_channels (int): 输入的特征维度（one-hot编码列数，默认21）
            num_labels (int): 输出标签数（默认11）
            dropout_rate (float): dropout比率，默认0.3
        """
        super(CNNBaseline, self).__init__()

        # 第一层卷积：较大 kernel 捕获局部 motif
        self.conv1 = nn.Conv1d(in_channels=input_channels,
                              out_channels=32,
                              kernel_size=7,
                              padding=3)

        # 第二层卷积：继续扩大通道，保留局部上下文
        self.conv2 = nn.Conv1d(in_channels=32,
                              out_channels=64,
                              kernel_size=5,
                              padding=2)

        # 第三层卷积：提升表示能力，但仍保持轻量
        self.conv3 = nn.Conv1d(in_channels=64,
                              out_channels=128,
                              kernel_size=3,
                              padding=1)

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # 单层全连接输出
        self.fc = nn.Linear(128, num_labels)

        # Dropout层
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        """
        前向传播

        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, 21, max_slen)

        Returns:
            torch.Tensor: 输出logits，形状为 (batch_size, num_labels)
        """
        # 第一层卷积 + ReLU + 最大池化
        x = F.relu(self.conv1(x))
        x = F.max_pool1d(x, kernel_size=4)

        # 第二层卷积 + ReLU + 最大池化
        x = F.relu(self.conv2(x))
        x = F.max_pool1d(x, kernel_size=4)

        # 第三层卷积 + ReLU + 最大池化
        x = F.relu(self.conv3(x))
        x = F.max_pool1d(x, kernel_size=2)

        # 全局平均池化
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)  # 展平为 (batch_size, 128)

        # Dropout + 输出层
        x = self.dropout(x)
        logits = self.fc(x)

        return logits


def create_model(input_channels=21, num_labels=11, dropout_rate=0.3):
    """
    创建CNN基线模型的便捷函数

    Args:
        input_channels (int): 输入的特征维度
        num_labels (int): 输出标签数
        dropout_rate (float): dropout比率

    Returns:
        CNNBaseline: CNN模型实例
    """
    model = CNNBaseline(
        input_channels=input_channels,
        num_labels=num_labels,
        dropout_rate=dropout_rate
    )
    return model


# 示例使用方法 & 参数量验证
if __name__ == "__main__":
    # 氨基酸特征维度为21（20种标准氨基酸 + X）
    input_channels = 21
    batch_size = 32
    sequence_length = 1024

    # 创建模型
    model = create_model(input_channels=input_channels, dropout_rate=0.3)

    # 打印模型结构
    print("CNN基线模型结构 (轻量三层卷积版):")
    print(model)

    # 创建示例输入数据 (batch_size, channels, sequence_length)
    sample_input = torch.randn(batch_size, input_channels, sequence_length)

    # 前向传播测试
    with torch.no_grad():
        output = model(sample_input)
        print(f"\n输入形状: {sample_input.shape}")
        print(f"输出形状: {output.shape}")
        print(f"输出logits示例: {output[0]}")

    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")


def get_model_summary(model, input_shape=(21, 2000)):
    """
    获取模型摘要信息

    Args:
        model: 模型实例
        input_shape: 输入形状 (channels, sequence_length)

    Returns:
        dict: 包含模型信息的字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 测试前向传播
    test_input = torch.randn(1, *input_shape)
    with torch.no_grad():
        test_output = model(test_input)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "input_shape": input_shape,
        "output_shape": test_output.shape[1:],  # 去掉batch维度
        "model_name": "CNNBaseline"
    }
