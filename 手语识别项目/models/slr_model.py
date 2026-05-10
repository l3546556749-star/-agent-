"""
时序手语识别模型 — Bi-LSTM + Attention

架构设计:
  1×1 Conv (空间融合) → Bi-LSTM × 2 (时序建模) → Attention (关键帧聚焦) → FC → Softmax

这是整个系统的长链推理核心：LSTM 维护跨帧隐状态，Attention 动态分配帧级权重，
实现对"起手→运动→收手"完整动作序列的全局理解。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config


class SpatialFusion(nn.Module):
    """空间特征融合层

    将 132 维输入 (126 关键点 + 6 手腕绝对坐标) 投影到 LSTM 隐空间。
    使用 1×1 Conv（等价于逐帧全连接层）实现空间维度上的特征融合。
    """

    def __init__(self, in_features: int, out_features: int = 128):
        super().__init__()
        self.conv = nn.Conv1d(in_features, out_features, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D_in) → (B, T, D_out)"""
        x = x.transpose(1, 2)       # (B, D_in, T)
        x = self.conv(x)            # (B, D_out, T)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)       # (B, T, D_out)
        return x


class AttentionLayer(nn.Module):
    """时间维度注意力层

    对 Bi-LSTM 输出的各帧隐状态分配不同的注意力权重，
    使模型自动聚焦于动作关键帧（如手形最清晰的峰值帧），抑制过渡帧的噪声。

    这是长链推理中的重要环节：Attention 解决了"序列中哪些时刻最具有判别性"的问题。
    """

    def __init__(self, hidden_size: int, attention_size: int = 128):
        super().__init__()
        self.W = nn.Linear(hidden_size, attention_size, bias=False)
        self.v = nn.Linear(attention_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, hidden_size)

        Returns:
            context:   (B, hidden_size)  加权求和后的上下文向量
            weights:   (B, T)            注意力权重 (可视化用)
        """
        # 计算注意力分数
        energy = torch.tanh(self.W(x))          # (B, T, attention_size)
        scores = self.v(energy).squeeze(-1)     # (B, T)

        # Softmax 归一化
        weights = F.softmax(scores, dim=1)      # (B, T)

        # 加权求和
        context = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (B, hidden_size)

        return context, weights


class SignLanguageRecognitionModel(nn.Module):
    """手语识别模型 — Bi-LSTM + Attention

    完整前向路径:
        输入 (B, T, 132)
        → SpatialFusion (1×1 Conv)        # 空间特征融合
        → Bi-LSTM × 2                     # 时序建模（长链推理核心）
        → Attention                        # 关键帧聚焦
        → FC + Dropout                     # 分类头
        → Softmax                          # 输出概率分布

    其中 T = WINDOW_SIZE，默认 30 帧（约 1 秒）。
    """

    def __init__(self):
        super().__init__()

        # 输入特征维度: 126 关键点 + 6 手腕绝对坐标 = 132
        self.input_features = config.INPUT_FEATURES + 6  # 132

        # 空间特征融合
        self.spatial_fusion = SpatialFusion(
            in_features=self.input_features,
            out_features=128,
        )

        # Bi-LSTM 时序建模
        lstm_hidden = config.LSTM_HIDDEN_SIZE
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=config.LSTM_NUM_LAYERS,
            batch_first=True,
            dropout=config.LSTM_DROPOUT if config.LSTM_NUM_LAYERS > 1 else 0,
            bidirectional=config.LSTM_BIDIRECTIONAL,
        )

        # 双向 LSTM 输出维度是 hidden_size * 2
        lstm_output_size = lstm_hidden * (2 if config.LSTM_BIDIRECTIONAL else 1)

        # 时间注意力层
        self.attention = AttentionLayer(
            hidden_size=lstm_output_size,
            attention_size=config.ATTENTION_SIZE,
        )

        # 分类头
        classifier_input = lstm_output_size
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, config.NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            x: (B, T, D)  关键点序列批次

        Returns:
            logits:  (B, num_classes)  未归一化的类别分数
            attn_w:  (B, T)            注意力权重（用于可视化分析）
        """
        # 1) 空间特征融合
        x = self.spatial_fusion(x)  # (B, T, 128)

        # 2) Bi-LSTM 时序建模
        lstm_out, _ = self.lstm(x)  # (B, T, lstm_output_size)

        # 3) 时间注意力
        context, attn_weights = self.attention(lstm_out)  # (B, lstm_output_size), (B, T)

        # 4) 分类
        logits = self.classifier(context)  # (B, num_classes)

        return logits, attn_weights

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """推理接口：返回概率分布、预测类别、置信度

        Args:
            x: (B, T, D)  或 (T, D)  关键点序列

        Returns:
            probs:    (B, num_classes)  概率分布
            preds:    (B,)              预测类别索引
            confs:    (B,)              预测置信度
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, T, D)

        logits, _ = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        probs, preds = torch.max(probs, dim=-1)

        return probs, preds

    def compute_feature_map(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """计算中间特征图（用于调试和可视化分析）

        Returns:
            dict 包含各层的输出
        """
        features = {}

        x_fused = self.spatial_fusion(x)
        features["spatial_fused"] = x_fused

        lstm_out, _ = self.lstm(x_fused)
        features["lstm_out"] = lstm_out

        context, attn_weights = self.attention(lstm_out)
        features["context"] = context
        features["attention_weights"] = attn_weights

        logits = self.classifier(context)
        features["logits"] = logits

        return features
