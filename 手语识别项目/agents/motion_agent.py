"""
Agent 2 — 运动轨迹分析 Agent

职责：对关键点时序序列做时间维度推理，识别运动模式。
内部复用 Bi-LSTM + Attention 架构，但专注输出运动模式类别而非最终手语词汇。

这是多 Agent 协作中负责"长链推理"的核心 Agent：
LSTM 跨 30 帧传递隐状态，形成对"起手→运动→收手"的全局理解。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config
from agents.base_agent import BaseAgent, AgentMessage, AgentResult

# 复用原单模型中的组件
from models.slr_model import SpatialFusion, AttentionLayer


class MotionLSTM(nn.Module):
    """运动模式时序编码器

    架构: SpatialFusion → Bi-LSTM × 2 → Attention → Motion Classifier
    与原 slr_model 的区别：输出运动模式类别 (50 类)，而非手语词汇 (250 类)。
    """
    def __init__(self):
        super().__init__()
        self.input_features = config.INPUT_FEATURES + 6

        self.spatial_fusion = SpatialFusion(
            in_features=self.input_features,
            out_features=128,
        )

        lstm_hidden = config.LSTM_HIDDEN_SIZE
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=config.LSTM_NUM_LAYERS,
            batch_first=True,
            dropout=config.LSTM_DROPOUT if config.LSTM_NUM_LAYERS > 1 else 0,
            bidirectional=config.LSTM_BIDIRECTIONAL,
        )

        lstm_output_size = lstm_hidden * (2 if config.LSTM_BIDIRECTIONAL else 1)

        self.attention = AttentionLayer(
            hidden_size=lstm_output_size,
            attention_size=config.ATTENTION_SIZE,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, config.MOTION_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.spatial_fusion(x)
        lstm_out, _ = self.lstm(x)
        context, attn_w = self.attention(lstm_out)
        logits = self.classifier(context)
        return logits, attn_w


class MotionAgent(BaseAgent):
    """运动轨迹分析 Agent

    输入: 关键点序列 (WINDOW_SIZE, 126)
    输出: 运动模式 label + 置信度

    运动模式示例:
      0=静止, 1=上推, 2=下拉, 3=左摆, 4=右摆,
      5=画圈, 6=画方, 7=抖动, 8=旋转, 9=握紧展开, ...
    """

    MOTION_LABELS = {
        0: "静止", 1: "上推", 2: "下拉", 3: "左摆", 4: "右摆",
        5: "画圈", 6: "画方", 7: "抖动", 8: "旋转", 9: "握紧展开",
        10: "展开握紧", 11: "前推", 12: "后拉", 13: "上升", 14: "下降",
        15: "招手", 16: "挥手", 17: "拍手", 18: "摩擦", 19: "指点",
        20: "画竖线", 21: "画横线", 22: "画十字", 23: "画勾", 24: "画叉",
        25: "双开", 26: "双合", 27: "交替", 28: "波浪", 29: "弹指",
        30: "敲击", 31: "抓取", 32: "放开", 33: "翻转", 34: "摇摆",
        35: "画三角", 36: "画心形", 37: "画之字", 38: "弹跳", 39: "滑动",
        40: "点击", 41: "双击", 42: "长按", 43: "拖拽", 44: "缩放",
        45: "旋转放大", 46: "旋转缩小", 47: "摇头", 48: "点头", 49: "耸肩",
    }

    def __init__(self):
        super().__init__(name="MotionAgent")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = MotionLSTM().to(self.device)
        self.model.eval()

        # 可选：从 HandShapeAgent 获取手形序列辅助判断
        self._hand_shape_sequence: list[int] = []

    def set_hand_shape_sequence(self, seq: list[tuple[int, float]]):
        """注入 HandShapeAgent 的手形序列（帧级辅助信息）"""
        self._hand_shape_sequence = [s[0] for s in seq]

    def _preprocess(self, sequence: np.ndarray) -> torch.Tensor:
        """序列预处理：归一化 + 手腕相对坐标 + 补充绝对坐标"""
        kps = sequence.astype(np.float32).copy()  # (T, 126)
        T = kps.shape[0]

        for h in range(2):
            base = h * 63
            wrist = kps[:, base:base+3]
            kps[:, base:base+63] -= wrist[:, np.newaxis, :]

        wrist_pos = np.zeros((T, 6), dtype=np.float32)
        for h in range(2):
            base = h * 63
            wrist_pos[:, h*3:(h+1)*3] = kps[:, base:base+3]

        kps = np.concatenate([kps, wrist_pos], axis=1)

        # 统一长度
        if T >= config.WINDOW_SIZE:
            kps = kps[:config.WINDOW_SIZE]
        else:
            pad = np.repeat(kps[-1:], config.WINDOW_SIZE - T, axis=0)
            kps = np.vstack([kps, pad])

        tensor = torch.from_numpy(kps).float().unsqueeze(0)
        return tensor.to(self.device)

    def process(self, message: AgentMessage) -> AgentResult:
        """处理关键点序列，返回运动模式识别结果

        message.data 应为 np.ndarray shape (T, 126)
        """
        sequence = message.data
        assert isinstance(sequence, np.ndarray) and sequence.shape[1] == 126, \
            f"MotionAgent 需要 (T, 126) 输入, 实际 {sequence.shape}"

        # 如果消息附带手形序列，注入
        if "hand_shape_seq" in message.metadata:
            self.set_hand_shape_sequence(message.metadata["hand_shape_seq"])

        with torch.no_grad():
            tensor = self._preprocess(sequence)
            logits, attn_weights = self.model(tensor)
            probs = F.softmax(logits, dim=-1)
            max_prob, pred_idx = torch.max(probs, dim=-1)

        confidence = max_prob.item()
        pred_label = self.MOTION_LABELS.get(pred_idx.item(), "未知")

        result = AgentResult(
            agent_name=self.name,
            label=pred_label,
            confidence=confidence,
            details={
                "pred_idx": pred_idx.item(),
                "attention_weights": attn_weights.cpu().numpy(),
                "probs": probs.cpu().numpy(),
            },
        )
        self._record(result)
        return result

    def reset(self):
        super().reset()
        self._hand_shape_sequence.clear()
