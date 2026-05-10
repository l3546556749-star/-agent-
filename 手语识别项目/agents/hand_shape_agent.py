"""
Agent 1 — 手形识别 Agent

职责：对单帧关键点做空间推理，识别手形基元。
每个 Agent 独立维护一个小型分类模型，专注解决单一子问题。

这是多 Agent 协作的第一环：输出结果作为 Motion Agent 的辅助输入。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config
from agents.base_agent import BaseAgent, AgentMessage, AgentResult


class HandShapeNet(nn.Module):
    """轻量手形分类网络

    针对单帧 126 维关键点输入，输出 30 类手形基元概率。
    仅含 3 层全连接，计算量 < 0.1ms，适合实时逐帧推理。
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.HAND_SHAPE_FEATURES, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, config.HAND_SHAPE_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HandShapeAgent(BaseAgent):
    """手形识别 Agent

    输入: 单帧关键点 (126,)
    输出: 手形基元 label + 置信度

    手形基元示例:
      0=握拳, 1=五指张开, 2=食指指, 3=OK 手势,
      4=拇指竖起, 5=心形, 6=剪刀手, ...
    """

    # 手形基元 → 中文描述映射
    SHAPE_LABELS = {
        0: "握拳", 1: "五指张开", 2: "食指指", 3: "OK",
        4: "拇指竖起", 5: "心形", 6: "剪刀手", 7: "六",
        8: "八", 9: "拇指小指", 10: "三", 11: "四",
        12: "拇指食指捏", 13: "拇指中指捏", 14: "拇指无名指捏",
        15: "摊掌", 16: "弯食指", 17: "弯中指", 18: "弯无名指",
        19: "弯小指", 20: "拇指横摆", 21: "食指中指并拢",
        22: "五指收拢", 23: "爪形", 24: "比枪", 25: "拇指食指张开",
        26: "V 形", 27: "交叉手", 28: "握拳拇指上", 29: "其他",
    }

    def __init__(self):
        super().__init__(name="HandShapeAgent")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 初始化模型（实际使用时加载预训练权重）
        self.model = HandShapeNet().to(self.device)
        self.model.eval()

        # 缓存最近几帧的手形结果，供 Motion Agent 参考
        self._frame_buffer: list[tuple[int, float]] = []  # [(label, conf), ...]

    def _preprocess(self, keypoints: np.ndarray) -> torch.Tensor:
        """单帧预处理：标准化 + 转 tensor"""
        kps = keypoints.astype(np.float32).copy()

        # 以手腕(索引0,63)为原点做相对坐标
        for h in range(2):
            base = h * 63
            kps[base:base+3] = 0  # 手腕置零
            kps[base+3:base+63] -= kps[base:base+3]  # 相对坐标

        tensor = torch.from_numpy(kps).float().unsqueeze(0)  # (1, 126)
        return tensor.to(self.device)

    def process(self, message: AgentMessage) -> AgentResult:
        """处理单帧关键点，返回手形识别结果

        message.data 应为 np.ndarray shape (126,)
        """
        keypoints = message.data
        assert isinstance(keypoints, np.ndarray) and keypoints.shape == (126,), \
            f"HandShapeAgent 需要 (126,) 输入, 实际 {keypoints.shape}"

        with torch.no_grad():
            tensor = self._preprocess(keypoints)
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=-1)
            max_prob, pred_idx = torch.max(probs, dim=-1)

        confidence = max_prob.item()
        pred_label = self.SHAPE_LABELS.get(pred_idx.item(), "未知")

        # 缓存
        self._frame_buffer.append((pred_idx.item(), confidence))
        if len(self._frame_buffer) > config.WINDOW_SIZE:
            self._frame_buffer.pop(0)

        result = AgentResult(
            agent_name=self.name,
            label=pred_label,
            confidence=confidence,
            details={
                "pred_idx": pred_idx.item(),
                "probs": probs.cpu().numpy(),
            },
        )
        self._record(result)
        return result

    def get_buffer(self) -> list[tuple[int, float]]:
        """返回手形缓存序列（供 Motion Agent 融合使用）"""
        return self._frame_buffer.copy()

    def reset(self):
        super().reset()
        self._frame_buffer.clear()
