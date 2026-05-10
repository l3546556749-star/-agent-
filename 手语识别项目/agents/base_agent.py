"""
Agent 基类 — 所有 Agent 的抽象接口

每个 Agent 是独立运行的推理单元，拥有专属模型和职责。
Agent 之间不直接调用，而是通过 MessageBus 交换结果。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class AgentResult:
    """Agent 的标准输出结构

    Attributes:
        agent_name:  来源 Agent 名称
        label:       预测标签
        confidence:  置信度 [0, 1]
        details:     详细输出（概率分布、中间特征等，用于调试）
        success:     是否成功
    """
    agent_name: str
    label: str = ""
    confidence: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    success: bool = True


@dataclass
class AgentMessage:
    """Agent 间交换的消息

    Attributes:
        sender:   发送方名称
        receiver: 接收方名称（"*" 表示广播）
        data:     消息载荷（如关键点序列）
        metadata: 附加元数据（时间戳、帧号等）
    """
    sender: str
    receiver: str = "*"
    data: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Agent 抽象基类

    所有具体的 Agent 需实现:
      - process() — 核心推理逻辑
      - reset()   — 重置内部状态
    """

    def __init__(self, name: str):
        self.name = name
        self._result_history: list[AgentResult] = []

    @abstractmethod
    def process(self, message: AgentMessage) -> AgentResult:
        """处理输入消息，返回推理结果"""
        ...

    def reset(self):
        """重置 Agent 内部状态（历史记录等）"""
        self._result_history.clear()

    def get_history(self, n: int = 5) -> list[AgentResult]:
        """获取最近 n 条推理历史"""
        return self._result_history[-n:]

    def _record(self, result: AgentResult):
        """记录本次推理结果到历史"""
        self._result_history.append(result)
        # 最多保留 100 条
        if len(self._result_history) > 100:
            self._result_history = self._result_history[-100:]
