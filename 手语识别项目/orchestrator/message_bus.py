"""
MessageBus — Agent 间通信总线

Agent 之间不直接调用彼此的方法，而是通过 MessageBus 发布和订阅消息。
这种松耦合设计使每个 Agent 可以独立开发、测试和替换。

通信模型:
  - pub/sub: Agent publish 结果到总线，其他 Agent subscribe 感兴趣的消息
  - 点对点: 通过 receiver 字段指定目标 Agent
  - 广播:    receiver="*" 时所有 Agent 收到消息
"""

import threading
import time
from collections import defaultdict
from queue import Queue
from typing import Callable

from agents.base_agent import AgentMessage, AgentResult


class MessageBus:
    """消息总线（线程安全）

    支持同步和异步两种通信模式。
    实际运行时为单线程轮询，此处用队列模拟解耦。
    """

    def __init__(self):
        # 订阅者 registry: message_type → [(callback, agent_name), ...]
        self._subscribers: dict[str, list[tuple[Callable, str]]] = defaultdict(list)

        # 消息日志（用于调试和回放）
        self._message_log: list[AgentMessage] = []

        # 最新结果缓存: agent_name → AgentResult
        self._latest_results: dict[str, AgentResult] = {}

        self._lock = threading.Lock()

    def publish(self, message: AgentMessage, result: AgentResult | None = None):
        """发布消息

        如果提供了 result，自动缓存到 _latest_results。

        Args:
            message: 消息对象
            result: 可选的推理结果，关联到 sender
        """
        with self._lock:
            if result is not None:
                self._latest_results[message.sender] = result

            self._message_log.append(message)

            # 查找匹配的订阅者
            for msg_type, subscribers in self._subscribers.items():
                if msg_type != message.metadata.get("type", "") and msg_type != "*":
                    continue

                for callback, agent_name in subscribers:
                    # 检查 receiver 是否匹配
                    if message.receiver == "*" or message.receiver == agent_name:
                        try:
                            callback(message)
                        except Exception as e:
                            print(f"[MessageBus] 回调异常 {agent_name}: {e}")

    def subscribe(
        self,
        message_type: str,
        callback: Callable,
        agent_name: str,
    ):
        """订阅指定类型的消息

        Args:
            message_type: 消息类型标识（"hand_shape", "motion", "*" 等）
            callback:     收到消息时的回调函数
            agent_name:   订阅者名称（用于 receiver 过滤）
        """
        with self._lock:
            self._subscribers[message_type].append((callback, agent_name))

    def get_latest(self, agent_name: str) -> AgentResult | None:
        """获取某 Agent 的最新结果"""
        return self._latest_results.get(agent_name)

    def get_all_latest(self) -> dict[str, AgentResult]:
        """获取所有 Agent 的最新结果"""
        return dict(self._latest_results)

    def get_recent_messages(self, n: int = 20) -> list[AgentMessage]:
        """获取最近 n 条消息"""
        return self._message_log[-n:]

    def clear(self):
        """清空所有状态"""
        with self._lock:
            self._subscribers.clear()
            self._message_log.clear()
            self._latest_results.clear()
