"""
MultiAgentCoordinator — 多 Agent 协作编排器

负责编排 4 个 Agent 的协作流程：
  1. HandShapeAgent → 逐帧手形识别
  2. MotionAgent → 滑动窗口运动分析
  3. SemanticAgent → 语义纠错
  4. FusionAgent → 融合决策

每条推理链路中，Coordinator 负责:
  - 决定 Agent 的执行顺序（串行 / 并行 / 条件触发）
  - 在 Agent 之间传递上下文
  - 检测冲突并触发重评估
  - 管理滑动窗口数据
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from config import config
from agents.base_agent import AgentResult
from agents.hand_shape_agent import HandShapeAgent
from agents.motion_agent import MotionAgent
from agents.semantic_agent import SemanticAgent
from agents.fusion_agent import FusionAgent
from orchestrator.message_bus import MessageBus


@dataclass
class PipelineContext:
    """一次推理管线的完整上下文"""
    frame_count: int = 0
    keypoint_buffer: deque = field(default_factory=lambda: deque(maxlen=config.WINDOW_SIZE))
    hand_shape_results: list[AgentResult] = field(default_factory=list)
    motion_result: AgentResult | None = None
    semantic_result: AgentResult | None = None
    fusion_result: AgentResult | None = None
    debug_info: dict[str, Any] = field(default_factory=dict)


class MultiAgentCoordinator:
    """多 Agent 协作编排器

    工作流程:
      step() 被每帧调用 → 内部决定是否触发完整推理管线
      → HandShape → Motion → Semantic → Fusion → 输出

    协作模式是"顺序串行 + 可选反馈":
      HandShape → Motion 之间传递手形序列作为辅助特征
      Semantic → Fusion 之间传递纠错建议
      Fusion 检测冲突时可触发重评估
    """

    def __init__(self):
        # 创建 Agent 实例
        self.hand_shape_agent = HandShapeAgent()
        self.motion_agent = MotionAgent()
        self.semantic_agent = SemanticAgent()
        self.fusion_agent = FusionAgent()

        # 消息总线
        self.bus = MessageBus()

        # 管线上下文
        self.ctx = PipelineContext()

        # 注册 Agent 到消息总线（预留扩展）
        self._register_agents()

        # 帧计数器（控制推理频率）
        self._frame_counter = 0

    def _register_agents(self):
        """在消息总线上注册各 Agent（预留 pub/sub 扩展）"""
        self.bus.subscribe("hand_shape", lambda m: None, "HandShapeAgent")
        self.bus.subscribe("motion", lambda m: None, "MotionAgent")
        self.bus.subscribe("semantic", lambda m: None, "SemanticAgent")
        self.bus.subscribe("fusion", lambda m: None, "FusionAgent")

    def step(self, keypoints: np.ndarray) -> AgentResult | None:
        """单帧步进（每帧调用）

        推理频率由 INFERENCE_INTERVAL 控制：
          每 INFERENCE_INTERVAL 帧触发一次完整 4-Agent 管线。
          中间帧只缓存关键点，不做推理。

        Args:
            keypoints: (126,) MediaPipe 关键点

        Returns:
            FusionAgent 的最终结果，或 None（未到推理时机 / 置信度不足）
        """
        self._frame_counter += 1
        self.ctx.keypoint_buffer.append(keypoints)
        self.ctx.frame_count += 1

        if self._frame_counter % config.INFERENCE_INTERVAL != 0:
            return None

        if len(self.ctx.keypoint_buffer) < config.WINDOW_SIZE:
            return None

        # ────────────────────────────────────
        # 管线执行 (Pipeline Execution)
        # ────────────────────────────────────

        # Step 1: HandShapeAgent — 逐帧手形识别
        # （只对最新帧做快速推理，历史帧结果已缓存）
        latest_kps = keypoints
        hand_result = self.hand_shape_agent.process(
            type("Msg", (), {"data": latest_kps})()
        )
        self.ctx.hand_shape_results.append(hand_result)

        # Step 2: MotionAgent — 运动轨迹分析
        # 将滑动窗口序列传给 MotionAgent
        seq = np.array(self.ctx.keypoint_buffer)
        motion_result = self.motion_agent.process(
            type("Msg", (), {
                "data": seq,
                "metadata": {
                    "hand_shape_seq": self.hand_shape_agent.get_buffer(),
                },
            })()
        )
        self.ctx.motion_result = motion_result

        # Step 3: SemanticAgent — 语义理解与纠错
        semantic_result = self.semantic_agent.process(
            type("Msg", (), {
                "data": {
                    "hand_shape": hand_result,
                    "motion": motion_result,
                },
            })()
        )
        self.ctx.semantic_result = semantic_result

        # Step 4: FusionAgent — 融合决策
        fusion_result = self.fusion_agent.process(
            type("Msg", (), {
                "data": {
                    "HandShapeAgent": hand_result,
                    "MotionAgent": motion_result,
                    "SemanticAgent": semantic_result,
                },
            })()
        )
        self.ctx.fusion_result = fusion_result

        # ── 冲突检测与重评估（扩展点）──
        if self.fusion_agent.is_in_conflict():
            self._handle_conflict()

        # 通过总线发布最终结果
        self.bus.publish(
            type("Msg", (), {
                "sender": "Coordinator",
                "receiver": "*",
                "data": fusion_result,
                "metadata": {"type": "fusion"},
            })(),
            fusion_result,
        )

        return fusion_result

    def _handle_conflict(self):
        """冲突处理：当 Agent 间连续分歧时触发"""
        # 策略: 降低置信度阈值，要求各 Agent 重新评估
        # 实际应用中可在此注入额外推理步骤或请求外部验证
        print("[Coordinator] Agent 间持续冲突，触发重评估")

    def get_vote_breakdown(self) -> dict[str, Any]:
        """获取当前投票详情（界面可视化用）"""
        return self.fusion_agent.get_vote_breakdown()

    def get_agent_status(self) -> dict[str, dict]:
        """获取所有 Agent 状态"""
        return {
            "hand_shape": {
                "latest": self.ctx.hand_shape_results[-1] if self.ctx.hand_shape_results else None,
                "history_len": len(self.ctx.hand_shape_results),
            },
            "motion": {
                "latest": self.ctx.motion_result,
            },
            "semantic": {
                "latest": self.ctx.semantic_result,
            },
            "fusion": {
                "latest": self.ctx.fusion_result,
                "conflict": self.fusion_agent.is_in_conflict(),
            },
        }

    def reset(self):
        """重置所有 Agent 和管线状态"""
        for agent in [
            self.hand_shape_agent,
            self.motion_agent,
            self.semantic_agent,
            self.fusion_agent,
        ]:
            agent.reset()
        self.ctx = PipelineContext()
        self._frame_counter = 0
        self.bus.clear()
