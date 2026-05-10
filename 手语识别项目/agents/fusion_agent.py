"""
Agent 4 — 融合决策 Agent

职责：汇总前 3 个 Agent 的推理结果，执行加权投票和冲突消解，
输出最终手语词汇。当 Agent 间分歧过大时触发重评估流程。

这是多 Agent 协作的"决策中枢"：
它不自己做感知推理，而是基于各 Agent 的专长做综合判断。
"""

from collections import Counter
from typing import Any

from config import config
from agents.base_agent import BaseAgent, AgentMessage, AgentResult


class FusionAgent(BaseAgent):
    """融合决策 Agent

    输入: HandShape + Motion + Semantic 三个 Agent 的结果
    输出: 最终预测标签 + 综合置信度

    融合策略:
      - weighted:   加权投票 (默认)
      - majority:   简单多数投票
      - confidence_first: 直接采用置信度最高的 Agent 结果
    """

    def __init__(self):
        super().__init__(name="FusionAgent")
        self._last_fused_result: AgentResult | None = None

        # 各 Agent 权重
        self._weights = {
            "HandShapeAgent": config.HAND_SHAPE_WEIGHT,
            "MotionAgent": config.MOTION_WEIGHT,
            "SemanticAgent": config.SEMANTIC_WEIGHT,
        }

        # 历史输出（用于时序平滑）
        self._output_history: list[str] = []
        self._conflict_count = 0

    def process(self, message: AgentMessage) -> AgentResult:
        """融合多 Agent 结果，输出最终预测

        message.data 预期为 dict:
          {
            "hand_shape": AgentResult,
            "motion": AgentResult,
            "semantic": AgentResult,
          }
        """
        results: dict[str, AgentResult] = message.data

        # ── 阶段 1: 加权投票 ──
        vote_weights: dict[str, float] = {}
        vote_details: dict[str, Any] = {}

        for agent_name, result in results.items():
            if not result or not result.success:
                continue

            weight = self._weights.get(agent_name, 0.3)
            weighted_conf = result.confidence * weight

            label = result.label
            vote_weights[label] = vote_weights.get(label, 0.0) + weighted_conf
            vote_details[agent_name] = {
                "label": label,
                "confidence": result.confidence,
                "weight": weight,
                "contribution": weighted_conf,
            }

        if not vote_weights:
            return AgentResult(
                agent_name=self.name,
                label="",
                confidence=0.0,
                success=False,
            )

        # ── 阶段 2: 冲突检测 ──
        labels = [r.label for r in results.values() if r and r.success]
        unique_labels = set(labels)

        if len(unique_labels) >= 2:
            self._conflict_count += 1
        else:
            self._conflict_count = 0

        is_conflict = self._conflict_count >= 3  # 连续 3 轮冲突

        # ── 阶段 3: 选择最佳标签 ──
        sorted_votes = sorted(vote_weights.items(), key=lambda x: -x[1])

        if config.FUSION_STRATEGY == "confidence_first":
            # 直接取置信度最高的 Agent 结果
            best_agent = max(
                results.items(),
                key=lambda x: x[1].confidence if x[1] else 0,
            )
            winner = best_agent[1].label
            confidence = best_agent[1].confidence
        else:
            # weighted / majority: 取加权投票第一
            winner = sorted_votes[0][0]
            total_weight = sum(self._weights.get(n, 0.3)
                               for n, r in results.items() if r and r.success)
            confidence = sorted_votes[0][1] / max(total_weight, 1e-6)

        # ── 阶段 4: 时序去重 ──
        self._output_history.append(winner)
        if len(self._output_history) > config.SMOOTHING_WINDOW:
            self._output_history.pop(0)

        if len(self._output_history) == config.SMOOTHING_WINDOW:
            counter = Counter(self._output_history)
            most_common = counter.most_common(1)[0]
            if most_common[1] < config.SMOOTHING_WINDOW - 1:
                # 历史不一致，降低置信度
                confidence *= 0.8

        # ── 阶段 5: 边界情况处理 ──
        if confidence < config.CONFIDENCE_THRESHOLD:
            # 低置信度：输出空（让外层做去抖）
            winner = ""
            success = False
        else:
            success = True

        result = AgentResult(
            agent_name=self.name,
            label=winner,
            confidence=confidence,
            details={
                "vote_weights": vote_weights,
                "vote_details": vote_details,
                "unique_labels": list(unique_labels),
                "conflict": is_conflict,
                "conflict_count": self._conflict_count,
                "strategy": config.FUSION_STRATEGY,
            },
            success=success,
        )

        self._last_fused_result = result
        self._record(result)
        return result

    def is_in_conflict(self) -> bool:
        """当前是否处于 Agent 间冲突状态"""
        return self._conflict_count >= 3

    def get_vote_breakdown(self) -> dict[str, Any]:
        """获取投票详情（用于可视化）"""
        if self._last_fused_result:
            return self._last_fused_result.details
        return {}

    def reset(self):
        super().reset()
        self._last_fused_result = None
        self._output_history.clear()
        self._conflict_count = 0
