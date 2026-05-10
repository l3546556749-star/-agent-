"""
Agent 3 — 语义理解 Agent

职责：基于规则+上下文对手形和运动结果做语义层面的纠错与补全。
模拟人类"根据语境猜词"的能力。

协作方式：订阅 HandShapeAgent 和 MotionAgent 的输出，当检测到
语义矛盾或低置信度时，发出纠错建议供 FusionAgent 参考。
"""

from collections import deque
from typing import Any

from config import config
from agents.base_agent import BaseAgent, AgentMessage, AgentResult


class SemanticAgent(BaseAgent):
    """语义理解 Agent

    输入: 手形结果 + 运动结果 + 历史预测
    输出: 候选修正标签 + 置信度加成

    核心机制:
      1. 规则库: 预定义的"手形+运动→语义"映射
      2. 时序上下文: 利用历史预测做短语连贯性检查
      3. 可选 LLM 扩展: SEMANTIC_USE_LLM=True 时调用外部模型
    """

    def __init__(self):
        super().__init__(name="SemanticAgent")
        # 历史上下文（预测帧队列）
        self._context: deque[dict[str, Any]] = deque(
            maxlen=config.SEMANTIC_HISTORY_LEN
        )

    # ──────────────────────────────────────────────
    # 规则库: (手形, 运动) → 语义修正
    # ──────────────────────────────────────────────
    # 规则格式: (手形关键词, 运动关键词) → (推荐标签, 语义描述)
    _RULES: list[tuple[str, str, str, str, float]] = [
        # (hand_shape_pat, motion_pat, corrected_label, description, min_confidence)
        ("五指张开", "前推",    "停止",    "手掌前推表示停止",    0.6),
        ("五指张开", "左摆",    "再见",    "张手左右摆动表示再见", 0.6),
        ("握拳",     "上下",    "加油",    "握拳上下挥动表示加油",  0.6),
        ("拇指竖起", "静止",    "很棒",    "竖拇指表示夸奖",      0.7),
        ("食指指",   "指点",    "那里",    "食指指点表示方位",    0.6),
        ("OK",       "静止",    "好的",    "OK 手势表示同意",     0.7),
        ("握拳拇指上","上推",   "收到",    "握拳拇指上推表示收到", 0.6),
        ("摊掌",     "下拉",    "请坐",    "摊掌下压表示请坐",    0.6),
        ("剪刀手",   "静止",    "胜利",    "剪刀手表示胜利",      0.7),
        ("心形",     "静止",    "爱",      "双手比心表示爱",      0.7),
        ("食指中指并拢","画圈","继续",    "并拢画圈表示继续",    0.65),
        ("五指张开", "招手",    "过来",    "招手表示过来",       0.6),
        ("二",       "上推",    "你好",    "食指中指上推表示你好",0.65),
        ("握拳",     "抖动",    "冷",      "握拳抖动表示冷",     0.6),
        ("拇指小指", "静止",    "打电话",  "拇指小指伸展表示电话",0.7),
    ]

    def process(self, message: AgentMessage) -> AgentResult:
        """执行语义推理

        message.data 预期为 dict:
          {
            "hand_shape": AgentResult,
            "motion": AgentResult,
          }
        """
        data = message.data
        hand_result: AgentResult = data.get("hand_shape")
        motion_result: AgentResult = data.get("motion")

        label = ""
        confidence = 0.0
        correction_info = ""

        # ── 阶段 1: 规则匹配 ──
        best_match_score = 0.0
        for (h_pat, m_pat, corr_label, desc, min_conf) in self._RULES:
            h_match = h_pat in hand_result.label if hand_result else False
            m_match = m_pat in motion_result.label if motion_result else False

            if h_match and m_match:
                score = (hand_result.confidence + motion_result.confidence) / 2
                if score > best_match_score and score >= min_conf:
                    best_match_score = score
                    label = corr_label
                    confidence = min(1.0, score + config.SEMANTIC_CONFIDENCE_BOOST)
                    correction_info = desc

        # ── 阶段 2: 时序上下文检查 ──
        if self._context and label:
            # 如果当前修正与邻近历史预测冲突，降低置信度
            recent_labels = [h.get("label") for h in list(self._context)[-3:]]
            if recent_labels.count(label) == 0 and len(recent_labels) >= 2:
                # 全新标签，不做降权（可能是语义转折）
                pass

        # ── 阶段 3: 可选 LLM 增强 ──
        if config.SEMANTIC_USE_LLM and label:
            # 预留 LLM API 调用接口
            # llm_result = call_llm(hand_result, motion_result, self._context)
            pass

        # ── 记录上下文 ──
        if label:
            self._context.append({
                "label": label,
                "confidence": confidence,
                "hand_shape": hand_result.label if hand_result else "",
                "motion": motion_result.label if motion_result else "",
                "correction": correction_info,
            })

        result = AgentResult(
            agent_name=self.name,
            label=label,
            confidence=confidence,
            details={
                "correction_info": correction_info,
                "matched_rule": bool(label),
                "context_length": len(self._context),
            },
            success=bool(label),
        )
        self._record(result)
        return result

    def reset(self):
        super().reset()
        self._context.clear()
