"""
多 Agent 协作实时手语识别 Demo

每帧推理链路:
  Camera → KeypointExtractor → Coordinator.step()
    ├── Agent 1: HandShape (逐帧手形)
    ├── Agent 2: Motion (滑动窗口运动轨迹)
    ├── Agent 3: Semantic (规则纠错)
    └── Agent 4: Fusion (加权投票 → 输出)

界面展示每个 Agent 的独立结果和最终的融合决策。
"""

import time

import cv2
import numpy as np

from config import config
from models.keypoint_extractor import KeypointExtractor
from orchestrator.coordinator import MultiAgentCoordinator


class MultiAgentDemo:
    """多 Agent 协作手语识别 Demo"""

    # Agent 面板颜色（BGR）
    AGENT_COLORS = {
        "HandShapeAgent": (255, 200, 100),   # 浅蓝
        "MotionAgent":    (100, 200, 255),   # 浅橙
        "SemanticAgent":  (200, 100, 255),   # 浅紫
        "FusionAgent":    (100, 255, 200),   # 浅绿
    }

    def __init__(self):
        self.extractor = KeypointExtractor()
        self.coordinator = MultiAgentCoordinator()

        # 推理统计
        self.fps = 0
        self.total_frames = 0
        self.fps_timer = time.time()

    def _draw_agent_panel(
        self,
        frame: np.ndarray,
        agent_name: str,
        result_text: str,
        confidence: float,
        x: int,
        y: int,
        width: int,
        height: int,
        is_fusion: bool = False,
    ):
        """绘制单个 Agent 信息面板"""
        color = self.AGENT_COLORS.get(agent_name, (200, 200, 200))
        border_color = (0, 255, 255) if is_fusion else color

        # 背景
        cv2.rectangle(frame, (x, y), (x + width, y + height), (30, 30, 30), -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), border_color, 2)

        # Agent 名称
        label = f"[{agent_name}]"
        cv2.putText(frame, label, (x + 10, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 识别结果
        result_display = result_text if result_text else "等待输入..."
        result_color = (255, 255, 255) if result_text else (100, 100, 100)
        cv2.putText(frame, f"→ {result_display}", (x + 10, y + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, result_color, 2)

        # 置信度进度条
        bar_len = width - 40
        fill = int(bar_len * confidence)
        cv2.rectangle(frame, (x + 10, y + 70), (x + 10 + bar_len, y + 82),
                      (60, 60, 60), -1)
        cv2.rectangle(frame, (x + 10, y + 70), (x + 10 + fill, y + 82),
                      color, -1)
        cv2.putText(frame, f"{confidence:.2f}", (x + 10 + bar_len + 5, y + 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # 冲突标识（FusionAgent 专用）
        if is_fusion and self.coordinator.fusion_agent.is_in_conflict():
            cv2.putText(frame, "⚡冲突", (x + width - 50, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 2)

    def run(self):
        """启动多 Agent 实时推理循环"""
        cap = cv2.VideoCapture(config.CAMERA_ID)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        print("\n" + "=" * 50)
        print("多 Agent 协作手语识别已启动")
        print("Agent: HandShape → Motion → Semantic → Fusion")
        print("按 'q' 退出  |  按 'r' 重置")
        print("=" * 50 + "\n")

        # Agent 面板参数
        panel_w = 240
        panel_h = 100
        panel_x = 10
        panel_ys = {
            "HandShapeAgent": 60,
            "MotionAgent": 170,
            "SemanticAgent": 280,
            "FusionAgent": 400,
        }

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            self.total_frames += 1

            # 1) 关键点提取
            keypoints = self.extractor.process(frame)

            # 2) 绘制手部骨架
            display = self.extractor.draw_landmarks(frame.copy())

            # 3) 多 Agent 推理
            fusion_result = None
            if keypoints is not None:
                fusion_result = self.coordinator.step(keypoints)

            # 4) 获取各 Agent 状态
            status = self.coordinator.get_agent_status()

            # 5) 绘制 Agent 面板
            for agent_name, y_pos in panel_ys.items():
                result = None
                result_text = ""
                confidence = 0.0
                is_fusion = (agent_name == "FusionAgent")

                if agent_name == "HandShapeAgent" and status["hand_shape"]["latest"]:
                    result = status["hand_shape"]["latest"]
                elif agent_name == "MotionAgent" and status["motion"]["latest"]:
                    result = status["motion"]["latest"]
                elif agent_name == "SemanticAgent" and status["semantic"]["latest"]:
                    result = status["semantic"]["latest"]
                elif agent_name == "FusionAgent" and status["fusion"]["latest"]:
                    result = status["fusion"]["latest"]

                if result and result.success:
                    result_text = result.label
                    confidence = result.confidence

                self._draw_agent_panel(
                    display, agent_name, result_text, confidence,
                    panel_x, y_pos, panel_w, panel_h, is_fusion,
                )

            # 6) 帧率
            if self.total_frames % 15 == 0:
                now = time.time()
                self.fps = 15 / max(now - self.fps_timer, 1e-6)
                self.fps_timer = now

            cv2.putText(display, f"FPS: {self.fps:.1f}", (panel_x, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 7) 大字体显示最终识别结果
            if fusion_result and fusion_result.success:
                cv2.putText(
                    display,
                    f"识别: {fusion_result.label} ({fusion_result.confidence:.2f})",
                    (10, config.FRAME_HEIGHT - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    3,
                )

                # 可选：显示投票详情
                vote_info = self.coordinator.get_vote_breakdown()
                if vote_info:
                    y_offset = config.FRAME_HEIGHT - 60
                    for agent_name, detail in vote_info.get("vote_details", {}).items():
                        cv2.putText(
                            display,
                            f"  {agent_name}: {detail.get('label','')} ({detail.get('contribution',0):.2f})",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (180, 180, 180),
                            1,
                        )
                        y_offset -= 18

            cv2.imshow("Multi-Agent 手语识别", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                self.coordinator.reset()
                print("[Demo] 已重置")

        cap.release()
        cv2.destroyAllWindows()
        self.extractor.release()
        print("[Demo] 已退出")


def main():
    demo = MultiAgentDemo()
    demo.run()


if __name__ == "__main__":
    main()
