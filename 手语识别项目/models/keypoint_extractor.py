"""
关键点提取模块 — 基于 MediaPipe Hands

从摄像头帧或视频文件中提取双手 21 个关键点的 3D 坐标 (x, y, z)，
作为后续时序模型的输入。
"""

import cv2
import mediapipe as mp
import numpy as np

from config import config


class KeypointExtractor:
    """MediaPipe Hands 关键点提取器

    使用方式:
        extractor = KeypointExtractor()
        kps = extractor.process(frame)  # 返回 (126,) 或 None
    """

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MP_MAX_NUM_HANDS,
            min_detection_confidence=config.MP_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_MIN_TRACKING_CONFIDENCE,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_draw_styles = mp.solutions.drawing_styles

    def process(self, frame: np.ndarray) -> np.ndarray | None:
        """处理单帧 RGB 图像，返回关键点向量

        Args:
            frame: BGR 图像 (H, W, 3)，即 OpenCV 默认格式

        Returns:
            shape (126,) 的 numpy 数组，或 None（未检测到手时）
            126 = 21点 × 2手 × 3坐标 (x, y, z)
            手缺失时对应位置填 0
        """
        # BGR → RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        # 初始化全零向量 (21点 × 2手 × 3坐标)
        keypoints = np.zeros((21, 2, 3), dtype=np.float32)

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks[:2]):
                for point_idx in range(21):
                    lm = hand_landmarks.landmark[point_idx]
                    keypoints[point_idx, hand_idx, 0] = lm.x
                    keypoints[point_idx, hand_idx, 1] = lm.y
                    keypoints[point_idx, hand_idx, 2] = lm.z

        # 展平: (21, 2, 3) → (126,)
        return keypoints.reshape(-1)

    def draw_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """在图像上绘制检测到的关键点和连接线（用于调试/可视化）

        Args:
            frame: BGR 图像

        Returns:
            绘制后的 BGR 图像
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw_styles.get_default_hand_landmarks_style(),
                    self.mp_draw_styles.get_default_hand_connections_style(),
                )
        return frame

    def release(self):
        """释放 MediaPipe 资源"""
        self.hands.close()
