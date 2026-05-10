"""
实时手语识别 Demo — 摄像头捕捉 → 关键点提取 → 时序推理 → 结果展示

完整实时推理链路:
  Camera Frame → MediaPipe Hands → Sliding Window Buffer
  → Bi-LSTM+Attention Model → Post-processing → Text/Speech Output
"""

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from config import config
from models.keypoint_extractor import KeypointExtractor
from models.slr_model import SignLanguageRecognitionModel


class RealtimeDemo:
    """实时手语识别 Demo

    使用摄像头捕捉手语动作，实时推理并展示结果。
    """

    def __init__(
        self,
        model_path: str | Path,
        label_map_path: str | Path | None = None,
        device: str = "cuda",
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"[Demo] Using device: {self.device}")

        # 加载模型
        self.model = SignLanguageRecognitionModel()
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        print(f"[Demo] Model loaded from {model_path}")

        # 加载标签映射
        self.label_map = self._load_label_map(label_map_path)

        # 关键点提取器
        self.extractor = KeypointExtractor()

        # 滑动窗口: 缓存最近 WINDOW_SIZE 帧的关键点
        self.frame_buffer: deque = deque(maxlen=config.WINDOW_SIZE)

        # 后处理状态
        self.last_prediction = ""
        self.last_prediction_count = 0
        self.confidence_history: deque = deque(maxlen=config.SMOOTHING_WINDOW)

    def _load_label_map(
        self, path: str | Path | None
    ) -> dict[int, str]:
        """加载标签映射文件 (index → 中文词汇)"""
        if path is None:
            # 默认映射 (示例)
            return {i: f"手势_{i}" for i in range(config.NUM_CLASSES)}

        label_map = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                idx, label = line.strip().split(maxsplit=1)
                label_map[int(idx)] = label
        return label_map

    def _preprocess_buffer(self) -> torch.Tensor | None:
        """将滑动窗口中的关键点序列转为模型输入张量

        Returns:
            (1, WINDOW_SIZE, 132) 的 tensor, 或 None (缓冲区未满时)
        """
        if len(self.frame_buffer) < config.WINDOW_SIZE:
            return None

        # 转为 numpy 数组
        sequence = np.array(self.frame_buffer, dtype=np.float32)  # (WINDOW_SIZE, 126)

        # 标准化: 减去手腕坐标
        for hand_idx in range(2):
            base = hand_idx * 63
            wrist = sequence[:, base:base+3]
            sequence[:, base:base+63] -= wrist[:, np.newaxis, :]

        # 补充手腕绝对坐标
        wrist_pos = np.zeros((config.WINDOW_SIZE, 6), dtype=np.float32)
        for hand_idx in range(2):
            base = hand_idx * 63
            wrist_pos[:, hand_idx*3:(hand_idx+1)*3] = sequence[:, base:base+3]
        sequence = np.concatenate([sequence, wrist_pos], axis=1)  # (W, 132)

        # 转为 tensor
        tensor = torch.from_numpy(sequence).float()  # (W, 132)
        tensor = tensor.unsqueeze(0)                  # (1, W, 132)
        return tensor.to(self.device)

    def _post_process(self, pred_idx: int, confidence: float) -> str | None:
        """后处理: 置信度过滤 → 时序平滑 → 去重

        Args:
            pred_idx:   模型预测的类别索引
            confidence: 预测置信度

        Returns:
            稳定后的预测结果字符串, 或 None (不满足输出条件)
        """
        # 1) 置信度阈值
        if confidence < config.CONFIDENCE_THRESHOLD:
            self.last_prediction_count = 0
            return None

        pred_label = self.label_map.get(pred_idx, f"未知_{pred_idx}")

        # 2) 时序平滑: 历史置信度均值
        self.confidence_history.append(confidence)
        if len(self.confidence_history) == config.SMOOTHING_WINDOW:
            avg_conf = sum(self.confidence_history) / config.SMOOTHING_WINDOW
            if avg_conf < config.CONFIDENCE_THRESHOLD:
                return None

        # 3) 去重: 同一预测连续出现才输出
        if pred_label == self.last_prediction:
            self.last_prediction_count += 1
        else:
            self.last_prediction = pred_label
            self.last_prediction_count = 1

        if self.last_prediction_count >= config.DEBOUNCE_FRAMES:
            return pred_label

        return None

    def run(self):
        """启动实时推理循环"""
        cap = cv2.VideoCapture(config.CAMERA_ID)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        frame_count = 0
        fps_time = time.time()
        fps_display = 0

        print("\n[Demo] 实时手语识别已启动 — 按 'q' 退出\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 每 INFERENCE_INTERVAL 帧执行一次推理
            do_inference = (frame_count % config.INFERENCE_INTERVAL == 0)

            # 关键点提取
            keypoints = self.extractor.process(frame)
            if keypoints is not None:
                self.frame_buffer.append(keypoints)

            # 绘制关键点（可视化）
            display = self.extractor.draw_landmarks(frame.copy())

            # 推理
            prediction_text = ""
            if do_inference:
                tensor = self._preprocess_buffer()
                if tensor is not None:
                    with torch.no_grad():
                        logits, attn_weights = self.model(tensor)
                        probs = torch.softmax(logits, dim=-1)
                        max_prob, pred_idx = torch.max(probs, dim=-1)
                        confidence = max_prob.item()

                    result = self._post_process(pred_idx.item(), confidence)
                    if result:
                        prediction_text = result

            # 计算显示帧率
            if frame_count % 30 == 0:
                now = time.time()
                fps_display = 30 / (now - fps_time)
                fps_time = now

            # 画面信息叠加
            # --- 帧率 ---
            cv2.putText(
                display,
                f"FPS: {fps_display:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            # --- 缓冲区状态 ---
            buffer_text = f"Buffer: {len(self.frame_buffer)}/{config.WINDOW_SIZE}"
            cv2.putText(
                display, buffer_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2,
            )

            # --- 识别结果 ---
            if prediction_text:
                cv2.putText(
                    display,
                    f"识别: {prediction_text}",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3,
                )

            # 显示画面
            cv2.imshow("手语识别 — Sign Language Recognition", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.extractor.release()
        print("[Demo] 已退出")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="实时手语识别 Demo")
    parser.add_argument(
        "--model", type=str, required=True,
        help="模型 Checkpoint 路径",
    )
    parser.add_argument(
        "--label-map", type=str, default=None,
        help="标签映射文件路径 (每行: idx label)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
    )
    args = parser.parse_args()

    demo = RealtimeDemo(
        model_path=args.model,
        label_map_path=args.label_map,
        device=args.device,
    )
    demo.run()


if __name__ == "__main__":
    main()
