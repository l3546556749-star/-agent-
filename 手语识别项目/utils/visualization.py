"""
可视化与调试工具

提供关键点序列可视化、注意力权重热力图、模型中间特征可视化等功能，
帮助开发者理解模型的推理过程。
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import config


# MediaPipe 手部连接线定义 (21 个关键点之间的连接)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),           # 食指
    (0, 9), (9, 10), (10, 11), (11, 12),      # 中指
    (0, 13), (13, 14), (14, 15), (15, 16),    # 无名指
    (0, 17), (17, 18), (18, 19), (19, 20),    # 小指
    (5, 9), (9, 13), (13, 17),                # 指间连接
]


class Visualizer:
    """可视化工具集"""

    @staticmethod
    def plot_keypoint_sequence(
        keypoints: np.ndarray,
        title: str = "手语关键点序列",
        save_path: str | None = None,
    ):
        """绘制关键点序列的时空轨迹

        Args:
            keypoints: (T, 126) 关键点序列
            title:     图表标题
            save_path: 保存路径 (可选)
        """
        T = keypoints.shape[0]
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        time_axis = np.arange(T)

        colors = plt.cm.tab20(np.linspace(0, 1, 21))

        for hand_idx, hand_name, color_offset in [(0, "左手", 0), (1, "右手", 0)]:
            base = hand_idx * 63
            for point_idx in range(21):
                color = colors[point_idx]
                x = keypoints[:, base + point_idx * 3]
                y = keypoints[:, base + point_idx * 3 + 1]
                z = keypoints[:, base + point_idx * 3 + 2]

                label = f"{hand_name}_{point_idx}" if point_idx in (0, 4, 8, 12, 16, 20) else None

                axes[0].plot(time_axis, x, color=color, alpha=0.7, label=label)
                axes[1].plot(time_axis, y, color=color, alpha=0.7, label=label)
                axes[2].plot(time_axis, z, color=color, alpha=0.7, label=label)

        axes[0].set_ylabel("X (水平)")
        axes[1].set_ylabel("Y (垂直)")
        axes[2].set_ylabel("Z (深度)")
        axes[2].set_xlabel("帧序号")

        axes[0].legend(loc="upper right", fontsize=8, ncol=2)
        axes[0].set_title(title)
        axes[0].grid(True, alpha=0.3)
        axes[1].grid(True, alpha=0.3)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

    @staticmethod
    def plot_attention_weights(
        attention_weights: torch.Tensor | np.ndarray,
        title: str = "时序注意力权重",
        save_path: str | None = None,
    ):
        """绘制注意力权重热力图

        展示模型在时间维度上的注意力分布——哪些帧对最终分类贡献更大。
        这有助于诊断模型是否聚焦于动作关键帧。

        Args:
            attention_weights: (B, T) 或 (T,) 注意力权重
            title:             图表标题
            save_path:         保存路径 (可选)
        """
        if isinstance(attention_weights, torch.Tensor):
            weights = attention_weights.detach().cpu().numpy()
        else:
            weights = attention_weights

        if weights.ndim == 2:
            weights = weights[0]  # 取第一个 batch

        T = len(weights)

        fig, ax = plt.subplots(figsize=(10, 3))
        ax.bar(range(T), weights, color="orange", alpha=0.8, width=0.8)
        ax.set_xlabel("帧序号")
        ax.set_ylabel("注意力权重")
        ax.set_title(title)
        ax.set_ylim(0, weights.max() * 1.2)

        # 标注最高权重帧
        max_idx = np.argmax(weights)
        ax.annotate(
            f"关键帧 {max_idx}",
            xy=(max_idx, weights[max_idx]),
            xytext=(max_idx, weights[max_idx] + 0.05),
            ha="center",
            fontsize=10,
            color="red",
            arrowprops=dict(arrowstyle="->", color="red"),
        )

        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

    @staticmethod
    def plot_hand_skeleton_2d(
        keypoints_frame: np.ndarray,
        title: str = "手部骨架",
        save_path: str | None = None,
    ):
        """绘制单帧手部骨架图（2D 投影）

        用于可视化关键点提取的质量——检查关键点是否正确落在手部关节上。

        Args:
            keypoints_frame: (126,) 单帧关键点
            title:           图表标题
            save_path:       保存路径 (可选)
        """
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        for hand_idx, ax, hand_name in [(0, axes[0], "左手"), (1, axes[1], "右手")]:
            base = hand_idx * 63
            xs = [keypoints_frame[base + i * 3] for i in range(21)]
            ys = [keypoints_frame[base + i * 3 + 1] for i in range(21)]

            # 绘制连接线
            for connection in HAND_CONNECTIONS:
                p1, p2 = connection
                ax.plot(
                    [xs[p1], xs[p2]],
                    [ys[p1], ys[p2]],
                    "b-", alpha=0.5, linewidth=1.5,
                )

            # 绘制关键点
            ax.scatter(xs, ys, c="red", s=30, zorder=5)

            # 标注关键点索引
            for i, (x, y) in enumerate(zip(xs, ys)):
                ax.annotate(str(i), (x, y), fontsize=7, alpha=0.7)

            ax.set_title(f"{hand_name} (21 关键点)")
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3)

        plt.suptitle(title)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()

    @staticmethod
    def plot_feature_map(features: dict, save_path: str | None = None):
        """绘制模型各层特征分布（用于调试和分析）

        Args:
            features: compute_feature_map() 返回的 dict
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 空间融合后的特征
        spatial = features["spatial_fused"][0].detach().cpu().numpy()
        axes[0, 0].imshow(spatial.T, aspect="auto", cmap="viridis")
        axes[0, 0].set_title("Spatial Fusion Output")
        axes[0, 0].set_xlabel("Time Step")
        axes[0, 0].set_ylabel("Feature Channel")

        # LSTM 输出
        lstm_out = features["lstm_out"][0].detach().cpu().numpy()
        axes[0, 1].imshow(lstm_out.T, aspect="auto", cmap="plasma")
        axes[0, 1].set_title("Bi-LSTM Output")
        axes[0, 1].set_xlabel("Time Step")
        axes[0, 1].set_ylabel("Hidden State")

        # 注意力权重
        attn = features["attention_weights"][0].detach().cpu().numpy()
        axes[1, 0].bar(range(len(attn)), attn, color="orange")
        axes[1, 0].set_title("Attention Weights")
        axes[1, 0].set_xlabel("Frame")
        axes[1, 0].set_ylabel("Weight")

        # 分类 logits 分布
        logits = features["logits"][0].detach().cpu().numpy()
        axes[1, 1].bar(range(len(logits)), logits, color="steelblue", alpha=0.7)
        axes[1, 1].set_title("Class Logits")
        axes[1, 1].set_xlabel("Class Index")
        axes[1, 1].set_ylabel("Logit Value")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()
