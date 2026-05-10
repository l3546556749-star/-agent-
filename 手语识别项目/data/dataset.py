"""
数据加载与预处理模块

提供关键点序列的数据集类、数据增强策略，以及 DataLoader 构建工厂方法。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import LabelEncoder

from config import config


@dataclass
class KeypointSequence:
    """一条手语样本的数据结构

    Attributes:
        keypoints: 关键点序列，shape (T, 126)
                   T = 帧数，126 = 21点 × 2手 × 3坐标
        label:     标签（字符串形式，如 "谢谢"、"你好"）
        video_id:  来源视频标识（可选）
    """
    keypoints: np.ndarray        # (T, 126)
    label: str
    video_id: str = ""


class SignLanguageDataset(Dataset):
    """手语关键点序列数据集

    支持从 numpy 文件 (.npy) 或 pickle 文件 (.pkl) 加载预提取的关键点数据。
    训练时自动应用数据增强。
    """

    def __init__(
        self,
        data_path: Path,
        split: str = "train",        # "train" / "val" / "test"
        transform: Optional[callable] = None,
        label_encoder: Optional[LabelEncoder] = None,
    ):
        self.split = split
        self.transform = transform
        self.label_encoder = label_encoder or LabelEncoder()

        # 加载样本
        self.samples: list[KeypointSequence] = self._load_data(data_path)

        # 编码标签
        if split in ("train",):
            self.labels_encoded = self.label_encoder.fit_transform(
                [s.label for s in self.samples]
            )
        else:
            self.labels_encoded = self.label_encoder.transform(
                [s.label for s in self.samples]
            )

    def _load_data(self, data_path: Path) -> list[KeypointSequence]:
        """从磁盘加载关键点数据"""
        samples = []

        if data_path.suffix == ".npy":
            # 单个 npy 文件：假设结构为 dict 或 list of dict
            raw = np.load(data_path, allow_pickle=True)
            for item in raw:
                samples.append(KeypointSequence(
                    keypoints=item["keypoints"],
                    label=item["label"],
                    video_id=item.get("video_id", ""),
                ))
        elif data_path.suffix == ".pkl":
            import pickle
            with open(data_path, "rb") as f:
                raw = pickle.load(f)
            for item in raw:
                samples.append(KeypointSequence(
                    keypoints=item["keypoints"],
                    label=item["label"],
                    video_id=item.get("video_id", ""),
                ))
        else:
            # 目录结构: data/<label>/<video_id>.npy
            for label_dir in sorted(data_path.iterdir()):
                if not label_dir.is_dir():
                    continue
                label = label_dir.name
                for npy_file in sorted(label_dir.glob("*.npy")):
                    kps = np.load(npy_file)
                    samples.append(KeypointSequence(
                        keypoints=kps,
                        label=label,
                        video_id=npy_file.stem,
                    ))

        return samples

    def _augment(self, seq: np.ndarray) -> np.ndarray:
        """数据增强: 随机旋转、缩放、时间扭曲、加噪声"""
        aug = config.AUGMENTATION
        seq = seq.copy()  # (T, 126)

        T, D = seq.shape

        # 1) 随机旋转（绕 Z 轴旋转 x, y）
        angle = np.radians(np.random.uniform(-aug["rotation_range"], aug["rotation_range"]))
        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle),  np.cos(angle)],
        ])
        # 对每帧的 (x, y) 坐标做旋转（每只手 21 点，轮流取 x,y）
        for hand_idx in range(2):
            for point_idx in range(21):
                base = hand_idx * 63 + point_idx * 3  # 63 = 21*3
                xy = seq[:, base:base+2]
                seq[:, base:base+2] = xy @ rot_mat.T

        # 2) 随机缩放
        scale = 1.0 + np.random.uniform(-aug["scale_range"], aug["scale_range"])
        seq[:, :2] *= scale       # x, y 缩放
        seq[:, 2::3] *= scale     # z 坐标也缩放（归一化后的深度）

        # 3) 时间扭曲 (Time Warping)
        if T > 6:
            warp = np.random.randint(-aug["time_warp_range"], aug["time_warp_range"] + 1)
            if warp != 0:
                # 简单实现: 在随机位置插入或删除帧
                if warp > 0:
                    # 重复某帧
                    idx = np.random.randint(0, T)
                    seq = np.insert(seq, idx, seq[idx], axis=0)[:T]
                else:
                    # 删除某帧
                    idx = np.random.randint(0, T)
                    seq = np.delete(seq, idx, axis=0)
                    # 复制最后一帧补全
                    seq = np.vstack([seq, seq[-1:]])

        # 4) 高斯噪声
        noise = np.random.normal(0, aug["gaussian_noise_std"], seq.shape)
        seq += noise

        return seq

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[idx]

        # 标准化: 减去手腕 (landmark 0) 位置，使坐标与绝对位置无关
        kps = sample.keypoints.astype(np.float32)
        # 每只手的手腕是第 0 个关键点
        for hand_idx in range(2):
            base = hand_idx * 63  # 63 = 21 * 3
            wrist = kps[:, base:base+3]     # (T, 3)
            kps[:, base:base+63] -= wrist[:, np.newaxis, :]

        # 补充: 加上手腕全局坐标作为额外特征 (保持绝对位置信息)
        wrist_pos = np.zeros((kps.shape[0], 6))  # 双手手腕 x,y,z
        for hand_idx in range(2):
            base = hand_idx * 63
            wrist_pos[:, hand_idx*3:(hand_idx+1)*3] = kps[:, base:base+3]

        kps = np.concatenate([kps, wrist_pos], axis=1)  # (T, 132)

        # 数据增强（仅在训练时）
        if self.split == "train" and self.transform is not None:
            kps = self._augment(kps)

        # 统一长度: 截断或填充至 WINDOW_SIZE
        T = kps.shape[0]
        target_len = config.WINDOW_SIZE
        if T >= target_len:
            kps = kps[:target_len]
        else:
            pad = np.repeat(kps[-1:], target_len - T, axis=0)
            kps = np.vstack([kps, pad])

        tensor = torch.from_numpy(kps).float()  # (WINDOW_SIZE, 132)
        label = int(self.labels_encoded[idx])

        return tensor, label


def create_dataloaders(
    data_path: Path,
    batch_size: int = config.BATCH_SIZE,
    label_encoder: Optional[LabelEncoder] = None,
) -> tuple[DataLoader, DataLoader, DataLoader, LabelEncoder]:
    """创建训练 / 验证 / 测试 DataLoader

    Returns:
        (train_loader, val_loader, test_loader, label_encoder)
    """
    full_dataset = SignLanguageDataset(
        data_path=data_path,
        split="train",
        label_encoder=label_encoder,
    )

    train_len = int(config.TRAIN_SPLIT * len(full_dataset))
    val_len = int(config.VALID_SPLIT * len(full_dataset))
    test_len = len(full_dataset) - train_len - val_len

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(42),
    )

    # 为 val/test 创建独立的 dataset 实例（split 控制 augment）
    val_dataset.dataset.split = "val"
    test_dataset.dataset.split = "test"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, full_dataset.label_encoder
