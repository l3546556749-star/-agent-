"""
训练模块 — 训练循环、验证、Checkpoint 管理
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

from config import config
from models.slr_model import SignLanguageRecognitionModel


class Trainer:
    """模型训练器

    封装训练循环、验证评估、Checkpoint 保存与加载。
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scheduler = StepLR(
            self.optimizer,
            step_size=config.SCHEDULER_STEP_SIZE,
            gamma=config.SCHEDULER_GAMMA,
        )

        self.best_val_acc = 0.0
        self.start_epoch = 0

    def train_epoch(self) -> dict:
        """训练一个 epoch

        Returns:
            {"loss": avg_loss, "acc": avg_accuracy}
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in self.train_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits, _ = self.model(inputs)
            loss = self.criterion(logits, labels)
            loss.backward()

            # 梯度裁剪（防止 LSTM 梯度爆炸）
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            _, preds = torch.max(logits, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": correct / total,
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """在验证集上评估模型

        Returns:
            {"loss": avg_loss, "acc": avg_accuracy}
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in self.val_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            logits, _ = self.model(inputs)
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            _, preds = torch.max(logits, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": total_loss / len(self.val_loader),
            "acc": correct / total,
        }

    def save_checkpoint(self, path: Path, epoch: int, val_acc: float):
        """保存模型 Checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_acc": self.best_val_acc,
            "val_acc": val_acc,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        print(f"[Checkpoint] Saved to {path} (val_acc={val_acc:.4f})")

    def load_checkpoint(self, path: Path):
        """加载 Checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
        self.start_epoch = checkpoint["epoch"] + 1
        print(f"[Checkpoint] Loaded from {path} (epoch={checkpoint['epoch']})")

    def run(self, epochs: int = config.EPOCHS):
        """运行完整训练流程"""
        print(f"{'='*50}")
        print(f"Training started | Device: {self.device} | Epochs: {epochs}")
        print(f"{'='*50}")

        for epoch in range(self.start_epoch, epochs):
            epoch_start = time.time()

            # 训练
            train_metrics = self.train_epoch()

            # 验证
            val_metrics = self.validate()

            # 学习率调度
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]

            epoch_time = time.time() - epoch_start

            print(
                f"Epoch {epoch+1:3d}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Acc: {train_metrics['acc']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s"
            )

            # 保存最优模型
            if val_metrics["acc"] > self.best_val_acc:
                self.best_val_acc = val_metrics["acc"]
                self.save_checkpoint(
                    config.CHECKPOINT_DIR / "best_model.pth",
                    epoch,
                    val_metrics["acc"],
                )

            # 定期保存
            if (epoch + 1) % 20 == 0:
                self.save_checkpoint(
                    config.CHECKPOINT_DIR / f"checkpoint_epoch_{epoch+1}.pth",
                    epoch,
                    val_metrics["acc"],
                )

        print(f"\n{'='*50}")
        print(f"Training complete | Best Val Acc: {self.best_val_acc:.4f}")
        print(f"{'='*50}")


def main():
    """入口: 训练脚本"""
    import argparse

    from data.dataset import create_dataloaders

    parser = argparse.ArgumentParser(description="手语识别模型训练")
    parser.add_argument("--data", type=str, required=True, help="数据路径")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint 路径 (续训)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # 数据加载
    train_loader, val_loader, test_loader, label_encoder = create_dataloaders(
        data_path=Path(args.data),
        batch_size=args.batch_size,
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples:   {len(val_loader.dataset)}")
    print(f"Test samples:  {len(test_loader.dataset)}")

    # 模型 & 训练器
    model = SignLanguageRecognitionModel()
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=args.device,
    )

    # 可选: 加载 Checkpoint 续训
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))

    # 开始训练
    trainer.run(epochs=args.epochs)


if __name__ == "__main__":
    main()
