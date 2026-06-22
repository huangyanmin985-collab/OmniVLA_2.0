"""
train_cranevla.py — CraneVLA 模型训练脚本
==========================================
在 H100/A100 训练服务器上运行，使用遥操作录制的航车数据
从头训练或从预训练视觉编码器权重微调 CraneVLA 模型。

单卡训练（单 H100）：
  python inference/train_cranevla.py \
      --data_dir ./data/crane_dataset/train \
      --val_dir  ./data/crane_dataset/val \
      --output_dir ./crane_checkpoints \
      --epochs 100

多卡训练（4 × H100 DDP）：
  torchrun --standalone --nnodes=1 --nproc-per-node=4 \
      inference/train_cranevla.py \
      --data_dir ./data/crane_dataset/train \
      --val_dir  ./data/crane_dataset/val \
      --output_dir ./crane_checkpoints \
      --epochs 100 --batch_size 16
"""

import sys
import os
import argparse
import json
import time
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent.parent))
from inference.model_cranevla import CraneVLA
from inference.dataset_cranevla import CraneTrajectoryDataset


# ─────────────────────────────────────────────────────────────────────────────
# 损失函数
# ─────────────────────────────────────────────────────────────────────────────
class CraneLoss(nn.Module):
    """
    复合损失：
      L_xyz     : 平滑 L1 损失（大车/小车/抓手轨迹）
      L_grip    : BCE 损失（夹爪开合，二分类）
      L_dist    : MSE 损失（剩余距离预测，辅助监督）
      L_consist : 轨迹连续性正则（相邻步差异惩罚）
    """

    def __init__(
        self,
        w_xyz: float = 1.0,
        w_grip: float = 0.5,
        w_dist: float = 0.1,
        w_consist: float = 0.05,
    ):
        super().__init__()
        self.w_xyz     = w_xyz
        self.w_grip    = w_grip
        self.w_dist    = w_dist
        self.w_consist = w_consist
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.1)
        self.bce       = nn.BCEWithLogitsLoss()
        self.mse       = nn.MSELoss()

    def forward(
        self,
        action_pred: torch.Tensor,   # (B, 8, 4)
        action_gt: torch.Tensor,     # (B, 8, 4)
        dist_pred: torch.Tensor,     # (B, 1)
        dist_gt: torch.Tensor,       # (B, 1)  剩余归一化距离
    ) -> dict:
        # 轨迹损失（前三维）
        l_xyz  = self.smooth_l1(action_pred[:, :, :3], action_gt[:, :, :3])

        # 夹爪损失（第四维，gt 为 ±1，转为 0/1 标签）
        grip_gt    = (action_gt[:, :, 3] > 0).float()
        l_grip     = self.bce(action_pred[:, :, 3], grip_gt)

        # 距离预测损失
        l_dist     = self.mse(dist_pred, dist_gt)

        # 轨迹连续性（相邻预测步差异不应太大）
        if action_pred.shape[1] > 1:
            delta     = action_pred[:, 1:, :3] - action_pred[:, :-1, :3]
            l_consist = self.smooth_l1(delta, torch.zeros_like(delta))
        else:
            l_consist = torch.tensor(0.0, device=action_pred.device)

        total = (
            self.w_xyz     * l_xyz +
            self.w_grip    * l_grip +
            self.w_dist    * l_dist +
            self.w_consist * l_consist
        )
        return {
            "loss":      total,
            "l_xyz":     l_xyz.detach(),
            "l_grip":    l_grip.detach(),
            "l_dist":    l_dist.detach(),
            "l_consist": l_consist.detach(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 训练器
# ─────────────────────────────────────────────────────────────────────────────
class CraneTrainer:

    def __init__(self, args):
        self.args = args

        # ── 分布式训练初始化
        self.rank   = int(os.environ.get("RANK",  0))
        self.world  = int(os.environ.get("WORLD_SIZE", 1))
        self.is_ddp = self.world > 1
        if self.is_ddp:
            dist.init_process_group("nccl")
        self.device = torch.device(f"cuda:{self.rank}" if torch.cuda.is_available() else "cpu")
        torch.cuda.set_device(self.device)

        # ── 数据集
        self.train_ds = CraneTrajectoryDataset(
            data_dir=args.data_dir,
            context_size=args.context_size,
            num_action_chunk=args.num_action_chunk,
            is_train=True,
        )
        self.val_ds = CraneTrajectoryDataset(
            data_dir=args.val_dir,
            context_size=args.context_size,
            num_action_chunk=args.num_action_chunk,
            is_train=False,
        )

        train_sampler = (
            torch.utils.data.DistributedSampler(self.train_ds)
            if self.is_ddp else None
        )
        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        # ── 模型
        self.model = CraneVLA(
            context_size=args.context_size,
            len_traj_pred=args.num_action_chunk,
            obs_encoding_size=args.obs_encoding_size,
            nhead=args.nhead,
            num_layers=args.num_layers,
        ).to(self.device)

        if args.pretrained:
            self._load_pretrained(args.pretrained)

        if self.is_ddp:
            self.model = DDP(
                self.model,
                device_ids=[self.rank],
                find_unused_parameters=True,
            )

        # ── 损失 & 优化器
        self.criterion = CraneLoss(
            w_xyz=args.w_xyz,
            w_grip=args.w_grip,
            w_dist=args.w_dist,
        )
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 0.01,
        )

        # ── 输出目录
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float("inf")

    def _load_pretrained(self, path: str):
        sd = torch.load(path, map_location="cpu")
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if self.rank == 0:
            print(f"[Pretrained] 加载: {path}")
            if missing:     print(f"  缺失: {missing[:5]}")
            if unexpected:  print(f"  多余: {unexpected[:5]}")

    def _compute_dist_gt(self, pose_4d: torch.Tensor) -> torch.Tensor:
        """从 pose_4d 的最后一维（dist_norm）提取剩余距离标签。"""
        return pose_4d[:, 3:4]  # (B, 1)

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        if self.is_ddp:
            self.train_loader.sampler.set_epoch(epoch)

        total_loss = 0.0
        metrics = {"l_xyz": 0.0, "l_grip": 0.0, "l_dist": 0.0}
        n_steps = len(self.train_loader)

        for i, batch in enumerate(self.train_loader):
            obs_imgs    = batch["obs_imgs"].to(self.device)      # (B, 3*(ctx+1), 224, 224)
            bev_radar   = batch["bev_radar"].to(self.device)     # (B, 3, 96, 96)
            goal_pose   = batch["goal_pose"].to(self.device)     # (B, 4)
            goal_img    = batch["goal_img"].to(self.device)      # (B, 3, 224, 224)
            feat_text   = batch["feat_text"].to(self.device)     # (B, 512)
            modality_id = batch["modality_id"].to(self.device)   # (B,)
            actions_gt  = batch["actions"].to(self.device)       # (B, 8, 4)

            dist_gt = self._compute_dist_gt(goal_pose)

            # 混合精度训练
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action_pred, dist_pred, _ = self.model(
                    obs_imgs=obs_imgs,
                    goal_pose=goal_pose,
                    bev_radar=bev_radar,
                    goal_img=goal_img,
                    modality_id=modality_id,
                    feat_text=feat_text,
                )
                loss_dict = self.criterion(
                    action_pred.float(), actions_gt,
                    dist_pred.float(), dist_gt,
                )

            self.optimizer.zero_grad()
            loss_dict["loss"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss_dict["loss"].item()
            for k in metrics:
                metrics[k] += loss_dict[k].item()

            if self.rank == 0 and i % 50 == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch {epoch:3d} [{i:4d}/{n_steps}] "
                    f"loss={loss_dict['loss'].item():.4f} "
                    f"xyz={loss_dict['l_xyz'].item():.4f} "
                    f"grip={loss_dict['l_grip'].item():.4f} "
                    f"lr={lr:.2e}"
                )

        n = len(self.train_loader)
        return {"loss": total_loss / n, **{k: v / n for k, v in metrics.items()}}

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> dict:
        self.model.eval()
        total_loss = 0.0

        for batch in self.val_loader:
            obs_imgs    = batch["obs_imgs"].to(self.device)
            bev_radar   = batch["bev_radar"].to(self.device)
            goal_pose   = batch["goal_pose"].to(self.device)
            goal_img    = batch["goal_img"].to(self.device)
            feat_text   = batch["feat_text"].to(self.device)
            modality_id = batch["modality_id"].to(self.device)
            actions_gt  = batch["actions"].to(self.device)
            dist_gt     = self._compute_dist_gt(goal_pose)

            action_pred, dist_pred, _ = self.model(
                obs_imgs, goal_pose, bev_radar, goal_img, modality_id, feat_text
            )
            loss_dict = self.criterion(
                action_pred.float(), actions_gt,
                dist_pred.float(), dist_gt,
            )
            total_loss += loss_dict["loss"].item()

        val_loss = total_loss / len(self.val_loader)
        return {"val_loss": val_loss}

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        if self.rank != 0:
            return
        sd = (
            self.model.module.state_dict()
            if self.is_ddp
            else self.model.state_dict()
        )
        ckpt = {
            "epoch": epoch,
            "state_dict": sd,
            "optimizer": self.optimizer.state_dict(),
            "config": vars(self.args),
        }
        path = self.output_dir / f"cranevla_epoch{epoch:04d}.pth"
        torch.save(ckpt["state_dict"], path)
        if is_best:
            best_path = self.output_dir / "cranevla.pth"
            torch.save(ckpt["state_dict"], best_path)
            print(f"  ★ 最佳模型保存: {best_path}")

    def train(self):
        if self.rank == 0:
            print(f"\n开始训练: {self.args.epochs} epochs")
            print(f"训练集: {len(self.train_ds)} 样本 | 验证集: {len(self.val_ds)} 样本")

        for epoch in range(1, self.args.epochs + 1):
            t0 = time.time()
            train_metrics = self.train_epoch(epoch)
            val_metrics   = self.val_epoch(epoch)
            self.scheduler.step()

            val_loss = val_metrics["val_loss"]
            is_best  = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            if self.rank == 0:
                elapsed = time.time() - t0
                print(
                    f"Epoch {epoch:3d}/{self.args.epochs} "
                    f"| train={train_metrics['loss']:.4f} "
                    f"| val={val_loss:.4f} "
                    f"| {'★最佳 ' if is_best else ''}"
                    f"| {elapsed:.0f}s"
                )

            if epoch % self.args.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, is_best)

        if self.is_ddp:
            dist.destroy_process_group()
        if self.rank == 0:
            print(f"\n训练完成！最佳验证损失: {self.best_val_loss:.4f}")
            print(f"最终模型: {self.output_dir / 'cranevla.pth'}")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser("CraneVLA 训练脚本")

    # 数据
    parser.add_argument("--data_dir",        default="./data/crane_dataset/train")
    parser.add_argument("--val_dir",         default="./data/crane_dataset/val")
    parser.add_argument("--num_workers",     default=4,   type=int)

    # 模型结构
    parser.add_argument("--context_size",       default=3,   type=int)
    parser.add_argument("--num_action_chunk",   default=8,   type=int)
    parser.add_argument("--obs_encoding_size",  default=512, type=int)
    parser.add_argument("--nhead",              default=8,   type=int)
    parser.add_argument("--num_layers",         default=6,   type=int)
    parser.add_argument("--pretrained",         default=None, type=str,
                        help="预训练权重路径（可选）")

    # 训练超参
    parser.add_argument("--epochs",         default=100,  type=int)
    parser.add_argument("--batch_size",     default=8,    type=int)
    parser.add_argument("--lr",             default=3e-4, type=float)
    parser.add_argument("--weight_decay",   default=1e-4, type=float)
    parser.add_argument("--w_xyz",          default=1.0,  type=float)
    parser.add_argument("--w_grip",         default=0.5,  type=float)
    parser.add_argument("--w_dist",         default=0.1,  type=float)

    # 保存
    parser.add_argument("--output_dir",     default="./crane_checkpoints")
    parser.add_argument("--save_interval",  default=10,   type=int)

    args = parser.parse_args()
    trainer = CraneTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
