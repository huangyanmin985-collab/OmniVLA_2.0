"""
dataset_cranevla.py — 钢铁厂航车训练数据集
=============================================
数据格式：每条轨迹存为一个 .pkl 文件（或 HDF5），包含：
  {
    "camera_frames":  list of PIL.Image  (T 帧)
    "radar_frames":   list of np.ndarray (T × N × 4)  [x,y,z,intensity]
    "encoder_xyz":    np.ndarray (T × 3) [x_bridge, y_trolley, z_hoist] (m)
    "actions":        np.ndarray (T × 4) [Δx, Δy, Δz, gripper]  (已归一化)
    "language_prompt": str
    "task_id":        str
    "modality_id":    int  (0-9)
    "goal_image":     PIL.Image (可选)
  }

数据收集方式（遥操作录制）：
  - 操作员驾驶航车完成任务，同时记录所有传感器和控制指令
  - 使用 collect_data_ros1.py 脚本在 Orin 上实时录制（ROS1）
  - 录制完成后传输到训练服务器（H100）

目录结构：
  data/crane_dataset/
    train/
      traj_000001.pkl
      traj_000002.pkl
      ...
    val/
      traj_010000.pkl
      ...
"""

from __future__ import annotations

import os
import pickle
import random
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from PIL import Image, ImageFilter

# torch/torchvision/radar_utils 仅训练用。数据采集端（Orin）无需安装 torch，
# 此时提供占位，使 DataCollector 仍可被导入。
try:
    import torch
    from torch.utils.data import Dataset
    import torchvision.transforms as T
    from radar_utils import airy_frame_to_tensor, PoseNormalizer, WorkspaceConfig
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

    class _NoGradStub:
        def __call__(self, func=None):
            return func

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _TorchStub:
        @staticmethod
        def no_grad():
            return _NoGradStub()

    torch = _TorchStub()  # type: ignore
    T = None  # type: ignore
    Dataset = object  # type: ignore
    airy_frame_to_tensor = PoseNormalizer = WorkspaceConfig = None  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# 图像增强（训练时使用，推理时关闭）
# ─────────────────────────────────────────────────────────────────────────────
if _HAS_TORCH:
    TRAIN_IMG_TRANSFORM = T.Compose([
        T.Resize((224, 224)),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    EVAL_IMG_TRANSFORM = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
else:
    TRAIN_IMG_TRANSFORM = EVAL_IMG_TRANSFORM = None


# ─────────────────────────────────────────────────────────────────────────────
# 单轨迹数据集
# ─────────────────────────────────────────────────────────────────────────────
class CraneTrajectoryDataset(Dataset):
    """
    航车轨迹数据集。

    每个样本为一个时间步的训练样本：
      输入: (context+1) 帧历史 + BEV + 位姿 + 文本特征 + modality_id
      标签: 未来 num_action_chunk 步的动作序列

    Args:
        data_dir        : 数据目录（含 .pkl 文件）
        context_size    : 历史帧数（不含当前帧）
        num_action_chunk: 预测未来步数（= NUM_ACTIONS_CHUNK = 8）
        is_train        : 是否训练集（控制数据增强）
        bridge_range/trolley_range/hoist_range: 工作空间尺寸（m）
        clip_model_name : CLIP 模型名称
    """

    def __init__(
        self,
        data_dir: str,
        context_size: int = 3,
        num_action_chunk: int = 8,
        is_train: bool = True,
        bridge_range: float = 50.0,
        trolley_range: float = 20.0,
        hoist_range: float = 10.0,
        clip_model_name: str = "ViT-B/32",
    ):
        self.data_dir        = Path(data_dir)
        self.context_size    = context_size
        self.num_action_chunk = num_action_chunk
        self.is_train        = is_train
        self.img_transform   = TRAIN_IMG_TRANSFORM if is_train else EVAL_IMG_TRANSFORM
        self.pose_norm       = PoseNormalizer(bridge_range, trolley_range, hoist_range)
        self.bev_cfg         = WorkspaceConfig()

        # 加载 CLIP 文本编码器
        self._init_clip(clip_model_name)

        # 构建样本索引
        self.pkl_files = sorted(self.data_dir.glob("*.pkl"))
        self.samples   = []   # list of (file_idx, time_step)
        for file_idx, pkl in enumerate(self.pkl_files):
            traj = self._load_traj(pkl)
            T = len(traj["encoder_xyz"])
            # 每个时间步都可以构成一个训练样本
            # 需要足够的历史帧和未来帧
            for t in range(context_size, T - num_action_chunk):
                self.samples.append((file_idx, t))

        self._cache = {}   # 内存缓存（小数据集时使用）
        print(f"[Dataset] {len(self.pkl_files)} 条轨迹，{len(self.samples)} 个训练样本")

    def _init_clip(self, model_name: str):
        try:
            import clip as openai_clip
            self._clip_model, _ = openai_clip.load(model_name, device="cpu")
            self._clip_model.eval()
            self._clip_tokenize = openai_clip.tokenize
        except ImportError:
            self._clip_model = None

    def _load_traj(self, pkl_path: Path) -> dict:
        if pkl_path in self._cache:
            return self._cache[pkl_path]
        with open(pkl_path, "rb") as f:
            traj = pickle.load(f)
        self._cache[pkl_path] = traj
        return traj

    @torch.no_grad()
    def _encode_text(self, prompt: str) -> torch.Tensor:
        if self._clip_model is None:
            return torch.zeros(512)
        tokens = self._clip_tokenize([prompt])
        feat = self._clip_model.encode_text(tokens).float()[0]
        return feat / feat.norm()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        file_idx, t = self.samples[idx]
        traj = self._load_traj(self.pkl_files[file_idx])

        encoder_xyz = np.array(traj["encoder_xyz"])   # (T, 3)
        actions     = np.array(traj["actions"])        # (T, 4)
        modality_id = int(traj.get("modality_id", 4))
        prompt      = traj.get("language_prompt", "navigate to target")

        # ── 1. 历史帧 obs_imgs (context+1 帧，通道拼接)
        frame_tensors = []
        cam_frames = traj["camera_frames"]
        for i in range(t - self.context_size, t + 1):
            i_clip = max(0, min(i, len(cam_frames) - 1))
            img = cam_frames[i_clip]
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img.astype(np.uint8))
            # 训练时随机水平翻转（同时翻转对应动作符号）
            flip = self.is_train and random.random() < 0.3
            if flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            frame_tensors.append(self.img_transform(img))
        obs_imgs = torch.cat(frame_tensors, dim=0)  # (3*(ctx+1), 224, 224)

        # ── 2. BEV 雷达图
        radar_frames = traj.get("radar_frames", None)
        if radar_frames is not None:
            rframe = radar_frames[min(t, len(radar_frames) - 1)]
            bev_tensor = airy_frame_to_tensor(rframe, self.bev_cfg).squeeze(0)  # (3, 96, 96)
        else:
            bev_tensor = torch.zeros(3, 96, 96)

        # ── 3. 目标位姿（当前 → 轨迹终点）
        target_xyz = encoder_xyz[-1]   # 轨迹终点作为目标
        pose_4d = torch.from_numpy(
            self.pose_norm.normalize(encoder_xyz[t], target_xyz)
        ).float()  # (4,)

        # ── 4. 目标图像
        goal_imgs = traj.get("goal_image", None)
        if goal_imgs is not None:
            gi = goal_imgs if isinstance(goal_imgs, Image.Image) else Image.fromarray(goal_imgs)
            goal_img = EVAL_IMG_TRANSFORM(gi)  # (3, 224, 224)
        else:
            goal_img = torch.zeros(3, 224, 224)

        # ── 5. 文本特征
        feat_text = self._encode_text(prompt)  # (512,)

        # ── 6. 动作标签（未来 chunk 步）
        action_chunk = actions[t : t + self.num_action_chunk]  # (8, 4)
        # 翻转处理：Y 轴动作符号取反
        if flip:
            action_chunk = action_chunk.copy()
            action_chunk[:, 1] *= -1    # ΔY（小车方向）
        action_chunk = torch.from_numpy(action_chunk).float()

        return {
            "obs_imgs":    obs_imgs,        # (3*(ctx+1), 224, 224)
            "bev_radar":   bev_tensor,      # (3, 96, 96)
            "goal_pose":   pose_4d,         # (4,)
            "goal_img":    goal_img,        # (3, 224, 224)
            "feat_text":   feat_text,       # (512,)
            "modality_id": torch.tensor(modality_id, dtype=torch.long),
            "actions":     action_chunk,    # (8, 4)  标签
        }


# ─────────────────────────────────────────────────────────────────────────────
# 数据收集工具（在 Orin 上运行）
# ─────────────────────────────────────────────────────────────────────────────
class DataCollector:
    """
    在 Orin 上实时录制遥操作数据。

    使用方式：
        collector = DataCollector(save_dir="./crane_dataset/train")
        collector.start_recording(task_json)
        while operating:
            collector.record_step(camera_pil, radar_dict, encoder_xyz, action_4d)
        collector.stop_recording()
    """

    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._current_traj: Optional[dict] = None
        self._traj_id = self._get_next_id()

    def _get_next_id(self) -> int:
        existing = list(self.save_dir.glob("traj_*.pkl"))
        return len(existing)

    def start_recording(self, task: dict, modality_id: int = 1):
        self._current_traj = {
            "task_id":       task.get("task_id", "unknown"),
            "language_prompt": task.get("language_prompt", ""),
            "modality_id":   modality_id,
            "camera_frames": [],
            "radar_frames":  [],
            "encoder_xyz":   [],
            "actions":       [],
        }
        print(f"[Collect] 开始录制轨迹 {self._traj_id:06d}")

    def record_step(
        self,
        camera_pil: Image.Image,
        radar_data: np.ndarray,    # (N, 4)
        encoder_xyz: np.ndarray,   # (3,)
        action_4d: np.ndarray,     # (4,) [Δx_norm, Δy_norm, Δz_norm, gripper]
        goal_image: Optional[Image.Image] = None,
    ):
        assert self._current_traj is not None, "请先调用 start_recording()"
        self._current_traj["camera_frames"].append(np.array(camera_pil, dtype=np.uint8))
        self._current_traj["radar_frames"].append(radar_data.astype(np.float32))
        self._current_traj["encoder_xyz"].append(encoder_xyz.astype(np.float32))
        self._current_traj["actions"].append(action_4d.astype(np.float32))
        if goal_image is not None and "goal_image" not in self._current_traj:
            self._current_traj["goal_image"] = np.array(goal_image, dtype=np.uint8)

    def stop_recording(self) -> str:
        assert self._current_traj is not None
        traj = self._current_traj
        # 转换为 numpy array
        traj["encoder_xyz"] = np.array(traj["encoder_xyz"], dtype=np.float32)
        traj["actions"]     = np.array(traj["actions"],     dtype=np.float32)

        save_path = self.save_dir / f"traj_{self._traj_id:06d}.pkl"
        with open(save_path, "wb") as f:
            pickle.dump(traj, f, protocol=pickle.HIGHEST_PROTOCOL)

        n_steps = len(traj["actions"])
        print(f"[Collect] 轨迹保存: {save_path} | {n_steps} 步")
        self._traj_id += 1
        self._current_traj = None
        return str(save_path)
