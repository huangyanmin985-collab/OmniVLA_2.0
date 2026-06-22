"""
radar_utils.py — Airy 雷达数据预处理工具
==========================================
将 Airy 毫米波/激光雷达的点云数据转换为
BEV（Bird's Eye View）俯视图 tensor，
作为 CraneVLA 模型的 bev_radar 输入。

BEV 图 3 通道定义：
  ch0: 归一化反射强度 (intensity)
  ch1: 归一化高度均值 (height mean)
  ch2: 归一化点密度  (point density)

支持格式：
  - numpy array (N, 4): [x, y, z, intensity]
  - dict with keys: x, y, z, intensity
  - binary .bin file (Kitti 格式兼容)
"""

from __future__ import annotations

import numpy as np
import torch
from pathlib import Path
from typing import Union, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# 工作空间物理参数（根据实际钢铁厂航车跨度调整）
# ─────────────────────────────────────────────────────────────────────────────
class WorkspaceConfig:
    """钢铁厂跨间物理尺寸（单位：米）"""

    # 雷达安装位置（假设安装在小车底部，向下扫描）
    RADAR_HEIGHT_FROM_FLOOR: float = 8.0   # 雷达距地面高度 (m)

    # BEV 投影范围（覆盖整个工作平面）
    X_RANGE: Tuple[float, float] = (-25.0, 25.0)   # 大车方向覆盖范围 (m)
    Y_RANGE: Tuple[float, float] = (-12.0, 12.0)   # 小车方向覆盖范围 (m)
    Z_MIN: float = 0.0    # 保留高度下限（m, 相对地面）
    Z_MAX: float = 7.5    # 保留高度上限（m, 低于雷达）

    # BEV 图像分辨率
    BEV_H: int = 96
    BEV_W: int = 96

    # 点云滤波
    MIN_INTENSITY: float = 0.0
    MAX_INTENSITY: float = 255.0
    MIN_POINTS_PER_CELL: int = 1  # 少于此数的格点视为空


CFG = WorkspaceConfig()


# ─────────────────────────────────────────────────────────────────────────────
# 点云加载
# ─────────────────────────────────────────────────────────────────────────────
def load_pointcloud_bin(path: Union[str, Path]) -> np.ndarray:
    """
    加载 Kitti 格式的二进制点云文件。
    Returns:
        points: (N, 4) float32 — [x, y, z, intensity]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"点云文件不存在: {path}")
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return points


def load_pointcloud_dict(data: dict) -> np.ndarray:
    """
    从字典格式加载点云（适配 Airy 雷达 SDK 输出格式）。
    Args:
        data: dict with keys 'x', 'y', 'z', 'intensity' (各为 1D array)
    Returns:
        points: (N, 4) float32
    """
    x = np.asarray(data["x"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.float32)
    z = np.asarray(data["z"], dtype=np.float32)
    intensity = np.asarray(data.get("intensity", np.ones_like(x)), dtype=np.float32)
    return np.stack([x, y, z, intensity], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# 点云预处理
# ─────────────────────────────────────────────────────────────────────────────
def filter_pointcloud(points: np.ndarray, cfg: WorkspaceConfig = CFG) -> np.ndarray:
    """
    按工作空间范围过滤点云，去除无效点。

    Args:
        points: (N, 4) [x, y, z, intensity]
    Returns:
        filtered: (M, 4)
    """
    x, y, z, inten = points[:, 0], points[:, 1], points[:, 2], points[:, 3]

    mask = (
        (x >= cfg.X_RANGE[0]) & (x <= cfg.X_RANGE[1]) &
        (y >= cfg.Y_RANGE[0]) & (y <= cfg.Y_RANGE[1]) &
        (z >= cfg.Z_MIN)      & (z <= cfg.Z_MAX)       &
        (inten >= cfg.MIN_INTENSITY)
    )
    return points[mask]


# ─────────────────────────────────────────────────────────────────────────────
# BEV 投影
# ─────────────────────────────────────────────────────────────────────────────
def pointcloud_to_bev(
    points: np.ndarray,
    cfg: WorkspaceConfig = CFG,
) -> np.ndarray:
    """
    将点云投影到 BEV 俯视图。

    Args:
        points: (N, 4) [x, y, z, intensity]
        cfg: 工作空间配置
    Returns:
        bev: (3, H, W) float32，值域 [0, 1]
            ch0 = 归一化反射强度
            ch1 = 归一化高度均值
            ch2 = 归一化点密度
    """
    points = filter_pointcloud(points, cfg)

    H, W = cfg.BEV_H, cfg.BEV_W
    x_range = cfg.X_RANGE[1] - cfg.X_RANGE[0]
    y_range = cfg.Y_RANGE[1] - cfg.Y_RANGE[0]

    # 物理坐标 → 像素索引
    px = ((points[:, 0] - cfg.X_RANGE[0]) / x_range * W).astype(np.int32).clip(0, W - 1)
    py = ((points[:, 1] - cfg.Y_RANGE[0]) / y_range * H).astype(np.int32).clip(0, H - 1)

    ch_intensity = np.zeros((H, W), dtype=np.float32)
    ch_height    = np.zeros((H, W), dtype=np.float32)
    ch_density   = np.zeros((H, W), dtype=np.float32)
    count        = np.zeros((H, W), dtype=np.float32)

    z_vals     = points[:, 2]
    inten_vals = points[:, 3]

    np.add.at(ch_height,    (py, px), z_vals)
    np.add.at(ch_intensity, (py, px), inten_vals)
    np.add.at(count,        (py, px), 1.0)

    valid = count >= cfg.MIN_POINTS_PER_CELL
    ch_height[valid]    /= count[valid]
    ch_intensity[valid] /= count[valid]
    ch_density           = np.log1p(count) / np.log1p(count.max() + 1e-6)

    # 归一化到 [0, 1]
    ch_height    = (ch_height    - cfg.Z_MIN)          / max(cfg.Z_MAX - cfg.Z_MIN, 1e-6)
    ch_intensity = (ch_intensity - cfg.MIN_INTENSITY)  / max(cfg.MAX_INTENSITY - cfg.MIN_INTENSITY, 1e-6)

    bev = np.stack([ch_intensity, ch_height, ch_density], axis=0)  # (3, H, W)
    bev = bev.clip(0.0, 1.0)
    return bev


# ─────────────────────────────────────────────────────────────────────────────
# 对象检测：从 BEV 图中识别钢卷位置
# ─────────────────────────────────────────────────────────────────────────────
def detect_coil_positions(
    bev: np.ndarray,
    cfg: WorkspaceConfig = CFG,
    intensity_thresh: float = 0.5,
    min_area_px: int = 4,
) -> list:
    """
    从 BEV 图中基于密度/强度热图粗定位钢卷中心（圆柱形物体）。
    使用简单阈值+连通域，实际部署时可替换为 YOLO/FasterRCNN BEV 检测器。

    Returns:
        coil_centers: list of (x_m, y_m) 物理坐标（相对雷达坐标系中心）
    """
    try:
        from scipy import ndimage
    except ImportError:
        return []

    density = bev[2]  # ch2: 点密度
    binary = (density > intensity_thresh).astype(np.uint8)
    labeled, n_comps = ndimage.label(binary)

    H, W = cfg.BEV_H, cfg.BEV_W
    x_range = cfg.X_RANGE[1] - cfg.X_RANGE[0]
    y_range = cfg.Y_RANGE[1] - cfg.Y_RANGE[0]

    centers = []
    for comp_id in range(1, n_comps + 1):
        mask = labeled == comp_id
        area = mask.sum()
        if area < min_area_px:
            continue
        cy_px, cx_px = ndimage.center_of_mass(mask)
        # 像素坐标 → 物理坐标
        x_m = cx_px / W * x_range + cfg.X_RANGE[0]
        y_m = cy_px / H * y_range + cfg.Y_RANGE[0]
        centers.append((float(x_m), float(y_m), float(area)))

    # 按面积降序排列（较大物体优先）
    centers.sort(key=lambda c: -c[2])
    return [(c[0], c[1]) for c in centers]


# ─────────────────────────────────────────────────────────────────────────────
# 高层接口：Airy 雷达帧 → CraneVLA 输入 tensor
# ─────────────────────────────────────────────────────────────────────────────
def airy_frame_to_tensor(
    radar_data: Union[dict, np.ndarray, str, Path],
    cfg: WorkspaceConfig = CFG,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    将一帧 Airy 雷达数据转换为 CraneVLA 所需的 BEV tensor。

    Args:
        radar_data: 支持以下格式
            - dict: {'x', 'y', 'z', 'intensity'}
            - np.ndarray: (N, 4)
            - str/Path: .bin 文件路径
        device: 目标设备

    Returns:
        bev_tensor: (1, 3, 96, 96) float32，已做 ImageNet 归一化
    """
    if isinstance(radar_data, (str, Path)):
        points = load_pointcloud_bin(radar_data)
    elif isinstance(radar_data, dict):
        points = load_pointcloud_dict(radar_data)
    elif isinstance(radar_data, np.ndarray):
        points = radar_data.astype(np.float32)
        if points.ndim == 1:
            raise ValueError("点云 ndarray 应为 (N, 4) 格式")
    else:
        raise TypeError(f"不支持的雷达数据类型: {type(radar_data)}")

    bev = pointcloud_to_bev(points, cfg)  # (3, H, W), [0, 1]

    # 转 tensor 并做 ImageNet-style 归一化（与 OmniVLA_edge transform_images_map 对齐）
    t = torch.from_numpy(bev).float()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = (t - mean) / std

    return t.unsqueeze(0).to(device)  # (1, 3, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 位姿归一化工具
# ─────────────────────────────────────────────────────────────────────────────
class PoseNormalizer:
    """
    将 3D 绝对坐标（编码器读数，单位 m）归一化为
    模型输入的 4 维向量 [ΔX_norm, ΔY_norm, ΔZ_norm, dist_norm]。

    对应 OmniVLA 原始的 GPS [y/s, -x/s, cos, sin]，
    这里改为适合三轴桥式天车的表示。
    """

    def __init__(
        self,
        bridge_range: float = 50.0,
        trolley_range: float = 20.0,
        hoist_range: float = 10.0,
    ):
        self.ranges = np.array([bridge_range, trolley_range, hoist_range], dtype=np.float32)

    def normalize(
        self,
        current_xyz: np.ndarray,   # (3,) [x_bridge, y_trolley, z_hoist] 当前绝对坐标
        target_xyz: np.ndarray,    # (3,) 目标绝对坐标
    ) -> np.ndarray:
        """
        Returns:
            pose_4d: (4,) [ΔX_norm, ΔY_norm, ΔZ_norm, dist_norm] ∈ [-1, 1]
        """
        delta = target_xyz - current_xyz                    # (3,)
        delta_norm = delta / (self.ranges / 2.0)            # 归一化到 [-1, 1]
        dist = np.linalg.norm(delta)
        max_dist = np.linalg.norm(self.ranges)
        dist_norm = dist / max_dist                         # [0, 1]
        return np.array([
            delta_norm[0], delta_norm[1], delta_norm[2], dist_norm
        ], dtype=np.float32)

    def to_tensor(
        self,
        current_xyz: np.ndarray,
        target_xyz: np.ndarray,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        pose_4d = self.normalize(current_xyz, target_xyz)
        return torch.from_numpy(pose_4d).float().unsqueeze(0).to(device)  # (1, 4)
