"""
CraneVLA: Vision-Language-Action Model for Steel Plant Overhead Crane Control
=============================================================================
基于 OmniVLA_edge 改造，面向钢铁厂三轴联动航车控制：
  - 大车 (Bridge)  : X 轴，前后移动
  - 小车 (Trolley) : Y 轴，左右移动
  - 抓手 (Hoist)   : Z 轴，上下移动 + 开合夹爪

输入模态（通过 modality_id 灵活组合）：
  0 : BEV 雷达俯视图 (Airy Radar)
  1 : BEV 雷达俯视图 + 目标位姿 (3D 坐标)
  2 : BEV 雷达俯视图 + 目标图像 (钢卷参考图)
  3 : BEV 雷达俯视图 + 目标位姿 + 目标图像
  4 : 目标位姿 only
  5 : 目标位姿 + 目标图像
  6 : 目标图像 only
  7 : 语言调度指令 only
  8 : 语言调度指令 + 目标位姿
  9 : 语言调度指令 + 目标图像

输出 (B, len_traj_pred, 4)：
  dim 0: ΔX (大车位移, 归一化)
  dim 1: ΔY (小车位移, 归一化)
  dim 2: ΔZ (抓手升降, 归一化)
  dim 3: gripper (夹爪指令: -1=松开, +1=夹紧)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from efficientnet_pytorch import EfficientNet


# ─────────────────────────────────────────────────────────────────────────────
# 位置编码
# ─────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 16):
        super().__init__()
        pos_enc = torch.zeros(max_seq_len, d_model)
        pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pos_enc[:, 0::2] = torch.sin(pos * div)
        pos_enc[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_enc", pos_enc.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_enc[:, : x.size(1), :]


# ─────────────────────────────────────────────────────────────────────────────
# 带模态掩码的多层 Transformer 解码器
# ─────────────────────────────────────────────────────────────────────────────
class MultiLayerDecoder_Crane(nn.Module):
    """
    与 OmniVLA_edge 的 MultiLayerDecoder_mask3 完全对齐：
      - src_key_padding_mask  : 按 modality_id 掩蔽不参与注意力的 token
      - avg_pool_mask         : 按 modality_id 加权平均池化
      - modality_id (no_goal_mask): 作为标量 feature 拼入最终表示
    """

    def __init__(
        self,
        embed_dim: int = 512,
        seq_len: int = 10,
        output_layers: List[int] = (256, 128, 64),
        nhead: int = 8,
        num_layers: int = 6,
        ff_dim_factor: int = 4,
    ):
        super().__init__()
        self.positional_encoding = PositionalEncoding(embed_dim, max_seq_len=seq_len)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=ff_dim_factor * embed_dim,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sa_decoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # +1 for modality scalar
        layers = [nn.Linear(embed_dim + 1, embed_dim)]
        layers.append(nn.Linear(embed_dim, output_layers[0]))
        for i in range(len(output_layers) - 1):
            layers.append(nn.Linear(output_layers[i], output_layers[i + 1]))
        self.output_layers = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor],
        avg_pool_mask: torch.Tensor,
        modality_id: torch.Tensor,
    ) -> torch.Tensor:
        x = self.positional_encoding(x)
        x = self.sa_decoder(x, src_key_padding_mask=src_key_padding_mask)
        if src_key_padding_mask is not None:
            avg_mask = torch.index_select(avg_pool_mask, 0, modality_id).unsqueeze(-1)
            x = x * avg_mask
        x = torch.mean(x, dim=1)
        x = torch.cat([x, modality_id.unsqueeze(1).float()], dim=1)
        for layer in self.output_layers:
            x = F.relu(layer(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 雷达 BEV 编码器（替换 OmniVLA_edge 中的卫星图 goal_encoder）
# ─────────────────────────────────────────────────────────────────────────────
class RadarBEVEncoder(nn.Module):
    """
    将 Airy 雷达的 BEV 投影图 (3ch × 96 × 96) 编码为固定长度特征向量。
    3 通道：[反射强度, 点云高度均值, 点云密度]
    """

    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.encoder = EfficientNet.from_name("efficientnet-b0", in_channels=3)
        self.compress = nn.Sequential(
            nn.Linear(1280, out_dim),
            nn.ReLU(),
        )

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bev: (B, 3, H, W)  BEV 雷达图
        Returns:
            feat: (B, out_dim)
        """
        feat = self.encoder.extract_features(bev)         # (B, 1280, h, w)
        feat = self.encoder._avg_pooling(feat).flatten(1)  # (B, 1280)
        return self.compress(feat)                          # (B, out_dim)


# ─────────────────────────────────────────────────────────────────────────────
# 目标位姿编码器（大车/小车/抓手 3D 坐标 → 向量）
# ─────────────────────────────────────────────────────────────────────────────
class PoseEncoder(nn.Module):
    """
    输入: [ΔX_norm, ΔY_norm, ΔZ_norm, dist_norm]  (CRANE_POSE_DIM=4, 与原架构一致)
    其中 dist_norm = L2(当前位置, 目标位置) / 最大工作距离
    """

    def __init__(self, pose_dim: int = 4, out_dim: int = 512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(pose_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
            nn.ReLU(),
        )

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        return self.proj(pose)  # (B, out_dim)


# ─────────────────────────────────────────────────────────────────────────────
# FiLM 语言条件模块（与 OmniVLA_edge 保持接口一致）
# ─────────────────────────────────────────────────────────────────────────────
class FiLMLanguageEncoder(nn.Module):
    """
    使用 CLIP 文本特征（512 维）通过 FiLM 调制视觉特征。
    """

    def __init__(self, text_dim: int = 512, vis_dim: int = 512, out_dim: int = 512):
        super().__init__()
        self.gamma_fc = nn.Linear(text_dim, vis_dim)
        self.beta_fc = nn.Linear(text_dim, vis_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(vis_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, vis_feat: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vis_feat:  (B, vis_dim) 当前相机视觉特征
            text_feat: (B, text_dim) CLIP 文本特征（调度指令）
        Returns:
            (B, out_dim)
        """
        gamma = self.gamma_fc(text_feat)
        beta = self.beta_fc(text_feat)
        modulated = gamma * vis_feat + beta
        return self.out_proj(modulated)


# ─────────────────────────────────────────────────────────────────────────────
# 目标图像编码器（钢卷外观参考图）
# ─────────────────────────────────────────────────────────────────────────────
class GoalImageEncoder(nn.Module):
    """
    编码目标钢卷参考图像（224×224 RGB）。
    """

    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.encoder = EfficientNet.from_name("efficientnet-b0")
        self.compress = nn.Sequential(
            nn.Linear(1280, out_dim),
            nn.ReLU(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.encoder.extract_features(img)
        feat = self.encoder._avg_pooling(feat).flatten(1)
        return self.compress(feat)  # (B, out_dim)


# ─────────────────────────────────────────────────────────────────────────────
# CraneVLA 主模型
# ─────────────────────────────────────────────────────────────────────────────
class CraneVLA(nn.Module):
    """
    钢铁厂航车三轴联动 VLA 控制模型。

    Token 序列（送入 Transformer Decoder）：
      [obs_tokens(context)] + [pose_token] + [bev_token] + [goal_img_token] + [lang_token]
      共 context_size+1 + 1 + 1 + 1 + 1 = context_size + 5 个 token

    modality_id 掩码规则（对应 10 种组合，0-9）：
      obs_token 始终参与；其余按 modality_id 决定是否参与注意力。

    输出动作 (B, len_traj_pred, 4)：
      [ΔX, ΔY, ΔZ, gripper]
      前三维累积求和得绝对轨迹，gripper ∈ [-1, 1]
    """

    # modality_id → [pose_visible, bev_visible, goal_img_visible, lang_visible]
    MODALITY_MASK = {
        0: [False, True,  False, False],  # BEV only
        1: [True,  True,  False, False],  # BEV + pose
        2: [False, True,  True,  False],  # BEV + goal_img
        3: [True,  True,  True,  False],  # BEV + pose + goal_img
        4: [True,  False, False, False],  # pose only
        5: [True,  False, True,  False],  # pose + goal_img
        6: [False, False, True,  False],  # goal_img only
        7: [False, False, False, True ],  # language only
        8: [True,  False, False, True ],  # language + pose
        9: [False, False, True,  True ],  # language + goal_img
    }

    def __init__(
        self,
        context_size: int = 3,       # 历史帧数（当前帧 + context 帧）
        len_traj_pred: int = 8,      # 输出未来步数（与 OmniVLA NUM_ACTIONS_CHUNK=8 一致）
        obs_encoding_size: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        crane_pose_dim: int = 4,     # [ΔX, ΔY, ΔZ, dist] 归一化 4 维，与 POSE_DIM=4 一致
        num_modalities: int = 10,    # 0-9
    ):
        super().__init__()

        self.context_size = context_size
        self.len_traj_pred = len_traj_pred
        self.obs_encoding_size = obs_encoding_size
        E = obs_encoding_size

        # ── 编码器 ──────────────────────────────────────────
        # 当前相机：EfficientNet-B0，输入 3*(context_size+1) 通道拼合
        self.obs_encoder = EfficientNet.from_name(
            "efficientnet-b0", in_channels=3
        )
        self.compress_obs = nn.Linear(1280, E)

        self.bev_encoder = RadarBEVEncoder(out_dim=E)
        self.pose_encoder = PoseEncoder(pose_dim=crane_pose_dim, out_dim=E)
        self.goal_img_encoder = GoalImageEncoder(out_dim=E)
        self.film_lang = FiLMLanguageEncoder(text_dim=512, vis_dim=E, out_dim=E)

        # ── Transformer Decoder ─────────────────────────────
        # Token 数 = context_size+1(obs) + 1(pose) + 1(bev) + 1(goal_img) + 1(lang)
        seq_len = context_size + 1 + 4
        self.decoder = MultiLayerDecoder_Crane(
            embed_dim=E,
            seq_len=seq_len,
            output_layers=[256, 128, 64],
            nhead=nhead,
            num_layers=num_layers,
        )

        # ── 动作头 ──────────────────────────────────────────
        # 输出 (B, len_traj_pred * 4)，ACTION_DIM=4
        self.action_predictor = nn.Linear(64, len_traj_pred * 4)
        self.dist_predictor = nn.Linear(64, 1)   # 预测剩余距离（辅助监督）

        # ── 掩码注册 ────────────────────────────────────────
        # avg_pool_mask: (num_modalities, seq_len) — 加权池化权重
        # src_key_padding_mask 在 forward 中动态构造
        avg_mask = torch.zeros(num_modalities, seq_len)
        for mid, flags in self.MODALITY_MASK.items():
            pose_on, bev_on, gimg_on, lang_on = flags
            # obs tokens 始终参与
            avg_mask[mid, : context_size + 1] = 1.0
            avg_mask[mid, context_size + 1] = float(pose_on)
            avg_mask[mid, context_size + 2] = float(bev_on)
            avg_mask[mid, context_size + 3] = float(gimg_on)
            avg_mask[mid, context_size + 4] = float(lang_on)
        self.register_buffer("avg_pool_mask", avg_mask)

        # src_key_padding_mask: True = 忽略该 token
        padding_masks = torch.zeros(num_modalities, seq_len, dtype=torch.bool)
        for mid, flags in self.MODALITY_MASK.items():
            pose_on, bev_on, gimg_on, lang_on = flags
            padding_masks[mid, context_size + 1] = not pose_on
            padding_masks[mid, context_size + 2] = not bev_on
            padding_masks[mid, context_size + 3] = not gimg_on
            padding_masks[mid, context_size + 4] = not lang_on
        self.register_buffer("padding_masks", padding_masks)

    # ─────────────────────────────────────────────────────────
    def forward(
        self,
        obs_imgs: torch.Tensor,        # (B, 3*(context+1), H, W)  当前+历史帧
        goal_pose: torch.Tensor,       # (B, 4)  [ΔX, ΔY, ΔZ, dist]
        bev_radar: torch.Tensor,       # (B, 3, 96, 96)  Airy 雷达 BEV 图
        goal_img: torch.Tensor,        # (B, 3, H, W)  目标钢卷参考图
        modality_id: torch.Tensor,     # (B,)  long tensor, 0-9
        feat_text: torch.Tensor,       # (B, 512)  CLIP 文本特征（无语言时用零向量）
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            action_pred : (B, len_traj_pred, 4)  预测动作序列 [ΔX, ΔY, ΔZ, gripper]
            dist_pred   : (B, 1)                 预测剩余距离
            modality_id : (B,)                   透传，供损失计算使用
        """
        B = obs_imgs.shape[0]
        device = obs_imgs.device

        # ── 1. 编码当前+历史相机图像（按帧 split 再 batch encode）
        frames = torch.split(obs_imgs, 3, dim=1)          # list of (B, 3, H, W)
        frame_batch = torch.cat(frames, dim=0)             # (B*(ctx+1), 3, H, W)
        obs_feat = self.obs_encoder.extract_features(frame_batch)
        obs_feat = self.obs_encoder._avg_pooling(obs_feat).flatten(1)  # (B*(ctx+1), 1280)
        obs_feat = F.relu(self.compress_obs(obs_feat))     # (B*(ctx+1), E)
        obs_feat = obs_feat.reshape(self.context_size + 1, B, -1).permute(1, 0, 2)  # (B, ctx+1, E)

        # ── 2. 编码各模态
        pose_feat = self.pose_encoder(goal_pose).unsqueeze(1)    # (B, 1, E)
        bev_feat  = self.bev_encoder(bev_radar).unsqueeze(1)     # (B, 1, E)
        gimg_feat = self.goal_img_encoder(goal_img).unsqueeze(1) # (B, 1, E)
        # 语言：FiLM 以当前帧特征为视觉基础，由 CLIP 文本调制
        cur_obs = obs_feat[:, -1, :]                             # (B, E)  取最新帧
        lang_feat = self.film_lang(cur_obs, feat_text).unsqueeze(1)  # (B, 1, E)

        # ── 3. 拼接 token 序列
        tokens = torch.cat(
            [obs_feat, pose_feat, bev_feat, gimg_feat, lang_feat], dim=1
        )  # (B, ctx+1+4, E)

        # ── 4. 构造 padding mask（逐样本按 modality_id 选 mask 行）
        src_padding = self.padding_masks[modality_id]  # (B, seq_len)

        # ── 5. Transformer 解码
        feat = self.decoder(
            tokens,
            src_key_padding_mask=src_padding,
            avg_pool_mask=self.avg_pool_mask,
            modality_id=modality_id,
        )  # (B, 64)

        # ── 6. 预测动作
        raw_action = self.action_predictor(feat)               # (B, T*4)
        raw_action = raw_action.reshape(B, self.len_traj_pred, 4)

        # 前三维 (ΔX, ΔY, ΔZ) 累积求和得轨迹；第四维 gripper 用 tanh 压到 [-1,1]
        action_pred = raw_action.clone()
        action_pred[:, :, :3] = torch.cumsum(raw_action[:, :, :3], dim=1)
        action_pred[:, :, 3]  = torch.tanh(raw_action[:, :, 3])

        dist_pred = self.dist_predictor(feat)  # (B, 1)

        return action_pred, dist_pred, modality_id


# ─────────────────────────────────────────────────────────────────────────────
# 动作解归一化（推理时将归一化预测值还原为物理量）
# ─────────────────────────────────────────────────────────────────────────────
class ActionDenormalizer:
    """
    将模型输出的归一化动作 [-1, 1] 还原为物理速度指令 (m/s 或 m/step)。

    工作空间参数需根据实际航车尺寸设定：
      bridge_range : 大车全程 (m), e.g., 50.0
      trolley_range: 小车全程 (m), e.g., 20.0
      hoist_range  : 绳索行程 (m), e.g., 10.0
    """

    def __init__(
        self,
        bridge_range: float = 50.0,
        trolley_range: float = 20.0,
        hoist_range: float = 10.0,
        max_bridge_speed: float = 0.5,   # m/s
        max_trolley_speed: float = 0.3,  # m/s
        max_hoist_speed: float = 0.2,    # m/s
        dt: float = 0.1,                 # 控制周期 (s)
    ):
        self.ranges = [bridge_range, trolley_range, hoist_range]
        self.max_speeds = [max_bridge_speed, max_trolley_speed, max_hoist_speed]
        self.dt = dt

    def to_velocity(self, action: torch.Tensor) -> dict:
        """
        Args:
            action: (8, 4) 单步预测，取第 0 步用于立即执行
        Returns:
            dict: {v_bridge, v_trolley, v_hoist, gripper_cmd}
        """
        a = action[0].cpu().float()  # 取最近一步
        vx = float(a[0]) * self.max_speeds[0]   # 大车速度 m/s
        vy = float(a[1]) * self.max_speeds[1]   # 小车速度 m/s
        vz = float(a[2]) * self.max_speeds[2]   # 抓手速度 m/s
        grip = 1 if float(a[3]) > 0.0 else -1  # +1=夹紧, -1=松开
        return {
            "v_bridge":  vx,
            "v_trolley": vy,
            "v_hoist":   vz,
            "gripper":   grip,
        }

    def to_position_delta(self, action: torch.Tensor) -> dict:
        """将归一化轨迹还原为每步位置增量 (m)"""
        a = action.cpu().float()  # (T, 4)
        return {
            "delta_bridge":  (a[:, 0] * self.ranges[0] / 2).tolist(),
            "delta_trolley": (a[:, 1] * self.ranges[1] / 2).tolist(),
            "delta_hoist":   (a[:, 2] * self.ranges[2] / 2).tolist(),
            "gripper_seq":   a[:, 3].tolist(),
        }
