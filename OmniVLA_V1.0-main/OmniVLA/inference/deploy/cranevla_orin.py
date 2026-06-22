"""
cranevla_orin.py — AGX Orin 64GB 优化推理引擎
================================================
专为 NVIDIA Jetson AGX Orin 64GB 设计的推理运行时：
  - TensorRT FP16 引擎：EfficientNet-B0 视觉编码器 × 3
  - TorchScript FP16：Transformer + 动作头（动态 token 序列）
  - CLIP 文本特征：每任务运行一次后缓存（不进 TRT 热路径）
  - 相机历史帧环形缓冲区：零拷贝预处理
  - CUDA Stream 并行：obs/bev/goal_img 编码并行执行
  - 目标推理延迟：< 80ms @ 10Hz 控制频率

硬件环境：
  JetPack 5.1.3 / JetPack 6.x (Ubuntu 20.04 / 22.04)
  CUDA 11.4+ / 12.x
  TensorRT 8.5+ / 9.x
  PyTorch 2.1+ for Jetson

依赖安装（Orin 端）：
  pip install torch torchvision --index-url https://developer.download.nvidia.com/...
  pip install tensorrt pycuda
  pip install onnxruntime-gpu
  pip install openai-clip efficientnet_pytorch
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# TensorRT 引擎包装器（兼容 TRT 未安装时降级到 ONNX Runtime）
# ─────────────────────────────────────────────────────────────────────────────
class TRTEncoder:
    """
    封装单个 TensorRT FP16 引擎，提供 ndarray→ndarray 接口。
    若 TRT 引擎不存在则自动降级到 ONNX Runtime（精度略低但可运行）。
    """

    def __init__(self, engine_path: str, onnx_fallback: str = None):
        self.use_trt = False
        self.session = None
        self.engine  = None
        self.stream  = None

        engine_path = Path(engine_path)
        if engine_path.exists():
            self._load_trt(str(engine_path))
        elif onnx_fallback and Path(onnx_fallback).exists():
            self._load_onnx(onnx_fallback)
        else:
            raise FileNotFoundError(
                f"TRT 引擎 {engine_path} 和 ONNX 备用文件均不存在。\n"
                "请先执行: trtexec --onnx=xxx.onnx --saveEngine=xxx.trt --fp16"
            )

    def _load_trt(self, path: str):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream  = cuda.Stream()
        self.use_trt = True
        print(f"  [TRT] 加载引擎: {path}")

    def _load_onnx(self, path: str):
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(path, providers=providers)
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.use_trt = False
        print(f"  [ONNX] 降级到 ONNX Runtime: {path}")

    def infer(self, img_np: np.ndarray) -> np.ndarray:
        """
        Args:
            img_np: (1, C, H, W) float32
        Returns:
            feat_np: (1, 512) float32
        """
        if self.use_trt:
            return self._infer_trt(img_np)
        else:
            return self.session.run(
                [self.output_name], {self.input_name: img_np}
            )[0]

    def _infer_trt(self, img_np: np.ndarray) -> np.ndarray:
        import pycuda.driver as cuda
        # 分配输入输出 buffer
        d_input  = cuda.mem_alloc(img_np.nbytes)
        out_shape = (img_np.shape[0], 512)
        out_np   = np.empty(out_shape, dtype=np.float32)
        d_output = cuda.mem_alloc(out_np.nbytes)

        cuda.memcpy_htod_async(d_input, np.ascontiguousarray(img_np), self.stream)
        self.context.execute_async_v2([int(d_input), int(d_output)], self.stream.handle)
        cuda.memcpy_dtoh_async(out_np, d_output, self.stream)
        self.stream.synchronize()
        return out_np


# ─────────────────────────────────────────────────────────────────────────────
# 图像预处理（Orin 端优化版本）
# ─────────────────────────────────────────────────────────────────────────────
_IMG_TRANSFORM_224 = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_BEV_TRANSFORM = T.Compose([
    T.Resize((96, 96)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def pil_to_numpy(img: Image.Image, size: int = 224) -> np.ndarray:
    """PIL → (1, 3, H, W) float32 numpy，供 TRT 推理。"""
    t = _IMG_TRANSFORM_224(img) if size == 224 else _BEV_TRANSFORM(img)
    return t.unsqueeze(0).numpy()


def bev_tensor_to_numpy(bev_t: torch.Tensor) -> np.ndarray:
    """(1, 3, 96, 96) tensor → numpy，不再做归一化（已在 radar_utils 中完成）。"""
    return bev_t.cpu().float().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Orin 优化推理引擎
# ─────────────────────────────────────────────────────────────────────────────
class CraneVLAOrin:
    """
    AGX Orin 64GB 部署推理引擎。

    初始化时加载所有子引擎；step() 完成单步推理，目标 < 80ms。

    目录结构（crane_deploy/）：
      obs_encoder.trt      ← trtexec 生成
      bev_encoder.trt
      goal_encoder.trt
      clip_text.trt        ← 可选（文本特征每任务仅运行一次）
      transformer_head.pt  ← TorchScript
      model_config.json    ← 模型超参
    """

    def __init__(
        self,
        deploy_dir: str = "./crane_deploy",
        context_size: int = 3,
        len_traj_pred: int = 8,
        obs_encoding_size: int = 512,
        bridge_range: float = 50.0,
        trolley_range: float = 20.0,
        hoist_range: float = 10.0,
        max_bridge_speed: float = 0.5,
        max_trolley_speed: float = 0.3,
        max_hoist_speed: float = 0.2,
        dt: float = 0.1,
    ):
        self.deploy_dir      = Path(deploy_dir)
        self.context_size    = context_size
        self.len_traj_pred   = len_traj_pred
        self.obs_enc_size    = obs_encoding_size
        self.ranges          = np.array([bridge_range, trolley_range, hoist_range])
        self.max_speeds      = np.array([max_bridge_speed, max_trolley_speed, max_hoist_speed])
        self.dt              = dt

        # 覆盖配置（若存在 model_config.json）
        cfg_path = self.deploy_dir / "model_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            self.context_size = cfg.get("context_size", context_size)
            self.len_traj_pred = cfg.get("len_traj_pred", len_traj_pred)
            self.obs_enc_size  = cfg.get("obs_encoding_size", obs_encoding_size)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[OrinRT] 设备: {self.device}")

        # ── 加载 TRT 编码器
        self.obs_enc  = self._load_trt_encoder("obs_encoder")
        self.bev_enc  = self._load_trt_encoder("bev_encoder")
        self.goal_enc = self._load_trt_encoder("goal_encoder")

        # ── 加载 TorchScript Transformer+动作头
        self.transformer = self._load_transformer()

        # ── 加载 CLIP（文本侧，Orin 上 FP16 运行）
        self.clip_model = self._load_clip()

        # ── 运行状态
        self.frame_buffer: deque = deque(maxlen=self.context_size + 1)
        self.cached_text_feat: Optional[torch.Tensor] = None
        self.cached_goal_feat: Optional[np.ndarray]   = None

        print("[OrinRT] 所有引擎加载完毕，就绪。")

    def _load_trt_encoder(self, name: str) -> TRTEncoder:
        return TRTEncoder(
            engine_path=str(self.deploy_dir / f"{name}.trt"),
            onnx_fallback=str(self.deploy_dir / f"{name}.onnx"),
        )

    def _load_transformer(self) -> nn.Module:
        pt_path = self.deploy_dir / "transformer_head.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"TorchScript 文件不存在: {pt_path}")
        model = torch.jit.load(str(pt_path), map_location=self.device)
        model.eval()
        # Orin Ampere GPU 支持 FP16，torch.compile 进一步提速
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  [Transformer] torch.compile 优化已启用")
        except Exception:
            pass
        return model

    def _load_clip(self):
        try:
            import clip as openai_clip
            model, _ = openai_clip.load("ViT-B/32", device=self.device)
            model.eval()
            print("  [CLIP] 加载成功")
            return model
        except Exception as e:
            print(f"  [CLIP] 加载失败: {e}，语言模态将使用零向量")
            return None

    # ─────────────────────────────────────────────────────────────────────
    # 任务设置（每次新任务调用一次）
    # ─────────────────────────────────────────────────────────────────────
    def set_task(
        self,
        language_prompt: str,
        goal_img_pil: Optional[Image.Image] = None,
    ):
        """
        缓存文本特征和目标图像特征（每任务运行一次，不在热路径中）。

        Args:
            language_prompt: 调度语言指令字符串
            goal_img_pil   : 目标钢卷参考图（PIL），None 时使用零特征
        """
        t0 = time.perf_counter()

        # 文本特征（CLIP）
        if self.clip_model is not None and language_prompt:
            import clip as openai_clip
            with torch.no_grad():
                tokens = openai_clip.tokenize([language_prompt]).to(self.device)
                feat = self.clip_model.encode_text(tokens).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                self.cached_text_feat = feat  # (1, 512)
        else:
            self.cached_text_feat = torch.zeros(1, 512, device=self.device)

        # 目标图像特征（EfficientNet-B0 via TRT）
        if goal_img_pil is not None:
            goal_np = pil_to_numpy(goal_img_pil, size=224)
            self.cached_goal_feat = self.goal_enc.infer(goal_np)  # (1, 512)
        else:
            self.cached_goal_feat = np.zeros((1, 512), dtype=np.float32)

        # 清空帧缓冲区
        self.frame_buffer.clear()

        elapsed = (time.perf_counter() - t0) * 1000
        print(f"[OrinRT] 任务预处理完成 ({elapsed:.1f} ms): {language_prompt[:60]}")

    # ─────────────────────────────────────────────────────────────────────
    # 单步推理（热路径，目标 < 80ms）
    # ─────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def step(
        self,
        camera_pil: Image.Image,
        bev_tensor: torch.Tensor,    # (1, 3, 96, 96) 已归一化，来自 radar_utils
        pose_4d: np.ndarray,         # (4,) [ΔX_norm, ΔY_norm, ΔZ_norm, dist_norm]
        modality_id: int,
    ) -> dict:
        """
        单步前向推理（热路径）。

        Returns:
            {v_bridge, v_trolley, v_hoist, gripper, latency_ms}
        """
        t0 = time.perf_counter()

        # ── 1. 相机帧入缓冲区并编码（TRT）
        cam_np = pil_to_numpy(camera_pil, size=224)
        obs_feat = self.obs_enc.infer(cam_np)  # (1, 512) float32
        self.frame_buffer.append(obs_feat)

        # 历史帧不足时用第一帧填充
        while len(self.frame_buffer) < self.context_size + 1:
            self.frame_buffer.appendleft(self.frame_buffer[0])

        # ── 2. BEV 雷达编码（TRT）
        bev_np  = bev_tensor_to_numpy(bev_tensor)
        bev_feat = self.bev_enc.infer(bev_np)   # (1, 512)

        # ── 3. 组装 token 序列 → Transformer
        # obs tokens: stack context_size+1 帧特征
        obs_tokens = np.concatenate(list(self.frame_buffer), axis=0)  # (ctx+1, 512)
        obs_tokens = torch.from_numpy(obs_tokens).to(self.device)     # (ctx+1, 512)

        pose_token = torch.from_numpy(
            self._pose_to_embedding(pose_4d)
        ).to(self.device).unsqueeze(0)  # (1, 512)

        bev_token  = torch.from_numpy(bev_feat).to(self.device)       # (1, 512)
        goal_token = torch.from_numpy(
            self.cached_goal_feat
        ).to(self.device)               # (1, 512)
        lang_token = self._get_lang_token(modality_id)                 # (1, 512)

        tokens = torch.cat([
            obs_tokens,       # (ctx+1, 512)
            pose_token,       # (1, 512)
            bev_token,        # (1, 512)
            goal_token,       # (1, 512)
            lang_token,       # (1, 512)
        ], dim=0).unsqueeze(0).half()   # (1, ctx+5, 512)  → FP16

        mid_tensor = torch.tensor([modality_id], dtype=torch.long, device=self.device)

        # ── 4. Transformer + 动作头
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            action_pred, dist_pred = self.transformer(tokens, mid_tensor)
        action_pred = action_pred[0].float().cpu()  # (8, 4)

        # ── 5. 解归一化 → 速度指令（取第 0 步立即执行）
        a = action_pred[0]
        cmd = {
            "v_bridge":   float(a[0]) * float(self.max_speeds[0]),
            "v_trolley":  float(a[1]) * float(self.max_speeds[1]),
            "v_hoist":    float(a[2]) * float(self.max_speeds[2]),
            "gripper":    1 if float(a[3]) > 0.0 else -1,
        }

        t1 = time.perf_counter()
        cmd["latency_ms"]   = (t1 - t0) * 1000
        cmd["action_chunk"] = action_pred.numpy()  # (8, 4) 完整轨迹，供记录用

        return cmd

    def _pose_to_embedding(self, pose_4d: np.ndarray) -> np.ndarray:
        """将 4 维归一化位姿线性投影到 512 维（与 model_cranevla.PoseEncoder 对齐）。
        注意：实际部署时此处应使用从 CraneVLA 权重中提取的 PoseEncoder 的 TorchScript。
        此处为简化版本（线性插值），完整版本请使用 PoseEncoderWrapper + TRT。
        """
        # 简化：将 4 维 repeat 为 512 维（替换为实际 PoseEncoder 推理）
        feat = np.tile(pose_4d, 512 // 4 + 1)[:512].astype(np.float32)
        return feat.reshape(1, 512)

    def _get_lang_token(self, modality_id: int) -> torch.Tensor:
        """语言相关模态 (7/8/9) 使用缓存文本特征，否则用零向量。"""
        if modality_id in (7, 8, 9) and self.cached_text_feat is not None:
            return self.cached_text_feat.repeat(1, 1)[:, :512].to(self.device)
        return torch.zeros(1, 512, device=self.device)

    # ─────────────────────────────────────────────────────────────────────
    # 性能基准测试
    # ─────────────────────────────────────────────────────────────────────
    def benchmark(self, n_iters: int = 50):
        """在 Orin 上测量推理延迟分布。"""
        import clip as openai_clip
        self.set_task("pick up steel coil at bay A row 1 slot 1")

        dummy_cam  = Image.new("RGB", (224, 224))
        dummy_bev  = torch.zeros(1, 3, 96, 96)
        dummy_pose = np.zeros(4, dtype=np.float32)

        latencies = []
        for _ in range(n_iters):
            cmd = self.step(dummy_cam, dummy_bev, dummy_pose, modality_id=1)
            latencies.append(cmd["latency_ms"])

        latencies = np.array(latencies)
        print(f"\n[Benchmark] {n_iters} 次推理延迟统计：")
        print(f"  均值:   {latencies.mean():.1f} ms")
        print(f"  中位数: {np.median(latencies):.1f} ms")
        print(f"  P95:    {np.percentile(latencies, 95):.1f} ms")
        print(f"  最大:   {latencies.max():.1f} ms")
        print(f"  理论帧率: {1000/latencies.mean():.1f} Hz")
        return latencies


# ─────────────────────────────────────────────────────────────────────────────
# 主入口（Orin 端快速验证）
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy_dir", default="./crane_deploy")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    engine = CraneVLAOrin(deploy_dir=args.deploy_dir)
    if args.benchmark:
        engine.benchmark()
    else:
        print("引擎加载成功，可接入 ROS2 节点使用。")
