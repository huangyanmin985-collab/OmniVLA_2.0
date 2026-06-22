"""
export_onnx.py — CraneVLA 模型 ONNX 导出工具
===============================================
将训练好的 CraneVLA 各子模块分别导出为 ONNX 格式，
再由 trtexec 或 tensorrt Python API 转换为 TensorRT 引擎，
部署到 NVIDIA Jetson AGX Orin 64GB。

子模块导出策略（静态形状，适合 TRT 优化）：
  1. obs_encoder   : EfficientNet-B0  (3, 224, 224) → (512,)
  2. bev_encoder   : EfficientNet-B0  (3, 96, 96)   → (512,)
  3. goal_encoder  : EfficientNet-B0  (3, 224, 224) → (512,)
  4. clip_text     : CLIP ViT-B/32 文本塔           → (512,) [每任务缓存]
  5. transformer   : (tokens, mask) → (64,)         [torch.compile FP16]
  6. action_head   : (64,) → (8, 4)                 [inline MLP]

运行方式（训练服务器或 Orin 本机均可）：
  python deploy/export_onnx.py \
      --model_path ./crane_checkpoints/cranevla.pth \
      --output_dir ./crane_deploy

导出后在 Orin 上转换 TRT 引擎：
  trtexec --onnx=obs_encoder.onnx --saveEngine=obs_encoder.trt --fp16
  trtexec --onnx=bev_encoder.onnx --saveEngine=bev_encoder.trt --fp16
  trtexec --onnx=goal_encoder.onnx --saveEngine=goal_encoder.trt --fp16
"""

import argparse
import sys
import os
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from inference.model_cranevla import CraneVLA


# ─────────────────────────────────────────────────────────────────────────────
# 子模块包装器（单输入单输出，方便 ONNX trace）
# ─────────────────────────────────────────────────────────────────────────────
class ObsEncoderWrapper(nn.Module):
    """单帧相机图像 → 512 维特征向量"""
    def __init__(self, model: CraneVLA):
        super().__init__()
        self.obs_encoder  = model.obs_encoder
        self.compress_obs = model.compress_obs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.obs_encoder.extract_features(x)
        feat = self.obs_encoder._avg_pooling(feat).flatten(1)
        return torch.relu(self.compress_obs(feat))


class BEVEncoderWrapper(nn.Module):
    """BEV 雷达图 (3, 96, 96) → 512 维特征向量"""
    def __init__(self, model: CraneVLA):
        super().__init__()
        self.bev_encoder = model.bev_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bev_encoder(x)


class GoalImgEncoderWrapper(nn.Module):
    """目标图像 (3, 224, 224) → 512 维特征向量"""
    def __init__(self, model: CraneVLA):
        super().__init__()
        self.goal_img_encoder = model.goal_img_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.goal_img_encoder(x)


class CLIPTextWrapper(nn.Module):
    """CLIP 文本塔：token ids → 512 维 L2 归一化特征（每任务运行一次后缓存）"""
    def __init__(self, clip_model):
        super().__init__()
        self.model = clip_model

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        feat = self.model.encode_text(token_ids).float()
        return feat / feat.norm(dim=-1, keepdim=True)


# ─────────────────────────────────────────────────────────────────────────────
# 导出函数
# ─────────────────────────────────────────────────────────────────────────────
def export_vision_encoders(
    model: CraneVLA,
    output_dir: Path,
    opset: int = 17,
):
    """导出三个视觉编码器（obs/bev/goal）为 ONNX。"""
    model.eval()
    device = next(model.parameters()).device

    configs = [
        ("obs_encoder",  ObsEncoderWrapper(model),  torch.randn(1, 3, 224, 224, device=device)),
        ("bev_encoder",  BEVEncoderWrapper(model),  torch.randn(1, 3, 96,  96,  device=device)),
        ("goal_encoder", GoalImgEncoderWrapper(model), torch.randn(1, 3, 224, 224, device=device)),
    ]

    for name, wrapper, dummy_input in configs:
        wrapper.eval()
        out_path = str(output_dir / f"{name}.onnx")
        print(f"  导出 {name}.onnx ...")
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy_input,
                out_path,
                input_names=["image"],
                output_names=["feature"],
                dynamic_axes={"image": {0: "batch"}, "feature": {0: "batch"}},
                opset_version=opset,
                do_constant_folding=True,
            )
        verify_onnx(out_path, dummy_input.cpu().numpy())
        print(f"    ✓ 保存到 {out_path}")


def export_clip_text(output_dir: Path, opset: int = 17):
    """导出 CLIP 文本编码器为 ONNX（可选，也可直接 torch.save 文本特征）。"""
    try:
        import clip as openai_clip
    except ImportError:
        print("  [跳过] CLIP 未安装")
        return

    clip_model, _ = openai_clip.load("ViT-B/32", device="cpu")
    wrapper = CLIPTextWrapper(clip_model)
    wrapper.eval()

    dummy_tokens = openai_clip.tokenize(["pick up steel coil at bay A row 1 slot 1"])
    out_path = str(output_dir / "clip_text.onnx")
    print(f"  导出 clip_text.onnx ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_tokens,
            out_path,
            input_names=["token_ids"],
            output_names=["text_feature"],
            dynamic_axes={"token_ids": {0: "batch"}, "text_feature": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
    print(f"    ✓ 保存到 {out_path}")


def export_transformer_torchscript(model: CraneVLA, output_dir: Path):
    """
    Transformer + 动作头 → TorchScript（动态形状，不适合 TRT trace）。
    在 Orin 上以 FP16 + torch.compile 加速。
    """
    model.eval()

    class TransformerActionHead(nn.Module):
        def __init__(self, m: CraneVLA):
            super().__init__()
            self.decoder        = m.decoder
            self.action_pred    = m.action_predictor
            self.dist_pred      = m.dist_predictor
            self.avg_pool_mask  = m.avg_pool_mask
            self.padding_masks  = m.padding_masks

        def forward(
            self,
            tokens: torch.Tensor,      # (B, seq_len, E)
            modality_id: torch.Tensor, # (B,) long
        ) -> tuple:
            src_padding = self.padding_masks[modality_id]
            feat = self.decoder(tokens, src_padding, self.avg_pool_mask, modality_id)
            raw_action = self.action_pred(feat).reshape(feat.shape[0], -1, 4)
            action = raw_action.clone()
            action[:, :, :3] = torch.cumsum(raw_action[:, :, :3], dim=1)
            action[:, :, 3]  = torch.tanh(raw_action[:, :, 3])
            dist = self.dist_pred(feat)
            return action, dist

    head = TransformerActionHead(model)
    head.eval()

    # TorchScript trace（用静态示例输入）
    E = model.obs_encoding_size
    seq_len = model.context_size + 1 + 4
    dummy_tokens = torch.randn(1, seq_len, E)
    dummy_mid    = torch.zeros(1, dtype=torch.long)

    scripted = torch.jit.trace(head, (dummy_tokens, dummy_mid))
    out_path  = str(output_dir / "transformer_head.pt")
    scripted.save(out_path)
    print(f"    ✓ TorchScript 保存到 {out_path}")


def verify_onnx(onnx_path: str, dummy_np):
    """简单验证 ONNX 模型可解析。"""
    try:
        import onnx
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
    except ImportError:
        pass  # onnx 未安装时跳过


def save_model_info(model: CraneVLA, output_dir: Path):
    """保存模型配置信息，供 Orin 端恢复模型结构。"""
    import json
    cfg = {
        "context_size":      model.context_size,
        "len_traj_pred":     model.len_traj_pred,
        "obs_encoding_size": model.obs_encoding_size,
        "crane_pose_dim":    4,
        "num_modalities":    10,
    }
    with open(output_dir / "model_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"    ✓ 配置信息保存到 model_config.json")


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./crane_checkpoints/cranevla.pth")
    parser.add_argument("--output_dir", default="./crane_deploy")
    parser.add_argument("--opset",      default=17, type=int)
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    print(f"[Export] 使用设备: {device}")

    # ── 加载模型
    model = CraneVLA(context_size=3, len_traj_pred=8, obs_encoding_size=512)
    ckpt = Path(args.model_path)
    if ckpt.exists():
        sd = torch.load(ckpt, map_location="cpu")
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        print(f"[Export] 加载权重: {ckpt}")
    else:
        print(f"[Export] 警告: {ckpt} 不存在，使用随机权重（仅用于测试导出流程）")
    model.to(device).eval()

    print("\n[1/4] 导出视觉编码器 ONNX ...")
    export_vision_encoders(model, output_dir, args.opset)

    print("\n[2/4] 导出 CLIP 文本编码器 ONNX ...")
    export_clip_text(output_dir, args.opset)

    print("\n[3/4] 导出 Transformer+动作头 TorchScript ...")
    export_transformer_torchscript(model.cpu(), output_dir)

    print("\n[4/4] 保存模型配置 ...")
    save_model_info(model, output_dir)

    print(f"\n完成！导出文件位于: {output_dir.resolve()}")
    print("\n下一步 (在 Orin 上执行)：")
    print("  trtexec --onnx=obs_encoder.onnx  --saveEngine=obs_encoder.trt  --fp16")
    print("  trtexec --onnx=bev_encoder.onnx  --saveEngine=bev_encoder.trt  --fp16")
    print("  trtexec --onnx=goal_encoder.onnx --saveEngine=goal_encoder.trt --fp16")
    print("  trtexec --onnx=clip_text.onnx    --saveEngine=clip_text.trt    --fp16")


if __name__ == "__main__":
    main()
