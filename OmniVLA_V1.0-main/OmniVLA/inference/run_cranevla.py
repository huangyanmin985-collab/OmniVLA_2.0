"""
run_cranevla.py — 钢铁厂航车 CraneVLA 端到端推理主脚本
==========================================================
完整推理流水线：
  [调度指令] + [单目相机] + [Airy 雷达] + [编码器位姿]
       ↓
  CraneVLA 模型推理
       ↓
  [大车 v_x] + [小车 v_y] + [抓手 v_z] + [夹爪 gripper]

运行方式（conda omnivla 环境）：
  python inference/run_cranevla.py \
      --task_json '{"task_id":"T001","coil_id":"C-001","action":"pick","bay":"A","row":3,"slot":2}' \
      --model_path ./crane_checkpoints/cranevla.pth

快速示例（使用内置 dummy 数据）：
  python inference/run_cranevla.py --demo
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from model_cranevla import CraneVLA, ActionDenormalizer
from radar_utils import airy_frame_to_tensor, PoseNormalizer, WorkspaceConfig
from dispatch_utils import DispatchParser, CLIPTextEncoder, TaskStateMachine, CraneLayoutConfig

# ─────────────────────────────────────────────────────────────────────────────
# 常量（与 prismatic/vla/constants.py 中 CRANE 系列对应）
# ─────────────────────────────────────────────────────────────────────────────
CRANE_NUM_ACTIONS_CHUNK = 8    # 预测未来 8 步
CRANE_ACTION_DIM        = 4    # [ΔX, ΔY, ΔZ, gripper]
CRANE_POSE_DIM          = 4    # [ΔX_norm, ΔY_norm, ΔZ_norm, dist_norm]
CRANE_CONTEXT_SIZE      = 3    # 历史帧数（不含当前帧）
CRANE_IMAGE_SIZE        = 224  # 相机图像输入分辨率
CRANE_BEV_SIZE          = 96   # 雷达 BEV 分辨率

# 图像归一化（ImageNet）
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

img_transform = T.Compose([
    T.Resize((CRANE_IMAGE_SIZE, CRANE_IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMG_MEAN, std=IMG_STD),
])


# ─────────────────────────────────────────────────────────────────────────────
# 模型加载
# ─────────────────────────────────────────────────────────────────────────────
def load_cranevla(model_path: str, device: torch.device) -> CraneVLA:
    """加载 CraneVLA 模型权重。"""
    model = CraneVLA(
        context_size=CRANE_CONTEXT_SIZE,
        len_traj_pred=CRANE_NUM_ACTIONS_CHUNK,
        obs_encoding_size=512,
        nhead=8,
        num_layers=6,
        crane_pose_dim=CRANE_POSE_DIM,
    )
    ckpt_path = Path(model_path)
    if ckpt_path.exists():
        print(f"Loading CraneVLA checkpoint: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu")
        # 兼容 DDP 保存格式
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"[WARNING] 未找到权重文件 {ckpt_path}，使用随机初始化（仅用于调试）")

    model.eval().to(device)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 单步推理
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_single_step(
    model: CraneVLA,
    obs_frame_buffer: list,    # list of PIL.Image，长度 = context_size+1（最新帧在最后）
    goal_img_pil: Image.Image,
    bev_tensor: torch.Tensor,  # (1, 3, BEV_H, BEV_W)  已归一化
    pose_4d: torch.Tensor,     # (1, 4)
    feat_text: torch.Tensor,   # (1, 512)
    modality_id: int,
    device: torch.device,
) -> tuple:
    """
    单步前向推理。

    Returns:
        action_pred : (8, 4) tensor — 预测的 8 步动作 [ΔX, ΔY, ΔZ, gripper]
        dist_pred   : float         — 预测剩余距离（归一化）
    """
    # ── 组合历史帧 + 当前帧 → (1, 3*(ctx+1), H, W)
    frame_tensors = [img_transform(f) for f in obs_frame_buffer]   # 每个 (3, H, W)
    obs_imgs = torch.cat(frame_tensors, dim=0).unsqueeze(0).to(device)  # (1, 3*(ctx+1), H, W)

    # ── 目标图像
    goal_tensor = img_transform(goal_img_pil).unsqueeze(0).to(device)  # (1, 3, H, W)

    # ── modality_id
    mid_tensor = torch.tensor([modality_id], dtype=torch.long, device=device)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        action_pred, dist_pred, _ = model(
            obs_imgs=obs_imgs,
            goal_pose=pose_4d.to(device),
            bev_radar=bev_tensor.to(device),
            goal_img=goal_tensor,
            modality_id=mid_tensor,
            feat_text=feat_text.to(device),
        )

    return action_pred[0].float().cpu(), float(dist_pred[0].cpu())


# ─────────────────────────────────────────────────────────────────────────────
# 可视化保存
# ─────────────────────────────────────────────────────────────────────────────
def save_visualization(
    cur_img: Image.Image,
    goal_img: Image.Image,
    bev_tensor: torch.Tensor,
    action_pred: torch.Tensor,
    control_cmd: dict,
    task_info: str,
    save_path: str,
):
    """保存当前推理状态的可视化图。"""
    fig = plt.figure(figsize=(24, 12), dpi=80)
    gs = gridspec.GridSpec(2, 3, figure=fig)

    # 当前相机图像
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(np.array(cur_img))
    ax1.set_title("当前相机图像 (Current Camera)", fontsize=12)
    ax1.axis("off")

    # 目标钢卷参考图
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.imshow(np.array(goal_img))
    ax2.set_title("目标钢卷参考图 (Goal Coil)", fontsize=12)
    ax2.axis("off")

    # 雷达 BEV 俯视图
    ax3 = fig.add_subplot(gs[:, 1])
    bev_vis = bev_tensor[0].cpu().numpy()  # (3, H, W)
    # 反归一化用于显示
    mean = np.array(IMG_MEAN).reshape(3, 1, 1)
    std  = np.array(IMG_STD).reshape(3, 1, 1)
    bev_vis = (bev_vis * std + mean).clip(0, 1)
    ax3.imshow(bev_vis.transpose(1, 2, 0))
    ax3.set_title("Airy 雷达 BEV 俯视图", fontsize=12)
    ax3.axis("off")

    # 预测轨迹（XY 平面）
    ax4 = fig.add_subplot(gs[0, 2])
    traj = action_pred.cpu().numpy()  # (8, 4)
    ax4.plot(
        np.insert(traj[:, 1], 0, 0),   # Y 轴（小车，横向）
        np.insert(traj[:, 0], 0, 0),   # X 轴（大车，纵向）
        "bo-", linewidth=2, markersize=6, label="预测轨迹"
    )
    ax4.plot(0, 0, "gs", markersize=10, label="当前位置")
    ax4.set_xlabel("小车方向 Y (m)", fontsize=10)
    ax4.set_ylabel("大车方向 X (m)", fontsize=10)
    ax4.set_title("三轴预测轨迹 (XY 平面)", fontsize=12)
    ax4.legend(fontsize=9)
    ax4.grid(True)

    # Z 轴（抓手）轨迹
    ax5 = fig.add_subplot(gs[1, 2])
    steps = np.arange(len(traj))
    ax5.plot(steps, traj[:, 2], "r^-", linewidth=2, markersize=6, label="抓手 Z")
    ax5.plot(steps, traj[:, 3], "g+-", linewidth=2, markersize=6, label="夹爪状态")
    ax5.axhline(0, color="k", linewidth=0.5)
    ax5.set_xlabel("预测步数", fontsize=10)
    ax5.set_ylabel("归一化值", fontsize=10)
    ax5.set_title("抓手高度 & 夹爪预测", fontsize=12)
    ax5.legend(fontsize=9)
    ax5.grid(True)

    # 控制指令文字
    cmd_text = (
        f"调度任务: {task_info}\n"
        f"大车速度  v_bridge : {control_cmd['v_bridge']:+.3f} m/s\n"
        f"小车速度  v_trolley: {control_cmd['v_trolley']:+.3f} m/s\n"
        f"抓手速度  v_hoist  : {control_cmd['v_hoist']:+.3f} m/s\n"
        f"夹爪指令  gripper  : {'夹紧 ↓' if control_cmd['gripper'] > 0 else '松开 ↑'}"
    )
    fig.text(0.02, 0.02, cmd_text, fontsize=10,
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
             verticalalignment="bottom")

    plt.tight_layout()
    plt.savefig(save_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] 保存可视化图: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 主推理循环
# ─────────────────────────────────────────────────────────────────────────────
class CraneInference:
    """
    完整航车推理会话管理类。

    用法：
        infer = CraneInference(model_path="./crane_checkpoints/cranevla.pth")
        infer.set_task(task_json_str)
        while not done:
            cmd = infer.step(camera_pil, radar_dict, encoder_xyz)
            send_to_robot(cmd)
            done = infer.check_done(encoder_xyz)
    """

    def __init__(
        self,
        model_path: str = "./crane_checkpoints/cranevla.pth",
        save_dir: str = "./crane_output",
        device_id: int = 0,
        bridge_range: float = 50.0,
        trolley_range: float = 20.0,
        hoist_range: float = 10.0,
        max_bridge_speed: float = 0.5,
        max_trolley_speed: float = 0.3,
        max_hoist_speed: float = 0.2,
        dt: float = 0.1,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(
            f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"
        )
        print(f"[CraneVLA] 使用设备: {self.device}")

        # ── 加载模型
        self.model = load_cranevla(model_path, self.device)

        # ── 辅助模块
        self.pose_normalizer = PoseNormalizer(bridge_range, trolley_range, hoist_range)
        self.denormalizer = ActionDenormalizer(
            bridge_range, trolley_range, hoist_range,
            max_bridge_speed, max_trolley_speed, max_hoist_speed, dt
        )
        self.dispatch_parser = DispatchParser()
        self.clip_encoder = CLIPTextEncoder(device=self.device)
        self.bev_cfg = WorkspaceConfig()

        # ── 运行状态
        self.frame_buffer: list = []   # PIL Image 历史帧
        self.goal_img: Image.Image = None
        self.feat_text: torch.Tensor = None
        self.task_sm: TaskStateMachine = None
        self.task: object = None
        self.step_count: int = 0

    def set_task(
        self,
        task_input,                        # str(JSON) | dict | CraneTask
        goal_img: Image.Image = None,
    ):
        """
        设置新的调度任务。

        Args:
            task_input: JSON 字符串 / dict / CraneTask 对象
            goal_img: 目标钢卷参考图（PIL），None 时使用黑色图
        """
        if isinstance(task_input, str):
            try:
                self.task = self.dispatch_parser.from_json(task_input)
            except json.JSONDecodeError:
                self.task = self.dispatch_parser.from_text(task_input)
        elif isinstance(task_input, dict):
            self.task = self.dispatch_parser.from_dict(task_input)
        else:
            self.task = task_input  # 已经是 CraneTask

        self.task_sm = TaskStateMachine(self.task)
        self.frame_buffer = []
        self.step_count = 0

        # CLIP 文本特征
        self.feat_text = self.clip_encoder.encode(self.task.language_prompt)
        print(f"[任务] {self.task.task_id} | {self.task.language_prompt}")
        print(f"[任务] 目标坐标: {self.task.target_xyz}")

        # 目标图像
        if goal_img is not None:
            self.goal_img = goal_img
        else:
            self.goal_img = Image.new("RGB", (CRANE_IMAGE_SIZE, CRANE_IMAGE_SIZE), (0, 0, 0))

    @torch.no_grad()
    def step(
        self,
        camera_pil: Image.Image,     # 当前相机帧
        radar_data,                  # dict/ndarray/path — Airy 雷达数据
        encoder_xyz: np.ndarray,     # (3,) [x_bridge, y_trolley, z_hoist] 编码器读数 (m)
    ) -> dict:
        """
        单步推理，返回控制指令。

        Returns:
            {
              "v_bridge":  float,  # 大车速度 (m/s)
              "v_trolley": float,  # 小车速度 (m/s)
              "v_hoist":   float,  # 抓手速度 (m/s)
              "gripper":   int,    # +1=夹紧, -1=松开
              "stage":     str,    # 当前任务阶段
              "done":      bool,   # 是否完成
            }
        """
        assert self.task is not None, "请先调用 set_task() 设置任务"

        # ── 1. 更新状态机，获取当前目标坐标和模态
        done = self.task_sm.update(encoder_xyz)
        target_xyz, modality_id = self.task_sm.get_target_xyz()

        if done:
            return {
                "v_bridge": 0.0, "v_trolley": 0.0,
                "v_hoist": 0.0, "gripper": -1,
                "stage": "IDLE", "done": True,
            }

        # ── 2. 更新相机帧缓冲区（保持最近 context_size+1 帧）
        self.frame_buffer.append(camera_pil)
        if len(self.frame_buffer) > CRANE_CONTEXT_SIZE + 1:
            self.frame_buffer.pop(0)
        # 不足时用第一帧填充
        while len(self.frame_buffer) < CRANE_CONTEXT_SIZE + 1:
            self.frame_buffer.insert(0, self.frame_buffer[0])

        # ── 3. 处理雷达 BEV
        bev_tensor = airy_frame_to_tensor(radar_data, self.bev_cfg, self.device)

        # ── 4. 归一化位姿
        pose_tensor = self.pose_normalizer.to_tensor(
            encoder_xyz, target_xyz, device=self.device
        )

        # ── 5. 确定语言特征（仅语言相关模态使用，其余用零向量）
        if modality_id in (7, 8, 9):
            feat_text = self.feat_text
        else:
            feat_text = self.clip_encoder.zero_feature()

        # ── 6. 模型推理
        action_pred, dist = run_single_step(
            model=self.model,
            obs_frame_buffer=self.frame_buffer,
            goal_img_pil=self.goal_img,
            bev_tensor=bev_tensor,
            pose_4d=pose_tensor,
            feat_text=feat_text,
            modality_id=modality_id,
            device=self.device,
        )

        # ── 7. 动作解归一化为速度指令
        cmd = self.denormalizer.to_velocity(action_pred)
        cmd["stage"] = self.task_sm.current_stage
        cmd["done"]  = False

        # ── 8. 夹爪逻辑覆盖（GRIP/RELEASE 阶段强制控制）
        stage = self.task_sm.current_stage
        if stage == "GRIP":
            cmd["gripper"] = 1    # 强制夹紧
            cmd["v_bridge"] = 0.0
            cmd["v_trolley"] = 0.0
            cmd["v_hoist"] = 0.0
        elif stage == "RELEASE":
            cmd["gripper"] = -1   # 强制松开
            cmd["v_bridge"] = 0.0
            cmd["v_trolley"] = 0.0
            cmd["v_hoist"] = 0.0

        # ── 9. 可视化（每 10 步保存一次）
        if self.step_count % 10 == 0:
            save_visualization(
                cur_img=camera_pil,
                goal_img=self.goal_img,
                bev_tensor=bev_tensor,
                action_pred=action_pred,
                control_cmd=cmd,
                task_info=f"{self.task.task_id} | {stage}",
                save_path=str(self.save_dir / f"step_{self.step_count:05d}.jpg"),
            )

        self.step_count += 1
        print(
            f"[Step {self.step_count:4d}] {stage:12s} | "
            f"vx={cmd['v_bridge']:+.3f} vy={cmd['v_trolley']:+.3f} "
            f"vz={cmd['v_hoist']:+.3f} grip={cmd['gripper']:+d} | "
            f"dist={dist:.3f}"
        )
        return cmd

    def check_done(self, encoder_xyz: np.ndarray) -> bool:
        """检查任务是否完成（调用 step 后也可用此函数确认）。"""
        return self.task_sm.update(encoder_xyz)


# ─────────────────────────────────────────────────────────────────────────────
# Demo / 快速验证
# ─────────────────────────────────────────────────────────────────────────────
def run_demo():
    """使用 dummy 数据进行功能验证，无需真实硬件。"""
    print("=" * 60)
    print("CraneVLA Demo — 使用 dummy 数据验证推理流水线")
    print("=" * 60)

    # ── 构造 dummy 相机图像
    dummy_cam = Image.new("RGB", (CRANE_IMAGE_SIZE, CRANE_IMAGE_SIZE), (80, 100, 120))

    # ── 构造 dummy Airy 雷达点云（随机模拟钢铁厂环境）
    rng = np.random.default_rng(42)
    n_pts = 5000
    dummy_radar = {
        "x": rng.uniform(-20, 20, n_pts).astype(np.float32),
        "y": rng.uniform(-10, 10, n_pts).astype(np.float32),
        "z": rng.uniform(0.0, 7.0, n_pts).astype(np.float32),
        "intensity": rng.uniform(30, 255, n_pts).astype(np.float32),
    }

    # ── 构造 dummy 编码器读数
    current_xyz = np.array([5.0, 3.0, 6.0], dtype=np.float32)

    # ── 调度指令
    task_json = json.dumps({
        "task_id": "DEMO_001",
        "coil_id": "C-2024-0001",
        "action":  "pick",
        "bay":     "A",
        "row":     3,
        "slot":    2,
        "floor":   0,
    })

    # ── 初始化推理器（随机权重）
    infer = CraneInference(
        model_path="./crane_checkpoints/cranevla.pth",  # 不存在则用随机权重
        save_dir="./crane_output",
        device_id=0,
    )
    infer.set_task(task_json)

    # ── 仿真 5 步
    for i in range(5):
        print(f"\n── 第 {i+1} 步 ──")
        cmd = infer.step(dummy_cam, dummy_radar, current_xyz)
        if cmd["done"]:
            print("任务已完成！")
            break
        # 模拟简单位移（实际由编码器反馈）
        current_xyz[0] += cmd["v_bridge"]  * 0.1
        current_xyz[1] += cmd["v_trolley"] * 0.1
        current_xyz[2] += cmd["v_hoist"]   * 0.1
        current_xyz = current_xyz.clip(
            [0, 0, 0], [50, 20, 7.5]
        )

    print("\nDemo 完成！检查 crane_output/ 目录查看可视化结果。")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CraneVLA 航车推理脚本")
    parser.add_argument("--demo", action="store_true",
                        help="运行 dummy 数据 demo（不需要真实硬件）")
    parser.add_argument("--model_path", type=str,
                        default="./crane_checkpoints/cranevla.pth",
                        help="CraneVLA 权重路径")
    parser.add_argument("--task_json", type=str, default=None,
                        help="调度任务 JSON 字符串")
    parser.add_argument("--save_dir", type=str, default="./crane_output",
                        help="可视化输出目录")
    parser.add_argument("--device", type=int, default=0,
                        help="CUDA device id")
    args = parser.parse_args()

    if args.demo:
        run_demo()
        return

    # ── 实际推理（接入真实硬件 SDK）
    if args.task_json is None:
        print("请通过 --task_json 传入调度指令，或使用 --demo 进行功能验证。")
        parser.print_help()
        return

    infer = CraneInference(
        model_path=args.model_path,
        save_dir=args.save_dir,
        device_id=args.device,
    )
    infer.set_task(args.task_json)

    print("\n推理器就绪，等待硬件数据接入...")
    print("请在 CraneInference.step() 中接入：")
    print("  - 单目相机 → PIL.Image")
    print("  - Airy 雷达 SDK 输出 → dict{'x','y','z','intensity'}")
    print("  - 三轴编码器读数 → np.ndarray([x, y, z])")


if __name__ == "__main__":
    main()
