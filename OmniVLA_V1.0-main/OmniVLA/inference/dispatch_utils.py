"""
dispatch_utils.py — 调度指令解析与钢卷位置管理
================================================
钢铁厂航车调度系统接口：
  1. 接收 MES/WMS 系统下发的调度指令（JSON 或文本格式）
  2. 解析目标钢卷 ID → 物理 3D 坐标（大车X, 小车Y, 绳索Z）
  3. 生成 CraneVLA 的语言 prompt 和目标位姿
  4. 生成 CLIP 文本特征

典型指令格式：
  {
    "task_id":   "TASK_20260511_001",
    "coil_id":   "C-2024-8845",
    "action":    "pick",             // "pick" | "place"
    "bay":       "A",                // 跨间编号
    "row":       3,                  // 排号（大车方向）
    "slot":      2,                  // 列号（小车方向）
    "floor":     0,                  // 层号（0=地面）
    "target_xyz": [12.5, -4.0, 0.5] // 可选：直接指定物理坐标
  }
"""

from __future__ import annotations

import json
import re
import numpy as np
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

# torch 仅 CLIPTextEncoder 用（推理/训练）。采集端无 torch 时提供占位，
# 使 DispatchParser 仍可被导入。
try:
    import torch
except Exception:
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

        @staticmethod
        def device(*args, **kwargs):
            return None

    torch = _TorchStub()  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# 厂房跨间布局配置（根据实际厂房图纸调整）
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CraneLayoutConfig:
    """钢铁厂跨间几何布局参数（单位：米）"""

    # 大车（X 轴）：跨间长度方向，原点在轨道起点
    bridge_origin_x: float = 0.0
    bridge_slot_spacing: float = 3.0    # 排间距（钢卷摆放间隔）
    bridge_max_x: float = 50.0

    # 小车（Y 轴）：跨间宽度方向，原点在操作侧轨道
    trolley_origin_y: float = 0.0
    trolley_slot_spacing: float = 2.0   # 列间距
    trolley_max_y: float = 20.0

    # 抓手（Z 轴）：吊钩高度，0 = 地面，向上为正
    hoist_pickup_z: float = 0.5        # 抓取高度（钢卷顶面）
    hoist_travel_z: float = 6.0        # 空中转运高度（安全高度）
    hoist_max_z: float = 7.5

    # 跨间起始坐标（多跨间时用偏移区分）
    bay_offsets: Dict[str, float] = None

    def __post_init__(self):
        if self.bay_offsets is None:
            # 默认三个跨间：A/B/C，沿大车 X 轴方向排列
            self.bay_offsets = {"A": 0.0, "B": 52.0, "C": 104.0}


DEFAULT_LAYOUT = CraneLayoutConfig()


# ─────────────────────────────────────────────────────────────────────────────
# 调度任务数据结构
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CraneTask:
    task_id: str
    coil_id: str
    action: str          # "pick" or "place"
    bay: str
    row: int
    slot: int
    floor: int
    target_xyz: np.ndarray    # (3,) 物理坐标 [x_bridge, y_trolley, z_hoist]
    language_prompt: str
    priority: int = 1         # 1=普通, 2=紧急
    pickup_xyz: Optional[np.ndarray] = None  # "place" 时的放置坐标


# ─────────────────────────────────────────────────────────────────────────────
# 指令解析器
# ─────────────────────────────────────────────────────────────────────────────
class DispatchParser:
    """将调度指令解析为 CraneTask 对象。"""

    def __init__(self, layout: CraneLayoutConfig = DEFAULT_LAYOUT):
        self.layout = layout

    def row_slot_to_xyz(
        self,
        bay: str,
        row: int,
        slot: int,
        floor: int = 0,
    ) -> np.ndarray:
        """
        将（跨间, 排, 列, 层）转换为物理 3D 坐标。

        钢卷摆放坐标系（右手系）：
          X = 大车方向（行号）
          Y = 小车方向（列号）
          Z = 抓手方向（层号）
        """
        lyt = self.layout
        bay_offset_x = lyt.bay_offsets.get(bay, 0.0)
        x = bay_offset_x + lyt.bridge_origin_x + (row - 1) * lyt.bridge_slot_spacing
        y = lyt.trolley_origin_y + (slot - 1) * lyt.trolley_slot_spacing
        # 层号：每层约 1 个钢卷直径（约 1.8m 等，此处简化为 1.5m/层）
        z = lyt.hoist_pickup_z + floor * 1.5
        x = float(np.clip(x, 0, lyt.bridge_max_x))
        y = float(np.clip(y, 0, lyt.trolley_max_y))
        z = float(np.clip(z, 0, lyt.hoist_max_z))
        return np.array([x, y, z], dtype=np.float32)

    def build_language_prompt(self, task: dict) -> str:
        """生成 CLIP/LLM 友好的语言调度指令字符串。"""
        action_str = "pick up" if task.get("action", "pick") == "pick" else "place"
        coil_id = task.get("coil_id", "unknown")
        bay = task.get("bay", "?")
        row = task.get("row", 0)
        slot = task.get("slot", 0)
        return (
            f"{action_str} steel coil {coil_id} "
            f"at bay {bay} row {row} slot {slot}"
        )

    def from_dict(self, data: Dict[str, Any]) -> CraneTask:
        """从字典解析调度任务。"""
        bay   = str(data.get("bay", "A"))
        row   = int(data.get("row", 1))
        slot  = int(data.get("slot", 1))
        floor = int(data.get("floor", 0))

        # 优先使用直接指定坐标
        if "target_xyz" in data and data["target_xyz"] is not None:
            target_xyz = np.array(data["target_xyz"], dtype=np.float32)
        else:
            target_xyz = self.row_slot_to_xyz(bay, row, slot, floor)

        prompt = data.get("language_prompt") or self.build_language_prompt(data)

        pickup_xyz = None
        if "pickup_xyz" in data and data["pickup_xyz"] is not None:
            pickup_xyz = np.array(data["pickup_xyz"], dtype=np.float32)

        return CraneTask(
            task_id=str(data.get("task_id", "TASK_UNKNOWN")),
            coil_id=str(data.get("coil_id", "COIL_UNKNOWN")),
            action=str(data.get("action", "pick")),
            bay=bay,
            row=row,
            slot=slot,
            floor=floor,
            target_xyz=target_xyz,
            language_prompt=prompt,
            priority=int(data.get("priority", 1)),
            pickup_xyz=pickup_xyz,
        )

    def from_json(self, json_str: str) -> CraneTask:
        """从 JSON 字符串解析调度任务。"""
        data = json.loads(json_str)
        return self.from_dict(data)

    def from_text(self, text: str) -> CraneTask:
        """
        从自然语言文本解析调度任务（简单规则匹配，生产环境可替换为 LLM）。

        支持格式示例：
          "抓取钢卷 C-2024-8845，跨间A 第3排 第2列"
          "pick coil C-2024-8845 at bay A row 3 slot 2"
        """
        text = text.strip()
        # 英文格式
        en_match = re.search(
            r"(pick|place)\s+(?:coil\s+)?(\S+)\s+at\s+bay\s+([A-Z])\s+row\s+(\d+)\s+slot\s+(\d+)",
            text, re.IGNORECASE
        )
        if en_match:
            action, coil_id, bay, row, slot = en_match.groups()
            return self.from_dict({
                "action": action.lower(), "coil_id": coil_id,
                "bay": bay.upper(), "row": int(row), "slot": int(slot)
            })

        # 中文格式
        zh_action = "pick" if ("抓取" in text or "取" in text) else "place"
        coil_match = re.search(r"钢卷\s*([\w\-]+)", text)
        bay_match  = re.search(r"跨间\s*([A-Za-z])", text)
        row_match  = re.search(r"第?\s*(\d+)\s*排", text)
        slot_match = re.search(r"第?\s*(\d+)\s*列", text)
        return self.from_dict({
            "action":   zh_action,
            "coil_id":  coil_match.group(1) if coil_match else "UNKNOWN",
            "bay":      bay_match.group(1).upper() if bay_match else "A",
            "row":      int(row_match.group(1)) if row_match else 1,
            "slot":     int(slot_match.group(1)) if slot_match else 1,
        })


# ─────────────────────────────────────────────────────────────────────────────
# CLIP 文本特征提取
# ─────────────────────────────────────────────────────────────────────────────
class CLIPTextEncoder:
    """
    使用 OpenAI CLIP 将调度语言 prompt 编码为 512 维文本特征。
    与 OmniVLA_edge 的 CLIP 文本编码器完全一致。
    """

    def __init__(
        self,
        clip_model_name: str = "ViT-B/32",
        device: torch.device = torch.device("cpu"),
    ):
        import clip as openai_clip
        self.model, _ = openai_clip.load(clip_model_name, device=device)
        self.model.eval()
        self.device = device
        self._tokenize = openai_clip.tokenize

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        """
        Returns:
            feat: (1, 512) float32 L2 归一化文本特征
        """
        tokens = self._tokenize([text]).to(self.device)
        feat = self.model.encode_text(tokens).float()
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat  # (1, 512)

    @torch.no_grad()
    def encode_batch(self, texts: list) -> torch.Tensor:
        """Returns: (B, 512)"""
        tokens = self._tokenize(texts).to(self.device)
        feat = self.model.encode_text(tokens).float()
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat

    def zero_feature(self) -> torch.Tensor:
        """无语言指令时返回零向量（对应 modality_id ≠ 7/8/9）"""
        return torch.zeros(1, 512, device=self.device)


# ─────────────────────────────────────────────────────────────────────────────
# 任务状态机
# ─────────────────────────────────────────────────────────────────────────────
class TaskStateMachine:
    """
    三轴联动任务的阶段管理：
      IDLE → APPROACH_XY → DESCEND → GRIP → ASCEND → TRANSFER → PLACE → RELEASE → IDLE

    每个阶段对应不同的 modality_id 和目标位姿。
    """

    STAGES = [
        "IDLE",
        "APPROACH_XY",   # 大车小车移动到目标正上方
        "DESCEND",       # 抓手下降到抓取高度
        "GRIP",          # 夹爪闭合
        "ASCEND",        # 抓手提升到安全高度
        "TRANSFER",      # 大车小车移动到放置点正上方
        "PLACE",         # 抓手下降到放置高度
        "RELEASE",       # 夹爪松开
    ]

    def __init__(
        self,
        task: CraneTask,
        layout: CraneLayoutConfig = DEFAULT_LAYOUT,
        xy_tol: float = 0.1,    # XY 到位容差 (m)
        z_tol: float = 0.05,    # Z 到位容差 (m)
    ):
        self.task = task
        self.layout = layout
        self.xy_tol = xy_tol
        self.z_tol = z_tol
        self.stage_idx = 0
        self.gripper_closed = False

    @property
    def current_stage(self) -> str:
        return self.STAGES[self.stage_idx]

    def get_target_xyz(self) -> Tuple[np.ndarray, int]:
        """
        返回当前阶段的目标坐标和推荐 modality_id。

        Returns:
            target_xyz : (3,) 目标物理坐标
            modality_id: 推荐模态（根据当前阶段信息充分性选择）
        """
        lyt = self.layout
        tgt = self.task.target_xyz  # 目标钢卷位置
        safe_z = lyt.hoist_travel_z
        pick_z = tgt[2]
        place_z = lyt.hoist_pickup_z

        stage = self.current_stage
        if stage == "IDLE":
            return tgt.copy(), 4  # pose only

        elif stage == "APPROACH_XY":
            # 目标: 在安全高度对准 XY，使用 BEV + pose
            xyz = np.array([tgt[0], tgt[1], safe_z], dtype=np.float32)
            return xyz, 1  # BEV + pose

        elif stage == "DESCEND":
            # 目标: 下降到钢卷，使用相机图像 + pose
            xyz = np.array([tgt[0], tgt[1], pick_z], dtype=np.float32)
            return xyz, 5  # pose + goal_img

        elif stage == "GRIP":
            # 当前位置不动，只闭合夹爪，使用语言指令
            xyz = tgt.copy()
            return xyz, 7  # language only

        elif stage == "ASCEND":
            # 提升到安全高度
            xyz = np.array([tgt[0], tgt[1], safe_z], dtype=np.float32)
            return xyz, 4  # pose only

        elif stage == "TRANSFER":
            # 移动到放置点
            place = self.task.pickup_xyz if self.task.pickup_xyz is not None else tgt
            xyz = np.array([place[0], place[1], safe_z], dtype=np.float32)
            return xyz, 1  # BEV + pose

        elif stage == "PLACE":
            place = self.task.pickup_xyz if self.task.pickup_xyz is not None else tgt
            xyz = np.array([place[0], place[1], place_z], dtype=np.float32)
            return xyz, 4  # pose only

        elif stage == "RELEASE":
            place = self.task.pickup_xyz if self.task.pickup_xyz is not None else tgt
            return place.copy(), 7  # language only

        return tgt.copy(), 4

    def update(self, current_xyz: np.ndarray) -> bool:
        """
        根据当前坐标判断是否进入下一阶段。

        Returns:
            True: 任务完成
        """
        if self.stage_idx >= len(self.STAGES) - 1:
            return True

        target_xyz, _ = self.get_target_xyz()
        stage = self.current_stage
        xy_err = np.linalg.norm(current_xyz[:2] - target_xyz[:2])
        z_err  = abs(current_xyz[2] - target_xyz[2])

        advance = False
        if stage in ("APPROACH_XY", "TRANSFER"):
            advance = (xy_err < self.xy_tol)
        elif stage in ("DESCEND", "PLACE"):
            advance = (xy_err < self.xy_tol and z_err < self.z_tol)
        elif stage in ("ASCEND",):
            advance = (z_err < self.z_tol)
        elif stage in ("GRIP", "RELEASE"):
            # 夹爪动作由外部信号确认，此处简单推进
            advance = True

        if advance:
            self.stage_idx = min(self.stage_idx + 1, len(self.STAGES) - 1)
            print(f"[TaskSM] → {self.current_stage}")

        return self.stage_idx >= len(self.STAGES) - 1


# ─────────────────────────────────────────────────────────────────────────────
# 快速测试
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = DispatchParser()

    # 从 JSON 解析
    json_cmd = json.dumps({
        "task_id": "TASK_001",
        "coil_id": "C-2024-8845",
        "action": "pick",
        "bay": "A",
        "row": 3,
        "slot": 2,
        "floor": 0,
    })
    task = parser.from_json(json_cmd)
    print(f"任务: {task.task_id} | 指令: {task.language_prompt}")
    print(f"目标坐标: {task.target_xyz}")

    # 状态机
    sm = TaskStateMachine(task)
    while True:
        target, mid = sm.get_target_xyz()
        print(f"阶段: {sm.current_stage} | 目标: {target} | modality: {mid}")
        done = sm.update(target)  # 模拟瞬间到达
        if done:
            print("任务完成！")
            break
