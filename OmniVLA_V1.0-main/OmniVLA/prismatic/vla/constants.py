"""
Important constants for VLA training and evaluation.

Attempts to automatically identify the correct constants to set based on the Python command used to launch
training or evaluation. If it is unclear, defaults to using the LIBERO simulation benchmark constants.
"""
import sys
from enum import Enum

# Llama 2 token constants
IGNORE_INDEX = -100
ACTION_TOKEN_BEGIN_IDX = 31743
STOP_INDEX = 2  # '</s>'


# Defines supported normalization schemes for action and proprioceptive state.
class NormalizationType(str, Enum):
    # fmt: off
    NORMAL = "normal"               # Normalize to Mean = 0, Stdev = 1
    BOUNDS = "bounds"               # Normalize to Interval = [-1, 1]
    BOUNDS_Q99 = "bounds_q99"       # Normalize [quantile_01, ..., quantile_99] --> [-1, ..., 1]
    # fmt: on


# Define constants for each robot platform
OMNIVLA_CONSTANTS = {
    "NUM_ACTIONS_CHUNK": 8,
    "ACTION_DIM": 4,
    "POSE_DIM": 4,
    "ACTION_PROPRIO_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
}

constants = OMNIVLA_CONSTANTS    

# Assign constants to global variables
NUM_ACTIONS_CHUNK = constants["NUM_ACTIONS_CHUNK"]
ACTION_DIM = constants["ACTION_DIM"]
POSE_DIM = constants["POSE_DIM"]
ACTION_PROPRIO_NORMALIZATION_TYPE = constants["ACTION_PROPRIO_NORMALIZATION_TYPE"]

# Print which robot platform constants are being used (for debugging)
print(f"Using OmniVLA constants:")
print(f"  NUM_ACTIONS_CHUNK = {NUM_ACTIONS_CHUNK}")
print(f"  ACTION_DIM = {ACTION_DIM}")
print(f"  POSE_DIM = {POSE_DIM}")
print(f"  ACTION_PROPRIO_NORMALIZATION_TYPE = {ACTION_PROPRIO_NORMALIZATION_TYPE}")
print("If needed, manually set the correct constants in `prismatic/vla/constants.py`!")


# ─────────────────────────────────────────────────────────────────────────────
# 钢铁厂航车 (CraneVLA) 专用常量
# ─────────────────────────────────────────────────────────────────────────────
CRANEVLA_CONSTANTS = {
    # 动作空间：[ΔX大车, ΔY小车, ΔZ抓手, gripper夹爪]
    "CRANE_NUM_ACTIONS_CHUNK": 8,
    "CRANE_ACTION_DIM": 4,
    # 位姿空间：[ΔX_norm, ΔY_norm, ΔZ_norm, dist_norm]（与 POSE_DIM=4 保持一致）
    "CRANE_POSE_DIM": 4,
    "CRANE_ACTION_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
    # 相机输入
    "CRANE_IMAGE_SIZE": 224,
    "CRANE_CONTEXT_SIZE": 3,   # 历史帧数（不含当前帧）
    # Airy 雷达 BEV 输入
    "CRANE_BEV_SIZE": 96,
    "CRANE_BEV_CHANNELS": 3,   # [反射强度, 高度均值, 点密度]
    # 物理工作空间（米），根据实际跨间尺寸修改
    "CRANE_BRIDGE_RANGE":  50.0,   # 大车全程
    "CRANE_TROLLEY_RANGE": 20.0,   # 小车全程
    "CRANE_HOIST_RANGE":   10.0,   # 抓手行程
    # 速度限制（m/s）
    "CRANE_MAX_BRIDGE_SPEED":  0.5,
    "CRANE_MAX_TROLLEY_SPEED": 0.3,
    "CRANE_MAX_HOIST_SPEED":   0.2,
    # modality_id 定义（0-9，与 OmniVLA 原始保持对齐）
    # 0: BEV雷达only  1: BEV+位姿  2: BEV+目标图  3: BEV+位姿+目标图
    # 4: 位姿only     5: 位姿+目标图  6: 目标图only
    # 7: 语言only     8: 语言+位姿  9: 语言+目标图
    "CRANE_NUM_MODALITIES": 10,
}
