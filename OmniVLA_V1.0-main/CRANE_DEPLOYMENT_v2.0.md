# CraneVLA 钢铁厂航车智能控制系统 — 完整部署操作手册

> **平台**: NVIDIA Jetson AGX Orin 64GB\
> **算法框架**: CraneVLA（基于 OmniVLA 改造）\
> **控制目标**: 三轴联动（大车 X / 小车 Y / 抓手 Z）+ 夹爪\
> **推理目标**: ≤ 80ms @ 10Hz

***

## 目录

1. [系统架构总览](#1-系统架构总览)
2. [硬件连接与确认](#2-硬件连接与确认)
3. [训练服务器：环境搭建](#3-训练服务器环境搭建)
4. [数据采集：遥操作录制](#4-数据采集遥操作录制)
5. [模型训练](#5-模型训练)
6. [模型导出与优化](#6-模型导出与优化)
7. [AGX Orin：系统环境搭建](#7-agx-orin系统环境搭建)
8. [AGX Orin：TensorRT 引擎转换](#8-agx-orintensorrt-引擎转换)
9. [AGX Orin：ROS2 节点部署](#9-agx-orinros2-节点部署)
10. [系统联调与测试](#10-系统联调与测试)
11. [生产运行与监控](#11-生产运行与监控)
12. [常见问题排查](#12-常见问题排查)
13. [配置参数速查表](#13-配置参数速查表)

***

## 1. 系统架构总览

```
┌──────────────────────────────────────────────────────────────┐
│                   钢铁厂航车控制系统                           │
├──────────────────────────────────────────────────────────────┤
│  输入层                                                        │
│  ┌──────────┐  ┌──────────────┐  ┌────────────┐             │
│  │单目相机   │  │ Airy 毫米波  │  │ 三轴编码器 │             │
│  │224×224   │  │ 雷达点云     │  │ [X, Y, Z]  │             │
│  └────┬─────┘  └──────┬───────┘  └─────┬──────┘             │
│       │               │                │                      │
│  ┌────▼───────────────▼────────────────▼──────────────────┐  │
│  │              AGX Orin 64GB 推理引擎                      │  │
│  │                                                          │  │
│  │  相机历史帧(4×)    BEV俯视图(96×96)   位姿(4D)           │  │
│  │   EfficientNet ──► EfficientNet ──► PoseEncoder         │  │
│  │   [TRT FP16]       [TRT FP16]        [TRT FP16]         │  │
│  │        │                │                │              │  │
│  │  ──────▼────────────────▼────────────────▼────────────  │  │
│  │  Transformer Decoder (6层, 8头, 512维) [TorchScript FP16]│  │
│  │  ──────────────────────────────────────────────────────  │  │
│  │        │                                                 │  │
│  │   Action Head (MLP) → (8步 × 4维)                       │  │
│  │   [ΔX大车, ΔY小车, ΔZ抓手, gripper] × 8步预测           │  │
│  └──────────────────────────────┬───────────────────────────┘  │
│                                 │                              │
│  ┌──────────────────────────────▼──────────────────────────┐  │
│  │              ROS2 控制节点 (10Hz)                         │  │
│  │  /crane/cmd_vel: [v_bridge, v_trolley, v_hoist, gripper] │  │
│  └──────────────────────────────┬───────────────────────────┘  │
│                                 │                              │
├─────────────────────────────────┼──────────────────────────────┤
│  输出层（PLC / 变频器接口）       │                              │
│  ┌──────────┐  ┌──────────┐  ┌─▼──────────┐                  │
│  │大车变频器 │  │小车变频器 │  │ 抓手控制器 │                  │
│  │(Modbus)  │  │(Modbus)  │  │ (CAN/IO)   │                  │
│  └──────────┘  └──────────┘  └────────────┘                  │
└──────────────────────────────────────────────────────────────┘

调度指令 (MES/WMS) ──► /crane/dispatch (ROS2) ──► 任务状态机
```

### 数据流时序（单步推理 < 80ms）

| 阶段          | 操作                     | 耗时 (估算)           |
| ----------- | ---------------------- | ----------------- |
| 相机采集        | GigE/USB3 → PIL        | \~5ms             |
| 雷达采集        | Airy SDK → PointCloud2 | \~10ms            |
| BEV 投影      | 点云 → 96×96 图           | \~3ms             |
| 视觉编码        | EfficientNet×3 TRT     | \~20ms            |
| Transformer | 6层注意力 FP16             | \~8ms             |
| 动作解码        | MLP → 速度指令             | \~1ms             |
| **合计**      | <br />                 | **\~47ms（≈20Hz）** |

***

## 2. 硬件连接与确认

### 2.1 硬件清单

| 设备      | 型号/规格                  | 连接方式          |
| ------- | ---------------------- | ------------- |
| 计算单元    | Jetson AGX Orin 64GB   | -             |
| 单目相机    | 分辨率 ≥ 720p, 帧率 ≥ 30fps | GigE 或 USB3.0 |
| Airy 雷达 | 毫米波/激光雷达，支持 ROS2 驱动    | USB3.0 或 以太网  |
| 三轴编码器   | 绝对值编码器，精度 ≤ 1cm        | RS485/Modbus  |
| 存储      | NVMe SSD ≥ 256GB       | M.2           |
| 网络      | 工业以太网（传输数据/调度指令）       | RJ45          |

### 2.2 连接确认

本节目标：把“硬件是否在线、数据是否在流动、单位/坐标是否一致”在上电后 5 分钟内确认完。

```bash
# 1) Jetson/Orin 算力与功耗状态
# Jetson 上通常没有 nvidia-smi（或信息不全），推荐用 tegrastats/nvpmodel
sudo tegrastats --interval 1000 --count 1
sudo nvpmodel -q

# 2) 相机设备是否枚举成功
v4l2-ctl --list-devices
ls -l /dev/video*

# 3) 雷达设备是否枚举成功（按你的接入方式二选一）
# 3.1 以网口/SDK 方式：先确认网络链路
ip a
ping <radar_ip>
# 3.2 以 USB/串口方式
ls -l /dev/ttyUSB* /dev/ttyACM* /dev/ttyTHS*

# 4) 编码器（Modbus RTU/RS485）串口是否存在
ls -l /dev/ttyUSB* /dev/ttyS* /dev/ttyTHS*
# 若无权限：把当前用户加入 dialout 组并重新登录
# sudo usermod -aG dialout $USER

# 5) ROS1 层确认（驱动起来后）
rostopic list | egrep "crane/(camera|radar|encoders)"
rostopic hz /crane/camera/image_raw
rostopic hz /crane/radar/pointcloud
rostopic echo /crane/encoders -n 1
```

***

## 3. 训练服务器：环境搭建

> 在有 H100/A100 GPU 的服务器上执行以下步骤

### 3.1 创建 Conda 环境

```bash
# 使用项目已有的 omnivla 环境
conda activate omnivla

# 验证关键依赖
python -c "import torch; print(torch.__version__)"  # >= 2.1.0
python -c "import clip; print('CLIP OK')"
python -c "from efficientnet_pytorch import EfficientNet; print('EfficientNet OK')"
```

### 3.2 验证 CraneVLA 代码

```bash
# 进入仓库内的 OmniVLA 目录（以你的实际路径为准）
cd <OMNIVLA_REPO>/OmniVLA

# 运行 Demo（验证代码、权重、依赖可用）
python inference/run_cranevla.py --demo
```

若 Demo 无法运行，优先检查：
- `python -c "import torch; print(torch.cuda.is_available())"` 是否为 True
- 模型权重是否已按项目要求下载/放置到正确目录

预期输出：

```
[CraneVLA] 使用设备: cuda:0
[任务] DEMO_001 | pick up steel coil C-2024-0001 at bay A row 3 slot 2
[Step    1] IDLE  | vx=... vy=... vz=... grip=...
Demo 完成！
```

***

## 4. 数据采集：遥操作录制

> 首次运行前必须收集真实的航车遥操作数据用于训练

### 4.1 数据收集方案

在 Orin 上挂载数据盘，操作员手动驾驶航车时同步录制。

```bash
# Orin 端：确保有足够存储空间
df -h /data
# 建议至少 100GB 可用

# 创建数据目录
mkdir -p /data/crane_dataset/train
mkdir -p /data/crane_dataset/val
```

### 4.2 数据采集（ROS1 推荐）

项目已提供 ROS1 采集节点 [collect_data_ros1.py](OmniVLA/inference/deploy/collect_data_ros1.py)，订阅传感器与 `/crane/cmd_vel`（遥操作指令作为训练标签），自动调用 `DataCollector` 保存 `.pkl`。

**前提**：遥操作节点必须发布 `/crane/cmd_vel`，格式 `[v_bridge, v_trolley, v_hoist, gripper]`（前三个单位 m/s，夹爪 ±1）。

```bash
source /opt/ros/noetic/setup.bash
mkdir -p /data/crane_dataset/train /data/crane_dataset/val

cd /opt/cranevla/code
python3 inference/deploy/collect_data_ros1.py \
    _save_dir:=/data/crane_dataset/train \
    _rate:=10.0 \
    _modality_id:=1 \
    '_task_json:={"task_id":"TRAIN_001","coil_id":"C-001","action":"pick","bay":"A","row":3,"slot":2}'

# 操作员手动驾驶，开录/停录：
rosservice call /crane/collect/start
rosservice call /crane/collect/stop

# 或通过 dispatch 自动开录：
rostopic pub /crane/dispatch std_msgs/String \
  "data: '{\"task_id\":\"TRAIN_001\",\"coil_id\":\"C-001\",\"action\":\"pick\",\"bay\":\"A\",\"row\":3,\"slot\":2}'" -1
```

**采集参数**：

| 参数 | 默认 | 说明 |
|------|------|------|
| `~save_dir` | `/data/crane_dataset/train` | 保存目录 |
| `~rate` | `10.0` | 采集频率 Hz |
| `~modality_id` | `1` | BEV+位姿 |
| `~cmd_is_normalized` | `false` | cmd_vel 是否已是 [-1,1] |
| `~max_bridge_speed` 等 | 0.5/0.3/0.2 | 速度归一化分母 |

**调试用 rosbag**（正式采 pkl 前验证同步）：

```bash
rosbag record /crane/camera/image_raw /crane/radar/pointcloud \
    /crane/encoders /crane/cmd_vel -O /data/logs/crane_$(date +%Y%m%d_%H%M%S)
```

### 4.2b 数据采集接入点（手动接入 DataCollector）

`DataCollector` 已在 [dataset_cranevla.py](OmniVLA/inference/dataset_cranevla.py) 内实现。若不用采集节点，需自行在遥操作回路里每 10Hz 喂入 4 类数据：
- `camera_pil`：PIL.Image（RGB）
- `radar_data`：np.ndarray，形状 (N,4) = [x,y,z,intensity]
- `encoder_xyz`：np.ndarray，形状 (3,) = [X_bridge, Y_trolley, Z_hoist]，单位 m
- `action_4d`：np.ndarray，形状 (4,) = [vx_norm, vy_norm, vz_norm, gripper]

其中 `vx_norm/vy_norm/vz_norm` 是“速度归一化值”，约定为：
- `vx_norm = v_bridge / max_bridge_speed`，范围建议裁剪到 [-1, 1]
- `vy_norm = v_trolley / max_trolley_speed`
- `vz_norm = v_hoist / max_hoist_speed`
- `gripper`：-1=松开，+1=夹紧

最小接入范例（把 `...` 替换成你实际的相机/雷达/遥控输入）：

```python
from inference.dataset_cranevla import DataCollector
import numpy as np

collector = DataCollector(save_dir="/data/crane_dataset/train")

task = {
    "task_id": "TRAIN_001",
    "coil_id": "C-001",
    "action": "pick",
    "bay": "A",
    "row": 3,
    "slot": 2,
    "language_prompt": "pick up steel coil at bay A row 3 slot 2",
}
collector.start_recording(task, modality_id=1)

max_speeds = np.array([0.5, 0.3, 0.2], dtype=np.float32)  # 与联调/部署限速一致

try:
    while True:
        camera_pil = ...                 # PIL.Image
        radar_np   = ...                 # (N,4) float32
        encoder_xyz = ...                # (3,) float32, m

        v_cmd_mps = ...                  # (3,) m/s = [v_bridge, v_trolley, v_hoist]
        v_norm = np.clip(v_cmd_mps / max_speeds, -1.0, 1.0).astype(np.float32)
        gripper = 1 if ... else -1
        action_4d = np.array([v_norm[0], v_norm[1], v_norm[2], gripper], dtype=np.float32)

        collector.record_step(camera_pil, radar_np, encoder_xyz, action_4d)
except KeyboardInterrupt:
    pass

collector.stop_recording()
```

建议：采集频率与上线控制频率一致（默认 10Hz），并在每条轨迹里保证时间步间隔近似恒定。

### 4.3 数据量建议

| 场景   | 轨迹数量    | 说明            |
| ---- | ------- | ------------- |
| 最低可用 | 200 条   | 每条约 50\~200 步 |
| 推荐   | 1000 条  | 覆盖各种钢卷位置和模态   |
| 充分训练 | 5000 条+ | 包含异常恢复、不同光照等  |

### 4.4 数据质量检查

```bash
python - << 'EOF'
import pickle
from pathlib import Path

data_dir = Path("/data/crane_dataset/train")
pkls = list(data_dir.glob("*.pkl"))
print(f"共 {len(pkls)} 条轨迹")

for pkl in pkls[:5]:
    with open(pkl, "rb") as f:
        traj = pickle.load(f)
    T = len(traj["encoder_xyz"])
    print(f"  {pkl.name}: {T} 步 | 指令: {traj['language_prompt'][:40]}")
EOF
```

***

## 5. 模型训练

> 在训练服务器（H100）上执行

### 5.1 单卡训练

```bash
cd /home/beijing202/HYM/OmniVLA/OmniVLA
conda activate omnivla

python inference/train_cranevla.py \
    --data_dir /data/crane_dataset/train \
    --val_dir  /data/crane_dataset/val \
    --output_dir ./crane_checkpoints \
    --epochs 100 \
    --batch_size 16 \
    --lr 3e-4
```

### 5.2 多卡训练（4× H100 DDP）

```bash
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc-per-node=4 \
    inference/train_cranevla.py \
    --data_dir /data/crane_dataset/train \
    --val_dir  /data/crane_dataset/val \
    --output_dir ./crane_checkpoints \
    --epochs 100 \
    --batch_size 8 \
    --lr 3e-4
```

### 5.3 训练监控

```bash
# 实时查看训练日志
tail -f train.log

# 使用 wandb（可选）
pip install wandb
wandb login
# 在 train_cranevla.py 中添加 wandb.init(project="cranevla")
```

### 5.4 训练完成标志

- 验证损失趋于稳定（通常 30\~50 epoch 后）
- 最佳权重自动保存到 `./crane_checkpoints/cranevla.pth`
- `l_xyz < 0.05` 且 `l_grip < 0.3` 表示模型训练有效

***

## 6. 模型导出与优化

> 在训练服务器上完成 ONNX 导出，在 Orin 上完成 TRT 转换

### 6.1 导出 ONNX（训练服务器）

```bash
cd /home/beijing202/HYM/OmniVLA/OmniVLA
conda activate omnivla

python inference/deploy/export_onnx.py \
    --model_path ./crane_checkpoints/cranevla.pth \
    --output_dir ./crane_deploy \
    --opset 17
```

导出后检查文件：

```
crane_deploy/
  obs_encoder.onnx     # ~20MB
  bev_encoder.onnx     # ~20MB
  goal_encoder.onnx    # ~20MB
  clip_text.onnx       # ~300MB
  transformer_head.pt  # ~50MB (TorchScript)
  model_config.json    # 超参配置
```

### 6.2 传输到 Orin

```bash
# 从训练服务器传输（替换 <orin_ip> 为实际 IP）
rsync -avz --progress ./crane_deploy/ orin@<orin_ip>:/opt/cranevla/deploy/
rsync -avz --progress ./crane_checkpoints/cranevla.pth orin@<orin_ip>:/opt/cranevla/
```

***

## 7. AGX Orin：系统环境搭建

> 以下所有命令在 AGX Orin 上执行

### 7.1 确认 JetPack 版本

```bash
cat /etc/nv_tegra_release
# 推荐: JetPack 5.1.3 或 JetPack 6.x
```

### 7.2 安装 PyTorch for Jetson

```bash
# 参考 NVIDIA 官方文档安装适配 Orin 的 PyTorch
# https://developer.nvidia.com/embedded/downloads

# JetPack 5.x (PyTorch 2.1 for Jetson):
wget https://nvidia.box.com/shared/static/<...>/torch-2.1.0-cp38-cp38-linux_aarch64.whl
pip install torch-2.1.0-cp38-cp38-linux_aarch64.whl

# 验证
python -c "import torch; print(torch.cuda.is_available())"  # True
python -c "import torch; print(torch.cuda.get_device_name())"  # Orin
```

### 7.3 安装 Python 依赖

```bash
pip install \
    efficientnet_pytorch \
    openai-clip \
    onnxruntime-gpu \
    numpy pillow scipy

# 安装 pycuda（TRT 推理必须）
pip install pycuda
```

### 7.4 安装 ROS2 Humble

```bash
# Ubuntu 20.04 (JetPack 5.x)
sudo apt update && sudo apt install -y software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install -y curl gnupg lsb-release

sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
    http://packages.ros.org/ros2/ubuntu $(source /etc/os-release && echo $UBUNTU_CODENAME) main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install -y ros-humble-desktop ros-humble-cv-bridge ros-humble-sensor-msgs-py

echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 7.5 拷贝 CraneVLA 代码到 Orin（注意目录层级）

`ros2_crane_node.py` 会把 `/opt/cranevla/code` 加入 Python 路径，并期望存在：
- `/opt/cranevla/code/inference/`

因此需要把仓库里的 `OmniVLA/` 目录内容同步到 `/opt/cranevla/code/`（而不是再多一层 `OmniVLA/OmniVLA/`）。

```bash
# 创建工作目录
sudo mkdir -p /opt/cranevla
sudo chown $USER /opt/cranevla
mkdir -p /opt/cranevla/code

# 在 Orin 上执行：从训练服务器/代码服务器拉取 OmniVLA 目录
# 把 <server_user>/<server_ip>/<repo_root> 替换成你的实际值
rsync -avz --progress <server_user>@<server_ip>:/path/to/OmniVLA_V1.0-main/OmniVLA/ /opt/cranevla/code/

# 自检：应存在 inference 目录
ls -la /opt/cranevla/code/inference
```

***

## 8. AGX Orin：TensorRT 引擎转换

> 必须在 Orin 本机执行（TRT 引擎与硬件绑定）

### 8.1 确认 TensorRT 版本

```bash
python -c "import tensorrt; print(tensorrt.__version__)"
# 需要 >= 8.5

# 或查看 trtexec
trtexec --version
```

### 8.2 转换视觉编码器

```bash
cd /opt/cranevla/deploy

# obs_encoder（相机图像编码器）
trtexec \
    --onnx=obs_encoder.onnx \
    --saveEngine=obs_encoder.trt \
    --fp16 \
    --minShapes=image:1x3x224x224 \
    --optShapes=image:1x3x224x224 \
    --maxShapes=image:4x3x224x224 \
    --verbose 2>&1 | tail -20

# bev_encoder（BEV 雷达编码器）
trtexec \
    --onnx=bev_encoder.onnx \
    --saveEngine=bev_encoder.trt \
    --fp16 \
    --minShapes=image:1x3x96x96 \
    --optShapes=image:1x3x96x96 \
    --maxShapes=image:1x3x96x96 \
    --verbose 2>&1 | tail -20

# goal_encoder（目标图像编码器）
trtexec \
    --onnx=goal_encoder.onnx \
    --saveEngine=goal_encoder.trt \
    --fp16 \
    --minShapes=image:1x3x224x224 \
    --optShapes=image:1x3x224x224 \
    --maxShapes=image:1x3x224x224 \
    --verbose 2>&1 | tail -20

echo "TRT 引擎转换完成！"
ls -lh *.trt
```

### 8.3 转换 CLIP 文本编码器（可选）

```bash
# CLIP 文本编码器每任务运行一次后缓存，也可不转 TRT
trtexec \
    --onnx=clip_text.onnx \
    --saveEngine=clip_text.trt \
    --fp16 \
    --verbose 2>&1 | tail -20
```

### 8.4 性能基准测试

```bash
# 测试视觉编码器延迟
trtexec \
    --loadEngine=obs_encoder.trt \
    --shapes=image:1x3x224x224 \
    --iterations=100

# 运行 CraneVLA 整体基准
cd /opt/cranevla/code
python inference/deploy/cranevla_orin.py \
    --deploy_dir /opt/cranevla/deploy \
    --benchmark
```

**目标延迟**（AGX Orin 64GB，FP16）：

| 子模块                   | 目标延迟                |
| --------------------- | ------------------- |
| obs\_encoder (×4 历史帧) | < 20ms              |
| bev\_encoder          | < 8ms               |
| Transformer           | < 10ms              |
| **总推理**               | **< 50ms (≥ 20Hz)** |

***

## 9. AGX Orin：ROS1 节点部署（推荐）

### 9.1 目录布局

- `/opt/cranevla/code/`：代码根目录（含 `inference/`）
- `/opt/cranevla/deploy/`：ONNX/TRT/TorchScript 与 `model_config.json`
- `/opt/cranevla/crane_params_ros1.yaml`：ROS1 参数

脚本：
- 推理节点：[ros1_crane_node.py](OmniVLA/inference/deploy/ros1_crane_node.py)
- 采集节点：[collect_data_ros1.py](OmniVLA/inference/deploy/collect_data_ros1.py)

```bash
cd /opt/cranevla/code
python3 -c "import inference; print('OK')"
```

### 9.2 加载参数

参数模板：[crane_params_ros1.yaml](OmniVLA/inference/deploy/crane_params_ros1.yaml)

```bash
source /opt/ros/noetic/setup.bash
rosparam load /opt/cranevla/crane_params_ros1.yaml
```

### 9.3 启动顺序（输入先就绪 → 推理后启动）

```bash
# 终端 1：相机
source /opt/ros/noetic/setup.bash
rosrun usb_cam usb_cam_node _video_device:=/dev/video0 \
  image:=/crane/camera/image_raw

# 终端 2：雷达（按实际驱动替换）
# rosrun airy_ros airy_node _cloud_topic:=/crane/radar/pointcloud

# 终端 3：编码器节点（发布 /crane/encoders，单位 m）
# rosrun crane_hw encoder_node

# 终端 4：CraneVLA 推理
source /opt/ros/noetic/setup.bash
rosparam load /opt/cranevla/crane_params_ros1.yaml
cd /opt/cranevla/code
python3 inference/deploy/ros1_crane_node.py
```

### 9.4 验证话题

```bash
rostopic list | egrep "^/crane/"
rostopic info /crane/camera/image_raw
rostopic info /crane/encoders
rostopic hz /crane/camera/image_raw
rostopic hz /crane/cmd_vel
rostopic echo /crane/encoders -n 1
rostopic echo /crane/status -n 1 | python3 -m json.tool
```

### 9.5 发送调度指令

```bash
rostopic pub /crane/dispatch std_msgs/String \
  "data: '{\"task_id\":\"TEST_001\",\"coil_id\":\"C-001\",\"action\":\"pick\",\"bay\":\"A\",\"row\":3,\"slot\":2,\"floor\":0}'" -1

# 或直接指定坐标
rostopic pub /crane/dispatch std_msgs/String \
  "data: '{\"task_id\":\"TEST_XYZ\",\"coil_id\":\"C-TEST\",\"action\":\"pick\",\"target_xyz\":[12.5,4.0,0.5]}'" -1
```

### 9.6 紧急停止 / 暂停

```bash
rosservice call /crane/emergency_stop
rosservice call /crane/set_task "data: false"   # 暂停
rosservice call /crane/set_task "data: true"    # 恢复
```

***

## 9B. AGX Orin：ROS2 节点部署（备选）

> 若仍使用 ROS2 Humble，请参考本节；当前项目默认 ROS1。

### 9B.1 目录布局与运行方式（推荐：直接运行脚本）

本项目的 ROS2 节点实现是一个可直接运行的 Python 脚本：
- [ros2_crane_node.py](file:///c:/Users/fzhm/Desktop/OmniVLA_V1.0-main/OmniVLA/inference/deploy/ros2_crane_node.py)

推荐在 Orin 上按下面的“固定目录布局”放置代码与模型，避免 colcon 打包不完整导致的运行失败。

**固定目录布局（建议）**
- `/opt/cranevla/code/`：代码根目录，要求其中存在 `inference/` 目录
- `/opt/cranevla/deploy/`：ONNX/TRT/TorchScript 与 `model_config.json`
- `/opt/cranevla/crane_params.yaml`：ROS2 参数

**快速自检（确保 Python 能找到 inference 包）**

```bash
cd /opt/cranevla/code
python3 -c "import inference; import os; print('inference=', os.path.dirname(inference.__file__))"
# 预期输出类似：inference=/opt/cranevla/code/inference
```

若你确实需要 `ros2 run` 的方式运行，可以后续再把脚本封装成 ament_python 包；联调阶段优先用下面的“直接运行”方式最省事。

### 9.2 配置 ROS2 参数文件

创建 `/opt/cranevla/crane_params.yaml`：

```yaml
cranevla_node:
  ros__parameters:
    # 模型部署目录
    deploy_dir: "/opt/cranevla/deploy"
    
    # 控制频率（Hz）
    control_frequency: 10.0
    
    # 速度限制（m/s）—— 根据实际航车额定速度调整
    max_bridge_speed:  0.5    # 大车最大速度
    max_trolley_speed: 0.3    # 小车最大速度
    max_hoist_speed:   0.2    # 抓手最大速度
    
    # 工作空间尺寸（m）—— 根据实际跨间尺寸调整
    bridge_range:  50.0
    trolley_range: 20.0
    hoist_range:   10.0
    
    # 到位容差（m）
    xy_tolerance: 0.10
    z_tolerance:  0.05
```

### 9.3 启动节点（按“输入先就绪 → 推理后启动”的顺序）

```bash
# 终端 1：相机驱动（示例：usb_cam；GigE 相机按你的驱动替换）
source /opt/ros/humble/setup.bash
ros2 run usb_cam usb_cam_node_exe \
  --ros-args -p video_device:=/dev/video0 \
  -r image_raw:=/crane/camera/image_raw

# 终端 2：雷达驱动（示例：Airy 官方 ROS2 驱动；按实际替换/重映射）
source /opt/ros/humble/setup.bash
ros2 launch airy_ros2 airy.launch.py \
  -r /airy/pointcloud:=/crane/radar/pointcloud

# 终端 3：编码器节点（需要你对接 PLC/Modbus/IO，自行实现或复用现有包）
# 要求最终发布：/crane/encoders  (std_msgs/Float64MultiArray)  data=[X,Y,Z]，单位 m
# ros2 run <your_pkg> <your_encoder_node>

# 终端 4：CraneVLA 推理节点（推荐直接运行脚本）
source /opt/ros/humble/setup.bash
cd /opt/cranevla/code
python3 inference/deploy/ros2_crane_node.py \
  --ros-args --params-file /opt/cranevla/crane_params.yaml

# 如需在日志中查看每步 latency_ms（debug 日志里输出），加 log-level：
# python3 inference/deploy/ros2_crane_node.py \
#   --ros-args --params-file /opt/cranevla/crane_params.yaml \
#   --log-level cranevla_node:=debug
```

### 9.4 验证话题（把“类型/频率/内容”一次性确认）

```bash
# 1) 话题是否存在
ros2 topic list | egrep "^/crane/"

# 2) 消息类型是否符合约定（非常关键，类型不对就会收不到/解析失败）
ros2 topic info /crane/camera/image_raw
ros2 topic info /crane/radar/pointcloud
ros2 topic info /crane/encoders
ros2 topic info /crane/dispatch
ros2 topic info /crane/cmd_vel
ros2 topic info /crane/status

# 3) 频率是否稳定
ros2 topic hz /crane/camera/image_raw      # 建议 ≥ 10Hz
ros2 topic hz /crane/radar/pointcloud      # 建议 ≥ 10Hz（按雷达能力调整）
ros2 topic hz /crane/encoders              # 建议 ≥ 10Hz
ros2 topic hz /crane/cmd_vel               # 预期 ≈ control_frequency

# 4) 内容抽查
# /crane/encoders: Float64MultiArray data=[X_bridge, Y_trolley, Z_hoist]，单位 m
ros2 topic echo /crane/encoders --once

# /crane/cmd_vel: Float64MultiArray data=[v_bridge, v_trolley, v_hoist, gripper]
# 其中前三个单位 m/s；gripper：-1 松开，+1 夹紧
ros2 topic echo /crane/cmd_vel --once

# /crane/status: String(JSON)，可用 json.tool 格式化查看 stage/target/cmd 等字段
ros2 topic echo /crane/status --once | python3 -m json.tool
```

### 9.5 发送调度指令测试（JSON 字段说明 + 两种发布方式）

`/crane/dispatch` 是 `std_msgs/String`，内容为 JSON。最常用字段：
- `task_id`：任务 ID
- `coil_id`：钢卷 ID（用于日志/追踪）
- `action`：`pick` 或 `place`
- `bay/row/slot/floor`：用于内部规则把货位转换成物理坐标
- `target_xyz`（可选）：直接给定物理坐标 `[X, Y, Z]`（单位 m），优先级高于 bay/row/slot
- `language_prompt`（可选）：不给则自动生成英文 prompt

```bash
# 方式 1：命令行发送（注意 JSON 需要转义）
ros2 topic pub /crane/dispatch std_msgs/msg/String \
  '{data: "{\"task_id\":\"TEST_001\",\"coil_id\":\"C-001\",\"action\":\"pick\",\"bay\":\"A\",\"row\":3,\"slot\":2,\"floor\":0}"}' \
  --once

# 方式 1-b：直接指定 target_xyz（绕过货位到坐标的映射，联调时更直观）
ros2 topic pub /crane/dispatch std_msgs/msg/String \
  '{data: "{\"task_id\":\"TEST_XYZ\",\"coil_id\":\"C-TEST\",\"action\":\"pick\",\"target_xyz\":[12.5,4.0,0.5]}"}' \
  --once

# 方式 2：Python 脚本发送（推荐，避免转义）
python3 - << 'EOF'
import rclpy, json
from rclpy.node import Node
from std_msgs.msg import String

rclpy.init()
node = Node("dispatch_sender")
pub = node.create_publisher(String, "/crane/dispatch", 10)

msg = String()
msg.data = json.dumps({
    "task_id": "TEST_001",
    "coil_id": "C-2024-0001",
    "action": "pick",
    "bay": "A",
    "row": 3,
    "slot": 2,
    "floor": 0,
    # "target_xyz": [12.5, 4.0, 0.5],
    # "language_prompt": "pick up steel coil C-2024-0001 at bay A row 3 slot 2",
})

import time; time.sleep(1)
pub.publish(msg)
print("调度指令已发送")
rclpy.shutdown()
EOF
```

若你使用 bay/row/slot→xyz 的映射，请在 [dispatch_utils.py](file:///c:/Users/fzhm/Desktop/OmniVLA_V1.0-main/OmniVLA/inference/dispatch_utils.py) 中按厂房实际尺寸校准 `CraneLayoutConfig`（间距、跨间偏移、Z 高度等）。

***

## 10. 系统联调与测试

### 10.1 分阶段测试流程

**阶段 1：离线功能验证**

```bash
# 不需要真实硬件，使用 dummy 数据验证推理流水线
python /opt/cranevla/code/inference/run_cranevla.py --demo
```

**阶段 2：传感器接入验证**

```bash
# 确认相机图像可视化
ros2 run rqt_image_view rqt_image_view /crane/camera/image_raw

# 确认 BEV 雷达投影（可在 RViz2 中查看 /crane/viz/action）
rviz2
```

**阶段 3：仿真模式（编码器 mock）**

```bash
# 以固定频率发布 mock 编码器数据
ros2 topic pub /crane/encoders std_msgs/msg/Float64MultiArray \
    '{data: [5.0, 3.0, 6.0]}' --rate 10
```

**阶段 4：手动验证单步指令**

```bash
# 查看实时控制输出（应在 ±0.5 m/s 以内）
ros2 topic echo /crane/cmd_vel
```

**阶段 5：空载实机测试**

```bash
# 确保无钢卷负载，先以低速测试
# 修改 crane_params.yaml：
#   max_bridge_speed: 0.1   # 临时限速为正常速度的 20%
#   max_trolley_speed: 0.06
#   max_hoist_speed: 0.04
```

**阶段 6：有载全流程测试**

- 确认安全栏到位
- 操作员全程监护
- 逐步提高限速至额定值

### 10.2 紧急停止测试

```bash
# 触发紧急停止（测试 e-stop 功能）
ros2 service call /crane/emergency_stop std_srvs/srv/Trigger {}

# 确认 /crane/cmd_vel 输出全零
ros2 topic echo /crane/cmd_vel --once
# 预期: data: [0.0, 0.0, 0.0, 0.0]
```

### 10.3 精度验证

```bash
# 记录编码器误差统计（运行 10 次定点任务后分析）
python3 - << 'EOF'
import numpy as np
target = np.array([6.0, 4.0, 0.5])   # 目标坐标（根据实际调整）
reached = [
    # 粘贴实际到达坐标
    [5.95, 3.98, 0.52],
    [6.02, 4.01, 0.49],
]
errors = np.abs(np.array(reached) - target)
print(f"XY 定位误差: 均值={errors[:,:2].mean():.3f}m  最大={errors[:,:2].max():.3f}m")
print(f"Z 定位误差:  均值={errors[:,2].mean():.3f}m  最大={errors[:,2].max():.3f}m")
EOF
```

***

## 11. 生产运行与监控

### 11.1 开机自启动（systemd）

创建 `/etc/systemd/system/cranevla.service`：

```ini
[Unit]
Description=CraneVLA 航车智能控制服务
After=network.target

[Service]
Type=simple
User=orin
Environment="ROS_DOMAIN_ID=42"
ExecStartPre=/bin/bash -c "source /opt/ros/humble/setup.bash"
ExecStart=/bin/bash -c "source /opt/ros/humble/setup.bash && \
    python /opt/cranevla/code/inference/deploy/ros2_crane_node.py \
    --ros-args --params-file /opt/cranevla/crane_params.yaml"
Restart=on-failure
RestartSec=5s
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable cranevla.service
sudo systemctl start cranevla.service

# 查看日志
journalctl -u cranevla.service -f
```

### 11.2 性能监控

```bash
# GPU/CPU 使用率（Orin 专用工具）
sudo tegrastats --interval 1000

# ROS2 话题频率监控
ros2 topic hz /crane/cmd_vel     # 预期 ≈ 10 Hz
ros2 topic hz /crane/status      # 预期 ≈ 10 Hz

# 推理延迟统计
# 说明：当前 /crane/status 不包含 latency_ms 字段（status 里只发 stage/encoder/target/cmd/step）。
# 你可以用两种方式拿到延迟：
# 方式 A（联调推荐）：开启 debug 日志，在节点控制台/系统日志里看每步 lat=xxms
#   python3 inference/deploy/ros2_crane_node.py ... --log-level cranevla_node:=debug
# 方式 B（离线评估推荐）：直接跑 Orin 基准测试脚本输出均值/P95
#   python3 /opt/cranevla/code/inference/deploy/cranevla_orin.py --deploy_dir /opt/cranevla/deploy --benchmark
```

### 11.3 日志记录建议

```bash
# 记录全部推理输入/输出（调试用，生产时关闭以节省 IO）
ros2 bag record \
    /crane/camera/image_raw \
    /crane/cmd_vel \
    /crane/status \
    /crane/encoders \
    -o /data/logs/crane_bag_$(date +%Y%m%d_%H%M%S)
```

***

## 12. 常见问题排查

### Q1: TRT 引擎转换失败

```
错误: [TensorRT] ERROR: CUDA error: no kernel image is available
```

**原因**: ONNX opset 版本不兼容\
**解决**: 重新导出，降低 opset 版本

```bash
python inference/deploy/export_onnx.py --opset 13
```

### Q2: 推理延迟超过 100ms

```
[Benchmark] 均值: 130ms
```

**排查步骤**:

1. 确认已加载 TRT 引擎（而非 ONNX Runtime 降级）
2. 检查 GPU 功耗模式：`sudo nvpmodel -m 0`（最大性能模式）
3. 确认 CPU 频率：`sudo jetson_clocks`（锁定最高频率）

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### Q3: 相机图像回调丢帧

```
[WARN] 相机回调异常: timeout
```

**解决**:

- 增大 QoS 队列深度
- 降低相机分辨率或帧率（推理只需 10 fps）
- 使用独立线程处理图像预处理

### Q4: ROS2 节点无法收到雷达数据

**检查步骤**:

```bash
ros2 topic hz /crane/radar/pointcloud   # 是否在发布
ros2 topic info /crane/radar/pointcloud  # 消息类型是否匹配
```

### Q5: 夹爪动作不符合预期

**检查**:

- 确认模型训练时的夹爪动作归一化约定（-1=松开，+1=夹紧）
- 检查 PLC/IO 接口的高低电平对应关系
- 在 GRIP/RELEASE 阶段，`ros2_crane_node.py` 会强制覆盖 AI 输出

### Q6: 模型预测轨迹偏差大

**解决**: 收集更多真实数据，特别是：

- 模型泛化差的钢卷位置（边缘位置、不同光照）
- 增加 `modality_id=1`（BEV + 位姿）的训练样本比例
- 考虑在 OmniVLA-original 骨干上微调（而非从头训练）

***

## 13. 配置参数速查表

### 模型超参（`model_config.json`）

| 参数                  | 默认值 | 说明                      |
| ------------------- | --- | ----------------------- |
| `context_size`      | 3   | 历史帧数（不含当前帧），共 4 帧       |
| `len_traj_pred`     | 8   | 预测未来步数                  |
| `obs_encoding_size` | 512 | 特征向量维度                  |
| `crane_pose_dim`    | 4   | 位姿输入维度 \[ΔX,ΔY,ΔZ,dist] |
| `num_modalities`    | 10  | 模态组合数（0-9）              |

### 工作空间参数（`crane_params.yaml`）

| 参数                  | 建议值      | 说明         |
| ------------------- | -------- | ---------- |
| `bridge_range`      | 根据实测     | 大车全程（m）    |
| `trolley_range`     | 根据实测     | 小车全程（m）    |
| `hoist_range`       | 根据实测     | 抓手行程（m）    |
| `max_bridge_speed`  | 0.3\~1.0 | 联调初期取 0.1  |
| `max_trolley_speed` | 0.2\~0.5 | 联调初期取 0.06 |
| `max_hoist_speed`   | 0.1\~0.3 | 联调初期取 0.04 |
| `xy_tolerance`      | 0.10     | XY 到位容差（m） |
| `z_tolerance`       | 0.05     | Z 到位容差（m）  |

### modality\_id 速查

| ID | 激活模态           | 推荐使用场景       |
| -- | -------------- | ------------ |
| 0  | BEV 雷达 only    | 全局定位，信号充足时   |
| 1  | BEV + 位姿       | 常用：大车/小车对准阶段 |
| 2  | BEV + 目标图      | 视觉定位辅助       |
| 3  | BEV + 位姿 + 目标图 | 精定位阶段        |
| 4  | 位姿 only        | 简单定点移动       |
| 5  | 位姿 + 目标图       | 下降/精确对准阶段    |
| 6  | 目标图 only       | 视觉 servo     |
| 7  | 语言 only        | 夹爪开合指令       |
| 8  | 语言 + 位姿        | 调度指令 + 坐标引导  |
| 9  | 语言 + 目标图       | 语义导航         |

***

## 附录 A：文件清单

```
OmniVLA/inference/
├── model_cranevla.py         # CraneVLA 神经网络模型
├── radar_utils.py            # Airy 雷达 BEV 预处理
├── dispatch_utils.py         # 调度指令解析 + 任务状态机
├── run_cranevla.py           # PC/服务器推理入口（带 Demo）
├── dataset_cranevla.py       # 训练数据集 + 数据录制工具
├── train_cranevla.py         # 模型训练脚本（DDP 支持）
└── deploy/
    ├── __init__.py
    ├── export_onnx.py        # ONNX 导出脚本（服务器端）
    ├── cranevla_orin.py      # AGX Orin TRT 优化推理引擎
    ├── ros1_crane_node.py    # ROS1 控制节点（推荐）
    ├── collect_data_ros1.py  # ROS1 遥操作数据采集
    ├── crane_params_ros1.yaml
    └── ros2_crane_node.py    # ROS2 Humble 控制节点（备选）

OmniVLA/
└── CRANE_DEPLOYMENT.md       # 本文档
```

***

## 附录 B：版本兼容矩阵

| 组件                   | 版本               | 备注                                 |
| -------------------- | ---------------- | ---------------------------------- |
| JetPack              | 5.1.3 / 6.x      | 推荐 5.1.3 (更成熟)                     |
| CUDA                 | 11.4+ / 12.x     | <br />                             |
| TensorRT             | 8.5+ / 9.x       | <br />                             |
| PyTorch (Jetson)     | 2.1.0            | 需从 NVIDIA 官方下载                     |
| ROS2                 | Humble Hawksbill | Ubuntu 20.04                       |
| Python               | 3.8 / 3.10       | <br />                             |
| EfficientNet-PyTorch | latest           | `pip install efficientnet_pytorch` |
| OpenAI CLIP          | latest           | `pip install openai-clip`          |

***

*文档版本: v1.0 | 最后更新: 2026-05-11*\
*维护: 基于 OmniVLA (UC Berkeley / Toyota) 改造，面向钢铁厂航车场景*
