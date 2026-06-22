#!/bin/bash
# ============================================
# CraneVLA 航车数据采集辅助脚本
#
# 用法:
#   ./collect_data.sh help          显示帮助
#   ./collect_data.sh prep          创建数据目录
#   ./collect_data.sh check         验证 /crane/* 话题
#   ./collect_data.sh bridge        启动雷达+相机桥接（后台）
#   ./collect_data.sh mock          启动 Mock 编码器/遥操作（联调用）
#   ./collect_data.sh collector     启动采集节点
#   ./collect_data.sh start         开始录制
#   ./collect_data.sh stop          停止并保存
#   ./collect_data.sh bag           试录 rosbag（30秒提示）
#   ./collect_data.sh status        查看已录轨迹数量
#   ./collect_data.sh stop-all      停止 bridge/mock 后台进程
#
# 典型流程（多终端）:
#   T1: ./startup.sh
#   T2: ./collect_data.sh bridge
#   T3: 启动 encoder/teleop 节点（或 ./collect_data.sh mock）
#   T4: ./collect_data.sh check
#   T5: ./collect_data.sh collector
#   T6: ./collect_data.sh start  → 操作 → ./collect_data.sh stop
# ============================================

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }
ok()    { echo -e "  ${GREEN}✓${NC} $1"; }
fail()  { echo -e "  ${RED}✗${NC} $1"; }
title() { echo -e "\n${CYAN}━━━ $1 ━━━${NC}"; }

# ── 路径配置（按现场修改）──
PROJECT_ROOT="/home/nvidia/workspace/driver_hym"
CATKIN_WS="${PROJECT_ROOT}/catkin_ws/devel/setup.bash"
OMNIVLA_DIR="${PROJECT_ROOT}/OmniVLA_V1.0-main/OmniVLA"
DATA_DIR="${PROJECT_ROOT}/collected_data/train"
LOG_DIR="${PROJECT_ROOT}/collected_data/logs"
PID_FILE="/tmp/crane_collect_pids"

# 相机（采集用小分辨率即可，训练时会再 resize 到 224）
CAM_DEVICE="/dev/video4"
CAM_WIDTH=640
CAM_HEIGHT=480

# 采集参数
COLLECT_RATE=10.0
MODALITY_ID=1
MAX_BRIDGE_SPEED=0.5
MAX_TROLLEY_SPEED=0.3
MAX_HOIST_SPEED=0.2

# 默认任务 JSON（可通过环境变量 TASK_JSON 覆盖）
DEFAULT_TASK_JSON='{"task_id":"TRAIN_001","coil_id":"C-001","action":"pick","bay":"A","row":3,"slot":2}'
TASK_JSON="${TASK_JSON:-$DEFAULT_TASK_JSON}"

# ── ROS 环境 ──
source_ros() {
    if [ -f /opt/ros/noetic/setup.bash ]; then
        # shellcheck disable=SC1091
        source /opt/ros/noetic/setup.bash
    else
        error "未找到 ROS Noetic: /opt/ros/noetic/setup.bash"
        return 1
    fi
    if [ -f "$CATKIN_WS" ]; then
        # shellcheck disable=SC1090
        source "$CATKIN_WS"
    else
        warn "未找到 catkin 工作空间: $CATKIN_WS"
    fi
}

require_roscore() {
    if ! rostopic list >/dev/null 2>&1; then
        error "roscore 未运行，请先执行 ./startup.sh"
        return 1
    fi
}

save_pid() {
    echo "$1" >> "$PID_FILE"
}

# ── 子命令 ──
cmd_help() {
    sed -n '2,20p' "$0" | sed 's/^# \?//'
    echo ""
    echo "环境变量:"
    echo "  TASK_JSON          任务 JSON 字符串"
    echo "  DATA_DIR           数据保存目录 (默认: ${DATA_DIR})"
    echo "  CAM_DEVICE         相机设备 (默认: ${CAM_DEVICE})"
    echo ""
    echo "示例:"
    echo "  TASK_JSON='{\"task_id\":\"TRAIN_002\",\"coil_id\":\"C-002\",\"action\":\"place\",\"bay\":\"A\",\"row\":2,\"slot\":1}' \\"
    echo "    ./collect_data.sh collector"
}

cmd_prep() {
    title "准备数据目录"
    df -h /data 2>/dev/null || warn "/data 挂载点不存在，将尝试创建"
    sudo mkdir -p "$DATA_DIR" "${DATA_DIR%/train}/val" "$LOG_DIR"
    sudo chown -R "$USER:$USER" "${DATA_DIR%/train}" "$LOG_DIR" 2>/dev/null || true
    ok "train: $DATA_DIR"
    ok "val:  ${DATA_DIR%/train}/val"
    ok "logs: $LOG_DIR"
}

cmd_check() {
    title "验证 /crane/* 话题"
    source_ros || return 1
    require_roscore || return 1

    local topics=(
        "/crane/camera/image_raw"
        "/crane/radar/pointcloud"
        "/crane/encoders"
        "/crane/cmd_vel"
    )
    local all_ok=true

    for t in "${topics[@]}"; do
        if rostopic list 2>/dev/null | grep -qx "$t"; then
            ok "话题存在: $t"
        else
            fail "话题缺失: $t"
            all_ok=false
        fi
    done

    echo ""
    info "检查频率（每话题约 3 秒）..."
    for t in "${topics[@]}"; do
        if rostopic list 2>/dev/null | grep -qx "$t"; then
            local hz
            hz=$(timeout 4 rostopic hz "$t" 2>&1 | grep -oP 'average rate: \K[0-9.]+' | tail -1)
            if [ -n "$hz" ]; then
                ok "$t → ${hz} Hz"
            else
                warn "$t → 无数据或频率过低"
                all_ok=false
            fi
        fi
    done

    echo ""
    if $all_ok; then
        ok "全部话题就绪，可以开始采集"
    else
        fail "部分话题未就绪，请检查 bridge / encoder / teleop 节点"
        return 1
    fi
}

cmd_bridge() {
    title "启动话题桥接"
    source_ros || return 1
    require_roscore || return 1

    : > "$PID_FILE"

    # 雷达 relay
    if rostopic list 2>/dev/null | grep -qx "/rslidar_points"; then
        rosrun topic_tools relay /rslidar_points /crane/radar/pointcloud &
        save_pid $!
        ok "雷达 relay: /rslidar_points → /crane/radar/pointcloud (PID $!)"
    else
        warn "/rslidar_points 不存在，请先 ./startup.sh 启动 LiDAR"
    fi

    # 相机：先释放 startup.sh 占用 /dev/videoX 的 gst-launch
    if pgrep -x gst-launch-1.0 >/dev/null; then
        pkill -x gst-launch-1.0 2>/dev/null && ok "已释放 gst-launch 占用的相机"
        sleep 1
    fi
    if [ ! -e "$CAM_DEVICE" ]; then
        fail "相机设备不存在: $CAM_DEVICE"
        warn "可用设备: $(ls /dev/video* 2>/dev/null | tr '\n' ' ')"
    else
        python3 "${PROJECT_ROOT}/cam_publisher.py" \
            _device:="$CAM_DEVICE" \
            _width:="$CAM_WIDTH" \
            _height:="$CAM_HEIGHT" \
            _fps:="$COLLECT_RATE" \
            _topic:=/crane/camera/image_raw &
        save_pid $!
        ok "相机: $CAM_DEVICE → /crane/camera/image_raw (PID $!)"
    fi

    sleep 2
    info "桥接进程 PID 已写入 $PID_FILE"
    info "停止桥接: ./collect_data.sh stop-all"
}

cmd_mock() {
    title "启动 Mock 编码器 + 遥操作（仅联调用，不可用于训练）"
    source_ros || return 1
    require_roscore || return 1

    rostopic pub /crane/encoders std_msgs/Float64MultiArray "data: [5.0, 3.0, 2.0]" -r 10 &
    save_pid $!
    ok "Mock /crane/encoders (PID $!)"

    rostopic pub /crane/cmd_vel std_msgs/Float64MultiArray "data: [0.0, 0.0, 0.0, -1.0]" -r 10 &
    save_pid $!
    ok "Mock /crane/cmd_vel (PID $!)"

    warn "Mock 数据不能用于模型训练，正式采集请对接真实 encoder/teleop 节点"
}

cmd_plc() {
    title "启动 PLC 桥接 (snap7 → /crane/encoders + /crane/cmd_vel)"
    source_ros || return 1
    require_roscore || return 1

    if [ ! -f "${PROJECT_ROOT}/plc_bridge.py" ]; then
        error "未找到 ${PROJECT_ROOT}/plc_bridge.py"
        return 1
    fi
    python3 "${PROJECT_ROOT}/plc_bridge.py" _ip:=192.168.0.1 _rate:="$COLLECT_RATE" &
    save_pid $!
    sleep 2
    ok "PLC 桥接已启动 (PID $!) — 只读，发布 /crane/encoders 和 /crane/cmd_vel"
}

cmd_collector() {
    title "启动采集节点"
    source_ros || return 1
    require_roscore || return 1

    if [ ! -f "${OMNIVLA_DIR}/inference/deploy/collect_data_ros1.py" ]; then
        error "未找到采集脚本: ${OMNIVLA_DIR}/inference/deploy/collect_data_ros1.py"
        return 1
    fi

    cmd_prep >/dev/null 2>&1

    info "save_dir=$DATA_DIR"
    info "task_json=$TASK_JSON"
    echo ""

    cd "$OMNIVLA_DIR" || return 1
    python3 inference/deploy/collect_data_ros1.py \
        _save_dir:="$DATA_DIR" \
        _rate:="$COLLECT_RATE" \
        _modality_id:="$MODALITY_ID" \
        _max_bridge_speed:="$MAX_BRIDGE_SPEED" \
        _max_trolley_speed:="$MAX_TROLLEY_SPEED" \
        _max_hoist_speed:="$MAX_HOIST_SPEED" \
        "_task_json:=$TASK_JSON"
}

cmd_start() {
    source_ros || return 1
    require_roscore || return 1
    info "开始录制..."
    rosservice call /crane/collect/start
}

cmd_stop() {
    source_ros || return 1
    require_roscore || return 1
    info "停止录制并保存..."
    rosservice call /crane/collect/stop
}

cmd_bag() {
    title "试录 rosbag"
    source_ros || return 1
    require_roscore || return 1
    mkdir -p "$LOG_DIR"

    local bag_path="${LOG_DIR}/crane_test_$(date +%Y%m%d_%H%M%S)"
    info "录制到: ${bag_path}.bag"
    info "约 30 秒后按 Ctrl+C 停止"
    rosbag record \
        /crane/camera/image_raw \
        /crane/radar/pointcloud \
        /crane/encoders \
        /crane/cmd_vel \
        -O "$bag_path"
}

cmd_status() {
    title "数据集状态"
    local count
    count=$(find "$DATA_DIR" -maxdepth 1 -name 'traj_*.pkl' 2>/dev/null | wc -l)
    ok "已录轨迹: ${count} 条"
    ok "目录: $DATA_DIR"
    if [ "$count" -gt 0 ]; then
        echo ""
        info "最近 5 条:"
        python3 - << EOF
import pickle
from pathlib import Path
data_dir = Path("${DATA_DIR}")
pkls = sorted(data_dir.glob("traj_*.pkl"))[-5:]
for p in pkls:
    with open(p, "rb") as f:
        t = pickle.load(f)
    print(f"  {p.name}: {len(t['actions'])} 步 | {t.get('language_prompt','')[:50]}")
EOF
    fi
}

cmd_stop_all() {
    title "停止 bridge/mock 后台进程"
    if [ -f "$PID_FILE" ]; then
        while read -r pid; do
            kill "$pid" 2>/dev/null && ok "已停止 PID $pid"
        done < "$PID_FILE"
        rm -f "$PID_FILE"
    else
        warn "无 PID 记录 ($PID_FILE)"
    fi
    pkill -f "topic_tools relay /rslidar_points" 2>/dev/null && ok "已停止雷达 relay"
    pkill -f "cam_publisher.py" 2>/dev/null && ok "已停止相机节点"
    pkill -f "rostopic pub /crane/encoders" 2>/dev/null && ok "已停止 Mock encoders"
    pkill -f "rostopic pub /crane/cmd_vel" 2>/dev/null && ok "已停止 Mock cmd_vel"
    pkill -f "plc_bridge.py" 2>/dev/null && ok "已停止 PLC 桥接"
}

# ── 主入口 ──
MODE="${1:-help}"

case "$MODE" in
    help|-h|--help)   cmd_help ;;
    prep)             cmd_prep ;;
    check)            cmd_check ;;
    bridge)           cmd_bridge ;;
    mock)             cmd_mock ;;
    plc)              cmd_plc ;;
    collector|collect) cmd_collector ;;
    start)            cmd_start ;;
    stop)             cmd_stop ;;
    bag)              cmd_bag ;;
    status)           cmd_status ;;
    stop-all)         cmd_stop_all ;;
    *)
        error "未知命令: $MODE"
        echo "运行 ./collect_data.sh help 查看用法"
        exit 1
        ;;
esac
