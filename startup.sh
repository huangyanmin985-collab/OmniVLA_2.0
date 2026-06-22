#!/bin/bash
# ============================================
# 工控机 (Jetson Orin) 启动脚本 - 分页执行
#
# 分步启动, 每步完成后按 Enter 继续
# 用法:
#   ./startup_工控机.sh          # 全自动(不暂停)
#   ./startup_工控机.sh step     # 分步执行(每步暂停)
#   ./startup_工控机.sh 1        # 只执行第1步
#   ./startup_工控机.sh 2        # 只执行第2步
# ============================================

# 不使用 set -e, 单个步骤失败不影响后续
# set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }
ok()    { echo -e "  ${GREEN}✓${NC} $1"; }
fail()  { echo -e "  ${RED}✗${NC} $1"; }
title() { echo -e "\n${CYAN}━━━ $1 ━━━${NC}"; }

PID_LIST=()
cleanup() {
    echo ""
    warn "正在停止所有进程..."
    for pid in "${PID_LIST[@]}"; do kill $pid 2>/dev/null || true; done
    kill $SUDO_KEEPER 2>/dev/null || true
    info "已退出"
}
trap cleanup EXIT

# ==========================================
# 第0步: 清理残留进程
# ==========================================
step0() {
    title "0/5  清理上次残留"
    # 杀掉 gst-launch (释放摄像头设备)
    if pgrep -x "gst-launch-1.0" >/dev/null; then
        pkill -x "gst-launch-1.0" 2>/dev/null && ok "清理 gst-launch 残留"
        sleep 1
    fi
    # 杀掉 roslaunch (IMU + LiDAR)
    if pgrep -x "roslaunch" >/dev/null; then
        pkill -x "roslaunch" 2>/dev/null && ok "清理 roslaunch 残留"
        sleep 1
    fi
    # 不杀 roscore (可能被其他程序共用)
    ok "清理完成"
}

# 分步提示函数
step_prompt() {
    local step_num=$1
    local step_name=$2
    echo ""
    echo -e "  ${YELLOW}═══════════════════════════════════════${NC}"
    echo -e "  ${YELLOW}  步骤 $step_num: $step_name${NC}"
    echo -e "  ${YELLOW}  执行完成后按 Enter 继续 (或 Ctrl+C 跳过)${NC}"
    echo -e "  ${YELLOW}═══════════════════════════════════════${NC}"
    read -p ""
}

MODE="${1:-auto}"  # auto / step / 数字

# ==========================================
# 第1步: sudo 授权
# ==========================================
step1() {
    title "1/5  sudo 授权"
    echo "   请输入 sudo 密码"
    sudo -v
    (while true; do sudo -n true; sleep 60; done) &
    SUDO_KEEPER=$!
    ok "sudo 授权成功"
}

# ==========================================
# 第2步: CAN 总线
# ==========================================
step2() {
    title "2/5  CAN 总线"
    sudo modprobe can      && ok "modprobe can"
    sudo modprobe can_raw  && ok "modprobe can_raw"
    sudo modprobe mttcan   && ok "modprobe mttcan"
    sudo ip link set can0 type can bitrate 500000 && sudo ip link set up can0 && ok "can0 已启动"
    sudo ip link set can1 type can bitrate 500000 && sudo ip link set up can1 && ok "can1 已启动"
}

# ==========================================
# 第3步: ROS 环境
# ==========================================
step3() {
    title "3/5  ROS 环境 + roscore"
    export ROS_MASTER_URI=http://localhost:11311

    # 加载 .bashrc (非交互式 shell 不会自动加载)
    if [ -f ~/.bashrc ]; then
        source ~/.bashrc
    fi

    # 验证 ROS 环境
    if ! command -v roslaunch &>/dev/null; then
        fail "未找到 roslaunch, 请确认 ROS 已安装或 .bashrc 配置正确"
        return
    fi
    ok "ROS 环境就绪"

    # 工作空间 (修改为工控机上的实际路径)
    WS_PATH="/home/nvidia/workspace/driver_hym/catkin_ws/devel/setup.bash"
    if [ -f "$WS_PATH" ]; then
        source "$WS_PATH" && ok "工作空间 ($WS_PATH)"
    else
        warn "未找到 $WS_PATH, 如果 roslaunch 报找不到包, 请修改 WS_PATH"
    fi

    # 启动 roscore (带超时检测)
    if rostopic list >/dev/null 2>&1; then
        ok "roscore 已在运行"
    else
        roscore &
        ROSCORE_PID=$!; PID_LIST+=($ROSCORE_PID)
        # 等待 roscore 就绪, 最多 10 秒
        for i in $(seq 1 10); do
            sleep 1
            if rostopic list >/dev/null 2>&1; then
                ok "roscore 已启动 (${i}秒)"
                break
            fi
        done
        if ! rostopic list >/dev/null 2>&1; then
            fail "roscore 启动失败, 请手动检查"
        fi
    fi
}

# ==========================================
# 第4步: 传感器 (IMU + LiDAR)
# ==========================================
step4() {
    title "4/5  传感器驱动"

    # 检查 roscore 是否就绪
    if ! rostopic list >/dev/null 2>&1; then
        fail "roscore 未运行, 请先执行第3步"
        return
    fi

    echo "  --- IMU (hipnuc_imu_can) ---"
    roslaunch hipnuc_imu_can imu_spec_msg.launch &
    IMU_PID=$!
    sleep 2
    if kill -0 $IMU_PID 2>/dev/null; then
        PID_LIST+=($IMU_PID); ok "Hipnuc IMU 已启动 (PID $IMU_PID)"
    else
        fail "IMU 启动失败, 请检查硬件连接"
    fi

    echo "  --- LiDAR (rslidar_sdk) ---"
    roslaunch rslidar_sdk start.launch &
    LIDAR_PID=$!
    sleep 2
    if kill -0 $LIDAR_PID 2>/dev/null; then
        PID_LIST+=($LIDAR_PID); ok "RS-LiDAR 已启动 (PID $LIDAR_PID)"
    else
        fail "LiDAR 启动失败, 请检查硬件连接"
    fi
}

# ==========================================
# 第5步: 摄像头
# ==========================================
step5() {
    title "5/5  GMSL 摄像头"

    # 先杀掉上次残留的 gst-launch 进程 (释放 /dev/videoX)
    if pgrep -x "gst-launch-1.0" >/dev/null; then
        pkill -x "gst-launch-1.0" 2>/dev/null && ok "杀掉残留 gst-launch"
        sleep 1
    fi

    # 配置摄像头解串器 (仅首次, 用标记文件避免重复配置)
    CAM_CFG_FLAG="/tmp/.camera_configured"
    if [ -f "$CAM_CFG_FLAG" ]; then
        echo "  --- 摄像头已配置过, 跳过 config-forOrin ---"
    else
        echo "  --- 配置摄像头解串器 (首次) ---"
        # sudo /home/nvidia/driver/camera/config-forOrin 2 0 1 0 0 1
        sleep 1
        sudo /home/nvidia/driver/camera/config-forOrin 2 0 0 1 0 1
        sleep 1
        # sudo /home/nvidia/driver/camera/config-forOrin 2 0 0 0 1 1
        # sleep 1
        touch "$CAM_CFG_FLAG"
        ok "摄像头配置完成 (标记已创建, 重启后清除)"
    fi

    # 如果没有显示器, 将 xvimagesink 替换为 fakesink
    DISPLAY_SINK="${DISPLAY:+xvimagesink}"
    DISPLAY_SINK="${DISPLAY_SINK:-fakesink}"

    echo "  --- 推流 (${DISPLAY_SINK}) ---"
    for i in $(seq 4 7); do
        gst-launch-1.0 -v v4l2src device="/dev/video$i" \
            ! video/x-raw,framerate=30/1,width=1920,height=1080,format=UYVY \
            ! $DISPLAY_SINK &
        PID_LIST+=($!);
    done
    ok "12 路摄像头已启动 (${DISPLAY_SINK})"
}

# ==========================================
# 主流程
# ==========================================
echo ""
echo "========================================"
echo "    工控机启动脚本 (Jetson Orin)"
echo "========================================"

case "$MODE" in
    1) step1 ;;
    2) step2 ;;
    3) step3 ;;
    4) step4 ;;
    5) step5 ;;
    step)
        step0; step_prompt 1 "sudo 授权";   step1
        step_prompt 2 "CAN 总线";           step2
        step_prompt 3 "ROS 环境";           step3
        step_prompt 4 "IMU + LiDAR";       step4
        step_prompt 5 "摄像头";             step5
        ;;
    auto|*)
        step0; step1; step2; step3; step4; step5
        ;;
esac

# ==========================================
# 完成
# ==========================================
title "全部就绪"
echo ""
echo "  ✅ 传感器已启动"
echo ""
echo "  ┌─────────────────────────────────────┐"
echo "  │  ./startup_工控机.sh step   分步启动  │"
echo "  │  ./startup_工控机.sh 1~5    单步执行  │"
echo "  │  Ctrl+C                    停止所有  │"
echo "  └─────────────────────────────────────┘"
echo ""

wait
