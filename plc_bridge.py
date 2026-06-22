#!/usr/bin/env python3
"""
plc_bridge.py — 西门子 PLC(snap7) → ROS 话题桥接（数据采集用，只读）

从 PLC 以固定频率读取三轴位置 + 夹爪状态，发布：
  /crane/encoders  std_msgs/Float64MultiArray  [X, Y, Z]
  /crane/cmd_vel   std_msgs/Float64MultiArray  [vx, vy, vz, gripper]

其中 cmd_vel 的速度由位置差分得到（实际运动作为行为克隆标签），
gripper：夹紧=+1，松开=-1。

⚠️ 本节点只读 PLC（Cli_DBRead），绝不写入，可安全用于数据采集。

已确认点表（2026-06-16 现场标定）:
  大车位置 X  DB16.DBD0   INT32  大端
  小车位置 Y  DB16.DBD4   INT32  大端
  起升高度 Z  DB2.DBD0    DOUBLE 大端（米）
  夹爪状态    DB8.DBB357  BYTE   1=夹紧 0=松开

运行：
  source /opt/ros/noetic/setup.bash
  python3 plc_bridge.py
  # 或带参数：
  python3 plc_bridge.py _ip:=192.168.0.1 _rate:=10.0
"""

import ctypes
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import rospy
    from std_msgs.msg import Float64MultiArray
except Exception as e:  # noqa: BLE001
    print(f"[plc_bridge] ROS 依赖缺失: {e}")
    sys.exit(1)

LIBSNAP7 = str(Path(__file__).parent / "动态库" / "libsnap7.so")


class PlcReader:
    """对 libsnap7 的最小只读封装。"""

    def __init__(self, lib_path: str):
        self.s7 = ctypes.CDLL(lib_path)
        self.s7.Cli_Create.restype = ctypes.c_void_p
        self.s7.Cli_ConnectTo.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        self.s7.Cli_DBRead.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.s7.Cli_Disconnect.argtypes = [ctypes.c_void_p]
        self.cli = self.s7.Cli_Create()

    def connect(self, ip: str, rack: int, slot: int) -> bool:
        return self.s7.Cli_ConnectTo(self.cli, ip.encode(), rack, slot) == 0

    def read_db(self, db: int, start: int, size: int):
        buf = (ctypes.c_ubyte * size)()
        if self.s7.Cli_DBRead(self.cli, db, start, size, buf) != 0:
            return None
        return bytes(buf)

    def disconnect(self):
        try:
            self.s7.Cli_Disconnect(self.cli)
        except Exception:
            pass


def main():
    rospy.init_node("crane_plc_bridge", anonymous=False)

    ip = rospy.get_param("~ip", "192.168.0.1")
    rack = int(rospy.get_param("~rack", 0))
    slot = int(rospy.get_param("~slot", 1))
    rate_hz = float(rospy.get_param("~rate", 10.0))

    # 点表（可用参数覆盖）
    x_db = int(rospy.get_param("~x_db", 16)); x_off = int(rospy.get_param("~x_off", 0))
    y_db = int(rospy.get_param("~y_db", 16)); y_off = int(rospy.get_param("~y_off", 4))
    z_db = int(rospy.get_param("~z_db", 2));  z_off = int(rospy.get_param("~z_off", 0))
    g_db = int(rospy.get_param("~g_db", 8));  g_off = int(rospy.get_param("~g_off", 357))

    # 单位缩放：把 PLC 原始值换算为米（X/Y 为脉冲，需现场标定；默认 1.0=原始单位）
    x_scale = float(rospy.get_param("~x_scale", 1.0))
    y_scale = float(rospy.get_param("~y_scale", 1.0))
    z_scale = float(rospy.get_param("~z_scale", 1.0))

    # 速度滤波（位置差分有 ±1 抖动，用 EMA 平滑）
    vel_alpha = float(rospy.get_param("~vel_alpha", 0.5))
    # 速度死区：位置变化绝对值小于该阈值视为静止（抑制抖动产生的假速度）
    x_deadband = float(rospy.get_param("~x_deadband", 2.0))
    y_deadband = float(rospy.get_param("~y_deadband", 2.0))
    z_deadband = float(rospy.get_param("~z_deadband", 0.002))

    reader = PlcReader(LIBSNAP7)
    if not reader.connect(ip, rack, slot):
        rospy.logerr(f"连接 PLC 失败: {ip} (rack={rack}, slot={slot})")
        return
    rospy.loginfo(f"[plc_bridge] 已连接 PLC {ip} | {rate_hz}Hz | 只读")

    pub_enc = rospy.Publisher("/crane/encoders", Float64MultiArray, queue_size=10)
    pub_cmd = rospy.Publisher("/crane/cmd_vel", Float64MultiArray, queue_size=10)

    rate = rospy.Rate(rate_hz)
    dt = 1.0 / rate_hz
    prev_xyz = None
    vel_filt = np.zeros(3, dtype=np.float64)
    fail_count = 0

    while not rospy.is_shutdown():
        raw16 = reader.read_db(x_db, 0, 8) if x_db == y_db else None
        if raw16 is not None:
            x = struct.unpack_from(">i", raw16, x_off)[0]
            y = struct.unpack_from(">i", raw16, y_off)[0]
        else:
            bx = reader.read_db(x_db, x_off, 4)
            by = reader.read_db(y_db, y_off, 4)
            x = struct.unpack(">i", bx)[0] if bx else None
            y = struct.unpack(">i", by)[0] if by else None

        bz = reader.read_db(z_db, z_off, 8)
        z = struct.unpack(">d", bz)[0] if bz else None

        bg = reader.read_db(g_db, g_off, 1)
        grip_state = bg[0] if bg else None

        if None in (x, y, z, grip_state):
            fail_count += 1
            if fail_count % 10 == 1:
                rospy.logwarn_throttle(2.0, "PLC 读取失败，尝试重连…")
            if fail_count > 20:
                reader.disconnect()
                reader.connect(ip, rack, slot)
                fail_count = 0
            rate.sleep()
            continue
        fail_count = 0

        xyz = np.array([x * x_scale, y * y_scale, z * z_scale], dtype=np.float64)

        # 位置 → /crane/encoders
        enc_msg = Float64MultiArray()
        enc_msg.data = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
        pub_enc.publish(enc_msg)

        # 速度 = 位置差分（带死区 + EMA），夹爪 = ±1
        if prev_xyz is not None:
            delta = xyz - prev_xyz
            for i, dband in enumerate((x_deadband, y_deadband, z_deadband)):
                if abs(delta[i]) < dband:
                    delta[i] = 0.0
            vel_raw = delta / dt
            vel_filt = vel_alpha * vel_raw + (1.0 - vel_alpha) * vel_filt
        prev_xyz = xyz

        gripper = 1.0 if grip_state else -1.0
        cmd_msg = Float64MultiArray()
        cmd_msg.data = [float(vel_filt[0]), float(vel_filt[1]), float(vel_filt[2]), gripper]
        pub_cmd.publish(cmd_msg)

        rate.sleep()

    reader.disconnect()


if __name__ == "__main__":
    main()
