"""
ros2_crane_node.py — ROS2 航车控制节点
========================================
在 AGX Orin 上运行的 ROS2 Humble 节点，将 CraneVLA 推理引擎
接入标准 ROS2 话题/服务框架，实现实时三轴联动控制。

话题订阅（输入）：
  /crane/camera/image_raw     sensor_msgs/Image        单目相机图像
  /crane/radar/pointcloud     sensor_msgs/PointCloud2  Airy 雷达点云
  /crane/encoders             std_msgs/Float64MultiArray  编码器 [X, Y, Z] (m)
  /crane/dispatch             std_msgs/String           调度指令 JSON 字符串

话题发布（输出）：
  /crane/cmd_vel              crane_msgs/CraneCmd       三轴速度 + 夹爪指令
  /crane/status               std_msgs/String           任务状态 JSON
  /crane/viz/action           visualization_msgs/Marker  轨迹可视化

服务：
  /crane/set_task             std_srvs/SetBool          暂停/恢复任务
  /crane/emergency_stop       std_srvs/Trigger          紧急停止

运行方式：
  ros2 run cranevla crane_node \
      --ros-args \
      -p deploy_dir:=/opt/cranevla/deploy \
      -p control_frequency:=10.0 \
      -p max_bridge_speed:=0.5

注：运行前需 source ROS2 环境：
  source /opt/ros/humble/setup.bash
"""

import sys
import json
import time
import threading
import numpy as np
from pathlib import Path
from typing import Optional

# ── ROS2（仅在 ROS2 环境中可用）
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import String, Float64MultiArray
    from std_srvs.srv import Trigger, SetBool
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
    import sensor_msgs_py.point_cloud2 as pc2
    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False
    print("[警告] ROS2 未安装，仅加载模块（不可运行节点）")

# ── CraneVLA 推理引擎
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from inference.radar_utils import airy_frame_to_tensor, PoseNormalizer, WorkspaceConfig
from inference.dispatch_utils import DispatchParser, TaskStateMachine, CraneTask
from inference.deploy.cranevla_orin import CraneVLAOrin

import torch
from PIL import Image as PILImage


# ─────────────────────────────────────────────────────────────────────────────
# 自定义消息格式定义（若 crane_msgs 包未安装，使用 Float64MultiArray 替代）
# ─────────────────────────────────────────────────────────────────────────────
CRANE_CMD_FIELDS = ["v_bridge", "v_trolley", "v_hoist", "gripper"]


def make_crane_cmd_msg(cmd: dict):
    """
    将控制指令打包为 ROS2 消息。
    优先使用 crane_msgs/CraneCmd，回退到 Float64MultiArray。
    """
    try:
        from crane_msgs.msg import CraneCmd
        msg = CraneCmd()
        msg.v_bridge  = float(cmd["v_bridge"])
        msg.v_trolley = float(cmd["v_trolley"])
        msg.v_hoist   = float(cmd["v_hoist"])
        msg.gripper   = int(cmd["gripper"])
        return msg
    except ImportError:
        if not HAS_ROS2:
            return None
        msg = Float64MultiArray()
        msg.data = [
            float(cmd["v_bridge"]),
            float(cmd["v_trolley"]),
            float(cmd["v_hoist"]),
            float(cmd["gripper"]),
        ]
        return msg


# ─────────────────────────────────────────────────────────────────────────────
# ROS2 节点主体
# ─────────────────────────────────────────────────────────────────────────────
if HAS_ROS2:
    class CraneNode(Node):
        """CraneVLA ROS2 控制节点。"""

        def __init__(self):
            super().__init__("cranevla_node")

            # ── 声明参数
            self.declare_parameter("deploy_dir",        "./crane_deploy")
            self.declare_parameter("control_frequency", 10.0)
            self.declare_parameter("max_bridge_speed",  0.5)
            self.declare_parameter("max_trolley_speed", 0.3)
            self.declare_parameter("max_hoist_speed",   0.2)
            self.declare_parameter("bridge_range",      50.0)
            self.declare_parameter("trolley_range",     20.0)
            self.declare_parameter("hoist_range",       10.0)
            self.declare_parameter("xy_tolerance",      0.1)
            self.declare_parameter("z_tolerance",       0.05)

            deploy_dir       = self.get_parameter("deploy_dir").value
            ctrl_freq        = self.get_parameter("control_frequency").value
            max_vb           = self.get_parameter("max_bridge_speed").value
            max_vt           = self.get_parameter("max_trolley_speed").value
            max_vh           = self.get_parameter("max_hoist_speed").value
            bridge_r         = self.get_parameter("bridge_range").value
            trolley_r        = self.get_parameter("trolley_range").value
            hoist_r          = self.get_parameter("hoist_range").value

            # ── 初始化推理引擎
            self.get_logger().info(f"加载 CraneVLA 引擎: {deploy_dir}")
            self.engine = CraneVLAOrin(
                deploy_dir=deploy_dir,
                bridge_range=bridge_r, trolley_range=trolley_r, hoist_range=hoist_r,
                max_bridge_speed=max_vb, max_trolley_speed=max_vt, max_hoist_speed=max_vh,
                dt=1.0 / ctrl_freq,
            )

            # ── 辅助模块
            self.pose_normalizer = PoseNormalizer(bridge_r, trolley_r, hoist_r)
            self.dispatch_parser = DispatchParser()
            self.bev_cfg         = WorkspaceConfig()

            # ── 运行状态
            self._lock             = threading.Lock()
            self.current_task: Optional[CraneTask] = None
            self.task_sm: Optional[TaskStateMachine] = None
            self.encoder_xyz       = np.zeros(3, dtype=np.float32)
            self.latest_cam_pil: Optional[PILImage.Image] = None
            self.latest_bev: Optional[torch.Tensor] = None
            self.emergency_stop    = False
            self.paused            = False
            self.step_count        = 0

            # ── QoS 配置（传感器话题用最佳效果）
            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            reliable_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )

            # ── 订阅者
            self.sub_cam = self.create_subscription(
                Image, "/crane/camera/image_raw",
                self._cb_camera, sensor_qos
            )
            self.sub_radar = self.create_subscription(
                PointCloud2, "/crane/radar/pointcloud",
                self._cb_radar, sensor_qos
            )
            self.sub_enc = self.create_subscription(
                Float64MultiArray, "/crane/encoders",
                self._cb_encoders, reliable_qos
            )
            self.sub_dispatch = self.create_subscription(
                String, "/crane/dispatch",
                self._cb_dispatch, reliable_qos
            )

            # ── 发布者
            self.pub_cmd = self.create_publisher(
                Float64MultiArray, "/crane/cmd_vel", reliable_qos
            )
            self.pub_status = self.create_publisher(
                String, "/crane/status", reliable_qos
            )
            self.pub_marker = self.create_publisher(
                MarkerArray, "/crane/viz/action", reliable_qos
            )

            # ── 服务
            self.srv_estop = self.create_service(
                Trigger, "/crane/emergency_stop", self._srv_estop
            )
            self.srv_pause = self.create_service(
                SetBool, "/crane/set_task", self._srv_pause
            )

            # ── 控制定时器（固定频率）
            self.ctrl_timer = self.create_timer(
                1.0 / ctrl_freq, self._ctrl_loop
            )

            self.get_logger().info(
                f"CraneVLA 节点就绪  频率={ctrl_freq:.0f}Hz  "
                f"等待调度指令 (/crane/dispatch)"
            )

        # ─────────────────────── 回调：传感器数据 ──────────────────────────
        def _cb_camera(self, msg: Image):
            """将 ROS2 Image 消息转换为 PIL Image。"""
            try:
                import cv2
                from cv_bridge import CvBridge
                bridge = CvBridge()
                cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                with self._lock:
                    self.latest_cam_pil = PILImage.fromarray(cv_img)
            except Exception as e:
                self.get_logger().warn(f"相机回调异常: {e}")

        def _cb_radar(self, msg: PointCloud2):
            """将 ROS2 PointCloud2 转换为 BEV tensor。"""
            try:
                points_list = list(pc2.read_points(
                    msg, field_names=("x", "y", "z", "intensity"), skip_nans=True
                ))
                if len(points_list) == 0:
                    return
                pts = np.array(points_list, dtype=np.float32)  # (N, 4)
                bev = airy_frame_to_tensor(pts, self.bev_cfg, device=torch.device("cpu"))
                with self._lock:
                    self.latest_bev = bev
            except Exception as e:
                self.get_logger().warn(f"雷达回调异常: {e}")

        def _cb_encoders(self, msg: Float64MultiArray):
            """更新三轴编码器读数（单位 m）。"""
            data = list(msg.data)
            if len(data) >= 3:
                with self._lock:
                    self.encoder_xyz = np.array(data[:3], dtype=np.float32)

        def _cb_dispatch(self, msg: String):
            """接收并解析调度指令，初始化新任务。"""
            try:
                task = self.dispatch_parser.from_json(msg.data)
                self.get_logger().info(
                    f"收到调度: {task.task_id} | {task.language_prompt}"
                )
                with self._lock:
                    self.current_task = task
                    self.task_sm = TaskStateMachine(task)
                    self.engine.set_task(task.language_prompt)
                    self.step_count = 0
                    self.emergency_stop = False
                    self.paused = False
            except Exception as e:
                self.get_logger().error(f"调度指令解析失败: {e}")

        # ─────────────────────── 服务回调 ────────────────────────────────
        def _srv_estop(self, request, response):
            with self._lock:
                self.emergency_stop = True
            self._publish_stop()
            response.success = True
            response.message = "紧急停止已触发"
            self.get_logger().warn("⚠ 紧急停止！")
            return response

        def _srv_pause(self, request, response):
            with self._lock:
                self.paused = not request.data  # True=恢复, False=暂停
            response.success = True
            response.message = "暂停" if self.paused else "恢复"
            return response

        # ─────────────────────── 控制主循环 ──────────────────────────────
        def _ctrl_loop(self):
            """定时器回调，执行单步推理并发布控制指令。"""
            with self._lock:
                if self.emergency_stop:
                    self._publish_stop()
                    return
                if self.paused or self.current_task is None:
                    return
                if self.latest_cam_pil is None or self.latest_bev is None:
                    return

                # 获取最新数据快照
                cam_pil    = self.latest_cam_pil
                bev_tensor = self.latest_bev
                enc_xyz    = self.encoder_xyz.copy()
                task_sm    = self.task_sm

            # 状态机更新
            done = task_sm.update(enc_xyz)
            if done:
                self.get_logger().info(f"任务 {self.current_task.task_id} 完成！")
                self._publish_stop()
                with self._lock:
                    self.current_task = None
                return

            target_xyz, modality_id = task_sm.get_target_xyz()
            pose_4d = self.pose_normalizer.normalize(enc_xyz, target_xyz)

            # 推理
            try:
                cmd = self.engine.step(cam_pil, bev_tensor, pose_4d, modality_id)
            except Exception as e:
                self.get_logger().error(f"推理异常: {e}")
                self._publish_stop()
                return

            # GRIP/RELEASE 阶段强制夹爪控制
            stage = task_sm.current_stage
            if stage == "GRIP":
                cmd.update({"v_bridge": 0.0, "v_trolley": 0.0, "v_hoist": 0.0, "gripper": 1})
            elif stage == "RELEASE":
                cmd.update({"v_bridge": 0.0, "v_trolley": 0.0, "v_hoist": 0.0, "gripper": -1})

            # 发布控制指令
            self._publish_cmd(cmd)
            self._publish_status(stage, enc_xyz, target_xyz, cmd)
            if self.step_count % 5 == 0:
                self._publish_marker(cmd.get("action_chunk"))

            self.step_count += 1
            self.get_logger().debug(
                f"[{stage}] vx={cmd['v_bridge']:+.3f} vy={cmd['v_trolley']:+.3f} "
                f"vz={cmd['v_hoist']:+.3f} grip={cmd['gripper']:+d} "
                f"lat={cmd.get('latency_ms', 0):.1f}ms"
            )

        # ─────────────────────── 消息发布工具 ────────────────────────────
        def _publish_cmd(self, cmd: dict):
            msg = Float64MultiArray()
            msg.data = [
                float(cmd["v_bridge"]),
                float(cmd["v_trolley"]),
                float(cmd["v_hoist"]),
                float(cmd["gripper"]),
            ]
            self.pub_cmd.publish(msg)

        def _publish_stop(self):
            msg = Float64MultiArray()
            msg.data = [0.0, 0.0, 0.0, 0.0]
            self.pub_cmd.publish(msg)

        def _publish_status(self, stage, enc_xyz, target_xyz, cmd):
            status = {
                "stage":      stage,
                "encoder_xyz": enc_xyz.tolist(),
                "target_xyz":  target_xyz.tolist(),
                "cmd":         {k: float(v) for k, v in cmd.items()
                                if k in CRANE_CMD_FIELDS},
                "step":        self.step_count,
            }
            msg = String()
            msg.data = json.dumps(status)
            self.pub_status.publish(msg)

        def _publish_marker(self, action_chunk: Optional[np.ndarray]):
            """将预测轨迹发布为 RViz Marker（LINE_STRIP）。"""
            if action_chunk is None:
                return
            arr = MarkerArray()
            m = Marker()
            m.header.frame_id = "crane_base"
            m.ns = "action_chunk"
            m.id = 0
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.05
            m.color.r = 0.0; m.color.g = 0.6; m.color.b = 1.0; m.color.a = 0.9
            for step in action_chunk:
                p = Point()
                p.x = float(step[0])   # ΔX 大车方向
                p.y = float(step[1])   # ΔY 小车方向
                p.z = float(step[2])   # ΔZ 抓手方向
                m.points.append(p)
            arr.markers.append(m)
            self.pub_marker.publish(arr)


# ─────────────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not HAS_ROS2:
        print("[错误] ROS2 未安装，无法启动节点。")
        print("请先执行: source /opt/ros/humble/setup.bash")
        return
    rclpy.init()
    node = CraneNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
