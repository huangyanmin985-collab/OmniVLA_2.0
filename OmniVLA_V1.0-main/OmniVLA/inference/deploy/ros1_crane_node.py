"""
ros1_crane_node.py — ROS1 航车控制节点
========================================
在 AGX Orin 上运行的 ROS1 (Noetic/Melodic) 节点，将 CraneVLA 推理引擎
接入标准 ROS 话题/服务框架，实现实时三轴联动控制。

话题订阅（输入）：
  /crane/camera/image_raw     sensor_msgs/Image
  /crane/radar/pointcloud     sensor_msgs/PointCloud2
  /crane/encoders             std_msgs/Float64MultiArray  [X, Y, Z] (m)
  /crane/dispatch             std_msgs/String             调度指令 JSON

话题发布（输出）：
  /crane/cmd_vel              std_msgs/Float64MultiArray  [v_bridge, v_trolley, v_hoist, gripper]
  /crane/status               std_msgs/String             任务状态 JSON
  /crane/viz/action           visualization_msgs/MarkerArray

服务：
  /crane/set_task             std_srvs/SetBool            data=true 恢复, false 暂停
  /crane/emergency_stop       std_srvs/Trigger            紧急停止

运行方式：
  source /opt/ros/noetic/setup.bash
  cd /opt/cranevla/code
  rosparam load /opt/cranevla/crane_params_ros1.yaml
  python inference/deploy/ros1_crane_node.py

或一行指定参数：
  python inference/deploy/ros1_crane_node.py \\
      _deploy_dir:=/opt/cranevla/deploy _control_frequency:=10.0
"""

import sys
import json
import threading
import numpy as np
from pathlib import Path
from typing import Optional

try:
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import String, Float64MultiArray
    from std_srvs.srv import Trigger, TriggerResponse, SetBool, SetBoolResponse
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
    import sensor_msgs.point_cloud2 as pc2
    HAS_ROS1 = True
except ImportError:
    HAS_ROS1 = False
    print("[警告] ROS1 (rospy) 未安装，仅加载模块（不可运行节点）")

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from inference.radar_utils import airy_frame_to_tensor, PoseNormalizer, WorkspaceConfig
from inference.dispatch_utils import DispatchParser, TaskStateMachine, CraneTask
from inference.deploy.cranevla_orin import CraneVLAOrin

import torch
from PIL import Image as PILImage

CRANE_CMD_FIELDS = ["v_bridge", "v_trolley", "v_hoist", "gripper"]


if HAS_ROS1:

    class CraneNode:
        """CraneVLA ROS1 控制节点。"""

        def __init__(self):
            rospy.init_node("cranevla_node", anonymous=False)

            deploy_dir = rospy.get_param("~deploy_dir", "/opt/cranevla/deploy")
            ctrl_freq = float(rospy.get_param("~control_frequency", 10.0))
            max_vb = float(rospy.get_param("~max_bridge_speed", 0.5))
            max_vt = float(rospy.get_param("~max_trolley_speed", 0.3))
            max_vh = float(rospy.get_param("~max_hoist_speed", 0.2))
            bridge_r = float(rospy.get_param("~bridge_range", 50.0))
            trolley_r = float(rospy.get_param("~trolley_range", 20.0))
            hoist_r = float(rospy.get_param("~hoist_range", 10.0))
            self.xy_tol = float(rospy.get_param("~xy_tolerance", 0.1))
            self.z_tol = float(rospy.get_param("~z_tolerance", 0.05))

            queue = int(rospy.get_param("~queue_size", 1))

            rospy.loginfo(f"加载 CraneVLA 引擎: {deploy_dir}")
            self.engine = CraneVLAOrin(
                deploy_dir=deploy_dir,
                bridge_range=bridge_r,
                trolley_range=trolley_r,
                hoist_range=hoist_r,
                max_bridge_speed=max_vb,
                max_trolley_speed=max_vt,
                max_hoist_speed=max_vh,
                dt=1.0 / ctrl_freq,
            )

            self.pose_normalizer = PoseNormalizer(bridge_r, trolley_r, hoist_r)
            self.dispatch_parser = DispatchParser()
            self.bev_cfg = WorkspaceConfig()
            self.bridge = CvBridge()

            self._lock = threading.Lock()
            self.current_task: Optional[CraneTask] = None
            self.task_sm: Optional[TaskStateMachine] = None
            self.encoder_xyz = np.zeros(3, dtype=np.float32)
            self.latest_cam_pil: Optional[PILImage.Image] = None
            self.latest_bev: Optional[torch.Tensor] = None
            self.emergency_stop = False
            self.paused = False
            self.step_count = 0

            rospy.Subscriber(
                "/crane/camera/image_raw", Image, self._cb_camera, queue_size=queue
            )
            rospy.Subscriber(
                "/crane/radar/pointcloud", PointCloud2, self._cb_radar, queue_size=queue
            )
            rospy.Subscriber(
                "/crane/encoders", Float64MultiArray, self._cb_encoders, queue_size=10
            )
            rospy.Subscriber(
                "/crane/dispatch", String, self._cb_dispatch, queue_size=10
            )

            self.pub_cmd = rospy.Publisher("/crane/cmd_vel", Float64MultiArray, queue_size=10)
            self.pub_status = rospy.Publisher("/crane/status", String, queue_size=10)
            self.pub_marker = rospy.Publisher(
                "/crane/viz/action", MarkerArray, queue_size=10
            )

            rospy.Service("/crane/emergency_stop", Trigger, self._srv_estop)
            rospy.Service("/crane/set_task", SetBool, self._srv_pause)

            self._ctrl_timer = rospy.Timer(
                rospy.Duration(1.0 / ctrl_freq), self._ctrl_loop
            )

            rospy.loginfo(
                f"CraneVLA 节点就绪  频率={ctrl_freq:.0f}Hz  等待 /crane/dispatch"
            )

        def _cb_camera(self, msg: Image):
            try:
                cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                with self._lock:
                    self.latest_cam_pil = PILImage.fromarray(cv_img)
            except Exception as e:
                rospy.logwarn_throttle(5.0, f"相机回调异常: {e}")

        def _cb_radar(self, msg: PointCloud2):
            try:
                points_list = list(
                    pc2.read_points(
                        msg, field_names=("x", "y", "z", "intensity"), skip_nans=True
                    )
                )
                if len(points_list) == 0:
                    return
                pts = np.array(points_list, dtype=np.float32)
                bev = airy_frame_to_tensor(pts, self.bev_cfg, device=torch.device("cpu"))
                with self._lock:
                    self.latest_bev = bev
            except Exception as e:
                rospy.logwarn_throttle(5.0, f"雷达回调异常: {e}")

        def _cb_encoders(self, msg: Float64MultiArray):
            if len(msg.data) < 3:
                return
            with self._lock:
                self.encoder_xyz = np.array(msg.data[:3], dtype=np.float32)

        def _cb_dispatch(self, msg: String):
            try:
                task = self.dispatch_parser.from_json(msg.data)
                rospy.loginfo(f"收到调度: {task.task_id} | {task.language_prompt}")
                with self._lock:
                    self.current_task = task
                    self.task_sm = TaskStateMachine(
                        task, xy_tol=self.xy_tol, z_tol=self.z_tol
                    )
                    self.engine.set_task(task.language_prompt)
                    self.step_count = 0
                    self.emergency_stop = False
                    self.paused = False
            except Exception as e:
                rospy.logerr(f"调度指令解析失败: {e}")

        def _srv_estop(self, _req) -> TriggerResponse:
            with self._lock:
                self.emergency_stop = True
            self._publish_stop()
            rospy.logwarn("紧急停止！")
            return TriggerResponse(success=True, message="紧急停止已触发")

        def _srv_pause(self, req) -> SetBoolResponse:
            with self._lock:
                self.paused = not req.data
            msg = "暂停" if self.paused else "恢复"
            return SetBoolResponse(success=True, message=msg)

        def _ctrl_loop(self, _event):
            with self._lock:
                if self.emergency_stop:
                    self._publish_stop()
                    return
                if self.paused or self.current_task is None:
                    return
                if self.latest_cam_pil is None or self.latest_bev is None:
                    return

                cam_pil = self.latest_cam_pil
                bev_tensor = self.latest_bev
                enc_xyz = self.encoder_xyz.copy()
                task_sm = self.task_sm
                current_task = self.current_task

            done = task_sm.update(enc_xyz)
            if done:
                rospy.loginfo(f"任务 {current_task.task_id} 完成！")
                self._publish_stop()
                with self._lock:
                    self.current_task = None
                return

            target_xyz, modality_id = task_sm.get_target_xyz()
            pose_4d = self.pose_normalizer.normalize(enc_xyz, target_xyz)

            try:
                cmd = self.engine.step(cam_pil, bev_tensor, pose_4d, modality_id)
            except Exception as e:
                rospy.logerr(f"推理异常: {e}")
                self._publish_stop()
                return

            stage = task_sm.current_stage
            if stage == "GRIP":
                cmd.update(
                    {"v_bridge": 0.0, "v_trolley": 0.0, "v_hoist": 0.0, "gripper": 1}
                )
            elif stage == "RELEASE":
                cmd.update(
                    {"v_bridge": 0.0, "v_trolley": 0.0, "v_hoist": 0.0, "gripper": -1}
                )

            self._publish_cmd(cmd)
            self._publish_status(stage, enc_xyz, target_xyz, cmd)
            if self.step_count % 5 == 0:
                self._publish_marker(cmd.get("action_chunk"))

            self.step_count += 1
            rospy.logdebug(
                f"[{stage}] vx={cmd['v_bridge']:+.3f} vy={cmd['v_trolley']:+.3f} "
                f"vz={cmd['v_hoist']:+.3f} grip={cmd['gripper']:+d} "
                f"lat={cmd.get('latency_ms', 0):.1f}ms"
            )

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
                "stage": stage,
                "encoder_xyz": enc_xyz.tolist(),
                "target_xyz": target_xyz.tolist(),
                "cmd": {
                    k: float(v) for k, v in cmd.items() if k in CRANE_CMD_FIELDS
                },
                "step": self.step_count,
            }
            msg = String()
            msg.data = json.dumps(status)
            self.pub_status.publish(msg)

        def _publish_marker(self, action_chunk: Optional[np.ndarray]):
            if action_chunk is None:
                return
            arr = MarkerArray()
            m = Marker()
            m.header.frame_id = "crane_base"
            m.header.stamp = rospy.Time.now()
            m.ns = "action_chunk"
            m.id = 0
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.05
            m.color.r = 0.0
            m.color.g = 0.6
            m.color.b = 1.0
            m.color.a = 0.9
            for step in action_chunk:
                p = Point()
                p.x = float(step[0])
                p.y = float(step[1])
                p.z = float(step[2])
                m.points.append(p)
            arr.markers.append(m)
            self.pub_marker.publish(arr)


def main():
    if not HAS_ROS1:
        print("[错误] ROS1 未安装，无法启动节点。")
        print("请先执行: source /opt/ros/noetic/setup.bash")
        return
    _ = CraneNode()
    rospy.spin()


if __name__ == "__main__":
    main()
