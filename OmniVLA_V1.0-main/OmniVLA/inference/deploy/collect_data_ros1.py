"""
collect_data_ros1.py — ROS1 航车遥操作数据采集节点
====================================================
在 AGX Orin 上以固定频率（默认 10Hz）订阅传感器与控制指令，
调用 DataCollector 保存训练用 .pkl 轨迹。

话题订阅：
  /crane/camera/image_raw     sensor_msgs/Image
  /crane/radar/pointcloud     sensor_msgs/PointCloud2
  /crane/encoders             std_msgs/Float64MultiArray   [X, Y, Z] (m)
  /crane/cmd_vel              std_msgs/Float64MultiArray   [v_bridge, v_trolley, v_hoist, gripper]
  /crane/dispatch             std_msgs/String              调度 JSON（可选，用于自动开录）

服务：
  /crane/collect/start        std_srvs/Trigger             开始录制（使用参数中的 task）
  /crane/collect/stop         std_srvs/Trigger             停止并保存

运行前：
  source /opt/ros/noetic/setup.bash   # 或 melodic
  source ~/catkin_ws/devel/setup.bash

示例：
  rosrun cranevla collect_data_ros1.py \\
      _save_dir:=/data/crane_dataset/train \\
      _rate:=10.0 \\
      _modality_id:=1 \\
      '_task_json:={"task_id":"TRAIN_001","coil_id":"C-001","action":"pick","bay":"A","row":3,"slot":2}'

  # 手动控制开录/停录
  rosservice call /crane/collect/start
  rosservice call /crane/collect/stop
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import rospy
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import Float64MultiArray, String
    from std_srvs.srv import Trigger, TriggerResponse
    import sensor_msgs.point_cloud2 as pc2
    HAS_ROS1 = True
except ImportError:
    HAS_ROS1 = False

# cv_bridge 在部分 Jetson 上 boost 初始化异常，这里设为可选；
# 缺失时相机回调会退回到 numpy 手动解码。
try:
    from cv_bridge import CvBridge
    HAS_CV_BRIDGE = True
except Exception:
    CvBridge = None
    HAS_CV_BRIDGE = False

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from inference.dataset_cranevla import DataCollector
from inference.dispatch_utils import DispatchParser

from PIL import Image as PILImage


class CraneDataCollectorNode:
    """ROS1 数据采集节点。"""

    def __init__(self):
        rospy.init_node("crane_data_collector", anonymous=False)

        self.save_dir = rospy.get_param("~save_dir", "/data/crane_dataset/train")
        self.rate_hz = float(rospy.get_param("~rate", 10.0))
        self.modality_id = int(rospy.get_param("~modality_id", 1))
        self.auto_start = bool(rospy.get_param("~auto_start", False))
        self.max_speeds = np.array(
            [
                float(rospy.get_param("~max_bridge_speed", 0.5)),
                float(rospy.get_param("~max_trolley_speed", 0.3)),
                float(rospy.get_param("~max_hoist_speed", 0.2)),
            ],
            dtype=np.float32,
        )

        task_json_str = rospy.get_param("~task_json", "")
        self._default_task = self._parse_task_json(task_json_str) if task_json_str else None

        self.collector = DataCollector(save_dir=self.save_dir)
        self.dispatch_parser = DispatchParser()
        self.bridge = CvBridge() if HAS_CV_BRIDGE else None
        if not HAS_CV_BRIDGE:
            rospy.logwarn("cv_bridge 不可用，相机回调使用 numpy 手动解码")

        self._lock = threading.Lock()
        self._recording = False
        self.latest_cam: Optional[PILImage.Image] = None
        self.latest_radar: Optional[np.ndarray] = None
        self.latest_enc: Optional[np.ndarray] = None
        self.latest_cmd: Optional[np.ndarray] = None

        queue = int(rospy.get_param("~queue_size", 1))
        rospy.Subscriber("/crane/camera/image_raw", Image, self._cb_camera, queue_size=queue)
        rospy.Subscriber("/crane/radar/pointcloud", PointCloud2, self._cb_radar, queue_size=queue)
        rospy.Subscriber("/crane/encoders", Float64MultiArray, self._cb_encoders, queue_size=queue)
        rospy.Subscriber("/crane/cmd_vel", Float64MultiArray, self._cb_cmd_vel, queue_size=queue)
        rospy.Subscriber("/crane/dispatch", String, self._cb_dispatch, queue_size=10)

        rospy.Service("/crane/collect/start", Trigger, self._srv_start)
        rospy.Service("/crane/collect/stop", Trigger, self._srv_stop)

        rospy.loginfo(
            f"[Collect-ROS1] 就绪 | save_dir={self.save_dir} | rate={self.rate_hz}Hz | "
            f"modality_id={self.modality_id}"
        )
        rospy.loginfo("[Collect-ROS1] rosservice call /crane/collect/start 开始录制")

        if self.auto_start and self._default_task is not None:
            self._start_recording(self._default_task, self.modality_id)

    @staticmethod
    def _parse_task_json(raw) -> dict:
        # rosparam 可能把 JSON 字符串解析成 dict，这里同时兼容 str 和 dict
        data = raw if isinstance(raw, dict) else json.loads(raw)
        parser = DispatchParser()
        task = parser.from_dict(data)
        return {
            "task_id": task.task_id,
            "coil_id": task.coil_id,
            "action": task.action,
            "bay": task.bay,
            "row": task.row,
            "slot": task.slot,
            "language_prompt": task.language_prompt,
        }

    def _cb_camera(self, msg: Image):
        try:
            if self.bridge is not None:
                cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                pil = PILImage.fromarray(cv_img)
            else:
                pil = self._imgmsg_to_pil(msg)
            with self._lock:
                self.latest_cam = pil
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"相机回调异常: {e}")

    @staticmethod
    def _imgmsg_to_pil(msg: Image) -> PILImage.Image:
        """不依赖 cv_bridge 的 sensor_msgs/Image → PIL(RGB) 解码。"""
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        enc = (msg.encoding or "").lower()
        if enc in ("rgb8", "bgr8"):
            arr = buf.reshape(msg.height, msg.width, 3)
            if enc == "bgr8":
                arr = arr[:, :, ::-1]
        elif enc in ("mono8",):
            arr = buf.reshape(msg.height, msg.width)
            arr = np.stack([arr] * 3, axis=-1)
        else:
            raise ValueError(f"不支持的图像编码: {msg.encoding}")
        return PILImage.fromarray(arr)

    def _cb_radar(self, msg: PointCloud2):
        try:
            pts_list = list(
                pc2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True)
            )
            if not pts_list:
                return
            with self._lock:
                self.latest_radar = np.array(pts_list, dtype=np.float32)
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"雷达回调异常: {e}")

    def _cb_encoders(self, msg: Float64MultiArray):
        if len(msg.data) < 3:
            return
        with self._lock:
            self.latest_enc = np.array(msg.data[:3], dtype=np.float32)

    def _cb_cmd_vel(self, msg: Float64MultiArray):
        if len(msg.data) < 4:
            return
        with self._lock:
            self.latest_cmd = np.array(msg.data[:4], dtype=np.float32)

    def _cb_dispatch(self, msg: String):
        try:
            task = self.dispatch_parser.from_json(msg.data)
            task_dict = {
                "task_id": task.task_id,
                "coil_id": task.coil_id,
                "action": task.action,
                "bay": task.bay,
                "row": task.row,
                "slot": task.slot,
                "language_prompt": task.language_prompt,
            }
            mid = int(rospy.get_param("~modality_id", 1))
            self._start_recording(task_dict, mid)
            rospy.loginfo(f"[Collect-ROS1] 收到 dispatch，自动开录: {task.language_prompt}")
        except Exception as e:
            rospy.logerr(f"dispatch 解析失败: {e}")

    def _start_recording(self, task: dict, modality_id: int):
        with self._lock:
            if self._recording:
                rospy.logwarn("已在录制中，忽略 start 请求")
                return
            self.collector.start_recording(task, modality_id=modality_id)
            self._recording = True

    def _stop_recording(self) -> str:
        with self._lock:
            if not self._recording:
                return ""
            path = self.collector.stop_recording()
            self._recording = False
            return path

    def _srv_start(self, _req) -> TriggerResponse:
        task = self._default_task
        if task is None:
            return TriggerResponse(
                success=False,
                message="未设置 ~task_json，请先配置任务或通过 /crane/dispatch 触发",
            )
        self._start_recording(task, self.modality_id)
        return TriggerResponse(success=True, message=f"开始录制: {task.get('language_prompt', '')}")

    def _srv_stop(self, _req) -> TriggerResponse:
        path = self._stop_recording()
        if not path:
            return TriggerResponse(success=False, message="当前未在录制")
        return TriggerResponse(success=True, message=f"已保存: {path}")

    def _cmd_to_action(self, cmd: np.ndarray) -> np.ndarray:
        """
        将 /crane/cmd_vel 转为归一化 action_4d。

        支持两种遥操作约定（通过 ~cmd_is_normalized 切换）：
          false（默认）: cmd 为 m/s，需除以 max_speeds
          true           : cmd 前三维已是 [-1, 1] 归一化速度
        """
        cmd_is_norm = bool(rospy.get_param("~cmd_is_normalized", False))
        if cmd_is_norm:
            v_norm = np.clip(cmd[:3], -1.0, 1.0)
        else:
            v_norm = np.clip(cmd[:3] / self.max_speeds, -1.0, 1.0)
        gripper = float(np.clip(cmd[3], -1.0, 1.0))
        return np.array([v_norm[0], v_norm[1], v_norm[2], gripper], dtype=np.float32)

    def spin(self):
        rate = rospy.Rate(self.rate_hz)
        step = 0
        while not rospy.is_shutdown():
            # 持锁完成记录，避免与 _stop_recording 转换数组产生竞态
            with self._lock:
                if self._recording:
                    cam = self.latest_cam
                    radar = self.latest_radar
                    enc = self.latest_enc
                    cmd = self.latest_cmd
                    if cam is None or radar is None or enc is None or cmd is None:
                        rospy.logwarn_throttle(
                            2.0,
                            "等待传感器/控制数据齐全 "
                            f"(cam={cam is not None}, radar={radar is not None}, "
                            f"enc={enc is not None}, cmd={cmd is not None})",
                        )
                    else:
                        action_4d = self._cmd_to_action(cmd)
                        self.collector.record_step(cam, radar, enc, action_4d)
                        step += 1
                        if step % int(self.rate_hz * 5) == 0:
                            rospy.loginfo(f"[Collect-ROS1] 已录 {step} 步")

            rate.sleep()


def main():
    if not HAS_ROS1:
        print("[错误] ROS1 (rospy) 未安装。请先 source /opt/ros/noetic/setup.bash")
        return
    node = CraneDataCollectorNode()
    try:
        node.spin()
    except rospy.ROSInterruptException:
        if node._recording:
            path = node._stop_recording()
            print(f"[Collect-ROS1] Ctrl+C 退出，已保存: {path}")


if __name__ == "__main__":
    main()
