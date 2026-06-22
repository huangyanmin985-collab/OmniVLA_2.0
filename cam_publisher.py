#!/usr/bin/env python3
"""
cam_publisher.py — 轻量相机发布节点（无需 usb_cam / cv_bridge）

用 OpenCV 直接打开 /dev/videoX，发布 sensor_msgs/Image (rgb8) 到 ROS。
专为采集 /crane/camera/image_raw 设计，规避 Jetson 上 cv_bridge 损坏问题。

用法：
  python3 cam_publisher.py                       # 默认 /dev/video4 → /crane/camera/image_raw
  python3 cam_publisher.py _device:=/dev/video4 _width:=640 _height:=480 _fps:=10
"""

import sys
import numpy as np

try:
    import cv2
    import rospy
    from sensor_msgs.msg import Image
except Exception as e:  # noqa: BLE001
    print(f"[cam_publisher] 依赖缺失: {e}")
    sys.exit(1)


def main():
    rospy.init_node("crane_cam_publisher", anonymous=False)

    device = rospy.get_param("~device", "/dev/video4")
    topic = rospy.get_param("~topic", "/crane/camera/image_raw")
    width = int(rospy.get_param("~width", 640))
    height = int(rospy.get_param("~height", 480))
    fps = float(rospy.get_param("~fps", 10.0))
    frame_id = rospy.get_param("~frame_id", "camera")
    # GMSL 相机原始格式（startup.sh 用的是 UYVY 1920x1080@30）
    src_width = int(rospy.get_param("~src_width", 1920))
    src_height = int(rospy.get_param("~src_height", 1080))
    src_fps = int(rospy.get_param("~src_fps", 30))

    # 优先用 GStreamer 管线读取 UYVY GMSL 相机（V4L2 直读对 UYVY 常失败）
    pipeline = (
        f"v4l2src device={device} ! "
        f"video/x-raw,format=UYVY,width={src_width},height={src_height},framerate={src_fps}/1 ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"videoscale ! video/x-raw,width={width},height={height} ! "
        f"appsink drop=true max-buffers=1"
    )
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        rospy.logwarn("GStreamer 管线打开失败，尝试 V4L2 直读")
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        rospy.logerr(f"无法打开相机: {device}（可能被 gst-launch 占用，先 pkill gst-launch-1.0）")
        sys.exit(1)

    pub = rospy.Publisher(topic, Image, queue_size=1)
    rate = rospy.Rate(fps)
    rospy.loginfo(f"[cam_publisher] {device} → {topic} @ {fps}Hz ({width}x{height})")

    while not rospy.is_shutdown():
        ok, frame = cap.read()
        if not ok or frame is None:
            rospy.logwarn_throttle(2.0, "相机读帧失败")
            rate.sleep()
            continue

        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        msg = Image()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = frame_id
        msg.height, msg.width = rgb.shape[:2]
        msg.encoding = "rgb8"
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = np.ascontiguousarray(rgb).tobytes()
        pub.publish(msg)
        rate.sleep()

    cap.release()


if __name__ == "__main__":
    main()
