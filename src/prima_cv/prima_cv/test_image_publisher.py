#!/usr/bin/env python3
"""
Offline test utility: Publishes video file or static image as ROS2 Image messages.
Use this to test prima_cv without the OAK-D camera.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class TestImagePublisher(Node):
    """
    Publishes images from a video file or camera to /oak/rgb/image_raw
    and optionally /oak/stereo/image_raw (synthetic depth).
    """

    def __init__(self):
        super().__init__("test_image_publisher")

        self.declare_parameter("source", "0")  # 0=webcam, path=file
        self.declare_parameter("publish_depth", True)
        self.declare_parameter("fps", 30.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("image_width", 1280)
        self.declare_parameter("image_height", 720)

        source = self.get_parameter("source").value
        self.publish_depth = self.get_parameter("publish_depth").value
        target_fps = self.get_parameter("fps").value
        self.loop = self.get_parameter("loop").value

        self.bridge = CvBridge()
        self.cap = None
        self.is_video_file = False

        # ── Open source ─────────────────────────────────────────────
        if source == "0" or source == "1":
            self.cap = cv2.VideoCapture(int(source))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.get_parameter("image_width").value)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.get_parameter("image_height").value)
            self.get_logger().info(f"Opened webcam {source}")
        else:
            path = Path(source)
            if not path.exists():
                self.get_logger().error(f"File not found: {path}")
                sys.exit(1)
            self.cap = cv2.VideoCapture(str(path))
            self.is_video_file = True
            self.get_logger().info(f"Opened video file: {path}")

        # ── Publishers ──────────────────────────────────────────────
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.rgb_pub = self.create_publisher(Image, "/oak/rgb/image_raw", qos)
        self.info_pub = self.create_publisher(CameraInfo, "/oak/rgb/camera_info", qos)

        if self.publish_depth:
            self.depth_pub = self.create_publisher(
                Image, "/oak/stereo/image_raw", qos
            )

        # ── Camera Info ─────────────────────────────────────────────
        self.camera_info = self._create_camera_info()

        # ── Timer ───────────────────────────────────────────────────
        period = 1.0 / target_fps
        self.timer = self.create_timer(period, self._timer_callback)
        self.frame_count = 0

        self.get_logger().info(
            f"Test publisher running at {target_fps} FPS. "
            f"Publishing to /oak/rgb/image_raw"
        )

    def _create_camera_info(self) -> CameraInfo:
        """Create dummy camera info matching OAK-D Pro RGB."""
        info = CameraInfo()
        info.header.frame_id = "oak_rgb_camera_optical_frame"
        info.width = self.get_parameter("image_width").value
        info.height = self.get_parameter("image_height").value

        # Approximate intrinsics for 1280x720
        fx = 910.0
        fy = 910.0
        cx = info.width / 2.0
        cy = info.height / 2.0

        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.distortion_model = "plumb_bob"

        return info

    def _timer_callback(self):
        ret, frame = self.cap.read()

        if not ret:
            if self.is_video_file and self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            if not ret:
                self.get_logger().warn("No more frames")
                return

        now = self.get_clock().now().to_msg()
        self.frame_count += 1

        # Publish RGB
        rgb_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        rgb_msg.header.stamp = now
        rgb_msg.header.frame_id = "oak_rgb_camera_optical_frame"
        self.rgb_pub.publish(rgb_msg)

        # Publish CameraInfo (throttled)
        if self.frame_count % 10 == 0:
            self.camera_info.header.stamp = now
            self.info_pub.publish(self.camera_info)

        # Publish synthetic depth (for testing)
        if self.publish_depth:
            # Create a simple gradient depth image (fake)
            h, w = frame.shape[:2]
            depth = np.zeros((h, w), dtype=np.uint16)

            # Gradient from center (closer) to edges (farther)
            cy, cx = h // 2, w // 2
            y, x = np.ogrid[:h, :w]
            dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            max_dist = np.sqrt(cx**2 + cy**2)

            # Depth in mm: 500mm (close) to 8000mm (far)
            depth = (500 + (dist / max_dist) * 7500).astype(np.uint16)

            depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding="mono16")
            depth_msg.header.stamp = now
            depth_msg.header.frame_id = "oak_rgb_camera_optical_frame"
            self.depth_pub.publish(depth_msg)

    def destroy_node(self):
        if self.cap:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TestImagePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()