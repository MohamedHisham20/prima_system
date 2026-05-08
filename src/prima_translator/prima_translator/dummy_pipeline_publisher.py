"""
Dummy publisher for the phosphene pipeline.

Publishes:
  /oak/stereo/image_raw  sensor_msgs/Image (16UC1)   synthetic depth
  /ai/detections         vision_msgs/Detection2DArray
  /plan                  nav_msgs/Path
"""

import math
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge


class DummyPipelinePublisher(Node):
    def __init__(self) -> None:
        super().__init__("dummy_pipeline_publisher")

        self.declare_parameter("width", 640)
        self.declare_parameter("height", 400)
        self.declare_parameter("rate_hz", 5.0)

        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.rate_hz = float(self.get_parameter("rate_hz").value)

        self.bridge = CvBridge()

        self.depth_pub = self.create_publisher(Image, "/oak/stereo/image_raw", 10)
        self.det_pub = self.create_publisher(Detection2DArray, "/ai/detections", 10)
        self.path_pub = self.create_publisher(Path, "/plan", 10)

        self._t = 0.0
        self._timer = self.create_timer(1.0 / self.rate_hz, self._publish)

        self.get_logger().info(
            "Dummy publishers active on /oak/stereo/image_raw, /ai/detections, /plan"
        )

    def _publish(self) -> None:
        now = self.get_clock().now().to_msg()

        depth = self._make_depth_image(self.width, self.height, self._t)
        depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding="16UC1")
        depth_msg.header.stamp = now
        depth_msg.header.frame_id = "oak_depth_frame"
        self.depth_pub.publish(depth_msg)

        det_msg = self._make_detections(now, self.width, self.height, self._t)
        self.det_pub.publish(det_msg)

        path_msg = self._make_path(now, self.width, self.height, self._t)
        self.path_pub.publish(path_msg)

        self._t += 1.0 / self.rate_hz

    def _make_depth_image(self, width: int, height: int, t: float) -> np.ndarray:
        # Base depth gradient (in mm) plus a moving "near" obstacle blob.
        x = np.linspace(0.0, 1.0, width, dtype=np.float32)
        y = np.linspace(0.0, 1.0, height, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)

        base = 1000.0 + 3000.0 * (0.2 + 0.8 * xv)  # 1.0m to 3.4m

        cx = 0.3 + 0.2 * math.sin(t * 0.7)
        cy = 0.5 + 0.2 * math.cos(t * 0.5)
        r = 0.12
        blob = np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / (2.0 * r**2)))

        depth = base - 900.0 * blob
        depth = np.clip(depth, 300.0, 6000.0).astype(np.uint16)
        return depth

    def _make_detections(
        self, stamp, width: int, height: int, t: float
    ) -> Detection2DArray:
        msg = Detection2DArray()
        msg.header.stamp = stamp
        msg.header.frame_id = "oak_depth_frame"

        det = Detection2D()
        det.bbox.center.position.x = width * (0.5 + 0.2 * math.sin(t))
        det.bbox.center.position.y = height * (0.5 + 0.2 * math.cos(t * 0.8))
        det.bbox.size_x = width * 0.15
        det.bbox.size_y = height * 0.25

        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = "person"
        hyp.hypothesis.score = 0.85
        det.results.append(hyp)

        msg.detections.append(det)
        return msg

    def _make_path(self, stamp, width: int, height: int, t: float) -> Path:
        msg = Path()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"

        for i in range(20):
            x = width * (i / 19.0)
            y = height * (0.5 + 0.15 * math.sin(t * 0.6 + i * 0.3))

            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = "map"
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)

        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DummyPipelinePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
