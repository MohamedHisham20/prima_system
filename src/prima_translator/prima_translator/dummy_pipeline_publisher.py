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

        # ── Image / timing parameters ─────────────────────────────────────────
        self.declare_parameter("width",   128)
        self.declare_parameter("height",  128)
        self.declare_parameter("rate_hz", 40.0)

        # ── Obstacle bbox sizes in pixels (controllable from CLI) ─────────────
        #   Set these to any positive float to resize each obstacle's bounding box.
        #   Example:  --ros-args -p obs1_w:=50.0 -p obs1_h:=25.0
        self.declare_parameter("obs0_w", 200.0)   # person  – narrow/tall
        self.declare_parameter("obs0_h", 20.0)
        self.declare_parameter("obs1_w", 150.0)   # car     – wide/short
        self.declare_parameter("obs1_h", 20.0)
        self.declare_parameter("obs2_w", 22.0)   # bicycle – medium
        self.declare_parameter("obs2_h", 30.0)

        self.width    = int(self.get_parameter("width").value)
        self.height   = int(self.get_parameter("height").value)
        self.rate_hz  = float(self.get_parameter("rate_hz").value)

        # Store obstacle sizes as (w_px, h_px) tuples indexed like _OBSTACLES
        self._obs_sizes = [
            (float(self.get_parameter("obs0_w").value),
             float(self.get_parameter("obs0_h").value)),
            (float(self.get_parameter("obs1_w").value),
             float(self.get_parameter("obs1_h").value)),
            (float(self.get_parameter("obs2_w").value),
             float(self.get_parameter("obs2_h").value)),
        ]

        self.bridge = CvBridge()

        self.depth_pub = self.create_publisher(Image,             "/oak/stereo/image_raw", 10)
        self.det_pub   = self.create_publisher(Detection2DArray,  "/ai/detections",        10)
        self.path_pub  = self.create_publisher(Path,              "/plan",                 10)

        self._t = 0.0
        self._timer = self.create_timer(1.0 / self.rate_hz, self._publish)

        self.get_logger().info(
            f"Dummy publishers active — image {self.width}×{self.height} @ {self.rate_hz} Hz\n"
            f"  Obstacle sizes (px): "
            f"person {self._obs_sizes[0]}, "
            f"car {self._obs_sizes[1]}, "
            f"bicycle {self._obs_sizes[2]}"
        )

    # ── Obstacle motion definitions ───────────────────────────────────────────
    #   Each entry drives BOTH the depth blob and the detection bbox centre.
    #   Keys: cx0/cy0 = rest position (0–1 normalised),
    #         fx/fy   = oscillation frequency (rad/s),
    #         px/py   = phase offset (rad),
    #         amp     = oscillation amplitude (0–1),
    #         r       = Gaussian blob radius (0–1, for depth image),
    #         dip     = depth reduction at blob centre (mm).
    _OBSTACLES = [
        # obstacle 0 – left lane, slow horizontal drift
        dict(cx0=0.25, cy0=0.40, fx=0.50, fy=0.35,
             px=0.0,              py=0.0,              amp=0.18, r=0.11, dip=950.0),
        # obstacle 1 – centre, faster elliptical orbit
        dict(cx0=0.55, cy0=0.55, fx=0.90, fy=0.70,
             px=math.pi / 3,     py=math.pi / 5,      amp=0.15, r=0.09, dip=850.0),
        # obstacle 2 – right lane, slow vertical bounce
        dict(cx0=0.78, cy0=0.45, fx=0.40, fy=0.80,
             px=math.pi * 2 / 3, py=math.pi * 2 / 3,  amp=0.12, r=0.10, dip=900.0),
    ]

    # Per-obstacle class label and confidence (size comes from ROS 2 params)
    _DET_META = [
        dict(class_id="person",  score=0.91),
        dict(class_id="car",     score=0.87),
        dict(class_id="bicycle", score=0.79),
    ]

    # ── Timer callback ────────────────────────────────────────────────────────

    def _publish(self) -> None:
        now = self.get_clock().now().to_msg()

        depth = self._make_depth_image(self.width, self.height, self._t)
        depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding="16UC1")
        depth_msg.header.stamp    = now
        depth_msg.header.frame_id = "oak_depth_frame"
        self.depth_pub.publish(depth_msg)

        det_msg = self._make_detections(now, self.width, self.height, self._t)
        self.det_pub.publish(det_msg)

        path_msg = self._make_path(now, self.width, self.height, self._t)
        self.path_pub.publish(path_msg)

        self._t += 1.0 / self.rate_hz

    # ── Data generators ───────────────────────────────────────────────────────

    def _make_depth_image(self, width: int, height: int, t: float) -> np.ndarray:
        """Gradient depth field with three independently-moving near-obstacle blobs."""
        x = np.linspace(0.0, 1.0, width,  dtype=np.float32)
        y = np.linspace(0.0, 1.0, height, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)

        base  = 1000.0 + 3000.0 * (0.2 + 0.8 * xv)   # 1.0 m → 3.4 m gradient
        depth = base.copy()

        for obs in self._OBSTACLES:
            cx   = obs["cx0"] + obs["amp"] * math.sin(obs["fx"] * t + obs["px"])
            cy   = obs["cy0"] + obs["amp"] * math.cos(obs["fy"] * t + obs["py"])
            blob = np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / (2.0 * obs["r"] ** 2)))
            depth -= obs["dip"] * blob

        return np.clip(depth, 300.0, 6000.0).astype(np.uint16)

    def _make_detections(
        self, stamp, width: int, height: int, t: float
    ) -> Detection2DArray:
        """Return three independently-moving obstacle detections."""
        msg = Detection2DArray()
        msg.header.stamp    = stamp
        msg.header.frame_id = "oak_depth_frame"

        for i, (obs, meta) in enumerate(zip(self._OBSTACLES, self._DET_META)):
            # Animate centre — same formula as the depth blob so they stay in sync
            cx_norm = obs["cx0"] + obs["amp"] * math.sin(obs["fx"] * t + obs["px"])
            cy_norm = obs["cy0"] + obs["amp"] * math.cos(obs["fy"] * t + obs["py"])

            obs_w, obs_h = self._obs_sizes[i]   # pixel size from ROS 2 params

            det = Detection2D()
            det.bbox.center.position.x = float(width  * cx_norm)
            det.bbox.center.position.y = float(height * cy_norm)
            det.bbox.size_x            = obs_w   # already float
            det.bbox.size_y            = obs_h

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = meta["class_id"]
            hyp.hypothesis.score    = meta["score"]
            det.results.append(hyp)
            msg.detections.append(det)

        return msg

    def _make_path(self, stamp, width: int, height: int, t: float) -> Path:
        msg = Path()
        msg.header.stamp    = stamp
        msg.header.frame_id = "map"

        for i in range(20):
            x = width  * (i / 19.0)
            y = height * (0.5 + 0.15 * math.sin(t * 0.6 + i * 0.3))

            ps = PoseStamped()
            ps.header.stamp    = stamp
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
