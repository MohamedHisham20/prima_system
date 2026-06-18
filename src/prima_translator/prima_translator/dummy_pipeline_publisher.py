"""
dummy_pipeline_publisher.py
────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Simulate the real robot data sources so pipeline_node.py can be
          tested on a laptop WITHOUT any hardware (no OAK-D, no Nav2, no YOLO).

Publishes the EXACT same topics and formats as the real robot stack:

  Topic                    Type                   Source being simulated
  ─────────────────────────────────────────────────────────────────────────
  /oak/stereo/image_raw    sensor_msgs/Image       OAK-D Pro stereo depth
                           encoding: 16UC1         (mm, animates obstacles)
  /yolo/detections         std_msgs/String         prima_cv YoloDetectorNode
                           (JSON payload)          (3 animated obstacles)
  /plan                    nav_msgs/Path           Nav2 global planner
                           (map frame, metres)     (sinusoidal path ahead)

YOLO JSON format  (matches prima_cv/yolo_detector_node.py exactly):
  {
    "timestamp":    float,
    "frame_id":     "oak_rgb_camera_optical_frame",
    "image_width":  int,    ← matches self.width (default 640)
    "image_height": int,    ← matches self.height (default 400)
    "detections": [
      {
        "label":      str,           ← "person" | "car" | "bicycle"
        "confidence": float,         ← 0.0 – 1.0
        "bbox":       [x1,y1,x2,y2], ← XYXY pixel coords on image
        "class_id":   int,           ← numeric class index
        "depth_m":    float          ← estimated depth in metres
      }
    ]
  }

Nav2 Path format  (map frame, metres — matches real Nav2 global planner):
  poses[0] ≈ robot current position (near 0,0)
  poses[N] ≈ 3–4 m ahead along +X
  heading  = +X direction (robot walks forward)
  lateral  = sinusoidal wobble to simulate path curves

Usage:
  # Inside the Docker container, with the workspace built:
  ros2 run prima_translator dummy_pipeline_publisher

  # Or via the pipeline launch file (use_dummy arg removed — run manually):
  ros2 run prima_translator dummy_pipeline_publisher &
  ros2 run prima_translator pipeline_node
"""

import json
import math

import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import String
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge


class DummyPipelinePublisher(Node):
    def __init__(self) -> None:
        super().__init__("dummy_pipeline_publisher")

        # ── Parameters ────────────────────────────────────────────────────────
        # Image dimensions must match what pipeline_node expects from YOLO JSON.
        # Default 640×400 matches typical OAK-D RGB stream resolution.
        self.declare_parameter("width",    640)   # YOLO image width  (pixels)
        self.declare_parameter("height",   400)   # YOLO image height (pixels)
        self.declare_parameter("rate_hz",  15.0)  # Publish rate (match OAK-D fps)

        # Path parameters
        self.declare_parameter("path_length_m", 4.0)   # metres ahead for path
        self.declare_parameter("path_points",   20)     # number of path waypoints

        self.width         = int(self.get_parameter("width").value)
        self.height        = int(self.get_parameter("height").value)
        self.rate_hz       = float(self.get_parameter("rate_hz").value)
        self.path_length_m = float(self.get_parameter("path_length_m").value)
        self.path_points   = int(self.get_parameter("path_points").value)

        self.bridge = CvBridge()

        # ── Publishers ────────────────────────────────────────────────────────
        self.depth_pub = self.create_publisher(Image,  "/oak/stereo/image_raw", 10)
        self.det_pub   = self.create_publisher(String, "/yolo/detections",      10)
        self.path_pub  = self.create_publisher(Path,   "/plan",                 10)

        self._t = 0.0
        self._timer = self.create_timer(1.0 / self.rate_hz, self._publish)

        self.get_logger().info(
            f"🟡 DummyPipelinePublisher active\n"
            f"   Image  : {self.width}×{self.height} @ {self.rate_hz} Hz\n"
            f"   Path   : {self.path_points} waypoints over {self.path_length_m} m\n"
            f"   Topics : /oak/stereo/image_raw | /yolo/detections | /plan"
        )

    # ── Obstacle definitions ───────────────────────────────────────────────────
    #   cx0/cy0  – rest position (normalised 0-1 on YOLO image)
    #   fx/fy    – oscillation frequency (rad/s)
    #   amp      – oscillation amplitude (normalised)
    #   w_frac   – bbox width  as fraction of image width
    #   h_frac   – bbox height as fraction of image height
    #   r        – Gaussian blob radius for depth image (normalised)
    #   dip      – depth reduction at blob centre (mm)
    _OBSTACLES = [
        # person – left side, slow drift
        dict(cx0=0.25, cy0=0.45, fx=0.50, fy=0.35, amp=0.15,
             w_frac=0.06, h_frac=0.20, r=0.08, dip=900.0,
             label="person", class_id=0, depth_m=1.8),
        # car – centre, medium orbit
        dict(cx0=0.55, cy0=0.50, fx=0.90, fy=0.70, amp=0.12,
             w_frac=0.12, h_frac=0.09, r=0.07, dip=800.0,
             label="car", class_id=2, depth_m=2.5),
        # bicycle – right side, vertical bounce
        dict(cx0=0.78, cy0=0.42, fx=0.40, fy=0.80, amp=0.10,
             w_frac=0.08, h_frac=0.14, r=0.07, dip=850.0,
             label="bicycle", class_id=1, depth_m=2.0),
    ]

    # ── Timer callback ────────────────────────────────────────────────────────

    def _publish(self) -> None:
        now = self.get_clock().now().to_msg()
        timestamp = now.sec + now.nanosec * 1e-9

        # ── 1. Depth image ────────────────────────────────────────────────────
        # Use DEPTH_W × DEPTH_H for the synthetic depth frame.
        # depthai-ros v3 stereo stream is typically 640×400 at default preset.
        depth_w, depth_h = self.width, self.height
        depth = self._make_depth_image(depth_w, depth_h, self._t)
        depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding="16UC1")
        depth_msg.header.stamp    = now
        depth_msg.header.frame_id = "oak_stereo_camera_frame"
        self.depth_pub.publish(depth_msg)

        # ── 2. YOLO detections (std_msgs/String JSON) ─────────────────────────
        #    Exactly matches prima_cv/yolo_detector_node.py output format.
        detections = self._make_detections(self.width, self.height, self._t)
        payload = {
            "timestamp":    timestamp,
            "frame_id":     "oak_rgb_camera_optical_frame",
            "image_width":  self.width,
            "image_height": self.height,
            "detections":   detections,
        }
        det_msg = String()
        det_msg.data = json.dumps(payload)
        self.det_pub.publish(det_msg)

        # ── 3. Nav2 global path (map frame, metres) ───────────────────────────
        #    Exactly matches nav_msgs/Path from Nav2 global planner.
        path_msg = self._make_nav2_path(now, self._t)
        self.path_pub.publish(path_msg)

        self._t += 1.0 / self.rate_hz

    # ── Data generators ───────────────────────────────────────────────────────

    def _make_depth_image(self, width: int, height: int, t: float) -> np.ndarray:
        """Gradient depth field with three independently-moving obstacle blobs."""
        x = np.linspace(0.0, 1.0, width,  dtype=np.float32)
        y = np.linspace(0.0, 1.0, height, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)

        # Background: distance gradient 1.0 m → 3.5 m left-to-right
        base  = 1000.0 + 2500.0 * (0.2 + 0.8 * xv)
        depth = base.copy()

        for obs in self._OBSTACLES:
            cx   = obs["cx0"] + obs["amp"] * math.sin(obs["fx"] * t)
            cy   = obs["cy0"] + obs["amp"] * math.cos(obs["fy"] * t)
            blob = np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / (2.0 * obs["r"] ** 2)))
            depth -= obs["dip"] * blob

        return np.clip(depth, 300.0, 6000.0).astype(np.uint16)

    def _make_detections(self, width: int, height: int, t: float) -> list:
        """
        Return 3 animated detection dicts in YOLO JSON format.
        bbox is XYXY pixel coordinates on the YOLO image.
        """
        detections = []
        for obs in self._OBSTACLES:
            # Animate centre
            cx_norm = obs["cx0"] + obs["amp"] * math.sin(obs["fx"] * t)
            cy_norm = obs["cy0"] + obs["amp"] * math.cos(obs["fy"] * t)

            cx_px = width  * cx_norm
            cy_px = height * cy_norm
            bw    = width  * obs["w_frac"]
            bh    = height * obs["h_frac"]

            x1 = max(0, cx_px - bw / 2.0)
            y1 = max(0, cy_px - bh / 2.0)
            x2 = min(width,  cx_px + bw / 2.0)
            y2 = min(height, cy_px + bh / 2.0)

            detections.append({
                "label":      obs["label"],
                "confidence": round(0.85 + 0.10 * math.sin(t + obs["cx0"]), 3),
                "bbox":       [int(x1), int(y1), int(x2), int(y2)],  # XYXY
                "class_id":   obs["class_id"],
                "depth_m":    round(obs["depth_m"] + 0.3 * math.sin(t * 0.5), 2),
            })

        return detections

    def _make_nav2_path(self, stamp, t: float) -> Path:
        """
        Simulate a Nav2 global path in the map frame (metres).

        The robot is at (0, 0) facing +X.  The path runs forward from the
        robot's position with a gentle sinusoidal curve, matching what
        Nav2 produces in a typical corridor.
        """
        msg = Path()
        msg.header.stamp    = stamp
        msg.header.frame_id = "map"

        n = self.path_points
        for i in range(n):
            frac = i / max(1, n - 1)

            # Forward progress: 0 → path_length_m along +X (robot heading)
            forward_m = frac * self.path_length_m

            # Lateral oscillation: gentle S-curve ±0.4 m
            lateral_m = 0.4 * math.sin(t * 0.4 + frac * math.pi)

            ps = PoseStamped()
            ps.header.stamp    = stamp
            ps.header.frame_id = "map"
            ps.pose.position.x = float(forward_m)   # metres along +X
            ps.pose.position.y = float(lateral_m)   # metres lateral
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
