"""
dummy_pipeline_publisher.py
────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Simulate the real robot data sources so pipeline_node.py can be
          tested on a laptop WITHOUT any hardware.

Publishes the EXACT same topics and formats as the real robot stack:

  Topic                        Type               Source being simulated
  ─────────────────────────────────────────────────────────────────────────
  /yolo/detections             std_msgs/String    prima_cv YoloDetectorNode
                               (JSON payload)     (animated obstacles)
  /bionic_frame                std_msgs/Int32     prima_navigation BionicProjectionNode
                                                  (horizontal pixel for freepath)
  /deepsort/tracked_objects    std_msgs/String    prima_cv DeepSORT node
                               (JSON payload)     (animated tracks with velocity)

Usage:
  # Inside the Docker container, with the workspace built:
  ros2 run prima_translator dummy_pipeline_publisher

  # You can adjust the frequencies using ROS 2 parameters:
  ros2 run prima_translator dummy_pipeline_publisher --ros-args -p yolo_hz:=15.0 -p tracker_hz:=15.0 -p bionic_hz:=30.0
"""

import json
import math

import rclpy
from rclpy.node import Node

from std_msgs.msg import String, Int32


class DummyPipelinePublisher(Node):
    def __init__(self) -> None:
        super().__init__("dummy_pipeline_publisher")

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter("width",  640)   # YOLO image width  (pixels)
        self.declare_parameter("height", 400)   # YOLO image height (pixels)
        
        # Individual topic publish rates
        self.declare_parameter("yolo_hz",    15.0)
        self.declare_parameter("tracker_hz", 15.0)
        self.declare_parameter("bionic_hz",  30.0)

        self.width  = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        
        yolo_hz    = float(self.get_parameter("yolo_hz").value)
        tracker_hz = float(self.get_parameter("tracker_hz").value)
        bionic_hz  = float(self.get_parameter("bionic_hz").value)

        # ── Publishers ────────────────────────────────────────────────────────
        self.det_pub   = self.create_publisher(String, "/yolo/detections", 10)
        self.track_pub = self.create_publisher(String, "/deepsort/tracked_objects", 10)
        self.frame_pub = self.create_publisher(Int32,  "/bionic_frame", 10)

        # Base time to keep animations continuous and small values for sin()
        self._start_time = self.get_clock().now().nanoseconds / 1e9

        # Create separate timers for each topic if hz > 0
        if yolo_hz > 0:
            self.create_timer(1.0 / yolo_hz,    self._publish_yolo)
        if tracker_hz > 0:
            self.create_timer(1.0 / tracker_hz, self._publish_tracker)
        if bionic_hz > 0:
            self.create_timer(1.0 / bionic_hz,  self._publish_bionic)

        self.get_logger().info(
            f"🟡 DummyPipelinePublisher active\n"
            f"   Image  : {self.width}×{self.height}\n"
            f"   Rates  : YOLO {yolo_hz} Hz | Tracker {tracker_hz} Hz | Bionic {bionic_hz} Hz\n"
            f"   Topics : /yolo/detections | /deepsort/tracked_objects | /bionic_frame"
        )

    # ── Obstacle definitions ───────────────────────────────────────────────────
    _OBSTACLES = [
        # person – left side, slow drift
        dict(id=1, cx0=0.25, cy0=0.45, fx=0.50, fy=0.35, amp=0.15,
             w_frac=0.06, h_frac=0.20, label="person", class_id=0, depth_m=1.8),
        # car – centre, medium orbit
        dict(id=2, cx0=0.55, cy0=0.50, fx=0.90, fy=0.70, amp=0.12,
             w_frac=0.12, h_frac=0.09, label="car", class_id=2, depth_m=2.5),
        # bicycle – right side, vertical bounce
        dict(id=3, cx0=0.78, cy0=0.42, fx=0.40, fy=0.80, amp=0.10,
             w_frac=0.08, h_frac=0.14, label="bicycle", class_id=1, depth_m=2.0),
    ]

    def _get_anim_time(self) -> float:
        """Returns time in seconds since node start for smooth animations."""
        return (self.get_clock().now().nanoseconds / 1e9) - self._start_time

    # ── Timed Callbacks ───────────────────────────────────────────────────────

    def _publish_yolo(self) -> None:
        t = self._get_anim_time()
        now = self.get_clock().now().to_msg()
        timestamp = now.sec + now.nanosec * 1e-9

        detections = []
        for obs in self._OBSTACLES:
            cx_norm = obs["cx0"] + obs["amp"] * math.sin(obs["fx"] * t)
            cy_norm = obs["cy0"] + obs["amp"] * math.cos(obs["fy"] * t)

            cx_px = self.width  * cx_norm
            cy_px = self.height * cy_norm
            bw    = self.width  * obs["w_frac"]
            bh    = self.height * obs["h_frac"]

            x1 = max(0, cx_px - bw / 2.0)
            y1 = max(0, cy_px - bh / 2.0)
            x2 = min(self.width,  cx_px + bw / 2.0)
            y2 = min(self.height, cy_px + bh / 2.0)
            
            bbox = [int(x1), int(y1), int(x2), int(y2)]
            conf = round(0.85 + 0.10 * math.sin(t + obs["cx0"]), 3)
            depth = round(obs["depth_m"] + 0.3 * math.sin(t * 0.5), 2)
            
            detections.append({
                "label":      obs["label"],
                "confidence": conf,
                "bbox":       bbox,
                "class_id":   obs["class_id"],
                "depth_m":    depth,
            })

        det_payload = {
            "timestamp":    timestamp,
            "frame_id":     "oak_rgb_camera_optical_frame",
            "image_width":  self.width,
            "image_height": self.height,
            "detections":   detections,
        }
        msg = String()
        msg.data = json.dumps(det_payload)
        self.det_pub.publish(msg)

    def _publish_tracker(self) -> None:
        t = self._get_anim_time()
        tracks = []
        
        for obs in self._OBSTACLES:
            cx_norm = obs["cx0"] + obs["amp"] * math.sin(obs["fx"] * t)
            cy_norm = obs["cy0"] + obs["amp"] * math.cos(obs["fy"] * t)
            
            vx_norm = obs["amp"] * obs["fx"] * math.cos(obs["fx"] * t)
            vy_norm = -obs["amp"] * obs["fy"] * math.sin(obs["fy"] * t)

            cx_px = self.width  * cx_norm
            cy_px = self.height * cy_norm
            bw    = self.width  * obs["w_frac"]
            bh    = self.height * obs["h_frac"]

            x1 = max(0, cx_px - bw / 2.0)
            y1 = max(0, cy_px - bh / 2.0)
            x2 = min(self.width,  cx_px + bw / 2.0)
            y2 = min(self.height, cy_px + bh / 2.0)
            
            bbox = [int(x1), int(y1), int(x2), int(y2)]
            conf = round(0.85 + 0.10 * math.sin(t + obs["cx0"]), 3)
            
            tracks.append({
                "track_id":    obs["id"],
                "label":       obs["label"],
                "confidence":  conf,
                "bbox":        bbox,
                "speed_m_s":   round(abs(vx_norm) * 5.0, 2),
                "velocity_2d": {
                    "vx_px": round(vx_norm * self.width, 2),
                    "vy_px": round(vy_norm * self.height, 2)
                }
            })

        track_payload = {"tracks": tracks}
        msg = String()
        msg.data = json.dumps(track_payload)
        self.track_pub.publish(msg)

    def _publish_bionic(self) -> None:
        t = self._get_anim_time()
        sweep_x = int((math.sin(t * 0.5) * 0.5 + 0.5) * self.width)
        msg = Int32()
        msg.data = sweep_x
        self.frame_pub.publish(msg)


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
