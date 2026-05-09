#!/usr/bin/env python3
"""
On-device YOLO on OAK using DepthAI v3 (same construction as yolo_test.py):
  Camera + DetectionNetwork with NNModelDescription.

Publishes (same contract as yolo_detector_node where applicable):
  - /yolo/detections (std_msgs/String JSON)
  - /yolo/overlay (sensor_msgs/Image) [optional]

Important: one USB OAK is typically exclusive. Do not run depthai_ros_driver
 rgbd_pcl on the same device while this node is running.
"""

from __future__ import annotations

import json
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import depthai as dai
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Point, Vector3
from sensor_msgs.msg import Image
from std_msgs.msg import ColorRGBA, Header, String
from visualization_msgs.msg import Marker, MarkerArray


def _frame_norm(
    frame_shape_hw: Tuple[int, int], bbox: Tuple[float, float, float, float]
) -> Tuple[int, int, int, int]:
    h, w = frame_shape_hw
    norm_vals = np.array([w, h, w, h], dtype=np.float32)
    bb = np.clip(np.array(bbox, dtype=np.float32), 0.0, 1.0)
    x1, y1, x2, y2 = (bb * norm_vals).astype(int).tolist()
    return int(x1), int(y1), int(x2), int(y2)


def _get_class_color(label: str) -> Tuple[float, float, float]:
    colors = {
        "person": (0.2, 0.8, 0.2),
        "chair": (0.9, 0.6, 0.1),
        "table": (0.6, 0.4, 0.2),
        "door": (0.3, 0.3, 0.9),
        "stairs": (0.9, 0.2, 0.2),
        "car": (0.2, 0.5, 0.9),
        "bicycle": (0.8, 0.2, 0.8),
    }
    return colors.get(label, (0.5, 0.5, 0.5))


def _estimate_object_size(label: str) -> Tuple[float, float, float]:
    sizes = {
        "person": (0.5, 0.3, 1.7),
        "chair": (0.4, 0.4, 0.9),
        "table": (0.8, 0.6, 0.7),
        "door": (0.9, 0.1, 2.0),
        "stairs": (1.0, 0.3, 0.2),
        "car": (2.0, 1.0, 1.5),
        "bicycle": (1.5, 0.5, 1.0),
    }
    return sizes.get(label, (0.5, 0.5, 0.5))


def _draw_overlay(image: np.ndarray, detections: List[dict]) -> np.ndarray:
    overlay = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = det["confidence"]
        color_float = _get_class_color(label)
        color = (
            int(color_float[2] * 255),
            int(color_float[1] * 255),
            int(color_float[0] * 255),
        )
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
        cv2.putText(
            overlay,
            text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
    return overlay


def _create_markers(
    detections: List[dict], header: Header, now, marker_lifetime: float
) -> List[Marker]:
    markers: List[Marker] = []
    for i, det in enumerate(detections):
        marker = Marker()
        marker.header = header
        marker.header.stamp = now
        marker.ns = "yolo_detections"
        marker.id = i
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.lifetime.sec = int(marker_lifetime)
        marker.lifetime.nanosec = int((marker_lifetime % 1) * 1e9)
        pos_3d = det.get("position_3d")
        if pos_3d:
            marker.pose.position = Point(
                x=pos_3d["x"], y=pos_3d["y"], z=pos_3d["z"]
            )
        else:
            marker.pose.position = Point(x=2.0, y=0.0, z=0.5)
        size = _estimate_object_size(det["label"])
        marker.scale = Vector3(x=size[0], y=size[1], z=size[2])
        c = _get_class_color(det["label"])
        marker.color.r = c[0]
        marker.color.g = c[1]
        marker.color.b = c[2]
        marker.color.a = 0.6
        text_marker = Marker()
        text_marker.header = marker.header
        text_marker.ns = "yolo_labels"
        text_marker.id = i + 1000
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.lifetime = marker.lifetime
        text_marker.pose.position = Point(
            x=marker.pose.position.x,
            y=marker.pose.position.y,
            z=marker.pose.position.z + size[2] / 2 + 0.1,
        )
        text_marker.scale.z = 0.15
        text_marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        depth_str = f"{det['depth_m']:.1f}m" if det.get("depth_m") else "?"
        text_marker.text = f"{det['label']} {det['confidence']:.0%} {depth_str}"
        markers.append(marker)
        markers.append(text_marker)
    if not detections:
        del_marker = Marker()
        del_marker.header = header
        del_marker.header.stamp = now
        del_marker.ns = "yolo_detections"
        del_marker.id = 0
        del_marker.action = Marker.DELETEALL
        markers.append(del_marker)
    return markers


class OakYoloDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("oak_yolo_detector")

        self.declare_parameter("nn_model_description", "yolov6-nano")
        self.declare_parameter("confidence_threshold", 0.25)
        self.declare_parameter("frame_id", "oak_rgb_camera_optical_frame")
        self.declare_parameter("publish_overlay", True)
        self.declare_parameter("overlay_topic", "/yolo/overlay")
        self.declare_parameter("publish_markers", False)
        self.declare_parameter("marker_lifetime_sec", 0.5)
        self.declare_parameter("poll_timer_period_sec", 0.01)
        self.declare_parameter("target_classes", [""])

        self._nn_id = self.get_parameter("nn_model_description").value
        self._conf_thresh = float(self.get_parameter("confidence_threshold").value)
        self._frame_id = self.get_parameter("frame_id").value
        self._publish_overlay = self.get_parameter("publish_overlay").value
        self._overlay_topic = self.get_parameter("overlay_topic").value
        self._publish_markers = self.get_parameter("publish_markers").value
        self._marker_lifetime = float(self.get_parameter("marker_lifetime_sec").value)
        self._poll_sec = float(self.get_parameter("poll_timer_period_sec").value)
        raw_targets = list(self.get_parameter("target_classes").value)
        self._target_classes: Optional[List[str]] = (
            None if not raw_targets or raw_targets == [""] else raw_targets
        )

        qos_reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self._det_pub = self.create_publisher(String, "/yolo/detections", qos_reliable)
        self._marker_pub = None
        if self._publish_markers:
            self._marker_pub = self.create_publisher(
                MarkerArray, "/yolo/markers", qos_reliable
            )

        self._overlay_pub = None
        if self._publish_overlay:
            self._overlay_pub = self.create_publisher(
                Image, self._overlay_topic, qos_reliable
            )

        self._bridge = None
        try:
            from cv_bridge import CvBridge

            self._bridge = CvBridge()
        except ImportError:
            self.get_logger().warn("cv_bridge not available; overlay disabled")
            self._publish_overlay = False

        self._pipeline: Optional[dai.Pipeline] = None
        self._q_rgb = None
        self._q_det = None
        self._label_map: Sequence[str] = []
        self._latest_bgr: Optional[np.ndarray] = None

        self._frame_count = 0
        self._start_mono = time.monotonic()
        self._inference_times: List[float] = []

        self._start_depthai_pipeline()

        self.create_timer(self._poll_sec, self._poll_depthai)
        self.get_logger().info(
            f"oak_yolo_detector running: NN={self._nn_id}, "
            f"conf>={self._conf_thresh}, frame_id={self._frame_id}"
        )

    def _start_depthai_pipeline(self) -> None:
        self._pipeline = dai.Pipeline()
        camera_node = self._pipeline.create(dai.node.Camera).build()
        detection_network = self._pipeline.create(dai.node.DetectionNetwork).build(
            camera_node, dai.NNModelDescription(self._nn_id)
        )
        self._label_map = detection_network.getClasses()
        self._q_rgb = detection_network.passthrough.createOutputQueue()
        self._q_det = detection_network.out.createOutputQueue()
        self._pipeline.start()
        self.get_logger().info(
            f"DepthAI pipeline started; {len(self._label_map)} label(s) in map"
        )

    def _dai_to_det_dicts(
        self, frame_bgr: np.ndarray, raw_dets: Sequence
    ) -> List[dict]:
        h, w = frame_bgr.shape[0], frame_bgr.shape[1]
        out: List[dict] = []
        for det in raw_dets:
            conf = float(det.confidence)
            if conf < self._conf_thresh:
                continue
            cls_id = int(det.label)
            label = (
                self._label_map[cls_id]
                if cls_id < len(self._label_map)
                else str(cls_id)
            )
            if self._target_classes is not None and label not in self._target_classes:
                continue
            x1, y1, x2, y2 = _frame_norm(
                (h, w), (det.xmin, det.ymin, det.xmax, det.ymax)
            )
            out.append(
                {
                    "label": label,
                    "confidence": round(conf, 3),
                    "bbox": [x1, y1, x2, y2],
                    "class_id": cls_id,
                }
            )
        return out

    def _poll_depthai(self) -> None:
        if self._pipeline is None or not self._pipeline.isRunning():
            return

        in_rgb = self._q_rgb.tryGet()
        while in_rgb is not None:
            self._latest_bgr = in_rgb.getCvFrame()
            in_rgb = self._q_rgb.tryGet()

        in_det = self._q_det.tryGet()
        if in_det is None:
            return

        t0 = time.monotonic()
        frame = self._latest_bgr
        if frame is None:
            return

        detections = self._dai_to_det_dicts(frame, in_det.detections)
        stamp = self.get_clock().now()
        ts = stamp.nanoseconds * 1e-9

        payload = {
            "timestamp": ts,
            "frame_id": self._frame_id,
            "image_width": int(frame.shape[1]),
            "image_height": int(frame.shape[0]),
            "detections": detections,
        }
        msg = String()
        msg.data = json.dumps(payload, default=str)
        self._det_pub.publish(msg)

        header = Header()
        header.stamp = stamp.to_msg()
        header.frame_id = self._frame_id

        if self._publish_markers and self._marker_pub is not None:
            now = stamp.to_msg()
            markers = _create_markers(
                detections, header, now, self._marker_lifetime
            )
            self._marker_pub.publish(MarkerArray(markers=markers))

        if self._publish_overlay and self._overlay_pub is not None and self._bridge:
            overlay = _draw_overlay(frame, detections)
            omsg = self._bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
            omsg.header = header
            self._overlay_pub.publish(omsg)

        dt_ms = (time.monotonic() - t0) * 1000.0
        self._inference_times.append(dt_ms)
        self._frame_count += 1
        if self._frame_count % 30 == 0:
            elapsed = time.monotonic() - self._start_mono
            fps = self._frame_count / max(elapsed, 1e-6)
            avg_lat = float(np.mean(self._inference_times[-30:]))
            self.get_logger().info(
                f"FPS: {fps:.1f} | callback: {avg_lat:.1f}ms | dets: {len(detections)}"
            )

    def destroy_node(self) -> bool:
        if self._pipeline is not None and self._pipeline.isRunning():
            self._pipeline.stop()
            self.get_logger().info("DepthAI pipeline stopped")
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OakYoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
