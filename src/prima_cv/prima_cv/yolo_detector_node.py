#!/usr/bin/env python3
"""
prima_cv – YOLOv8 obstacle detection node.

Subscribes to:
  - /oak/rgb/image_raw (sensor_msgs/Image)
  - /oak/stereo/image_raw (sensor_msgs/Image) [optional, for depth]
  - /oak/rgb/camera_info (sensor_msgs/CameraInfo)

Publishes:
  - /yolo/detections (std_msgs/String JSON)
  - /deepsort/tracked_objects (std_msgs/String JSON) [optional, enable_tracking]
  - /yolo/markers (visualization_msgs/MarkerArray) [optional]
"""

import json
import time
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

from rcl_interfaces.msg import SetParametersResult

if TYPE_CHECKING:
    from .tracking.deepsort_wrapper import DeepsortTracker

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String, Header, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from cv_bridge import CvBridge

from .depth_processor import DepthProcessor


class YoloDetectorNode(Node):
    """
    ROS2 node for YOLOv8 obstacle detection with depth integration.
    """

    def __init__(self):
        super().__init__("yolo_detector")

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter("model_path", "yolov8n.pt")
        self.declare_parameter("confidence_threshold", 0.5)
        self.declare_parameter("nms_iou_threshold", 0.45)
        self.declare_parameter("publish_markers", True)
        self.declare_parameter("marker_lifetime_sec", 0.5)
        self.declare_parameter("publish_overlay", True)
        self.declare_parameter("overlay_topic", "/yolo/overlay")
        self.declare_parameter("target_classes", [""])  # empty = all classes
        self.declare_parameter("device", "cuda:0")  # 'cpu', 'cuda:0', '0'
        self.declare_parameter("input_size", 640)
        self.declare_parameter("enable_depth", True)
        self.declare_parameter("depth_topic", "/oak/stereo/image_raw")
        self.declare_parameter("rgb_topic", "/oak/rgb/image_raw")
        self.declare_parameter("camera_info_topic", "/oak/rgb/camera_info")
        self.declare_parameter("use_tensorrt", False)
        self.declare_parameter("tensorrt_engine_path", "")
        self.declare_parameter("enable_tracking", False)
        self.declare_parameter("tracked_objects_topic", "/deepsort/tracked_objects")
        self.declare_parameter("track_max_age", 30)
        self.declare_parameter("track_n_init", 3)
        self.declare_parameter("track_embedder_gpu", True)
        self.declare_parameter("track_velocity_smoothing", 0.3)
        self.declare_parameter("track_draw_on_overlay", True)

        self.model_path = self.get_parameter("model_path").value
        self.conf_thresh = self.get_parameter("confidence_threshold").value
        self.nms_iou = self.get_parameter("nms_iou_threshold").value
        self.publish_markers = self.get_parameter("publish_markers").value
        self.marker_lifetime = self.get_parameter("marker_lifetime_sec").value
        self.publish_overlay = self.get_parameter("publish_overlay").value
        self.overlay_topic = self.get_parameter("overlay_topic").value
        self.target_classes = self.get_parameter("target_classes").value
        self.device = self.get_parameter("device").value
        self.input_size = self.get_parameter("input_size").value
        self.enable_depth = self.get_parameter("enable_depth").value
        self.use_tensorrt = self.get_parameter("use_tensorrt").value
        self.trt_engine_path = self.get_parameter("tensorrt_engine_path").value
        self.enable_tracking = self.get_parameter("enable_tracking").value
        self.tracked_objects_topic = self.get_parameter("tracked_objects_topic").value
        self.track_max_age = int(self.get_parameter("track_max_age").value)
        self.track_n_init = int(self.get_parameter("track_n_init").value)
        self.track_embedder_gpu = self.get_parameter("track_embedder_gpu").value
        self.track_velocity_smoothing = float(
            self.get_parameter("track_velocity_smoothing").value
        )
        self.track_draw_on_overlay = self.get_parameter("track_draw_on_overlay").value

        # ── State ───────────────────────────────────────────────────
        self.bridge = CvBridge()
        self.depth_processor = DepthProcessor()
        self.latest_depth: Optional[np.ndarray] = None
        self.latest_camera_info: Optional[dict] = None
        self.frame_id = "oak_rgb_camera_optical_frame"
        self.model = None
        self.class_names = []

        # Performance tracking
        self.inference_times = []
        self.frame_count = 0
        self.start_time = time.monotonic()
        self.last_nn_latency = 0.0
        self._tracker: Optional["DeepsortTracker"] = None
        self._latest_tracks: List[dict] = []

        # ── QoS ─────────────────────────────────────────────────────
        # Best effort for camera (matches depthai_ros_driver default)
        qos_best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        qos_reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── Publishers ──────────────────────────────────────────────
        self.det_pub = self.create_publisher(String, "/yolo/detections", qos_reliable)
        self.tracked_pub = None
        if self.enable_tracking:
            self.tracked_pub = self.create_publisher(
                String, self.tracked_objects_topic, qos_reliable
            )
            self.get_logger().info(
                f"Tracking enabled — publishing to {self.tracked_objects_topic}"
            )
        if self.publish_markers:
            self.marker_pub = self.create_publisher(
                MarkerArray, "/yolo/markers", qos_reliable
            )
            self.get_logger().info("MarkerArray publisher enabled on /yolo/markers")

        if self.publish_overlay:
            self.overlay_pub = self.create_publisher(
                Image, self.overlay_topic, qos_reliable
            )
            self.get_logger().info(f"Overlay publisher enabled on {self.overlay_topic}")

        # ── Subscribers ─────────────────────────────────────────────
        rgb_topic = self.get_parameter("rgb_topic").value
        self.rgb_sub = self.create_subscription(
            Image,
            rgb_topic,
            self._rgb_callback,
            qos_best_effort,
        )
        self.get_logger().info(f"Subscribed to RGB: {rgb_topic}")

        if self.enable_depth:
            depth_topic = self.get_parameter("depth_topic").value
            self.depth_sub = self.create_subscription(
                Image,
                depth_topic,
                self._depth_callback,
                qos_best_effort,
            )
            self.get_logger().info(f"Subscribed to Depth: {depth_topic}")

        cam_info_topic = self.get_parameter("camera_info_topic").value
        self.info_sub = self.create_subscription(
            CameraInfo,
            cam_info_topic,
            self._camera_info_callback,
            qos_best_effort,
        )

        # ── Model Loading ───────────────────────────────────────────
        self._load_model()
        if self.enable_tracking:
            self._init_tracker()

        self.add_on_set_parameters_callback(self._on_parameters_set)

        self.get_logger().info("✅ YOLO detector node initialized")

    # ═══════════════════════════════════════════════════════════════
    #  MODEL LOADING
    # ═══════════════════════════════════════════════════════════════

    def _load_model(self):
        """Load YOLOv8 model (PyTorch or TensorRT)."""
        try:
            from ultralytics import YOLO
        except ImportError:
            self.get_logger().error(
                "ultralytics not installed. Run: pip install ultralytics"
            )
            raise

        model_path = self.model_path

        # Auto-download if just a name like 'yolov8n.pt'
        if not Path(model_path).exists() and not model_path.endswith(".pt"):
            model_path = f"{model_path}.pt"

        self.get_logger().info(f"Loading YOLO model: {model_path} on {self.device}")

        if self.use_tensorrt and self.trt_engine_path:
            # TensorRT path for Jetson optimization
            trt_path = Path(self.trt_engine_path)
            if trt_path.exists():
                self.get_logger().info(f"Loading TensorRT engine: {trt_path}")
                self.model = YOLO(str(trt_path))
            else:
                self.get_logger().warn(
                    f"TensorRT engine not found at {trt_path}, falling back to PyTorch"
                )
                self.model = YOLO(model_path)
                # Optionally export to TensorRT here
                # self.model.export(format="engine", device=self.device)
        else:
            self.model = YOLO(model_path)

        # Warmup
        dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        self.model.predict(dummy, verbose=False, device=self.device)
        self.class_names = self.model.names

        try:
            import torch

            cuda_ok = torch.cuda.is_available()
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "N/A"
        except Exception as e:
            cuda_ok = False
            gpu_name = f"check failed ({e})"

        self.get_logger().info(
            f"Inference device check: requested={self.device}, "
            f"torch.cuda.is_available()={cuda_ok}, gpu={gpu_name}"
        )

        self.get_logger().info(
            f"Model loaded. Classes: {len(self.class_names)}. "
            f"Target filter: {self.target_classes if self.target_classes[0] else 'ALL'}"
        )

    def _init_tracker(self) -> None:
        """Lazy-load DeepSORT (pretrained MobileNet embedder)."""
        from .tracking.deepsort_wrapper import DeepsortTracker

        embedder_gpu = self.track_embedder_gpu
        if embedder_gpu:
            try:
                import torch

                embedder_gpu = torch.cuda.is_available()
            except Exception:
                embedder_gpu = False

        self._tracker = DeepsortTracker(
            logger=self.get_logger(),
            max_age=self.track_max_age,
            n_init=self.track_n_init,
            embedder_gpu=embedder_gpu,
            velocity_smoothing=self.track_velocity_smoothing,
        )
        self.get_logger().info(
            f"DeepSORT tracker ready (max_age={self.track_max_age}, "
            f"n_init={self.track_n_init}, embedder_gpu={embedder_gpu})"
        )

    def _shutdown_tracker(self) -> None:
        self._tracker = None
        self._latest_tracks = []

    def _on_parameters_set(self, params):
        for param in params:
            if param.name != "enable_tracking":
                continue
            want_tracking = bool(param.value)
            if want_tracking == self.enable_tracking:
                continue
            self.enable_tracking = want_tracking
            if want_tracking:
                if self.tracked_pub is None:
                    qos_reliable = QoSProfile(
                        reliability=ReliabilityPolicy.RELIABLE,
                        history=HistoryPolicy.KEEP_LAST,
                        depth=10,
                    )
                    self.tracked_pub = self.create_publisher(
                        String, self.tracked_objects_topic, qos_reliable
                    )
                self._init_tracker()
                self.get_logger().info("DeepSORT tracking enabled at runtime")
            else:
                self._shutdown_tracker()
                self.get_logger().info("DeepSORT tracking disabled at runtime")
        return SetParametersResult(successful=True)

    # ═══════════════════════════════════════════════════════════════
    #  CALLBACKS
    # ═══════════════════════════════════════════════════════════════

    def _camera_info_callback(self, msg: CameraInfo):
        """Cache camera intrinsics for 3D deprojection."""
        if self.latest_camera_info is None:
            self.latest_camera_info = {
                "K": msg.k,
                "D": msg.d,
                "width": msg.width,
                "height": msg.height,
                "distortion_model": msg.distortion_model,
            }
            self.frame_id = msg.header.frame_id or self.frame_id
            self.get_logger().info(f"Camera info received. Frame: {self.frame_id}")

    def _depth_callback(self, msg: Image):
        """Cache latest depth image."""
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            self.latest_depth = cv_depth
        except Exception as e:
            self.get_logger().warn(f"Depth conversion error: {e}")

    def _rgb_callback(self, msg: Image):
        """Main processing loop triggered by RGB frames."""
        t_start = time.monotonic()

        # Convert ROS image to OpenCV
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"Image conversion failed: {e}")
            return

        # Run inference
        detections = self._run_inference(cv_image)

        # Enrich with depth if available
        if self.enable_depth and self.latest_depth is not None:
            detections = self.depth_processor.get_depth_for_detections(
                self.latest_depth, detections, self.latest_camera_info
            )

        # Build and publish JSON message
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        payload = {
            "timestamp": timestamp,
            "frame_id": self.frame_id,
            "image_width": cv_image.shape[1],
            "image_height": cv_image.shape[0],
            "detections": detections,
        }

        json_msg = String()
        json_msg.data = json.dumps(payload, default=str)
        self.det_pub.publish(json_msg)

        if self.enable_tracking and self._tracker is not None:
            self._latest_tracks = self._tracker.update(
                cv_image, detections, timestamp
            )
            if self.tracked_pub is not None:
                self.get_logger().info(
                    f"Tracks: {self._latest_tracks[:1]}"
                )
                track_payload = {
                    "timestamp": timestamp,
                    "frame_id": self.frame_id,
                    "image_width": cv_image.shape[1],
                    "image_height": cv_image.shape[0],
                    "tracks": self._latest_tracks,
                }
                tracked_msg = String()
                tracked_msg.data = json.dumps(track_payload, default=str)
                self.tracked_pub.publish(tracked_msg)

        # Publish markers for RViz
        if self.publish_markers:
            markers = self._create_markers(detections, msg.header)
            self.marker_pub.publish(MarkerArray(markers=markers))

        # Publish visual overlay image
        if self.publish_overlay:
            overlay_image = self._draw_overlay(
                cv_image,
                detections,
                tracks=self._latest_tracks if self.enable_tracking else None,
            )
            overlay_msg = self.bridge.cv2_to_imgmsg(overlay_image, encoding="bgr8")
            overlay_msg.header = msg.header
            self.overlay_pub.publish(overlay_msg)

        # Performance logging
        pipeline_latency = (time.monotonic() - t_start) * 1000
        self.inference_times.append(pipeline_latency)
        self.frame_count += 1

        if self.frame_count % 30 == 0:

            elapsed = time.monotonic() - self.start_time
            pipeline_fps = self.frame_count / elapsed
            pipeline_latency = np.mean(self.inference_times[-30:])

            nn_latency = self.last_nn_latency
            nn_fps = 1000.0 / nn_latency if nn_latency > 0 else 0.0

            track_info = (
                f" | Tracks: {len(self._latest_tracks)}"
                if self.enable_tracking
                else ""
            )
            self.get_logger().info(
                f"PIPELINE FPS: {pipeline_fps:.1f} | "
                f"PIPELINE Latency: {pipeline_latency:.1f} ms | "
                f"YOLO Latency: {nn_latency:.1f} ms | "
                f"YOLO FPS: {nn_fps:.1f} | "
                f"Detections: {len(detections)}{track_info}"
            )

    # ═══════════════════════════════════════════════════════════════
    #  INFERENCE
    # ═══════════════════════════════════════════════════════════════

    def _run_inference(self, image: np.ndarray) -> List[dict]:
        """
        Run YOLOv8 inference and return standardized detection dicts.
        """
        import torch

        # --- Measure YOLO inference latency only ---
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.monotonic()

        results = self.model.predict(
            image,
            conf=self.conf_thresh,
            iou=self.nms_iou,
            imgsz=self.input_size,
            verbose=False,
            device=self.device,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        self.last_nn_latency = (time.monotonic() - t0) * 1000  # ms

        detections = []
        if len(results) == 0 or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls.item())
            label = self.class_names.get(cls_id, str(cls_id))
            conf = float(box.conf.item())

            # Filter by target classes if specified
            if self.target_classes[0] and label not in self.target_classes:
                continue

            # Convert xyxy tensor to list
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy.tolist()

            detections.append(
                {
                    "label": label,
                    "confidence": round(conf, 3),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "class_id": cls_id,
                }
            )

        return detections

    # ═══════════════════════════════════════════════════════════════
    #  VISUALIZATION
    # ═══════════════════════════════════════════════════════════════

    def _draw_overlay(
        self,
        image: np.ndarray,
        detections: List[dict],
        tracks: Optional[List[dict]] = None,
    ) -> np.ndarray:
        """Draw bounding boxes and labels onto the image."""
        overlay = image.copy()
        if tracks and self.track_draw_on_overlay:
            for trk in tracks:
                x1, y1, x2, y2 = trk["bbox"]
                label = trk["label"]
                track_id = trk["track_id"]
                color_float = self._get_class_color(label)
                color = (
                    int(color_float[2] * 255),
                    int(color_float[1] * 255),
                    int(color_float[0] * 255),
                )
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                text = f"ID:{track_id} {label}"
                depth = trk.get("depth_m")
                if depth is not None:
                    text += f" {depth:.1f}m"
                speed = trk.get("speed_m_s")
                if speed is not None:
                    text += f" {speed:.1f}m/s"
                (text_width, text_height), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    overlay,
                    (x1, y1 - text_height - 5),
                    (x1 + text_width, y1),
                    color,
                    -1,
                )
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

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = det["label"]
            conf = det["confidence"]
            
            # Get color for class
            color_float = self._get_class_color(label)
            color = (int(color_float[2]*255), int(color_float[1]*255), int(color_float[0]*255)) # BGR for OpenCV
            
            # Draw bounding box
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            
            # Build label text
            text = f"{label} {conf:.2f}"
            # if "depth_m" in det:
            #     text += f" {det['depth_m']:.1f}m"
            depth = det.get("depth_m")
            if depth is not None:
                text += f" {depth:.1f}m"
            else:
                text += " N/A"
            
            # Get text size
            (text_width, text_height), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # Draw text background
            cv2.rectangle(
                overlay,
                (x1, y1 - text_height - 5),
                (x1 + text_width, y1),
                color,
                -1,
            )
            
            # Draw text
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
        self, detections: List[dict], header: Header
    ) -> List[Marker]:
        """Create RViz markers for detected obstacles."""
        markers = []
        now = self.get_clock().now().to_msg()

        for i, det in enumerate(detections):
            marker = Marker()
            marker.header = header
            marker.header.stamp = now
            marker.ns = "yolo_detections"
            marker.id = i
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.lifetime.sec = int(self.marker_lifetime)
            marker.lifetime.nanosec = int((self.marker_lifetime % 1) * 1e9)

            # Position: use 3D position if available, else project forward
            pos_3d = det.get("position_3d")
            if pos_3d:
                marker.pose.position = Point(
                    x=pos_3d["x"], y=pos_3d["y"], z=pos_3d["z"]
                )
            else:
                # Fallback: place at 2m forward (approximate)
                marker.pose.position = Point(x=2.0, y=0.0, z=0.5)

            # Size based on class heuristic (or default)
            # size = self._estimate_object_size(det["label"])
            size = self._estimate_bbox_size_from_depth(det)
            marker.scale = Vector3(x=size[0], y=size[1], z=size[2])

            # Color based on class
            color = self._get_class_color(det["label"])
            marker.color.r = color[0]
            marker.color.g = color[1]
            marker.color.b = color[2]
            marker.color.a = 0.6

            # Text label above the box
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
            text_marker.scale.z = 0.15  # Text size
            text_marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            depth_str = (
                f"{det['depth_m']:.1f}m" if det.get("depth_m") else "?"
            )
            text_marker.text = f"{det['label']} {det['confidence']:.0%} {depth_str}"

            markers.append(marker)
            markers.append(text_marker)

        # Clear previous markers if no detections
        if not detections:
            del_marker = Marker()
            del_marker.header = header
            del_marker.header.stamp = now
            del_marker.ns = "yolo_detections"
            del_marker.id = 0
            del_marker.action = Marker.DELETEALL
            markers.append(del_marker)

        return markers

    def _estimate_object_size(self, label: str) -> tuple:
        """Rough size estimates for common obstacle classes (meters)."""
        sizes = {
        "person": (0.55, 0.35, 1.70),
        "bicycle": (0.60, 1.70, 1.10),
        "car": (1.80, 4.50, 1.50),    
        "motorcycle": (0.80, 2.10, 1.20),      
        "bus": (2.50, 12.00, 3.20),            
        "train": (3.00, 20.00, 4.00),          
        "truck": (2.50, 8.00, 3.00),           
        "traffic light": (0.40, 0.40, 3.50),   
        "fire hydrant": (0.45, 0.45, 0.90),    
        "stop sign": (0.75, 0.05, 0.75),       
        "bench": (1.50, 0.60, 0.90),           
    }
        return sizes.get(label, (0.5, 0.5, 0.5))

    def _estimate_bbox_size_from_depth(self, det: dict) -> tuple:
        depth = det.get("depth_m")
        bbox = det.get("bbox")
        info = self.latest_camera_info

        if depth is None or bbox is None or info is None:
            self.get_logger().warn(
                f"Cannot estimate bbox size: "
                f"depth={depth is None}, "
                f"bbox={bbox is None}, "
                f"camera_info={info is None}"
            )
            # return self._estimate_object_size(det["label"])
            # return self._estimate_bbox_size_from_depth(det)
            return self._estimate_object_size(det.get("label", "unknown"))
            # return None

        x1, y1, x2, y2 = bbox
        bbox_w_px = max(1, x2 - x1)
        bbox_h_px = max(1, y2 - y1)

        K = np.array(info["K"]).reshape(3, 3)
        fx = K[0, 0]
        fy = K[1, 1]

        width_m = bbox_w_px * depth / fx
        height_m = bbox_h_px * depth / fy

        # Depth thickness cannot be inferred from a 2D bbox reliably.
        # Use a small heuristic thickness.
        thickness_m = max(0.15, min(0.8, width_m * 0.4))

        return (width_m, thickness_m, height_m)


    def _get_class_color(self, label: str) -> tuple:
        """Distinct colors for visualization."""
        colors = {
            "person": (0.2, 0.8, 0.2),  # Green
            "chair": (0.9, 0.6, 0.1),  # Orange
            "table": (0.6, 0.4, 0.2),  # Brown
            "door": (0.3, 0.3, 0.9),  # Blue
            "stairs": (0.9, 0.2, 0.2),  # Red
            "car": (0.2, 0.5, 0.9),  # Blue
            "bicycle": (0.8, 0.2, 0.8),  # Purple
            "potted plant": (0.2, 0.9, 0.2), # Light Green
        }
        return colors.get(label, (0.5, 0.5, 0.5))


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down YOLO detector")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()