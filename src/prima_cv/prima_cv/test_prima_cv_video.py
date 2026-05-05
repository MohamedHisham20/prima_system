#!/usr/bin/env python3
"""
Offline test for prima_cv node logic with VIDEO input + DETECTION OVERLAY.
Processes video frame-by-frame with real-time visualization of YOLO detections.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from collections import deque
import sys

import cv2
import numpy as np

# ── Mock ROS2 classes ──────────────────────────────────────────

class MockHeader:
    def __init__(self, frame_id="oak_rgb_camera_optical_frame"):
        self.frame_id = frame_id
        self.stamp = MockStamp()

class MockStamp:
    def __init__(self):
        self.sec = int(time.time())
        self.nanosec = 0

class MockImage:
    def __init__(self, cv_image: np.ndarray, encoding="bgr8"):
        self.height, self.width = cv_image.shape[:2]
        self.encoding = encoding
        self._cv_image = cv_image
        self.header = MockHeader()

class MockCvBridge:
    def imgmsg_to_cv2(self, img_msg, desired_encoding="passthrough"):
        if isinstance(img_msg, MockImage):
            return img_msg._cv_image.copy()
        elif isinstance(img_msg, np.ndarray):
            return img_msg.copy()
        raise ValueError(f"Unsupported image message type: {type(img_msg)}")

    def cv2_to_imgmsg(self, cv_image, encoding="bgr8"):
        return MockImage(cv_image, encoding)


# ── DepthProcessor (same as node) ──────────────────────────────

class DepthProcessor:
    def __init__(self, sample_radius=5, min_valid_depth=0.1, max_valid_depth=15.0):
        self.sample_radius = sample_radius
        self.min_valid_depth = min_valid_depth
        self.max_valid_depth = max_valid_depth

    def get_depth_at_bbox(self, depth_image, bbox, camera_info=None):
        x1, y1, x2, y2 = [int(c) for c in bbox]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        h, w = depth_image.shape[:2]
        r = self.sample_radius
        x_start, x_end = max(0, cx - r), min(w, cx + r + 1)
        y_start, y_end = max(0, cy - r), min(h, cy + r + 1)
        depth_patch = depth_image[y_start:y_end, x_start:x_end]
        if depth_patch.size == 0:
            return None, None
        if depth_image.dtype == np.uint16:
            depth_patch = depth_patch.astype(np.float32) / 1000.0
        valid_mask = (depth_patch >= self.min_valid_depth) & (depth_patch <= self.max_valid_depth)
        valid_depths = depth_patch[valid_mask]
        if valid_depths.size == 0:
            return None, None
        depth_m = float(np.median(valid_depths))
        position_3d = None
        if camera_info is not None:
            position_3d = self._deproject_pixel(cx, cy, depth_m, camera_info)
        return depth_m, position_3d

    def _deproject_pixel(self, u, v, depth, camera_info):
        K = np.array(camera_info["K"]).reshape(3, 3)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth
        return (x, y, z)

    def get_depth_for_detections(self, depth_image, detections, camera_info=None):
        enriched = []
        for det in detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            depth_m, pos_3d = self.get_depth_at_bbox(depth_image, bbox, camera_info)
            det_copy = det.copy()
            det_copy["depth_m"] = depth_m
            if pos_3d is not None:
                det_copy["position_3d"] = {
                    "x": round(pos_3d[0], 3),
                    "y": round(pos_3d[1], 3),
                    "z": round(pos_3d[2], 3),
                }
            enriched.append(det_copy)
        return enriched


# ── Mock YOLO inference ────────────────────────────────────────

class MockYoloDetector:
    def __init__(self, model_path="yolov8n.pt", conf_thresh=0.5, device="cpu"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.device = device
        self.class_names = self.model.names

        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model.predict(dummy, verbose=False, device=device)
        print(f"✅ Model loaded: {model_path} | Classes: {len(self.class_names)}")

    def predict(self, image: np.ndarray) -> List[dict]:
        results = self.model.predict(
            image,
            conf=self.conf_thresh,
            verbose=False,
            device=self.device,
        )
        detections = []
        if len(results) == 0 or results[0].boxes is None:
            return detections
        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls.item())
            label = self.class_names.get(cls_id, str(cls_id))
            conf = float(box.conf.item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy.tolist()
            detections.append({
                "label": label,
                "confidence": round(conf, 3),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "class_id": cls_id,
            })
        return detections


# ── Visualization utilities ──────────────────────────────────

class DetectionVisualizer:
    """Draws YOLO detections with bounding boxes, labels, and depth info."""

    # Distinct colors for common classes (BGR format for OpenCV)
    CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
        "person": (0, 255, 0),      # Green
        "chair": (0, 165, 255),     # Orange
        "table": (0, 100, 200),     # Brown
        "door": (255, 0, 0),        # Blue
        "stairs": (0, 0, 255),      # Red
        "car": (255, 191, 0),       # Deep sky blue
        "bicycle": (255, 0, 255),   # Magenta
        "motorcycle": (255, 0, 255),
        "dog": (0, 255, 255),       # Yellow
        "cat": (0, 255, 255),
        "backpack": (128, 0, 128),  # Purple
        "handbag": (128, 0, 128),
    }

    DEFAULT_COLOR = (200, 200, 200)  # Gray

    def __init__(self, line_thickness=2, font_scale=0.6):
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def get_color(self, label: str) -> Tuple[int, int, int]:
        return self.CLASS_COLORS.get(label.lower(), self.DEFAULT_COLOR)

    def draw_detections(self, frame: np.ndarray, detections: List[dict]) -> np.ndarray:
        """Draw all detections on frame."""
        for det in detections:
            frame = self._draw_single_detection(frame, det)
        return frame

    def _draw_single_detection(self, frame: np.ndarray, det: dict) -> np.ndarray:
        bbox = det["bbox"]
        x1, y1, x2, y2 = [int(c) for c in bbox]
        label = det["label"]
        conf = det["confidence"]
        depth_m = det.get("depth_m")

        color = self.get_color(label)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.line_thickness)

        # Build label text
        depth_str = f"{depth_m:.1f}m" if depth_m is not None else "?m"
        label_text = f"{label} {conf:.0%} | {depth_str}"

        # Calculate text size for background rectangle
        (text_w, text_h), _ = cv2.getTextSize(
            label_text, self.font, self.font_scale, 1
        )

        # Draw label background
        text_y = y1 - 5
        bg_y1 = text_y - text_h - 4
        bg_y2 = text_y + 2
        cv2.rectangle(
            frame,
            (x1, bg_y1),
            (x1 + text_w + 8, bg_y2),
            color,
            -1,  # Filled
        )

        # Draw label text
        cv2.putText(
            frame,
            label_text,
            (x1 + 4, text_y),
            self.font,
            self.font_scale,
            (255, 255, 255),  # White text
            1,
            cv2.LINE_AA,
        )

        # Draw center dot for depth sampling point
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

        return frame

    def draw_hud(self, frame: np.ndarray, metrics: 'FrameMetrics', report: Optional['VideoReport'] = None) -> np.ndarray:
        """Draw heads-up display with performance metrics."""
        h, w = frame.shape[:2]

        # Background panel for HUD
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # HUD text
        lines = [
            f"Frame: {metrics.frame_num} | Detections: {metrics.detections_count}",
            f"Inference: {metrics.inference_ms:.1f}ms | Depth OK: {metrics.depth_enriched_count}/{metrics.detections_count}",
            f"JSON: {metrics.json_size_bytes}B",
        ]

        if report:
            lines.append(f"Avg FPS: {report.avg_fps:.1f} | Avg Inf: {report.avg_inference_ms:.1f}ms")

        y_offset = 35
        for line in lines:
            cv2.putText(
                frame,
                line,
                (20, y_offset),
                self.font,
                0.55,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            y_offset += 25

        return frame


# ── Video test harness ──────────────────────────────────────────

@dataclass
class FrameMetrics:
    frame_num: int
    inference_ms: float
    detections_count: int
    depth_enriched_count: int
    json_size_bytes: int
    timestamp: float = field(default_factory=time.time)

@dataclass
class VideoReport:
    total_frames: int
    processed_frames: int
    dropped_frames: int
    avg_fps: float
    avg_inference_ms: float
    max_inference_ms: float
    min_inference_ms: float
    total_detections: int
    detections_per_frame: float
    depth_success_rate: float
    video_duration_sec: float
    wall_clock_sec: float


class PrimaCvVideoTester:
    def __init__(self):
        self.bridge = MockCvBridge()
        self.depth_proc = DepthProcessor()
        self.detector = None
        self.visualizer = DetectionVisualizer()
        self.camera_info = {
            "K": [910.0, 0.0, 640.0, 0.0, 910.0, 360.0, 0.0, 0.0, 1.0],
            "D": [0.0, 0.0, 0.0, 0.0, 0.0],
            "width": 1280,
            "height": 720,
        }
        self.metrics: List[FrameMetrics] = []
        self.inference_times = deque(maxlen=30)
        self.live_report: Optional[VideoReport] = None

    def load_model(self, model_path="yolov8n.pt"):
        t0 = time.perf_counter()
        self.detector = MockYoloDetector(model_path, device="cpu")
        latency = (time.perf_counter() - t0) * 1000
        print(f"Model loaded in {latency:.1f}ms")
        return True

    def _generate_synthetic_depth(self, frame_shape: Tuple[int, ...]) -> np.ndarray:
        """Generate synthetic aligned depth image matching RGB frame."""
        h, w = frame_shape[:2]
        y, x = np.ogrid[:h, :w]
        cy, cx = h // 2, w // 2
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        max_dist = np.sqrt(cx**2 + cy**2)
        depth_mm = (500 + (dist / max_dist) * 7500).astype(np.uint16)
        return depth_mm

    def _process_frame(self, frame: np.ndarray, frame_num: int) -> Tuple[FrameMetrics, List[dict]]:
        """Run full pipeline on a single frame. Returns metrics + detections for viz."""
        t_start = time.perf_counter()

        # 1. YOLO inference
        t_inf0 = time.perf_counter()
        detections = self.detector.predict(frame)
        inference_ms = (time.perf_counter() - t_inf0) * 1000
        self.inference_times.append(inference_ms)

        # 2. Depth enrichment
        depth_img = self._generate_synthetic_depth(frame.shape)
        enriched = self.depth_proc.get_depth_for_detections(
            depth_img, detections, self.camera_info
        )
        depth_hits = sum(1 for d in enriched if d.get("depth_m") is not None)

        # 3. JSON serialization
        payload = {
            "timestamp": time.time(),
            "frame_id": "oak_rgb_camera_optical_frame",
            "image_width": frame.shape[1],
            "image_height": frame.shape[0],
            "detections": enriched,
        }
        json_str = json.dumps(payload, default=str)
        json_size = len(json_str.encode("utf-8"))

        metrics = FrameMetrics(
            frame_num=frame_num,
            inference_ms=inference_ms,
            detections_count=len(detections),
            depth_enriched_count=depth_hits,
            json_size_bytes=json_size,
        )

        return metrics, enriched

    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        display: bool = True,
        target_fps: Optional[float] = None,
        save_output: Optional[str] = None,
    ) -> VideoReport:
        """
        Process video with detection overlay visualization.

        Args:
            video_path: Path to video file or "0" for webcam
            max_frames: Stop after N frames
            display: Show OpenCV window with detection overlay (default True)
            target_fps: Cap processing speed
            save_output: Optional path to save output video (e.g., "output.mp4")
        """
        cap = cv2.VideoCapture(video_path if video_path != "0" else 0)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if video_path != "0" else float("inf")
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_interval = 1.0 / target_fps if target_fps else 0

        # Video writer setup
        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_output, fourcc, fps, (frame_w, frame_h))
            print(f"💾 Saving output to: {save_output}")

        print(f"\n📹 Video: {video_path}")
        print(f"   Resolution: {frame_w}x{frame_h}")
        print(f"   FPS: {fps:.1f} | Total frames: {total_frames if total_frames != float('inf') else 'N/A (webcam)'}")
        print(f"   Display: {'ON' if display else 'OFF'} | Save: {'ON' if save_output else 'OFF'}")
        print("-" * 50)

        wall_t0 = time.perf_counter()
        processed = 0
        dropped = 0
        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            if max_frames and frame_num > max_frames:
                break

            # Real-time pacing
            if target_fps:
                expected_time = wall_t0 + (processed * frame_interval)
                if time.perf_counter() > expected_time + frame_interval:
                    dropped += 1
                    continue

            # Process frame
            metrics, detections = self._process_frame(frame, frame_num)
            self.metrics.append(metrics)
            processed += 1

            # ── VISUALIZATION ─────────────────────────────────────
            vis_frame = frame.copy()

            # Draw detections with bboxes, labels, depth
            vis_frame = self.visualizer.draw_detections(vis_frame, detections)

            # Update live report for HUD
            if processed % 10 == 0:
                self.live_report = self._compile_report(processed, dropped, frame_num, time.perf_counter() - wall_t0)

            # Draw HUD overlay
            vis_frame = self.visualizer.draw_hud(vis_frame, metrics, self.live_report)

            # Display
            if display:
                cv2.imshow("PRIMA CV - YOLO Detection Test", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\n👋 User quit")
                    break
                elif key == ord(" "):
                    # Pause on spacebar
                    print("\n⏸️  Paused. Press any key to continue...")
                    cv2.waitKey(0)

            # Save to file
            if writer:
                writer.write(vis_frame)

            # Console logging
            if processed % 30 == 0:
                avg_inf = np.mean(self.inference_times)
                elapsed = time.perf_counter() - wall_t0
                recent_fps = processed / elapsed if elapsed > 0 else 0
                print(
                    f"Frame {frame_num:4d} | Inf: {metrics.inference_ms:5.1f}ms | "
                    f"Dets: {metrics.detections_count} | Depth: {metrics.depth_enriched_count}/{metrics.detections_count} | "
                    f"FPS: {recent_fps:.1f}"
                )

            # Pace to target FPS
            if target_fps:
                sleep_time = expected_time - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)

        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()

        wall_clock = time.perf_counter() - wall_t0
        return self._compile_report(processed, dropped, frame_num, wall_clock)

    def _compile_report(self, processed: int, dropped: int, total: int, wall_clock: float) -> VideoReport:
        if not self.metrics:
            return VideoReport(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, wall_clock)

        inferences = [m.inference_ms for m in self.metrics]
        detections = [m.detections_count for m in self.metrics]
        depth_hits = sum(m.depth_enriched_count for m in self.metrics)
        total_dets = sum(detections)
        depth_opportunities = sum(m.detections_count for m in self.metrics)
        depth_rate = (depth_hits / depth_opportunities * 100) if depth_opportunities > 0 else 0

        return VideoReport(
            total_frames=total,
            processed_frames=processed,
            dropped_frames=dropped,
            avg_fps=processed / wall_clock if wall_clock > 0 else 0,
            avg_inference_ms=np.mean(inferences),
            max_inference_ms=np.max(inferences),
            min_inference_ms=np.min(inferences),
            total_detections=total_dets,
            detections_per_frame=np.mean(detections),
            depth_success_rate=depth_rate,
            video_duration_sec=total / 30.0,
            wall_clock_sec=wall_clock,
        )

    def print_report(self, report: VideoReport):
        print("\n" + "=" * 60)
        print("VIDEO PROCESSING REPORT")
        print("=" * 60)
        print(f"Total frames in video:     {report.total_frames}")
        print(f"Frames processed:          {report.processed_frames}")
        print(f"Frames dropped:            {report.dropped_frames}")
        print(f"Wall clock time:           {report.wall_clock_sec:.2f}s")
        print(f"Average throughput:        {report.avg_fps:.1f} FPS")
        print("-" * 60)
        print(f"Inference latency (avg):   {report.avg_inference_ms:.1f}ms")
        print(f"Inference latency (min):   {report.min_inference_ms:.1f}ms")
        print(f"Inference latency (max):   {report.max_inference_ms:.1f}ms")
        print("-" * 60)
        print(f"Total detections:          {report.total_detections}")
        print(f"Detections/frame (avg):    {report.detections_per_frame:.2f}")
        print(f"Depth enrichment success:  {report.depth_success_rate:.1f}%")
        print("=" * 60)

        if report.avg_fps >= 25:
            print("🎉 EXCELLENT: Real-time performance achieved (≥25 FPS)")
        elif report.avg_fps >= 15:
            print("✅ GOOD: Usable for navigation (15-25 FPS)")
        elif report.avg_fps >= 10:
            print("⚠️  MARGINAL: May cause lag in navigation (10-15 FPS)")
        else:
            print("❌ POOR: Not suitable for real-time use (<10 FPS)")

        if report.avg_inference_ms > 50:
            print(f"💡 TIP: Inference is slow ({report.avg_inference_ms:.0f}ms). Consider:")
            print("   • TensorRT export for Jetson: model.export(format='engine')")
            print("   • Smaller model: yolov8n.pt instead of yolov8s.pt")
            print("   • Lower input resolution: input_size=320")


# ── Main ───────────────────────────────────────────────────────

def main():
    try:
        import ultralytics
        print(f"ultralytics version: {ultralytics.__version__}")
    except ImportError:
        print("❌ ERROR: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    try:
        import cv2
        print(f"OpenCV version: {cv2.__version__}")
    except ImportError:
        print("❌ ERROR: opencv-python not installed. Run: pip install opencv-python")
        sys.exit(1)

    import argparse
    parser = argparse.ArgumentParser(description="Test prima_cv logic on video with detection overlay")
    parser.add_argument("video", nargs="?", default="0", help="Video file path or '0' for webcam")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--fps", type=float, default=None, help="Target processing FPS")
    parser.add_argument("--no-display", action="store_true", help="Disable display window")
    parser.add_argument("--save", default=None, help="Save output video to path")
    args = parser.parse_args()

    tester = PrimaCvVideoTester()
    tester.load_model(args.model)

    report = tester.process_video(
        video_path=args.video,
        max_frames=args.max_frames,
        display=not args.no_display,
        target_fps=args.fps,
        save_output=args.save,
    )
    tester.print_report(report)

    sys.exit(0)


if __name__ == "__main__":
    main()


## ----------------- USAGE EXAMPLES ----------------- ##
# # Basic — display with overlay (default)
# python test_prima_cv_video.py "D:\College\Year Four\GP\Technical Phase\Object Tracking\Inputs\oakd_rgb_1.mp4"

# # Save annotated video to file
# python test_prima_cv_video.py "path\to\video.mp4" --save "annotated_output.mp4"

# # No display (headless, just metrics)
# python test_prima_cv_video.py "path\to\video.mp4" --no-display

# # Webcam with overlay
# python test_prima_cv_video.py 0

# # Limit to 100 frames, cap at 15 FPS processing
# python test_prima_cv_video.py "video.mp4" --max-frames 100 --fps 15