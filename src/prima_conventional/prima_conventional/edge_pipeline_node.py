"""
edge_pipeline_node.py
────────────────────────────────────────────────────────────────────────────
Package : prima_conventional
Purpose : Conventional (edge-detection) phosphene pipeline.

    Subscribes to the raw RGB camera stream, applies a Field-of-View
    center-crop, runs Canny edge detection, and feeds the result into
    pulse2percept (ImageStimulus + ScoreboardModel) — the same p2p setup
    used by prima_translator/pipeline_node.py.

    No YOLO detector, no SceneTranslator, no model weights required.

    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │   /oak/rgb/image_raw  (sensor_msgs/Image, rgb8)                  │
    │         │                                                        │
    │         │ 1. FoV center-crop  (30° by default)                  │
    │         │ 2. Grayscale → Canny(170,255) → dilate(3×3, ×3)       │
    │         │ 3. Resize → 128×128  uint8 canvas                     │
    │         │                                                        │
    │         ├──────────────────────────────────────────────────────► │
    │         │              /phosphene/canvas  (mono8, 128×128)       │
    │         │                                                        │
    │         │ 4. ImageStimulus(canvas, as_gray=True)                 │
    │         │    implant.stim = stim                                 │
    │         │    ScoreboardModel.predict_percept(implant)            │
    │         │                                                        │
    │         ▼                                                        │
    │   /phosphene/percept  (mono8 — p2p ScoreboardModel output)       │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘

Subscribes:
    /<rgb_topic>          sensor_msgs/Image  — raw RGB camera frame

Publishes:
    /phosphene/canvas     sensor_msgs/Image mono8 — Canny edge canvas
    /phosphene/percept    sensor_msgs/Image mono8 — p2p phosphene output

Parameters:
    rgb_topic             (str,   default '/oak/rgb/image_raw')
    fov_degrees           (float, default 30.0)   — FoV half-angle crop
    canny_thresh1         (int,   default 170)    — Canny lower threshold
    canny_thresh2         (int,   default 255)    — Canny upper threshold
    dilation_iterations   (int,   default 3)      — edge dilation strength
    camera.fx             (float, default 696.0)  — OAK-D focal length x
    camera.fy             (float, default 649.5)  — OAK-D focal length y
    camera.cx             (float, default 640.0)  — OAK-D principal pt x
    camera.cy             (float, default 360.0)  — OAK-D principal pt y
    camera.horizontal_fov (float, default 85.2)   — sensor H-FoV limit
    camera.vertical_fov   (float, default 58.0)   — sensor V-FoV limit

Notes:
    • Single-threaded executor → no mutex needed.
    • ScoreboardModel is built once at startup (~expensive).
    • Camera intrinsics default to OAK-D Pro @ 1280×720; they are
      auto-scaled to the actual incoming image resolution.
    • FoV crop follows the same algorithm as fast_api _fov_based_crop().
"""

import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node

# ── ROS 2 messages ────────────────────────────────────────────────────────────
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# ── pulse2percept ─────────────────────────────────────────────────────────────
import pulse2percept as p2p
from pulse2percept.implants import PRIMA
from pulse2percept.stimuli import ImageStimulus
from pulse2percept.models import ScoreboardModel


class EdgePipelineNode(Node):
    """
    Conventional phosphene pipeline driven by RGB edge detection.

    Processing chain (triggered by every camera frame):
        RGB frame
            → FoV center-crop
            → Canny edge detection + dilation
            → 128×128 canvas
            → ImageStimulus  (canvas → electrode amplitudes)
            → PrimaPro implant  (PRIMA sub-retinal prosthesis)
            → ScoreboardModel   (spatial blur, no temporal model)
            → phosphene image   (published as mono8 ROS Image)
    """

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def __init__(self) -> None:
        super().__init__("edge_pipeline_node")

        self.get_logger().info(
            "🚀 Initializing Edge Pipeline (Canny → p2p ScoreboardModel)…"
        )

        # ── ROS 2 parameters ──────────────────────────────────────────────────
        self.declare_parameter("rgb_topic",           "/oak/rgb/image_raw")
        self.declare_parameter("fov_degrees",         30.0)
        self.declare_parameter("canny_thresh1",       170)
        self.declare_parameter("canny_thresh2",       255)
        self.declare_parameter("dilation_iterations", 3)

        # Camera intrinsics (OAK-D Pro defaults at 1280×720).
        # Scaled automatically to the actual incoming image resolution.
        self.declare_parameter("camera.fx",             696.0)
        self.declare_parameter("camera.fy",             649.5)
        self.declare_parameter("camera.cx",             640.0)
        self.declare_parameter("camera.cy",             360.0)
        self.declare_parameter("camera.horizontal_fov", 85.2)
        self.declare_parameter("camera.vertical_fov",   58.0)

        self._bridge = CvBridge()

        # ── pulse2percept setup ───────────────────────────────────────────────
        # Identical to pipeline_node.py: PRIMA implant + ScoreboardModel.
        self.get_logger().info("🧠 Building pulse2percept ScoreboardModel…")
        self.implant = PRIMA(x=0, y=0, z=300)
        self.model = ScoreboardModel(
            rho=50,
            xrange=(-3.5, 3.5),
            yrange=(-3.5, 3.5),
            xystep=0.25,
        )
        self.model.build()
        self.get_logger().info(
            f"✅ ScoreboardModel built  "
            f"(p2p v{p2p.__version__}, PRIMA 378-electrode, z=300µm, rho=50µm)"
        )

        # ── Subscriber ────────────────────────────────────────────────────────
        rgb_topic = str(self.get_parameter("rgb_topic").value)
        self.create_subscription(
            Image,
            rgb_topic,
            self._rgb_callback,
            10,
        )

        # ── Publishers ────────────────────────────────────────────────────────
        self.canvas_pub  = self.create_publisher(Image, "/phosphene/canvas",  10)
        self.percept_pub = self.create_publisher(Image, "/phosphene/percept", 10)

        self.get_logger().info(
            "✅ Edge Pipeline ready.\n"
            f"   Subscribing : {rgb_topic}\n"
            "   Publishing  : /phosphene/canvas | /phosphene/percept"
        )

    # ── Subscriber callback ───────────────────────────────────────────────────

    def _rgb_callback(self, msg: Image) -> None:
        """Triggered on every incoming RGB camera frame."""
        try:
            # Convert ROS Image (rgb8) → numpy (H, W, 3) uint8
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as exc:
            self.get_logger().error(
                f"Image decode error: {exc}", throttle_duration_sec=2.0
            )
            return

        try:
            self._process(rgb)
        except Exception as exc:
            self.get_logger().error(
                f"Pipeline error: {exc}", throttle_duration_sec=2.0
            )

    # ── Main processing chain ─────────────────────────────────────────────────

    def _process(self, rgb: np.ndarray) -> None:
        """
        Full edge→phosphene chain for one RGB frame.

        Steps:
            1. FoV center-crop
            2. Grayscale → Canny → dilate → canvas
            3. Resize to 128×128
            4. Publish canvas (/phosphene/canvas)
            5. pulse2percept → phosphene
            6. Publish percept (/phosphene/percept)
        """
        t1  = int(self.get_parameter("canny_thresh1").value)
        t2  = int(self.get_parameter("canny_thresh2").value)
        dil = max(0, int(self.get_parameter("dilation_iterations").value))

        # ── 1. FoV center-crop ───────────────────────────────────────────────
        cropped = self._fov_crop(rgb)

        # ── 2. Canny edge detection + optional dilation ──────────────────────
        gray  = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, t1, t2)
        if dil > 0:
            kernel = np.ones((3, 3), np.uint8)
            edges  = cv2.dilate(edges, kernel, iterations=dil)

        # ── 3. Resize to 128×128 ─────────────────────────────────────────────
        canvas = cv2.resize(edges, (128, 128), interpolation=cv2.INTER_NEAREST)

        if canvas is None or canvas.size == 0:
            self.get_logger().warn(
                "Empty canvas after resize — skipping frame.",
                throttle_duration_sec=2.0,
            )
            return

        # ── 4. Publish Canny canvas ──────────────────────────────────────────
        self._publish_mono8(canvas, self.canvas_pub)

        # ── 5. pulse2percept simulation ──────────────────────────────────────
        percept = self._run_p2p(canvas)
        if percept is None or percept.size == 0:
            self.get_logger().warn(
                "Empty percept from p2p — skipping frame.",
                throttle_duration_sec=2.0,
            )
            return

        # ── 6. Publish phosphene percept ─────────────────────────────────────
        self._publish_mono8(percept, self.percept_pub)

    # ── FoV crop ──────────────────────────────────────────────────────────────

    def _fov_crop(self, rgb: np.ndarray) -> np.ndarray:
        """
        Center-crop the image to the configured FoV angle.

        Algorithm (matches fast_api NavigationDetectorService._fov_based_crop):
            1. Pre-crop to square (removes letterbox bars)
            2. Calculate FoV pixel boundaries using camera intrinsics
            3. Return FoV region (no resize — encoder receives variable size,
               which is later resized to 128×128 in _process)

        Falls back to a 128×128 center crop if the geometry is degenerate.
        """
        h, w = rgb.shape[:2]

        fov_deg = float(self.get_parameter("fov_degrees").value)
        fx_ref  = float(self.get_parameter("camera.fx").value)
        fy_ref  = float(self.get_parameter("camera.fy").value)
        cx_ref  = float(self.get_parameter("camera.cx").value)
        cy_ref  = float(self.get_parameter("camera.cy").value)
        h_fov   = float(self.get_parameter("camera.horizontal_fov").value)
        v_fov   = float(self.get_parameter("camera.vertical_fov").value)

        # Scale reference intrinsics (1280×720) to actual image resolution
        fx = fx_ref * (w / 1280.0)
        fy = fy_ref * (h / 720.0)
        cx = cx_ref * (w / 1280.0)
        cy = cy_ref * (h / 720.0)

        # Clamp FoV to sensor limits
        fov_deg = min(fov_deg, h_fov, v_fov)

        # Step 1: Pre-crop to square
        sq   = min(h, w)
        x1sq = (w - sq) // 2
        y1sq = (h - sq) // 2
        square = rgb[y1sq : y1sq + sq, x1sq : x1sq + sq]

        # Step 2: FoV boundaries in square coordinate system
        new_cx = cx - x1sq
        new_cy = cy - y1sq
        half_rad = math.radians(fov_deg / 2.0)
        tan_h    = math.tan(half_rad)
        px_h = tan_h * fx   # half-width  in pixels
        px_v = tan_h * fy   # half-height in pixels

        fx1 = max(0,  int(new_cx - px_h))
        fx2 = min(sq, int(new_cx + px_h))
        fy1 = max(0,  int(new_cy - px_v))
        fy2 = min(sq, int(new_cy + px_v))

        # Fallback: degenerate crop → centre 128×128
        if fx1 >= fx2 or fy1 >= fy2:
            self.get_logger().warn(
                f"Degenerate FoV crop ({fx1}:{fx2}, {fy1}:{fy2}) — "
                "using centre 128×128 fallback.",
                throttle_duration_sec=5.0,
            )
            cx_sq, cy_sq = sq // 2, sq // 2
            return square[
                max(0, cy_sq - 64) : cy_sq + 64,
                max(0, cx_sq - 64) : cx_sq + 64,
            ]

        # Step 3: Crop (no resize)
        fov_crop = square[fy1:fy2, fx1:fx2]

        if fov_crop.size == 0:
            self.get_logger().warn(
                "FoV crop returned empty array — using centre 128×128 fallback.",
                throttle_duration_sec=5.0,
            )
            cx_sq, cy_sq = sq // 2, sq // 2
            return square[
                max(0, cy_sq - 64) : cy_sq + 64,
                max(0, cx_sq - 64) : cx_sq + 64,
            ]

        return fov_crop

    # ── pulse2percept simulation ───────────────────────────────────────────────

    def _run_p2p(self, canvas: np.ndarray) -> np.ndarray:
        """
        Run spatial-only pulse2percept simulation.

        Identical to pipeline_node.py._run_p2p():
            canvas (128×128 uint8 grayscale)
                → ImageStimulus   (pixel intensities → electrode amplitudes)
                → PrimaPro.stim   (assign stimulus to PRIMA implant)
                → ScoreboardModel.predict_percept()
                → phosphene frame (H×W uint8, normalised to [0, 255])
        """
        stim = ImageStimulus(canvas, as_gray=True)
        self.implant.stim = stim

        percept = self.model.predict_percept(self.implant)

        frame    = percept.data[..., 0]        # (H, W) float
        frame    = np.clip(frame, 0.0, None)
        max_val  = frame.max()
        if max_val > 0:
            frame = (frame / max_val * 255.0).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)

        return frame

    # ── Publish helpers ────────────────────────────────────────────────────────

    def _publish_mono8(self, image: np.ndarray, publisher) -> None:
        """Publish a 2-D uint8 numpy array as a mono8 ROS Image (no header)."""
        msg = self._bridge.cv2_to_imgmsg(image, encoding="mono8")
        publisher.publish(msg)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None) -> None:
    rclpy.init(args=args)
    node = EdgePipelineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
