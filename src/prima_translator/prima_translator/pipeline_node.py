"""
pipeline_node.py
────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Full end-to-end phosphene pipeline wired to the **real robot**
          sensor stack (no dummy data required).

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  prima_cv / YoloDetectorNode                                    │
    │    /yolo/detections  std_msgs/String (JSON)                     │
    │    bbox: [x1, y1, x2, y2]  in RGB image pixels                 │
    │    depth_m: float  (metres, per detection)                      │
    │                        │                                        │
    │  prima_navigation / BionicProjectionNode                        │
    │    /bionic_frame  std_msgs/Int32  (horizontal pixel coord)      │
    │                        │                                        │
    │                        ▼                                        │
    │  PhosphenePipelineNode  [THIS NODE]                             │
    │    • parses YOLO JSON, converts XYXY→[x,y,w,h]                 │
    │    • depth comes from YOLO depth_m only (no depth camera)       │
    │    • freepath ball position driven by /bionic_frame only        │
    │    → Layer 4  SceneTranslator                                   │
    │    → Layer 5  Painter  (128×128 canvas)                        │
    │    → pulse2percept simulation (ScoreboardModel)                 │
    │                        │                                        │
    │                        ▼                                        │
    │    /phosphene/canvas   sensor_msgs/Image  mono8  (geometric)    │
    │    /phosphene/percept  sensor_msgs/Image  mono8  (p2p sim)      │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

Subscribes:
    /yolo/detections        std_msgs/String   – YOLO JSON (prima_cv)
    /bionic_frame           std_msgs/Int32    – horizontal pixel for freepath ball

Publishes:
    /phosphene/canvas       sensor_msgs/Image  mono8  – geometric 128×128
    /phosphene/percept      sensor_msgs/Image  mono8  – p2p phosphene sim

Parameters:
    painter.padding          (bool,  default True)   – ring around freepath ball
    painter.flashing         (bool,  default False)  – flash the freepath ball
    painter.flash_period     (int,   default 30)     – frames per flash cycle

Notes:
    • Single-threaded executor → no mutex needed for state caches.
    • pulse2percept ScoreboardModel is built once at startup (expensive).
    • No temporal model is used (spatial-only percept, single static frame).
    • Depth is sourced exclusively from YOLO depth_m field.
    • Freepath ball is positioned exclusively by /bionic_frame.
"""

import json

import rclpy
from rclpy.node import Node
import numpy as np

# ── ROS 2 messages ────────────────────────────────────────────────────────────
from sensor_msgs.msg import Image
from std_msgs.msg import String, Int32
from cv_bridge import CvBridge

# ── Layer 4 & 5 architectural components ─────────────────────────────────────
from prima_translator.Translator.translator import SceneTranslator
from prima_translator.Translator.painter import Painter

# ── pulse2percept ─────────────────────────────────────────────────────────────
import pulse2percept as p2p
from pulse2percept.implants import PRIMA
from pulse2percept.stimuli import ImageStimulus
from pulse2percept.models import ScoreboardModel


class PhosphenePipelineNode(Node):
    """
    End-to-end PRIMA phosphene simulation node wired to the real robot stack.

    Processing chain (triggered by every depth frame):
        YOLO JSON + Nav2 path + depth image
            → SceneTranslator  (Layer 4 – select & enrich objects)
            → Painter          (Layer 5 – geometric 128×128 canvas)
            → ImageStimulus    (canvas → electrode amplitudes)
            → PrimaPro implant (PRIMA sub-retinal prosthesis)
            → ScoreboardModel  (spatial blur, no temporal model)
            → phosphene image  (published as ROS Image)
    """

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def __init__(self) -> None:
        super().__init__('phosphene_pipeline_node')

        self.get_logger().info(
            "🚀 Initializing Phosphene Pipeline (p2p ScoreboardModel)…"
        )

        # ── Layer 4 & 5 modules ───────────────────────────────────────────────
        self.translator = SceneTranslator()

        # ── Painter options (toggleable via ROS 2 parameters) ─────────────────
        self.declare_parameter("painter.padding",      True)
        self.declare_parameter("painter.flashing",     False)
        self.declare_parameter("painter.flash_period", 30)

        self.painter = Painter(
            padding      = bool(self.get_parameter("painter.padding").value),
            flashing     = bool(self.get_parameter("painter.flashing").value),
            flash_period = int(self.get_parameter("painter.flash_period").value),
        )
        self.bridge = CvBridge()

        # ── pulse2percept setup ───────────────────────────────────────────────
        self.get_logger().info("🧠 Building pulse2percept ScoreboardModel…")
        self.implant = PRIMA(x=0, y=0, z=300)
        self.model   = ScoreboardModel(
            rho=50,
            xrange=(-3.5, 3.5),
            yrange=(-3.5, 3.5),
            xystep=0.25,
        )
        self.model.build()
        self.get_logger().info(
            f"✅ ScoreboardModel built  "
            f"(p2p v{p2p.__version__}, implant: PRIMA 378-electrode, z=300µm, "
            f"xrange=(-3.5,3.5), yrange=(-3.5,3.5), rho=50µm)"
        )

        # ── Asynchronous state caches ─────────────────────────────────────────
        #   Safe without locks — rclpy.spin() is single-threaded.
        self.latest_detections: list = []       # list[dict] with [x,y,w,h] bbox
        self.latest_image_wh:   tuple = (640, 400)  # YOLO source image size
                                                    # (updated from JSON payload)
        self.latest_bionic_x: int = -1          # Horizontal pixel from /bionic_frame

        # ── Subscribers ───────────────────────────────────────────────────────

        # YOLO detections from prima_cv (std_msgs/String JSON)
        self.create_subscription(
            String,
            '/yolo/detections',
            self._detections_callback,
            10,
        )

        # Bionic frame projection (horizontal pixel coordinate) — drives freepath ball
        self.create_subscription(
            Int32,
            '/bionic_frame',
            self._bionic_frame_callback,
            10,
        )

        # ── Publishers ────────────────────────────────────────────────────────
        self.canvas_pub = self.create_publisher(
            Image, '/phosphene/canvas', 10
        )
        self.phosphene_pub = self.create_publisher(
            Image, '/phosphene/percept', 10
        )

        self.get_logger().info(
            "✅ Pipeline ready.\n"
            "   Subscribing : /yolo/detections | /bionic_frame\n"
            "   Publishing  : /phosphene/canvas | /phosphene/percept"
        )

    # ── Subscriber callbacks ───────────────────────────────────────────────────

    def _bionic_frame_callback(self, msg: Int32) -> None:
        """Cache the latest horizontal projection coordinate."""
        self.latest_bionic_x = msg.data

    def _detections_callback(self, msg: String) -> None:
        """
        Parse the YOLO JSON payload from prima_cv and cache as internal dicts.

        YOLO JSON format (published by prima_cv/yolo_detector_node.py):
            {
              "image_width":  int,          ← width of the source RGB image
              "image_height": int,          ← height of the source RGB image
              "detections": [
                {
                  "label":      str,        ← class name (e.g. "person")
                  "confidence": float,      ← 0.0–1.0
                  "bbox":       [x1,y1,x2,y2],  ← pixel coords, XYXY format
                  ...
                }
              ]
            }

        Conversion: XYXY [x1, y1, x2, y2] → [x, y, w, h] (top-left + size)
        which is what SceneTranslator.translate() and Mapper expect.
        """
        try:
            payload = json.loads(msg.data)
        except (json.JSONDecodeError, ValueError) as exc:
            self.get_logger().warn(
                f"Invalid YOLO JSON on /yolo/detections: {exc}",
                throttle_duration_sec=5.0,
            )
            return

        # Cache the YOLO source image dimensions so the Mapper can correctly
        # scale bboxes from (e.g.) 640×400 → 128×128 canvas space.
        img_w = int(payload.get("image_width",  640))
        img_h = int(payload.get("image_height", 400))
        self.latest_image_wh = (img_w, img_h)

        formatted = []
        for raw in payload.get("detections", []):
            label = str(raw.get("label", "")).strip()
            if not label:
                continue

            bbox = raw.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue

            # Extract depth_m if available from YOLO JSON
            depth_m = raw.get("depth_m")
            if depth_m is not None:
                depth_m = float(depth_m)

            formatted.append({
                "class":      label,
                "confidence": float(raw.get("confidence", 0.0)),
                # Convert XYXY → [x, y, w, h] (top-left + size)
                "bbox":       [int(x1), int(y1), int(w), int(h)],
                "depth_m":    depth_m,
            })

        self.latest_detections = formatted

        # Trigger pipeline execution directly from YOLO detections
        self._execute_pipeline()

    def _execute_pipeline(self) -> None:
        """
        Execute the Phosphene Pipeline using the latest cached data.
        Triggered on every YOLO detection message.
        """
        try:
            image_size = self.latest_image_wh

            # Re-read painter params every frame so `ros2 param set` takes effect.
            self.painter.flashing     = bool(self.get_parameter('painter.flashing').value)
            self.painter.flash_period = max(2, int(self.get_parameter('painter.flash_period').value))
            self.painter.padding      = bool(self.get_parameter('painter.padding').value)

            # Layer 4: SceneTranslator
            # centerline=[] because freepath ball is driven by /bionic_frame, not Nav2.
            translation_result = self.translator.translate(
                detections  = self.latest_detections,
                centerline  = [],
                image_size  = image_size,
            )

            # Layer 5: Painter → grayscale canvas (128×128) uint8
            # Build freepath ball from bionic_frame only.
            # If no valid bionic_frame yet, no ball is drawn.
            freepath_ball = None
            if self.latest_bionic_x >= 0:
                freepath_ball = {
                    "center": [self.latest_bionic_x, 120],
                    "radius": 8,
                }

            canvas = self.painter.paint(
                selected_objects = translation_result['selected_objects'],
                freepath_ball    = freepath_ball,
            )

            # Guard: canvas must be a valid non-empty uint8 array
            if canvas is None or canvas.size == 0:
                self.get_logger().warn(
                    "Painter returned empty canvas — skipping publish.",
                    throttle_duration_sec=2.0,
                )
                return

            # Publish raw geometric canvas (no timestamp header)
            self._publish_mono8(canvas, self.canvas_pub)

            # pulse2percept simulation (spatial-only, no temporal model)
            phosphene = self._run_p2p(canvas)

            if phosphene is None or phosphene.size == 0:
                self.get_logger().warn(
                    "p2p returned empty percept — skipping publish.",
                    throttle_duration_sec=2.0,
                )
                return

            # Publish simulated phosphene percept
            self._publish_mono8(phosphene, self.phosphene_pub)

        except Exception as exc:
            self.get_logger().error(f"Pipeline error: {exc}", throttle_duration_sec=2.0)



    # ── pulse2percept simulation ───────────────────────────────────────────────

    def _run_p2p(self, canvas: np.ndarray) -> np.ndarray:
        """
        Run a spatial-only pulse2percept simulation.

        Pipeline:
            canvas (128×128 uint8 grayscale)
                → ImageStimulus   (pixel intensities → electrode amplitudes)
                → PrimaPro.stim   (assign stimulus to PRIMA implant)
                → ScoreboardModel.predict_percept()
                      [spatial only – no temporal model – single static frame]
                → phosphene frame (H×W uint8, normalised to [0, 255])
        """
        stim = ImageStimulus(canvas, as_gray=True)
        self.implant.stim = stim

        percept = self.model.predict_percept(self.implant)

        frame = percept.data[..., 0]          # shape: (H, W), dtype: float
        frame = np.clip(frame, 0.0, None)
        max_val = frame.max()
        if max_val > 0:
            frame = (frame / max_val * 255.0).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)

        return frame

    # ── Publish helpers ────────────────────────────────────────────────────────

    def _publish_mono8(
        self,
        image: np.ndarray,
        publisher,
    ) -> None:
        """Publish a 2-D uint8 numpy array as a mono8 ROS Image."""
        out_msg = self.bridge.cv2_to_imgmsg(image, encoding='mono8')
        publisher.publish(out_msg)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None) -> None:
    rclpy.init(args=args)
    node = PhosphenePipelineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()