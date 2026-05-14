"""
pipeline_node.py
────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Full end-to-end phosphene pipeline:

    ┌─────────────────────────────────────────────────────────────────┐
    │ /ai/detections  (Detection2DArray)  ──┐                         │
    │ /plan           (Path)              ──┼─► Layer 4 SceneTranslator│
    │ /oak/stereo/image_raw (Image depth) ──┘        │                │
    │                                                ▼                │
    │                                      Layer 5 Painter            │
    │                                      (128×128 canvas)           │
    │                                                │                │
    │                                                ▼                │
    │                                  pulse2percept simulation:      │
    │                                    ImageStimulus                │
    │                                    → PrimaPro implant           │
    │                                    → ScoreboardModel (spatial)  │
    │                                                │                │
    │                             ┌──────────────────┴──────────┐     │
    │                             ▼                             ▼     │
    │                  /phosphene/canvas             /phosphene/percept│
    │                  (raw geometric)          (simulated phosphenes) │
    └─────────────────────────────────────────────────────────────────┘

Subscribes:
    /ai/detections          vision_msgs/Detection2DArray   – YOLO objects
    /plan                   nav_msgs/Path                  – Nav2 free-path
    /oak/stereo/image_raw   sensor_msgs/Image              – OAK-D depth

Publishes:
    /phosphene/canvas       sensor_msgs/Image  mono8  – geometric canvas
    /phosphene/percept      sensor_msgs/Image  mono8  – p2p phosphene sim

Notes:
    • Single-threaded executor → no mutex needed for state caches.
    • pulse2percept ScoreboardModel is built once at startup (expensive).
    • No temporal model is used (spatial-only percept, single static frame).
"""

import rclpy
from rclpy.node import Node
import numpy as np

# ── ROS 2 messages ────────────────────────────────────────────────────────────
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray
from nav_msgs.msg import Path
from cv_bridge import CvBridge

# ── Layer 4 & 5 architectural components ─────────────────────────────────────
# These live in prima_translator/Translator/ (package-qualified imports)
from prima_translator.Translator.translator import SceneTranslator
from prima_translator.Translator.painter import Painter

# ── pulse2percept ─────────────────────────────────────────────────────────────
import pulse2percept as p2p
from pulse2percept.implants import PRIMA
from pulse2percept.stimuli import ImageStimulus
from pulse2percept.models import ScoreboardModel


class PhosphenePipelineNode(Node):
    """
    End-to-end PRIMA phosphene simulation node.

    Processing chain (triggered by every depth frame):
        depth + detections + path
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
        #   padding      – draw black ring around freepath ball (true/false)
        #   flashing     – make freepath ball flash on/off each cycle (true/false)
        #   flash_period – frames per full on/off cycle when flashing is on
        self.declare_parameter("painter.padding",      True)
        self.declare_parameter("painter.flashing",     False)
        self.declare_parameter("painter.flash_period", 30)

        self.painter = Painter(
            padding      = bool(self.get_parameter("painter.padding").value),
            flashing     = bool(self.get_parameter("painter.flashing").value),
            flash_period = int(self.get_parameter("painter.flash_period").value),
        )                    # canvas_size defaults to (128, 128)
        self.bridge     = CvBridge()

        # ── pulse2percept setup ───────────────────────────────────────────────
        #   • PRIMA        – 378-electrode sub-retinal photovoltaic array (Palanker 2020).
        #                    z=300 µm retinal depth (matches fast_api P2PDifferentiableSimulatorScoreboard).
        #   • ScoreboardModel – simplest spatial model: each electrode → Gaussian
        #     blob of radius `rho` µm.  No temporal model → single static frame.
        #   • rho=50 µm — same value used in fast_api's TorchScoreboardModel.
        #   • xrange/yrange=(-3.5, 3.5) degrees — matches fast_api simulator visual field.
        #   • xystep controls output grid resolution (degrees/pixel).
        self.get_logger().info("🧠 Building pulse2percept ScoreboardModel…")
        self.implant = PRIMA(x=0, y=0, z=300)   # z=300 µm — matches fast_api
        self.model   = ScoreboardModel(
            rho=50,               # phosphene radius in µm — matches fast_api
            xrange=(-3.5, 3.5),   # visual field extent (degrees) — matches fast_api
            yrange=(-3.5, 3.5),   # visual field extent (degrees) — matches fast_api
            xystep=0.25,          # output grid resolution (degrees/pixel) → ~29×29 output
        )
        self.model.build()
        self.get_logger().info(
            f"✅ ScoreboardModel built  "
            f"(p2p v{p2p.__version__}, implant: PRIMA 378-electrode, z=300µm, "
            f"xrange=(-3.5,3.5), yrange=(-3.5,3.5), rho=50µm)"
        )

        # ── Asynchronous state caches ─────────────────────────────────────────
        #   Updated by AI callbacks; consumed on every depth frame.
        #   Safe without locks because rclpy.spin() is single-threaded.
        self.latest_detections: list = []
        self.latest_centerline: list = []

        # ── Subscribers ───────────────────────────────────────────────────────
        # Detection2DArray from YOLO (standard vision_msgs format)
        self.create_subscription(
            Detection2DArray,
            '/ai/detections',
            self._detections_callback,
            10,
        )
        # Nav2 global path re-used as free-path / centerline guidance
        self.create_subscription(
            Path,
            '/plan',
            self._freepath_callback,
            10,
        )
        # OAK-D stereo depth image (drives the main pipeline loop)
        self.create_subscription(
            Image,
            '/oak/stereo/image_raw',
            self._depth_callback,
            10,
        )

        # ── Publishers ────────────────────────────────────────────────────────
        # Raw geometric 128×128 canvas (useful for debugging)
        self.canvas_pub = self.create_publisher(
            Image, '/phosphene/canvas', 10
        )
        # Simulated phosphene image from pulse2percept
        self.phosphene_pub = self.create_publisher(
            Image, '/phosphene/percept', 10
        )

        self.get_logger().info(
            "✅ Pipeline ready.\n"
            "   Subscribing : /ai/detections | /plan | /oak/stereo/image_raw\n"
            "   Publishing  : /phosphene/canvas | /phosphene/percept"
        )

    # ── Subscriber callbacks ───────────────────────────────────────────────────

    def _detections_callback(self, msg: Detection2DArray) -> None:
        """Convert Detection2DArray → list[dict] expected by SceneTranslator."""
        formatted = []
        for det in msg.detections:
            # Guard: skip detections with no classification results
            if not det.results:
                continue

            hyp        = det.results[0].hypothesis
            class_id   = hyp.class_id
            confidence = float(hyp.score)

            # Detection2DArray uses center + size; convert to [x1, y1, w, h]
            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            w  = det.bbox.size_x
            h  = det.bbox.size_y
            x  = int(cx - w / 2.0)
            y  = int(cy - h / 2.0)

            formatted.append({
                "class":      class_id,
                "confidence": confidence,
                "bbox":       [x, y, int(w), int(h)],
            })

        self.latest_detections = formatted

    def _freepath_callback(self, msg: Path) -> None:
        """Convert Nav2 Path → list[[x, y]] expected by SceneTranslator."""
        self.latest_centerline = [
            [int(ps.pose.position.x), int(ps.pose.position.y)]
            for ps in msg.poses
        ]

    def _depth_callback(self, msg: Image) -> None:
        """
        Main pipeline – triggered by every OAK-D stereo depth frame.

        Steps:
            1. Decode depth image  → numpy (H, W)
            2. SceneTranslator     → enriched & filtered object list
            3. Painter             → 128×128 uint8 geometric canvas
            4. Publish canvas      → /phosphene/canvas
            5. pulse2percept sim   → phosphene frame
            6. Publish percept     → /phosphene/percept
        """
        try:
            # 1. ROS Image → numpy depth array (H, W), preserve encoding
            depth_numpy = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough'
            )
            image_size = (msg.width, msg.height)   # (W, H) — as translator expects

            # 2. Layer 4: SceneTranslator
            translation_result = self.translator.translate(
                detections  = self.latest_detections,
                depth_numpy = depth_numpy,
                centerline  = self.latest_centerline,
                image_size  = image_size,
            )

            # 3. Layer 5: Painter → grayscale canvas, shape (128, 128), dtype uint8
            # Re-read painter params every frame so `ros2 param set` takes effect live.
            self.painter.flashing     = bool(self.get_parameter('painter.flashing').value)
            self.painter.flash_period = max(2, int(self.get_parameter('painter.flash_period').value))
            self.painter.padding      = bool(self.get_parameter('painter.padding').value)
            canvas = self.painter.paint(
                selected_objects = translation_result['selected_objects'],
                freepath_ball    = translation_result.get('freepath_ball'),
            )

            # 4. Publish raw geometric canvas
            self._publish_mono8(canvas, msg, self.canvas_pub)

            # 5. pulse2percept simulation (spatial-only, no temporal model)
            phosphene = self._run_p2p(canvas)

            # 6. Publish simulated phosphene percept
            self._publish_mono8(phosphene, msg, self.phosphene_pub)

        except Exception as exc:
            # Throttle to avoid log flooding on persistent errors
            self.get_logger().error(
                f"Pipeline error: {exc}",
                throttle_duration_sec=2.0,
            )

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

        Parameters
        ----------
        canvas : np.ndarray
            Geometric 128×128 grayscale image from Painter.

        Returns
        -------
        np.ndarray
            Simulated phosphene image as uint8.
        """
        # ImageStimulus accepts a numpy array (H×W uint8).
        # as_gray=True ensures single-channel handling.
        # The stimulus automatically downsamples the image to match
        # the number of electrodes (PRIMA has 378 electrodes).
        stim = ImageStimulus(canvas, as_gray=True)

        # Assign stimulus to the PRIMA implant
        self.implant.stim = stim

        # predict_percept uses ScoreboardModel (spatial, no temporal).
        # Returns a Percept object; .data shape is (n_ypix, n_xpix, n_time).
        percept = self.model.predict_percept(self.implant)

        # Extract the single static frame (time axis has length 1 here)
        frame = percept.data[..., 0]          # shape: (H, W), dtype: float

        # Normalise to [0, 255] uint8 for publishing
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
        ref_msg: Image,
        publisher,
    ) -> None:
        """Publish a 2-D uint8 numpy array as a mono8 ROS Image."""
        out_msg = self.bridge.cv2_to_imgmsg(image, encoding='mono8')
        out_msg.header = ref_msg.header   # keep timestamps synchronised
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