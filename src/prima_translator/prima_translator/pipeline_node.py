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
    │  prima_navigation / BionicProjectionNode  [PRIMARY source]      │
    │    /bionic_frame  std_msgs/Int32  (horizontal pixel coord)      │
    │                        │                                        │
    │  prima_deeplab / DeeplabNode  [FALLBACK source]                 │
    │    /deeplab/freepath_centerline  std_msgs/String (JSON)         │
    │    Active only when user runs: ros2 launch prima_bringup        │
    │      fallback.launch.py  (kills SLAM/nvblox, starts deeplab)    │
    │                        │                                        │
    │                        ▼                                        │
    │  PhosphenePipelineNode  [THIS NODE]                             │
    │    • parses YOLO JSON, converts XYXY→[x,y,w,h]                 │
    │    • depth comes from YOLO depth_m only (no depth camera)       │
    │    • freepath ball — priority order:                            │
    │        1. DeepLab centerline  (when deeplab node is running)    │
    │        2. /bionic_frame pixel (default / primary mode)          │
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
    /yolo/detections              std_msgs/String  – YOLO JSON (prima_cv)
    /bionic_frame                 std_msgs/Int32   – horizontal pixel for freepath ball
                                                     (primary / SLAM mode)
    /deeplab/freepath_centerline  std_msgs/String  – DeepLab centerline JSON
                                                     (fallback mode, optional).
                                                     Always subscribed; when silent
                                                     the cache stays empty → node
                                                     falls back to /bionic_frame.
    /deepsort/tracked_objects     std_msgs/String  – DeepSORT track JSON (optional).
                                                     Subscribe is always created; if
                                                     YOLO's enable_tracking=False nothing
                                                     publishes here and the cache stays
                                                     empty → velocity term → 0.0.

Publishes:
    /phosphene/canvas       sensor_msgs/Image  mono8  – geometric 128×128
    /phosphene/percept      sensor_msgs/Image  mono8  – p2p phosphene sim

Parameters:
    painter.padding          (bool,  default True)   – ring around freepath ball
    painter.flashing         (bool,  default False)  – flash the freepath ball
    painter.flash_period     (int,   default 30)     – frames per flash cycle
    tracks_topic             (str,   default '/deepsort/tracked_objects')
                                                     – override if your tracker
                                                       publishes on a different topic.

Notes:
    • Single-threaded executor → no mutex needed for state caches.
    • pulse2percept ScoreboardModel is built once at startup (expensive).
    • No temporal model is used (spatial-only percept, single static frame).
    • Depth is sourced exclusively from YOLO depth_m field.
    • Freepath source priority: DeepLab centerline > /bionic_frame.
      DeepLab is the fallback (secondary) mode; bionic_frame is primary.
    • Velocity (speed_m_s) is merged from DeepSORT tracks when available.
      When tracking is disabled the velocity score term is 0.0 (no effect).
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
from prima_translator.optimized_p2p import TorchScoreboardModel, image_to_prima_percept
import torch
# from pulse2percept.stimuli import ImageStimulus
# from pulse2percept.models import ScoreboardModel

# ── Prima structured logger ───────────────────────────────────────────────────
from prima_translator.prima_logger import get_logger, timed, PerformanceTracker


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

        # ── Structured logger (prima_logger) ──────────────────────────────────
        self._log = get_logger("pipeline_node")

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
        # self.model   = ScoreboardModel(
        #     rho=50,
        #     xrange=(-3.5, 3.5),
        #     yrange=(-3.5, 3.5),
        #     xystep=0.25,
        # )
        # self.model.build()
        self.optimized_model = TorchScoreboardModel(xrange=(-3.5, 3.5), yrange=(-3.5, 3.5), rho=50,  xystep=0.25,)
        self.optimized_model.build()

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
        self.latest_tracks:   list = []         # DeepSORT track dicts (may be empty
                                                # when enable_tracking=False in YOLO)
        # DeepLab fallback caches — populated only when prima_deeplab node is alive.
        # When empty, pipeline falls back to /bionic_frame (primary mode).
        self.latest_deeplab_centerline: list  = []          # [[x, y], ...]
        self.latest_deeplab_image_wh:   tuple = (640, 400)  # source image size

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

        # DeepSORT tracks — always subscribed; silent when YOLO tracking is off.
        # Topic is configurable via ROS 2 parameter in case the tracker publishes
        # on a different name.
        self.declare_parameter("tracks_topic", "/deepsort/tracked_objects")
        tracks_topic = str(self.get_parameter("tracks_topic").value)
        self.create_subscription(
            String,
            tracks_topic,
            self._tracks_callback,
            10,
        )

        # DeepLab freepath centerline — always subscribed; silent in primary/SLAM mode.
        # When prima_deeplab node is alive (fallback mode), this provides a centerline
        # that overrides /bionic_frame as the freepath ball source.
        self.create_subscription(
            String,
            "/deeplab/freepath_centerline",
            self._deeplab_centerline_callback,
            10,
        )

        # ── Publishers ────────────────────────────────────────────────────────
        self.canvas_pub = self.create_publisher(
            Image, '/phosphene/canvas', 10
        )
        self.phosphene_pub = self.create_publisher(
            Image, '/phosphene/percept', 10
        )
        # Pipeline log topic — tail in a separate terminal:
        #   ros2 topic echo /prima/pipeline_log
        self.pipeline_log_pub = self.create_publisher(
            String, '/prima/pipeline_log', 10
        )

        self.get_logger().info(
            "✅ Pipeline ready.\n"
            f"   Subscribing : /yolo/detections | /bionic_frame | {tracks_topic}\n"
            "                 /deeplab/freepath_centerline (fallback, optional)\n"
            "   Publishing  : /phosphene/canvas | /phosphene/percept\n"
            "   Freepath    : DeepLab centerline (fallback) > /bionic_frame (primary)\n"
            "   Log topic   : /prima/pipeline_log  (ros2 topic echo /prima/pipeline_log)"
        )

    # ── Subscriber callbacks ───────────────────────────────────────────────────

    def _bionic_frame_callback(self, msg: Int32) -> None:
        """Cache the latest horizontal projection coordinate (primary mode)."""
        self.latest_bionic_x = msg.data

    def _deeplab_centerline_callback(self, msg: String) -> None:
        """
        Cache the latest DeepLab freepath centerline (fallback mode).

        Published by prima_deeplab/DeeplabNode when the user has run:
            ros2 launch prima_bringup fallback.launch.py

        JSON format:
            {
              "centerline":   [[x, y], ...],   ← pixel coords in source image
              "image_width":  int,
              "image_height": int
            }

        When this topic is silent (primary/SLAM mode) the cache stays empty
        and _execute_pipeline falls back to /bionic_frame automatically.
        """
        try:
            payload = json.loads(msg.data)
        except (json.JSONDecodeError, ValueError) as exc:
            self.get_logger().warn(
                f"Invalid JSON on /deeplab/freepath_centerline: {exc}",
                throttle_duration_sec=5.0,
            )
            return

        centerline = payload.get("centerline", [])
        # Validate: must be a list of [x, y] pairs
        if not isinstance(centerline, list):
            centerline = []

        self.latest_deeplab_centerline = centerline
        self.latest_deeplab_image_wh = (
            int(payload.get("image_width",  self.latest_image_wh[0])),
            int(payload.get("image_height", self.latest_image_wh[1])),
        )

    def _tracks_callback(self, msg: String) -> None:
        """
        Cache the latest DeepSORT track list.

        Track JSON format (published by prima_cv when enable_tracking=True):
            {
              "tracks": [
                {
                  "track_id":    int,
                  "label":       str,
                  "confidence":  float,
                  "bbox":        [x1, y1, x2, y2],   ← XYXY pixel coords
                  "speed_m_s":   float | absent,     ← 3-D speed (needs depth)
                  "velocity_2d": {"vx_px": float, "vy_px": float},
                  ...
                }
              ]
            }

        When YOLO's enable_tracking parameter is False, nothing publishes on
        this topic and latest_tracks stays [] — the velocity score term
        is 0.0 in that case (transparent fall-through).
        """
        try:
            payload = json.loads(msg.data)
        except (json.JSONDecodeError, ValueError) as exc:
            self.get_logger().warn(
                f"Invalid DeepSORT JSON: {exc}",
                throttle_duration_sec=5.0,
            )
            return
        self.latest_tracks = payload.get("tracks", [])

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
        tracker = PerformanceTracker(self._log)
        try:
            image_size = self.latest_image_wh

            # Re-read painter params every frame so `ros2 param set` takes effect.
            with tracker.stage("Params.reload"):
                self.painter.flashing     = bool(self.get_parameter('painter.flashing').value)
                self.painter.flash_period = max(2, int(self.get_parameter('painter.flash_period').value))
                self.painter.padding      = bool(self.get_parameter('painter.padding').value)

            # ── Freepath source selection ─────────────────────────────────────
            # Priority:
            #   1. DeepLab centerline  — active when prima_deeplab node is running
            #                            (fallback mode after SLAM/nvblox are killed)
            #   2. /bionic_frame pixel — always available in primary/SLAM mode
            #
            # DeepLab passes a full centerline into SceneTranslator which uses
            # Mapper.build_freepath_ball() to derive position + radius.
            # bionic_frame uses a fixed-radius ball at y=120 (bottom of canvas).
            with tracker.stage("Freepath.source_select"):
                use_deeplab = bool(self.latest_deeplab_centerline)

            # Layer 4: SceneTranslator
            # Merge velocity from DeepSORT tracks (no-op when tracking is off).
            with tracker.stage("Layer4.merge_velocity"):
                detections_with_vel = self._merge_velocity(
                    list(self.latest_detections),
                    self.latest_tracks,
                )

            with tracker.stage("Layer4.SceneTranslator.translate"):
                # Pass deeplab centerline when available; empty list otherwise.
                # SceneTranslator.translate() already handles centerline=[] gracefully.
                active_centerline = (
                    self.latest_deeplab_centerline if use_deeplab else []
                )
                active_image_size = (
                    self.latest_deeplab_image_wh if use_deeplab else image_size
                )
                translation_result = self.translator.translate(
                    detections  = detections_with_vel,
                    centerline  = active_centerline,
                    image_size  = active_image_size,
                )

            # Layer 5: Painter → grayscale canvas (128×128) uint8
            # Build freepath ball:
            #   DeepLab mode  → ball built by SceneTranslator (via Mapper)
            #   Primary mode  → ball built from /bionic_frame pixel
            freepath_ball = None
            if use_deeplab:
                # SceneTranslator already built the ball from the centerline
                freepath_ball = translation_result.get("freepath_ball")
                self.get_logger().debug(
                    "[Freepath] source=DeepLab  "
                    f"centerline_pts={len(self.latest_deeplab_centerline)}",
                    throttle_duration_sec=2.0,
                )
            elif self.latest_bionic_x >= 0:
                freepath_ball = {
                    "center": [self.latest_bionic_x, 120],
                    "radius": 8,
                }
                self.get_logger().debug(
                    f"[Freepath] source=bionic_frame  x={self.latest_bionic_x}",
                    throttle_duration_sec=2.0,
                )

            with tracker.stage("Layer5.Painter.paint"):
                canvas = self.painter.paint(
                    selected_objects = translation_result['selected_objects'],
                    freepath_ball    = freepath_ball,
                )

            # Guard: canvas must be a valid non-empty uint8 array
            if canvas is None or canvas.size == 0:
                self._log.warning(
                    "Painter returned empty canvas — skipping publish."
                )
                return

            # Publish raw geometric canvas (no timestamp header)
            with tracker.stage("Publish.canvas"):
                self._publish_mono8(canvas, self.canvas_pub)

            # pulse2percept simulation (spatial-only, no temporal model)
            with tracker.stage("Layer6.p2p.simulate"):
                phosphene = self._run_p2p(canvas)

            if phosphene is None or phosphene.size == 0:
                self._log.warning(
                    "p2p returned empty percept — skipping publish."
                )
                return

            # Publish simulated phosphene percept
            with tracker.stage("Publish.percept"):
                self._publish_mono8(phosphene, self.phosphene_pub)

        except Exception as exc:
            self._log.error("Pipeline error: %s", exc, exc_info=True)
        finally:
            summary = tracker.report_str()
            tracker.report()  # log to file
            # Publish to /prima/pipeline_log so it's visible in a separate terminal
            log_msg = String()
            log_msg.data = summary
            self.pipeline_log_pub.publish(log_msg)


    # ── Velocity merge helpers ────────────────────────────────────────────────

    @staticmethod
    def _bbox_iou(xywh: list, xyxy: list) -> float:
        """
        IOU between a detection [x, y, w, h] and a track [x1, y1, x2, y2] box.
        Both are in the same image pixel space.
        """
        x1a, y1a = xywh[0], xywh[1]
        x2a, y2a = xywh[0] + xywh[2], xywh[1] + xywh[3]
        x1b, y1b, x2b, y2b = xyxy[0], xyxy[1], xyxy[2], xyxy[3]
        ix1 = max(x1a, x1b); iy1 = max(y1a, y1b)
        ix2 = min(x2a, x2b); iy2 = min(y2a, y2b)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = xywh[2] * xywh[3]
        area_b = max(0, x2b - x1b) * max(0, y2b - y1b)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _merge_velocity(self, detections: list, tracks: list) -> list:
        """
        Match each detection to the closest DeepSORT track (by IOU ≥ 0.2)
        and copy ``speed_m_s`` and ``velocity_2d`` into the detection dict.

        When ``tracks`` is empty (tracker disabled or not yet received) the
        detections are returned unchanged — speed_m_s will be absent and
        the SceneSelector will score velocity as 0.0.
        """
        if not tracks:
            return detections

        for det in detections:
            best_iou = 0.2          # minimum threshold to accept a match
            best_trk = None
            for trk in tracks:
                trk_bbox = trk.get("bbox")
                if not trk_bbox or len(trk_bbox) != 4:
                    continue
                iou = self._bbox_iou(det["bbox"], trk_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_trk = trk

            if best_trk is not None:
                speed = best_trk.get("speed_m_s")       # float | None
                vel2d = best_trk.get("velocity_2d")     # dict  | None
                if speed is not None:
                    det["speed_m_s"]   = float(speed)
                if vel2d is not None:
                    det["velocity_2d"] = vel2d

        return detections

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
        # stim = ImageStimulus(canvas, as_gray=True)
        # self.implant.stim = stim

        # percept = self.model.predict_percept(self.implant)

        img_tensor = torch.tensor(canvas, dtype=torch.float32)
        stim =image_to_prima_percept(img_tensor,self.implant)
        percept = self.optimized_model._predict_spatial(self.implant.earray, stim)
        percept_np= percept.detach().cpu().numpy()
        frame=percept_np.reshape(29,29)

        #frame = percept_np.data[..., 0]          # shape: (H, W), dtype: float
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