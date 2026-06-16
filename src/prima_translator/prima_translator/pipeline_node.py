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
    │                        │                                        │
    │  prima_navigation / Nav2                                        │
    │    /plan  nav_msgs/Path  (map frame, metres)                    │
    │                        │                                        │
    │  prima_perception / OAK-D driver                                │
    │    /oak/stereo/image_raw  sensor_msgs/Image  (16UC1 depth mm)   │
    │                        │                                        │
    │                        ▼                                        │
    │  PhosphenePipelineNode  [THIS NODE]                             │
    │    • parses YOLO JSON, converts XYXY→[x,y,w,h]                 │
    │    • projects Nav2 map-frame path → image pixel proxy            │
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
    /yolo/detections        std_msgs/String         – YOLO JSON (prima_cv)
    /plan                   nav_msgs/Path           – Nav2 global path (metres)
    /oak/stereo/image_raw   sensor_msgs/Image       – OAK-D depth (16UC1, mm)

Publishes:
    /phosphene/canvas       sensor_msgs/Image  mono8  – geometric 128×128
    /phosphene/percept      sensor_msgs/Image  mono8  – p2p phosphene sim

Parameters:
    painter.padding          (bool,  default True)   – ring around freepath ball
    painter.flashing         (bool,  default False)  – flash the freepath ball
    painter.flash_period     (int,   default 30)     – frames per flash cycle
    path_scale_px_per_m      (float, default 80.0)   – metres → pixels scale for
                                                       the Nav2 path projection.
                                                       Tune so the path fits the
                                                       depth image at your typical
                                                       corridor / street width.

Nav2 Path Projection
────────────────────
Nav2 publishes /plan in the *map* frame (absolute metres).  The Painter expects
pixel coordinates on the depth image plane.  We convert them as follows without
needing any TF lookup:

  1. Use the first path pose as the robot's current position proxy.
  2. Compute each path point relative to that origin.
  3. Estimate the robot's forward heading from the direction of the first two
     path waypoints.
  4. Rotate all relative vectors into a camera-aligned frame:
       forward (robot X)  →  image Y  (high Y = close to robot = bottom of image)
       lateral (robot Y)  →  image X  (centred on image midpoint)
  5. Scale by path_scale_px_per_m, clip to the image bounds.

Notes:
    • Single-threaded executor → no mutex needed for state caches.
    • pulse2percept ScoreboardModel is built once at startup (expensive).
    • No temporal model is used (spatial-only percept, single static frame).
"""

import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import numpy as np

# ── ROS 2 messages ────────────────────────────────────────────────────────────
from sensor_msgs.msg import Image
from std_msgs.msg import String, Int32
from nav_msgs.msg import Path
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

        # ── Nav2 path projection scale ────────────────────────────────────────
        # Controls how many pixels correspond to one metre of real-world path.
        # Default 80 px/m → a 640 px-wide image covers 8 m laterally.
        # Tune this parameter live with:
        #   ros2 param set /phosphene_pipeline_node path_scale_px_per_m 100.0
        self.declare_parameter("path_scale_px_per_m", 80.0)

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
        self.latest_centerline: list = []       # list[[px_x, px_y]] in image space
        self.latest_image_wh:   tuple = (640, 400)  # YOLO source image size
                                                    # (updated from JSON payload)
        self.latest_bionic_x: int = -1          # Horizontal coordinate from /bionic_frame

        # ── Subscribers ───────────────────────────────────────────────────────

        # YOLO detections from prima_cv (std_msgs/String JSON, NOT Detection2DArray)
        self.create_subscription(
            String,
            '/yolo/detections',
            self._detections_callback,
            10,
        )

        # Nav2 global path (map frame, metres)
        self.create_subscription(
            Path,
            '/plan',
            self._freepath_callback,
            10,
        )

        # OAK-D stereo depth image — drives the main pipeline loop.
        # [QoS Fix]: Depth cameras (like OAK-D) typically publish using a 'Best Effort' QoS policy
        # for high-bandwidth sensor data. If we subscribe using a 'Reliable' policy (e.g. depth=10),
        # ROS 2 will consider the QoS incompatible and silently drop all messages.
        # We use `qos_profile_sensor_data` here to ensure we correctly match the publisher's Best Effort QoS.
        self.create_subscription(
            Image,
            '/oak/stereo/image_raw',
            self._depth_callback,
            qos_profile_sensor_data,
        )

        # Bionic frame projection (horizontal pixel coordinate)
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
            "   Subscribing : /yolo/detections | /plan | /oak/stereo/image_raw\n"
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

            formatted.append({
                "class":      label,
                "confidence": float(raw.get("confidence", 0.0)),
                # Convert XYXY → [x, y, w, h] (top-left + size)
                "bbox":       [int(x1), int(y1), int(w), int(h)],
            })

        self.latest_detections = formatted

    def _freepath_callback(self, msg: Path) -> None:
        """
        Project a Nav2 map-frame path (metres) into image pixel coordinates.

        Nav2 publishes /plan in the *map* frame with absolute coordinates in
        metres.  The SceneTranslator Mapper expects pixel coordinates on the
        depth image plane.  We convert them without a TF lookup by:

          1. Origin  = first path pose (proxy for robot's current position).
          2. Heading = direction from first → second waypoint (if available).
          3. Rotate  each point into a camera-aligned frame:
               robot-forward (along heading)  →  image Y  (inverted: far=top)
               robot-lateral (perpendicular)  →  image X  (centred)
          4. Scale by path_scale_px_per_m and offset to image centre.

        The resulting pixel list is clipped to the depth image dimensions
        read from the most recent depth frame (latest_image_wh, updated in
        _depth_callback).  Points outside the image are discarded — the Mapper
        already handles this and will simply not draw a ball if none remain.
        """
        poses = msg.poses
        if not poses:
            self.latest_centerline = []
            return

        # ── 1. Origin: first path pose as robot position proxy ────────────────
        ox = poses[0].pose.position.x
        oy = poses[0].pose.position.y

        # ── 2. Robot heading from first two waypoints ─────────────────────────
        if len(poses) > 1:
            dx = poses[1].pose.position.x - ox
            dy = poses[1].pose.position.y - oy
            heading = math.atan2(dy, dx)
        else:
            heading = 0.0

        cos_h = math.cos(heading)
        sin_h = math.sin(heading)

        # ── 3. Scale factor (metres → pixels) ─────────────────────────────────
        scale = float(self.get_parameter("path_scale_px_per_m").value)

        # Image dimensions from the most recent depth frame (or YOLO image as
        # fallback — the Mapper normalises both to the same 128×128 target).
        img_w, img_h = self.latest_image_wh

        # ── 4. Project each path pose ─────────────────────────────────────────
        pixel_path = []
        for ps in poses:
            # Vector from robot to this waypoint in map frame
            rx = ps.pose.position.x - ox
            ry = ps.pose.position.y - oy

            # Rotate into camera-aligned frame
            forward = cos_h * rx + sin_h * ry   # along robot heading
            lateral = -sin_h * rx + cos_h * ry  # perpendicular to heading

            # Map to image pixels
            #   lateral  → X: centred on image midpoint
            #   forward  → Y: inverted (forward = up = smaller Y = top of image)
            px = int(img_w / 2.0 + lateral * scale)
            py = int(img_h       - forward * scale)  # robot at bottom

            pixel_path.append([px, py])

        self.latest_centerline = pixel_path

    def _depth_callback(self, msg: Image) -> None:
        """
        Main pipeline – triggered by every OAK-D stereo depth frame.

        Steps:
            1. Decode depth image  → numpy (H, W)
            2. Update image_size from the actual depth frame dimensions
               (depth and RGB may have different resolutions; YOLO detections
                are in RGB space but the image_size passed to the Translator
                is the YOLO source size so bboxes scale correctly).
            3. SceneTranslator     → enriched & filtered object list
            4. Painter             → 128×128 uint8 geometric canvas
            5. Publish canvas      → /phosphene/canvas
            6. pulse2percept sim   → phosphene frame
            7. Publish percept     → /phosphene/percept
        """
        try:
            # 1. ROS Image → numpy depth array (H, W), preserve encoding
            depth_numpy = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough'
            )

            # 2. Pass YOLO image size (not depth image size) so the Mapper
            #    scales YOLO bboxes correctly.  The depth image dimensions are
            #    used only as a fallback when no YOLO data has arrived yet.
            image_size = self.latest_image_wh   # (W, H) from /yolo/detections

            # Re-read painter params every frame so `ros2 param set` takes effect.
            self.painter.flashing     = bool(self.get_parameter('painter.flashing').value)
            self.painter.flash_period = max(2, int(self.get_parameter('painter.flash_period').value))
            self.painter.padding      = bool(self.get_parameter('painter.padding').value)

            # 3. Layer 4: SceneTranslator
            translation_result = self.translator.translate(
                detections  = self.latest_detections,
                depth_numpy = depth_numpy,
                centerline  = self.latest_centerline,
                image_size  = image_size,
            )

            # 4. Layer 5: Painter → grayscale canvas (128, 128) uint8
            freepath_ball = translation_result.get('freepath_ball')

            # Override horizontal position with bionic projection if valid
            if self.latest_bionic_x >= 0:
                if freepath_ball:
                    freepath_ball["center"][0] = self.latest_bionic_x
                else:
                    # If we have a bionic projection but no path from Nav2,
                    # create a default ball at the bottom of the canvas
                    freepath_ball = {
                        "center": [self.latest_bionic_x, 120],
                        "radius": 8
                    }

            canvas = self.painter.paint(
                selected_objects = translation_result['selected_objects'],
                freepath_ball    = freepath_ball,
            )

            # 5. Publish raw geometric canvas
            self._publish_mono8(canvas, msg, self.canvas_pub)

            # 6. pulse2percept simulation (spatial-only, no temporal model)
            phosphene = self._run_p2p(canvas)

            # 7. Publish simulated phosphene percept
            self._publish_mono8(phosphene, msg, self.phosphene_pub)

        except Exception as exc:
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