"""
percept_streamer_node.py
────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Subscribe to the phosphene percept and re-publish it as a
          ROS-Web-compatible compressed JPEG stream.

    Data-flow diagram
    ─────────────────
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │   /phosphene/percept  (sensor_msgs/Image, mono8)                 │
    │           │                                                      │
    │           │  1. imgmsg_to_cv2()   → numpy uint8 (H×W)           │
    │           │  2. optional upscale  → cv2.resize()                 │
    │           │  3. mono → BGR        → cv2.cvtColor()               │
    │           │  4. JPEG encode       → cv2.imencode()               │
    │           │                                                      │
    │           ▼                                                      │
    │   /phosphene/web_stream/compressed                               │
    │           (sensor_msgs/CompressedImage, jpeg)                    │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘

    Any compatible viewer can consume the compressed topic:
    • rviz2       → "CompressedImage" display plugin
    • web_video_server → http://host:8080/stream?topic=/phosphene/web_stream
    • rqt_image_view   → select the /compressed sub-topic

Subscribes:
    /phosphene/percept              sensor_msgs/Image (mono8)
        – simulated phosphene image from PhosphenePipelineNode.

Publishes:
    /phosphene/web_stream/compressed  sensor_msgs/CompressedImage (jpeg)
        – JPEG-encoded frame ready for web / rviz streaming.

Parameters (all under the "stream" namespace):
    stream.jpeg_quality  (int,   default=85)   JPEG quality 1-100
    stream.scale_factor  (float, default=1.0)  Upscale before encoding
                                               (e.g. 4.0 → 512×512 from 128×128)

Notes:
    • Single-threaded executor → no mutex needed for state caches.
    • Header timestamps are forwarded from the incoming message so that
      downstream tools (rviz2, rosbag) retain synchronised timestamps.
    • Errors inside the callback are throttled to prevent log flooding.
"""

import cv2           # OpenCV – image conversion & JPEG encoding
import numpy as np   # numpy – array manipulation

import rclpy
from rclpy.node import Node

# ── ROS 2 message types ───────────────────────────────────────────────────────
from sensor_msgs.msg import Image, CompressedImage

# ── cv_bridge – convert between ROS Images and numpy arrays ──────────────────
#    (same bridge used by pipeline_node.py)
from cv_bridge import CvBridge


class PerceptStreamerNode(Node):
    """
    Bridges the phosphene percept image to a web-friendly compressed stream.

    Architectural role
    ──────────────────
    This node sits *after* PhosphenePipelineNode in the processing chain:

        PhosphenePipelineNode  →  /phosphene/percept (mono8 raw)
                                        │
                                        ▼
                              PerceptStreamerNode
                                        │
                                        ▼
                          /phosphene/web_stream/compressed (jpeg)

    It does NOT modify the phosphene content – it only changes the transport
    format so that browsers and web_video_server can consume it directly.
    """

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def __init__(self) -> None:
        super().__init__('percept_streamer_node')

        self.get_logger().info(
            "🚀 Initializing Percept Streamer (mono8 → CompressedImage/jpeg)…"
        )

        # ── CvBridge ──────────────────────────────────────────────────────────
        # Shared bridge instance (identical pattern to pipeline_node.py).
        # Converts sensor_msgs/Image ↔ numpy ndarray without copying.
        self._bridge = CvBridge()

        # ── ROS 2 parameters ──────────────────────────────────────────────────
        # Parameters are declared here so they can be overridden at launch time
        # via a YAML file or the --ros-args -p flag, e.g.:
        #   ros2 run prima_translator percept_streamer_node \
        #       --ros-args -p stream.jpeg_quality:=70 -p stream.scale_factor:=4.0
        #
        # stream.jpeg_quality  – Higher = better image quality, larger payload.
        #                        Range: 1 (worst) … 100 (best).  85 is a good
        #                        balance for a 128×128 or 512×512 frame.
        self.declare_parameter('stream.jpeg_quality', 85)

        # stream.scale_factor  – The raw percept from pulse2percept is ~29×29
        #                        pixels (driven by xystep=0.25 in the model).
        #                        A scale_factor of 4.0 upscales to ~116×116,
        #                        which is more comfortable for viewing.
        #                        Set to 1.0 to pass through unchanged.
        self.declare_parameter('stream.scale_factor', 1.0)

        # Read the declared parameters once at startup.
        # (These are re-read on every frame so live updates take effect.)
        self._jpeg_quality: int   = int(self.get_parameter('stream.jpeg_quality').value)
        self._scale_factor: float = float(self.get_parameter('stream.scale_factor').value)

        self.get_logger().info(
            f"   stream.jpeg_quality = {self._jpeg_quality}\n"
            f"   stream.scale_factor = {self._scale_factor}"
        )

        # ── Subscriber ────────────────────────────────────────────────────────
        # Subscribe to the phosphene percept published by PhosphenePipelineNode.
        # QoS depth=10 matches the publisher (pipeline_node.py line 163-164).
        self._percept_sub = self.create_subscription(
            Image,
            '/phosphene/percept',
            self._on_percept,         # callback defined below
            10,
        )

        # ── Publishers ────────────────────────────────────────────────────────
        #
        # 1) Raw BGR8 Image on /phosphene/web_stream  (QoS: RELIABLE depth=10)
        #    web_video_server subscribes here via image_transport with its default
        #    RELIABLE QoS.  Giving it a raw Image means it does the MJPEG encoding
        #    itself — no image_transport transport negotiation needed.
        #    Browser URL:  http://localhost:8080/stream?topic=/phosphene/web_stream
        self._raw_stream_pub = self.create_publisher(
            Image,
            '/phosphene/web_stream',
            10,   # RELIABLE — matches web_video_server's default QoS
        )

        # 2) JPEG CompressedImage on /phosphene/web_stream/compressed
        #    For rviz2 CompressedImage plugin and rqt_image_view.
        #    Also RELIABLE to stay compatible with any downstream subscriber.
        self._web_stream_pub = self.create_publisher(
            CompressedImage,
            '/phosphene/web_stream/compressed',
            10,   # RELIABLE
        )

        self.get_logger().info(
            "✅ Percept Streamer ready.\n"
            "   Subscribing : /phosphene/percept\n"
            "   Publishing  : /phosphene/web_stream          (raw BGR8 → web_video_server)\n"
            "   Publishing  : /phosphene/web_stream/compressed (JPEG → rviz2/rqt)"
        )

    # ── Subscriber callbacks ───────────────────────────────────────────────────

    def _on_percept(self, msg: Image) -> None:
        """
        Main callback – triggered by every phosphene percept frame.

        Steps:
            1. ROS Image (mono8)  →  numpy uint8 (H×W)
            2. Optional upscale   →  cv2.resize()
            3. mono8 → BGR        →  cv2.cvtColor()   (JPEG needs 3 channels)
            4. JPEG encode        →  cv2.imencode()
            5. Wrap & publish     →  sensor_msgs/CompressedImage

        All errors are caught and logged with a 2-second throttle so that a
        transient bad frame does not flood the terminal.
        """
        try:
            # ── 1. Decode ROS Image → numpy ───────────────────────────────────
            # passthrough preserves the original encoding (mono8 = uint8, 1ch).
            frame: np.ndarray = self._bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough'
            )
            # frame.shape: (H, W) – single-channel greyscale uint8

            # ── Re-read live parameters (allows runtime tuning) ───────────────
            # This is cheap (just a dict lookup) so we do it every frame.
            jpeg_quality = int(self.get_parameter('stream.jpeg_quality').value)
            scale_factor = float(self.get_parameter('stream.scale_factor').value)

            # ── 2. Optional upscale ───────────────────────────────────────────
            # pulse2percept output resolution depends on xystep; at xystep=0.25
            # the default field of ±3.5° gives a ~29×29 grid.  Upscaling makes
            # it viewable in a browser without CSS zoom artefacts.
            if scale_factor != 1.0 and scale_factor > 0.0:
                new_h = max(1, int(round(frame.shape[0] * scale_factor)))
                new_w = max(1, int(round(frame.shape[1] * scale_factor)))
                # INTER_NEAREST preserves the sharp phosphene blob boundaries;
                # use INTER_LINEAR if you prefer smoother upscaling.
                frame = cv2.resize(
                    frame, (new_w, new_h), interpolation=cv2.INTER_NEAREST
                )

            # ── 3. mono8 → BGR ───────────────────────────────────────────────
            # cv2.imencode('.jpg', ...) requires either a single-channel 2-D
            # array OR a 3-channel BGR array.  A single-channel 2-D uint8
            # array works directly for JPEG, but converting to BGR ensures
            # compatibility with any downstream OpenCV operations.
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            # ── 3b. Publish raw BGR frame for web_video_server ────────────────
            # web_video_server subscribes to /phosphene/web_stream as a raw
            # sensor_msgs/Image and MJPEG-encodes it internally.  This is the
            # most reliable path — no image_transport transport negotiation.
            raw_msg = self._bridge.cv2_to_imgmsg(bgr_frame, encoding='bgr8')
            raw_msg.header = msg.header   # forward original timestamp
            self._raw_stream_pub.publish(raw_msg)

            # ── 4. JPEG encode ────────────────────────────────────────────────
            # imencode returns (retval: bool, buf: numpy 1-D uint8).
            # The quality param maps to the JPEG standard (1=worst, 100=best).
            encode_ok, jpeg_buf = cv2.imencode(
                '.jpg',
                bgr_frame,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            )

            if not encode_ok:
                # Non-fatal – log and skip this frame
                self.get_logger().warn(
                    'cv2.imencode failed – skipping frame.',
                    throttle_duration_sec=2.0,
                )
                return

            # ── 5. Build & publish CompressedImage ───────────────────────────
            # sensor_msgs/CompressedImage fields:
            #   header  – keep timestamps from the source message so tools
            #             that correlate topics by stamp work correctly
            #   format  – MIME-like string; "jpeg" is what web_video_server
            #             and rviz2 expect
            #   data    – raw JPEG bytes as a list[uint8]
            out_msg = CompressedImage()
            out_msg.header  = msg.header          # forward original timestamp
            out_msg.format  = 'jpeg'
            out_msg.data    = jpeg_buf.tobytes()  # bytes → list[uint8]

            self._web_stream_pub.publish(out_msg)

        except Exception as exc:
            # Throttle identical error logs to avoid terminal flooding when a
            # persistent issue occurs (e.g. unexpected encoding from upstream).
            self.get_logger().error(
                f'PerceptStreamerNode error: {exc}',
                throttle_duration_sec=2.0,
            )


# ── Entry point ───────────────────────────────────────────────────────────────
# Identical boilerplate to translator_node.py and pipeline_node.py:
#   rclpy.init()  →  Node()  →  spin()  →  destroy_node()  →  shutdown()
# The try/except KeyboardInterrupt block ensures Ctrl-C exits cleanly.

def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptStreamerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
