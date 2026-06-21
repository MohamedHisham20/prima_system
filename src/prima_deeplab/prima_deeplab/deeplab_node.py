"""
deeplab_node.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_deeplab
Purpose : Hot-swap fallback freepath detection node.

          Subscribes to the OAK-D RGB camera, runs a DeepLabV3-ResNet50
          binary segmentation model (free path vs background) and publishes
          the detected walkable-path centerline as a JSON String message.

          This node is designed to run ALONGSIDE a live prima_bringup
          system.launch.py session after SLAM and nvblox have been killed.
          The pipeline_node (prima_translator) automatically picks up the
          centerline and uses it as the freepath ball source, replacing
          /bionic_frame while this node is alive.

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  OAK-D Camera (already running from system.launch.py)           │
    │    /oak/rgb/image_raw  sensor_msgs/Image (bgr8)                 │
    │                        │                                        │
    │                        ▼                                        │
    │  DeeplabNode  [THIS NODE]                                       │
    │    • cv_bridge decode  bgr8 → numpy                             │
    │    • PIL convert  bgr → rgb                                     │
    │    • Resize 256×256 → DeepLabV3-ResNet50 inference              │
    │    • argmax → binary mask (free=1, background=0)               │
    │    • Linear-fit centerline extraction                           │
    │    • Publish JSON:                                              │
    │        {"centerline": [[x,y],...],                              │
    │         "image_width": W, "image_height": H}                   │
    │                        │                                        │
    │                        ▼                                        │
    │    /deeplab/freepath_centerline   std_msgs/String               │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

Subscribes:
    /<rgb_topic>  (default: /oak/rgb/image_raw)  sensor_msgs/Image

Publishes:
    /deeplab/freepath_centerline  std_msgs/String  – JSON payload

Parameters:
    model_path       (str, REQUIRED) – Absolute path to .pth weights file.
    rgb_topic        (str, default '/oak/rgb/image_raw')
    input_size       (int, default 256)  – Resize HxW before inference.
    publish_rate_hz  (float, default 10.0) – Max inference rate throttle.

Notes:
    • Model logic is ported verbatim from:
        Dawn-Pilot--AfterDawn/Back-End/fast_api/object_path_detection/
          preprocessing/freepath_detector.py  (FreepathDetector class)
    • No file I/O — inference runs entirely from numpy arrays.
    • On model load failure the node stays alive and publishes empty
      centerlines so pipeline_node falls back to /bionic_frame gracefully.
    • Single-threaded executor — no mutex needed for state caches.
"""

import json
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError


# ── DeepLab model imports (PyTorch + torchvision) ────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torchvision import transforms
    from torchvision.models.segmentation import deeplabv3_resnet50
    from PIL import Image as PILImage
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    import tensorrt as trt
    _TRT_AVAILABLE = True
except ImportError:
    _TRT_AVAILABLE = False


class DeeplabNode(Node):
    """
    ROS 2 node that runs DeepLab V3 freepath segmentation on every
    incoming RGB frame and publishes the walkable-path centerline.
    """

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def __init__(self) -> None:
        super().__init__("deeplab_node")

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter("model_path", "")
        self.declare_parameter("rgb_topic", "/oak/rgb/image_raw")
        self.declare_parameter("input_size", 256)
        self.declare_parameter("publish_rate_hz", 10.0)

        model_path = str(self.get_parameter("model_path").value)
        rgb_topic  = str(self.get_parameter("rgb_topic").value)
        input_size = int(self.get_parameter("input_size").value)
        rate_hz    = float(self.get_parameter("publish_rate_hz").value)

        self._input_size = input_size
        self._min_interval = 1.0 / max(rate_hz, 0.1)  # throttle gate
        self._last_publish_t = 0.0

        self.bridge = CvBridge()

        # ── Load DeepLab model ────────────────────────────────────────────────
        self._model = None
        self._device = "cpu"
        self._model_ok = False
        self._is_tensorrt = False

        if not _TORCH_AVAILABLE:
            self.get_logger().error(
                "❌ PyTorch / torchvision not available — deeplab_node will "
                "publish empty centerlines. Install torch & torchvision."
            )
        elif not model_path:
            self.get_logger().error(
                "❌ 'model_path' parameter is required but was not provided. "
                "Pass: --ros-args -p model_path:=/path/to/model.pth\n"
                "   Node will publish empty centerlines."
            )
        else:
            self._load_model(model_path)

        # ── Inference transform (built once) ──────────────────────────────────
        if _TORCH_AVAILABLE:
            self._infer_tf = transforms.Compose([
                transforms.Resize(
                    (self._input_size, self._input_size),
                    interpolation=PILImage.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

        # ── Publisher ─────────────────────────────────────────────────────────
        self._centerline_pub = self.create_publisher(
            String,
            "/deeplab/freepath_centerline",
            10,
        )

        # ── Subscriber ────────────────────────────────────────────────────────
        self.create_subscription(
            Image,
            rgb_topic,
            self._rgb_callback,
            10,
        )

        status = "✅ model ready" if self._model_ok else "⚠️  model NOT loaded (check model_path)"
        self.get_logger().info(
            f"🚀 DeeplabNode initialised.\n"
            f"   RGB topic  : {rgb_topic}\n"
            f"   Input size : {self._input_size}×{self._input_size}\n"
            f"   Rate limit : {rate_hz:.1f} Hz\n"
            f"   Device     : {self._device}\n"
            f"   Model      : {status}\n"
            f"   Publishing : /deeplab/freepath_centerline"
        )

    # ── Model loader ──────────────────────────────────────────────────────────

    def _load_model(self, model_path: str) -> None:
        """
        Load the DeepLabV3-ResNet50 weights from disk.
        Supports both PyTorch (.pth) and TensorRT (.engine) formats.
        """
        self.get_logger().info(f"🔄 Loading DeepLab weights from: {model_path}")
        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._is_tensorrt = str(model_path).endswith(".engine")

            if self._is_tensorrt:
                if not _TRT_AVAILABLE:
                    raise RuntimeError("tensorrt python module is not installed, cannot load .engine")
                if self._device != "cuda":
                    raise RuntimeError("TensorRT requires CUDA device.")

                logger = trt.Logger(trt.Logger.WARNING)
                trt.init_libnvinfer_plugins(logger, '')

                with open(model_path, "rb") as f:
                    engine_data = f.read()

                self._trt_runtime = trt.Runtime(logger)
                self._model = self._trt_runtime.deserialize_cuda_engine(engine_data)
                self._trt_context = self._model.create_execution_context()

                # ── Read engine's compiled input shape ────────────────────
                in_name = self._model.get_tensor_name(0)
                trt_shape = tuple(self._model.get_tensor_shape(in_name))  # (1, C, H, W)
                self._trt_input_h = trt_shape[2]
                self._trt_input_w = trt_shape[3]

                self._model_ok = True
                self.get_logger().info(
                    f"✅ DeepLab TensorRT engine loaded on {self._device.upper()}.\n"
                    f"   Engine input shape : {trt_shape}  "
                    f"({self._trt_input_h}×{self._trt_input_w})"
                )

            else:
                model = deeplabv3_resnet50(
                    pretrained=False,
                    num_classes=21,
                    aux_loss=None,
                )
                # Replace classification head: 256-ch feature → 2 classes
                model.classifier[4] = nn.Conv2d(256, 2, kernel_size=1)

                state_dict = torch.load(model_path, map_location=self._device)
                # Drop aux_classifier keys (not present in the 2-class head)
                state_dict = {
                    k: v for k, v in state_dict.items()
                    if not k.startswith("aux_classifier")
                }
                model.load_state_dict(state_dict, strict=True)
                model.to(self._device)
                model.eval()

                self._model = model
                self._model_ok = True
                self.get_logger().info(f"✅ DeepLab PyTorch model loaded on {self._device.upper()}.")

        except Exception as exc:
            self.get_logger().error(
                f"❌ Failed to load DeepLab model: {exc}\n"
                f"   Node will publish empty centerlines."
            )
            self._model_ok = False

    # ── RGB subscriber callback ───────────────────────────────────────────────

    def _rgb_callback(self, msg: Image) -> None:
        """
        Throttled callback: decode → infer → centerline → publish.
        Skips frames to stay within publish_rate_hz.
        """
        now = time.monotonic()
        if (now - self._last_publish_t) < self._min_interval:
            return  # rate-limit: discard this frame
        self._last_publish_t = now

        # ── Decode ROS Image → numpy BGR ──────────────────────────────────────
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as exc:
            self.get_logger().warn(
                f"cv_bridge decode failed: {exc}",
                throttle_duration_sec=5.0,
            )
            self._publish_centerline([], msg.width, msg.height)
            return

        h, w = bgr.shape[:2]

        # ── Run inference ─────────────────────────────────────────────────────
        if self._model_ok:
            try:
                mask = self._infer(bgr, w, h)
                centerline = self._compute_centerline(mask)
            except Exception as exc:
                self.get_logger().warn(
                    f"Inference error: {exc}",
                    throttle_duration_sec=5.0,
                )
                centerline = []
        else:
            centerline = []

        self._publish_centerline(centerline, w, h)

    # ── Inference ─────────────────────────────────────────────────────────────

    def _infer(self, bgr: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
        """
        Run DeepLab inference on a BGR numpy frame.

        Returns a binary mask (uint8, same size as input):
            0 = background
            1 = free path
        """
        # BGR → RGB PIL for torchvision transforms
        rgb_pil = PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if self._is_tensorrt:
            # Use the shape the engine was actually compiled with
            resize_tf = transforms.Compose([
                transforms.Resize(
                    (self._trt_input_h, self._trt_input_w),
                    interpolation=PILImage.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
            img_t = resize_tf(rgb_pil).unsqueeze(0).to(self._device, non_blocking=True).contiguous()
        else:
            img_t = self._infer_tf(rgb_pil).unsqueeze(0).to(self._device, non_blocking=True).contiguous()

        if self._is_tensorrt:
            # Prepare output tensor (1, 2, H, W)
            out_t = torch.empty((1, 2, img_t.shape[2], img_t.shape[3]), dtype=torch.float32, device=self._device).contiguous()
            
            stream = torch.cuda.current_stream().cuda_stream
            
            if hasattr(self._trt_context, 'set_tensor_address'):
                # TRT 8.5+ / 10.x API
                in_name = self._model.get_tensor_name(0)
                out_name = self._model.get_tensor_name(1)
                self._trt_context.set_input_shape(in_name, tuple(img_t.shape))
                self._trt_context.set_tensor_address(in_name, img_t.data_ptr())
                self._trt_context.set_tensor_address(out_name, out_t.data_ptr())
                self._trt_context.execute_async_v3(stream_handle=stream)
            else:
                # TRT 8.4 and older API
                in_name = self._model.get_binding_name(0)
                self._trt_context.set_binding_shape(0, tuple(img_t.shape))
                bindings = [int(img_t.data_ptr()), int(out_t.data_ptr())]
                self._trt_context.execute_async_v2(bindings=bindings, stream_handle=stream)
            
            torch.cuda.synchronize()
            mask = torch.argmax(out_t[0], dim=0).cpu().numpy()
        else:
            with torch.no_grad():
                pred = self._model(img_t)["out"]              # (1, 2, H', W')
                mask = torch.argmax(pred[0], dim=0).cpu().numpy()  # (H', W') int64

        # Resize prediction back to original frame dimensions
        mask_resized = cv2.resize(
            mask.astype(np.uint8),
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        )
        return mask_resized  # 0 or 1

    # ── Centerline extraction ─────────────────────────────────────────────────

    def _compute_centerline(self, mask: np.ndarray) -> list:
        """
        Extract a straight-line-fit centerline from a binary mask.

        Ported from FreepathDetector.compute_centerline() in:
            AfterDawn/Back-End/fast_api/object_path_detection/preprocessing/
            freepath_detector.py

        Returns:
            List of [x, y] pairs (JSON-serialisable) or [] if no path found.
        """
        binary = (mask > 0).astype(np.uint8)
        h, w = binary.shape[:2]

        # Collect per-row centroids of the free-path pixels
        raw_centerline = []
        for y in range(h):
            xs = np.where(binary[y, :] > 0)[0]
            if len(xs) == 0:
                continue
            x_center = int(xs.mean())
            raw_centerline.append((x_center, y))

        if len(raw_centerline) < 2:
            return []

        # Linear regression: x = m*y + b  (straight-line fit)
        ys = np.array([pt[1] for pt in raw_centerline])
        xs = np.array([pt[0] for pt in raw_centerline])

        try:
            m, b = np.polyfit(ys, xs, 1)
        except (np.linalg.LinAlgError, ValueError):
            return []

        y_new = np.arange(int(ys.min()), int(ys.max()) + 1)
        x_new = np.clip((m * y_new + b).astype(int), 0, w - 1)

        # Return as list of [x, y] (JSON-serialisable)
        return [[int(x), int(y)] for x, y in zip(x_new, y_new)]

    # ── Publisher ─────────────────────────────────────────────────────────────

    def _publish_centerline(
        self,
        centerline: list,
        image_width: int,
        image_height: int,
    ) -> None:
        """
        Publish the freepath centerline as a JSON String message.

        JSON schema:
            {
              "centerline":   [[x, y], ...],   // pixel coords in source image space
              "image_width":  int,
              "image_height": int
            }

        pipeline_node (prima_translator) subscribes to this topic and uses
        the centerline as the freepath ball source when deeplab is running.
        """
        payload = {
            "centerline":   centerline,
            "image_width":  image_width,
            "image_height": image_height,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self._centerline_pub.publish(msg)

        if centerline:
            self.get_logger().debug(
                f"Published centerline: {len(centerline)} points "
                f"({image_width}×{image_height})"
            )


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None) -> None:
    rclpy.init(args=args)
    node = DeeplabNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
