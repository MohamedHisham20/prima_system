import json

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from std_msgs.msg import String


class TranslatorNode(Node):
    def __init__(self) -> None:
        super().__init__("translator_node")
        self._latest_path = None
        self._latest_detections = None

        self._path_sub = self.create_subscription(
            Path,
            "/plan",
            self._on_path,
            10,
        )
        self._detections_sub = self.create_subscription(
            String,
            "/yolo/detections",
            self._on_detections,
            10,
        )

        self.get_logger().info("prima_translator ready: listening to /plan and /yolo/detections")

    def _on_path(self, msg: Path) -> None:
        self._latest_path = msg
        self._try_compute()

    def _on_detections(self, msg: String) -> None:
        self._latest_detections = msg
        self._try_compute()

    def _try_compute(self) -> None:
        if self._latest_path is None or self._latest_detections is None:
            return

        path_len = len(self._latest_path.poses)
        try:
            payload = json.loads(self._latest_detections.data)
            detections = payload.get("detections", []) if isinstance(payload, dict) else []
        except json.JSONDecodeError:
            self.get_logger().warn("Invalid JSON on /yolo/detections")
            return

        detection_count = len(detections)
        score = path_len * 0.1 + detection_count * 1.0
        self.get_logger().info(
            f"Computed score={score:.2f} from path_len={path_len} detections={detection_count}"
        )


def main() -> None:
    rclpy.init()
    node = TranslatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
