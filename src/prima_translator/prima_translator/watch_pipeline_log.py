#!/usr/bin/env python3
"""
watch_pipeline_log.py
─────────────────────
Pretty-print the /prima/pipeline_log topic in a separate terminal.

Usage (no rebuild required):
    python3 watch_pipeline_log.py

Or inside the container:
    docker exec -it prima_ros2 bash -c \
        "source /ros2_ws/install/setup.bash && \
         python3 /ros2_ws/src/prima_translator/prima_translator/watch_pipeline_log.py"
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


DIVIDER = "─" * 62


class PipelineLogWatcher(Node):
    def __init__(self):
        super().__init__("pipeline_log_watcher")
        self.create_subscription(
            String,
            "/prima/pipeline_log",
            self._cb,
            10,
        )
        print(f"\n{DIVIDER}")
        print("  🔍  Watching /prima/pipeline_log  (Ctrl-C to stop)")
        print(f"{DIVIDER}\n")

    def _cb(self, msg: String) -> None:
        print(msg.data)
        print(DIVIDER)


def main():
    rclpy.init()
    node = PipelineLogWatcher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
