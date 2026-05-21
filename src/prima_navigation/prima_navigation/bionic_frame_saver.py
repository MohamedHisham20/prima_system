"""
bionic_frame_saver.py
─────────────────────
Subscribes to /bionic_frame and saves one PNG every 3 seconds to /tmp/bionic/.
Run inside the container:
    python3 /ros2_ws/src/prima_navigation/prima_navigation/bionic_frame_saver.py

Copy frames to host:
    docker compose cp prima:/tmp/bionic/ ~/bionic_frames/
"""

import os
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
import cv2


SAVE_DIR      = '/ros2_ws/src/prima_navigation/bionic_frames'
INTERVAL_SEC  = 0.1          # save one frame every N seconds


class BionicFrameSaver(Node):
    def __init__(self):
        super().__init__('bionic_frame_saver')
        os.makedirs(SAVE_DIR, exist_ok=True)

        self._last_save = 0.0
        self._frame_idx = 0

        self.create_subscription(Image, '/bionic_frame', self._cb, 10)
        self.get_logger().info(
            f'BionicFrameSaver ready — saving one frame every {INTERVAL_SEC}s to {SAVE_DIR}/'
        )

    def _cb(self, msg: Image):
        now = time.monotonic()
        # if now - self._last_save < INTERVAL_SEC:
        #     return                          # skip this frame

        # Convert ROS Image → numpy array
        img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(
            msg.height, msg.width
        )

        # Scale up 4× so the 128×128 is easier to see on screen
        display = cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST)

        # Display frame in real-time window
        cv2.imshow('Bionic Frame Viewer', display)
        cv2.waitKey(1)  # Update window, destroy old frame automatically

        fname = os.path.join(SAVE_DIR, f'bionic_{self._frame_idx:04d}.png')
        cv2.imwrite(fname, display)

        self._last_save = now
        self._frame_idx += 1
        self.get_logger().info(f'Saved frame {self._frame_idx} → {fname}')


def main():
    rclpy.init()
    node = BionicFrameSaver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Stopped.')
    finally:
        cv2.destroyAllWindows()  # Clean up display window
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
