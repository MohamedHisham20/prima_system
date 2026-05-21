import rclpy
from rclpy.node import Node
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from tf2_ros import TransformException

from sensor_msgs.msg import Image
from std_msgs.msg import Header
from nav_msgs.msg import Path

import numpy as np
import math
import cv2

class AfterDawnVisualizer(Node):
    def __init__(self):
        super().__init__('afterdawn_visualizer')

        # --- Camera & Canvas Configuration ---
        self.W, self.H = 128, 128
        self.center_u, self.center_v = self.W // 2, self.H // 2
        
        # Focal lengths derived from 66° HFOV and 54° VFOV
        self.fx = 98.5
        self.fy = 125.6
        
        # Assumed physical height of the waypoint relative to the camera
        self.camera_height = 0.3  

        # --- State Variables ---
        self.frame_count = 0

        # --- ROS 2 Interfaces ---
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.frame_pub = self.create_publisher(Image, '/bionic_frame', 10)
        self.create_subscription(Path, '/local_plan', self.path_callback, 10)

        self.get_logger().info('AfterDawn Bionic Projection started — publishing on /bionic_frame')

    def get_current_user_pose(self):
        """Looks up the current transform from map to base_link."""
        try:
            # Using standard ROS 2 time (0) to get the latest available transform
            t = self.tf_buffer.lookup_transform('map', 'camera_link', rclpy.time.Time())
            return t.transform
        except TransformException as e:
            self.get_logger().warn(
                f'TF lookup failed (map->camera_link): {e} — frame skipped',
                throttle_duration_sec=3.0
            )
            return None

    def _publish_image(self, canvas_array):
        """Helper method to construct and publish the ROS Image message."""
        img_msg = Image()
        img_msg.header = Header()
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = 'bionic_frame'
        
        img_msg.height = self.H
        img_msg.width = self.W
        img_msg.encoding = 'mono8'
        img_msg.is_bigendian = False
        img_msg.step = self.W               
        img_msg.data = canvas_array.tobytes()

        self.frame_pub.publish(img_msg)
        self.frame_count += 1

    def path_callback(self, msg):
        user_tf = self.get_current_user_pose()
        if user_tf is None:
            return  
            
        if not msg.poses:
            self.get_logger().warn('Empty /local_plan received — skipping frame', throttle_duration_sec=5.0)
            return

        # Prepare a blank canvas
        canvas = np.zeros((self.H, self.W), dtype=np.uint8)

        # 1. Extract User Coordinates and Heading
        ux, uy = user_tf.translation.x, user_tf.translation.y
        q = user_tf.rotation
        user_yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

        # 2. Extract Target Waypoint
        next_pose = msg.poses[0].pose
        wp_x, wp_y = next_pose.position.x, next_pose.position.y

        # 3. Coordinate Transformation (Map to Local Base Link)
        dx, dy = wp_x - ux, wp_y - uy
        nx = dx * math.cos(-user_yaw) - dy * math.sin(-user_yaw)
        nz = dx * math.sin(-user_yaw) + dy * math.cos(-user_yaw)

        # 4. Perspective Projection
        if nz > 0:
            # Map X using horizontal focal length
            fu_raw = self.center_u + (nx / (nz + 0.01)) * self.fx
            # Map Y using vertical focal length
            fv_raw = self.center_v + (self.camera_height / (nz + 0.01)) * self.fy

            # Clamp coordinates to canvas boundaries
            fu = max(1, min(self.W - 2, int(fu_raw)))
            fv = max(1, min(self.H - 2, int(fv_raw)))

            # Draw vertical guiding line
            cv2.line(canvas, (fu, 0), (fu, self.H - 1), 180, 1)
            
            # Optional: Log projection info every 10 frames
            if self.frame_count % 10 == 0:
                self.get_logger().info(
                    f'[summary] frame=#{self.frame_count}  '
                    f'user=({ux:.2f},{uy:.2f}) yaw={math.degrees(user_yaw):.1f}°  '
                    f'wp_rel=({nx:.2f},{nz:.2f}) pixel=({fu},{fv})'
                )
        else:
            self.get_logger().debug(f'Waypoint is behind user (nz={nz:.3f}) — publishing blank frame')
            # If nz <= 0, canvas remains np.zeros (blank)

        # 5. Publish the resulting canvas
        self._publish_image(canvas)

def main(args=None):
    rclpy.init(args=args)
    node = AfterDawnVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()