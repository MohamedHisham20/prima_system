import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformListener
from std_msgs.msg import Header
import numpy as np
import cv2
import math


class AfterDawnVisualizer(Node):
    def __init__(self):
        super().__init__('afterdawn_visualizer')

        # State Variables
        self.goal_pose = None
        self.frame_count = 0

        # TF Listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publisher: 128x128 mono8 image on /bionic_frame
        self.frame_pub = self.create_publisher(Image, '/bionic_frame', 10)

        # Subscribers
        self.create_subscription(Path, '/local_plan', self.path_callback, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.goal_callback, 10)

        self.get_logger().info('AfterDawn Bionic Projection started — publishing on /bionic_frame')

    # ------------------------------------------------------------------
    def goal_callback(self, msg):
        self.goal_pose = msg.pose

    def get_current_user_pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            return t.transform
        except Exception as e:
            self.get_logger().warn(
                f'TF lookup failed (map->base_link): {e} — frame skipped',
                throttle_duration_sec=3.0
            )
            return None

    # ------------------------------------------------------------------
    def path_callback(self, msg):
        user_tf = self.get_current_user_pose()
        if user_tf is None:
            return  # warning already logged in get_current_user_pose
        if len(msg.poses) == 0:
            self.get_logger().warn('Empty /local_plan received — skipping frame', throttle_duration_sec=5.0)
            return

        # --- Canvas: 128x128 single-channel ---
        W, H = 128, 128
        canvas = np.zeros((H, W), dtype=np.uint8)
        center_u, center_v = W // 2, H // 2

        # User coordinates and heading
        ux, uy = user_tf.translation.x, user_tf.translation.y
        q = user_tf.rotation
        user_yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

        self.get_logger().debug(
            f'[step 1] user_pose  map_x={ux:.3f}  map_y={uy:.3f}  yaw={math.degrees(user_yaw):.1f}°'
        )

        def get_relative_coords(wx, wy):
            dx, dy = wx - ux, wy - uy
            rel_x = dx * math.cos(-user_yaw) - dy * math.sin(-user_yaw)
            rel_z = dx * math.sin(-user_yaw) + dy * math.cos(-user_yaw)
            return rel_x, rel_z

        # --- First-Person Perspective Projection ---
        next_pose = msg.poses[0].pose
        wp_x, wp_y = next_pose.position.x, next_pose.position.y
        nx, nz = get_relative_coords(wp_x, wp_y)

        self.get_logger().debug(
            f'[step 2] waypoint   map_x={wp_x:.3f}  map_y={wp_y:.3f}'
        )
        self.get_logger().debug(
            f'[step 3] relative   rel_x={nx:.3f}  rel_z={nz:.3f}  '
            f'dist={math.hypot(nx, nz):.3f}m'
        )

        focal_length = 150

        if nz > 0:
            fu_raw = center_u + (nx / (nz + 0.01)) * focal_length
            fv_raw = center_v + (0.3  / (nz + 0.01)) * focal_length
            fu = max(1, min(W - 2, int(fu_raw)))
            fv = max(1, min(H - 2, int(fv_raw)))
            ball_size = max(3, int(8.0 / (nz + 0.1)))

            self.get_logger().debug(
                f'[step 4] projection fu_raw={fu_raw:.1f}→fu={fu}  '
                f'fv_raw={fv_raw:.1f}→fv={fv}  ball_r={ball_size}px  '
                f'direction=FRONT'
            )

            # Filled circle
            # cv2.circle(canvas, (fu, fv), ball_size, 255, -1)
            # Vertical line through circle center (full canvas height)
            cv2.line(canvas, (fu, 0), (fu, H - 1), 180, 1)

        else:
            # Waypoint is behind — publish a blank canvas and stop
            self.get_logger().debug(
                f'[step 4] direction=REAR (nz={nz:.3f} ≤ 0) — publishing blank frame'
            )
            blank = np.zeros((H, W), dtype=np.uint8)
            img_msg = Image()
            img_msg.header = Header()
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = 'bionic_frame'
            img_msg.height = H
            img_msg.width = W
            img_msg.encoding = 'mono8'
            img_msg.is_bigendian = False
            img_msg.step = W
            img_msg.data = blank.tobytes()
            self.frame_pub.publish(img_msg)
            self.frame_count += 1
            return

        # --- Publish as ROS Image message ---
        img_msg = Image()
        img_msg.header = Header()
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = 'bionic_frame'
        img_msg.height = H
        img_msg.width = W
        img_msg.encoding = 'mono8'
        img_msg.is_bigendian = False
        img_msg.step = W               # 1 byte per pixel × W columns
        img_msg.data = canvas.tobytes()

        self.frame_pub.publish(img_msg)

        self.frame_count += 1
        if self.frame_count % 10 == 0:
            self.get_logger().info(
                f'[summary] frame=#{self.frame_count}  '
                f'user=({ux:.2f},{uy:.2f})  yaw={math.degrees(user_yaw):.1f}°  '
                f'wp_rel=({nx:.2f},{nz:.2f})  pixel=({fu},{fv})'
            )


# ------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = AfterDawnVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()