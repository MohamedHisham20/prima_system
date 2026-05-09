import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from tf2_ros import Buffer, TransformListener
import numpy as np
import cv2
import math
import os

class AfterDawnVisualizer(Node):
    def __init__(self):
        super().__init__('afterdawn_visualizer')
        
        # 1. Setup paths and parameters
        self.output_dir = "/ros2_ws/src/prima_navigation/output_bionic/"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 2. State Variables
        self.current_pose = None
        self.goal_pose = None
        self.frame_count = 0
        
        # 3. TF Listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 4. Subscribers
        self.create_subscription(Path, '/local_plan', self.path_callback, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.goal_callback, 10)
        
        self.get_logger().info(f"AfterDawn Dual-View Started. Saving to: {self.output_dir}")

    def goal_callback(self, msg):
        self.goal_pose = msg.pose

    def get_current_user_pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            return t.transform
        except Exception:
            return None

    def path_callback(self, msg):
        user_tf = self.get_current_user_pose()
        if user_tf is None or len(msg.poses) == 0:
            return

        # Canvas Setup: 240 height, 640 width (320 for Radar, 320 for FPV)
        canvas = np.zeros((240, 640), dtype=np.uint8)
        
        # Left Panel (Radar) centers
        radar_center_u, radar_center_v = 160, 120
        # Right Panel (FPV) centers
        fpv_offset_u = 320
        fpv_center_u, fpv_center_v = fpv_offset_u + 160, 120

        # User coordinates and heading
        ux, uy = user_tf.translation.x, user_tf.translation.y
        q = user_tf.rotation
        user_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

        def get_relative_coords(wx, wy):
            dx, dy = wx - ux, wy - uy
            # Rotate relative to user heading (Z is forward, X is right)
            rel_x = dx * math.cos(-user_yaw) - dy * math.sin(-user_yaw)
            rel_z = dx * math.sin(-user_yaw) + dy * math.cos(-user_yaw)
            return rel_x, rel_z

        # --- DRAWING 1: RADAR VIEW (Left Side) ---
        scale_radar = 30.0
        max_radar_r = 110

        # Draw Goal Line on Radar
        if self.goal_pose is not None:
            rx, rz = get_relative_coords(self.goal_pose.position.x, self.goal_pose.position.y)
            angle = math.atan2(rx, rz)
            r = min(max_radar_r, scale_radar * math.hypot(rx, rz))
            gu = int(radar_center_u + r * math.sin(angle))
            gv = int(radar_center_v - r * math.cos(angle))
            cv2.line(canvas, (radar_center_u, radar_center_v), (gu, gv), 120, 2)

        # Draw Local Plan on Radar
        prev_ru, prev_rv = radar_center_u, radar_center_v
        for pose in msg.poses:
            rx, rz = get_relative_coords(pose.pose.position.x, pose.pose.position.y)
            angle = math.atan2(rx, rz)
            r = min(max_radar_r, scale_radar * math.hypot(rx, rz))
            ru = int(radar_center_u + r * math.sin(angle))
            rv = int(radar_center_v - r * math.cos(angle))
            cv2.line(canvas, (prev_ru, prev_rv), (ru, rv), 255, thickness=3)
            prev_ru, prev_rv = ru, rv

        # --- DRAWING 2: FIRST PERSON VIEW (Right Side) ---
        next_pose = msg.poses[0].pose
        nx, nz = get_relative_coords(next_pose.position.x, next_pose.position.y)
        
        focal_length = 150 # Adjusted for a realistic Field of View (FOV)
        
        if nz > 0:
            # IN FRONT: Perspective projection
            # u = horizontal center + (relative x / relative z) * focal_length
            fu = int(fpv_center_u + (nx / (nz + 0.01)) * focal_length)
            # v = vertical center + (constant height / relative z) * focal_length
            fv = int(fpv_center_v + (0.3 / (nz + 0.01)) * focal_length)
            
            # Clamp to screen boundaries to avoid drawing outside the FPV panel
            fu = max(fpv_offset_u + 5, min(635, fu))
            fv = max(5, min(235, fv))
            
            # DRAW: Solid White Ball (Decreased Numerator for Smaller Size)
            # 8.0 provides a subtler visual footprint than 15.0
            ball_size = max(3, int(8.0 / (nz + 0.1)))
            cv2.circle(canvas, (fu, fv), ball_size, 255, -1)
            
        else:
            # BEHIND: Indicator for "Turn Around"
            fu = fpv_center_u + (60 if nx > 0 else -60)
            cv2.circle(canvas, (fu, 210), 8, 100, 1) # Smaller ring for the rear indicator too
            cv2.putText(canvas, "REAR", (fu-12, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 100, 1)

        # --- UI AND LOGGING ---
        cv2.line(canvas, (320, 0), (320, 240), 100, 1) # Vertical Divider
        cv2.putText(canvas, "RADAR", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        cv2.putText(canvas, "FIRST PERSON", (330, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

        file_name = f"dual_afterdawn_{self.frame_count:04d}.png"
        file_path = os.path.join(self.output_dir, file_name)
        
        if cv2.imwrite(file_path, canvas):
            self.frame_count += 1
            if self.frame_count % 10 == 0:
                self.get_logger().info(f"Visualizer: Processed {self.frame_count} dual-frames.")
        else:
            self.get_logger().error("Write failed! Check directory.")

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