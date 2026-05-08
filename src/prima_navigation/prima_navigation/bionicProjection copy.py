import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path, Odometry
import numpy as np
import cv2
import math
import os
from tf2_ros import Buffer, TransformListener

class BionicPathVisualizer(Node):
    def __init__(self):
        super().__init__('bionic_path_visualizer')
        
        # 1. Camera Parameters (from your Bionic script)
        self.fx, self.fy = 500.0, 500.0
        self.cx, self.cy = 320.0, 240.0
        self.output_dir = "/home/nouran/localplanning_ws/output_bionic/"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 2. State Variables
        self.current_pose = None
        self.frame_count = 0
        self.max_frames = 50
        
        # 3. TF Buffer and Listener for transforms
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 4. Subscribers
        # We need Odom to know the user's current orientation to calculate relative path
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        # We listen to the local plan to get the breadcrumbs
        self.create_subscription(Path, '/local_plan', self.path_callback, 10)
        
        self.get_logger().info("Bionic Path Visualizer started. Listening for /local_plan...")

    def odom_callback(self, msg):
        try:
            # Look up the transform from map to base_link
            t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            self.current_pose = t.transform
        except Exception as e:
            self.get_logger().info('Waiting for transform from map to base_link...')
            return
        self.current_pose = msg.pose.pose

    def path_callback(self, msg):
        if self.current_pose is None: #or self.frame_count >= self.max_frames
            print("Waiting for odometry data to determine user pose...")
            return

        # Create a blank black canvas for the bionic eye (Greyscale)
        canvas = np.zeros((480, 640), dtype=np.uint8)
        
        # Get User's current world coordinates and heading
        ux = self.current_pose.position.x
        uy = self.current_pose.position.y
        
        # Calculate Heading (Yaw) from Quaternion
        q = self.current_pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        user_yaw = math.atan2(siny_cosp, cosy_cosp)

        # 4. PROJECT EACH WAYPOINT
        for pose_stamped in msg.poses:
            # World coordinates of the waypoint
            wx = pose_stamped.pose.position.x
            wy = pose_stamped.pose.position.y
            
            # A. Translate relative to User
            dx = wx - ux
            dy = wy - uy
            
            # B. Rotate relative to User's Heading
            # This aligns the path so 'forward' is always +Z in the camera view
            rel_x = dx * math.cos(-user_yaw) - dy * math.sin(-user_yaw)
            rel_z = dx * math.sin(-user_yaw) + dy * math.cos(-user_yaw)
            
            # C. Forward-Only Filter: Only project points in front of the user
            if rel_z > 0.1:
                # D. Projection Math: u = (X * fx / Z) + cx
                # Note: In camera coords, X is horizontal, Z is depth
                u = int((rel_x * self.fx / rel_z) + self.cx)
                v = int((0.0 * self.fy / rel_z) + self.cy) # Assuming ground level (Y=0)

                if 0 <= u < 640 and 0 <= v < 480:
                    # Draw a path dot. Size decreases with distance (1/Z)
                    radius = max(2, int(10 / rel_z))
                    cv2.circle(canvas, (u, v), radius, 255, -1)

        # 5. Save Results
        cv2.putText(canvas, f"Bionic Guidance | Frame {self.frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        
        save_path = os.path.join(self.output_dir, f"bionic_frame_{self.frame_count:03d}.png")
        cv2.imwrite(save_path, canvas)
        
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            self.get_logger().info(f"Captured {self.frame_count} bionic frames.")

def main(args=None):
    rclpy.init(args=args)
    node = BionicPathVisualizer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()