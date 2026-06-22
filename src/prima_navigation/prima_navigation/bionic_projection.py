#!/usr/bin/env python3
"""
bionic_projection.py
────────────────────────────────────────────────────────────────────────────
Converts Nav2 global plan into a single horizontal pixel coordinate
for projection into a 17° FOV bionic implant.

Ball position encodes: which direction the user should walk next.
  - Ball at center (pixel 64):  walk straight ahead
  - Ball at left edge (pixel 0): turn left
  - Ball at right edge (pixel 127): turn right
  - Ball = -1: goal is behind user, or no valid path
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Int32
from tf2_ros import Buffer, TransformListener
import numpy as np
import math


class BionicProjection(Node):

    # ── Implant parameters ────────────────────────────────────────────────
    IMAGE_WIDTH   = 128
    IMAGE_HEIGHT  = 128
    FOV_DEG       = 17.0                    # horizontal FOV of implant
    LOOKAHEAD_M   = 0.5                     # lookahead distance in meters
                                            # 1.5m ≈ 2 walking steps ahead
    SMOOTHING     = 0.85                    # temporal smoothing factor
                                            # 0=no smoothing, 0.95=very smooth
    MIN_REPLAN_DIST = 0.1                   # min user movement before updating

    def __init__(self):
        super().__init__('bionic_projection')

        # ── Derived optical parameters ────────────────────────────────────
        self.cx = self.IMAGE_WIDTH / 2.0    # principal point = image center
        half_fov_rad = math.radians(self.FOV_DEG / 2.0)
        self.focal_length = self.cx / math.tan(half_fov_rad)
        self.get_logger().info(
            f'Implant FOV={self.FOV_DEG}° → focal_length={self.focal_length:.1f}px '
            f'center={self.cx}px'
        )

        # ── State ─────────────────────────────────────────────────────────
        self.smoothed_pixel = None          # exponentially smoothed output
        self.frame_count    = 0
        self.last_user_x    = None
        self.last_user_y    = None

        # ── TF ────────────────────────────────────────────────────────────
        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ── Publishers ────────────────────────────────────────────────────
        self.frame_pub = self.create_publisher(Int32, '/bionic_frame', 10)

        # ── Subscribers ───────────────────────────────────────────────────
        # Subscribe to the local planner output for reactive, short-horizon guidance.
        # NOTE: /local_plan is typically published in the 'odom' frame by DWB/MPPI.
        #       get_user_pose() must use the same frame (see EXPECTED_PATH_FRAME).
        self.EXPECTED_PATH_FRAME = 'odom'   # change to 'map' if your planner differs
        self.create_subscription(Path, '/local_plan', self.path_callback, 10)

        self.get_logger().info('BionicProjection ready — waiting for /local_plan')

    # ── Utilities ─────────────────────────────────────────────────────────

    def get_user_pose(self, frame: str = None):
        """
        Get current user position and yaw in the given frame.
        Defaults to EXPECTED_PATH_FRAME so it always matches
        the coordinate frame of the incoming path.
        """
        target_frame = frame or self.EXPECTED_PATH_FRAME
        try:
            t = self.tf_buffer.lookup_transform(
                target_frame, 'base_link', rclpy.time.Time()
            )
            tr = t.transform.translation
            q  = t.transform.rotation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
            return tr.x, tr.y, yaw
        except Exception as e:
            self.get_logger().warn(
                f'TF {target_frame}→base_link failed: {e}',
                throttle_duration_sec=3.0
            )
            return None, None, None

    def find_closest_path_index(self, poses, ux, uy):
        """
        Find the index of the path pose closest to the user.
        This is the reference point for lookahead measurement.
        """
        min_dist = float('inf')
        min_idx  = 0
        for i, ps in enumerate(poses):
            dx = ps.pose.position.x - ux
            dy = ps.pose.position.y - uy
            d  = math.hypot(dx, dy)
            if d < min_dist:
                min_dist = d
                min_idx  = i
        return min_idx, min_dist

    def find_lookahead_pose(self, poses, start_idx, lookahead_dist):
        """
        Walk forward along path from start_idx until
        cumulative arc length >= lookahead_dist.
        Returns the lookahead pose and actual distance reached.
        """
        cumulative = 0.0
        for i in range(start_idx + 1, len(poses)):
            p0 = poses[i - 1].pose.position
            p1 = poses[i].pose.position
            cumulative += math.hypot(p1.x - p0.x, p1.y - p0.y)
            if cumulative >= lookahead_dist:
                return poses[i].pose, cumulative
        # Path is shorter than lookahead — return last pose
        return poses[-1].pose, cumulative

    def project_to_pixel(self, lookahead_pose, ux, uy, user_yaw):
        """
        Project the lookahead world point into the implant pixel space.
        Returns pixel x coordinate, or -1 if point is behind user.
        """
        # World delta
        dx = lookahead_pose.position.x - ux
        dy = lookahead_pose.position.y - uy

        # Transform to robot body frame (X=forward, Y=left)
        x_body =  dx * math.cos(user_yaw) + dy * math.sin(user_yaw)
        y_body = -dx * math.sin(user_yaw) + dy * math.cos(user_yaw)

        # Point must be in front of user
        if x_body <= 0.05:
            return -1

        # Pinhole projection
        # Camera convention: right is negative Y in body frame
        # u increases rightward in image → u = cx - f*(y_body/x_body)
        u_raw = self.cx - (self.focal_length * y_body / x_body)

        # Clamp to valid pixel range
        u = int(round(max(0.0, min(float(self.IMAGE_WIDTH - 1), u_raw))))
        return u

    def apply_smoothing(self, new_pixel):
        """
        Exponential moving average to reduce frame-to-frame jitter.
        Only applied to valid pixel values (not -1).
        """
        if new_pixel == -1:
            return -1
        if self.smoothed_pixel is None:
            self.smoothed_pixel = float(new_pixel)
        else:
            self.smoothed_pixel = (
                self.SMOOTHING * self.smoothed_pixel
                + (1.0 - self.SMOOTHING) * float(new_pixel)
            )
        return int(round(self.smoothed_pixel))

    # ── Main callback ──────────────────────────────────────────────────────

    def path_callback(self, msg: Path):

        if len(msg.poses) == 0:
            self.get_logger().warn(
                'Empty /local_plan received', throttle_duration_sec=5.0
            )
            return

        # Guard: catch frame mismatch early
        path_frame = msg.header.frame_id
        if path_frame != self.EXPECTED_PATH_FRAME:
            self.get_logger().warn(
                f'/local_plan is in frame "{path_frame}" but EXPECTED_PATH_FRAME '
                f'is "{self.EXPECTED_PATH_FRAME}". Update EXPECTED_PATH_FRAME '
                f'in __init__ to match.',
                throttle_duration_sec=10.0
            )
            # Continue with the actual frame so projection is always consistent
            self.EXPECTED_PATH_FRAME = path_frame

        # Get current user pose
        ux, uy, user_yaw = self.get_user_pose()
        if ux is None:
            return

        # Step 1 — find closest point on path to user
        closest_idx, closest_dist = self.find_closest_path_index(
            msg.poses, ux, uy
        )

        # Warn if user is far from path (path may be stale)
        if closest_dist > 1.5:
            self.get_logger().warn(
                f'User is {closest_dist:.2f}m from nearest path point — '
                f'path may be stale or user deviated significantly',
                throttle_duration_sec=5.0
            )

        # Step 2 — find lookahead pose from closest point
        lookahead_pose, actual_dist = self.find_lookahead_pose(
            msg.poses, closest_idx, self.LOOKAHEAD_M
        )

        # Step 3 — project to pixel
        raw_pixel = self.project_to_pixel(lookahead_pose, ux, uy, user_yaw)

        # Step 4 — temporal smoothing
        smoothed = self.apply_smoothing(raw_pixel)

        # Step 5 — publish
        out = Int32()
        out.data = smoothed
        self.frame_pub.publish(out)

        # ── Logging ───────────────────────────────────────────────────────
        self.frame_count += 1
        if self.frame_count % 20 == 0:
            direction = 'STRAIGHT'
            if smoothed != -1:
                deviation = smoothed - self.cx
                if deviation < -10:
                    direction = f'LEFT  ({abs(deviation):.0f}px)'
                elif deviation > 10:
                    direction = f'RIGHT ({deviation:.0f}px)'

            self.get_logger().info(
                f'[#{self.frame_count}] '
                f'user=({ux:.2f},{uy:.2f}) yaw={math.degrees(user_yaw):.1f}° | '
                f'lookahead={actual_dist:.2f}m '
                f'closest_idx={closest_idx}/{len(msg.poses)} | '
                f'raw_px={raw_pixel} smooth_px={smoothed} | '
                f'direction={direction}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = BionicProjection()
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