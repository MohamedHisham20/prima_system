"""
startup_goal_setter.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_navigation
Purpose : One-shot node that waits for SLAM to initialise, then sends a
          navigation goal in front of the user according to the configured
          *target_direction* parameter.

Lifecycle
─────────
  1. Spin in a 1 Hz timer until the TF  map → base_link  is available.
  2. Snapshot the current base_link pose as the "start" pose.
  3. Read the ``target_direction`` ROS 2 parameter and derive a goal offset
     in the base_link frame (dx, dy, yaw_offset).
  4. Rotate the local offset by the robot's current map-frame heading and
     compute the absolute map-frame goal position + orientation.
  5. Submit the goal to the Nav2 NavigateToPose action server via
     nav2_simple_commander.
  6. Log the absolute map-frame coordinates and shut down the timer.

Parameters
──────────
  target_direction (string, default='straight')
      'straight'      → X=2.5 m, Y=0.0 m, Yaw offset=  0.0 rad
      'forward_left'  → X=2.0 m, Y=+1.0 m, Yaw offset=+0.5 rad (~29°)
      'forward_right' → X=2.0 m, Y=-1.0 m, Yaw offset=-0.5 rad (~-29°)

The node stays alive to monitor goal feedback / result but the goal is
only computed and sent ONCE per execution.
"""

from __future__ import annotations

import math
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, DurabilityPolicy

# TF2
import tf2_ros
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import tf2_geometry_msgs  # registers PoseStamped transform  # noqa: F401

# Messages
# pyrefly: ignore [missing-import]
from geometry_msgs.msg import PoseStamped, TransformStamped

# Nav2
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

goal_tolerance = 0.25

# ─────────────────────────────────────────────────────────────────────────────
#  Direction profiles (local base_link offsets)
# ─────────────────────────────────────────────────────────────────────────────
#  Each entry: (dx_local, dy_local, yaw_offset_rad)
#
#  dx_local / dy_local : displacement in the base_link frame
#      +X = directly forward, +Y = directly left (REP-103)
#
#  yaw_offset_rad : additional rotation added to the robot's current heading
#      to produce a goal orientation that points along the tangent of the
#      arc, giving DWB / Smac a smooth curved-path hint instead of a
#      straight-line diagonal.
#
#  Yaw derivation for curved profiles
#  ───────────────────────────────────
#  For a 2 m × 1 m offset the arc tangent angle at the endpoint is:
#      atan2(dy, dx) = atan2(1.0, 2.0) ≈ 0.4636 rad  (≈ 26.6°)
#  We round to 0.5 rad (~28.6°) so the planner receives a natural
#  curve-following heading rather than the raw diagonal angle.
# ─────────────────────────────────────────────────────────────────────────────
_DIRECTION_PROFILES: dict[str, tuple[float, float, float]] = {
    "straight":     ( 2.5,  0.0,  0.0),
    "forward_left": (10.0,  5.0,  0.464),  # atan2(5, 10) ≈ 0.464 rad ≈ 26.6°
    "forward_right":( 10.0, -5.0, -0.464),
}


_VALID_DIRECTIONS = list(_DIRECTION_PROFILES.keys())


def _yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Convert a yaw angle (radians) to a (x, y, z, w) quaternion.

    Only yaw rotation is considered (pure rotation about Z axis), which is
    correct for a ground robot where Z must remain 0.0.
    """
    half = yaw * 0.5
    return (0.0, 0.0, math.sin(half), math.cos(half))  # x, y, z, w


class StartupGoalSetter(Node):
    """Wait for SLAM, then send a directional goal exactly once."""

    # ── tunables ────────────────────────────────────────────────────────
    FORWARD_DISTANCE_M = 10.0  # metres ahead in base_link X-axis
    TF_TIMEOUT_SEC     = 5.0         # per-lookup timeout
    POLL_PERIOD_SEC    = 1.0         # how often we check for the TF

    def __init__(self):
        print("[startup_goal_setter] __init__ ENTRY", flush=True)
        super().__init__("startup_goal_setter")

        # ── Declare ROS 2 parameter ──────────────────────────────────────
        self.declare_parameter("target_direction", "straight")

        # ── Read & validate parameter ────────────────────────────────────
        raw_dir: str = (
            self.get_parameter("target_direction")
            .get_parameter_value()
            .string_value
        )
        if raw_dir not in _DIRECTION_PROFILES:
            self.get_logger().warn(
                f"⚠️  Unknown target_direction='{raw_dir}'. "
                f"Valid choices: {_VALID_DIRECTIONS}. "
                "Falling back to 'straight'."
            )
            raw_dir = "straight"

        self._direction: str = raw_dir
        self._dx_local, self._dy_local, self._yaw_offset = (
            _DIRECTION_PROFILES[self._direction]
        )

        self.get_logger().info(
            "═══════════════════════════════════════════════════════════"
        )
        self.get_logger().info(
            "  startup_goal_setter initialised – waiting for SLAM TF …"
        )
        self.get_logger().info(
            f"  target_direction : {self._direction}"
        )
        self.get_logger().info(
            f"  local offset     : dx={self._dx_local:.2f} m  "
            f"dy={self._dy_local:.2f} m  "
            f"yaw_offset={self._yaw_offset:.3f} rad"
        )
        self.get_logger().info(
            "═══════════════════════════════════════════════════════════"
        )

        # ── TF2 listener ────────────────────────────────────────────────
        self._tf_buffer   = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # ── Nav2 commander (created lazily to avoid __init__ deadlock) ──
        self._navigator = None

        # ── Guard flag ──────────────────────────────────────────────────
        self._goal_sent  = False
        self._active_goal = None

        # ── Visualisation publisher (rviz only, latched) ─────────────────
        _viz_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._goal_viz_pub = self.create_publisher(PoseStamped, '/startup_goal', _viz_qos)

        # ── Polling timer ───────────────────────────────────────────────
        self._poll_timer = self.create_timer(
            self.POLL_PERIOD_SEC,
            self._poll_tf_callback,
        )

    # ─────────────────────────────────────────────────────────────────────
    #  Polling callback (runs at 1 Hz until the goal is sent)
    # ─────────────────────────────────────────────────────────────────────
    def _poll_tf_callback(self):
        if self._goal_sent:
            return

        # 1. Check if the SLAM TF tree is ready ─────────────────────────
        try:
            now = rclpy.time.Time()   # latest available transform
            self._tf_buffer.lookup_transform(
                "map", "base_link",
                now,
                timeout=Duration(seconds=self.TF_TIMEOUT_SEC),
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as exc:
            self.get_logger().info(
                f"⏳  map → base_link not yet available: {exc!s}"
            )
            return

        self.get_logger().info("✅  map → base_link TF acquired!")

        # 2. Snapshot the current base_link pose ─────────────────────────
        start_pose = self._snapshot_start_pose()
        if start_pose is None:
            return  # will retry next tick

        # ── Lazy-init Nav2 commander (must happen AFTER spin starts) ────
        if self._navigator is None:
            self.get_logger().info("🔧  Creating BasicNavigator …")
            self._navigator = BasicNavigator()
            self.get_logger().info("✅  BasicNavigator ready.")

        start_yaw = self._yaw_from_quat(start_pose.pose.orientation)
        self.get_logger().info(
            f"📍  Start pose in map frame: "
            f"x={start_pose.pose.position.x:.3f}  "
            f"y={start_pose.pose.position.y:.3f}  "
            f"yaw={start_yaw:.3f} rad"
        )

        # 3. Compute the goal in the map frame ───────────────────────────
        goal_map = self._compute_goal_in_map(start_pose)
        if goal_map is None:
            return

        goal_yaw = self._yaw_from_quat(goal_map.pose.orientation)
        self.get_logger().info(
            "════════════════════════════════════════════════════════════"
        )
        self.get_logger().info(
            f"🎯  [{self._direction}] GOAL pinned to map at: "
            f"x={goal_map.pose.position.x:.3f}  "
            f"y={goal_map.pose.position.y:.3f}  "
            f"yaw={goal_yaw:.3f} rad"
        )
        self.get_logger().info(
            "════════════════════════════════════════════════════════════"
        )

        # 4. Wait for Nav2 to be ready ───────────────────────────────────
        self.get_logger().info("⏳  Waiting for Nav2 to become active …")
        self._navigator.waitUntilNav2Active(localizer='bt_navigator')
        self.get_logger().info("✅  Nav2 stack is active!")

        # 5. Send the goal ───────────────────────────────────────────────
        self._active_goal = goal_map
        self._navigator.goToPose(self._active_goal)
        self._goal_viz_pub.publish(self._active_goal)  # rviz visualisation only
        self._goal_sent = True
        self._poll_timer.cancel()
        self.get_logger().info("🚀  Navigation goal sent! Walk towards it.")

        # 6. Monitor result asynchronously ───────────────────────────────
        self._monitor_timer = self.create_timer(1.0, self._monitor_callback)

    # ─────────────────────────────────────────────────────────────────────
    #  Helper: snapshot start pose
    # ─────────────────────────────────────────────────────────────────────
    def _snapshot_start_pose(self) -> PoseStamped | None:
        """Grab the current base_link pose expressed in the map frame."""
        try:
            t: TransformStamped = self._tf_buffer.lookup_transform(
                "map", "base_link",
                rclpy.time.Time(),
                timeout=Duration(seconds=self.TF_TIMEOUT_SEC),
            )
        except Exception as exc:
            self.get_logger().warn(f"Failed to snapshot start pose: {exc}")
            return None

        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp    = self.get_clock().now().to_msg()
        pose.pose.position.x = t.transform.translation.x
        pose.pose.position.y = t.transform.translation.y
        pose.pose.position.z = t.transform.translation.z
        pose.pose.orientation = t.transform.rotation
        return pose

    # ─────────────────────────────────────────────────────────────────────
    #  Helper: compute goal in map frame
    # ─────────────────────────────────────────────────────────────────────
    def _compute_goal_in_map(self, start_map: PoseStamped) -> PoseStamped | None:
        """
        Compute the navigation goal in the map frame.

        Steps
        ─────
        1. Extract the robot's current heading (yaw_robot) from start_map.
        2. Rotate the base_link-local offset (dx_local, dy_local) by
           yaw_robot to get a world-frame displacement.
        3. Add the displacement to the robot's current map position.
        4. Compute the goal orientation as:
               yaw_goal = yaw_robot + yaw_offset
           where yaw_offset gives the goal a "tangent-to-curve" heading,
           encouraging the planner to generate a smooth arc rather than a
           diagonal straight line.
        5. Encode the goal yaw as a quaternion (pure Z-axis rotation,
           z must remain 0.0 for horizontal ground motion).
        """
        yaw_robot = self._yaw_from_quat(start_map.pose.orientation)

        # ── 1. Rotate local offset into the map frame ────────────────────
        cos_h = math.cos(yaw_robot)
        sin_h = math.sin(yaw_robot)

        dx_map = self._dx_local * cos_h - self._dy_local * sin_h
        dy_map = self._dx_local * sin_h + self._dy_local * cos_h

        # ── 2. Absolute goal position ────────────────────────────────────
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp    = self.get_clock().now().to_msg()

        goal.pose.position.x = start_map.pose.position.x + dx_map
        goal.pose.position.y = start_map.pose.position.y + dy_map
        goal.pose.position.z = 0.0   # strictly horizontal — never change

        # ── 3. Goal orientation (tangent heading) ────────────────────────
        yaw_goal = yaw_robot + self._yaw_offset
        qx, qy, qz, qw = _yaw_to_quaternion(yaw_goal)

        goal.pose.orientation.x = qx
        goal.pose.orientation.y = qy
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw

        return goal

    # ─────────────────────────────────────────────────────────────────────
    #  Helper: extract yaw from a quaternion
    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _yaw_from_quat(q) -> float:
        """Convert quaternion → yaw (radians) using the standard formula."""
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    # ─────────────────────────────────────────────────────────────────────
    #  Helper: distance to goal
    # ─────────────────────────────────────────────────────────────────────
    def _get_distance_to_goal(self) -> float:
        if self._active_goal is None:
            return 999.0
        try:
            t: TransformStamped = self._tf_buffer.lookup_transform(
                "map", "base_link",
                rclpy.time.Time(),
                timeout=Duration(seconds=self.TF_TIMEOUT_SEC),
            )
        except Exception as exc:
            self.get_logger().warn(
                f"Failed to lookup transform for distance check: {exc}"
            )
            return 999.0

        dx = t.transform.translation.x - self._active_goal.pose.position.x
        dy = t.transform.translation.y - self._active_goal.pose.position.y
        return math.hypot(dx, dy)

    # ─────────────────────────────────────────────────────────────────────
    #  Goal result monitor
    # ─────────────────────────────────────────────────────────────────────
    def _monitor_callback(self):
        if not self._navigator.isTaskComplete():
            feedback = self._navigator.getFeedback()
            if feedback:
                remaining = feedback.distance_remaining
                self.get_logger().info(
                    f"📏  Distance remaining: {remaining:.2f} m"
                )
            return

        result = self._navigator.getResult()
        if result == TaskResult.SUCCEEDED:
            distance = self._get_distance_to_goal()
            if distance <= goal_tolerance:
                self.get_logger().info("🏁  GOAL REACHED — navigation succeeded!")
                self._monitor_timer.cancel()
            else:
                self.get_logger().warn(
                    f"⚠️  False positive detected! Distance is still {distance:.2f} m. "
                    "Re-sending goal..."
                )
                self._navigator.goToPose(self._active_goal)
                return  # Leave timer active to keep monitoring
        # elif result == TaskResult.CANCELED:
        #     self.get_logger().warn("⚠️   Navigation was cancelled.")
        #     self._monitor_timer.cancel()
        elif result == TaskResult.FAILED or result == TaskResult.CANCELED:
            self.get_logger().warn(
                "⚠️  Nav2 reported Failure (likely blocked path or stuck). "
                "Experiment Mode Active: Holding position and retrying in 5 seconds..."
            )
            # Do NOT cancel the monitor timer.
            # Instead, wait a moment and re-send the active goal to pump the life cycle back up.
            self._navigator.goToPose(self._active_goal)
            return
        else:
            self.get_logger().warn(f"❓  Unknown result: {result}")
            self._monitor_timer.cancel()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = StartupGoalSetter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down startup_goal_setter …")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

##################################################################################################
############################# old that is running ################################################
##################################################################################################

# """
# startup_goal_setter.py
# ──────────────────────────────────────────────────────────────────────────────
# Package : prima_navigation
# Purpose : One-shot node that waits for SLAM to initialise, then sends a
#           navigation goal exactly 10.0 m in front of the starting position.

# Lifecycle
# ─────────
#   1. Spin in a 1 Hz timer until the TF  map → base_link  is available.
#   2. Snapshot the current base_link pose as the "start" pose.
#   3. Construct a point 10 m forward in the base_link frame.
#   4. Transform that point into the *map* frame.
#   5. Submit the goal to the Nav2 NavigateToPose action server via
#      nav2_simple_commander.
#   6. Log the absolute map-frame coordinates and shut down the timer.

# The node stays alive to monitor goal feedback / result but the 10 m target
# is only computed and sent ONCE per execution.
# """

# from __future__ import annotations

# import math
# import rclpy
# from rclpy.node import Node
# from rclpy.duration import Duration

# # TF2
# import tf2_ros
# from tf2_ros.buffer import Buffer
# from tf2_ros.transform_listener import TransformListener
# import tf2_geometry_msgs  # registers PoseStamped transform  # noqa: F401
# # Messages
# # pyrefly: ignore [missing-import]
# from geometry_msgs.msg import PoseStamped, TransformStamped

# # Nav2
# from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

# goal_tolerance = 0.25

# class StartupGoalSetter(Node):
#     """Wait for SLAM, then send a 10 m forward goal exactly once."""

#     # ── tunables ────────────────────────────────────────────────────────
#     FORWARD_DISTANCE_M = 3.0  # metres ahead in base_link X-axis
#     TF_TIMEOUT_SEC     = 5.0         # per-lookup timeout
#     POLL_PERIOD_SEC    = 1.0         # how often we check for the TF

#     def __init__(self):
#         print("[startup_goal_setter] __init__ ENTRY", flush=True)
#         super().__init__("startup_goal_setter")
#         self.get_logger().info(
#             "═══════════════════════════════════════════════════════════"
#         )
#         self.get_logger().info(
#             "  startup_goal_setter initialised – waiting for SLAM TF …"
#         )
#         self.get_logger().info(
#             "═══════════════════════════════════════════════════════════"
#         )

#         # ── TF2 listener ────────────────────────────────────────────────
#         self._tf_buffer   = Buffer()
#         self._tf_listener = TransformListener(self._tf_buffer, self)

#         # ── Nav2 commander (created lazily to avoid __init__ deadlock) ──
#         self._navigator = None

#         # ── Guard flag ──────────────────────────────────────────────────
#         self._goal_sent = False
#         self._active_goal = None

#         # ── Polling timer ───────────────────────────────────────────────
#         self._poll_timer = self.create_timer(
#             self.POLL_PERIOD_SEC,
#             self._poll_tf_callback,
#         )

#     # ─────────────────────────────────────────────────────────────────────
#     #  Polling callback (runs at 1 Hz until the goal is sent)
#     # ─────────────────────────────────────────────────────────────────────
#     def _poll_tf_callback(self):
#         if self._goal_sent:
#             return

#         # 1. Check if the SLAM TF tree is ready ─────────────────────────
#         try:
#             now = rclpy.time.Time()   # latest available transform
#             self._tf_buffer.lookup_transform(
#                 "map", "base_link",
#                 now,
#                 timeout=Duration(seconds=self.TF_TIMEOUT_SEC),
#             )
#         except (
#             tf2_ros.LookupException,
#             tf2_ros.ConnectivityException,
#             tf2_ros.ExtrapolationException,
#         ) as exc:
#             self.get_logger().info(
#                 f"⏳  map → base_link not yet available: {exc!s}"
#             )
#             return

#         self.get_logger().info("✅  map → base_link TF acquired!")

#         # 2. Snapshot the current base_link pose ────────────────────────
#         start_pose = self._snapshot_start_pose()
#         if start_pose is None:
#             return  # will retry next tick

#         # ── Lazy-init Nav2 commander (must happen AFTER spin starts) ───
#         if self._navigator is None:
#             self.get_logger().info("🔧  Creating BasicNavigator …")
#             self._navigator = BasicNavigator()
#             self.get_logger().info("✅  BasicNavigator ready.")

#         self.get_logger().info(
#             f"📍  Start pose in map frame: "
#             f"x={start_pose.pose.position.x:.3f}  "
#             f"y={start_pose.pose.position.y:.3f}  "
#             f"yaw={self._yaw_from_quat(start_pose.pose.orientation):.3f} rad"
#         )

#         # 3. Compute the 10 m forward point in base_link, then
#         #    transform into map ──────────────────────────────────────────
#         goal_map = self._compute_goal_in_map(start_pose)
#         if goal_map is None:
#             return

#         self.get_logger().info(
#             "════════════════════════════════════════════════════════════"
#         )
#         self.get_logger().info(
#             f"🎯 {self.FORWARD_DISTANCE_M}m GOAL pinned to map at: "
#             f"x={goal_map.pose.position.x:.3f}  "
#             f"y={goal_map.pose.position.y:.3f}"
#         )
#         self.get_logger().info(
#             "════════════════════════════════════════════════════════════"
#         )

#         # 4. Wait for Nav2 to be ready ──────────────────────────────────
#         self.get_logger().info("⏳  Waiting for Nav2 to become active …")
#         self._navigator.waitUntilNav2Active(localizer='bt_navigator')
#         self.get_logger().info("✅  Nav2 stack is active!")

#         # 5. Send the goal ──────────────────────────────────────────────
#         self._active_goal = goal_map
#         self._navigator.goToPose(self._active_goal)
#         self._goal_sent = True
#         self._poll_timer.cancel()
#         self.get_logger().info("🚀  Navigation goal sent! Walk towards it.")

#         # 6. Monitor result asynchronously ──────────────────────────────
#         self._monitor_timer = self.create_timer(1.0, self._monitor_callback)

#     # ─────────────────────────────────────────────────────────────────────
#     #  Helper: snapshot start pose
#     # ─────────────────────────────────────────────────────────────────────
#     def _snapshot_start_pose(self) -> PoseStamped | None:
#         """Grab the current base_link pose expressed in the map frame."""
#         try:
#             t: TransformStamped = self._tf_buffer.lookup_transform(
#                 "map", "base_link",
#                 rclpy.time.Time(),
#                 timeout=Duration(seconds=self.TF_TIMEOUT_SEC),
#             )
#         except Exception as exc:
#             self.get_logger().warn(f"Failed to snapshot start pose: {exc}")
#             return None

#         pose = PoseStamped()
#         pose.header.frame_id = "map"
#         pose.header.stamp    = self.get_clock().now().to_msg()
#         pose.pose.position.x = t.transform.translation.x
#         pose.pose.position.y = t.transform.translation.y
#         pose.pose.position.z = t.transform.translation.z
#         pose.pose.orientation = t.transform.rotation
#         return pose

#     # ─────────────────────────────────────────────────────────────────────
#     #  Helper: compute goal in map frame
#     # ─────────────────────────────────────────────────────────────────────
#     def _compute_goal_in_map(self, start_map: PoseStamped) -> PoseStamped | None:
#         """
#         Construct a point 10 m ahead in base_link-local X and transform
#         it into the map frame.

#         Instead of building a PoseStamped in base_link and transforming
#         (which requires the TF tree to still be publishing), we do the
#         trig directly from the start_map yaw.  This is cheaper and
#         deterministic.
#         """
#         yaw = self._yaw_from_quat(start_map.pose.orientation)

#         goal = PoseStamped()
#         goal.header.frame_id = "map"
#         goal.header.stamp    = self.get_clock().now().to_msg()

#         # 10 m in the direction the camera was facing at start
#         goal.pose.position.x = (
#             start_map.pose.position.x
#             + self.FORWARD_DISTANCE_M * math.cos(yaw)
#         )
#         goal.pose.position.y = (
#             start_map.pose.position.y
#             + self.FORWARD_DISTANCE_M * math.sin(yaw)
#         )
#         goal.pose.position.z = 0.0

#         # Keep the same heading
#         goal.pose.orientation = start_map.pose.orientation

#         return goal

#     # ─────────────────────────────────────────────────────────────────────
#     #  Helper: extract yaw from a quaternion
#     # ─────────────────────────────────────────────────────────────────────
#     @staticmethod
#     def _yaw_from_quat(q) -> float:
#         """Convert quaternion → yaw (radians) using the standard formula."""
#         siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
#         cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
#         return math.atan2(siny_cosp, cosy_cosp)

#     # ─────────────────────────────────────────────────────────────────────
#     #  Helper: distance to goal
#     # ─────────────────────────────────────────────────────────────────────
#     def _get_distance_to_goal(self) -> float:
#         if self._active_goal is None:
#             return 999.0
#         try:
#             t: TransformStamped = self._tf_buffer.lookup_transform(
#                 "map", "base_link",
#                 rclpy.time.Time(),
#                 timeout=Duration(seconds=self.TF_TIMEOUT_SEC),
#             )
#         except Exception as exc:
#             self.get_logger().warn(f"Failed to lookup transform for distance check: {exc}")
#             return 999.0

#         dx = t.transform.translation.x - self._active_goal.pose.position.x
#         dy = t.transform.translation.y - self._active_goal.pose.position.y
#         return math.hypot(dx, dy)

#     # ─────────────────────────────────────────────────────────────────────
#     #  Goal result monitor
#     # ─────────────────────────────────────────────────────────────────────
#     def _monitor_callback(self):
#         if not self._navigator.isTaskComplete():
#             feedback = self._navigator.getFeedback()
#             if feedback:
#                 remaining = feedback.distance_remaining
#                 self.get_logger().info(
#                     f"📏  Distance remaining: {remaining:.2f} m"
#                 )
#             return

#         result = self._navigator.getResult()
#         if result == TaskResult.SUCCEEDED:
#             distance = self._get_distance_to_goal()
#             if distance <= goal_tolerance:
#                 self.get_logger().info("🏁  GOAL REACHED — navigation succeeded!")
#                 self._monitor_timer.cancel()
#             else:
#                 self.get_logger().warn(
#                     f"⚠️  False positive detected! Distance is still {distance:.2f} m. "
#                     "Re-sending goal..."
#                 )
#                 self._navigator.goToPose(self._active_goal)
#                 return  # Leave timer active to keep monitoring
#         # elif result == TaskResult.CANCELED:
#         #     self.get_logger().warn("⚠️   Navigation was cancelled.")
#         #     self._monitor_timer.cancel()
#         elif result == TaskResult.FAILED or result == TaskResult.CANCELED:
#             self.get_logger().warn(
#                 "⚠️  Nav2 reported Failure (likely blocked path or stuck). "
#                 "Experiment Mode Active: Holding position and retrying in 5 seconds..."
#             )
#             # Do NOT cancel the monitor timer.
#             # Instead, wait a moment and re-send the active goal to pump the life cycle back up.
#             self._navigator.goToPose(self._active_goal)
#             return
#         else:
#             self.get_logger().warn(f"❓  Unknown result: {result}")
#             self._monitor_timer.cancel()


# # ─────────────────────────────────────────────────────────────────────────────
# #  Entry point
# # ─────────────────────────────────────────────────────────────────────────────
# def main(args=None):
#     rclpy.init(args=args)
#     node = StartupGoalSetter()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         node.get_logger().info("Shutting down startup_goal_setter …")
#     finally:
#         node.destroy_node()
#         rclpy.shutdown()


# if __name__ == "__main__":
#     main()

