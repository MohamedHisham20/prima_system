"""
startup_goal_setter.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_navigation
Purpose : One-shot node that waits for SLAM to initialise, then sends a
          navigation goal exactly 10.0 m in front of the starting position.

Lifecycle
─────────
  1. Spin in a 1 Hz timer until the TF  map → base_link  is available.
  2. Snapshot the current base_link pose as the "start" pose.
  3. Construct a point 10 m forward in the base_link frame.
  4. Transform that point into the *map* frame.
  5. Submit the goal to the Nav2 NavigateToPose action server via
     nav2_simple_commander.
  6. Log the absolute map-frame coordinates and shut down the timer.

The node stays alive to monitor goal feedback / result but the 10 m target
is only computed and sent ONCE per execution.
"""

from __future__ import annotations

import math
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

# TF2
import tf2_ros
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import tf2_geometry_msgs  # registers PoseStamped transform  # noqa: F401
# Messages
# pyrefly: ignore [missing-import]
from geometry_msgs.msg import PoseStamped, TransformStamped
from std_msgs.msg import Float64
# Nav2
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

goal_tolerance = 0.25

class StartupGoalSetter(Node):
    """Wait for SLAM, then send a 10 m forward goal exactly once."""

    # ── tunables ────────────────────────────────────────────────────────
    FORWARD_DISTANCE_M = 1.0  # metres ahead in base_link X-axis
    TF_TIMEOUT_SEC     = 5.0         # per-lookup timeout
    POLL_PERIOD_SEC    = 1.0         # how often we check for the TF

    def __init__(self):
        print("[startup_goal_setter] __init__ ENTRY", flush=True)
        super().__init__("startup_goal_setter")
        self.get_logger().info(
            "═══════════════════════════════════════════════════════════"
        )
        self.get_logger().info(
            "  startup_goal_setter initialised – waiting for SLAM TF …"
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
        self._goal_sent = False
        self._active_goal = None

        # ── Polling timer ───────────────────────────────────────────────
        self._poll_timer = self.create_timer(
            self.POLL_PERIOD_SEC,
            self._poll_tf_callback,
        )

        self._dist_pub = self.create_publisher(Float64, '/initial_distance', 10)
        self._initial_dist_published = False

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

        # 2. Snapshot the current base_link pose ────────────────────────
        start_pose = self._snapshot_start_pose()
        if start_pose is None:
            return  # will retry next tick

        # ── Lazy-init Nav2 commander (must happen AFTER spin starts) ───
        if self._navigator is None:
            self.get_logger().info("🔧  Creating BasicNavigator …")
            self._navigator = BasicNavigator()
            self.get_logger().info("✅  BasicNavigator ready.")

        self.get_logger().info(
            f"📍  Start pose in map frame: "
            f"x={start_pose.pose.position.x:.3f}  "
            f"y={start_pose.pose.position.y:.3f}  "
            f"yaw={self._yaw_from_quat(start_pose.pose.orientation):.3f} rad"
        )

        # 3. Compute the 10 m forward point in base_link, then
        #    transform into map ──────────────────────────────────────────
        goal_map = self._compute_goal_in_map(start_pose)
        if goal_map is None:
            return

        self.get_logger().info(
            "════════════════════════════════════════════════════════════"
        )
        self.get_logger().info(
            f"🎯 {self.FORWARD_DISTANCE_M}m GOAL pinned to map at: "
            f"x={goal_map.pose.position.x:.3f}  "
            f"y={goal_map.pose.position.y:.3f}"
        )
        self.get_logger().info(
            "════════════════════════════════════════════════════════════"
        )

        # 4. Wait for Nav2 to be ready ──────────────────────────────────
        self.get_logger().info("⏳  Waiting for Nav2 to become active …")
        self._navigator.waitUntilNav2Active(localizer='bt_navigator')
        self.get_logger().info("✅  Nav2 stack is active!")

        # 5. Send the goal ──────────────────────────────────────────────
        self._active_goal = goal_map
        self._navigator.goToPose(self._active_goal)
        self._goal_sent = True
        self._poll_timer.cancel()
        self.get_logger().info("🚀  Navigation goal sent! Walk towards it.")

        # 6. Monitor result asynchronously ──────────────────────────────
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
        Construct a point 10 m ahead in base_link-local X and transform
        it into the map frame.

        Instead of building a PoseStamped in base_link and transforming
        (which requires the TF tree to still be publishing), we do the
        trig directly from the start_map yaw.  This is cheaper and
        deterministic.
        """
        yaw = self._yaw_from_quat(start_map.pose.orientation)

        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp    = self.get_clock().now().to_msg()

        # 10 m in the direction the camera was facing at start
        goal.pose.position.x = (
            start_map.pose.position.x
            + self.FORWARD_DISTANCE_M * math.cos(yaw)
        )
        goal.pose.position.y = (
            start_map.pose.position.y
            + self.FORWARD_DISTANCE_M * math.sin(yaw)
        )
        goal.pose.position.z = 0.0

        # Keep the same heading
        goal.pose.orientation = start_map.pose.orientation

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
            self.get_logger().warn(f"Failed to lookup transform for distance check: {exc}")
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
                
                # Publish the initial distance exactly once
                if not self._initial_dist_published:
                    dist_msg = Float64()
                    dist_msg.data = float(remaining)
                    self._dist_pub.publish(dist_msg)
                    self._initial_dist_published = True
                    self.get_logger().info(f"📡 Broadcasted initial distance to recorder: {remaining:.2f} m")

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
        elif result == TaskResult.CANCELED:
            self.get_logger().warn("⚠️   Navigation was cancelled.")
            self._monitor_timer.cancel()
        elif result == TaskResult.FAILED:
            self.get_logger().error("❌  Navigation FAILED.")
            self._monitor_timer.cancel()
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
