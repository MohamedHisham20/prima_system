#!/usr/bin/env python3
"""
file actual_path_recorder.py
=======================
Subscribes to /odom (nav_msgs/Odometry) and streams the robot's actual
executed trajectory directly to a beautifully formatted JSON file without
accumulating memory.

Usage:
    ros2 run prima_navigation actual_path_recorder
"""

import json
import math
import os
import threading
from datetime import datetime, timezone

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    QoSReliabilityPolicy,
    QoSHistoryPolicy,
    qos_profile_sensor_data,
)
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64

class ActualPathRecorder(Node):
    NODE_NAME = "actual_path_recorder"
    DEFAULT_OUTPUT_DIR = "/ros2_ws/src/prima_navigation/prima_trajectories"
    DEFAULT_MIN_DIST = 0.05
    # How many seconds of silence before the watchdog warns
    WATCHDOG_PERIOD_S = 5.0

    def __init__(self) -> None:
        super().__init__(self.NODE_NAME)

        # ── Parameters ──────────────────────────────────────────────────────
        self.declare_parameter("output_dir", self.DEFAULT_OUTPUT_DIR)
        self.declare_parameter("min_distance", self.DEFAULT_MIN_DIST)
        self.declare_parameter("odom_topic", "/visual_slam/tracking/odometry")

        self._output_dir = (
            self.get_parameter("output_dir").get_parameter_value().string_value
        )
        self._min_dist = (
            self.get_parameter("min_distance").get_parameter_value().double_value
        )
        self._odom_topic = (
            self.get_parameter("odom_topic").get_parameter_value().string_value
        )

        os.makedirs(self._output_dir, exist_ok=True)

        # ── File Initialization ──────────────────────────────────────────────
        self._session_start = datetime.now(timezone.utc)
        self._filename = os.path.join(
            self._output_dir,
            f"trajectory_{self._session_start.strftime('%Y%m%d_%H%M%S')}.json",
        )

        self._last_x: float | None = None
        self._last_y: float | None = None
        self._msg_count: int = 0          # points actually written
        self._raw_cb_count: int = 0       # every callback invocation
        self._save_lock = threading.Lock()
        self._last_msg_time: float = self.get_clock().now().nanoseconds * 1e-9

        # ── New: Buffering and Header State ──────────────────────────────────
        self._header_written = False
        self._odom_buffer = []
        self._initial_dist: float | None = None

        # Subscriber to grab the initial distance from the goal setter
        self._dist_sub = self.create_subscription(
            Float64,
            "/initial_distance",
            self._distance_callback,
            10
        )
        # Write the opening brackets and metadata
        self._write_header()

        # ── QoS & Subscriber ─────────────────────────────────────────────────
        # Use the built-in sensor_data QoS profile (BEST_EFFORT + VOLATILE).
        # This matches most odometry publishers (e.g. robot_localization,
        # slam_toolbox, OAK-D DepthAI driver).  If your publisher is RELIABLE,
        # a BEST_EFFORT subscriber will still receive messages; the reverse is
        # NOT true — a RELIABLE subscriber silently gets nothing from a
        # BEST_EFFORT publisher.
        self._sub = self.create_subscription(
            Odometry,
            self._odom_topic,
            self._odom_callback,
            qos_profile_sensor_data,   # BEST_EFFORT, depth=10
        )

        # ── Watchdog timer ───────────────────────────────────────────────────
        # Fires every WATCHDOG_PERIOD_S seconds and warns loudly if no odom
        # message has arrived yet — helps diagnose topic name / QoS problems.
        self._watchdog = self.create_timer(
            self.WATCHDOG_PERIOD_S, self._watchdog_cb
        )

        self.get_logger().info(
            f"[{self.NODE_NAME}] Recording started.\n"
            f"  Output file  : {self._filename}\n"
            f"  Odom topic   : {self._odom_topic}\n"
            f"  Min distance : {self._min_dist} m\n"
            f"  QoS profile  : BEST_EFFORT (sensor_data)\n"
            f"  Watchdog     : every {self.WATCHDOG_PERIOD_S} s"
        )
    

    # ── Header ───────────────────────────────────────────────────────────────

    def _write_header(self) -> None:
        """Writes the top half of the pretty JSON file."""
        header_data = {
            "metadata": {
                "dataset": "AfterDawn — actual executed trajectory",
                "node": self.NODE_NAME,
                "start_time": self._session_start.isoformat(),
                "odom_topic": self._odom_topic,
                "min_distance_filter_m": self._min_dist,
                "initial_distance_to_goal_m": self._initial_dist
            }
        }

        # Dump to string, then remove the final closing brace to insert our array
        header_str = json.dumps(header_data, indent=2)
        header_str = header_str.rsplit("\n}", 1)[0]

        with open(self._filename, "w", encoding="utf-8") as f:
            f.write(header_str + ',\n  "trajectory": [\n')

        self._header_written = True
        self.get_logger().info(
            f"[{self.NODE_NAME}] Trajectory file created: {self._filename}"
        )

    # ── Watchdog ─────────────────────────────────────────────────────────────

    def _watchdog_cb(self) -> None:
        """Periodically checks that odom messages are actually arriving."""
        now = self.get_clock().now().nanoseconds * 1e-9
        elapsed = now - self._last_msg_time

        if self._raw_cb_count == 0:
            self.get_logger().warn(
                f"[{self.NODE_NAME}] WATCHDOG — No odom messages received yet "
                f"after {elapsed:.1f} s!\n"
                f"  Check that '{self._odom_topic}' is being published:\n"
                f"    ros2 topic echo {self._odom_topic}\n"
                f"    ros2 topic info {self._odom_topic} --verbose\n"
                f"  If the topic exists but uses a different QoS, adjust the\n"
                f"  subscriber or pass --ros-args -p odom_topic:=<correct_topic>."
            )
        elif elapsed > self.WATCHDOG_PERIOD_S * 2:
            self.get_logger().warn(
                f"[{self.NODE_NAME}] WATCHDOG — Last odom message was "
                f"{elapsed:.1f} s ago (total received: {self._raw_cb_count}, "
                f"written: {self._msg_count})."
            )
        else:
            self.get_logger().debug(
                f"[{self.NODE_NAME}] WATCHDOG OK — "
                f"received={self._raw_cb_count}, written={self._msg_count}, "
                f"last_msg={elapsed:.2f} s ago."
            )


    # ── distance callback ─────────────────────────────────────────────────────────
    def _distance_callback(self, msg: Float64) -> None:
        """Triggered when the goal setter calculates the first remaining distance."""
        with self._save_lock:
            if not self._header_written:
                self._initial_dist = msg.data
                self.get_logger().info(f"[{self.NODE_NAME}] 📡 Received initial distance: {self._initial_dist:.2f} m")
                
                self._write_header()
                self._flush_buffer()

    # ── buffer flush ─────────────────────────────────────────────────────────
    def _flush_buffer(self) -> None:
        """Writes any odom points that arrived before the header was ready."""
        if not self._odom_buffer:
            return
            
        try:
            with open(self._filename, "a", encoding="utf-8") as f:
                for pt in self._odom_buffer:
                    if self._msg_count > 0:
                        f.write(",\n")
                    f.write(pt)
                    self._msg_count += 1
            self.get_logger().info(f"[{self.NODE_NAME}] Flushed {len(self._odom_buffer)} buffered points to disk.")
            self._odom_buffer.clear()
        except OSError as exc:
            self.get_logger().error(f"[{self.NODE_NAME}] Failed to flush buffer: {exc}")

    # ── Odom callback ─────────────────────────────────────────────────────────

    def _odom_callback(self, msg: Odometry) -> None:
        """Filter, format, and instantly append each point to the file."""
        self._raw_cb_count += 1
        self._last_msg_time = self.get_clock().now().nanoseconds * 1e-9

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # ── Verbose first-10 logging (helps confirm messages are arriving) ──
        if self._raw_cb_count <= 10:
            self.get_logger().info(
                f"[{self.NODE_NAME}] CB#{self._raw_cb_count} "
                f"raw odom → x={x:.4f}, y={y:.4f}  "
                f"(last_x={self._last_x}, last_y={self._last_y})"
            )

        # ── Distance filter ──────────────────────────────────────────────────
        if self._last_x is not None:
            dist = math.hypot(x - self._last_x, y - self._last_y)
            if dist < self._min_dist:
                if self._raw_cb_count <= 10:
                    self.get_logger().debug(
                        f"[{self.NODE_NAME}] CB#{self._raw_cb_count} "
                        f"DROPPED by distance filter (dist={dist:.4f} m < "
                        f"{self._min_dist} m)"
                    )
                return

        # ── Timestamp ────────────────────────────────────────────────────────
        if msg.header.stamp.sec != 0:
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        else:
            # Header stamp not set — fall back to wall clock
            t = self.get_clock().now().nanoseconds * 1e-9
            if self._raw_cb_count <= 3:
                self.get_logger().warn(
                    f"[{self.NODE_NAME}] CB#{self._raw_cb_count} "
                    "header.stamp is zero — using wall clock as fallback."
                )

        point_data = {
            "t": round(t, 6),
            "x": round(x, 6),
            "y": round(y, 6),
        }

        # Pretty-print the single point indented inside the array
        point_str = json.dumps(point_data, indent=2)
        indented_point = "    " + point_str.replace("\n", "\n    ")

        # ── Atomic file append ───────────────────────────────────────────────
        try:
            with self._save_lock:
                self._last_x, self._last_y = x, y
                
                if not self._header_written:
                    # Buffer points until we get the goal distance
                    self._odom_buffer.append(indented_point)
                else:
                    # Write straight to file
                    with open(self._filename, "a", encoding="utf-8") as f:
                        if self._msg_count > 0:
                            f.write(",\n")
                        f.write(indented_point)
                    self._msg_count += 1
        except OSError as exc:
            self.get_logger().error(
                f"[{self.NODE_NAME}] Failed to write point #{self._msg_count + 1}: {exc}"
            )
            return

        # ── Progress log ─────────────────────────────────────────────────────
        if self._msg_count == 1:
            self.get_logger().info(
                f"[{self.NODE_NAME}] ✓ First point saved! "
                f"x={x:.4f}, y={y:.4f}"
            )
        elif self._msg_count % 50 == 0:
            self.get_logger().info(
                f"[{self.NODE_NAME}] {self._msg_count} points saved."
            )

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def destroy_node(self) -> None:
        """Safely closes the JSON array when the node is killed."""
        try:
            with self._save_lock:
                # Fallback: if node is killed before goal is ever sent
                if not self._header_written:
                    self.get_logger().warn(f"[{self.NODE_NAME}] Shutting down before receiving goal distance. Writing header anyway.")
                    self._write_header()
                    self._flush_buffer()

                with open(self._filename, "a", encoding="utf-8") as f:
                    f.write("\n  ]\n}\n")
                    
            self.get_logger().info(
                f"[{self.NODE_NAME}] File closed. Total points saved: {self._msg_count}"
            )
        except Exception as e:
            self.get_logger().error(f"Failed to close JSON: {e}")

        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ActualPathRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt received — shutting down.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()