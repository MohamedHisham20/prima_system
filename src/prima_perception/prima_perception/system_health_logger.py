#!/usr/bin/env python3
"""
system_health_logger.py
────────────────────────────────────────────────────────────────────────────
Package : prima_perception
Purpose : Monitor and log health of the full perception stack:
          - OAK-D Camera topics
          - Isaac ROS Visual SLAM
          - nvblox 3D mapping
          - Nav2-required topics
          
Logs to : /ros2_ws/logs/prima_health_<timestamp>.log
          Console (colored output)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

import time
import os
import logging
from datetime import datetime

from sensor_msgs.msg import Image, CameraInfo, LaserScan, Imu
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_msgs.msg import TFMessage
from nvblox_msgs.msg import Mesh, DistanceMapSlice


# ── Color codes for console output ───────────────────────────────────────────
GREEN  = '\033[92m'
YELLOW = '\033[93m'
RED    = '\033[91m'
CYAN   = '\033[96m'
RESET  = '\033[0m'
BOLD   = '\033[1m'

# ── Topic definitions ─────────────────────────────────────────────────────────
# Format: (topic_name, message_type, qos, critical, description)
MONITORED_TOPICS = [

    # ── Camera Driver ──────────────────────────────────────────────────────────
    ('/oak/left/image_raw',         Image,        'sensor', True,  'Left mono camera'),
    ('/oak/right/image_raw',        Image,        'sensor', True,  'Right mono camera'),
    ('/oak/stereo/image_raw',       Image,        'sensor', True,  'Stereo depth image'),
    ('/oak/stereo/camera_info',     CameraInfo,   'sensor', True,  'Stereo camera info'),
    ('/oak/rgb/image_raw',          Image,        'sensor', False, 'RGB color camera'),
    ('/oak/imu/data',               Imu,          'sensor', False, 'IMU data'),

    # ── Visual SLAM ────────────────────────────────────────────────────────────
    ('/stereo_camera/left/image_mono',  Image,    'sensor', True,  'Left mono converted'),
    ('/stereo_camera/right/image_mono', Image,    'sensor', True,  'Right mono converted'),
    ('/visual_slam/tracking/odometry',  Odometry, 'default',True,  'SLAM odometry'),

    # ── Nav2 Required ──────────────────────────────────────────────────────────
    ('/visual_slam/tracking/odometry', Odometry,  'default',True,  'Odometry for Nav2'),
    ('/scan',                       LaserScan,    'sensor', True,  'LaserScan for Nav2'),
    ('/tf',                         TFMessage,    'default',True,  'TF transforms'),

    # ── nvblox ────────────────────────────────────────────────────────────────
    ('/nvblox_node/mesh',               Mesh,           'default', False, 'nvblox 3D mesh'),
    ('/nvblox_node/static_map_slice',   DistanceMapSlice,'default',True,  'nvblox ESDF slice'),
    ('/nvblox_node/static_occupancy_grid', OccupancyGrid,'default',True,  'nvblox occupancy'),
]

# ── Timeout thresholds ────────────────────────────────────────────────────────
CRITICAL_TIMEOUT_SEC  = 3.0   # critical topics must publish within this
NORMAL_TIMEOUT_SEC    = 5.0   # non-critical topics


class TopicMonitor:
    """Tracks last received time and rate for a single topic."""

    def __init__(self, topic, description, critical):
        self.topic       = topic
        self.description = description
        self.critical    = critical
        self.last_recv   = None
        self.msg_count   = 0
        self.rate_window = []   # timestamps for rate calculation
        self.status      = 'WAITING'

    def on_message(self):
        now = time.time()
        self.last_recv = now
        self.msg_count += 1
        self.rate_window.append(now)
        # Keep only last 10 timestamps for rate calc
        if len(self.rate_window) > 10:
            self.rate_window.pop(0)

    def get_rate(self):
        if len(self.rate_window) < 2:
            return 0.0
        duration = self.rate_window[-1] - self.rate_window[0]
        if duration == 0:
            return 0.0
        return (len(self.rate_window) - 1) / duration

    def get_status(self):
        if self.last_recv is None:
            return 'WAITING'
        elapsed = time.time() - self.last_recv
        timeout = CRITICAL_TIMEOUT_SEC if self.critical else NORMAL_TIMEOUT_SEC
        if elapsed > timeout:
            return 'STALE'
        return 'OK'


class SystemHealthLogger(Node):

    def __init__(self):
        super().__init__('system_health_logger')

        # ── Setup file logging ────────────────────────────────────────────────
        log_dir = '/ros2_ws/logs'
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file  = f'{log_dir}/prima_health_{timestamp}.log'

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('prima_health')
        self.logger.info(f'PRIMA Health Logger started. Log file: {log_file}')

        # ── QoS profiles ──────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )
        default_qos = QoSProfile(depth=10)

        # ── Create monitors and subscribers ───────────────────────────────────
        self.monitors = {}

        for topic, msg_type, qos_str, critical, desc in MONITORED_TOPICS:
            monitor = TopicMonitor(topic, desc, critical)
            self.monitors[topic] = monitor
            qos = sensor_qos if qos_str == 'sensor' else default_qos

            # Closure to capture topic name
            def make_callback(t):
                def callback(msg):
                    self.monitors[t].on_message()
                return callback

            self.create_subscription(msg_type, topic, make_callback(topic), qos)

        # ── Report timer — prints status every 5 seconds ──────────────────────
        self.create_timer(5.0, self.print_status_report)

        # ── Detailed log timer — logs to file every 30 seconds ────────────────
        self.create_timer(30.0, self.log_detailed_report)

        self.start_time = time.time()
        self.get_logger().info('System Health Logger initialized.')

    def print_status_report(self):
        """Prints a colored console status table every 5 seconds."""

        uptime = time.time() - self.start_time
        print(f'\n{BOLD}{CYAN}══════════════════════════════════════════════════{RESET}')
        print(f'{BOLD}{CYAN}  PRIMA System Health Report  |  Uptime: {uptime:.0f}s{RESET}')
        print(f'{BOLD}{CYAN}══════════════════════════════════════════════════{RESET}')

        sections = {
            'CAMERA DRIVER': [t for t in self.monitors if 'oak' in t],
            'VISUAL SLAM':   [t for t in self.monitors if 'slam' in t or 'stereo_camera' in t],
            'NAV2 REQUIRED': ['/odom', '/scan', '/tf'],
            'NVBLOX':        [t for t in self.monitors if 'nvblox' in t],
        }

        all_critical_ok = True

        for section, topics in sections.items():
            print(f'\n  {BOLD}{section}{RESET}')
            for topic in topics:
                if topic not in self.monitors:
                    continue
                m = self.monitors[topic]
                status = m.get_status()
                rate   = m.get_rate()
                count  = m.msg_count

                if status == 'OK':
                    color = GREEN
                    icon  = '✓'
                elif status == 'WAITING':
                    color = YELLOW
                    icon  = '○'
                else:
                    color = RED
                    icon  = '✗'
                    if m.critical:
                        all_critical_ok = False

                crit_tag = '[CRITICAL]' if m.critical else '         '
                print(f'    {color}{icon}{RESET} {crit_tag} {topic:<45} '
                      f'{color}{status:<8}{RESET} '
                      f'{rate:5.1f} Hz  ({count} msgs)')

        if all_critical_ok:
            print(f'\n  {GREEN}{BOLD}► All critical topics OK{RESET}')
        else:
            print(f'\n  {RED}{BOLD}► WARNING: Critical topics are failing!{RESET}')

        print(f'{BOLD}{CYAN}══════════════════════════════════════════════════{RESET}\n')

    def log_detailed_report(self):
        """Writes detailed report to log file every 30 seconds."""

        self.logger.info('=== Detailed Health Report ===')
        all_ok = True

        for topic, monitor in self.monitors.items():
            status = monitor.get_status()
            rate   = monitor.get_rate()

            if status != 'OK' and monitor.critical:
                all_ok = False
                self.logger.error(
                    f'CRITICAL FAILURE | {topic} | {monitor.description} | '
                    f'Status: {status} | Rate: {rate:.1f} Hz | '
                    f'Messages: {monitor.msg_count}'
                )
            else:
                self.logger.info(
                    f'{status:<8} | {topic} | {monitor.description} | '
                    f'Rate: {rate:.1f} Hz | Messages: {monitor.msg_count}'
                )

        if all_ok:
            self.logger.info('All critical topics healthy.')
        else:
            self.logger.error('SYSTEM HEALTH DEGRADED — check topics above.')


def main(args=None):
    rclpy.init(args=args)
    node = SystemHealthLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.logger.info('Health logger shutting down.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()