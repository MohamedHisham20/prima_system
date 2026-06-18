#!/usr/bin/env python3
import os
import json
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import Log
from datetime import datetime

class SystemLogger(Node):
    def __init__(self):
        super().__init__('system_logger')

        # Map integer log levels to strings
        self.level_map = {
            10: 'DEBUG',
            20: 'INFO',
            30: 'WARN',
            40: 'ERROR',
            50: 'FATAL'
        }

        # Ensure the log directory exists
        log_dir = os.path.expanduser('/ros2_ws/src/prima_logs')
        
        os.makedirs(log_dir, exist_ok=True)

        # Create a timestamped file name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file_path = os.path.join(log_dir, f'prima_system_{timestamp}.jsonl')
        
        try:
            self.file = open(self.log_file_path, 'a')
        except Exception as e:
            self.get_logger().error(f"Failed to open log file: {e}")
            raise e

        # Subscribe to /rosout to capture all standard ROS logs
        self.subscription = self.create_subscription(
            Log,
            '/rosout',
            self.rosout_callback,
            100  # QoS profile depth
        )

        # Timer to perform os.fsync periodically (1.0 second) to ensure crash-safety
        self.fsync_timer = self.create_timer(1.0, self.sync_to_disk)

        self.get_logger().info(f"System logger initialized. Writing to {self.log_file_path}")

    def rosout_callback(self, msg: Log):
        # Convert ROS time to a readable format
        sec = msg.stamp.sec
        nanosec = msg.stamp.nanosec
        timestamp_str = f"{sec}.{nanosec:09d}"

        # Get the human-readable severity level
        level_str = self.level_map.get(msg.level, 'UNKNOWN')

        # Build the JSON object
        log_entry = {
            "timestamp": timestamp_str,
            "level": level_str,
            "node_name": msg.name,
            "message": msg.msg,
            "file": msg.file,
            "function": msg.function,
            "line": msg.line
        }

        try:
            # Write as a JSON Line
            self.file.write(json.dumps(log_entry) + '\n')
            # Flush Python's internal buffer to the OS buffer immediately
            self.file.flush()

            # If it's a critical error, force an immediate fsync to ensure we capture it before a potential crash
            if msg.level >= 40:  # ERROR or FATAL
                self.sync_to_disk()

        except Exception as e:
            self.get_logger().error(f"Failed to write to log file: {e}")

    def sync_to_disk(self):
        """Forces the OS to write the file buffer to the physical disk. Crucial for Jetson power-spike safety."""
        if not self.file.closed:
            try:
                os.fsync(self.file.fileno())
            except Exception as e:
                self.get_logger().error(f"Failed to fsync log file: {e}")

    def destroy_node(self):
        """Cleanup upon safe shutdown."""
        if not self.file.closed:
            self.sync_to_disk()
            self.file.close()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = SystemLogger()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"System logger crashed: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
