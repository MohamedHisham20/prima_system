import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class BionicFeedbackNode(Node):
    def __init__(self):
        super().__init__('bionic_feedback_node')
        
        # Subscribe to Nav2's movement commands
        self.create_subscription(Twist, '/cmd_vel', self.cmd_vel_callback, 10)
        self.get_logger().info("Bionic Feedback Interface Started. Waiting for Nav2 commands...")

    def cmd_vel_callback(self, msg):
        # Extract the speeds Nav2 wants us to move at
        forward_speed = msg.linear.x
        turn_speed = msg.angular.z

        # ---------------------------------------------------------
        # Translate Robot Math into Human Instructions
        # (Later, you can replace these print statements with 
        #  audio cues using a TTS library or haptic motor signals)
        # ---------------------------------------------------------
        
        if turn_speed > 0.3:
            self.get_logger().info("🗣️ AUDIO CUE: 'Turn Left'")
        elif turn_speed < -0.3:
            self.get_logger().info("🗣️ AUDIO CUE: 'Turn Right'")
        elif forward_speed > 0.2:
            self.get_logger().info("🗣️ AUDIO CUE: 'Walk Forward'")
        elif forward_speed < -0.1:
            self.get_logger().info("🗣️ AUDIO CUE: 'Step Backwards'")
        else:
            self.get_logger().info("🗣️ AUDIO CUE: 'Stop'")

def main(args=None):
    rclpy.init(args=args)
    node = BionicFeedbackNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()