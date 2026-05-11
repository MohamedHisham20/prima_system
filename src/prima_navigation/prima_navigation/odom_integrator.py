import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
import tf2_ros
import math

class OdomIntegrator(Node):
    def __init__(self):
        super().__init__('odom_integrator')
        
        # Initial State
        self.x = 2.0
        self.y = 2.0
        self.th = 0.0
        
        # Velocity storage (holonomic: x=forward, y=lateral, th=rotation)
        self.vx = 0.0
        self.vy = 0.0
        self.vth = 0.0
        
        # Time tracking
        self.last_time = self.get_clock().now()
        
        # Subscriber/Publisher
        self.create_subscription(Twist, '/cmd_vel', self.cmd_vel_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        # Timer for integration (30Hz)
        self.timer = self.create_timer(0.033, self.update_position)
        self.get_logger().info("Odometry Integrator Started. Robot is now 'Physical'.")

    def cmd_vel_callback(self, msg):
        self.vx  = msg.linear.x
        self.vy  = msg.linear.y   # holonomic lateral velocity
        self.vth = msg.angular.z

    def update_position(self):
        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds / 1e9
        self.last_time = current_time

        # Integration Math (Euler) – holonomic body → world frame
        # vx is forward (body X), vy is lateral (body Y)
        # Rotation matrix:  world_x = vx*cos(th) - vy*sin(th)
        #                   world_y = vx*sin(th) + vy*cos(th)
        delta_x  = (self.vx * math.cos(self.th) - self.vy * math.sin(self.th)) * dt
        delta_y  = (self.vx * math.sin(self.th) + self.vy * math.cos(self.th)) * dt
        delta_th = self.vth * dt

        self.x  += delta_x
        self.y  += delta_y
        self.th += delta_th

        # Create Quaternion from Yaw
        q = self.euler_to_quaternion(0, 0, self.th)

        # 1. Publish Transform (map -> base_link)
        # Replacing your static transform with a dynamic one
        t = TransformStamped()
        t.header.stamp = current_time.to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        self.tf_broadcaster.sendTransform(t)

        # 2. Publish Odometry Message
        odom = Odometry()
        odom.header.stamp = current_time.to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        odom.twist.twist.linear.x  = self.vx
        odom.twist.twist.linear.y  = self.vy   # holonomic lateral
        odom.twist.twist.angular.z = self.vth
        self.odom_pub.publish(odom)

    def euler_to_quaternion(self, roll, pitch, yaw):
        qx = math.sin(roll/2) * math.cos(pitch/2) * math.cos(yaw/2) - math.cos(roll/2) * math.sin(pitch/2) * math.sin(yaw/2)
        qy = math.cos(roll/2) * math.sin(pitch/2) * math.cos(yaw/2) + math.sin(roll/2) * math.cos(pitch/2) * math.sin(yaw/2)
        qz = math.cos(roll/2) * math.cos(pitch/2) * math.sin(yaw/2) - math.sin(roll/2) * math.sin(pitch/2) * math.cos(yaw/2)
        qw = math.cos(roll/2) * math.cos(pitch/2) * math.cos(yaw/2) + math.sin(roll/2) * math.sin(pitch/2) * math.sin(yaw/2)
        return [qx, qy, qz, qw]

def main(args=None):
    rclpy.init(args=args)
    node = OdomIntegrator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()