"""
camera_slam.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_perception
Purpose : Launch the OAK-D Pro camera driver, Isaac ROS Visual SLAM (cuVSLAM), 
          and depthimage_to_laserscan with format conversion for color sensors.

Produces the TF tree:
  map → odom → base_link → oak → ... optical frames

Publishes:
  /odom              (nav_msgs/Odometry)
  /scan              (sensor_msgs/LaserScan)
  /oak/stereo/* (sensor_msgs/Image, CameraInfo)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node, ComposableNodeContainer
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare

from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description() -> LaunchDescription:

    # ─── Shares ─────────────────────────────────────────────────────────
    perception_share = FindPackageShare("prima_perception")
    depthai_share    = FindPackageShare("depthai_ros_driver_v3")

    oak_params_file = PathJoinSubstitution(
        [perception_share, "config", "oak_params.yaml"]
    )

    nvblox_params_file = PathJoinSubstitution(
        [perception_share, "config", "nvblox_params.yaml"]
    )

    # ─── Arguments ──────────────────────────────────────────────────────
    arg_camera_name = DeclareLaunchArgument(
        "camera_name", default_value="oak",
        description="Namespace for OAK-D driver topics.",
    )

    # =====================================================================
    #  1. OAK-D Pro Camera (rgbd_pcl pipeline + stereo tracking streams)
    # =====================================================================
    # Note: parent_frame is set to base_link, establishing our robot's core tf
    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [depthai_share, "launch", "rgbd_pcl.launch.py"]
            )
        ),
        launch_arguments={
            "name":         LaunchConfiguration("camera_name"),
            "params_file":  oak_params_file,
            "parent_frame": "base_link",
            #we may need to edit later by the physical offset of the OAK-D from the subject's base frame origin
            "cam_pos_x":    "0.0",
            "cam_pos_y":    "0.0",
            "cam_pos_z":    "0.0",
            "cam_roll":     "0.0",
            "cam_pitch":    "0.0",
            "cam_yaw":      "0.0",
            "use_rviz":     "false",
        }.items(),
    )

    # =====================================================================
    #  2. NVIDIA Isaac ROS Visual SLAM (with Image Format Converters)
    # =====================================================================
    
    # Left Camera Converter (camera publishes mono at bgr8 -> cuVSLAM needs mono8)
    left_format_converter = ComposableNode(
        package='isaac_ros_image_proc',
        plugin='nvidia::isaac_ros::image_proc::ImageFormatConverterNode',
        name='left_image_format_converter',
        parameters=[{'encoding_desired': 'mono8'}],
        remappings=[
            ('image_raw', '/oak/left/image_raw'),
            ('image', '/stereo_camera/left/image_mono')
        ]
    )

    # Right Camera Converter (bgr8 -> mono8)
    right_format_converter = ComposableNode(
        package='isaac_ros_image_proc',
        plugin='nvidia::isaac_ros::image_proc::ImageFormatConverterNode',
        name='right_image_format_converter',
        parameters=[{'encoding_desired': 'mono8'}],
        remappings=[
            ('image_raw', '/oak/right/image_raw'),
            ('image', '/stereo_camera/right/image_mono')
        ]
    )

    # Not essential, but added for color usage with nvblox
    rgb_format_converter = ComposableNode(
        package='isaac_ros_image_proc',
        plugin='nvidia::isaac_ros::image_proc::ImageFormatConverterNode',
        name='rgb_image_format_converter',
        parameters=[{'encoding_desired': 'rgb8'}],
        remappings=[
            ('image_raw', '/oak/rgb/image_raw'),
            ('image',     '/oak/rgb/image_rgb8')
        ]
    )

    # Maps the CONVERTED left/right streams to cuVSLAM.
    visual_slam_node = ComposableNode(
        name='visual_slam_node',
        package='isaac_ros_visual_slam',
        plugin='nvidia::isaac_ros::visual_slam::VisualSlamNode',
        remappings=[
            ('visual_slam/image_0', '/stereo_camera/left/image_mono'),
            ('visual_slam/camera_info_0', '/oak/left/camera_info'),
            ('visual_slam/image_1', '/stereo_camera/right/image_mono'),
            ('visual_slam/camera_info_1', '/oak/right/camera_info'),
            ('visual_slam/imu', '/oak/imu/data'),
        ],
        parameters=[{
            'enable_imu_fusion': False,      # Set to True later when IMU is synced
            'imu_frame': 'oak_imu_frame',
            'base_frame': 'base_link',       # Match the parent_frame of the camera
            'odom_frame': 'odom',
            'map_frame': 'map',
            'enable_slam': True,             # Enables loop closure and map->odom TF
            'publish_odom_to_base_tf': True,
            'publish_map_to_odom_tf': True,
            'enable_landmarks_view': True,
            'enable_observations_view': True,
            'image_jitter_threshold_ms': 200.0,
        }]
    )

    # Group all Isaac ROS nodes into one high-efficiency container
    visual_slam_container = ComposableNodeContainer(
        name='visual_slam_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container',
        composable_node_descriptions=[
            left_format_converter,
            right_format_converter,
            visual_slam_node
        ],
        output='screen'
    )

    # =====================================================================
    #  4. nvblox — 3D Mapping and ESDF Generation
    # =====================================================================

    nvblox_node = Node(
        package='nvblox_ros',
        executable='nvblox_node',
        name='nvblox_node',
        output='screen',
        parameters=[nvblox_params_file],
        remappings=[
            ('camera_0/depth/image',       '/oak/stereo/image_raw'),
            ('camera_0/depth/camera_info', '/oak/stereo/camera_info'),
            ('camera_0/color/image',       '/oak/rgb/image_rgb8'),
            ('camera_0/color/camera_info', '/oak/rgb/camera_info'),
            # Pose from cuVSLAM
            ('pose', '/visual_slam/tracking/odometry'),
        ]
    )


    # =====================================================================
    #  3. Depth Image → LaserScan Converter
    # =====================================================================
    # Used for Nav2 local obstacle avoidance
    # depth_to_laserscan = Node(
    #     package="depthimage_to_laserscan",
    #     executable="depthimage_to_laserscan_node",
    #     name="depthimage_to_laserscan",
    #     output="screen",
    #     parameters=[{
    #         "output_frame": "oak_right_camera_optical_frame",
    #         "scan_height":  10,
    #         "range_min":    0.35,
    #         "range_max":    8.0,
    #     }],
    #     remappings=[
    #         ("depth",             "/oak/stereo/image_raw"),
    #         ("depth_camera_info", "/oak/stereo/camera_info"),
    #         ("scan",              "/scan"),
    #     ],
    # )

    health_logger = Node(
        package='prima_perception',
        executable='system_health_logger',
        name='system_health_logger',
        output='screen',
    )


    # ─── Assemble (staggered start for stability) ───────────────────────
    return LaunchDescription([
        arg_camera_name,

        # 1. Start the camera immediately
        camera_launch,

        # # 2. Start Laserscan (3s delay to ensure depth stream is up)
        # TimerAction(period=3.0, actions=[depth_to_laserscan]),

        # 3. Start Isaac SLAM engine (3s delay to ensure tracking streams are up)
        TimerAction(period=3.0, actions=[visual_slam_container]),

        #4. Start nvblox (8s delay to ensure SLAM is up)
        TimerAction(period=8.0, actions=[nvblox_node]), 

        #5. Start health logger
        TimerAction(period=10.0, actions=[health_logger]),
    ])