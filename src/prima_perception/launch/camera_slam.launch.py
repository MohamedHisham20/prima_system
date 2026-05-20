"""
camera_slam.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_perception
Purpose : Launch the OAK-D Pro camera driver (depthai-ros v3), RTAB-Map
          visual odometry, RTAB-Map SLAM, and depthimage_to_laserscan.

Produces the TF tree:
  map → odom → base_link → oak → oak_rgb_camera_optical_frame …

Publishes:
  /map               (nav_msgs/OccupancyGrid)
  /odom              (nav_msgs/Odometry)
  /scan              (sensor_msgs/LaserScan)
  /oak/rgb/image_raw (sensor_msgs/Image)
  /oak/stereo/*      (sensor_msgs/Image, CameraInfo)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:

    # ─── Shares ─────────────────────────────────────────────────────────
    perception_share = FindPackageShare("prima_perception")
    depthai_share    = FindPackageShare("depthai_ros_driver_v3")

    oak_params_file = PathJoinSubstitution(
        [perception_share, "config", "oak_params.yaml"]
    )

    # ─── Arguments ──────────────────────────────────────────────────────
    arg_camera_name = DeclareLaunchArgument(
        "camera_name", default_value="oak",
        description="Namespace for OAK-D driver topics.",
    )

    # =====================================================================
    #  1. OAK-D Pro Camera (rgbd_pcl pipeline)
    # =====================================================================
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
    #  2. RTAB-Map Visual Odometry (RGB-D)
    # =====================================================================
    rtabmap_odom = Node(
        package="rtabmap_odom",
        executable="rgbd_odometry",
        name="rgbd_odometry",
        output="screen",
        parameters=[{
            "frame_id":          "base_link",
            "odom_frame_id":     "odom",
            "publish_tf":        True,
            "wait_for_transform": 0.2,
            "approx_sync":       True,
            "subscribe_rgbd":    False,

            # Visual odometry tuning (lightweight for laptop)
            "Odom/Strategy":      "0",       # Frame-to-Map
            "Vis/EstimationType": "1",       # PnP
            "Vis/FeatureType":    "8",       # ORB (fast)
            "Reg/Force3DoF":      "true",    # 2D navigation constraint

            # Low-texture environment fix: relax inlier requirements
            # Default Vis/MinInliers=20 was unreachable (scene only gives 3-12 matches)
            "Vis/MinInliers":     "5",       # was 20 — minimum to accept a keyframe
            "Vis/MaxFeatures":    "1000",    # extract more candidates to find more matches
            "OdomF2M/MaxSize":    "2000",    # larger local map for feature-sparse scenes
        }],
        remappings=[
            ("rgb/image",       "/oak/rgb/image_raw"),
            ("rgb/camera_info", "/oak/rgb/camera_info"),
            ("depth/image",     "/oak/stereo/image_raw"),
        ],
    )

    # =====================================================================
    #  3. RTAB-Map SLAM (publishes /map and map → odom TF)
    # =====================================================================
    rtabmap_slam = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap",
        output="screen",
        parameters=[{
            "frame_id":            "base_link",
            "odom_frame_id":       "odom",
            "map_frame_id":        "map",
            "publish_tf":          True,
            "subscribe_depth":     True,
            "subscribe_rgb":       True,
            "subscribe_odom_info": False,
            "approx_sync":         True,
            "queue_size":          10,

            # Fresh map every session
            "Rtabmap/DetectionRate":      "1.0",
            "Mem/NotLinkedNodesKept":     "false",

            # Mapping tuning
            "RGBD/LinearUpdate":          "0.1",
            "RGBD/AngularUpdate":         "0.1",
            "RGBD/OptimizeFromGraphEnd":  "false",
            "Reg/Force3DoF":              "true",

            # Grid map (2D occupancy for Nav2)
            "Grid/FromDepth":             "true",
            "Grid/RangeMax":              "5.0",
            "Grid/MaxObstacleHeight":     "2.0",
            "Grid/MinGroundHeight":       "0.0",
            "Grid/MaxGroundHeight":       "0.05",
        }],
        remappings=[
            ("rgb/image",       "/oak/rgb/image_raw"),
            ("rgb/camera_info", "/oak/rgb/camera_info"),
            ("depth/image",     "/oak/stereo/image_raw"),
            ("odom",            "/odom"),
        ],
        arguments=["--delete_db_on_start"],
    )

    # =====================================================================
    #  4. Depth Image → LaserScan Converter
    # =====================================================================
    depth_to_laserscan = Node(
        package="depthimage_to_laserscan",
        executable="depthimage_to_laserscan_node",
        name="depthimage_to_laserscan",
        output="screen",
        parameters=[{
            "output_frame": "oak_right_camera_optical_frame",
            "scan_height":  10,
            "range_min":    0.35,
            "range_max":    8.0,
        }],
        remappings=[
            ("depth",             "/oak/stereo/image_raw"),
            ("depth_camera_info", "/oak/stereo/camera_info"),
            ("scan",              "/scan"),
        ],
    )

    # ─── Assemble (staggered start for stability) ───────────────────────
    return LaunchDescription([
        arg_camera_name,

        # Camera immediately
        camera_launch,

        # Visual odometry (3 s delay — must start before depth_to_laserscan
        # so that the oak_right_camera_optical_frame TF is in the buffer
        # before /scan messages are stamped with it)
        TimerAction(period=3.0, actions=[rtabmap_odom]),

        # Depth → LaserScan (5 s delay — starts after rtabmap_odom has had
        # ~2 s to publish the TF chain; prevents "timestamp earlier than
        # transform cache" drops in the local costmap message filter)
        TimerAction(period=5.0, actions=[depth_to_laserscan]),

        # SLAM mapper (7 s delay)
        TimerAction(period=7.0, actions=[rtabmap_slam]),
    ])
