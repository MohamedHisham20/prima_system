"""
system_deeplab.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_deeplab
Purpose : Dedicated standalone launch file for the PRIMA wearable navigation
          system using DeepLab from boot.

          This file boots exactly like system.launch.py but completely OMITS
          the SLAM and Navigation stacks. It launches the camera directly alongside
          DeepLab to maximise memory and performance on the Jetson.

Usage:
  ros2 launch prima_deeplab system_deeplab.launch.py \
      model_path:=/ros2_ws/src/prima_deeplab/final_deeplabv3_footpath.pth
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:

    # ─── Launch arguments ───────────────────────────────────────────────
    arg_model_path = DeclareLaunchArgument(
        "model_path",
        description="[REQUIRED] Absolute path to the DeepLab .pth weights file.",
    )
    arg_use_rosbridge = DeclareLaunchArgument(
        "use_rosbridge", default_value="false",
        description="Start rosbridge_websocket for the React frontend.",
    )
    arg_camera_name = DeclareLaunchArgument(
        "camera_name", default_value="oak",
        description="Namespace for the OAK-D driver topics.",
    )
    arg_use_yolo = DeclareLaunchArgument(
        "use_yolo", default_value="true",
        description="Launch YOLO detector for object detection.",
    )
    arg_use_pipeline = DeclareLaunchArgument(
        "use_pipeline", default_value="true",
        description="Launch the Phosphene Translator pipeline.",
    )

    # ─── Package shares ─────────────────────────────────────────────────
    perception_share  = FindPackageShare("prima_perception")
    cv_share          = FindPackageShare("prima_cv")
    translator_share  = FindPackageShare("prima_translator")
    depthai_share     = FindPackageShare("depthai_ros_driver_v3")

    oak_params_file = PathJoinSubstitution(
        [perception_share, "config", "oak_params.yaml"]
    )

    # =====================================================================
    #  0. System Logger (immediate, crash-safe log capture)
    # =====================================================================
    system_logger_node = Node(
        package="prima_bringup",
        executable="system_logger",
        name="system_logger",
        output="screen",
    )

    # =====================================================================
    #  1. Camera Driver Only (No SLAM)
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
            "cam_pos_z":    "1.0",
            "cam_roll":     "0.0",
            "cam_pitch":    "0.0",
            "cam_yaw":      "0.0",
            "use_rviz":     "false",
        }.items(),
    )

    # =====================================================================
    #  2. DeepLab Node (Direct start)
    # =====================================================================
    deeplab_node = Node(
        package="prima_deeplab",
        executable="deeplab_node",
        name="prima_deeplab_node",
        output="screen",
        parameters=[{
            "model_path":      LaunchConfiguration("model_path"),
            "rgb_topic":       "/oak/rgb/image_raw",
            "input_size":      256,
            "publish_rate_hz": 10.0,
        }],
    )

    # =====================================================================
    #  3. Rosbridge (optional, for React/VR team)
    # =====================================================================
    rosbridge_node = Node(
        condition=IfCondition(LaunchConfiguration("use_rosbridge")),
        package="rosbridge_server",
        executable="rosbridge_websocket",
        name="rosbridge_websocket",
        output="screen",
        parameters=[{"port": 9090}],
    )

    # =====================================================================
    #  4. YOLO Detector (optional, delayed 10 s)
    # =====================================================================
    yolo_launch = TimerAction(
        period=10.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [cv_share, "launch", "yolo_detector.launch.py"]
                    )
                ),
                condition=IfCondition(LaunchConfiguration("use_yolo")),
                launch_arguments={
                    "camera_name": LaunchConfiguration("camera_name"),
                }.items(),
            ),
            LogInfo(msg="[system_deeplab] ✅ yolo_detector loaded (10s delay)"),
        ],
    )

    # =====================================================================
    #  5. Phosphene Translator Pipeline (delayed 15 s)
    # =====================================================================
    pipeline_launch = TimerAction(
        period=15.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [translator_share, "launch", "pipeline.launch.py"]
                    )
                ),
                condition=IfCondition(LaunchConfiguration("use_pipeline")),
            ),
            LogInfo(msg="[system_deeplab] ✅ pipeline.launch.py loaded (15s delay)"),
        ],
    )

    # ─── Banner ─────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "╔══════════════════════════════════════════════════════════╗\n",
            "║   PRIMA  –  DeepLab Dedicated Boot Mode                  ║\n",
            "╠══════════════════════════════════════════════════════════╣\n",
            "║  Camera  : OAK-D Pro (depthai-ros v3)                  ║\n",
            "║  SLAM    : DISABLED                                    ║\n",
            "║  Mapping : DISABLED                                    ║\n",
            "║  Nav2    : DISABLED                                    ║\n",
            "║  Vision  : DeepLabV3 (freepath_centerline)             ║\n",
            "║  Pipeline: prima_translator (delayed 15s)              ║\n",
            "╚══════════════════════════════════════════════════════════╝\n",
        ]
    )

    # ─── Assemble ───────────────────────────────────────────────────────
    return LaunchDescription([
        arg_model_path,
        arg_use_rosbridge,
        arg_camera_name,
        arg_use_yolo,
        arg_use_pipeline,
        banner,
        system_logger_node,
        camera_launch,
        deeplab_node,
        rosbridge_node,
        yolo_launch,
        pipeline_launch,
    ])
