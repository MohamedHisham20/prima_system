"""
edge_pipeline.launch.py
────────────────────────────────────────────────────────────────────────────
Package : prima_conventional
Purpose : Launch the conventional (edge-detection) phosphene pipeline.

          Wires together:
            1. OAK-D camera driver   (prima_perception)     — t=0 s
            2. EdgePipelineNode      (prima_conventional)   — t=5 s
            3. PerceptStreamerNode   (prima_translator)     — t=6 s

Usage:
  ros2 launch prima_conventional edge_pipeline.launch.py
  ros2 launch prima_conventional edge_pipeline.launch.py fov_degrees:=25.0
  ros2 launch prima_conventional edge_pipeline.launch.py camera_name:=oak
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:

    # ─── Launch arguments ────────────────────────────────────────────────
    arg_camera_name = DeclareLaunchArgument(
        "camera_name", default_value="oak",
        description="Namespace for the OAK-D driver topics (e.g. oak).",
    )
    arg_fov = DeclareLaunchArgument(
        "fov_degrees", default_value="30.0",
        description="Horizontal/vertical FoV to crop from the RGB frame (degrees).",
    )
    arg_canny1 = DeclareLaunchArgument(
        "canny_thresh1", default_value="170",
        description="Canny lower hysteresis threshold.",
    )
    arg_canny2 = DeclareLaunchArgument(
        "canny_thresh2", default_value="255",
        description="Canny upper hysteresis threshold.",
    )
    arg_dilation = DeclareLaunchArgument(
        "dilation_iterations", default_value="3",
        description="Number of dilation iterations applied to Canny edges.",
    )
    arg_rgb_topic = DeclareLaunchArgument(
        "rgb_topic", default_value="/oak/rgb/image_raw",
        description="RGB image topic published by the camera driver.",
    )

    # ─── Package shares ──────────────────────────────────────────────────
    perception_share = FindPackageShare("prima_perception")
    translator_share = FindPackageShare("prima_translator")

    # =====================================================================
    #  1. Camera (OAK-D driver + SLAM) — immediate
    # =====================================================================
    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [perception_share, "launch", "camera_slam.launch.py"]
            )
        ),
        launch_arguments={
            "camera_name": LaunchConfiguration("camera_name"),
        }.items(),
    )

    # =====================================================================
    #  2. Edge Pipeline Node — delayed 5 s (camera needs to start first)
    #     No heavy GPU model loading — p2p ScoreboardModel builds in ~1 s
    # =====================================================================
    edge_pipeline_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package="prima_conventional",
                executable="edge_pipeline_node",
                name="edge_pipeline_node",
                output="screen",
                parameters=[{
                    "rgb_topic":           LaunchConfiguration("rgb_topic"),
                    "fov_degrees":         LaunchConfiguration("fov_degrees"),
                    "canny_thresh1":       LaunchConfiguration("canny_thresh1"),
                    "canny_thresh2":       LaunchConfiguration("canny_thresh2"),
                    "dilation_iterations": LaunchConfiguration("dilation_iterations"),
                    # OAK-D Pro camera intrinsics at 1280×720 (auto-scaled inside node)
                    "camera.fx":             696.0,
                    "camera.fy":             649.5,
                    "camera.cx":             640.0,
                    "camera.cy":             360.0,
                    "camera.horizontal_fov": 85.2,
                    "camera.vertical_fov":   58.0,
                }],
            ),
            LogInfo(msg="[edge_pipeline.launch] ✅ edge_pipeline_node started (5 s delay)"),
        ],
    )

    # =====================================================================
    #  3. Percept Streamer — delayed 6 s (after edge pipeline starts)
    #     Bridges /phosphene/percept → /phosphene/web_stream for browser
    # =====================================================================
    percept_streamer = TimerAction(
        period=6.0,
        actions=[
            Node(
                package="prima_translator",
                executable="percept_streamer_node",
                name="percept_streamer_node",
                output="screen",
                parameters=[{
                    "stream.scale_factor":  4.0,   # upscale p2p output for viewing
                    "stream.jpeg_quality":  85,
                }],
            ),
            LogInfo(msg="[edge_pipeline.launch] ✅ percept_streamer_node started (6 s delay)"),
        ],
    )

    # ─── Banner ──────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "╔══════════════════════════════════════════════════════════╗\n",
            "║   PRIMA  –  Conventional Edge Pipeline                 ║\n",
            "╠══════════════════════════════════════════════════════════╣\n",
            "║  Camera  : OAK-D Pro (depthai-ros v3)                  ║\n",
            "║  Mode    : RGB → FoV crop → Canny → p2p Scoreboard     ║\n",
            "║  Stream  : http://host:8080/stream?topic=               ║\n",
            "║            /phosphene/web_stream                        ║\n",
            "╚══════════════════════════════════════════════════════════╝\n",
        ]
    )

    # ─── Assemble ────────────────────────────────────────────────────────
    return LaunchDescription([
        arg_camera_name,
        arg_fov,
        arg_canny1,
        arg_canny2,
        arg_dilation,
        arg_rgb_topic,
        banner,
        camera_launch,
        edge_pipeline_node,
        percept_streamer,
    ])
