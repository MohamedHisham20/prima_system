"""
pipeline.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_translator
Purpose : Launch the full phosphene pipeline for the real PRIMA robot.

          Startup sequence (staggered for stability):
            t = 0 s : pipeline_node     (subscribes to /yolo/detections,
                                         /plan, /oak/stereo/image_raw)
            t = 1 s : percept_streamer_node  (bridges /phosphene/percept
                                              → MJPEG for web_video_server)

          Required upstream nodes (started by prima_bringup/system.launch.py):
            prima_perception   → /oak/stereo/image_raw  (depth, 16UC1)
            prima_cv           → /yolo/detections       (JSON String)
            prima_navigation   → /plan                  (nav_msgs/Path)

Usage:
  # From the full bringup (preferred — 15 s delay built in):
  ros2 launch prima_bringup system.launch.py use_pipeline:=true

  # Standalone (upstream nodes must already be running):
  ros2 launch prima_translator pipeline.launch.py

  # Disable the web streamer:
  ros2 launch prima_translator pipeline.launch.py use_streamer:=false

  # Quick parameter tuning example:
  ros2 launch prima_translator pipeline.launch.py \\
      path_scale_px_per_m:=100.0 \\
      painter_flashing:=true
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:

    # ── Arguments ─────────────────────────────────────────────────────────────
    arg_use_streamer = DeclareLaunchArgument(
        "use_streamer",
        default_value="true",
        description=(
            "If true, launch percept_streamer_node which serves "
            "/phosphene/percept as an MJPEG stream via web_video_server "
            "at http://<host>:8080/stream?topic=/phosphene/web_stream"
        ),
    )
    arg_path_scale = DeclareLaunchArgument(
        "path_scale_px_per_m",
        default_value="80.0",
        description=(
            "Metres → pixels scale for the Nav2 path projection. "
            "Increase if the freepath ball is always off-screen; "
            "decrease if it never moves."
        ),
    )
    arg_painter_flashing = DeclareLaunchArgument(
        "painter_flashing",
        default_value="false",
        description="Flash the freepath ball on/off each cycle.",
    )

    # ── 1. Phosphene Pipeline Node ─────────────────────────────────────────────
    #    Subscribes to real robot topics:
    #      /yolo/detections  (std_msgs/String JSON from prima_cv)
    #      /plan             (nav_msgs/Path from Nav2, map frame metres)
    #      /oak/stereo/image_raw (sensor_msgs/Image depth from OAK-D)
    pipeline_node = Node(
        package="prima_translator",
        executable="pipeline_node",
        name="phosphene_pipeline_node",
        output="screen",
        parameters=[{
            "painter.padding":       True,
            "painter.flashing":      LaunchConfiguration("painter_flashing"),
            "painter.flash_period":  30,
            "path_scale_px_per_m":   LaunchConfiguration("path_scale_px_per_m"),
        }],
    )

    # ── 2. Percept Streamer (optional, delayed 1 s) ────────────────────────────
    #    Bridges /phosphene/percept (mono8) → CompressedImage + raw BGR8
    #    for web_video_server and rviz2.
    percept_streamer = TimerAction(
        period=1.0,
        actions=[
            Node(
                condition=IfCondition(LaunchConfiguration("use_streamer")),
                package="prima_translator",
                executable="percept_streamer_node",
                name="percept_streamer_node",
                output="screen",
                parameters=[{
                    "stream.scale_factor": 4.0,   # upscale ~29×29 → ~116×116 for viewing
                    "stream.jpeg_quality": 85,
                }],
            )
        ],
    )

    # ── Info banner ───────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "╔══════════════════════════════════════════════════════════╗\n",
            "║   PRIMA  –  Phosphene Pipeline (real robot mode)       ║\n",
            "╠══════════════════════════════════════════════════════════╣\n",
            "║  Input 1 : /oak/stereo/image_raw  (depth, drives loop) ║\n",
            "║  Input 2 : /yolo/detections       (JSON String)        ║\n",
            "║  Input 3 : /plan                  (nav_msgs/Path)      ║\n",
            "║  Output  : /phosphene/percept      (mono8 image)       ║\n",
            "║  Stream  : :8080/stream?topic=/phosphene/web_stream    ║\n",
            "╚══════════════════════════════════════════════════════════╝\n",
        ]
    )

    return LaunchDescription([
        arg_use_streamer,
        arg_path_scale,
        arg_painter_flashing,
        banner,
        pipeline_node,
        percept_streamer,
    ])
