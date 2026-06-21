"""
fallback.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_bringup
Purpose : Hot-swap fallback launcher.

          Run this WHILE system.launch.py is already running.
          It does two things:
            1. Kills visual_slam_node and nvblox_node (frees GPU memory)
            2. Starts prima_deeplab_node which subscribes to the OAK-D RGB
               camera and publishes /deeplab/freepath_centerline

          The pipeline_node (prima_translator) automatically switches from
          /bionic_frame to the DeepLab centerline — no restart required.

          Camera driver, YOLO, Nav2, and the phosphene pipeline all keep
          running uninterrupted from system.launch.py.

Workflow:
  Terminal A (already running):
      ros2 launch prima_bringup system.launch.py

  Terminal B (to activate fallback):
      ros2 launch prima_bringup fallback.launch.py \\
          model_path:=/path/to/final_deeplabv3_footpath.pth

  To return to primary mode:
      Ctrl+C in Terminal B
      (pipeline_node will automatically revert to /bionic_frame when
       /deeplab/freepath_centerline goes silent)

Arguments:
    model_path    (required) – Absolute path to .pth DeepLab weights file.
    rgb_topic     (default '/oak/rgb/image_raw') – OAK-D colour topic.
    input_size    (default 256) – Inference resize resolution.
    rate_hz       (default 10.0) – Max DeepLab inference rate.
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:

    # ── Arguments ──────────────────────────────────────────────────────────────
    arg_model_path = DeclareLaunchArgument(
        "model_path",
        description=(
            "[REQUIRED] Absolute path to the DeepLab .pth weights file.\n"
            "  Example: model_path:=/home/user/models/final_deeplabv3_footpath.pth"
        ),
    )
    arg_rgb_topic = DeclareLaunchArgument(
        "rgb_topic",
        default_value="/oak/rgb/image_raw",
        description="OAK-D colour image topic subscribed by the DeepLab node.",
    )
    arg_input_size = DeclareLaunchArgument(
        "input_size",
        default_value="256",
        description="Image resize resolution for DeepLab inference (HxW).",
    )
    arg_rate_hz = DeclareLaunchArgument(
        "rate_hz",
        default_value="10.0",
        description="Maximum DeepLab inference + publish rate (Hz).",
    )

    # ── Step 1: Kill SLAM node ─────────────────────────────────────────────────
    # visual_slam_node is a composable node loaded into /oak_container.
    # pkill -f matches against the full command line of running processes.
    kill_slam = ExecuteProcess(
        cmd=["pkill", "-f", "visual_slam_node"],
        output="screen",
        shell=False,
    )

    # ── Step 2: Kill nvblox node ───────────────────────────────────────────────
    kill_nvblox = ExecuteProcess(
        cmd=["pkill", "-f", "nvblox_node"],
        output="screen",
        shell=False,
    )

    # ── Step 3: Start DeepLab node (2 s delay to let SLAM/nvblox exit) ────────
    deeplab_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package="prima_deeplab",
                executable="deeplab_node",
                name="prima_deeplab_node",
                output="screen",
                parameters=[{
                    "model_path":      LaunchConfiguration("model_path"),
                    "rgb_topic":       LaunchConfiguration("rgb_topic"),
                    "input_size":      LaunchConfiguration("input_size"),
                    "publish_rate_hz": LaunchConfiguration("rate_hz"),
                }],
            ),
        ],
    )

    # ── Info banner ───────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "╔══════════════════════════════════════════════════════════╗\n",
            "║   PRIMA  –  DeepLab Fallback Mode                     ║\n",
            "╠══════════════════════════════════════════════════════════╣\n",
            "║  Action 1 : kill visual_slam_node  (cuVSLAM freed)    ║\n",
            "║  Action 2 : kill nvblox_node        (nvblox freed)     ║\n",
            "║  Action 3 : start prima_deeplab_node (2 s delay)      ║\n",
            "║                                                        ║\n",
            "║  Freepath source: /deeplab/freepath_centerline         ║\n",
            "║  pipeline_node  : auto-switches from /bionic_frame     ║\n",
            "║                                                        ║\n",
            "║  Ctrl+C to stop → pipeline reverts to /bionic_frame   ║\n",
            "╚══════════════════════════════════════════════════════════╝\n",
        ]
    )

    return LaunchDescription([
        arg_model_path,
        arg_rgb_topic,
        arg_input_size,
        arg_rate_hz,
        banner,
        kill_slam,
        kill_nvblox,
        deeplab_node,
    ])
