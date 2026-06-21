"""
fallback.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_bringup
Purpose : Hot-swap fallback launcher.

          Run this WHILE system.launch.py is already running.
          It performs a clean "Nuke and Relaunch" of the perception stack:
            1. Kills visual_slam_container (frees GPU memory safely)
            2. Kills oak_container (kills the camera driver to reset state)
            3. Kills nvblox_node (frees GPU memory)
            4. Verifies all nodes are dead
            5. Relaunches a fresh OAK-D camera driver instance
            6. Starts prima_deeplab_node which subscribes to the OAK-D RGB
               camera and publishes /deeplab/freepath_centerline

          The pipeline_node (prima_translator) automatically switches from
          /bionic_frame to the DeepLab centerline — no restart required.

Workflow:
  Terminal A (already running):
      ros2 launch prima_bringup system.launch.py

  Terminal B (to activate fallback):
      ros2 launch prima_bringup fallback.launch.py \
          model_path:=/path/to/final_deeplabv3_footpath.pth

  WARNING:
      Because this script now owns the camera driver process, pressing Ctrl+C
      in Terminal B will KILL the camera entirely. You will need to fully restart
      system.launch.py to return to SLAM mode.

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
    RegisterEventHandler,
    IncludeLaunchDescription,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:

    # ── Setup & Shares ─────────────────────────────────────────────────────────
    perception_share = FindPackageShare("prima_perception")
    depthai_share    = FindPackageShare("depthai_ros_driver_v3")

    oak_params_file = PathJoinSubstitution(
        [perception_share, "config", "oak_params.yaml"]
    )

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

    # ── Orchestrator Script ───────────────────────────────────────────────────
    # This script kills cuVSLAM, camera driver, and nvblox, and waits
    # until they are verified to be gone before exiting.
    unload_script = """
    echo "=========================================================="
    echo "          INITIATING FALLBACK SWAP STAGES                 "
    echo "=========================================================="

    MY_PID=$$

    echo "[Stage 1] Terminating cuVSLAM isolated container (component_container_mt)..."
    pkill -x component_container_mt || true

    echo ""
    echo "[Stage 2] Terminating OAK-D camera container and all component containers..."
    # Kill any remaining component_container processes (oak driver), excluding self
    for PID in $(pgrep -x component_container 2>/dev/null); do
        [ "$PID" != "$MY_PID" ] && kill -15 "$PID" 2>/dev/null || true
    done
    pkill -x component_container || true

    echo ""
    echo "[Stage 3] Terminating nvblox_node..."
    pkill -x nvblox_node || true

    echo ""
    echo "[Stage 4] Safeguard: Verifying terminations..."

    # Verify nvblox_node is dead
    while pgrep -x nvblox_node > /dev/null 2>&1; do
        echo "Waiting for nvblox_node to fully exit..."
        sleep 0.5
    done
    echo "Verified: nvblox_node is terminated."

    # Verify all component containers are dead
    while pgrep -x component_container_mt > /dev/null 2>&1 || pgrep -x component_container > /dev/null 2>&1; do
        echo "Waiting for camera/SLAM containers to fully exit..."
        sleep 0.5
    done
    echo "Verified: All containers terminated. Camera hardware reset."

    echo "=========================================================="
    echo "          SAFEGUARD APPROVED. SYSTEM READY                "
    echo "=========================================================="
    """

    manager_process = ExecuteProcess(
        cmd=["bash", "-c", unload_script],
        output="screen",
        shell=False,
    )

    # ── Relaunch Camera ───────────────────────────────────────────────────────
    # Exact same configuration as camera_slam.launch.py to keep TFs consistent
    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [depthai_share, "launch", "rgbd_pcl.launch.py"]
            )
        ),
        launch_arguments={
            "name":         "oak",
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

    # ── DeepLab Node ──────────────────────────────────────────────────────────
    deeplab_node = Node(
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
    )

    # ── Orchestration Events ──────────────────────────────────────────────────
    # Only started AFTER manager_process exits cleanly
    fallback_start_event = RegisterEventHandler(
        OnProcessExit(
            target_action=manager_process,
            on_exit=[
                LogInfo(msg="\\n🟢 FALLBACK MANAGER COMPLETED: Relaunching Camera and starting DeepLab...🟢\\n"),
                camera_launch,
                deeplab_node
            ]
        )
    )

    # ── Info banner ───────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "╔══════════════════════════════════════════════════════════╗\n",
            "║   PRIMA  –  DeepLab Fallback Mode                        ║\n",
            "╠══════════════════════════════════════════════════════════╣\n",
            "║  Action 1 : kill visual_slam_container (cuVSLAM freed)   ║\n",
            "║  Action 2 : kill oak_container         (reset camera)    ║\n",
            "║  Action 3 : kill nvblox_node           (nvblox freed)    ║\n",
            "║  Action 4 : SAFEGUARD verification check                 ║\n",
            "║  Action 5 : relaunch OAK-D camera driver                 ║\n",
            "║  Action 6 : start prima_deeplab_node                     ║\n",
            "║                                                          ║\n",
            "║  WARNING: This script now owns the camera driver.        ║\n",
            "║  Ctrl+C to stop → MUST restart system.launch.py!         ║\n",
            "╚══════════════════════════════════════════════════════════╝\n",
        ]
    )

    return LaunchDescription([
        arg_model_path,
        arg_rgb_topic,
        arg_input_size,
        arg_rate_hz,
        banner,
        manager_process,
        fallback_start_event,
    ])
