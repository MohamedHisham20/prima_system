"""
system.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_bringup
Purpose : Master launch file for the PRIMA wearable navigation system.
          Orchestrates all subsystems in the correct order:

          1. Camera + SLAM    (prima_perception)
          2. Navigation stack (prima_navigation)
          3. RViz2            (optional, for development)
          4. Rosbridge        (for React/VR frontend)

Usage:
  ros2 launch prima_bringup system.launch.py
  ros2 launch prima_bringup system.launch.py use_rviz:=false
  ros2 launch prima_bringup system.launch.py use_rosbridge:=true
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
    arg_use_rviz = DeclareLaunchArgument(
        "use_rviz", default_value="true",
        description="Launch RViz2 with the PRIMA config.",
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
    arg_use_streamer = DeclareLaunchArgument(
        "use_streamer", default_value="true",
        description="Launch percept_streamer_node + web_video_server (MJPEG on :8080).",
    )

    # ─── Package shares ─────────────────────────────────────────────────
    bringup_share     = FindPackageShare("prima_bringup")
    perception_share  = FindPackageShare("prima_perception")
    navigation_share  = FindPackageShare("prima_navigation")
    cv_share = FindPackageShare("prima_cv")
    translator_share = FindPackageShare("prima_translator")

    rviz_config = PathJoinSubstitution([bringup_share, "rviz", "prima.rviz"])

    # =====================================================================
    #  1. Perception: Camera + SLAM (immediate)
    # =====================================================================
    perception_launch = IncludeLaunchDescription(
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
    #  2. Navigation: Nav2 + Goal Setter (delayed 8 s for SLAM)
    # =====================================================================
    navigation_launch = TimerAction(
        period=8.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [navigation_share, "launch", "navigation.launch.py"]
                    )
                ),
            ),
            LogInfo(msg="[system.launch] ✅ navigation.launch.py loaded (includes 20s goal_setter timer)"),
        ],
    )

    # =====================================================================
    #  3. RViz2 (optional)
    # =====================================================================
    rviz2_node = Node(
        condition=IfCondition(LaunchConfiguration("use_rviz")),
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
    )

    # =====================================================================
    #  4. Rosbridge (optional, for React/VR team)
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
    #  5. YOLO Detector (optional, delayed 10 s)
    #  Delayed to allow Isaac ROS cuVSLAM + OAK-D driver to finish their
    #  GPU/CUDA initialization before YOLO tries to allocate the TensorRT
    #  engine.  On Jetson (unified memory), simultaneous allocations from
    #  cuVSLAM + nvblox + YOLO cause OOM → exit code 1 on yolo_detector.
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
            LogInfo(msg="[system.launch] ✅ yolo_detector.launch.py loaded (10s delay)"),
        ],
    )

    # =====================================================================
    #  6. Phosphene Translator Pipeline (delayed 25 s)
    #  Waits for YOLO (t=10s) to finish loading TensorRT engine (~10-15s
    #  first-time export on Jetson) before pipeline_node starts and
    #  pulse2percept.ScoreboardModel.build() allocates more memory.
    # =====================================================================
    pipeline_launch = TimerAction(
        period=25.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [translator_share, "launch", "pipeline.launch.py"]
                    )
                ),
                condition=IfCondition(LaunchConfiguration("use_pipeline")),
                launch_arguments={
                    "use_streamer": LaunchConfiguration("use_streamer"),
                }.items(),
            ),
            LogInfo(msg="[system.launch] ✅ pipeline.launch.py loaded (25s delay, includes percept_streamer)"),
        ],
    )

    # =====================================================================
    #  7. web_video_server (optional, delayed 27 s)
    #  Starts after percept_streamer_node has had time to initialise and
    #  begin publishing /phosphene/web_stream so the server finds the topic
    #  on first subscription.  Binds on 0.0.0.0:8080 so the stream is
    #  reachable from any network interface.
    #  Browser URL: http://<robot-ip>:8080/stream?topic=/phosphene/web_stream
    # =====================================================================
    web_video_server_node = TimerAction(
        period=27.0,
        actions=[
            Node(
                condition=IfCondition(LaunchConfiguration("use_streamer")),
                package="web_video_server",
                executable="web_video_server",
                name="web_video_server",
                output="screen",
                parameters=[{
                    "port":    8080,
                    "address": "0.0.0.0",
                }],
            ),
            LogInfo(msg="[system.launch] ✅ web_video_server started on :8080 (27s delay)"),
        ],
    )

    # ─── Banner ─────────────────────────────────────────────────────────
    banner = LogInfo(
        msg=[
            "\n",
            "╔══════════════════════════════════════════════════════════╗\n",
            "║   PRIMA  –  Wearable Navigation System (MVP)           ║\n",
            "╠══════════════════════════════════════════════════════════╣\n",
            "║  Camera  : OAK-D Pro (depthai-ros v3)                  ║\n",
            "║  SLAM    : Isaac ROS cuVSLAM (visual-inertial odom)    ║\n",
            "║  Mapping : nvblox (3-D ESDF, feeds Nav2 costmap)       ║\n",
            "║  Nav     : Nav2 (NavFn + DWB)                          ║\n",
            "║  Bridge  : rosbridge_suite (port 9090)                 ║\n",
            "║  Pipeline: prima_translator (delayed 25s)              ║\n",
            "║  Streamer: percept_streamer_node (t+26s)               ║\n",
            "║  WebVid  : web_video_server :8080 (t+27s)             ║\n",
            "╚══════════════════════════════════════════════════════════╝\n",
        ]
    )

    # ─── Assemble ───────────────────────────────────────────────────────────────────
    return LaunchDescription([
        arg_use_rviz,
        arg_use_rosbridge,
        arg_camera_name,
        arg_use_yolo,
        arg_use_pipeline,
        arg_use_streamer,
        banner,
        perception_launch,
        navigation_launch,
        rviz2_node,
        rosbridge_node,
        yolo_launch,
        pipeline_launch,
        web_video_server_node,
    ])
