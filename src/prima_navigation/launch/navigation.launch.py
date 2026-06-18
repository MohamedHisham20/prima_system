"""
navigation.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_navigation
Purpose : Launch the Nav2 stack and AfterDawn navigation nodes.

Expects that prima_perception is already running and producing:
  - /map, /odom, /scan, TF tree (map → odom → base_link → oak → …)

Startup sequence:
  1. Nav2 navigation stack        (immediate)
  2. bionic_projection            (immediate, toggle: enable_bionic)
  3. startup_goal_setter          (delayed 20 s for Nav2 to fully activate)
  4. actual_path_recorder         (delayed 22 s — starts after goal is sent,
                                   toggle: enable_recorder)
"""

import launch
import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration


def generate_launch_description() -> LaunchDescription:

    nav_share = FindPackageShare("prima_navigation")

    nav2_params_file = PathJoinSubstitution(
        [nav_share, "config", "nav2_params.yaml"]
    )
    enable_bionic_cfg    = LaunchConfiguration('enable_bionic',    default='true')
    enable_recorder_cfg  = LaunchConfiguration('enable_recorder',  default='true')

    # =====================================================================
    #  1. Nav2 Navigation Stack
    # =====================================================================
    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("nav2_bringup"),
                "launch",
                "navigation_launch.py",
            )
        ),
        launch_arguments={
            "params_file":     nav2_params_file,
            "use_sim_time":    "false",
            "autostart":       "true",
            "use_composition":  "False", 
        }.items(),
    )

    # =====================================================================
    #  2. Startup Goal Setter (delayed 7 s for Nav2 activation)
    # =====================================================================
    goal_setter = TimerAction(
        period=20.0,
        actions=[
            Node(
                package="prima_navigation",
                executable="startup_goal_setter",
                name="startup_goal_setter",
                output="screen",
                emulate_tty=True,
                additional_env={
                    'PYTHONUNBUFFERED': '1',
                    'RCUTILS_LOGGING_USE_STDOUT': '1',
                    'RCUTILS_LOGGING_BUFFERED_STREAM': '0',
                },
            ),
        ],
    )

    bionic_projection_node = Node(
        package='prima_navigation',
        executable='bionic_projection',
        name='bionic_projection',
        output='screen',
        condition=launch.conditions.IfCondition(enable_bionic_cfg),
    )

    # =====================================================================
    #  4. Actual Path Recorder
    #     Delayed 22 s — 2 s after the goal setter fires at t=20 s.
    #     This ensures recording starts only after the navigation goal has
    #     been sent, so no dummy odometry data is captured during Nav2
    #     initialisation.
    # =====================================================================
    actual_path_recorder_node = TimerAction(
        period=22.0,
        actions=[
            Node(
                package='prima_navigation',
                executable='actual_path_recorder',
                name='actual_path_recorder',
                output='screen',
                emulate_tty=True,
                condition=launch.conditions.IfCondition(enable_recorder_cfg),
                additional_env={
                    'PYTHONUNBUFFERED': '1',
                    'RCUTILS_LOGGING_USE_STDOUT': '1',
                    'RCUTILS_LOGGING_BUFFERED_STREAM': '0',
                },
                parameters=[{
                    'output_dir': '/ros2_ws/src/prima_navigation/prima_trajectories',
                    'min_distance': 0.05,
                }],
            ),
        ],
    )

    return LaunchDescription([
        nav2_launch,
        bionic_projection_node,
        actual_path_recorder_node, # nouran
        goal_setter,
    ])
