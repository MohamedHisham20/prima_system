"""
navigation.launch.py
──────────────────────────────────────────────────────────────────────────────
Package : prima_navigation
Purpose : Launch the Nav2 stack and the startup_goal_setter node.

Expects that prima_perception is already running and producing:
  - /map, /odom, /scan, TF tree (map → odom → base_link → oak → …)

Startup sequence:
  1. Nav2 navigation stack        (immediate)
  2. startup_goal_setter          (delayed 7 s for Nav2 to fully activate)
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
    enable_bionic_cfg = LaunchConfiguration('enable_bionic', default='true')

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
        condition=launch.conditions.IfCondition(enable_bionic_cfg)
    )
    return LaunchDescription([
        nav2_launch,
        goal_setter,
        bionic_projection_node
    ])
