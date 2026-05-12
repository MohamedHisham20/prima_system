#!/usr/bin/env python3
"""
Launch file for YOLO detector node.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # Paths
    prima_cv_share = FindPackageShare("prima_cv")
    default_config_path = PathJoinSubstitution(
        [prima_cv_share, "config", "yolo_config.yaml"]
    )

    # Arguments
    use_sim_time = LaunchConfiguration("use_sim_time", default="false")
    config_path = LaunchConfiguration("config", default=default_config_path)

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock",
            ),
            DeclareLaunchArgument(
                "config",
                default_value=default_config_path,
                description="Path to YAML config file",
            ),
            Node(
                package="prima_cv",
                executable="yolo_detector",
                name="yolo_detector",
                output="screen",
                parameters=[config_path, {"use_sim_time": use_sim_time}],
            ),
        ]
    )