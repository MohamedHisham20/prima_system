#!/usr/bin/env python3
"""Launch on-device DepthAI YOLO (yolo_test-style pipeline integrated with ROS)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    prima_cv_share = FindPackageShare("prima_cv")
    default_config = PathJoinSubstitution(
        [prima_cv_share, "config", "oak_yolo_detector.yaml"]
    )

    use_sim_time = LaunchConfiguration("use_sim_time", default="false")
    config_path = LaunchConfiguration("config", default=default_config)

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock",
            ),
            DeclareLaunchArgument(
                "config",
                default_value=default_config,
                description="Path to oak_yolo_detector YAML",
            ),
            Node(
                package="prima_cv",
                executable="oak_yolo_detector",
                name="oak_yolo_detector",
                output="screen",
                parameters=[config_path, {"use_sim_time": use_sim_time}],
            ),
        ]
    )
