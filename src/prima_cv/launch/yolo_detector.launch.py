#!/usr/bin/env python3
"""
Launch file for YOLO detector node.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Arguments
    use_sim_time = LaunchConfiguration("use_sim_time", default="false")
    config_path = LaunchConfiguration("config", default="")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock",
            ),
            DeclareLaunchArgument(
                "config",
                default_value="",
                description="Path to YAML config file",
            ),
            Node(
                package="prima_cv",
                executable="yolo_detector",
                name="yolo_detector",
                output="screen",
                parameters=[
                    {"use_sim_time": use_sim_time},
                    config_path,  # If provided, loads from YAML
                    # Default params (override via YAML):
                    {
                        "model_path": "yolov8n.pt",
                        "confidence_threshold": 0.5,
                        "publish_markers": True,
                        "enable_depth": True,
                    },
                ],
                remappings=[
                    # Remap if your camera publishes different topic names
                    # ("/oak/rgb/image_raw", "/camera/color/image_raw"),
                ],
            ),
        ]
    )