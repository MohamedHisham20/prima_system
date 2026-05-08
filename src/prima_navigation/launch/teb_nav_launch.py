import os
import launch
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # 1. Define Paths
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')
    params_file = os.path.expanduser('~/localplanning_ws/config/nav2_params.yaml')
    map_file = os.path.expanduser('~/localplanning_ws/maps/dummy_map.yaml')

    # 2. Define Launch Configurations FIRST
    use_sim_time_cfg = LaunchConfiguration('use_sim_time', default='true')
    autostart_cfg = LaunchConfiguration('autostart', default='true')
    enable_bionic_cfg = LaunchConfiguration('enable_bionic', default='false')

    # 3. Include the Nav2 Bringup launch using those variables
    nav2_bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_bringup_dir, 'launch', 'bringup_launch.py')),
        launch_arguments={
            'map': map_file,
            'params_file': params_file,
            'use_sim_time': use_sim_time_cfg,
            'autostart': autostart_cfg
        }.items()
    )
    
    odom_node = Node(
        package='afterdawn_nav',
        executable='odom_integrator',
        name='odom_integrator',
        output='screen'
    )

    map_to_odom_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_to_odom',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'odom'],
        output='screen'
    )

    bionic_path_logger_node = Node(
        package='afterdawn_nav',
        executable='bionic_path_logger',
        name='bionic_path_logger',
        output='screen',
        condition=launch.conditions.IfCondition(enable_bionic_cfg)
    )

    return LaunchDescription([
        nav2_bringup_launch, 
        odom_node, 
        map_to_odom_node,
        bionic_path_logger_node
    ])
