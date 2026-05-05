import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    # 1. Define Paths
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')
    params_file = os.path.expanduser('~/localplanning_ws/config/nav2_params.yaml')
    map_file = os.path.expanduser('~/localplanning_ws/maps/dummy_map.yaml')

    # 2. Define Launch Configurations FIRST
    use_sim_time_cfg = LaunchConfiguration('use_sim_time', default='true')
    autostart_cfg = LaunchConfiguration('autostart', default='true')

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

    return LaunchDescription([
        nav2_bringup_launch
    ])
