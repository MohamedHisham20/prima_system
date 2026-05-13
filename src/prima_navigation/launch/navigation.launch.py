import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.conditions import IfCondition

def generate_launch_description() -> LaunchDescription:
    nav_share = FindPackageShare("prima_navigation")
    
    # Configuration for your bionic research logic
    enable_bionic_cfg = LaunchConfiguration('enable_bionic')

    # Path to the NEW integrated YAML we discussed
    nav2_params_file = PathJoinSubstitution(
        [nav_share, "config", "nav2_params.yaml"]
    )

    # 1. Nav2 Navigation Stack
    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("nav2_bringup"),
                    "launch", 
                    "navigation_launch.py"
                )
        ),
        launch_arguments={
            "params_file": nav2_params_file,
            "use_sim_time": "False", # Physical OAK-D hardware
            "autostart": "True",
            "use_composition": "False", ## Important for real-world performance and debugging
        }.items(),
    )

    # 2. Odom Integrator — DISABLED: rgbd_odometry already broadcasts odom→base_link.
    odom_node = Node(
        package='prima_navigation',
        executable='odom_integrator',
        name='odom_integrator',
        output='screen'
    )

    # 3. Bionic Projection (Integration for your specific simulation/research)
    bionic_projection_node = Node(
        package='prima_navigation',
        executable='bionic_projection',
        name='bionic_projection',
        output='screen',
        condition=IfCondition(enable_bionic_cfg)
    )

    # 4. Startup Goal Setter (Delayed for Nav2 activation)
    # Nav2 starts at t+4s, needs ~7s to activate → total 11s
    goal_setter = TimerAction(
        period=11.0,
        actions=[
            Node(
                package="prima_navigation",
                executable="startup_goal_setter",
                name="startup_goal_setter",
                output="screen",
            ),
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('enable_bionic', default_value='True'),
        # odom_node,
        nav2_launch,
        # TimerAction(period=4.0, actions=[nav2_launch]),
        bionic_projection_node,
        goal_setter,
    ])