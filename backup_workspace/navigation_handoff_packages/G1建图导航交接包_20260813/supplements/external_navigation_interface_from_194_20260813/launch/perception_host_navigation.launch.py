"""Run the proven G1 navigator behind a perception-host input API."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    api_share = get_package_share_directory('g1_external_navigation')
    g1pilot_share = get_package_share_directory('g1pilot')

    use_local_scan_bridge = LaunchConfiguration('use_local_scan_bridge')
    use_operator_console = LaunchConfiguration('use_operator_console')
    require_operator = LaunchConfiguration('require_operator')
    odom_input_topic = LaunchConfiguration('local_odom_input_topic')
    cloud_input_topic = LaunchConfiguration('local_cloud_input_topic')

    operator_console = Node(
        package='g1pilot',
        executable='operator_console',
        name='perception_navigation_operator_console',
        arguments=[
            '--profile', 'real',
            '--raw-map-topic', '/g1pilot/navigation_map',
            '--active-map-topic',
            '/g1pilot/perception_operator_map_not_used_for_planning',
            '--goal-topic',
            '/g1pilot/perception_operator_goal_blocked',
        ],
        condition=IfCondition(use_operator_console),
        output='screen',
    )

    existing_navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1pilot_share, 'launch', 'navigation_sonic.launch.py')
        ),
        launch_arguments={
            'use_sensor_bridge': 'false',
            'use_slam': 'false',
            'use_rviz': 'false',
            'use_operator_console': 'false',
            'enable_navigation': 'true',
            'planning_map_topic': '/g1pilot/navigation_map',
            'require_operator': require_operator,
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_local_scan_bridge', default_value='true'),
        DeclareLaunchArgument('use_operator_console', default_value='true'),
        DeclareLaunchArgument('require_operator', default_value='true'),
        DeclareLaunchArgument(
            'local_odom_input_topic',
            default_value='/localization/odom_nav',
        ),
        DeclareLaunchArgument(
            'local_cloud_input_topic',
            default_value='/cloud_registered_body_nav',
        ),
        Node(
            package='g1_external_navigation',
            executable='perception_navigation_gateway',
            name='g1_perception_navigation_gateway',
            parameters=[os.path.join(
                api_share, 'config', 'perception_host_navigation.yaml')],
            output='screen',
        ),
        # Keep the measured compact-XYZ -> LaserScan safety input. Session
        # odometry and TF from this bridge are explicitly routed away from the
        # global pose supplied by the perception host.
        Node(
            package='g1pilot',
            executable='g1_sensor_bridge',
            name='perception_navigation_local_scan_bridge',
            parameters=[{
                'odom_topic': odom_input_topic,
                'cloud_topic': cloud_input_topic,
                'output_frame': 'local_odom_scan_only',
                'body_yaw_offset': math.pi,
                'min_height': -0.45,
                'max_height': 0.80,
                'range_max': 8.0,
                'scan_rate': 25.0,
            }],
            remappings=[
                (
                    '/lidar_odometry/pose_fixed',
                    '/g1pilot/perception/local_scan_odom_unused',
                ),
                ('/tf', '/g1pilot/perception/local_scan_tf_unused'),
            ],
            condition=IfCondition(use_local_scan_bridge),
            output='screen',
        ),
        existing_navigation,
        operator_console,
        RegisterEventHandler(
            OnProcessExit(
                target_action=operator_console,
                on_exit=[
                    LogInfo(msg=(
                        'Perception-navigation operator console exited; '
                        'shutting down the complete terminal 2 stack.'
                    )),
                    EmitEvent(event=Shutdown(
                        reason='perception operator console exited')),
                ],
            ),
            condition=IfCondition(use_operator_console),
        ),
    ])
