"""Extend the existing operator console with three localization modes."""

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
    external_share = get_package_share_directory('g1_external_navigation')
    g1pilot_share = get_package_share_directory('g1pilot')

    use_local_scan_bridge = LaunchConfiguration('use_local_scan_bridge')
    use_operator_console = LaunchConfiguration('use_operator_console')
    require_operator = LaunchConfiguration('require_operator')
    odom_input_topic = LaunchConfiguration('local_odom_input_topic')
    cloud_input_topic = LaunchConfiguration('local_cloud_input_topic')

    operator_console = Node(
        package='g1pilot',
        executable='operator_console',
        name='external_navigation_operator_console',
        arguments=[
            '--profile', 'real',
            '--raw-map-topic', '/g1_lidar_slam/map_nav',
            '--active-map-topic', '/g1pilot/operator_navigation_map',
            '--goal-topic', '/g1pilot/operator_goal',
            '--localization-confidence-topic', '/localization/confidence',
            '--extended-localization',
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
            executable='map_localization_gateway',
            name='g1_map_localization_gateway',
            parameters=[os.path.join(
                external_share, 'config', 'map_localization.yaml')],
            output='screen',
        ),
        # Preserve the current compact-XYZ -> LaserScan safety path. The same
        # bridge also supplies session-local odometry to live/anchor modes;
        # fixed-map mode ignores it and selects global relocalization instead.
        Node(
            package='g1pilot',
            executable='g1_sensor_bridge',
            name='external_navigation_local_scan_bridge',
            parameters=[{
                'odom_topic': odom_input_topic,
                'cloud_topic': cloud_input_topic,
                # Preserve the current standard navigation convention: NX
                # session localization already defines this live `map`.
                'output_frame': 'map',
                'body_yaw_offset': math.pi,
                'min_height': -0.45,
                'max_height': 0.80,
                'range_max': 8.0,
                'scan_rate': 25.0,
            }],
            remappings=[
                (
                    '/lidar_odometry/pose_fixed',
                    '/g1pilot/local/pose_fixed',
                ),
                ('/tf', '/g1pilot/local/tf_scan_only'),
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
                        'Extended operator console exited; '
                        'shutting down terminal 2 input/planning stack.'
                    )),
                    EmitEvent(event=Shutdown(
                        reason='extended operator console exited')),
                ],
            ),
            condition=IfCondition(use_operator_console),
        ),
    ])
