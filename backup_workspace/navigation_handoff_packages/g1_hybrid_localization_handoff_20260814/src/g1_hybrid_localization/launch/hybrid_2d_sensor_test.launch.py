"""Read-only sidecar test of hybrid localization on live G1 sensor topics."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('g1_hybrid_localization')
    use_rviz = LaunchConfiguration('use_rviz')
    map_topic = LaunchConfiguration('map_topic')
    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument(
            'map_topic', default_value='/g1_lidar_slam/map_nav'),
        Node(
            package='g1_hybrid_localization',
            executable='g1_sensor_bridge',
            name='hybrid_test_sensor_bridge',
            parameters=[{
                'odom_topic': '/localization/odom_nav',
                'cloud_topic': '/cloud_registered_body_nav',
                'output_frame': 'test_odom',
                # Unitree torso +X is opposite the observed physical chest
                # direction. Export physical base heading; the MID-360 planar
                # stream already follows that physical-forward convention.
                'body_yaw_offset': math.pi,
                'cloud_yaw_offset': 0.0,
                'corrected_cloud_topic': '/g1pilot/local/cloud_body',
                'min_height': -0.45,
                'max_height': 0.80,
                'range_max': 8.0,
                'scan_rate': 25.0,
            }],
            remappings=[
                ('/lidar_odometry/pose_fixed',
                 '/localization/test_local_pose'),
                ('/scan', '/localization/test_scan'),
            ],
            output='screen',
        ),
        Node(
            package='g1_hybrid_localization',
            executable='hybrid_2d_localizer',
            name='g1_hybrid_2d_sensor_test',
            parameters=[
                os.path.join(
                    share, 'config', 'hybrid_2d_localization.yaml'),
                {
                    'odom_frame': 'test_odom',
                    'map_topic': map_topic,
                    'odom_topic': '/localization/test_local_pose',
                    'scan_topic': '/localization/test_scan',
                    'output_pose_topic':
                        '/localization/test_global_pose',
                    'output_confidence_topic':
                        '/localization/test_confidence',
                    'status_topic': '/localization/test_status',
                    'publish_matching_cloud_in_map': True,
                    # The live dynamic map and FAST-LIO odometry share the
                    # same current-session origin, so identity is a valid
                    # automatic test initial guess. Fixed-map navigation
                    # remains fail-closed and still requires /initialpose.
                    # Fixed-map tests must receive a real /initialpose. For a
                    # same-session live-map test this may be overridden true.
                    'assume_identity_initial_pose': False,
                    # The live occupancy map is cropped/rebuilt every second;
                    # keep tracking across those updates in this sidecar only.
                    'reset_on_map_change': False,
                },
            ],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='hybrid_2d_localization_rviz',
            arguments=['-d', os.path.join(
                share, 'rviz', 'hybrid_2d_sensor_test.rviz')],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])
