"""G1Pilot planning/control front-end for FAST-LIO + Open3D localization."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('g1pilot')
    use_rviz = LaunchConfiguration('use_rviz')
    require_operator = LaunchConfiguration('require_operator')

    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('require_operator', default_value='true'),
        DeclareLaunchArgument('linear_speed', default_value='0.30'),
        DeclareLaunchArgument('angular_speed', default_value='0.25'),
        DeclareLaunchArgument('map_resolution', default_value='0.10'),
        DeclareLaunchArgument('obstacle_z_min', default_value='0.15'),
        DeclareLaunchArgument('obstacle_z_max', default_value='2.20'),
        DeclareLaunchArgument('localization_confidence', default_value='0.70'),
        DeclareLaunchArgument('localization_timeout', default_value='1.25'),
        Node(
            package='g1pilot',
            executable='pointcloud_to_occupancy',
            name='offline_map_to_occupancy',
            parameters=[{
                'input_topic': '/open3d/map_points',
                'output_topic': '/g1_lidar_slam/map_nav',
                'resolution': ParameterValue(
                    LaunchConfiguration('map_resolution'), value_type=float),
                'obstacle_z_min': ParameterValue(
                    LaunchConfiguration('obstacle_z_min'), value_type=float),
                'obstacle_z_max': ParameterValue(
                    LaunchConfiguration('obstacle_z_max'), value_type=float),
                'min_obstacle_points_per_cell': 2,
            }],
            output='screen',
        ),
        Node(
            package='g1pilot',
            executable='g1_sensor_bridge',
            name='fastlio_g1_sensor_bridge',
            parameters=[{
                'odom_topic': '/baselink2map',
                'cloud_topic': '/cloud_registered_body_1',
                'output_frame': '',
                'body_yaw_offset': math.pi,
                'scan_frame': 'body',
                'min_height': -0.45,
                'max_height': 0.80,
                'range_max': 8.0,
            }],
            output='screen',
        ),
        Node(
            package='g1pilot',
            executable='dijkstra_planner',
            name='fastlio_dijkstra_planner',
            parameters=[{
                'odom_topic': '/lidar_odometry/pose_fixed',
                'map_topic': '/g1_lidar_slam/map_nav',
                'goal_topic': '/g1pilot/goal',
                'path_topic': '/g1pilot/path',
                # Keep the real G1 map connected while retaining 0.50 m of
                # obstacle clearance. Never auto-drive out of start inflation
                # on hardware because that direction is unrelated to the goal.
                'inflation_radius_m': 0.50,
                'allow_unknown': False,
                'allow_inflated_start_recovery': False,
                'inflated_start_recovery_max_distance_m': 0.55,
                'replan_period': 1.0,
            }],
            output='screen',
        ),
        Node(
            package='g1pilot',
            executable='nav2point',
            name='fastlio_nav2point_sonic',
            parameters=[{
                'odom_topic': '/lidar_odometry/pose_fixed',
                'path_topic': '/g1pilot/path',
                'cmd_vel_topic': '/g1pilot/cmd_vel',
                'navigation_odom_topic': '/g1pilot/navigation_odom',
                'scan_topic': '/scan',
                'require_auto_enable': ParameterValue(
                    require_operator, value_type=bool),
                'auto_enable_timeout': 0.75,
                'require_localization_confidence': True,
                'localization_confidence_topic':
                    '/localization_3d_confidence',
                'localization_confidence_threshold': ParameterValue(
                    LaunchConfiguration('localization_confidence'),
                    value_type=float),
                'localization_confidence_timeout': ParameterValue(
                    LaunchConfiguration('localization_timeout'),
                    value_type=float),
                'vx_limit': ParameterValue(
                    LaunchConfiguration('linear_speed'), value_type=float),
                'vy_limit': 0.0,
                'wz_limit': ParameterValue(
                    LaunchConfiguration('angular_speed'), value_type=float),
                'keyboard_equivalent_motion': True,
                'turn_in_place_threshold': 0.18,
                'turn_resume_threshold': 0.10,
                'minimum_forward_speed': ParameterValue(
                    LaunchConfiguration('linear_speed'), value_type=float),
                'waypoint_tolerance': 0.20,
                'goal_tolerance': 0.18,
                'goal_trigger_tolerance': 0.12,
                'goal_dwell_time': 1.0,
                'goal_yaw_trigger_tolerance': 0.0872664626,
                'goal_yaw_tolerance': 0.1221730476,
                'goal_yaw_dwell_time': 0.5,
                'execute_final_yaw': True,
                'avoid_radius': 1.20,
                'emergency_distance': 0.55,
            }],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', os.path.join(
                share, 'rviz', 'navigation_mapping.rviz')],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])
