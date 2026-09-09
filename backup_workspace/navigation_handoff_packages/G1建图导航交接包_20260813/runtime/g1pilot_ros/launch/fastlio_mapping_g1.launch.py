"""Livox Mid-360 + FAST-LIO map recording for the G1 platform."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('livox_ros_driver2'),
            'launch_ROS2', 'msg_MID360_launch.py',
        ])),
        condition=IfCondition(LaunchConfiguration('use_driver')),
    )
    mapper = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('fast_lio'), 'launch', 'mapping.launch.py',
        ])),
        launch_arguments={
            'config_file': 'mid360_g1.yaml',
            'rviz': LaunchConfiguration('use_rviz'),
            'use_sim_time': 'false',
            'pcd_save': 'true',
            'map_file': LaunchConfiguration('map_file'),
        }.items(),
    )
    return LaunchDescription([
        DeclareLaunchArgument('use_driver', default_value='true'),
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('map_file', default_value=''),
        driver,
        mapper,
    ])
