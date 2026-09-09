"""Unified Livox -> FAST-LIO -> Open3D -> G1Pilot launch chain."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_driver = LaunchConfiguration('use_driver')
    use_rviz = LaunchConfiguration('use_rviz')
    map_file = LaunchConfiguration('map_file')

    livox_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('livox_ros_driver2'),
            'launch_ROS2', 'msg_MID360_launch.py'
        ])),
        condition=IfCondition(use_driver),
    )
    fastlio_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('fast_lio'), 'launch', 'mapping.launch.py'
        ])),
        launch_arguments={
            'config_file': 'mid360_g1.yaml',
            'rviz': 'false',
            'use_sim_time': 'false',
        }.items(),
    )
    localization_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('open3d_loc'),
            'launch', 'open3d_loc_g1.launch.py'
        ])),
        launch_arguments={
            'map_file': map_file,
            'use_sim_time': 'false',
        }.items(),
    )
    navigation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('g1pilot'),
            'launch', 'navigation_fastlio.launch.py'
        ])),
        launch_arguments={
            'use_rviz': use_rviz,
            'require_operator': LaunchConfiguration('require_operator'),
            'linear_speed': LaunchConfiguration('linear_speed'),
            'angular_speed': LaunchConfiguration('angular_speed'),
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_driver', default_value='true'),
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('require_operator', default_value='true'),
        DeclareLaunchArgument('linear_speed', default_value='0.30'),
        DeclareLaunchArgument('angular_speed', default_value='0.25'),
        DeclareLaunchArgument(
            'map_file',
            default_value=PathJoinSubstitution([
                FindPackageShare('open3d_loc'), 'data', 'map.ply'
            ])),
        livox_launch,
        fastlio_launch,
        localization_launch,
        navigation_launch,
    ])
