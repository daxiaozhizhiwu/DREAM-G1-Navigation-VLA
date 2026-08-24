"""G1-only MID-360 -> FAST-LIO2 -> RTAB-Map 2D occupancy pipeline."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context: LaunchContext, *args, **kwargs):
    bridge_share = get_package_share_directory("dream_ros2_bridge")
    use_sim_time = LaunchConfiguration("use_sim_time")
    lidar_topic = LaunchConfiguration("lidar_topic").perform(context)
    cloud_topic = LaunchConfiguration("registered_cloud_topic").perform(context)
    odom_topic = LaunchConfiguration("odom_topic").perform(context)
    base_frame = LaunchConfiguration("base_frame").perform(context)
    odom_frame = LaunchConfiguration("odom_frame").perform(context)
    map_frame = LaunchConfiguration("map_frame").perform(context)
    namespace = LaunchConfiguration("namespace").perform(context)
    cell_size = LaunchConfiguration("grid_cell_size").perform(context)
    localization = LaunchConfiguration("localization").perform(context).lower() == "true"
    database = LaunchConfiguration("database_path").perform(context)

    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bridge_share, "launch", "livox_mid360_driver.launch.py")
        ),
        condition=IfCondition(LaunchConfiguration("start_livox_driver")),
    )

    fast_lio = Node(
        package="fast_lio",
        executable="fastlio_mapping",
        name="fastlio_mapping",
        namespace="fast_lio2",
        output="screen",
        condition=IfCondition(LaunchConfiguration("start_fast_lio")),
        parameters=[
            os.path.join(bridge_share, "config", "fast_lio2_mid360.yaml"),
            {"use_sim_time": use_sim_time},
        ],
        remappings=[
            ("/livox/lidar", lidar_topic),
            ("/cloud_registered", "/fast_lio2/cloud_registered"),
            ("/cloud_registered_body", cloud_topic),
            ("/Odometry", odom_topic),
            ("/path", "/fast_lio2/path"),
        ],
    )

    parameters = {
        "use_sim_time": use_sim_time,
        "frame_id": base_frame,
        "map_frame_id": map_frame,
        "odom_frame_id": odom_frame,
        "subscribe_depth": False,
        "subscribe_rgb": False,
        "subscribe_rgbd": False,
        "subscribe_scan": False,
        "subscribe_scan_cloud": True,
        "subscribe_odom_info": False,
        "approx_sync": False,
        "wait_for_transform": 0.5,
        "Rtabmap/DetectionRate": "3.0",
        "RGBD/Enabled": "false",
        "RGBD/ForceOdom3DoF": "true",
        "Reg/Strategy": "1",
        "Reg/Force3DoF": "true",
        "Icp/PointToPlane": "true",
        "Icp/VoxelSize": "0.10",
        "Icp/MaxCorrespondenceDistance": "0.20",
        "Icp/Iterations": "30",
        "Grid/3D": "false",
        "Grid/Sensor": "0",
        "Grid/CellSize": str(cell_size),
        "Grid/FromDepth": "false",
        "Grid/RangeMax": "20.0",
        "Mem/IncrementalMemory": "false" if localization else "true",
        "Mem/InitWMWithAllNodes": "true" if localization else "false",
        "database_path": database,
    }
    arguments = [] if localization else ["-d"]
    rtabmap = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap",
        namespace=namespace,
        output="screen",
        parameters=[parameters],
        remappings=[
            ("odom", odom_topic),
            ("scan_cloud", cloud_topic),
        ],
        arguments=arguments,
    )
    return [driver, fast_lio, rtabmap]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("start_livox_driver", default_value="true"),
            DeclareLaunchArgument("start_fast_lio", default_value="true"),
            DeclareLaunchArgument("localization", default_value="false"),
            DeclareLaunchArgument("lidar_topic", default_value="/livox/lidar"),
            DeclareLaunchArgument(
                "registered_cloud_topic",
                default_value="/fast_lio2/cloud_registered_body",
            ),
            DeclareLaunchArgument("odom_topic", default_value="/fast_lio2/Odometry"),
            DeclareLaunchArgument("base_frame", default_value="body"),
            DeclareLaunchArgument("odom_frame", default_value="camera_init"),
            DeclareLaunchArgument("map_frame", default_value="map"),
            DeclareLaunchArgument("namespace", default_value="g1_lidar_slam"),
            DeclareLaunchArgument("grid_cell_size", default_value="0.05"),
            DeclareLaunchArgument(
                "database_path",
                default_value=os.path.expanduser("~/.ros/g1_lidar_rtabmap.db"),
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
