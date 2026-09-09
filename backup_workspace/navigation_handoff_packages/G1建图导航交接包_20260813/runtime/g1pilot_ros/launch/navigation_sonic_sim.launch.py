"""Complete localhost-only G1Pilot + SONIC MuJoCo navigation front-end."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("g1pilot")
    use_rviz = LaunchConfiguration("use_rviz")
    vx_limit = LaunchConfiguration("vx_limit")
    minimum_forward_speed = LaunchConfiguration("minimum_forward_speed")
    obstacles = LaunchConfiguration("obstacles")
    map_width = LaunchConfiguration("map_width")
    map_height = LaunchConfiguration("map_height")
    map_resolution = LaunchConfiguration("map_resolution")
    require_operator = LaunchConfiguration("require_operator")
    with open(
        os.path.join(share, "description_files", "urdf", "g1_29dof.urdf")
    ) as stream:
        robot_description = stream.read()

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("vx_limit", default_value="0.25"),
            DeclareLaunchArgument(
                "minimum_forward_speed", default_value="0.25"),
            DeclareLaunchArgument("map_width", default_value="100"),
            DeclareLaunchArgument("map_height", default_value="100"),
            DeclareLaunchArgument("map_resolution", default_value="0.1"),
            DeclareLaunchArgument("require_operator", default_value="false"),
            DeclareLaunchArgument(
                "obstacles",
                default_value="[[1.2,0.55,0.5,0.5],[2.4,-0.55,0.6,0.5]]",
            ),
            Node(
                package="g1pilot",
                executable="create_map",
                name="sonic_sim_map",
                parameters=[{
                    "frame_id": "map",
                    "width": ParameterValue(map_width, value_type=int),
                    "height": ParameterValue(map_height, value_type=int),
                    "resolution": ParameterValue(map_resolution, value_type=float),
                    "obstacles": ParameterValue(obstacles, value_type=str),
                }],
                output="screen",
            ),
            Node(
                package="g1pilot",
                executable="sonic_sim_odometry",
                parameters=[{
                    "bind_host": "127.0.0.1",
                    "port": 5561,
                    "odom_topic": "/lidar_odometry/pose_fixed",
                    "frame_id": "map",
                    "child_frame_id": "pelvis",
                }],
                output="screen",
            ),
            Node(
                package="g1pilot",
                executable="sim_sensor_bridge",
                parameters=[{
                    "host": "127.0.0.1",
                    "port": 5562,
                    "cloud_topic": "/sim/lidar/points",
                    "scan_topic": "/scan",
                    "image_topic": "/camera/head/image_raw",
                    "camera_info_topic": "/camera/head/camera_info",
                }],
                output="screen",
            ),
            Node(
                package="g1pilot",
                executable="dijkstra_planner",
                parameters=[{
                    "odom_topic": "/lidar_odometry/pose_fixed",
                    "map_topic": "/map",
                    "goal_topic": "/g1pilot/goal",
                    "path_topic": "/g1pilot/path",
                    # G1 is roughly 0.45 m wide.  A measured token-route trial
                    # consumed 0.26 m of a 0.60 m margin during turn/exit, so
                    # retain 0.80 m around obstacle footprints in simulation.
                    "inflation_radius_m": 0.80,
                    "allow_inflated_start_recovery": True,
                    "inflated_start_recovery_max_distance_m": 0.95,
                    "allow_unknown": False,
                    "replan_period": 1.0,
                    "map_replan_near_robot_ignore_distance_m": 0.45,
                }],
                output="screen",
            ),
            Node(
                package="g1pilot",
                executable="nav2point",
                name="nav2point_sonic_sim",
                parameters=[{
                    "odom_topic": "/lidar_odometry/pose_fixed",
                    "path_topic": "/g1pilot/path",
                    "cmd_vel_topic": "/g1pilot/cmd_vel",
                    "navigation_odom_topic": "/g1pilot/navigation_odom",
                    "scan_topic": "/scan",
                    "require_scan": True,
                    "scan_timeout": 1.05,
                    "require_auto_enable": ParameterValue(
                        require_operator, value_type=bool),
                    "auto_enable_timeout": 0.75,
                    "vx_limit": ParameterValue(vx_limit, value_type=float),
                    "vy_limit": 0.0,
                    "wz_limit": 0.25,
                    "keyboard_equivalent_motion": True,
                    # Match the real Token navigation state machine so this
                    # simulation exercises the deployment thresholds.
                    "turn_in_place_threshold": 0.44,
                    "turn_resume_threshold": 0.21,
                    "minimum_turn_motion_time": 0.60,
                    "turn_stand_settle_time": 0.80,
                    "turn_completion_hold_time": 0.06,
                    "minimum_turn_command": 0.05,
                    "minimum_forward_speed": ParameterValue(
                        minimum_forward_speed, value_type=float),
                    "waypoint_tolerance": 0.20,
                    "lookahead_distance": 0.70,
                    "goal_tolerance": 0.30,
                    "goal_trigger_tolerance": 0.12,
                    "goal_dwell_time": 1.0,
                    "goal_yaw_trigger_tolerance": 0.1396263402,
                    "goal_yaw_tolerance": 0.2617993878,
                    "goal_yaw_dwell_time": 0.4,
                    "goal_yaw_alignment_timeout": 5.0,
                    "execute_final_yaw": True,
                    "avoid_radius": 0.85,
                    "emergency_distance": 0.45,
                    "caution_forward_speed": 0.15,
                    "front_obstacle_min_points": 4,
                    "front_obstacle_distance_band": 0.10,
                    "front_obstacle_half_angle_deg": 30.0,
                }],
                output="screen",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": robot_description}],
                output="screen",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=[
                    "-d",
                    os.path.join(share, "rviz", "navigation_mapping.rviz"),
                    "--ros-args",
                    "-r",
                    "/g1_lidar_slam/map_nav:=/map",
                ],
                condition=IfCondition(use_rviz),
                output="screen",
            ),
        ]
    )
