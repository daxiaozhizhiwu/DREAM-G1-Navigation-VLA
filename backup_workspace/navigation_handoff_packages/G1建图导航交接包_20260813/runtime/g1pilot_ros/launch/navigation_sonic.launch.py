"""RViz/SLAM navigation front-end that delegates all motion to SONIC."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_slam_if_enabled(context, package_share):
    enabled = LaunchConfiguration('use_slam').perform(context).lower()
    if enabled not in ('1', 'true', 'yes', 'on'):
        return []
    try:
        slam_share = get_package_share_directory('slam_toolbox')
    except Exception as exc:
        raise RuntimeError(
            'use_slam:=true requires ros-humble-slam-toolbox. Install it with '
            '"sudo apt-get install ros-humble-slam-toolbox".'
        ) from exc
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slam_share, 'launch', 'online_async_launch.py')
            ),
            launch_arguments={
                'use_sim_time': 'false',
                'slam_params_file': os.path.join(
                    package_share, 'config', 'slam_toolbox_hardware.yaml'
                ),
            }.items(),
        )
    ]


def generate_launch_description():
    share = get_package_share_directory('g1pilot')

    use_sensor_bridge = LaunchConfiguration('use_sensor_bridge')
    use_slam = LaunchConfiguration('use_slam')
    use_rviz = LaunchConfiguration('use_rviz')
    rviz_config = LaunchConfiguration('rviz_config')
    use_operator_console = LaunchConfiguration('use_operator_console')
    enable_navigation = LaunchConfiguration('enable_navigation')
    odom_input_topic = LaunchConfiguration('odom_input_topic')
    cloud_input_topic = LaunchConfiguration('cloud_input_topic')
    raw_map_topic = LaunchConfiguration('map_topic')
    planning_map_topic = LaunchConfiguration('planning_map_topic')
    scan_min_height = LaunchConfiguration('scan_min_height')
    scan_max_height = LaunchConfiguration('scan_max_height')
    odom_output_frame = LaunchConfiguration('odom_output_frame')
    require_operator = LaunchConfiguration('require_operator')

    with open(os.path.join(
            share, 'description_files', 'urdf', 'g1_29dof.urdf')) as stream:
        robot_description = stream.read()

    operator_console_node = Node(
        package='g1pilot',
        executable='operator_console',
        name='operator_console',
        arguments=[
            '--profile', 'real',
            '--raw-map-topic', raw_map_topic,
            '--active-map-topic', planning_map_topic,
        ],
        condition=IfCondition(use_operator_console),
        output='screen',
    )
    shutdown_when_operator_exits = RegisterEventHandler(
        OnProcessExit(
            target_action=operator_console_node,
            on_exit=[
                LogInfo(msg=(
                    'Operator console exited; shutting down the complete '
                    'G1Pilot terminal 2 stack.'
                )),
                EmitEvent(event=Shutdown(
                    reason='operator console exited')),
            ],
        ),
        condition=IfCondition(use_operator_console),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sensor_bridge', default_value='true'),
        # The NX localization and occupancy grid are already in `map`.
        # Running a second SLAM instance would create map->odom->map feedback.
        DeclareLaunchArgument('use_slam', default_value='false'),
        # The operator console already displays the map, scan obstacles,
        # robot pose and goal. Keep the separate RViz process opt-in on real
        # hardware so visualization cannot compete with the control path.
        DeclareLaunchArgument('use_rviz', default_value='false'),
        DeclareLaunchArgument(
            'rviz_config', default_value='navigation_mapping.rviz'),
        # The operator console also owns the approved live/frozen map topic.
        # Headless diagnostics must explicitly override planning_map_topic.
        DeclareLaunchArgument('use_operator_console', default_value='true'),
        # Mapping needs the bridge and editor but must not publish an autonomous
        # path/cmd_vel stream. This switch makes the two operating modes share
        # one UI without running competing navigation nodes.
        DeclareLaunchArgument('enable_navigation', default_value='true'),
        DeclareLaunchArgument(
            'odom_input_topic', default_value='/localization/odom_nav'),
        DeclareLaunchArgument(
            'cloud_input_topic', default_value='/cloud_registered_body_nav'),
        DeclareLaunchArgument(
            'map_topic', default_value='/g1_lidar_slam/map_nav'),
        DeclareLaunchArgument(
            'planning_map_topic', default_value='/g1pilot/navigation_map'),
        DeclareLaunchArgument('scan_min_height', default_value='-0.45'),
        DeclareLaunchArgument('scan_max_height', default_value='0.80'),
        DeclareLaunchArgument('odom_output_frame', default_value='map'),
        DeclareLaunchArgument('require_operator', default_value='true'),
        OpaqueFunction(function=launch_slam_if_enabled, args=[share]),
        Node(
            package='g1pilot',
            executable='g1_sensor_bridge',
            name='g1_sensor_bridge',
            parameters=[{
                'odom_topic': odom_input_topic,
                'cloud_topic': cloud_input_topic,
                'output_frame': odom_output_frame,
                # The NX FAST-LIO pose +X axis is opposite physical G1
                # forward, so pose/twist require pi.  The deployed compact
                # /cloud_registered_body_nav stream has independently been
                # measured against the registered world cloud and already
                # follows the corrected base convention. Rotating it by pi
                # again puts LaserScan on the opposite side of the map.
                'body_yaw_offset': math.pi,
                'cloud_yaw_offset': 0.0,
                'min_height': ParameterValue(
                    scan_min_height, value_type=float),
                'max_height': ParameterValue(
                    scan_max_height, value_type=float),
                'range_max': 8.0,
                # The healthy NX cloud is ~7 Hz but can arrive in short
                # bunches. A 10-Hz/100-ms de-bounce skipped valid frames and
                # reduced workstation /scan to ~3.4 Hz with 1.291-s gaps.
                # 25 Hz keeps a 40-ms burst guard without inventing frames.
                'scan_rate': 25.0,
            }],
            condition=IfCondition(use_sensor_bridge),
            output='screen',
        ),
        Node(
            package='g1pilot',
            executable='dijkstra_planner',
            name='dijkstra_planner',
            parameters=[{
                'odom_topic': '/lidar_odometry/pose_fixed',
                'map_topic': planning_map_topic,
                'goal_topic': '/g1pilot/goal',
                'path_topic': '/g1pilot/path',
                # A measured 0.80 m radius disconnected the indoor G1 map.
                # 0.50 m still covers the body half-width plus margin. Do not
                # auto-drive out of start inflation on the real robot: that
                # recovery direction is independent of the operator's goal.
                # Operator-directed assisted navigation test radius. Local
                # scan emergency stopping remains independently conservative.
                'inflation_radius_m': 0.15,
                # Keep the 0.15-m hard feasibility radius, but strongly prefer
                # the middle of open corridors instead of hugging its edge.
                'clearance_cost_radius_m': 0.50,
                'clearance_cost_weight': 6.0,
                'shortcut_min_clearance_m': 0.25,
                'smooth_min_clearance_m': 0.20,
                'allow_unknown': False,
                'allow_inflated_start_recovery': False,
                'inflated_start_recovery_max_distance_m': 0.55,
                'replan_period': 1.0,
                # Ignore map churn only inside the same 0.45-m zone protected
                # by the live LaserScan hard-stop. Obstacles farther along the
                # route still invalidate it and trigger a full replan.
                'map_replan_near_robot_ignore_distance_m': 0.45,
            }],
            condition=IfCondition(enable_navigation),
            output='screen',
        ),
        Node(
            package='g1pilot',
            executable='nav2point',
            name='nav2point_sonic',
            parameters=[{
                'odom_topic': '/lidar_odometry/pose_fixed',
                'path_topic': '/g1pilot/path',
                'cmd_vel_topic': '/g1pilot/cmd_vel',
                'navigation_odom_topic': '/g1pilot/navigation_odom',
                'scan_topic': '/scan',
                'require_scan': True,
                # MID-360/Faster-LIO body cloud is ~7 Hz on the real NX and
                # has measured healthy gaps up to 0.908 s at the workstation.
                # Keep processing margin above that measured maximum. At
                # vx<=0.25 m/s, 1.05 s permits <=0.263 m travel, within the
                # 1.20->0.55 m avoidance buffer, while multi-second loss stops.
                'scan_timeout': 1.05,
                'require_auto_enable': ParameterValue(
                    require_operator, value_type=bool),
                'auto_enable_timeout': 0.75,
                'vx_limit': 0.25,
                'vy_limit': 0.20,
                'wz_limit': 0.25,
                'keyboard_equivalent_motion': True,
                'turn_in_place_threshold': 0.35,
                'turn_resume_threshold': 0.14,
                # Three 50-Hz recordings show base-yaw response by 0.38 s at
                # worst, a stable loop near 0.96 s, and recorded exit near
                # 0.76 s. Ignore waist-only entry/return transients.
                'minimum_turn_motion_time': 0.60,
                'turn_stand_settle_time': 0.80,
                # Require three consecutive 50-Hz control intervals inside
                # the 5.7-degree completion band before ending a turn. This
                # rejects one-frame IMU drift/backlash crossings.
                'turn_completion_hold_time': 0.06,
                'minimum_turn_command': 0.05,
                'minimum_forward_speed': 0.15,
                # Narrow-door relay2->relay3 uses validated A/D lateral Token
                # primitives. Ordinary legs still publish vy=0.
                'lateral_alignment_tolerance_deg': 15.0,
                'lateral_speed_mps': 0.15,
                'lateral_emergency_distance': 0.20,
                'lateral_obstacle_half_angle_deg': 25.0,
                'waypoint_tolerance': 0.12,
                'lookahead_distance': 0.45,
                'path_projection_search_distance_m': 1.50,
                'cross_track_slowdown_m': 0.20,
                # Default reviewed goals retain the validated loose demo band.
                # Only table2 selects the explicit precision profile below.
                'goal_tolerance': 0.30,
                'goal_trigger_tolerance': 0.20,
                'precision_goal_tolerance': 0.20,
                'precision_goal_trigger_tolerance': 0.15,
                # Position-only reviewed relays trade exact stopping position
                # for continuous doorway traversal. Inspection poses retain
                # the stricter position + final-yaw gate above.
                'position_only_goal_tolerance': 0.35,
                'position_only_goal_trigger_tolerance': 0.20,
                'goal_dwell_time': 1.0,
                # Recorded Token turns have more stopping inertia than a base
                # velocity controller. Use a practical terminal band and a
                # hard time bound instead of reversing indefinitely.
                'goal_yaw_trigger_tolerance': 0.1396263402,
                'goal_yaw_tolerance': 0.2617993878,
                'precision_goal_yaw_trigger_tolerance': 0.0872664626,
                'precision_goal_yaw_tolerance': 0.1396263402,
                'goal_yaw_dwell_time': 0.4,
                'goal_yaw_alignment_timeout': 15.0,
                # Final yaw is a separate stand/turn phase. A sign-changing
                # overshoot stops and settles before a short reverse
                # correction instead of continuing a near-360-degree loop.
                'final_yaw_minimum_turn_time': 0.35,
                'final_yaw_reversal_settle_time': 0.60,
                'final_yaw_completion_hold_time': 0.06,
                'execute_final_yaw': True,
                # Discrete Token motion has a measurable exit/blend tail.
                # Enter one bounded terminal phase, align the collision-checked
                # path tail, advance only with forward_slow, and request stand
                # before the current pose crosses the true goal.
                'terminal_control_enabled': True,
                'terminal_entry_distance': 0.70,
                'terminal_heading_freeze_distance': 0.30,
                # Initial engineering estimates, not claimed calibration.
                # Record median/P95 stop tails before tightening tolerances.
                'forward_normal_tail_distance': 0.14,
                'forward_slow_tail_distance': 0.07,
                # -1 keeps the per-intent fallback until the optional
                # /g1pilot/token_phase source is available and calibrated.
                'forward_normal_entry_tail_distance': -1.0,
                'forward_normal_loop_tail_distance': -1.0,
                'forward_normal_exit_tail_distance': -1.0,
                'forward_slow_entry_tail_distance': -1.0,
                'forward_slow_loop_tail_distance': -1.0,
                'forward_slow_exit_tail_distance': -1.0,
                'terminal_command_latency_sec': 0.08,
                'terminal_localization_margin': 0.03,
                'terminal_velocity_timeout': 0.25,
                'terminal_settle_sec': 0.75,
                'maximum_terminal_attempts': 2,
                'maximum_terminal_duration': 12.0,
                'minimum_reliable_token_displacement': 0.12,
                'minimum_terminal_straight_distance': 0.50,
                'maximum_terminal_tail_deviation': 0.08,
                'terminal_heading_start_tolerance': 0.2617993878,
                'terminal_heading_stop_tolerance': 0.1396263402,
                'terminal_final_yaw_start_tolerance': 0.2617993878,
                'terminal_final_yaw_stop_tolerance': 0.1396263402,
                'terminal_hard_failure_margin': 0.08,
                'terminal_token_phase_timeout': 0.50,
                # Token walking is discrete: an overly wide slowdown band
                # generated commands around its 0.03-m/s intent deadband and
                # caused forward/stand chatter. Keep a useful caution band,
                # but reserve the hard stop for a genuinely close obstacle.
                'avoid_radius': 0.85,
                'emergency_distance': 0.45,
                # During an in-place Token turn, a stationary wall naturally
                # sweeps through the forward scan sector. Only an extreme-close
                # return may interrupt rotation; translation keeps 0.45 m.
                'turn_emergency_distance': 0.20,
                # A value below the Token selector's 0.20-m/s threshold maps
                # the caution band to forward_slow without crossing the
                # command deadband and accidentally requesting stand.
                'caution_forward_speed': 0.15,
                # Reject sparse floor/body returns more aggressively while a
                # real surface still supplies a compact multi-point cluster.
                'front_obstacle_min_points': 4,
                'front_obstacle_distance_band': 0.10,
                'front_obstacle_half_angle_deg': 30.0,
            }],
            condition=IfCondition(enable_navigation),
            output='screen',
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        ),
        operator_console_node,
        shutdown_when_operator_exits,
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', PathJoinSubstitution([
                share, 'rviz', rviz_config])],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])
