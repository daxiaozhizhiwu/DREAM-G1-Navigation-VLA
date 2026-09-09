#!/usr/bin/env python3
import math
import time
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.time import Time
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import Joy, LaserScan
from visualization_msgs.msg import Marker
from std_msgs.msg import Header, Bool, Float32, String
from tf2_ros import Buffer, TransformException, TransformListener

from .arrival_gate import (
    ArrivalAction,
    GoalArrivalGate,
    normalize_angle,
    same_goal_pose,
)
from .frame_utils import (
    quaternion_orientation_is_set,
    transform_planar_pose,
    yaw_from_quaternion,
)
from .operator_interlock import OperatorInterlock
from .turn_execution_gate import TurnExecutionGate


def supported_sector_distance(
    scan_points,
    *,
    angle_limit,
    minimum_points=3,
    distance_band=0.12,
):
    """Return the nearest range backed by a small cluster of scan returns.

    Projected 3-D lidar clouds occasionally contain one low, isolated return
    on otherwise clear floor.  Using the absolute minimum range makes that
    single return indistinguishable from a wall and repeatedly drops the
    Token controller back to stand.  A real surface still contributes several
    nearby ranges; require that spatial support without averaging the obstacle
    farther away.
    """

    distances = sorted(
        float(distance)
        for distance, angle in scan_points
        if abs(float(angle)) < angle_limit and math.isfinite(float(distance))
    )
    minimum_points = max(1, int(minimum_points))
    if len(distances) < minimum_points:
        return math.inf
    for index, distance in enumerate(distances):
        supported = 1
        for candidate in distances[index + 1:]:
            if candidate - distance > distance_band:
                break
            supported += 1
            if supported >= minimum_points:
                return distance
    return math.inf


def temporal_median_distance(distances):
    """Reject one-frame range spikes while retaining a conservative median."""

    values = sorted(float(value) for value in distances)
    if not values:
        return math.inf
    return values[len(values) // 2]


def select_lookahead_point(path, start_index, robot_x, robot_y, distance_m):
    """Select heading target independently from waypoint index advancement."""
    if not path:
        raise ValueError('path must not be empty')
    start_index = max(0, min(int(start_index), len(path) - 1))
    for point in path[start_index:]:
        if math.hypot(point[0] - robot_x, point[1] - robot_y) >= distance_m:
            return point
    return path[-1]


def nearest_forward_path_index(
    path, start_index, robot_x, robot_y, maximum_arc_length_m
):
    """Advance monotonically to the closest point in a bounded path prefix."""
    if not path:
        raise ValueError('path must not be empty')
    start_index = max(0, min(int(start_index), len(path) - 1))
    maximum_arc_length_m = max(0.0, float(maximum_arc_length_m))
    candidates = [start_index]
    travelled = 0.0
    for index in range(start_index + 1, len(path)):
        travelled += math.hypot(
            path[index][0] - path[index - 1][0],
            path[index][1] - path[index - 1][1],
        )
        if travelled > maximum_arc_length_m:
            break
        candidates.append(index)
    return min(
        candidates,
        key=lambda index: math.hypot(
            path[index][0] - robot_x,
            path[index][1] - robot_y,
        ),
    )


class Nav2Point(Node):
    def __init__(self):
        super().__init__('nav2point')
        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('pos_kp', 0.8)
        self.declare_parameter('yaw_kp', 1.5)
        self.declare_parameter('waypoint_tolerance', 0.20)
        self.declare_parameter('lookahead_distance', 0.70)
        self.declare_parameter('path_projection_search_distance_m', 1.50)
        self.declare_parameter('cross_track_slowdown_m', 0.20)
        self.declare_parameter('goal_tolerance', 0.10)
        self.declare_parameter('goal_trigger_tolerance', 0.08)
        self.declare_parameter('position_only_goal_tolerance', 0.30)
        self.declare_parameter('position_only_goal_trigger_tolerance', 0.20)
        self.declare_parameter('goal_dwell_time', 0.5)
        self.declare_parameter(
            'goal_yaw_trigger_tolerance', math.radians(5.0))
        self.declare_parameter(
            'goal_yaw_tolerance', math.radians(7.0))
        self.declare_parameter('goal_yaw_dwell_time', 0.5)
        self.declare_parameter('goal_yaw_alignment_timeout', 5.0)
        self.declare_parameter('execute_final_yaw', False)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('odom_topic', '/lidar_odometry/pose_fixed')
        self.declare_parameter('joy_topic', '/g1pilot/auto_joy')
        self.declare_parameter('cmd_vel_topic', '/g1pilot/cmd_vel')
        self.declare_parameter(
            'token_turn_error_topic', '/g1pilot/token_turn_error')
        self.declare_parameter('path_topic', '/g1pilot/path')
        self.declare_parameter('auto_enable_topic', '/g1pilot/auto_enable')
        self.declare_parameter(
            'emergency_stop_topic', '/g1pilot/emergency_stop')
        self.declare_parameter('goal_reached_topic', '/g1pilot/goal_reached')
        self.declare_parameter('require_auto_enable', False)
        self.declare_parameter('auto_enable_timeout', 0.75)
        self.declare_parameter('odom_timeout', 0.50)
        self.declare_parameter(
            'navigation_odom_topic', '/g1pilot/navigation_odom')
        self.declare_parameter('vx_limit', 0.6)
        self.declare_parameter('vy_limit', 0.6)
        self.declare_parameter('wz_limit', 0.5)
        self.declare_parameter('keyboard_equivalent_motion', False)
        self.declare_parameter('turn_in_place_threshold', 0.18)
        self.declare_parameter('turn_resume_threshold', 0.10)
        self.declare_parameter('minimum_turn_motion_time', 0.60)
        self.declare_parameter('turn_stand_settle_time', 0.80)
        self.declare_parameter('turn_completion_hold_time', 0.06)
        self.declare_parameter('minimum_turn_command', 0.05)
        self.declare_parameter('minimum_forward_speed', 0.10)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('require_scan', False)
        self.declare_parameter('scan_timeout', 0.50)
        self.declare_parameter('avoid_radius', 1.20)
        self.declare_parameter('emergency_distance', 0.45)
        # In-place rotation does not translate the footprint toward the
        # obstacle. A wall sweeping through the forward lidar sector must not
        # interrupt the turn every 20 ms; retain only an extreme-close stop.
        self.declare_parameter('turn_emergency_distance', 0.20)
        self.declare_parameter('caution_forward_speed', 0.15)
        self.declare_parameter('repulsion_gain', 0.85)
        self.declare_parameter('front_obstacle_min_points', 3)
        self.declare_parameter('front_obstacle_distance_band', 0.12)
        self.declare_parameter('front_obstacle_half_angle_deg', 38.0)
        self.declare_parameter('require_localization_confidence', False)
        self.declare_parameter(
            'localization_confidence_topic', '/localization_3d_confidence')
        self.declare_parameter('localization_confidence_threshold', 0.70)
        self.declare_parameter('localization_confidence_timeout', 1.0)
        
        self.rate = self.get_parameter('publish_rate').value
        self.pos_kp = self.get_parameter('pos_kp').value
        self.yaw_kp = self.get_parameter('yaw_kp').value
        self.wp_tol = self.get_parameter('waypoint_tolerance').value
        self.lookahead_distance = float(
            self.get_parameter('lookahead_distance').value)
        self.path_projection_search_distance = float(
            self.get_parameter('path_projection_search_distance_m').value)
        self.cross_track_slowdown = float(
            self.get_parameter('cross_track_slowdown_m').value)
        self.goal_tol = self.get_parameter('goal_tolerance').value
        self.goal_trigger_tol = float(
            self.get_parameter('goal_trigger_tolerance').value)
        self.position_only_goal_tol = float(
            self.get_parameter('position_only_goal_tolerance').value)
        self.position_only_goal_trigger_tol = float(
            self.get_parameter(
                'position_only_goal_trigger_tolerance').value)
        self.goal_dwell_time = float(
            self.get_parameter('goal_dwell_time').value)
        self.goal_yaw_trigger_tol = float(
            self.get_parameter('goal_yaw_trigger_tolerance').value)
        self.goal_yaw_tol = float(
            self.get_parameter('goal_yaw_tolerance').value)
        self.goal_yaw_dwell_time = float(
            self.get_parameter('goal_yaw_dwell_time').value)
        self.goal_yaw_alignment_timeout = float(
            self.get_parameter('goal_yaw_alignment_timeout').value)
        self.execute_final_yaw = bool(
            self.get_parameter('execute_final_yaw').value)
        self.arrival_gate = GoalArrivalGate(
            trigger_tolerance_m=self.goal_trigger_tol,
            final_tolerance_m=float(self.goal_tol),
            dwell_time_s=self.goal_dwell_time,
            yaw_trigger_tolerance_rad=self.goal_yaw_trigger_tol,
            yaw_final_tolerance_rad=self.goal_yaw_tol,
            yaw_dwell_time_s=self.goal_yaw_dwell_time,
            yaw_alignment_timeout_s=self.goal_yaw_alignment_timeout,
        )
        self.position_only_arrival_gate = GoalArrivalGate(
            trigger_tolerance_m=self.position_only_goal_trigger_tol,
            final_tolerance_m=self.position_only_goal_tol,
            dwell_time_s=self.goal_dwell_time,
            # Yaw is disabled for this gate; valid placeholder limits are
            # still required by GoalArrivalGate's constructor contract.
            yaw_trigger_tolerance_rad=self.goal_yaw_trigger_tol,
            yaw_final_tolerance_rad=self.goal_yaw_tol,
            yaw_dwell_time_s=self.goal_yaw_dwell_time,
            yaw_alignment_timeout_s=self.goal_yaw_alignment_timeout,
        )
        self.frame_id = self.get_parameter('frame_id').value
        self.joy_topic = self.get_parameter('joy_topic').value
        self.cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        self.path_topic = self.get_parameter('path_topic').value
        self.vx_lim = self.get_parameter('vx_limit').value
        self.vy_lim = self.get_parameter('vy_limit').value
        self.wz_lim = self.get_parameter('wz_limit').value
        self.keyboard_equivalent_motion = bool(
            self.get_parameter('keyboard_equivalent_motion').value)
        self.turn_in_place_threshold = float(
            self.get_parameter('turn_in_place_threshold').value)
        self.turn_resume_threshold = float(
            self.get_parameter('turn_resume_threshold').value)
        self.minimum_turn_motion_time = float(
            self.get_parameter('minimum_turn_motion_time').value)
        self.turn_stand_settle_time = float(
            self.get_parameter('turn_stand_settle_time').value)
        self.turn_completion_hold_time = float(
            self.get_parameter('turn_completion_hold_time').value)
        self.minimum_turn_command = float(
            self.get_parameter('minimum_turn_command').value)
        self.minimum_forward_speed = float(
            self.get_parameter('minimum_forward_speed').value)
        self.require_scan = bool(self.get_parameter('require_scan').value)
        self.scan_timeout = float(
            self.get_parameter('scan_timeout').value)
        if not 0.0 < self.turn_in_place_threshold < math.pi:
            raise ValueError('turn_in_place_threshold must be in (0, pi)')
        if not 0.0 < self.turn_resume_threshold < self.turn_in_place_threshold:
            raise ValueError(
                'turn_resume_threshold must be positive and smaller than '
                'turn_in_place_threshold')
        if self.lookahead_distance <= self.wp_tol:
            raise ValueError(
                'lookahead_distance must be greater than waypoint_tolerance')
        if self.path_projection_search_distance <= self.lookahead_distance:
            raise ValueError(
                'path projection search distance must exceed lookahead distance')
        if self.cross_track_slowdown <= 0.0:
            raise ValueError('cross_track_slowdown_m must be positive')
        if self.minimum_turn_motion_time <= 0.0:
            raise ValueError('minimum_turn_motion_time must be positive')
        if self.turn_stand_settle_time <= 0.0:
            raise ValueError('turn_stand_settle_time must be positive')
        if self.turn_completion_hold_time <= 0.0:
            raise ValueError('turn_completion_hold_time must be positive')
        if not 0.0 < self.minimum_turn_command <= self.wz_lim:
            raise ValueError('minimum_turn_command must be in (0, wz_limit]')
        self.turn_execution_gate = TurnExecutionGate(
            start_threshold_rad=self.turn_in_place_threshold,
            stop_threshold_rad=self.turn_resume_threshold,
            minimum_turn_time_s=self.minimum_turn_motion_time,
            settle_time_s=self.turn_stand_settle_time,
            completion_hold_time_s=self.turn_completion_hold_time,
        )
        if not 0.0 <= self.minimum_forward_speed <= self.vx_lim:
            raise ValueError(
                'minimum_forward_speed must be in [0, vx_limit]')
        if self.scan_timeout <= 0.0:
            raise ValueError('scan_timeout must be positive')
        self.auto_enable_topic = self.get_parameter('auto_enable_topic').value
        self.require_auto_enable = bool(
            self.get_parameter('require_auto_enable').value)
        self.emergency_stop_topic = self.get_parameter(
            'emergency_stop_topic').value
        self.operator_interlock = OperatorInterlock(
            require_enable=self.require_auto_enable,
            heartbeat_timeout_s=float(
                self.get_parameter('auto_enable_timeout').value),
        )
        # Preserve the existing standalone/simulation behavior when the
        # operator heartbeat is explicitly not required.  Emergency-stop
        # messages are still honored immediately in that mode.
        if not self.require_auto_enable:
            self.operator_interlock.update_emergency_stop(False)
        self.odom_timeout = float(self.get_parameter('odom_timeout').value)
        self.avoid_radius = float(self.get_parameter('avoid_radius').value)
        self.emergency_distance = float(
            self.get_parameter('emergency_distance').value)
        self.turn_emergency_distance = float(
            self.get_parameter('turn_emergency_distance').value)
        self.caution_forward_speed = float(
            self.get_parameter('caution_forward_speed').value)
        self.repulsion_gain = float(
            self.get_parameter('repulsion_gain').value)
        self.front_obstacle_min_points = int(
            self.get_parameter('front_obstacle_min_points').value)
        self.front_obstacle_distance_band = float(
            self.get_parameter('front_obstacle_distance_band').value)
        self.front_obstacle_half_angle = math.radians(float(
            self.get_parameter('front_obstacle_half_angle_deg').value))
        if self.front_obstacle_min_points < 1:
            raise ValueError('front_obstacle_min_points must be at least 1')
        if not 0.0 < self.caution_forward_speed <= self.vx_lim:
            raise ValueError(
                'caution_forward_speed must be in (0, vx_limit]')
        if not 0.0 < self.turn_emergency_distance <= self.emergency_distance:
            raise ValueError(
                'turn_emergency_distance must be positive and no greater '
                'than emergency_distance')
        if self.front_obstacle_distance_band < 0.0:
            raise ValueError(
                'front_obstacle_distance_band must be non-negative')
        if not 0.0 < self.front_obstacle_half_angle < math.pi / 2.0:
            raise ValueError(
                'front_obstacle_half_angle_deg must be in (0, 90)')
        self.require_localization_confidence = bool(
            self.get_parameter('require_localization_confidence').value)
        self.localization_confidence_threshold = float(
            self.get_parameter('localization_confidence_threshold').value)
        self.localization_confidence_timeout = float(
            self.get_parameter('localization_confidence_timeout').value)
        self.localization_confidence = None
        self.last_localization_confidence_time = 0.0
        self.last_localization_warning = 0.0

        qos = QoSProfile(depth=10)
        self.sub_odom = self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.cb_odom, qos)
        self.sub_auto_enable = self.create_subscription(Bool, self.auto_enable_topic, self.cb_auto_enable, qos)
        self.sub_emergency_stop = self.create_subscription(
            Bool, self.emergency_stop_topic, self.cb_emergency_stop, qos)
        self.sub_path = self.create_subscription(Path, self.path_topic, self.cb_path, qos)
        self.sub_scan = self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self.cb_scan, qos)
        self.sub_localization_confidence = self.create_subscription(
            Float32,
            self.get_parameter('localization_confidence_topic').value,
            self.cb_localization_confidence,
            qos)
        self.pub_joy = self.create_publisher(Joy, self.joy_topic, qos)
        self.pub_cmd_vel = self.create_publisher(
            Twist, self.cmd_vel_topic, qos)
        self.pub_token_turn_error = self.create_publisher(
            Float32,
            self.get_parameter('token_turn_error_topic').value,
            qos)
        self.pub_navigation_odom = self.create_publisher(
            Odometry,
            self.get_parameter('navigation_odom_topic').value,
            qos)
        self.pub_goal_reached = self.create_publisher(
            Bool, self.get_parameter('goal_reached_topic').value, qos)
        self.pub_navigation_state = self.create_publisher(
            String, '/g1pilot/navigation_state', qos)
        self.pub_wp_marker = self.create_publisher(Marker, '/g1pilot/waypoint_marker', qos)
        self.pub_goal_marker = self.create_publisher(Marker, '/g1pilot/goal_marker', qos)
        self.timer = self.create_timer(1.0 / self.rate, self.loop)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.have_pose = False
        self.raw_pose = (0.0, 0.0, 0.0)
        self.raw_pose_frame = ''
        self.last_odom_time = 0.0
        self.auto_enabled = False
        self.path = []
        self.path_frame = self.frame_id
        self.goal_yaw = None
        self.goal_completion_announced = False
        self.idx = 0
        self.x = self.y = self.yaw = 0.0
        self.scan_points = []
        self.front_obstacle_history = deque(maxlen=3)
        self.last_scan_time = None
        self.turning_in_place = False

        self.logged_no_pose = False
        self.logged_no_path = False
        self.logged_end_path = False
        self.last_tf_warning = 0.0
        self.last_scan_warning = 0.0
        self.last_avoidance_stop_warning = 0.0
        self.navigation_state = ''

    def set_navigation_state(self, state):
        state = str(state)
        if state == getattr(self, 'navigation_state', ''):
            return
        self.navigation_state = state
        publisher = getattr(self, 'pub_navigation_state', None)
        if publisher is not None:
            publisher.publish(String(data=state))
            self.get_logger().info(f'Navigation state: {state}')

    def cb_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        self.raw_pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw_from_quaternion(q.x, q.y, q.z, q.w),
        )
        self.raw_pose_frame = msg.header.frame_id or self.frame_id
        self.last_odom_time = time.monotonic()
        self.have_pose = True
        self.logged_no_pose = False

    def update_pose(self, target_frame):
        if (
            not self.have_pose
            or time.monotonic() - self.last_odom_time > self.odom_timeout
        ):
            return False
        x, y, yaw = self.raw_pose
        if self.raw_pose_frame != target_frame:
            try:
                transform = self.tf_buffer.lookup_transform(
                    target_frame, self.raw_pose_frame, Time())
            except TransformException as exc:
                now = time.monotonic()
                if now - self.last_tf_warning >= 1.0:
                    self.get_logger().warn(
                        f'Cannot transform {self.raw_pose_frame} to '
                        f'{target_frame}: {exc}')
                    self.last_tf_warning = now
                return False
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            transform_yaw = yaw_from_quaternion(
                rotation.x, rotation.y, rotation.z, rotation.w)
            x, y, yaw = transform_planar_pose(
                x, y, yaw,
                float(translation.x), float(translation.y), transform_yaw)
        self.x, self.y, self.yaw = x, y, yaw
        self.publish_navigation_pose(target_frame)
        return True

    def publish_navigation_pose(self, frame_id):
        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = frame_id
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = math.sin(self.yaw / 2.0)
        odom.pose.pose.orientation.w = math.cos(self.yaw / 2.0)
        self.pub_navigation_odom.publish(odom)

    def cb_auto_enable(self, msg: Bool):
        self.auto_enabled = msg.data
        self.operator_interlock.update_enable(
            msg.data, time.monotonic())

    def cb_emergency_stop(self, msg: Bool):
        self.operator_interlock.update_emergency_stop(msg.data)
        if msg.data:
            self.reset_arrival_gates()
            self.reset_turn_execution()
            self.front_obstacle_history.clear()

    def reset_arrival_gates(self):
        self.arrival_gate.reset()
        position_only_gate = getattr(self, 'position_only_arrival_gate', None)
        if position_only_gate is not None:
            position_only_gate.reset()

    def reset_turn_execution(self):
        self.turning_in_place = False
        gate = getattr(self, 'turn_execution_gate', None)
        if gate is not None:
            gate.reset()

    def cb_localization_confidence(self, msg: Float32):
        self.localization_confidence = float(msg.data)
        self.last_localization_confidence_time = time.monotonic()

    def localization_is_valid(self, now):
        if not self.require_localization_confidence:
            return True
        age = now - self.last_localization_confidence_time
        valid = (
            self.localization_confidence is not None
            and math.isfinite(self.localization_confidence)
            and age <= self.localization_confidence_timeout
            and self.localization_confidence >=
            self.localization_confidence_threshold
        )
        if not valid and now - self.last_localization_warning >= 1.0:
            value = (
                'missing' if self.localization_confidence is None
                else f'{self.localization_confidence:.3f}')
            self.get_logger().warn(
                f'Global localization confidence invalid: value={value}, '
                f'age={age:.2f}s, required>='
                f'{self.localization_confidence_threshold:.3f} and '
                f'age<={self.localization_confidence_timeout:.2f}s; stopping.')
            self.last_localization_warning = now
        return valid

    def cb_scan(self, msg: LaserScan):
        points=[]
        angle=float(msg.angle_min)
        for distance in msg.ranges:
            if math.isfinite(distance) and msg.range_min <= distance <= self.avoid_radius:
                points.append((float(distance), angle))
            angle += float(msg.angle_increment)
        self.scan_points=points
        self.front_obstacle_history.append(supported_sector_distance(
            points,
            angle_limit=self.front_obstacle_half_angle,
            minimum_points=self.front_obstacle_min_points,
            distance_band=self.front_obstacle_distance_band,
        ))
        self.last_scan_time=time.monotonic()

    def scan_is_fresh(self, now):
        return (
            self.last_scan_time is not None
            and now - self.last_scan_time <= self.scan_timeout
        )

    def apply_local_avoidance(
        self,
        vx,
        vy,
        wz,
        *,
        forward_only=False,
        stop_on_emergency=False,
        emergency_distance=None,
    ):
        if not self.scan_points:
            return vx,vy,wz,False
        rep_x=rep_y=0.0
        history = getattr(self, 'front_obstacle_history', None)
        front = (
            temporal_median_distance(history)
            if history
            else supported_sector_distance(
                self.scan_points,
                angle_limit=self.front_obstacle_half_angle,
                minimum_points=self.front_obstacle_min_points,
                distance_band=self.front_obstacle_distance_band,
            )
        )
        left=right=math.inf
        for distance,angle in self.scan_points:
            weight=(1.0/distance - 1.0/self.avoid_radius) / max(distance,0.1)
            rep_x -= weight*math.cos(angle)
            rep_y -= weight*math.sin(angle)
            if math.radians(15) < angle < math.radians(100):
                left=min(left,distance)
            if -math.radians(100) < angle < -math.radians(15):
                right=min(right,distance)

        # The real Token controller can execute only one primitive at a time.
        # Potential-field repulsion cannot produce a simultaneous corrective
        # sidestep there; it only turns sparse lidar noise into forward/stand
        # chatter.  The global inflated path supplies steering, while this
        # supported front range remains the independent live stop boundary.
        if not forward_only:
            norm=math.hypot(rep_x,rep_y)
            if norm > 1e-6:
                rep_x/=norm
                rep_y/=norm
                strength=min(1.0, norm/8.0)
                vx += self.repulsion_gain*strength*rep_x
                vy += self.repulsion_gain*strength*rep_y

        stop_distance = (
            self.emergency_distance
            if emergency_distance is None
            else float(emergency_distance)
        )
        if front < stop_distance:
            if stop_on_emergency:
                # The Token controller can execute only one primitive at a
                # time.  Reversing a planner-requested in-place turn here
                # creates positive feedback: measured yaw moves away from the
                # path heading, so the robot can rotate indefinitely.  It is
                # also unsafe to invent a backwards escape on a frozen map.
                return 0.0,0.0,0.0,True
            vx=min(vx,0.0)
            direction=1.0 if left > right else -1.0
            vy=direction*min(self.vy_lim,0.35)
            wz=direction*min(self.wz_lim,0.35)
        elif front < self.avoid_radius:
            if forward_only:
                # The real controller cannot realize arbitrary velocity
                # magnitudes: it selects recorded normal/slow Token clips.
                # Continuous scaling used to cross the adapter's 0.03-m/s
                # deadband and become an unintended stand command. Emit one
                # explicit, non-zero caution level; the Token selector maps it
                # to forward_slow until the supported obstacle clears.
                if vx > 0.0:
                    vx=min(vx,self.caution_forward_speed)
            else:
                scale=max(0.0,min(1.0,
                    (front-stop_distance) /
                    (self.avoid_radius-stop_distance)))
                vx=min(vx,self.vx_lim*scale)

        limited_vx=max(-self.vx_lim,min(self.vx_lim,vx))
        if forward_only:
            limited_vx=max(0.0,limited_vx)
        return (
            limited_vx,
            max(-self.vy_lim,min(self.vy_lim,vy)),
            max(-self.wz_lim,min(self.wz_lim,wz)),
            False,
        )

    def cb_path(self, msg: Path):
        new_path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        new_frame = msg.header.frame_id if msg.header.frame_id else self.frame_id
        new_goal_yaw = None
        if msg.poses:
            orientation = msg.poses[-1].pose.orientation
            if quaternion_orientation_is_set(
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            ):
                new_goal_yaw = yaw_from_quaternion(
                    orientation.x,
                    orientation.y,
                    orientation.z,
                    orientation.w,
                )
        if not self.execute_final_yaw:
            new_goal_yaw = None
        same_goal = same_goal_pose(
            self.path[-1] if self.path else None,
            self.goal_yaw,
            self.path_frame,
            new_path[-1] if new_path else None,
            new_goal_yaw,
            new_frame,
        )
        self.path = new_path
        self.path_frame = new_frame
        self.goal_yaw = new_goal_yaw
        if not same_goal:
            self.reset_arrival_gates()
            self.goal_completion_announced = False
            self.reset_turn_execution()
        if same_goal and new_path and self.have_pose:
            # A live map may legitimately produce a replacement path. Start
            # at the first point beyond the already reached neighborhood,
            # rather than making the robot chase the new path's start cell.
            self.idx = min(
                range(len(new_path)),
                key=lambda index: math.hypot(
                    new_path[index][0] - self.x,
                    new_path[index][1] - self.y,
                ),
            )
            while (
                self.idx < len(new_path) - 1
                and math.hypot(
                    new_path[self.idx][0] - self.x,
                    new_path[self.idx][1] - self.y,
                ) <= self.wp_tol
            ):
                self.idx += 1
        else:
            self.idx = 0
        self.logged_no_path = False
        self.logged_end_path = False
        if self.path:
            self.publish_goal_marker(self.path[-1][0], self.path[-1][1])

    def publish_goal_marker(self, gx, gy):
        m = Marker()
        m.header.frame_id = self.path_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'g1pilot_goal'
        m.id = 1
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = gx
        m.pose.position.y = gy
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.12
        m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 1.0, 0.0, 0.9
        self.pub_goal_marker.publish(m)

    def publish_wp_marker(self, wx, wy):
        m = Marker()
        m.header.frame_id = self.path_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'g1pilot_wp'
        m.id = 2
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = wx
        m.pose.position.y = wy
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.10
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.6, 0.0, 0.9
        self.pub_wp_marker.publish(m)

    def publish_velocity(self, vx, vy, wz, turn_error=0.0):
        """Publish ROS-standard body velocity and the legacy simulator Joy."""

        command = Twist()
        command.linear.x = float(vx)
        command.linear.y = float(vy)
        command.angular.z = float(wz)
        self.pub_cmd_vel.publish(command)
        self.pub_token_turn_error.publish(Float32(data=float(turn_error)))

        joy = Joy()
        joy.header.stamp = self.get_clock().now().to_msg()
        axes = [0.0] * 8
        buttons = [0] * 14
        if self.vx_lim > 0.0:
            axes[1] = max(-1.0, min(1.0, -vx / self.vx_lim))
        if self.vy_lim > 0.0:
            axes[0] = max(-1.0, min(1.0, -vy / self.vy_lim))
        if self.wz_lim > 0.0:
            axes[2] = max(-1.0, min(1.0, -wz / self.wz_lim))
        if abs(vx) + abs(vy) + abs(wz) > 1.0e-6:
            buttons[8] = 1
        joy.axes = axes
        joy.buttons = buttons
        self.pub_joy.publish(joy)

    def loop(self):
        try:
            pose_frame = self.path_frame if self.path else self.frame_id
            if not self.update_pose(pose_frame):
                self.set_navigation_state('HOLD_ODOMETRY')
                self.reset_arrival_gates()
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                if not self.logged_no_pose:
                    self.get_logger().warn(
                        'Navigation pose is missing, stale, or not transformable; '
                        'commanding stop.')
                    self.logged_no_pose = True
                return

            now = time.monotonic()
            if not self.localization_is_valid(now):
                self.set_navigation_state('HOLD_LOCALIZATION')
                self.reset_arrival_gates()
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                return

            if not self.operator_interlock.motion_allowed(now):
                self.set_navigation_state(
                    f'HOLD_{self.operator_interlock.reason(now)}')
                self.reset_arrival_gates()
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                return

            if not self.path:
                self.set_navigation_state('HOLD_NO_PATH')
                self.reset_arrival_gates()
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                if not self.logged_no_path:
                    self.get_logger().warn('No path available.')
                    self.logged_no_path = True
                return

            if self.require_scan and not self.scan_is_fresh(now):
                self.set_navigation_state('HOLD_SCAN_STALE')
                self.reset_arrival_gates()
                self.reset_turn_execution()
                if hasattr(self, 'front_obstacle_history'):
                    self.front_obstacle_history.clear()
                self.publish_velocity(0.0, 0.0, 0.0)
                if now - self.last_scan_warning >= 1.0:
                    age = (
                        'missing' if self.last_scan_time is None
                        else f'{now - self.last_scan_time:.2f}s old'
                    )
                    self.get_logger().error(
                        f'LaserScan is {age}; navigation stopped. '
                        'Fresh obstacle data is required.')
                    self.last_scan_warning = now
                return

            if self.idx >= len(self.path):
                self.set_navigation_state('HOLD_PATH_END')
                self.reset_arrival_gates()
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                if not self.logged_end_path:
                    self.get_logger().warn('Reached the end of the path.')
                    self.logged_end_path = True
                return

            self.logged_no_pose = False
            self.logged_no_path = False
            self.logged_end_path = False

            self.idx = nearest_forward_path_index(
                self.path,
                self.idx,
                self.x,
                self.y,
                self.path_projection_search_distance,
            )
            path_tracking_error = math.hypot(
                self.path[self.idx][0] - self.x,
                self.path[self.idx][1] - self.y,
            )
            wx, wy = self.path[self.idx]
            dx = wx - self.x
            dy = wy - self.y
            dist_wp = math.hypot(dx, dy)

            while self.idx < len(self.path) - 1 and dist_wp <= self.wp_tol:
                self.idx += 1
                wx, wy = self.path[self.idx]
                dx = wx - self.x
                dy = wy - self.y
                dist_wp = math.hypot(dx, dy)

            heading_x, heading_y = select_lookahead_point(
                self.path,
                self.idx,
                self.x,
                self.y,
                self.lookahead_distance,
            )
            self.publish_wp_marker(heading_x, heading_y)

            dist_goal = math.hypot(self.path[-1][0] - self.x, self.path[-1][1] - self.y)

            yaw_requested = self.execute_final_yaw and self.goal_yaw is not None
            goal_yaw = self.goal_yaw if yaw_requested else self.yaw
            final_yaw_err = normalize_angle(goal_yaw - self.yaw)
            active_arrival_gate = (
                self.arrival_gate
                if yaw_requested else self.position_only_arrival_gate
            )
            arrival_action = active_arrival_gate.update(
                dist_goal,
                final_yaw_err,
                time.monotonic(),
                require_yaw=yaw_requested,
            )
            if arrival_action in (
                ArrivalAction.HOLD_POSITION,
                ArrivalAction.HOLD_YAW,
            ):
                self.set_navigation_state('HOLD_ARRIVAL_DWELL')
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                return
            if arrival_action == ArrivalAction.ALIGN_YAW:
                self.set_navigation_state('ALIGN_FINAL_YAW')
                self.reset_turn_execution()
                final_wz = max(
                    -self.wz_lim,
                    min(self.wz_lim, self.yaw_kp * final_yaw_err),
                )
                _,_,final_wz,avoidance_stopped=self.apply_local_avoidance(
                    0.0,
                    0.0,
                    final_wz,
                    forward_only=self.keyboard_equivalent_motion,
                    stop_on_emergency=self.keyboard_equivalent_motion,
                    emergency_distance=(
                        self.turn_emergency_distance
                        if self.keyboard_equivalent_motion else None
                    ),
                )
                if avoidance_stopped:
                    if now - self.last_avoidance_stop_warning >= 1.0:
                        self.get_logger().warning(
                            'Obstacle inside emergency distance; final yaw '
                            'alignment stopped without reversing direction.')
                        self.last_avoidance_stop_warning = now
                self.publish_velocity(
                    0.0, 0.0, final_wz, turn_error=final_yaw_err)
                return
            if arrival_action == ArrivalAction.REACHED:
                self.set_navigation_state('GOAL_REACHED')
                self.reset_turn_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                if not self.goal_completion_announced:
                    self.pub_goal_reached.publish(Bool(data=True))
                    self.goal_completion_announced = True
                    timeout_text = (
                        f'; final yaw alignment stopped at the '
                        f'{self.goal_yaw_alignment_timeout:.1f} s limit'
                        if active_arrival_gate.yaw_alignment_timed_out
                        else ''
                    )
                    self.get_logger().info(
                        f'Goal pose reached and hold enabled: '
                        f'distance {dist_goal:.3f} m, '
                        f'yaw error {math.degrees(final_yaw_err):.2f} deg; '
                        f'position dwell {self.goal_dwell_time:.2f} s, '
                        f'yaw dwell {self.goal_yaw_dwell_time:.2f} s'
                        f'{timeout_text}')
                return

            desired_yaw = math.atan2(
                heading_y - self.y, heading_x - self.x)
            yaw_err = desired_yaw - self.yaw
            while yaw_err > math.pi:
                yaw_err -= 2 * math.pi
            while yaw_err < -math.pi:
                yaw_err += 2 * math.pi

            # FAST-LIO odometry fuses the body IMU with lidar registration.
            # Recompute this command every timer tick so the continuous turn
            # primitive is stopped by measured yaw, not by a prerecorded
            # angle or elapsed time.
            wz = max(-self.wz_lim, min(self.wz_lim, self.yaw_kp * yaw_err))
            if self.keyboard_equivalent_motion:
                # The physical keyboard controller emits one primitive at a
                # time: Q/E rotate in place and W advances in the facing
                # direction.  Preserve that command contract for simulation
                # instead of asking the full-body planner to strafe and turn
                # simultaneously.
                turn_decision = self.turn_execution_gate.update(yaw_err, now)
                self.turning_in_place = turn_decision.mode == 'turn'
                if turn_decision.mode == 'settle':
                    self.set_navigation_state('TURN_SETTLE')
                    self.publish_velocity(0.0, 0.0, 0.0)
                    return
                if self.turning_in_place:
                    self.set_navigation_state('TURN_IN_PLACE')
                    vx_b, vy_b = 0.0, 0.0
                    # Keep the original direction through the measured entry
                    # delay. A waist-only yaw crossing must not reverse the
                    # primitive before the feet have established rotation.
                    wz = turn_decision.direction * max(
                        self.minimum_turn_command,
                        min(self.wz_lim, self.yaw_kp * abs(yaw_err)),
                    )
                else:
                    vx_b = min(
                        self.vx_lim,
                        max(
                            self.minimum_forward_speed,
                            self.pos_kp * dist_wp,
                        ),
                    )
                    if path_tracking_error >= self.cross_track_slowdown:
                        vx_b = min(vx_b, self.caution_forward_speed)
                    vy_b, wz = 0.0, 0.0
            else:
                vx_w = max(-self.vx_lim, min(self.vx_lim, self.pos_kp * dx))
                vy_w = max(-self.vy_lim, min(self.vy_lim, self.pos_kp * dy))

                c = math.cos(-self.yaw)
                s = math.sin(-self.yaw)
                vx_b = c * vx_w - s * vy_w
                vy_b = s * vx_w + c * vy_w

            was_turning_in_place = self.turning_in_place
            vx_b,vy_b,wz,avoidance_stopped=self.apply_local_avoidance(
                vx_b,
                vy_b,
                wz,
                forward_only=self.keyboard_equivalent_motion,
                stop_on_emergency=self.keyboard_equivalent_motion,
                emergency_distance=(
                    self.turn_emergency_distance
                    if was_turning_in_place else None
                ),
            )
            if avoidance_stopped:
                self.set_navigation_state(
                    'HOLD_TURN_OBSTACLE_EXTREME'
                    if was_turning_in_place else 'HOLD_OBSTACLE_CLOSE'
                )
                self.reset_turn_execution()
                if now - self.last_avoidance_stop_warning >= 1.0:
                    self.get_logger().warning(
                        'Obstacle inside active emergency distance; stopping '
                        'without reversing the planned turn or commanding '
                        'backwards.')
                    self.last_avoidance_stop_warning = now
            elif (
                self.keyboard_equivalent_motion
                and 0.0 < vx_b <= self.caution_forward_speed + 1.0e-6
            ):
                self.set_navigation_state('FORWARD_SLOW_CAUTION')
            elif self.turning_in_place:
                self.set_navigation_state('TURN_IN_PLACE')
            else:
                self.set_navigation_state('FORWARD_NORMAL')
            self.publish_velocity(
                vx_b,
                vy_b,
                wz,
                turn_error=yaw_err if self.keyboard_equivalent_motion else 0.0,
            )

        except Exception as e:
            self.get_logger().error(f'Error in loop: {e}')
            self.publish_velocity(0.0, 0.0, 0.0)

def main(args=None):
    rclpy.init(args=args)
    node = Nav2Point()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass

if __name__ == '__main__':
    main()
