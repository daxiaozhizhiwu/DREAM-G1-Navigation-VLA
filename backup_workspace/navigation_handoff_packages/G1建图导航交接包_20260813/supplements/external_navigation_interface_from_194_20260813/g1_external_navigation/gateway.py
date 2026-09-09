#!/usr/bin/env python3
"""Mutually exclusive map/localization router for the existing G1 console."""

import json
import math
import time
from typing import Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String

from .validation import (
    LIVE_MAPPING,
    GridGeometry,
    mode_uses_global_relocalization,
    normalize_localization_mode,
    planar_yaw,
    pose_covariance_is_valid,
    pose_jump_is_valid,
    quaternion_is_valid,
    validate_grid,
    validate_map_position,
)


def _quaternion_tuple(orientation) -> Tuple[float, float, float, float]:
    return (
        float(orientation.x),
        float(orientation.y),
        float(orientation.z),
        float(orientation.w),
    )


class MapLocalizationGateway(Node):
    """Route one selected map/localization authority into legacy G1Pilot.

    The existing operator console owns mode and map selection. In live mapping
    and anchor-alignment modes the current session odometry remains the pose
    authority. In fixed-map mode the map is never moved and a global
    PoseWithCovarianceStamped becomes the pose authority. Dijkstra, nav2point,
    Token and SONIC continue consuming their original topics unchanged.
    """

    def __init__(self):
        super().__init__('g1_map_localization_gateway')
        self._declare_parameters()

        self.expected_frame = str(self._parameter('map_frame'))
        self.base_frame = str(self._parameter('base_frame'))
        self.require_source_freshness = bool(self._parameter('require_source_freshness'))
        if self.require_source_freshness:
            from g1_source_timing import sample_is_fresh, status_is_fresh
            self._source_sample_check = sample_is_fresh
            self._source_status_check = status_is_fresh
        self.source_status = {}
        self.source_status_received = 0.0
        self.source_status_stamp = 0.0
        self.pose_timeout = float(self._parameter('pose_timeout'))
        self.confidence_timeout = float(
            self._parameter('confidence_timeout'))
        self.operator_enable_timeout = float(
            self._parameter('operator_enable_timeout'))
        self.confidence_threshold = float(
            self._parameter('confidence_threshold'))
        self.confidence_exit_threshold = float(
            self._parameter('confidence_exit_threshold'))
        self.localization_hold_time = float(
            self._parameter('localization_hold_time'))
        self.localization_loss_hold_time = float(
            self._parameter('localization_loss_hold_time'))
        self.maximum_xy_variance = float(
            self._parameter('maximum_xy_variance'))
        self.maximum_yaw_variance = float(
            self._parameter('maximum_yaw_variance'))
        self.maximum_pose_jump = float(
            self._parameter('maximum_pose_jump'))
        self.maximum_yaw_jump = float(
            self._parameter('maximum_yaw_jump'))
        self.occupancy_threshold = int(
            self._parameter('occupancy_threshold'))
        self.allow_unknown_robot_pose = bool(
            self._parameter('allow_unknown_robot_pose'))
        self.allow_unknown_goal = bool(
            self._parameter('allow_unknown_goal'))
        self.maximum_map_cells = int(self._parameter('maximum_map_cells'))

        if self.pose_timeout <= 0.0 or self.confidence_timeout <= 0.0:
            raise ValueError('pose and confidence timeouts must be positive')
        if self.operator_enable_timeout <= 0.0:
            raise ValueError('operator_enable_timeout must be positive')
        if self.localization_hold_time < 0.0:
            raise ValueError('localization_hold_time must be non-negative')
        if self.localization_loss_hold_time < 0.0:
            raise ValueError(
                'localization_loss_hold_time must be non-negative')
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError('confidence_threshold must be in [0, 1]')
        if not 0.0 <= self.confidence_exit_threshold <= self.confidence_threshold:
            raise ValueError(
                'confidence_exit_threshold must be in '
                '[0, confidence_threshold]')

        transient_qos = QoSProfile(depth=1)
        transient_qos.reliability = ReliabilityPolicy.RELIABLE
        transient_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        reliable_qos = QoSProfile(depth=10)
        reliable_qos.reliability = ReliabilityPolicy.RELIABLE
        source_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(String, '/g1pilot/perception_source_status',
                                 self._on_source_status, source_qos)

        self.map_pub = self.create_publisher(
            OccupancyGrid, self._parameter('output_map_topic'), transient_qos)
        self.pose_pub = self.create_publisher(
            Odometry, self._parameter('output_pose_topic'), reliable_qos)
        self.goal_pub = self.create_publisher(
            PoseStamped, self._parameter('output_goal_topic'), reliable_qos)
        self.cancel_pub = self.create_publisher(
            Bool, self._parameter('output_cancel_topic'), reliable_qos)
        self.localization_valid_pub = self.create_publisher(
            Bool, self._parameter('localization_valid_topic'), transient_qos)
        self.ready_pub = self.create_publisher(
            Bool, self._parameter('ready_topic'), transient_qos)
        self.status_pub = self.create_publisher(
            String, self._parameter('status_topic'), transient_qos)

        self.create_subscription(
            String,
            self._parameter('input_mode_topic'),
            self._on_mode,
            transient_qos,
        )
        self.create_subscription(
            String,
            self._parameter('input_map_id_topic'),
            self._on_map_id,
            transient_qos,
        )
        self.create_subscription(
            OccupancyGrid,
            self._parameter('input_map_topic'),
            self._on_map,
            transient_qos,
        )
        self.create_subscription(
            Odometry,
            self._parameter('input_local_pose_topic'),
            self._on_local_pose,
            reliable_qos,
        )
        self.create_subscription(
            PoseWithCovarianceStamped,
            self._parameter('input_global_pose_topic'),
            self._on_global_pose,
            reliable_qos,
        )
        self.create_subscription(
            Float32,
            self._parameter('input_confidence_topic'),
            self._on_confidence,
            reliable_qos,
        )
        self.create_subscription(
            Bool,
            self._parameter('input_operator_enable_topic'),
            self._on_operator_enable,
            reliable_qos,
        )
        self.create_subscription(
            Bool,
            self._parameter('input_emergency_stop_topic'),
            self._on_emergency_stop,
            reliable_qos,
        )
        self.create_subscription(
            PoseStamped,
            self._parameter('input_goal_topic'),
            self._on_goal,
            reliable_qos,
        )
        self.create_subscription(
            Bool,
            self._parameter('input_goal_reached_topic'),
            self._on_goal_reached,
            reliable_qos,
        )
        self.create_subscription(
            Path,
            self._parameter('input_path_topic'),
            self._on_path,
            reliable_qos,
        )

        self.mode = LIVE_MAPPING
        self.map_id = ''
        self.geometry: Optional[GridGeometry] = None
        self.map_message: Optional[OccupancyGrid] = None
        self.local_pose: Optional[Odometry] = None
        self.last_local_pose_time = 0.0
        self.global_pose: Optional[PoseWithCovarianceStamped] = None
        self.latest_global_planar_pose: Optional[Tuple[float, float, float]] = None
        self.last_global_pose_time = 0.0
        self.confidence: Optional[float] = None
        self.last_confidence_time = 0.0
        self.operator_enabled = False
        self.last_operator_enable_time = 0.0
        self.emergency_stopped = True
        self.localization_candidate_since: Optional[float] = None
        self.localization_loss_since: Optional[float] = None
        self.localization_valid = False
        self.ready = False
        self.reason = 'waiting for operator map'
        self.last_rejection = ''
        self.goal_active = False
        self.goal_pending = False
        self.last_status_payload = ''
        self.last_localization_valid_published: Optional[bool] = None
        self.last_ready_published: Optional[bool] = None

        status_rate = float(self._parameter('status_rate'))
        if status_rate <= 0.0:
            raise ValueError('status_rate must be positive')
        self.create_timer(1.0 / status_rate, self._on_timer)
        self.get_logger().info(
            'G1 map/localization gateway started in live_mapping mode. '
            'Existing planner and motion modules remain unchanged.'
        )

    def _declare_parameters(self):
        defaults = {
            'map_frame': 'map',
            'base_frame': 'base_footprint',
            'input_mode_topic': '/g1pilot/map_localization_mode',
            'input_map_id_topic': '/g1pilot/operator_map_id',
            'input_map_topic': '/g1pilot/operator_navigation_map',
            'input_local_pose_topic': '/g1pilot/local/pose_fixed',
            'input_global_pose_topic': '/localization/global_pose',
            'input_confidence_topic': '/localization/confidence',
            'input_operator_enable_topic': '/g1pilot/auto_enable',
            'input_emergency_stop_topic': '/g1pilot/emergency_stop',
            'input_goal_topic': '/g1pilot/operator_goal',
            'input_goal_reached_topic': '/g1pilot/goal_reached',
            'input_path_topic': '/g1pilot/path',
            'output_map_topic': '/g1pilot/navigation_map',
            'output_pose_topic': '/lidar_odometry/pose_fixed',
            'output_goal_topic': '/g1pilot/goal',
            'output_cancel_topic': '/g1pilot/cancel',
            'localization_valid_topic': '/g1pilot/localization_valid',
            'ready_topic': '/g1pilot/localization_navigation_ready',
            'status_topic': '/g1pilot/map_localization_status',
            'require_source_freshness': False,
            'pose_timeout': 0.50,
            'confidence_timeout': 0.50,
            'operator_enable_timeout': 0.75,
            'confidence_threshold': 0.70,
            'confidence_exit_threshold': 0.60,
            'localization_hold_time': 1.00,
            'localization_loss_hold_time': 0.75,
            'maximum_xy_variance': 0.04,
            'maximum_yaw_variance': 0.03046174198,
            'maximum_pose_jump': 0.50,
            'maximum_yaw_jump': 0.5235987756,
            'occupancy_threshold': 50,
            'allow_unknown_robot_pose': False,
            'allow_unknown_goal': False,
            'maximum_map_cells': 25000000,
            'status_rate': 10.0,
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)

    def _parameter(self, name):
        return self.get_parameter(name).value

    def _cancel_active_goal(self, reason: str):
        if self.goal_active or self.goal_pending:
            self.cancel_pub.publish(Bool(data=True))
            self.goal_active = False
            self.goal_pending = False
            self.get_logger().error(
                f'Navigation input invalid: {reason}. Active goal cancelled; '
                'a new goal is required after recovery.'
            )

    def _reset_localization_gate(self, reason: str, *, cancel: bool = True):
        if cancel:
            self._cancel_active_goal(reason)
        self.localization_candidate_since = None
        self.localization_loss_since = None
        self.localization_valid = False
        self.ready = False
        self.reason = str(reason)

    def _on_mode(self, message: String):
        try:
            mode = normalize_localization_mode(message.data)
        except ValueError as error:
            self.last_rejection = f'mode rejected: {error}'
            self.get_logger().error(self.last_rejection)
            return
        if mode == self.mode:
            return
        previous = self.mode
        self.mode = mode
        self.map_id = ''
        self.geometry = None
        self.map_message = None
        self.latest_global_planar_pose = None
        self.global_pose = None
        self._reset_localization_gate(
            f'localization mode changed from {previous} to {mode}')
        self.get_logger().warn(
            f'Map/localization mode changed: {previous} -> {mode}. '
            'Waiting for the selected map and localization source.'
        )

    def _on_map_id(self, message: String):
        new_map_id = str(message.data).strip()
        if not new_map_id:
            self.last_rejection = 'empty map_id rejected'
            return
        if new_map_id != self.map_id:
            old_map_id = self.map_id
            self.map_id = new_map_id
            if mode_uses_global_relocalization(self.mode):
                self.global_pose = None
                self.latest_global_planar_pose = None
                self._reset_localization_gate(
                    f'fixed map_id changed from {old_map_id!r} '
                    f'to {new_map_id!r}')

    def _on_map(self, message: OccupancyGrid):
        orientation = message.info.origin.orientation
        geometry, error = validate_grid(
            frame_id=message.header.frame_id,
            resolution=message.info.resolution,
            width=message.info.width,
            height=message.info.height,
            origin=(
                message.info.origin.position.x,
                message.info.origin.position.y,
                message.info.origin.position.z,
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            ),
            cells=message.data,
            expected_frame=self.expected_frame,
            maximum_cells=self.maximum_map_cells,
        )
        if geometry is None:
            self.last_rejection = f'map rejected: {error}'
            self.get_logger().error(self.last_rejection)
            return
        self.geometry = geometry
        self.map_message = message
        self.map_pub.publish(message)

    def _on_local_pose(self, message: Odometry):
        self.local_pose = message
        self.last_local_pose_time = time.monotonic()
        if not mode_uses_global_relocalization(self.mode):
            self._publish_local_pose(message)

    def _publish_local_pose(self, message: Odometry):
        output = Odometry()
        output.header = message.header
        output.header.frame_id = self.expected_frame
        output.child_frame_id = self.base_frame
        output.pose = message.pose
        output.twist = message.twist
        self.pose_pub.publish(output)

    def _on_confidence(self, message: Float32):
        value = float(message.data)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            self.confidence = None
            self.last_confidence_time = 0.0
            self.last_rejection = f'confidence {value!r} rejected'
            if mode_uses_global_relocalization(self.mode):
                self._reset_localization_gate('invalid localization confidence')
            return
        self.confidence = value
        self.last_confidence_time = time.monotonic()

    def _on_global_pose(self, message: PoseWithCovarianceStamped):
        if not mode_uses_global_relocalization(self.mode):
            return
        now = time.monotonic()
        if self.global_pose is not None:
            stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
            previous = self.global_pose.header.stamp.sec * 1000000000 + self.global_pose.header.stamp.nanosec
            if stamp <= previous:
                return
        if not self._source_pose_fresh(message, now):
            self.last_rejection = 'global pose rejected: acquisition time stale'
            return
        if self.geometry is None:
            self.last_rejection = 'global pose rejected: no fixed map'
            return
        if (message.header.frame_id or '') != self.expected_frame:
            self.last_rejection = (
                f'global pose rejected: frame {message.header.frame_id!r} '
                f'!= {self.expected_frame!r}')
            self._reset_localization_gate(self.last_rejection)
            return
        orientation = message.pose.pose.orientation
        quaternion = _quaternion_tuple(orientation)
        if not quaternion_is_valid(quaternion):
            self.last_rejection = (
                'global pose rejected: quaternion is not normalized')
            self._reset_localization_gate(self.last_rejection)
            return
        valid, error = pose_covariance_is_valid(
            message.pose.covariance,
            maximum_xy_variance=self.maximum_xy_variance,
            maximum_yaw_variance=self.maximum_yaw_variance,
        )
        if not valid:
            self.last_rejection = f'global pose rejected: {error}'
            self._reset_localization_gate(self.last_rejection)
            return
        position = message.pose.pose.position
        error = validate_map_position(
            self.geometry,
            position.x,
            position.y,
            occupancy_threshold=self.occupancy_threshold,
            allow_unknown=self.allow_unknown_robot_pose,
        )
        if error:
            self.last_rejection = f'global pose rejected: {error}'
            self._reset_localization_gate(self.last_rejection)
            return
        planar_pose = (
            float(position.x),
            float(position.y),
            planar_yaw(quaternion),
        )
        valid, error = pose_jump_is_valid(
            self.latest_global_planar_pose,
            planar_pose,
            maximum_distance=self.maximum_pose_jump,
            maximum_yaw=self.maximum_yaw_jump,
        )
        if not valid:
            self.last_rejection = f'global pose rejected: {error}'
            self.pose_jump_wall_time = time.time()
            self.global_pose = None
            self.latest_global_planar_pose = None
            self.last_global_pose_time = 0.0
            self._reset_localization_gate(self.last_rejection)
            return
        if not self._source_pose_fresh(message, now):
            self.last_rejection = 'global pose rejected: acquisition time stale'
            self._reset_localization_gate(self.last_rejection)
            return
        self.global_pose = message
        self.latest_global_planar_pose = planar_pose
        self.last_global_pose_time = now

    def _publish_global_pose(self, message: PoseWithCovarianceStamped):
        output = Odometry()
        output.header = message.header
        output.header.frame_id = self.expected_frame
        output.child_frame_id = self.base_frame
        output.pose = message.pose
        self.pose_pub.publish(output)

    def _on_operator_enable(self, message: Bool):
        self.operator_enabled = bool(message.data)
        self.last_operator_enable_time = time.monotonic()
        if not self.operator_enabled:
            self._cancel_active_goal('local operator locked motion')

    def _on_emergency_stop(self, message: Bool):
        self.emergency_stopped = bool(message.data)
        if self.emergency_stopped:
            self._cancel_active_goal('local software emergency stop is active')

    def _on_source_status(self, message):
        try:
            payload = json.loads(message.data)
            stamp = float(payload["validated_monotonic"])
            if not math.isfinite(stamp) or stamp <= self.source_status_stamp:
                return
        except (ValueError, TypeError, KeyError):
            return
        self.source_status_stamp = stamp
        self.source_status = payload
        self.source_status_received = time.monotonic()

    def _source_freshness_valid(self, now):
        if not getattr(self, "require_source_freshness", False):
            return True, "source timing not required"
        from g1_source_timing import status_is_fresh
        if not status_is_fresh(self.source_status, now):
            return False, "NX source timing expired or rejected"
        return True, "NX source and transport fresh"

    def _source_pose_fresh(self, message, now):
        if not getattr(self, "require_source_freshness", False):
            return True
        from g1_source_timing import sample_is_fresh
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        return sample_is_fresh(self.source_status, stamp, now)

    def _localization_inputs_valid(self, now: float) -> Tuple[bool, str]:
        source_valid, source_reason = self._source_freshness_valid(now)
        if not source_valid:
            return False, source_reason
        if self.geometry is None or self.map_message is None:
            return False, 'waiting for selected map'
        if mode_uses_global_relocalization(self.mode):
            if not self.map_id:
                return False, 'waiting for fixed map_id'
            if self.global_pose is None:
                return False, 'waiting for valid global relocalization pose'
            if not self._source_pose_fresh(self.global_pose, now):
                return False, 'global pose acquisition time stale'
            pose_age = now - self.last_global_pose_time
            if pose_age > self.pose_timeout:
                return False, f'global pose stale ({pose_age:.3f}s)'
            if self.confidence is None:
                return False, 'waiting for localization confidence'
            confidence_age = now - self.last_confidence_time
            if confidence_age > self.confidence_timeout:
                return False, (
                    f'localization confidence stale ({confidence_age:.3f}s)')
            confidence_gate = (
                self.confidence_exit_threshold
                if self.localization_valid
                else self.confidence_threshold
            )
            if self.confidence < confidence_gate:
                return False, (
                    f'localization confidence {self.confidence:.3f} < '
                    f'{confidence_gate:.3f}')
            return True, 'fixed-map global relocalization valid'

        if self.local_pose is None:
            return False, 'waiting for current-session odometry'
        pose_age = now - self.last_local_pose_time
        if pose_age > self.pose_timeout:
            return False, f'current-session odometry stale ({pose_age:.3f}s)'
        return True, (
            'live mapping valid'
            if self.mode == LIVE_MAPPING
            else 'anchor-aligned map valid')

    def _operator_allows_motion(self, now: float) -> Tuple[bool, str]:
        if self.emergency_stopped:
            return False, 'local software emergency stop is active'
        if not self.operator_enabled:
            return False, 'local operator has not unlocked motion'
        age = now - self.last_operator_enable_time
        if age > self.operator_enable_timeout:
            return False, f'local operator heartbeat stale ({age:.3f}s)'
        return True, 'operator enabled'

    def _on_goal(self, message: PoseStamped):
        if not self.ready or self.geometry is None:
            self.last_rejection = f'goal rejected: {self.reason}'
            self.get_logger().warn(self.last_rejection)
            return
        if (message.header.frame_id or '') != self.expected_frame:
            self.last_rejection = (
                f'goal rejected: frame {message.header.frame_id!r} '
                f'!= {self.expected_frame!r}')
            return
        quaternion = _quaternion_tuple(message.pose.orientation)
        if not quaternion_is_valid(quaternion, allow_unset=True):
            self.last_rejection = 'goal rejected: quaternion is invalid'
            return
        error = validate_map_position(
            self.geometry,
            message.pose.position.x,
            message.pose.position.y,
            occupancy_threshold=self.occupancy_threshold,
            allow_unknown=self.allow_unknown_goal,
        )
        if error:
            self.last_rejection = f'goal rejected: {error}'
            self.get_logger().warn(self.last_rejection)
            return
        self.goal_pub.publish(message)
        self.goal_pending = True
        self.last_rejection = ''
        self.get_logger().info(
            f'Accepted {self.mode} goal: x={message.pose.position.x:.3f}, '
            f'y={message.pose.position.y:.3f}')

    def _on_goal_reached(self, message: Bool):
        if message.data:
            self.goal_active = False
            self.goal_pending = False

    def _on_path(self, message: Path):
        if message.poses:
            self.goal_active = True
            self.goal_pending = False

    def _on_timer(self):
        now = time.monotonic()
        valid, reason = self._localization_inputs_valid(now)
        if not valid:
            confidence_loss = (
                self.localization_valid
                and reason.startswith('localization confidence ')
            )
            if confidence_loss and self.localization_loss_hold_time > 0.0:
                if self.localization_loss_since is None:
                    self.localization_loss_since = now
                loss_age = now - self.localization_loss_since
                if loss_age < self.localization_loss_hold_time:
                    # A walking G1 can briefly reduce overlap at a turn or
                    # gait transition. Preserve the already-validated pose
                    # authority only inside this bounded confidence-only
                    # window. Pose/cloud staleness and pose jumps still fail
                    # immediately through their independent gates.
                    self.reason = (
                        f'{reason}; confidence loss debounce '
                        f'{loss_age:.3f}/{self.localization_loss_hold_time:.3f}s')
                else:
                    self.localization_candidate_since = None
                    self.localization_valid = False
                    self.reason = reason
                    self._cancel_active_goal(reason)
            else:
                was_valid = self.localization_valid
                self.localization_candidate_since = None
                self.localization_loss_since = None
                self.localization_valid = False
                self.reason = reason
                if was_valid:
                    self._cancel_active_goal(reason)
        elif not self.localization_valid:
            self.localization_loss_since = None
            if self.localization_candidate_since is None:
                self.localization_candidate_since = now
                self.reason = 'validating localization stability'
            elif (
                now - self.localization_candidate_since
                >= self.localization_hold_time
            ):
                self.localization_valid = True
                self.reason = reason
                self.get_logger().info(
                    f'Localization VALID in {self.mode} mode.')
        else:
            self.localization_loss_since = None
            self.reason = reason

        if self.localization_valid:
            if mode_uses_global_relocalization(self.mode):
                if self.global_pose is not None:
                    self._publish_global_pose(self.global_pose)
            elif self.local_pose is not None:
                self._publish_local_pose(self.local_pose)

        operator_valid, operator_reason = self._operator_allows_motion(now)
        new_ready = bool(self.localization_valid and operator_valid)
        if not new_ready and self.ready:
            self._cancel_active_goal(operator_reason)
        self.ready = new_ready
        if self.localization_valid and not operator_valid:
            self.reason = operator_reason
        self._publish_status(now)

    def _publish_status(self, now: float):
        pose_time = (
            self.last_global_pose_time
            if mode_uses_global_relocalization(self.mode)
            else self.last_local_pose_time
        )
        pose_age = None if not pose_time else now - pose_time
        confidence_age = (
            None
            if not self.last_confidence_time
            else now - self.last_confidence_time)
        operator_age = (
            None
            if not self.last_operator_enable_time
            else now - self.last_operator_enable_time)
        payload = json.dumps({
            'mode': self.mode,
            'map_id': self.map_id,
            'map_received': self.geometry is not None,
            'localization_valid': self.localization_valid,
            'ready': self.ready,
            'reason': self.reason,
            'pose_age_sec': pose_age,
            'source_timing': dict(self.source_status),
            'source_timing_receipt_age_sec': now - self.source_status_received,
            'confidence': self.confidence,
            'confidence_entry_threshold': self.confidence_threshold,
            'confidence_exit_threshold': self.confidence_exit_threshold,
            'confidence_loss_age_sec': (
                None if self.localization_loss_since is None
                else now - self.localization_loss_since),
            'confidence_loss_hold_time_sec': self.localization_loss_hold_time,
            'confidence_age_sec': confidence_age,
            'operator_enabled': self.operator_enabled,
            'operator_enable_age_sec': operator_age,
            'emergency_stopped': self.emergency_stopped,
            'last_rejection': self.last_rejection,
            'pose_jump_wall_time': getattr(self, 'pose_jump_wall_time', 0.0),
            'goal_active': self.goal_active,
            'goal_pending': self.goal_pending,
        }, ensure_ascii=False, sort_keys=True)
        if self.localization_valid != self.last_localization_valid_published:
            self.localization_valid_pub.publish(
                Bool(data=self.localization_valid))
            self.last_localization_valid_published = self.localization_valid
        if self.ready != self.last_ready_published:
            self.ready_pub.publish(Bool(data=self.ready))
            self.last_ready_published = self.ready
        if payload != self.last_status_payload:
            self.status_pub.publish(String(data=payload))
            self.last_status_payload = payload


def main(args=None):
    rclpy.init(args=args)
    node = MapLocalizationGateway()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node._cancel_active_goal('map/localization gateway shutting down')
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
