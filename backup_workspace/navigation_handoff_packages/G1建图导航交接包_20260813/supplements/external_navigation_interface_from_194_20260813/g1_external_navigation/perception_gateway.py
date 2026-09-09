#!/usr/bin/env python3
"""Fail-closed API from a perception host into the proven G1 navigator."""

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
    GridGeometry,
    planar_yaw,
    pose_covariance_is_valid,
    pose_jump_is_valid,
    quaternion_is_valid,
    source_stamp_is_valid,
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


def _stamp_seconds(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


class PerceptionNavigationGateway(Node):
    """Validate perception-host inputs and preserve legacy navigation topics.

    This node is a strict interface adapter, not a mapper or localizer. It is
    the sole publisher that translates perception-host map, global pose and
    goal data onto the input contract already consumed by Dijkstra/nav2point.
    It never publishes cmd_vel, Joy, Token or a robot-controller command.
    """

    def __init__(self):
        super().__init__('g1_perception_navigation_gateway')
        self._declare_parameters()
        self._load_parameters()
        self._validate_parameters()

        transient_qos = QoSProfile(depth=1)
        transient_qos.reliability = ReliabilityPolicy.RELIABLE
        transient_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        reliable_qos = QoSProfile(depth=10)
        reliable_qos.reliability = ReliabilityPolicy.RELIABLE

        self.map_pub = self.create_publisher(
            OccupancyGrid, self._parameter('output_map_topic'), transient_qos)
        self.pose_pub = self.create_publisher(
            Odometry, self._parameter('output_pose_topic'), reliable_qos)
        self.goal_pub = self.create_publisher(
            PoseStamped, self._parameter('output_goal_topic'), reliable_qos)
        self.cancel_pub = self.create_publisher(
            Bool, self._parameter('output_cancel_topic'), reliable_qos)
        self.ready_pub = self.create_publisher(
            Bool, self._parameter('ready_topic'), transient_qos)
        self.status_pub = self.create_publisher(
            String, self._parameter('status_topic'), transient_qos)
        self.goal_reached_pub = self.create_publisher(
            Bool, self._parameter('api_goal_reached_topic'), reliable_qos)

        self._subscribe(
            String, 'input_map_id_topic', self._on_map_id, transient_qos)
        self._subscribe(
            String,
            'input_localization_session_topic',
            self._on_localization_session,
            transient_qos,
        )
        self._subscribe(
            OccupancyGrid, 'input_map_topic', self._on_map, transient_qos)
        self._subscribe(
            PoseWithCovarianceStamped,
            'input_pose_topic',
            self._on_pose,
            reliable_qos,
        )
        self._subscribe(
            Float32,
            'input_confidence_topic',
            self._on_confidence,
            reliable_qos,
        )
        self._subscribe(
            Bool,
            'input_heartbeat_topic',
            self._on_heartbeat,
            reliable_qos,
        )
        self._subscribe(
            PoseStamped, 'input_goal_topic', self._on_goal, reliable_qos)
        self._subscribe(
            Bool, 'input_cancel_topic', self._on_api_cancel, reliable_qos)
        self._subscribe(
            Bool,
            'input_operator_enable_topic',
            self._on_operator_enable,
            reliable_qos,
        )
        self._subscribe(
            Bool,
            'input_emergency_stop_topic',
            self._on_emergency_stop,
            reliable_qos,
        )
        self._subscribe(
            Bool,
            'input_goal_reached_topic',
            self._on_goal_reached,
            reliable_qos,
        )
        self._subscribe(
            Path, 'input_path_topic', self._on_path, reliable_qos)

        self.map_id = ''
        self.localization_session_id = ''
        self.geometry: Optional[GridGeometry] = None
        self.map_message: Optional[OccupancyGrid] = None
        self.pose_message: Optional[PoseWithCovarianceStamped] = None
        self.planar_pose: Optional[Tuple[float, float, float]] = None
        self.last_pose_arrival = 0.0
        self.confidence: Optional[float] = None
        self.last_confidence_arrival = 0.0
        self.perception_healthy = False
        self.last_heartbeat_arrival = 0.0
        self.operator_enabled = False
        self.last_operator_enable_arrival = 0.0
        self.emergency_stopped = True
        self.valid_candidate_since: Optional[float] = None
        self.localization_valid = False
        self.ready = False
        self.reason = 'waiting for perception-host map_id'
        self.last_rejection = ''
        self.goal_pending = False
        self.goal_active = False
        self.last_status_payload = ''
        self.last_ready_published: Optional[bool] = None

        self.create_timer(1.0 / self.status_rate, self._on_timer)
        self.get_logger().info(
            'Perception-host navigation gateway started fail-closed. It '
            'adapts validated inputs only and does not publish robot motion.'
        )

    def _declare_parameters(self):
        defaults = {
            'map_frame': 'map',
            'base_frame': 'base_footprint',
            'input_map_id_topic': '/perception_navigation/map_id',
            'input_localization_session_topic':
                '/perception_navigation/localization_session_id',
            'input_map_topic': '/perception_navigation/map',
            'input_pose_topic': '/perception_navigation/pose',
            'input_confidence_topic': '/perception_navigation/confidence',
            'input_heartbeat_topic': '/perception_navigation/heartbeat',
            'input_goal_topic': '/perception_navigation/goal',
            'input_cancel_topic': '/perception_navigation/cancel',
            'input_operator_enable_topic': '/g1pilot/auto_enable',
            'input_emergency_stop_topic': '/g1pilot/emergency_stop',
            'input_goal_reached_topic': '/g1pilot/goal_reached',
            'input_path_topic': '/g1pilot/path',
            'output_map_topic': '/g1pilot/navigation_map',
            'output_pose_topic': '/lidar_odometry/pose_fixed',
            'output_goal_topic': '/g1pilot/goal',
            'output_cancel_topic': '/g1pilot/cancel',
            'ready_topic': '/perception_navigation/ready',
            'status_topic': '/perception_navigation/status',
            'api_goal_reached_topic':
                '/perception_navigation/goal_reached',
            'pose_arrival_timeout': 0.50,
            'pose_source_maximum_age': 0.50,
            'goal_source_maximum_age': 2.00,
            'maximum_future_timestamp': 0.10,
            'confidence_timeout': 0.50,
            'heartbeat_timeout': 0.75,
            'operator_enable_timeout': 0.75,
            'confidence_threshold': 0.70,
            'localization_hold_time': 1.00,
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

    def _load_parameters(self):
        self.map_frame = str(self._parameter('map_frame'))
        self.base_frame = str(self._parameter('base_frame'))
        numeric_names = (
            'pose_arrival_timeout',
            'pose_source_maximum_age',
            'goal_source_maximum_age',
            'maximum_future_timestamp',
            'confidence_timeout',
            'heartbeat_timeout',
            'operator_enable_timeout',
            'confidence_threshold',
            'localization_hold_time',
            'maximum_xy_variance',
            'maximum_yaw_variance',
            'maximum_pose_jump',
            'maximum_yaw_jump',
            'status_rate',
        )
        for name in numeric_names:
            setattr(self, name, float(self._parameter(name)))
        self.occupancy_threshold = int(
            self._parameter('occupancy_threshold'))
        self.maximum_map_cells = int(self._parameter('maximum_map_cells'))
        self.allow_unknown_robot_pose = bool(
            self._parameter('allow_unknown_robot_pose'))
        self.allow_unknown_goal = bool(
            self._parameter('allow_unknown_goal'))

    def _validate_parameters(self):
        positive = (
            self.pose_arrival_timeout,
            self.pose_source_maximum_age,
            self.goal_source_maximum_age,
            self.confidence_timeout,
            self.heartbeat_timeout,
            self.operator_enable_timeout,
            self.maximum_xy_variance,
            self.maximum_yaw_variance,
            self.maximum_pose_jump,
            self.maximum_yaw_jump,
            self.status_rate,
        )
        if not all(value > 0.0 for value in positive):
            raise ValueError('timeouts, variances, jump limits and rate must be positive')
        if self.maximum_future_timestamp < 0.0:
            raise ValueError('maximum_future_timestamp must be non-negative')
        if self.localization_hold_time < 0.0:
            raise ValueError('localization_hold_time must be non-negative')
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError('confidence_threshold must be in [0, 1]')

    def _parameter(self, name):
        return self.get_parameter(name).value

    def _subscribe(self, message_type, parameter, callback, qos):
        self.create_subscription(
            message_type, self._parameter(parameter), callback, qos)

    def _ros_now_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    def _source_stamp_valid(self, stamp, maximum_age):
        return source_stamp_is_valid(
            _stamp_seconds(stamp),
            self._ros_now_seconds(),
            maximum_age=maximum_age,
            maximum_future_offset=self.maximum_future_timestamp,
        )

    def _cancel_goal(self, reason: str, *, always: bool = False):
        if always or self.goal_pending or self.goal_active:
            self.cancel_pub.publish(Bool(data=True))
        if self.goal_pending or self.goal_active:
            self.get_logger().error(
                f'Navigation goal cancelled: {reason}. A new goal is '
                'required after /perception_navigation/ready returns true.'
            )
        self.goal_pending = False
        self.goal_active = False

    def _invalidate(self, reason: str, *, cancel: bool = True):
        was_valid = self.localization_valid or self.ready
        self.localization_valid = False
        self.ready = False
        self.valid_candidate_since = None
        self.reason = str(reason)
        if cancel and was_valid:
            self._cancel_goal(reason)

    def _on_map_id(self, message: String):
        new_id = str(message.data).strip()
        if not new_id:
            self.last_rejection = 'empty map_id rejected'
            return
        if new_id == self.map_id:
            return
        old_id = self.map_id
        self.map_id = new_id
        self.geometry = None
        self.map_message = None
        self.localization_session_id = ''
        self.pose_message = None
        self.planar_pose = None
        self._invalidate(
            f'map_id changed from {old_id!r} to {new_id!r}')

    def _on_localization_session(self, message: String):
        new_id = str(message.data).strip()
        if not new_id:
            self.last_rejection = 'empty localization_session_id rejected'
            return
        if new_id == self.localization_session_id:
            return
        old_id = self.localization_session_id
        self.localization_session_id = new_id
        self.pose_message = None
        self.planar_pose = None
        self.last_pose_arrival = 0.0
        self._invalidate(
            f'localization session changed from {old_id!r} to {new_id!r}')

    def _on_map(self, message: OccupancyGrid):
        if not self.map_id:
            self.last_rejection = (
                'map rejected: publish map_id before OccupancyGrid')
            return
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
            expected_frame=self.map_frame,
            maximum_cells=self.maximum_map_cells,
        )
        if geometry is None:
            self.last_rejection = f'map rejected: {error}'
            self.geometry = None
            self.map_message = None
            self._invalidate(self.last_rejection)
            return
        self.geometry = geometry
        self.map_message = message
        self.map_pub.publish(message)

    def _on_confidence(self, message: Float32):
        value = float(message.data)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            self.confidence = None
            self.last_confidence_arrival = 0.0
            self.last_rejection = f'confidence {value!r} rejected'
            self._invalidate(self.last_rejection)
            return
        self.confidence = value
        self.last_confidence_arrival = time.monotonic()

    def _on_heartbeat(self, message: Bool):
        self.perception_healthy = bool(message.data)
        self.last_heartbeat_arrival = time.monotonic()
        if not self.perception_healthy:
            self._invalidate('perception-host heartbeat is false')

    def _on_pose(self, message: PoseWithCovarianceStamped):
        now = time.monotonic()
        if self.geometry is None:
            self.last_rejection = 'pose rejected: no valid map'
            return
        if not self.localization_session_id:
            self.last_rejection = (
                'pose rejected: no localization_session_id')
            return
        if (message.header.frame_id or '') != self.map_frame:
            self.last_rejection = (
                f'pose rejected: frame {message.header.frame_id!r} != '
                f'{self.map_frame!r}')
            self._invalidate(self.last_rejection)
            return
        valid, error = self._source_stamp_valid(
            message.header.stamp, self.pose_source_maximum_age)
        if not valid:
            self.last_rejection = f'pose rejected: {error}'
            self._invalidate(self.last_rejection)
            return
        orientation = message.pose.pose.orientation
        quaternion = _quaternion_tuple(orientation)
        if not quaternion_is_valid(quaternion):
            self.last_rejection = (
                'pose rejected: quaternion is not normalized')
            self._invalidate(self.last_rejection)
            return
        valid, error = pose_covariance_is_valid(
            message.pose.covariance,
            maximum_xy_variance=self.maximum_xy_variance,
            maximum_yaw_variance=self.maximum_yaw_variance,
        )
        if not valid:
            self.last_rejection = f'pose rejected: {error}'
            self._invalidate(self.last_rejection)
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
            self.last_rejection = f'pose rejected: {error}'
            self._invalidate(self.last_rejection)
            return
        planar_pose = (
            float(position.x),
            float(position.y),
            planar_yaw(quaternion),
        )
        valid, error = pose_jump_is_valid(
            self.planar_pose,
            planar_pose,
            maximum_distance=self.maximum_pose_jump,
            maximum_yaw=self.maximum_yaw_jump,
        )
        if not valid:
            self.last_rejection = f'pose rejected: {error}'
            # Retain the last accepted pose. A legitimate large correction
            # requires a new localization_session_id and a fresh hold period.
            self._invalidate(self.last_rejection)
            return
        self.pose_message = message
        self.planar_pose = planar_pose
        self.last_pose_arrival = now

    def _publish_pose(self):
        if self.pose_message is None:
            return
        output = Odometry()
        output.header = self.pose_message.header
        output.header.frame_id = self.map_frame
        output.child_frame_id = self.base_frame
        output.pose = self.pose_message.pose
        self.pose_pub.publish(output)

    def _on_operator_enable(self, message: Bool):
        self.operator_enabled = bool(message.data)
        self.last_operator_enable_arrival = time.monotonic()
        if not self.operator_enabled:
            self.ready = False
            self.reason = 'local operator locked motion'
            self._cancel_goal('local operator locked motion')

    def _on_emergency_stop(self, message: Bool):
        self.emergency_stopped = bool(message.data)
        if self.emergency_stopped:
            self.ready = False
            self.reason = 'local software emergency stop is active'
            self._cancel_goal('local software emergency stop is active')

    def _on_goal(self, message: PoseStamped):
        if not self.ready or self.geometry is None:
            self.last_rejection = f'goal rejected: {self.reason}'
            self.get_logger().warn(self.last_rejection)
            return
        if (message.header.frame_id or '') != self.map_frame:
            self.last_rejection = (
                f'goal rejected: frame {message.header.frame_id!r} != '
                f'{self.map_frame!r}')
            return
        valid, error = self._source_stamp_valid(
            message.header.stamp, self.goal_source_maximum_age)
        if not valid:
            self.last_rejection = f'goal rejected: {error}'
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
            return
        self.goal_pub.publish(message)
        self.goal_pending = True
        self.last_rejection = ''
        self.get_logger().info(
            f'Accepted perception-host goal for map {self.map_id!r}: '
            f'x={message.pose.position.x:.3f}, '
            f'y={message.pose.position.y:.3f}')

    def _on_api_cancel(self, message: Bool):
        if message.data:
            self._cancel_goal(
                'perception host requested cancellation', always=True)

    def _on_path(self, message: Path):
        if message.poses:
            self.goal_pending = False
            self.goal_active = True

    def _on_goal_reached(self, message: Bool):
        self.goal_reached_pub.publish(message)
        if message.data:
            self.goal_pending = False
            self.goal_active = False

    def _perception_inputs_valid(self, now: float) -> Tuple[bool, str]:
        if not self.map_id:
            return False, 'waiting for perception-host map_id'
        if self.geometry is None or self.map_message is None:
            return False, 'waiting for perception-host map'
        if not self.localization_session_id:
            return False, 'waiting for localization_session_id'
        if self.pose_message is None:
            return False, 'waiting for valid global pose'
        pose_age = now - self.last_pose_arrival
        if pose_age > self.pose_arrival_timeout:
            return False, f'global pose arrival stale ({pose_age:.3f}s)'
        if self.confidence is None:
            return False, 'waiting for localization confidence'
        confidence_age = now - self.last_confidence_arrival
        if confidence_age > self.confidence_timeout:
            return False, (
                f'localization confidence stale ({confidence_age:.3f}s)')
        if self.confidence < self.confidence_threshold:
            return False, (
                f'localization confidence {self.confidence:.3f} < '
                f'{self.confidence_threshold:.3f}')
        heartbeat_age = now - self.last_heartbeat_arrival
        if not self.perception_healthy:
            return False, 'perception-host heartbeat is false'
        if heartbeat_age > self.heartbeat_timeout:
            return False, (
                f'perception-host heartbeat stale ({heartbeat_age:.3f}s)')
        return True, 'perception-host localization valid'

    def _operator_allows_motion(self, now: float) -> Tuple[bool, str]:
        if self.emergency_stopped:
            return False, 'local software emergency stop is active'
        if not self.operator_enabled:
            return False, 'local operator has not unlocked motion'
        age = now - self.last_operator_enable_arrival
        if age > self.operator_enable_timeout:
            return False, f'local operator heartbeat stale ({age:.3f}s)'
        return True, 'local operator enabled'

    def _on_timer(self):
        now = time.monotonic()
        valid, reason = self._perception_inputs_valid(now)
        if not valid:
            was_valid = self.localization_valid
            self.valid_candidate_since = None
            self.localization_valid = False
            self.reason = reason
            if was_valid:
                self._cancel_goal(reason)
        elif not self.localization_valid:
            if self.valid_candidate_since is None:
                self.valid_candidate_since = now
                self.reason = 'validating localization stability'
            elif (
                now - self.valid_candidate_since
                >= self.localization_hold_time
            ):
                self.localization_valid = True
                self.reason = reason
                self.get_logger().info(
                    'Perception-host localization VALID after hold period.')
        else:
            self.reason = reason

        if self.localization_valid:
            self._publish_pose()

        operator_valid, operator_reason = self._operator_allows_motion(now)
        new_ready = bool(self.localization_valid and operator_valid)
        if self.ready and not new_ready:
            self._cancel_goal(operator_reason)
        self.ready = new_ready
        if self.localization_valid and not operator_valid:
            self.reason = operator_reason
        self._publish_status(now)

    def _publish_status(self, now: float):
        pose_age = (
            None
            if not self.last_pose_arrival
            else now - self.last_pose_arrival)
        confidence_age = (
            None
            if not self.last_confidence_arrival
            else now - self.last_confidence_arrival)
        heartbeat_age = (
            None
            if not self.last_heartbeat_arrival
            else now - self.last_heartbeat_arrival)
        operator_age = (
            None
            if not self.last_operator_enable_arrival
            else now - self.last_operator_enable_arrival)
        payload = json.dumps({
            'ready': self.ready,
            'reason': self.reason,
            'map_id': self.map_id,
            'localization_session_id': self.localization_session_id,
            'map_received': self.geometry is not None,
            'localization_valid': self.localization_valid,
            'pose_arrival_age_sec': pose_age,
            'confidence': self.confidence,
            'confidence_age_sec': confidence_age,
            'perception_healthy': self.perception_healthy,
            'heartbeat_age_sec': heartbeat_age,
            'operator_enabled': self.operator_enabled,
            'operator_enable_age_sec': operator_age,
            'emergency_stopped': self.emergency_stopped,
            'goal_pending': self.goal_pending,
            'goal_active': self.goal_active,
            'last_rejection': self.last_rejection,
        }, ensure_ascii=False, sort_keys=True)
        if self.ready != self.last_ready_published:
            self.ready_pub.publish(Bool(data=self.ready))
            self.last_ready_published = self.ready
        if payload != self.last_status_payload:
            self.status_pub.publish(String(data=payload))
            self.last_status_payload = payload


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNavigationGateway()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node._cancel_goal('perception gateway shutting down')
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
