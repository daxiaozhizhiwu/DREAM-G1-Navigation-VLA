#!/usr/bin/env python3
from dataclasses import dataclass
from enum import Enum
import json
import math
import os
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


def make_terminal_final_yaw_gate(*, acceptance_rad, trigger_rad,
                                 minimum_turn_time_s, settle_time_s,
                                 completion_hold_time_s):
    """Correct outside final acceptance, with a narrower turn-stop band."""
    return TurnExecutionGate(
        start_threshold_rad=acceptance_rad,
        stop_threshold_rad=min(trigger_rad, acceptance_rad * 0.72),
        minimum_turn_time_s=minimum_turn_time_s,
        settle_time_s=settle_time_s,
        completion_hold_time_s=completion_hold_time_s,
        maximum_reversals=1,
    )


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


def supported_direction_distance(
    scan_points,
    *,
    center_angle_rad,
    half_angle_rad=math.radians(25.0),
    minimum_points=4,
    distance_band=0.10,
):
    """Return a supported obstacle range around any body-frame direction."""

    shifted = [
        (
            distance,
            math.atan2(
                math.sin(angle - center_angle_rad),
                math.cos(angle - center_angle_rad),
            ),
        )
        for distance, angle in scan_points
    ]
    return supported_sector_distance(
        shifted,
        angle_limit=half_angle_rad,
        minimum_points=minimum_points,
        distance_band=distance_band,
    )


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


def same_path_geometry(current_path, new_path, tolerance_m=1.0e-3):
    """Return whether a path refresh preserves every planar waypoint."""
    if len(current_path) != len(new_path):
        return False
    return all(
        math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
        <= float(tolerance_m)
        for a, b in zip(current_path, new_path)
    )


@dataclass(frozen=True)
class StopPrediction:
    tail_distance_m: float
    latency_distance_m: float
    localization_margin_m: float
    stop_distance_m: float
    velocity_used: bool
    reason: str


def predict_stop_distance(
    *,
    intent,
    token_phase,
    velocity_along_path_mps,
    velocity_age_s,
    velocity_timeout_s,
    command_latency_s,
    localization_margin_m,
    intent_tail_distances,
    phase_tail_distances=None,
):
    """Predict stand tail without changing the reviewed Token library.

    Stale velocity is deliberately omitted instead of extrapolated. Invalid
    or negative values raise so the caller's existing fail-closed loop emits
    stand. A phase-specific value is optional; absent/stale Token phase falls
    back to the audited per-intent distance.
    """
    intent = str(intent)
    if intent not in intent_tail_distances:
        raise ValueError(f'unsupported terminal intent: {intent}')
    scalars = (velocity_timeout_s, command_latency_s, localization_margin_m)
    if not all(math.isfinite(float(value)) for value in scalars):
        raise ValueError('stop-prediction parameters must be finite')
    if math.isnan(float(velocity_age_s)) or velocity_age_s < 0.0 or velocity_timeout_s <= 0.0:
        raise ValueError('velocity ages must be non-negative with a positive timeout')
    if command_latency_s < 0.0 or localization_margin_m < 0.0:
        raise ValueError('latency and localization margin must be non-negative')

    tail = float(intent_tail_distances[intent])
    reason = 'intent_tail'
    phase_key = None if token_phase is None else (intent, str(token_phase))
    if phase_tail_distances and phase_key in phase_tail_distances:
        candidate = float(phase_tail_distances[phase_key])
        if candidate >= 0.0:
            tail = candidate
            reason = 'token_phase_tail'
    if not math.isfinite(tail) or tail < 0.0:
        raise ValueError('tail distance must be finite and non-negative')

    velocity_used = False
    latency_distance = 0.0
    if velocity_age_s <= velocity_timeout_s:
        velocity = float(velocity_along_path_mps)
        if not math.isfinite(velocity):
            raise ValueError('fresh along-path velocity must be finite')
        latency_distance = max(0.0, velocity) * command_latency_s
        velocity_used = True
    else:
        reason += '+velocity_stale'
    stop_distance = tail + latency_distance + localization_margin_m
    return StopPrediction(
        tail_distance_m=tail,
        latency_distance_m=latency_distance,
        localization_margin_m=float(localization_margin_m),
        stop_distance_m=stop_distance,
        velocity_used=velocity_used,
        reason=reason,
    )


@dataclass(frozen=True)
class VirtualStop:
    x: float
    y: float
    approach_x: float
    approach_y: float
    approach_heading_rad: float
    path_span_m: float
    valid: bool
    reason: str


def compute_virtual_stop(
    path,
    stop_distance_m,
    *,
    minimum_final_straight_m,
    maximum_tail_deviation_m,
):
    """Place S on the existing collision-checked path, walking back from G."""
    stop_distance_m = float(stop_distance_m)
    if not math.isfinite(stop_distance_m) or stop_distance_m < 0.0:
        raise ValueError('stop_distance_m must be finite and non-negative')
    points = []
    for point in path:
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError('path contains a non-finite point')
        if not points or math.hypot(x - points[-1][0], y - points[-1][1]) > 1.0e-6:
            points.append((x, y))
    if len(points) < 2:
        return VirtualStop(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, False, 'path_too_short')

    goal_x, goal_y = points[-1]
    remaining = stop_distance_m
    stop_x, stop_y = goal_x, goal_y
    total_length = 0.0
    for index in range(len(points) - 1, 0, -1):
        x1, y1 = points[index - 1]
        x2, y2 = points[index]
        segment = math.hypot(x2 - x1, y2 - y1)
        total_length += segment
        if remaining <= segment + 1.0e-12:
            ratio = 0.0 if segment <= 1.0e-12 else remaining / segment
            stop_x = x2 + ratio * (x1 - x2)
            stop_y = y2 + ratio * (y1 - y2)
            remaining = 0.0
            break
        remaining -= segment
    if remaining > 1.0e-9:
        return VirtualStop(
            points[0][0], points[0][1], 1.0, 0.0, 0.0,
            total_length, False, 'stop_distance_exceeds_path',
        )

    required_span = max(float(minimum_final_straight_m), stop_distance_m)
    anchor_x, anchor_y = goal_x, goal_y
    remaining_span = required_span
    accumulated = 0.0
    for index in range(len(points) - 1, 0, -1):
        x1, y1 = points[index - 1]
        x2, y2 = points[index]
        segment = math.hypot(x2 - x1, y2 - y1)
        if segment <= 1.0e-12:
            continue
        if remaining_span <= segment:
            ratio = remaining_span / segment
            anchor_x = x2 + ratio * (x1 - x2)
            anchor_y = y2 + ratio * (y1 - y2)
            accumulated += remaining_span
            remaining_span = 0.0
            break
        anchor_x, anchor_y = x1, y1
        accumulated += segment
        remaining_span -= segment

    chord = math.hypot(goal_x - anchor_x, goal_y - anchor_y)
    if chord <= 1.0e-6 or accumulated + 1.0e-9 < required_span:
        return VirtualStop(
            stop_x, stop_y, 1.0, 0.0, 0.0,
            accumulated, False, 'insufficient_final_straight',
        )
    ux = (goal_x - anchor_x) / chord
    uy = (goal_y - anchor_y) / chord
    maximum_deviation = 0.0
    for x, y in points:
        projection = (x - anchor_x) * ux + (y - anchor_y) * uy
        if -1.0e-6 <= projection <= chord + 1.0e-6:
            deviation = abs((x - anchor_x) * uy - (y - anchor_y) * ux)
            maximum_deviation = max(maximum_deviation, deviation)
    if maximum_deviation > float(maximum_tail_deviation_m):
        return VirtualStop(
            stop_x, stop_y, ux, uy, math.atan2(uy, ux),
            accumulated, False, 'final_path_not_straight',
        )
    return VirtualStop(
        stop_x, stop_y, ux, uy, math.atan2(uy, ux),
        accumulated, True, 'path_projected',
    )


class TerminalState(Enum):
    TRACK_PATH = 'TRACK_PATH'
    TERMINAL_ALIGN = 'TERMINAL_ALIGN'
    TERMINAL_ADVANCE = 'TERMINAL_ADVANCE'
    PREDICTIVE_STOP = 'PREDICTIVE_STOP'
    POSITION_SETTLE = 'POSITION_SETTLE'
    FINAL_YAW = 'FINAL_YAW'
    FINAL_SETTLE = 'FINAL_SETTLE'
    SUCCEEDED = 'SUCCEEDED'
    TERMINAL_UNREACHABLE = 'TERMINAL_UNREACHABLE'


@dataclass(frozen=True)
class TerminalDecision:
    action: str
    heading_error_rad: float = 0.0
    goal_distance_m: float = math.inf
    distance_to_virtual_stop_m: float = math.inf
    stop_reason: str = ''
    failure_reason: str = ''


class TerminalApproachController:
    """Bounded discrete-Token terminal controller with a frozen approach."""

    def __init__(self, *, entry_distance_m, settle_time_s, maximum_attempts,
                 maximum_duration_s, minimum_reliable_displacement_m,
                 minimum_final_straight_m, maximum_tail_deviation_m,
                 heading_start_threshold_rad, heading_stop_threshold_rad,
                 final_yaw_start_threshold_rad, final_yaw_stop_threshold_rad):
        values = (
            entry_distance_m, settle_time_s, maximum_duration_s,
            minimum_reliable_displacement_m, minimum_final_straight_m,
            maximum_tail_deviation_m, heading_start_threshold_rad,
            heading_stop_threshold_rad, final_yaw_start_threshold_rad,
            final_yaw_stop_threshold_rad,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('terminal parameters must be finite')
        if not 0.20 <= entry_distance_m <= 2.0:
            raise ValueError('terminal entry distance must be in [0.20, 2.0] m')
        if not 0.10 <= settle_time_s <= 5.0:
            raise ValueError('terminal settle time must be in [0.10, 5.0] s')
        if not 1 <= int(maximum_attempts) <= 5:
            raise ValueError('maximum terminal attempts must be in [1, 5]')
        if not 1.0 <= maximum_duration_s <= 60.0:
            raise ValueError('terminal duration must be in [1, 60] s')
        if not 0.02 <= minimum_reliable_displacement_m <= 0.50:
            raise ValueError('minimum reliable displacement is outside bounds')
        if not 0.20 <= minimum_final_straight_m <= entry_distance_m:
            raise ValueError('minimum final straight must be within terminal entry')
        if not 0.005 <= maximum_tail_deviation_m <= 0.25:
            raise ValueError('maximum terminal tail deviation is outside bounds')
        if not 0.0 < heading_stop_threshold_rad < heading_start_threshold_rad < math.pi:
            raise ValueError('terminal heading thresholds must satisfy 0 < stop < start')
        if not 0.0 < final_yaw_stop_threshold_rad < final_yaw_start_threshold_rad < math.pi:
            raise ValueError('final yaw thresholds must satisfy 0 < stop < start')
        self.entry_distance_m = float(entry_distance_m)
        self.settle_time_s = float(settle_time_s)
        self.maximum_attempts = int(maximum_attempts)
        self.maximum_duration_s = float(maximum_duration_s)
        self.minimum_reliable_displacement_m = float(minimum_reliable_displacement_m)
        self.minimum_final_straight_m = float(minimum_final_straight_m)
        self.maximum_tail_deviation_m = float(maximum_tail_deviation_m)
        self.heading_start_threshold_rad = float(heading_start_threshold_rad)
        self.heading_stop_threshold_rad = float(heading_stop_threshold_rad)
        self.final_yaw_start_threshold_rad = float(final_yaw_start_threshold_rad)
        self.final_yaw_stop_threshold_rad = float(final_yaw_stop_threshold_rad)
        self.reset()

    def reset(self):
        self.state = TerminalState.TRACK_PATH
        self.virtual_stop = None
        self.prediction = None
        self.goal = None
        self.started_at_s = None
        self.state_started_at_s = None
        self.alignment_ready_since_s = None
        self.attempt_count = 0
        self.position_latched = False
        self.stationary_arrival = False
        self.stationary_needs_yaw = False
        self.stop_reason = ''
        self.failure_reason = ''

    def _set_state(self, state, now_s):
        self.state = state
        self.state_started_at_s = float(now_s)

    def _fail(self, reason, now_s):
        self.failure_reason = str(reason)
        self._set_state(TerminalState.TERMINAL_UNREACHABLE, now_s)
        return TerminalDecision('failed', failure_reason=self.failure_reason)

    def note_alignment_ready(self, now_s):
        if self.state != TerminalState.TERMINAL_ALIGN:
            return
        if self.alignment_ready_since_s is None:
            self.alignment_ready_since_s = float(now_s)
            return
        if now_s - self.alignment_ready_since_s >= self.settle_time_s:
            self._set_state(TerminalState.TERMINAL_ADVANCE, now_s)

    def note_alignment_active(self):
        self.alignment_ready_since_s = None

    def note_final_yaw_ready(self, now_s):
        if self.state == TerminalState.FINAL_YAW:
            self._set_state(TerminalState.FINAL_SETTLE, now_s)

    def _start_final_yaw(self, now_s):
        # Position acquisition and final-yaw correction are two independently
        # bounded physical operations.  Do not let path alignment/Token exit
        # consume nearly all of the yaw budget after position is already safe.
        # Resetting here cannot extend translation: FINAL_YAW publishes only
        # zero-linear turn/stand commands and retains the position drift gate.
        self.started_at_s = float(now_s)
        self._set_state(TerminalState.FINAL_YAW, now_s)

    def update(self, *, path, robot_x, robot_y, robot_yaw, goal_yaw,
               require_yaw, prediction, now_s, position_enter_radius_m,
               position_exit_radius_m, hard_failure_radius_m,
               stationary_yaw_tolerance_rad=None, stationary_settle_time_s=None):
        numeric = (robot_x, robot_y, robot_yaw, now_s,
                   position_enter_radius_m, position_exit_radius_m,
                   hard_failure_radius_m)
        if not all(math.isfinite(float(value)) for value in numeric):
            return self._fail('non_finite_terminal_input', now_s if math.isfinite(now_s) else 0.0)
        if not 0.0 < position_enter_radius_m <= position_exit_radius_m <= hard_failure_radius_m:
            return self._fail('invalid_position_hysteresis', now_s)
        if not path:
            return self._fail('empty_terminal_path', now_s)
        goal = (float(path[-1][0]), float(path[-1][1]))
        goal_distance = math.hypot(goal[0] - robot_x, goal[1] - robot_y)

        # Entry validation may fail before started_at_s or virtual_stop exists.
        # Keep that failure latched until the caller explicitly resets the goal.
        if self.state == TerminalState.TERMINAL_UNREACHABLE:
            return TerminalDecision('failed', goal_distance_m=goal_distance,
                                    failure_reason=self.failure_reason)

        yaw_error = (
            normalize_angle(float(goal_yaw) - robot_yaw) if require_yaw else 0.0
        )
        if not math.isfinite(yaw_error):
            return self._fail('non_finite_goal_yaw', now_s)
        stationary_yaw_limit = self.final_yaw_stop_threshold_rad
        stationary_dwell = self.settle_time_s
        if stationary_yaw_tolerance_rad is not None:
            if not math.isfinite(stationary_yaw_tolerance_rad) or stationary_yaw_tolerance_rad <= 0:
                return self._fail('invalid_stationary_yaw_tolerance', now_s)
            stationary_yaw_limit = min(stationary_yaw_limit, stationary_yaw_tolerance_rad)
        if stationary_settle_time_s is not None:
            if not math.isfinite(stationary_settle_time_s) or stationary_settle_time_s < 0:
                return self._fail('invalid_stationary_settle_time', now_s)
            stationary_dwell = max(stationary_dwell, stationary_settle_time_s)
        # A goal at the current pose legitimately has a one-cell path. Validate
        # actual pose over the normal settle interval without inventing a path
        # or emitting a forward command to create one. If yaw is not yet valid,
        # use the existing bounded final-yaw controller after position settles.
        # Turning primitives can translate the feet too. Once the measured
        # position enters the capture band, stop chasing the approach heading:
        # settle and validate the final pose, with the same drift/timeout gates.
        if (self.state in {TerminalState.TRACK_PATH, TerminalState.TERMINAL_ALIGN}
                and goal_distance <= position_enter_radius_m):
            self.stationary_arrival = True
            self.stationary_needs_yaw = require_yaw and abs(yaw_error) > stationary_yaw_limit
            self.position_latched = True
            self.goal = goal
            if self.started_at_s is None:
                self.started_at_s = float(now_s)
            self._set_state(TerminalState.POSITION_SETTLE if self.stationary_needs_yaw
                            else TerminalState.FINAL_SETTLE, now_s)
        if self.stationary_arrival:
            if now_s - self.started_at_s > self.maximum_duration_s:
                return self._fail('terminal_timeout', now_s)
            if goal_distance > position_exit_radius_m:
                return self._fail('stationary_goal_pose_drift', now_s)
            if self.state == TerminalState.POSITION_SETTLE:
                if now_s - self.state_started_at_s < stationary_dwell:
                    return TerminalDecision('hold', goal_distance_m=goal_distance)
                self._start_final_yaw(now_s)
            if self.state == TerminalState.FINAL_YAW:
                return TerminalDecision('final_yaw', heading_error_rad=yaw_error,
                                        goal_distance_m=goal_distance)
            yaw_limit = (self.final_yaw_stop_threshold_rad if self.stationary_needs_yaw
                         else stationary_yaw_limit)
            if abs(yaw_error) > yaw_limit:
                return self._fail('stationary_goal_pose_drift', now_s)
            if (self.state != TerminalState.SUCCEEDED
                    and now_s - self.state_started_at_s < stationary_dwell):
                return TerminalDecision('hold', goal_distance_m=goal_distance)
            if self.state != TerminalState.SUCCEEDED:
                self._set_state(TerminalState.SUCCEEDED, now_s)
            return TerminalDecision('succeeded', goal_distance_m=goal_distance)

        if self.state == TerminalState.TRACK_PATH:
            if goal_distance > self.entry_distance_m:
                return TerminalDecision('track', goal_distance_m=goal_distance)
            virtual_stop = compute_virtual_stop(
                path,
                prediction.stop_distance_m,
                minimum_final_straight_m=self.minimum_final_straight_m,
                maximum_tail_deviation_m=self.maximum_tail_deviation_m,
            )
            if not virtual_stop.valid and virtual_stop.reason == 'insufficient_final_straight':
                # A short new plan after a stopped approach need not contain
                # the full nominal 0.5m tail. It must still fit one reliable
                # displacement plus the predicted stopping distance, and pass
                # the same straightness check on the collision-checked path.
                available_span = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                                     for a, b in zip(path, path[1:]))
                if available_span >= (self.minimum_reliable_displacement_m
                                      + prediction.stop_distance_m):
                    virtual_stop = compute_virtual_stop(
                        path, prediction.stop_distance_m,
                        minimum_final_straight_m=available_span,
                        maximum_tail_deviation_m=self.maximum_tail_deviation_m,
                    )
            if not virtual_stop.valid:
                return self._fail(virtual_stop.reason, now_s)
            self.virtual_stop = virtual_stop
            self.prediction = prediction
            self.goal = goal
            self.started_at_s = float(now_s)
            self.attempt_count = 1
            self._set_state(TerminalState.TERMINAL_ALIGN, now_s)

        if now_s - self.started_at_s > self.maximum_duration_s:
            return self._fail('terminal_timeout', now_s)
        virtual_stop = self.virtual_stop
        heading_error = normalize_angle(virtual_stop.approach_heading_rad - robot_yaw)
        signed_to_stop = (
            (virtual_stop.x - robot_x) * virtual_stop.approach_x
            + (virtual_stop.y - robot_y) * virtual_stop.approach_y
        )

        if self.state == TerminalState.TERMINAL_ALIGN:
            return TerminalDecision(
                'align', heading_error, goal_distance, signed_to_stop,
            )
        if self.state == TerminalState.TERMINAL_ADVANCE:
            predictive_threshold = (
                position_enter_radius_m + prediction.stop_distance_m
            )
            if signed_to_stop <= 0.0 or goal_distance <= predictive_threshold:
                self.stop_reason = (
                    'virtual_stop_reached'
                    if signed_to_stop <= 0.0 else 'predicted_goal_capture'
                )
                self._set_state(TerminalState.PREDICTIVE_STOP, now_s)
                return TerminalDecision(
                    'hold', heading_error, goal_distance, signed_to_stop,
                    stop_reason=self.stop_reason,
                )
            if abs(heading_error) > self.heading_start_threshold_rad:
                self.stop_reason = 'terminal_heading_drift'
                self._set_state(TerminalState.PREDICTIVE_STOP, now_s)
                return TerminalDecision(
                    'hold', heading_error, goal_distance, signed_to_stop,
                    stop_reason=self.stop_reason,
                )
            return TerminalDecision(
                'forward_slow', heading_error, goal_distance, signed_to_stop,
            )
        if self.state == TerminalState.PREDICTIVE_STOP:
            if now_s - self.state_started_at_s >= self.settle_time_s:
                self._set_state(TerminalState.POSITION_SETTLE, now_s)
            return TerminalDecision(
                'hold', heading_error, goal_distance, signed_to_stop,
                stop_reason=self.stop_reason,
            )
        if self.state == TerminalState.POSITION_SETTLE:
            forward_remaining = (
                (goal[0] - robot_x) * virtual_stop.approach_x
                + (goal[1] - robot_y) * virtual_stop.approach_y
            )
            if goal_distance <= position_enter_radius_m:
                self.position_latched = True
            elif (
                forward_remaining <= 0.0
                and goal_distance <= position_exit_radius_m
            ):
                # A discrete walking Token can cross the goal plane without
                # ever sampling inside the narrower entry radius.  Crossing
                # is one-way evidence that the commanded approach completed;
                # accept it only inside the already-approved final hysteresis
                # radius, then keep the normal final-yaw and drift checks.
                self.position_latched = True
                self.stop_reason = 'goal_plane_crossed_within_hysteresis'
            if self.position_latched and goal_distance <= position_exit_radius_m:
                if require_yaw:
                    self._start_final_yaw(now_s)
                    return TerminalDecision(
                        'final_yaw',
                        normalize_angle(float(goal_yaw) - robot_yaw),
                        goal_distance,
                        signed_to_stop,
                    )
                self._set_state(TerminalState.SUCCEEDED, now_s)
                return TerminalDecision('succeeded', goal_distance_m=goal_distance)
            if goal_distance > hard_failure_radius_m:
                return self._fail('position_hard_failure', now_s)
            if forward_remaining <= 0.0:
                return self._fail('goal_overshot_without_reverse_token', now_s)
            if forward_remaining < self.minimum_reliable_displacement_m:
                return self._fail('residual_below_reliable_token_displacement', now_s)
            if self.attempt_count >= self.maximum_attempts:
                return self._fail('maximum_terminal_attempts', now_s)
            # A retry is allowed only when another complete slow Token can run
            # before the predictive stop boundary. Never pulse forward/stand.
            if goal_distance <= position_enter_radius_m + prediction.stop_distance_m:
                return self._fail('no_reliable_predictive_retry_window', now_s)
            self.attempt_count += 1
            self.alignment_ready_since_s = None
            self._set_state(TerminalState.TERMINAL_ALIGN, now_s)
            return TerminalDecision('hold', goal_distance_m=goal_distance)
        if self.state == TerminalState.FINAL_YAW:
            yaw_error = normalize_angle(float(goal_yaw) - robot_yaw)
            return TerminalDecision(
                'final_yaw', yaw_error, goal_distance, signed_to_stop,
            )
        if self.state == TerminalState.FINAL_SETTLE:
            yaw_error = normalize_angle(float(goal_yaw) - robot_yaw)
            if now_s - self.state_started_at_s < self.settle_time_s:
                return TerminalDecision(
                    'hold', yaw_error, goal_distance, signed_to_stop,
                )
            if (
                goal_distance <= position_exit_radius_m
                and abs(yaw_error) <= self.final_yaw_stop_threshold_rad
            ):
                self._set_state(TerminalState.SUCCEEDED, now_s)
                return TerminalDecision('succeeded', goal_distance_m=goal_distance)
            if goal_distance > hard_failure_radius_m:
                return self._fail('final_yaw_position_hard_failure', now_s)
            if abs(yaw_error) > self.final_yaw_stop_threshold_rad:
                # A settled humanoid/localizer can briefly leave the yaw band.
                # Re-enter the already-bounded zero-linear yaw controller;
                # its original deadline and reversal limit remain in force.
                self._set_state(TerminalState.FINAL_YAW, now_s)
                return TerminalDecision(
                    'final_yaw', yaw_error, goal_distance, signed_to_stop,
                )
            # Position left the final hysteresis band but remains inside the
            # hard failure radius. Hold stand and allow localization to settle;
            # never emit another translation after final-yaw has begun.
            return TerminalDecision(
                'hold', yaw_error, goal_distance, signed_to_stop,
                stop_reason='final_position_hysteresis_wait',
            )
        if self.state == TerminalState.SUCCEEDED:
            return TerminalDecision('succeeded', goal_distance_m=goal_distance)
        if self.state == TerminalState.TERMINAL_UNREACHABLE:
            return TerminalDecision('failed', goal_distance_m=goal_distance,
                                    failure_reason=self.failure_reason)
        return self._fail('unknown_terminal_state', now_s)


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
        self.declare_parameter('precision_goal_tolerance', 0.15)
        self.declare_parameter('precision_goal_trigger_tolerance', 0.10)
        self.declare_parameter('position_only_goal_tolerance', 0.30)
        self.declare_parameter('position_only_goal_trigger_tolerance', 0.20)
        self.declare_parameter('goal_dwell_time', 0.5)
        self.declare_parameter(
            'goal_yaw_trigger_tolerance', math.radians(5.0))
        self.declare_parameter(
            'goal_yaw_tolerance', math.radians(7.0))
        self.declare_parameter(
            'precision_goal_yaw_trigger_tolerance', math.radians(5.0))
        self.declare_parameter(
            'precision_goal_yaw_tolerance', math.radians(8.0))
        self.declare_parameter('goal_yaw_dwell_time', 0.5)
        self.declare_parameter('goal_yaw_alignment_timeout', 5.0)
        self.declare_parameter('final_yaw_minimum_turn_time', 0.35)
        self.declare_parameter('final_yaw_reversal_settle_time', 0.60)
        self.declare_parameter('final_yaw_completion_hold_time', 0.06)
        self.declare_parameter('execute_final_yaw', False)
        self.declare_parameter('terminal_control_enabled', True)
        self.declare_parameter('terminal_entry_distance', 0.70)
        self.declare_parameter('terminal_heading_freeze_distance', 0.30)
        self.declare_parameter('forward_normal_tail_distance', 0.14)
        self.declare_parameter('forward_slow_tail_distance', 0.07)
        self.declare_parameter('forward_normal_entry_tail_distance', -1.0)
        self.declare_parameter('forward_normal_loop_tail_distance', -1.0)
        self.declare_parameter('forward_normal_exit_tail_distance', -1.0)
        self.declare_parameter('forward_slow_entry_tail_distance', -1.0)
        self.declare_parameter('forward_slow_loop_tail_distance', -1.0)
        self.declare_parameter('forward_slow_exit_tail_distance', -1.0)
        self.declare_parameter('terminal_command_latency_sec', 0.08)
        self.declare_parameter('terminal_localization_margin', 0.03)
        self.declare_parameter('terminal_velocity_timeout', 0.25)
        self.declare_parameter('terminal_settle_sec', 0.75)
        self.declare_parameter('maximum_terminal_attempts', 2)
        self.declare_parameter('maximum_terminal_duration', 12.0)
        self.declare_parameter('minimum_reliable_token_displacement', 0.12)
        self.declare_parameter('minimum_terminal_straight_distance', 0.50)
        self.declare_parameter('maximum_terminal_tail_deviation', 0.08)
        self.declare_parameter(
            'terminal_heading_start_tolerance', math.radians(15.0))
        self.declare_parameter(
            'terminal_heading_stop_tolerance', math.radians(8.0))
        self.declare_parameter(
            'terminal_final_yaw_start_tolerance', math.radians(15.0))
        self.declare_parameter(
            'terminal_final_yaw_stop_tolerance', math.radians(8.0))
        self.declare_parameter('terminal_hard_failure_margin', 0.08)
        self.declare_parameter(
            'terminal_token_phase_topic', '/g1pilot/token_phase')
        self.declare_parameter('terminal_token_phase_timeout', 0.50)
        self.declare_parameter(
            'terminal_diagnostics_topic', '/g1pilot/terminal_navigation_state')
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
        self.declare_parameter(
            'navigation_motion_mode_topic',
            '/g1pilot/navigation_motion_mode')
        self.declare_parameter(
            'navigation_arrival_profile_topic',
            '/g1pilot/navigation_arrival_profile')
        self.declare_parameter('lateral_alignment_tolerance_deg', 8.0)
        self.declare_parameter('lateral_speed_mps', 0.15)
        self.declare_parameter('lateral_emergency_distance', 0.30)
        self.declare_parameter('lateral_obstacle_half_angle_deg', 25.0)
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
        self.precision_goal_tol = float(
            self.get_parameter('precision_goal_tolerance').value)
        self.precision_goal_trigger_tol = float(
            self.get_parameter('precision_goal_trigger_tolerance').value)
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
        self.precision_goal_yaw_trigger_tol = float(
            self.get_parameter(
                'precision_goal_yaw_trigger_tolerance').value)
        self.precision_goal_yaw_tol = float(
            self.get_parameter('precision_goal_yaw_tolerance').value)
        self.goal_yaw_dwell_time = float(
            self.get_parameter('goal_yaw_dwell_time').value)
        self.goal_yaw_alignment_timeout = float(
            self.get_parameter('goal_yaw_alignment_timeout').value)
        self.final_yaw_minimum_turn_time = float(
            self.get_parameter('final_yaw_minimum_turn_time').value)
        self.final_yaw_reversal_settle_time = float(
            self.get_parameter('final_yaw_reversal_settle_time').value)
        self.final_yaw_completion_hold_time = float(
            self.get_parameter('final_yaw_completion_hold_time').value)
        self.execute_final_yaw = bool(
            self.get_parameter('execute_final_yaw').value)
        self.terminal_control_enabled = bool(
            self.get_parameter('terminal_control_enabled').value)
        self.terminal_entry_distance = float(
            self.get_parameter('terminal_entry_distance').value)
        self.terminal_heading_freeze_distance = float(
            self.get_parameter('terminal_heading_freeze_distance').value)
        self.forward_tail_distances = {
            'forward_normal': float(self.get_parameter(
                'forward_normal_tail_distance').value),
            'forward_slow': float(self.get_parameter(
                'forward_slow_tail_distance').value),
        }
        self.phase_tail_distances = {}
        for intent in ('forward_normal', 'forward_slow'):
            for phase in ('entry', 'loop', 'exit'):
                value = float(self.get_parameter(
                    f'{intent}_{phase}_tail_distance').value)
                if 0.0 <= value <= 1.0:
                    self.phase_tail_distances[(intent, phase)] = value
                elif value != -1.0:
                    raise ValueError(
                        'phase tail distances must be -1 or in [0, 1] m')
        self.terminal_command_latency = float(
            self.get_parameter('terminal_command_latency_sec').value)
        self.terminal_localization_margin = float(
            self.get_parameter('terminal_localization_margin').value)
        self.terminal_velocity_timeout = float(
            self.get_parameter('terminal_velocity_timeout').value)
        self.terminal_settle_sec = float(
            self.get_parameter('terminal_settle_sec').value)
        self.maximum_terminal_attempts = int(
            self.get_parameter('maximum_terminal_attempts').value)
        self.maximum_terminal_duration = float(
            self.get_parameter('maximum_terminal_duration').value)
        self.minimum_reliable_token_displacement = float(
            self.get_parameter('minimum_reliable_token_displacement').value)
        self.minimum_terminal_straight_distance = float(
            self.get_parameter('minimum_terminal_straight_distance').value)
        self.maximum_terminal_tail_deviation = float(
            self.get_parameter('maximum_terminal_tail_deviation').value)
        self.terminal_heading_start_tolerance = float(
            self.get_parameter('terminal_heading_start_tolerance').value)
        self.terminal_heading_stop_tolerance = float(
            self.get_parameter('terminal_heading_stop_tolerance').value)
        self.terminal_final_yaw_start_tolerance = float(
            self.get_parameter('terminal_final_yaw_start_tolerance').value)
        self.terminal_final_yaw_stop_tolerance = float(
            self.get_parameter('terminal_final_yaw_stop_tolerance').value)
        self.terminal_hard_failure_margin = float(
            self.get_parameter('terminal_hard_failure_margin').value)
        self.terminal_token_phase_timeout = float(
            self.get_parameter('terminal_token_phase_timeout').value)
        if not 0.05 <= self.terminal_velocity_timeout <= 2.0:
            raise ValueError('terminal_velocity_timeout must be in [0.05, 2.0]')
        if not 0.0 <= self.terminal_command_latency <= 1.0:
            raise ValueError('terminal command latency must be in [0, 1] s')
        if not 0.0 <= self.terminal_localization_margin <= 0.50:
            raise ValueError('terminal localization margin must be in [0, 0.50] m')
        if not 0.0 <= self.terminal_hard_failure_margin <= 0.50:
            raise ValueError('terminal hard failure margin must be in [0, 0.50] m')
        if not 0.10 <= self.terminal_heading_freeze_distance <= self.terminal_entry_distance:
            raise ValueError('terminal heading freeze distance is outside bounds')
        if not 0.05 <= self.terminal_token_phase_timeout <= 2.0:
            raise ValueError('terminal token phase timeout must be in [0.05, 2.0]')
        for tail_distance in self.forward_tail_distances.values():
            if not 0.0 <= tail_distance <= 1.0:
                raise ValueError('terminal tail distance must be in [0, 1] m')
        self.arrival_gate = GoalArrivalGate(
            trigger_tolerance_m=self.goal_trigger_tol,
            final_tolerance_m=float(self.goal_tol),
            dwell_time_s=self.goal_dwell_time,
            yaw_trigger_tolerance_rad=self.goal_yaw_trigger_tol,
            yaw_final_tolerance_rad=self.goal_yaw_tol,
            yaw_dwell_time_s=self.goal_yaw_dwell_time,
            yaw_alignment_timeout_s=self.goal_yaw_alignment_timeout,
            hard_failure_tolerance_m=(
                float(self.goal_tol) + self.terminal_hard_failure_margin),
        )
        self.precision_arrival_gate = GoalArrivalGate(
            trigger_tolerance_m=self.precision_goal_trigger_tol,
            final_tolerance_m=self.precision_goal_tol,
            dwell_time_s=self.goal_dwell_time,
            yaw_trigger_tolerance_rad=self.precision_goal_yaw_trigger_tol,
            yaw_final_tolerance_rad=self.precision_goal_yaw_tol,
            yaw_dwell_time_s=self.goal_yaw_dwell_time,
            yaw_alignment_timeout_s=self.goal_yaw_alignment_timeout,
            hard_failure_tolerance_m=(
                self.precision_goal_tol + self.terminal_hard_failure_margin),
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
            hard_failure_tolerance_m=(
                self.position_only_goal_tol + self.terminal_hard_failure_margin),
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
        self.lateral_alignment_tolerance = math.radians(float(
            self.get_parameter('lateral_alignment_tolerance_deg').value))
        self.lateral_speed = float(
            self.get_parameter('lateral_speed_mps').value)
        self.lateral_emergency_distance = float(
            self.get_parameter('lateral_emergency_distance').value)
        self.lateral_obstacle_half_angle = math.radians(float(
            self.get_parameter('lateral_obstacle_half_angle_deg').value))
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
        if self.final_yaw_minimum_turn_time <= 0.0:
            raise ValueError('final_yaw_minimum_turn_time must be positive')
        if self.final_yaw_reversal_settle_time <= 0.0:
            raise ValueError('final_yaw_reversal_settle_time must be positive')
        if self.final_yaw_completion_hold_time <= 0.0:
            raise ValueError('final_yaw_completion_hold_time must be positive')
        if not 0.0 < self.minimum_turn_command <= self.wz_lim:
            raise ValueError('minimum_turn_command must be in (0, wz_limit]')
        self.turn_execution_gate = TurnExecutionGate(
            start_threshold_rad=self.turn_in_place_threshold,
            stop_threshold_rad=self.turn_resume_threshold,
            minimum_turn_time_s=self.minimum_turn_motion_time,
            settle_time_s=self.turn_stand_settle_time,
            completion_hold_time_s=self.turn_completion_hold_time,
        )
        self.final_yaw_turn_gate = TurnExecutionGate(
            start_threshold_rad=self.goal_yaw_trigger_tol,
            stop_threshold_rad=min(
                self.turn_resume_threshold,
                self.goal_yaw_trigger_tol * 0.72,
            ),
            minimum_turn_time_s=self.final_yaw_minimum_turn_time,
            settle_time_s=self.final_yaw_reversal_settle_time,
            completion_hold_time_s=self.final_yaw_completion_hold_time,
            maximum_reversals=1,
        )
        self.terminal_heading_turn_gate = TurnExecutionGate(
            start_threshold_rad=self.terminal_heading_start_tolerance,
            stop_threshold_rad=self.terminal_heading_stop_tolerance,
            minimum_turn_time_s=self.minimum_turn_motion_time,
            settle_time_s=self.turn_stand_settle_time,
            completion_hold_time_s=self.turn_completion_hold_time,
            maximum_reversals=1,
        )
        self.terminal_final_yaw_turn_gate = make_terminal_final_yaw_gate(
            # Initiate correction outside the accepted final-yaw band, not
            # only at 15 degrees: otherwise 8..15 degrees waits until timeout.
            # The narrower stop band supplies hysteresis without relaxing the
            # final acceptance threshold or allowing extra reverse attempts.
            acceptance_rad=self.terminal_final_yaw_stop_tolerance,
            trigger_rad=self.goal_yaw_trigger_tol,
            minimum_turn_time_s=self.final_yaw_minimum_turn_time,
            settle_time_s=self.final_yaw_reversal_settle_time,
            completion_hold_time_s=self.final_yaw_completion_hold_time,
        )
        self.terminal_controller = TerminalApproachController(
            entry_distance_m=self.terminal_entry_distance,
            settle_time_s=self.terminal_settle_sec,
            maximum_attempts=self.maximum_terminal_attempts,
            maximum_duration_s=self.maximum_terminal_duration,
            minimum_reliable_displacement_m=(
                self.minimum_reliable_token_displacement),
            minimum_final_straight_m=self.minimum_terminal_straight_distance,
            maximum_tail_deviation_m=self.maximum_terminal_tail_deviation,
            heading_start_threshold_rad=self.terminal_heading_start_tolerance,
            heading_stop_threshold_rad=self.terminal_heading_stop_tolerance,
            final_yaw_start_threshold_rad=(
                self.terminal_final_yaw_start_tolerance),
            final_yaw_stop_threshold_rad=(
                self.terminal_final_yaw_stop_tolerance),
        )
        if not 0.0 <= self.minimum_forward_speed <= self.vx_lim:
            raise ValueError(
                'minimum_forward_speed must be in [0, vx_limit]')
        if not 0.0 < self.lateral_speed <= self.vy_lim:
            raise ValueError('lateral_speed_mps must be in (0, vy_limit]')
        if not 0.0 < self.lateral_alignment_tolerance < math.pi / 2.0:
            raise ValueError('lateral alignment tolerance is invalid')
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
        if not 0.0 < self.lateral_emergency_distance <= self.avoid_radius:
            raise ValueError('lateral emergency distance is invalid')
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
        self.motion_mode = 'forward_path'
        self.arrival_profile = 'default'

        self.require_source_timing = os.environ.get("G1_SOURCE_TIMING_REQUIRED") == "1"
        self.source_timing = {}
        if self.require_source_timing:
            from g1_source_timing import sample_is_fresh
            self.source_sample_check = sample_is_fresh
        from rclpy.qos import ReliabilityPolicy
        timing_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(String, '/g1pilot/perception_source_status', self.cb_source_timing, timing_qos)
        qos = QoSProfile(depth=10)
        sensor_latest = QoSProfile(depth=1)
        self.sub_odom = self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.cb_odom, sensor_latest)
        self.sub_auto_enable = self.create_subscription(Bool, self.auto_enable_topic, self.cb_auto_enable, qos)
        self.sub_emergency_stop = self.create_subscription(
            Bool, self.emergency_stop_topic, self.cb_emergency_stop, qos)
        self.sub_motion_mode = self.create_subscription(
            String,
            self.get_parameter('navigation_motion_mode_topic').value,
            self.cb_motion_mode,
            qos)
        self.sub_arrival_profile = self.create_subscription(
            String,
            self.get_parameter('navigation_arrival_profile_topic').value,
            self.cb_arrival_profile,
            qos)
        self.sub_token_phase = self.create_subscription(
            String,
            self.get_parameter('terminal_token_phase_topic').value,
            self.cb_token_phase,
            qos)
        self.sub_path = self.create_subscription(Path, self.path_topic, self.cb_path, qos)
        self.sub_scan = self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self.cb_scan, sensor_latest)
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
        self.pub_terminal_diagnostics = self.create_publisher(
            String,
            self.get_parameter('terminal_diagnostics_topic').value,
            qos)
        self.pub_wp_marker = self.create_publisher(Marker, '/g1pilot/waypoint_marker', qos)
        self.pub_goal_marker = self.create_publisher(Marker, '/g1pilot/goal_marker', qos)
        self.timer = self.create_timer(1.0 / self.rate, self.loop)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.have_pose = False
        self.raw_pose = (0.0, 0.0, 0.0)
        self.raw_pose_frame = ''
        self.last_odom_time = 0.0
        self.last_velocity_source_time = None
        self.last_velocity_pose = None
        self.estimated_velocity_world = (0.0, 0.0)
        self.last_velocity_time = None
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
        self.token_phase = None
        self.last_token_phase_time = None
        self.last_terminal_diagnostic_time = 0.0
        self.last_terminal_failure_warning = 0.0

    def set_navigation_state(self, state):
        state = str(state)
        if state == getattr(self, 'navigation_state', ''):
            return
        self.navigation_state = state
        publisher = getattr(self, 'pub_navigation_state', None)
        if publisher is not None:
            publisher.publish(String(data=state))
            self.get_logger().info(f'Navigation state: {state}')

    def cb_source_timing(self, msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                self.source_timing = value
        except (ValueError, TypeError):
            pass

    def source_sample_fresh(self, stamp_ns, now):
        if not getattr(self, 'require_source_timing', False):
            return True
        return stamp_ns is not None and self.source_sample_check(self.source_timing, stamp_ns * 1e-9, now)

    def cb_odom(self, msg: Odometry):
        stamp = int(msg.header.stamp.sec) * 1000000000 + int(msg.header.stamp.nanosec)
        previous = getattr(self, 'last_odom_source_stamp', None)
        if stamp <= 0 or (previous is not None and stamp <= previous):
            return
        if not self.source_sample_fresh(stamp, time.monotonic()):
            return
        self.last_odom_source_stamp = stamp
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

    def cb_token_phase(self, msg: String):
        value = str(msg.data or '').strip().lower()
        self.token_phase = value if value in {'entry', 'loop', 'exit'} else None
        self.last_token_phase_time = time.monotonic()

    def update_pose(self, target_frame):
        if (
            not self.have_pose
            or not self.source_sample_fresh(getattr(self, "last_odom_source_stamp", None), time.monotonic())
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
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            return False
        source_time = self.last_odom_time
        if source_time != self.last_velocity_source_time:
            if self.last_velocity_pose is not None and self.last_velocity_source_time is not None:
                dt = source_time - self.last_velocity_source_time
                if 1.0e-3 <= dt <= self.terminal_velocity_timeout:
                    vx = (x - self.last_velocity_pose[0]) / dt
                    vy = (y - self.last_velocity_pose[1]) / dt
                    if all(math.isfinite(value) for value in (vx, vy)):
                        self.estimated_velocity_world = (vx, vy)
                        self.last_velocity_time = source_time
                    else:
                        self.last_velocity_time = None
                else:
                    self.last_velocity_time = None
            self.last_velocity_pose = (x, y)
            self.last_velocity_source_time = source_time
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

    def cb_motion_mode(self, msg: String):
        value = str(msg.data or 'forward_path')
        if value not in {'forward_path', 'lateral_path_aligned'}:
            self.get_logger().error(
                f'Rejected unsupported navigation motion mode: {value!r}')
            return
        if value != self.motion_mode:
            self.motion_mode = value
            self.reset_turn_execution()
            self.reset_final_yaw_execution()
            self.get_logger().warning(f'Navigation motion mode: {value}')

    def cb_arrival_profile(self, msg: String):
        value = str(msg.data or 'default')
        if value not in {'default', 'precision_table2'}:
            self.get_logger().error(
                f'Rejected unsupported navigation arrival profile: {value!r}')
            return
        if value != self.arrival_profile:
            self.arrival_profile = value
            self.reset_arrival_gates()
            self.get_logger().warning(
                f'Navigation arrival profile: {value}')

    def cb_emergency_stop(self, msg: Bool):
        self.operator_interlock.update_emergency_stop(msg.data)
        if msg.data:
            self.reset_arrival_gates()
            self.reset_turn_execution()
            self.front_obstacle_history.clear()

    def reset_arrival_gates(self):
        self.arrival_gate.reset()
        precision_gate = getattr(self, 'precision_arrival_gate', None)
        if precision_gate is not None:
            precision_gate.reset()
        position_only_gate = getattr(self, 'position_only_arrival_gate', None)
        if position_only_gate is not None:
            position_only_gate.reset()
        terminal_controller = getattr(self, 'terminal_controller', None)
        if terminal_controller is not None:
            terminal_controller.reset()
        terminal_heading_gate = getattr(self, 'terminal_heading_turn_gate', None)
        if terminal_heading_gate is not None:
            terminal_heading_gate.reset()
        terminal_final_gate = getattr(
            self, 'terminal_final_yaw_turn_gate', None)
        if terminal_final_gate is not None:
            terminal_final_gate.reset()
        self.reset_final_yaw_execution()

    def reset_turn_execution(self):
        self.turning_in_place = False
        gate = getattr(self, 'turn_execution_gate', None)
        if gate is not None:
            gate.reset()

    def reset_final_yaw_execution(self):
        gate = getattr(self, 'final_yaw_turn_gate', None)
        if gate is not None:
            gate.reset()

    def terminal_stop_prediction(self, now):
        provisional = self.forward_tail_distances['forward_slow']
        approach = compute_virtual_stop(
            self.path,
            provisional + self.terminal_localization_margin,
            minimum_final_straight_m=self.minimum_terminal_straight_distance,
            maximum_tail_deviation_m=self.maximum_terminal_tail_deviation,
        )
        velocity_age = math.inf
        velocity_along_path = 0.0
        if self.last_velocity_time is not None:
            velocity_age = max(0.0, now - self.last_velocity_time)
            if approach.valid:
                velocity_along_path = (
                    self.estimated_velocity_world[0] * approach.approach_x
                    + self.estimated_velocity_world[1] * approach.approach_y
                )
        token_phase = None
        if (
            self.last_token_phase_time is not None
            and now - self.last_token_phase_time <= self.terminal_token_phase_timeout
        ):
            token_phase = self.token_phase
        return predict_stop_distance(
            intent='forward_slow',
            token_phase=token_phase,
            velocity_along_path_mps=velocity_along_path,
            velocity_age_s=velocity_age,
            velocity_timeout_s=self.terminal_velocity_timeout,
            command_latency_s=self.terminal_command_latency,
            localization_margin_m=self.terminal_localization_margin,
            intent_tail_distances=self.forward_tail_distances,
            phase_tail_distances=self.phase_tail_distances,
        )

    def publish_terminal_diagnostics(
        self, decision, prediction, final_yaw_error, now
    ):
        if now - self.last_terminal_diagnostic_time < 0.20:
            return
        controller = self.terminal_controller
        virtual_stop = controller.virtual_stop
        predicted_x = predicted_y = None
        if virtual_stop is not None:
            predicted_x = self.x + prediction.stop_distance_m * virtual_stop.approach_x
            predicted_y = self.y + prediction.stop_distance_m * virtual_stop.approach_y
        def finite_or_none(value):
            value = float(value)
            return value if math.isfinite(value) else None
        payload = {
            'terminal_state': controller.state.value,
            'goal_distance': finite_or_none(decision.goal_distance_m),
            'final_approach_heading': (
                None if virtual_stop is None
                else virtual_stop.approach_heading_rad),
            'final_approach_unit_x': (
                None if virtual_stop is None else virtual_stop.approach_x),
            'final_approach_unit_y': (
                None if virtual_stop is None else virtual_stop.approach_y),
            'final_approach_heading_frozen': virtual_stop is not None,
            'terminal_heading_freeze_distance': (
                self.terminal_heading_freeze_distance),
            'predicted_tail_distance': prediction.tail_distance_m,
            'latency_distance': prediction.latency_distance_m,
            'localization_margin': prediction.localization_margin_m,
            'predicted_stop_distance': prediction.stop_distance_m,
            'virtual_stop_x': None if virtual_stop is None else virtual_stop.x,
            'virtual_stop_y': None if virtual_stop is None else virtual_stop.y,
            'distance_to_virtual_stop': finite_or_none(
                decision.distance_to_virtual_stop_m),
            'predicted_stop_x': predicted_x,
            'predicted_stop_y': predicted_y,
            'position_latched': controller.position_latched,
            'terminal_attempt_count': controller.attempt_count,
            'terminal_elapsed_sec': (
                0.0 if controller.started_at_s is None
                else max(0.0, now - controller.started_at_s)),
            'final_yaw_error': finite_or_none(final_yaw_error),
            'stop_reason': decision.stop_reason or controller.stop_reason,
            'failure_reason': decision.failure_reason or controller.failure_reason,
            'stop_prediction_reason': prediction.reason,
        }
        self.pub_terminal_diagnostics.publish(
            String(data=json.dumps(payload, sort_keys=True, allow_nan=False)))
        self.last_terminal_diagnostic_time = now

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
        stamp = int(msg.header.stamp.sec) * 1000000000 + int(msg.header.stamp.nanosec)
        previous = getattr(self, 'last_scan_source_stamp', None)
        if stamp <= 0 or (previous is not None and stamp <= previous):
            return
        if not self.source_sample_fresh(stamp, time.monotonic()):
            return
        self.last_scan_source_stamp = stamp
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
            and self.source_sample_fresh(getattr(self, "last_scan_source_stamp", None), now)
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
        path_changed = not same_path_geometry(self.path, new_path)
        terminal = getattr(self, 'terminal_controller', None)
        if (
            path_changed
            and terminal is not None
            and terminal.state != TerminalState.TRACK_PATH
            and terminal.virtual_stop is not None
            and terminal.prediction is not None
            and new_path
            and math.hypot(
                new_path[-1][0] - self.x,
                new_path[-1][1] - self.y,
            ) <= self.terminal_heading_freeze_distance
        ):
            refreshed_stop = compute_virtual_stop(
                new_path,
                terminal.prediction.stop_distance_m,
                minimum_final_straight_m=self.minimum_terminal_straight_distance,
                maximum_tail_deviation_m=self.maximum_terminal_tail_deviation,
            )
            old_stop = terminal.virtual_stop
            path_changed = not (
                refreshed_stop.valid
                and math.hypot(
                    refreshed_stop.x - old_stop.x,
                    refreshed_stop.y - old_stop.y,
                ) <= 0.03
                and abs(normalize_angle(
                    refreshed_stop.approach_heading_rad
                    - old_stop.approach_heading_rad
                )) <= math.radians(3.0)
            )
        self.path = new_path
        self.path_frame = new_frame
        self.goal_yaw = new_goal_yaw
        if not same_goal or path_changed:
            self.reset_arrival_gates()
            if not same_goal:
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

    def handle_terminal_navigation(
        self, *, now, yaw_requested, final_yaw_err, active_arrival_gate
    ):
        """Return True after terminal control owns this timer iteration."""
        if not (
            self.terminal_control_enabled
            and self.keyboard_equivalent_motion
            and self.motion_mode == 'forward_path'
        ):
            return False
        prediction = self.terminal_stop_prediction(now)
        position_enter = float(active_arrival_gate.trigger_tolerance_m)
        position_exit = float(active_arrival_gate.final_tolerance_m)
        hard_failure = max(
            position_exit,
            position_exit + self.terminal_hard_failure_margin,
        )
        decision = self.terminal_controller.update(
            path=self.path,
            robot_x=self.x,
            robot_y=self.y,
            robot_yaw=self.yaw,
            goal_yaw=self.goal_yaw,
            require_yaw=yaw_requested,
            prediction=prediction,
            now_s=now,
            position_enter_radius_m=position_enter,
            position_exit_radius_m=position_exit,
            hard_failure_radius_m=hard_failure,
            stationary_yaw_tolerance_rad=active_arrival_gate.yaw_trigger_tolerance_rad,
            stationary_settle_time_s=(active_arrival_gate.dwell_time_s
                                     + (active_arrival_gate.yaw_dwell_time_s if yaw_requested else 0.0)),
        )
        self.publish_terminal_diagnostics(
            decision, prediction, final_yaw_err, now)
        if decision.action == 'track':
            return False

        state = self.terminal_controller.state.value
        self.set_navigation_state(state)
        if decision.action in {'hold', 'failed'}:
            self.publish_velocity(0.0, 0.0, 0.0)
            if (
                decision.action == 'failed'
                and now - self.last_terminal_failure_warning >= 1.0
            ):
                self.get_logger().error(
                    'Terminal navigation unreachable; holding stand: '
                    f'{decision.failure_reason}')
                self.last_terminal_failure_warning = now
            return True

        if decision.action == 'succeeded':
            self.publish_velocity(0.0, 0.0, 0.0)
            if not self.goal_completion_announced:
                self.pub_goal_reached.publish(Bool(data=True))
                self.goal_completion_announced = True
                self.get_logger().info(
                    'Goal reached after predictive Token stop: '
                    f'distance={decision.goal_distance_m:.3f} m, '
                    f'attempts={self.terminal_controller.attempt_count}')
            return True

        if decision.action == 'align':
            self.reset_final_yaw_execution()
            turn = self.terminal_heading_turn_gate.update(
                decision.heading_error_rad, now)
            if turn.mode == 'failed':
                failed = self.terminal_controller._fail(
                    'terminal_heading_reversal_limit', now)
                self.publish_terminal_diagnostics(
                    failed, prediction, final_yaw_err, now)
                self.publish_velocity(0.0, 0.0, 0.0)
                return True
            if turn.mode == 'turn':
                self.terminal_controller.note_alignment_active()
                wz = turn.direction * max(
                    self.minimum_turn_command,
                    min(
                        self.wz_lim,
                        self.yaw_kp * abs(decision.heading_error_rad),
                    ),
                )
                _, _, wz, stopped = self.apply_local_avoidance(
                    0.0,
                    0.0,
                    wz,
                    forward_only=True,
                    stop_on_emergency=True,
                    emergency_distance=self.turn_emergency_distance,
                )
                if stopped:
                    self.set_navigation_state('HOLD_TERMINAL_TURN_OBSTACLE')
                self.publish_velocity(
                    0.0, 0.0, wz, turn_error=decision.heading_error_rad)
                return True
            if turn.mode == 'settle':
                self.terminal_controller.note_alignment_active()
            else:
                self.terminal_controller.note_alignment_ready(now)
            self.publish_velocity(
                0.0, 0.0, 0.0, turn_error=decision.heading_error_rad)
            return True

        if decision.action == 'forward_slow':
            self.reset_final_yaw_execution()
            vx, _, _, stopped = self.apply_local_avoidance(
                self.caution_forward_speed,
                0.0,
                0.0,
                forward_only=True,
                stop_on_emergency=True,
            )
            if stopped:
                self.set_navigation_state('HOLD_TERMINAL_OBSTACLE_CLOSE')
                vx = 0.0
            else:
                # This value is deliberately below the adapter's normal-mode
                # threshold and above its deadband: one continuous slow Token,
                # never high-frequency forward/stand micro-stepping.
                vx = min(vx, self.caution_forward_speed)
            self.publish_velocity(vx, 0.0, 0.0)
            return True

        if decision.action == 'final_yaw':
            self.reset_turn_execution()
            turn = self.terminal_final_yaw_turn_gate.update(
                decision.heading_error_rad, now)
            if turn.mode == 'failed':
                failed = self.terminal_controller._fail(
                    'final_yaw_reversal_limit', now)
                self.publish_terminal_diagnostics(
                    failed, prediction, decision.heading_error_rad, now)
                self.publish_velocity(0.0, 0.0, 0.0)
                return True
            if turn.mode == 'turn':
                wz = turn.direction * max(
                    self.minimum_turn_command,
                    min(
                        self.wz_lim,
                        self.yaw_kp * abs(decision.heading_error_rad),
                    ),
                )
                _, _, wz, stopped = self.apply_local_avoidance(
                    0.0,
                    0.0,
                    wz,
                    forward_only=True,
                    stop_on_emergency=True,
                    emergency_distance=self.turn_emergency_distance,
                )
                if stopped:
                    self.set_navigation_state('HOLD_FINAL_YAW_OBSTACLE')
                self.publish_velocity(
                    0.0, 0.0, wz, turn_error=decision.heading_error_rad)
                return True
            # The turn gate deliberately emits one 'forward' after settling,
            # even on overshoot, so its next update can request a bounded
            # reverse. This transition is not evidence of correct final yaw.
            if (turn.mode == 'forward'
                    and abs(decision.heading_error_rad)
                    <= self.terminal_controller.final_yaw_stop_threshold_rad):
                self.terminal_controller.note_final_yaw_ready(now)
            self.publish_velocity(
                0.0, 0.0, 0.0, turn_error=decision.heading_error_rad)
            return True

        self.terminal_controller._fail('unsupported_terminal_action', now)
        self.publish_velocity(0.0, 0.0, 0.0)
        return True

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
                (
                    self.precision_arrival_gate
                    if self.arrival_profile == 'precision_table2'
                    else self.arrival_gate
                )
                if yaw_requested else self.position_only_arrival_gate
            )
            if self.handle_terminal_navigation(
                now=now,
                yaw_requested=yaw_requested,
                final_yaw_err=final_yaw_err,
                active_arrival_gate=active_arrival_gate,
            ):
                return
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
                self.reset_final_yaw_execution()
                self.publish_velocity(0.0, 0.0, 0.0)
                return
            if arrival_action == ArrivalAction.ALIGN_YAW:
                self.reset_turn_execution()
                final_turn = self.final_yaw_turn_gate.update(
                    final_yaw_err, now
                )
                if final_turn.mode != 'turn':
                    self.set_navigation_state('FINAL_YAW_SETTLE')
                    self.publish_velocity(
                        0.0, 0.0, 0.0, turn_error=final_yaw_err)
                    return
                self.set_navigation_state('ALIGN_FINAL_YAW')
                final_wz = final_turn.direction * max(
                    self.minimum_turn_command,
                    min(self.wz_lim, self.yaw_kp * abs(final_yaw_err)),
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
                self.reset_final_yaw_execution()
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

            self.reset_final_yaw_execution()
            desired_yaw = math.atan2(
                heading_y - self.y, heading_x - self.x)
            yaw_err = desired_yaw - self.yaw
            while yaw_err > math.pi:
                yaw_err -= 2 * math.pi
            while yaw_err < -math.pi:
                yaw_err += 2 * math.pi

            if (
                self.keyboard_equivalent_motion
                and self.motion_mode == 'lateral_path_aligned'
            ):
                if self.goal_yaw is None:
                    self.set_navigation_state('HOLD_LATERAL_GOAL_YAW_MISSING')
                    self.publish_velocity(0.0, 0.0, 0.0)
                    return
                path_yaw = desired_yaw
                lateral_yaw_candidates = (
                    normalize_angle(path_yaw + math.pi / 2.0),
                    normalize_angle(path_yaw - math.pi / 2.0),
                )
                desired_body_yaw = min(
                    lateral_yaw_candidates,
                    key=lambda value: abs(normalize_angle(
                        value - self.goal_yaw)),
                )
                lateral_yaw_error = normalize_angle(
                    desired_body_yaw - self.yaw)
                if abs(lateral_yaw_error) > self.lateral_alignment_tolerance:
                    turn_decision = self.turn_execution_gate.update(
                        lateral_yaw_error, now)
                    if turn_decision.mode == 'turn':
                        self.set_navigation_state('LATERAL_ALIGN_YAW')
                        lateral_wz = turn_decision.direction * max(
                            self.minimum_turn_command,
                            min(
                                self.wz_lim,
                                self.yaw_kp * abs(lateral_yaw_error),
                            ),
                        )
                        self.publish_velocity(
                            0.0,
                            0.0,
                            lateral_wz,
                            turn_error=lateral_yaw_error,
                        )
                    else:
                        self.set_navigation_state('LATERAL_YAW_SETTLE')
                        self.publish_velocity(
                            0.0, 0.0, 0.0, turn_error=lateral_yaw_error)
                    return
                self.reset_turn_execution()
                left_axis_x = -math.sin(self.yaw)
                left_axis_y = math.cos(self.yaw)
                lateral_projection = (
                    (heading_x - self.x) * left_axis_x
                    + (heading_y - self.y) * left_axis_y
                )
                lateral_direction = 1.0 if lateral_projection >= 0.0 else -1.0
                side_angle = (
                    math.pi / 2.0
                    if lateral_direction > 0.0 else -math.pi / 2.0
                )
                side_distance = supported_direction_distance(
                    self.scan_points,
                    center_angle_rad=side_angle,
                    half_angle_rad=self.lateral_obstacle_half_angle,
                    minimum_points=self.front_obstacle_min_points,
                    distance_band=self.front_obstacle_distance_band,
                )
                if side_distance < self.lateral_emergency_distance:
                    self.set_navigation_state('HOLD_LATERAL_OBSTACLE_CLOSE')
                    self.publish_velocity(0.0, 0.0, 0.0)
                    return
                lateral_speed = lateral_direction * min(
                    self.lateral_speed,
                    max(0.08, self.pos_kp * dist_wp),
                )
                self.set_navigation_state(
                    'LATERAL_LEFT'
                    if lateral_direction > 0.0 else 'LATERAL_RIGHT'
                )
                self.publish_velocity(0.0, lateral_speed, 0.0)
                return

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
