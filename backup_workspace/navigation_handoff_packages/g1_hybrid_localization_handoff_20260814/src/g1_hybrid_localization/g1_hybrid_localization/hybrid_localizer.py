#!/usr/bin/env python3
"""Fuse FAST-LIO local odometry with localization against a static 2-D map."""

import json
import math
import time
import threading
from typing import Optional, Tuple
import zlib
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import (
    PoseWithCovarianceStamped,
    TransformStamped,
)
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from std_msgs.msg import Float32, String
from tf2_ros import TransformBroadcaster

from .scan_matcher import (
    CorrelativeScanMatcher,
    DistanceFieldMap,
    SearchWindow,
    compose,
    interpolate,
    interpolate_stamped_pose,
    inverse,
    wrap_angle,
)


def _yaw(orientation) -> float:
    return math.atan2(
        2.0 * (orientation.w * orientation.z +
               orientation.x * orientation.y),
        1.0 - 2.0 * (orientation.y * orientation.y +
                     orientation.z * orientation.z),
    )


def _pose(message) -> Tuple[float, float, float]:
    return (
        float(message.position.x),
        float(message.position.y),
        _yaw(message.orientation),
    )


class Hybrid2DLocalizer(Node):
    """Estimate map->odom while FAST-LIO remains the local authority."""

    def __init__(self):
        super().__init__('g1_hybrid_2d_localizer')
        self._odom_lock = threading.RLock()
        self._fast_callbacks = MutuallyExclusiveCallbackGroup()
        self._declare_parameters()
        if bool(self._p("require_source_freshness")):
            import g1_source_timing  # managed launcher supplies the reviewed helper
        self.map_frame = str(self._p('map_frame'))
        self.odom_frame = str(self._p('odom_frame'))
        self.base_frame = str(self._p('base_frame'))
        self.maximum_scan_points = int(self._p('maximum_scan_points'))
        self.minimum_scan_points = int(self._p('minimum_scan_points'))
        self.minimum_match_score = float(self._p('minimum_match_score'))
        self.tracking_minimum_match_score = float(
            self._p('tracking_minimum_match_score'))
        self.minimum_inlier_ratio = float(self._p('minimum_inlier_ratio'))
        self.minimum_coverage = float(self._p('minimum_coverage'))
        self.minimum_initial_objective_margin = float(
            self._p('minimum_initial_objective_margin'))
        self.initial_confirmation_matches = int(
            self._p('initial_confirmation_matches'))
        self.initial_max_translation_spread = float(
            self._p('initial_max_translation_spread'))
        self.initial_max_yaw_spread = math.radians(float(
            self._p('initial_max_yaw_spread_deg')))
        self.initial_max_translation_from_prior = float(
            self._p('initial_max_translation_from_prior'))
        self.initial_max_yaw_from_prior = math.radians(float(
            self._p('initial_max_yaw_from_prior_deg')))
        self.use_initial_pose_covariance = bool(
            self._p('use_initial_pose_covariance'))
        self.initial_covariance_window_sigma = float(
            self._p('initial_covariance_window_sigma'))
        self.initial_covariance_max_linear_window = float(
            self._p('initial_covariance_max_linear_window'))
        self.initial_covariance_max_angular_window = math.radians(float(
            self._p('initial_covariance_max_angular_window_deg')))
        self.rough_translation_prior_weight = float(
            self._p('rough_translation_prior_weight'))
        self.rough_yaw_prior_weight = float(
            self._p('rough_yaw_prior_weight'))
        self.initial_min_odom_translation_span = float(
            self._p('initial_min_odom_translation_span'))
        self.initial_min_odom_yaw_span = math.radians(float(
            self._p('initial_min_odom_yaw_span_deg')))
        self.initial_candidate_history_size = int(
            self._p('initial_candidate_history_size'))
        self.initial_consensus_window = int(
            self._p('initial_consensus_window'))
        self.initial_min_consensus_ratio = float(
            self._p('initial_min_consensus_ratio'))
        self.semantic_support_gate_enabled = bool(
            self._p('semantic_support_gate_enabled'))
        self.support_object_x = float(self._p('support_object_x'))
        self.support_object_y = float(self._p('support_object_y'))
        self.support_min_distance = float(self._p('support_min_distance'))
        self.support_max_distance = float(self._p('support_max_distance'))
        self.support_max_heading_error = math.radians(float(
            self._p('support_max_heading_error_deg')))
        self.correction_alpha = float(self._p('correction_alpha'))
        self.correction_history_size = int(
            self._p('correction_history_size'))
        self.maximum_correction_translation = float(
            self._p('maximum_correction_translation'))
        self.maximum_correction_yaw = math.radians(float(
            self._p('maximum_correction_yaw_deg')))
        self.match_period = 1.0 / float(self._p('match_rate'))
        self.confidence_timeout = float(self._p('confidence_timeout'))
        self.assume_identity_initial_pose = bool(
            self._p('assume_identity_initial_pose'))
        self.reset_on_map_change = bool(self._p('reset_on_map_change'))
        self.coarse_tracking = SearchWindow(
            float(self._p('tracking_linear_window')),
            math.radians(float(self._p('tracking_angular_window_deg'))),
            float(self._p('coarse_linear_step')),
            math.radians(float(self._p('coarse_angular_step_deg'))),
        )
        self.coarse_initial = SearchWindow(
            float(self._p('initial_linear_window')),
            math.radians(float(self._p('initial_angular_window_deg'))),
            float(self._p('initial_coarse_linear_step')),
            math.radians(float(self._p('initial_coarse_angular_step_deg'))),
        )
        self.fine = SearchWindow(
            float(self._p('fine_linear_window')),
            math.radians(float(self._p('fine_angular_window_deg'))),
            float(self._p('fine_linear_step')),
            math.radians(float(self._p('fine_angular_step_deg'))),
        )
        self.hit_sigma = float(self._p('hit_sigma'))
        self.inlier_distance = float(self._p('inlier_distance'))
        self.free_space_weight = float(self._p('free_space_weight'))
        self.initial_translation_prior_weight = float(
            self._p('initial_translation_prior_weight'))
        self.initial_yaw_prior_weight = float(
            self._p('initial_yaw_prior_weight'))
        self.tracking_translation_prior_weight = float(
            self._p('tracking_translation_prior_weight'))
        self.tracking_yaw_prior_weight = float(
            self._p('tracking_yaw_prior_weight'))
        self.active_coarse_initial = self.coarse_initial
        self.active_initial_translation_prior_weight = (
            self.initial_translation_prior_weight)
        self.active_initial_yaw_prior_weight = self.initial_yaw_prior_weight
        self.active_max_translation_from_prior = (
            self.initial_max_translation_from_prior)
        self.active_max_yaw_from_prior = self.initial_max_yaw_from_prior
        self.initial_position_sigma = None
        self.initial_yaw_sigma = None
        self.occupancy_threshold = int(self._p('occupancy_threshold'))
        self.odom_yaw_offset = math.radians(float(
            self._p('odom_yaw_offset_deg')))
        self.use_pointcloud = bool(self._p('use_pointcloud'))
        self.cloud_coordinates = str(self._p('cloud_coordinates'))
        self.cloud_min_height = float(self._p('cloud_min_height'))
        self.cloud_max_height = float(self._p('cloud_max_height'))
        self.cloud_height_x_coefficient = float(
            self._p('cloud_height_x_coefficient'))
        self.cloud_height_z_coefficient = float(
            self._p('cloud_height_z_coefficient'))
        self.cloud_height_offset = float(
            self._p('cloud_height_offset'))
        self.cloud_planar_x_x_coefficient = float(
            self._p('cloud_planar_x_x_coefficient'))
        self.cloud_planar_x_z_coefficient = float(
            self._p('cloud_planar_x_z_coefficient'))
        self.cloud_planar_x_offset = float(
            self._p('cloud_planar_x_offset'))
        self.cloud_yaw_offset = math.radians(float(
            self._p('cloud_yaw_offset_deg')))
        self.cloud_accumulation_frames = int(
            self._p('cloud_accumulation_frames'))
        self.stationary_cloud_accumulation_frames = int(
            self._p('stationary_cloud_accumulation_frames'))
        self.stationary_max_translation = float(
            self._p('stationary_max_translation'))
        self.stationary_max_yaw = math.radians(float(
            self._p('stationary_max_yaw_deg')))
        self.stationary_min_bin_observations = int(
            self._p('stationary_min_bin_observations'))
        self.stationary_range_quantile = float(
            self._p('stationary_range_quantile'))
        self.maximum_cloud_odom_skew = float(
            self._p('maximum_cloud_odom_skew'))
        self.sensor_input_timeout = float(self._p('sensor_input_timeout'))
        self.publish_tf = bool(self._p('publish_tf'))
        self.publish_matching_cloud_in_map = bool(
            self._p('publish_matching_cloud_in_map'))
        self._validate_parameters()

        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        sensor_qos = QoSProfile(depth=1)
        sensor_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        reliable = QoSProfile(depth=10)
        reliable.reliability = ReliabilityPolicy.RELIABLE

        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            str(self._p('output_pose_topic')), reliable)
        self.confidence_pub = self.create_publisher(
            Float32, str(self._p('output_confidence_topic')), reliable)
        self.status_pub = self.create_publisher(
            String, str(self._p('status_topic')), transient)
        self.matching_cloud_pub = self.create_publisher(
            PointCloud2, str(self._p('matching_cloud_topic')), sensor_qos)
        self.candidate_cloud_pub = self.create_publisher(
            PointCloud2, str(self._p('candidate_cloud_topic')), sensor_qos)
        self.prior_cloud_pub = self.create_publisher(
            PointCloud2, str(self._p('prior_cloud_topic')), sensor_qos)
        self.create_subscription(
            OccupancyGrid, str(self._p('map_topic')), self._on_map, transient)
        self.create_subscription(
            Odometry, str(self._p('odom_topic')), self._on_odom, sensor_qos,
            callback_group=self._fast_callbacks)
        if self.use_pointcloud:
            self.create_subscription(
                PointCloud2, str(self._p('cloud_topic')),
                self._on_cloud, sensor_qos)
        else:
            self.create_subscription(
                LaserScan, str(self._p('scan_topic')),
                self._on_scan, sensor_qos)
        self.create_subscription(
            PoseWithCovarianceStamped, str(self._p('initial_pose_topic')),
            self._on_initial_pose, reliable)
        self.source_status = {}
        self.source_status_received = 0.0
        self.source_status_stamp = 0.0
        self.last_odom_stamp = None
        self.create_subscription(String, '/g1pilot/perception_source_status',
                                 self._on_source_status, sensor_qos,
                                 callback_group=self._fast_callbacks)
        self.tf = TransformBroadcaster(self)

        self.matcher: Optional[CorrelativeScanMatcher] = None
        self.local_odom: Optional[Tuple[float, float, float]] = None
        self.map_to_odom: Optional[Tuple[float, float, float]] = None
        self.requested_initial_pose: Optional[
            Tuple[float, float, float]] = None
        self.last_match_time = 0.0
        self.last_odom_input_time = 0.0
        self.last_cloud_input_time = 0.0
        self.last_valid_match_time = 0.0
        self.last_confidence = 0.0
        self.last_score = 0.0
        self.last_inlier_ratio = 0.0
        self.last_coverage = 0.0
        self.last_free_space_violation = 0.0
        self.last_objective_margin = 0.0
        self.last_cloud_odom_skew = None
        self.last_stationary_cloud_count = 0
        self.last_cloud_mode = 'single_frame'
        self.last_prior_translation_error = None
        self.last_prior_yaw_error = None
        self.last_support_distance = None
        self.last_support_heading_error = None
        self.last_initial_odom_translation_span = 0.0
        self.last_initial_odom_yaw_span = 0.0
        self.last_initial_candidate_translation_spread = None
        self.last_initial_candidate_yaw_spread = None
        self.last_initial_consensus_count = 0
        self.last_initial_consensus_ratio = 0.0
        self.last_candidate_pose = None
        self.last_consensus_global_pose = None
        self.last_reason = 'waiting for static map'
        self.map_generation = 0
        self.map_signature = None
        self.correction_history = deque(
            maxlen=self.correction_history_size)
        self.cloud_history = deque(
            maxlen=self.cloud_accumulation_frames)
        self.stationary_cloud_history = deque(
            maxlen=self.stationary_cloud_accumulation_frames)
        # Corrected cloud and odometry are timestamped by the same workstation
        # bridge. Keep enough poses to interpolate each cloud at acquisition
        # time instead of using whichever odometry callback arrived last.
        self.odom_history = deque(maxlen=200)
        self.initial_correction_candidates = deque(
            maxlen=self.initial_candidate_history_size)
        self.initial_odom_reference = None
        self.last_match_duration_sec = 0.0
        self.create_timer(0.1, self._on_timer, callback_group=self._fast_callbacks)
        self.get_logger().info(
            'Hybrid localization started: FAST-LIO odom + static 2-D '
            'scan matching.')

    def _declare_parameters(self):
        defaults = {
            'map_frame': 'map',
            'odom_frame': 'odom',
            'base_frame': 'base_footprint',
            'map_topic': '/g1pilot/operator_navigation_map',
            'odom_topic': '/g1pilot/local/pose_fixed',
            'scan_topic': '/scan',
            'cloud_topic': '/cloud_registered_body_nav',
            'matching_cloud_topic': '/localization/matching_cloud',
            'candidate_cloud_topic': '/localization/candidate0_cloud',
            'prior_cloud_topic': '/localization/prior_cloud',
            'initial_pose_topic': '/initialpose',
            'output_pose_topic': '/localization/global_pose',
            'output_confidence_topic': '/localization/confidence',
            'status_topic': '/localization/hybrid_2d_status',
            'occupancy_threshold': 50,
            # Convert the odometry child-frame +X convention to the physical
            # robot forward direction. World-cloud inversion uses the same
            # corrected pose, so geometry and heading stay coupled.
            'odom_yaw_offset_deg': 0.0,
            'maximum_scan_points': 240,
            'minimum_scan_points': 35,
            'scan_range_min': 0.35,
            'scan_range_max': 8.0,
            'use_pointcloud': False,
            # body: apply configured fixed cloud transform; odom_world:
            # incoming points are already floor-aligned in the same local
            # FAST-LIO world frame as odometry and are inverted at the stamp.
            'cloud_coordinates': 'body',
            'cloud_min_height': 0.10,
            'cloud_max_height': 0.80,
            # Convert the incoming cloud's native vertical convention to the
            # floor-aligned height used when the fixed 2-D map was built:
            #   h = x_coefficient * x + z_coefficient * z + offset.
            # Identity is the generic default; the G1 MID-360 profile binds
            # the surveyed torso<-lidar pitch and mounting height.
            'cloud_height_x_coefficient': 0.0,
            'cloud_height_z_coefficient': 1.0,
            'cloud_height_offset': 0.0,
            # Optional pitch/translation correction for planar coordinates.
            # y remains unchanged because the deployed MID-360 transform has
            # no roll and its 180-degree yaw is already paired with odometry.
            'cloud_planar_x_x_coefficient': 1.0,
            'cloud_planar_x_z_coefficient': 0.0,
            'cloud_planar_x_offset': 0.0,
            'cloud_yaw_offset_deg': 0.0,
            'cloud_accumulation_frames': 10,
            # During initialization, stationary scans can be accumulated
            # directly in the body frame without relying on an unverified
            # odometry/body yaw convention. Any detected motion clears this
            # history and falls back to the current frame.
            'stationary_cloud_accumulation_frames': 1,
            'stationary_max_translation': 0.015,
            'stationary_max_yaw_deg': 1.0,
            'stationary_min_bin_observations': 1,
            'stationary_range_quantile': 0.20,
            'maximum_cloud_odom_skew': 0.15,
            'require_source_freshness': False,
            'sensor_input_timeout': 1.0,
            # Passive visualization can publish an already transformed cloud
            # without introducing a second parent for base_footprint.
            'publish_tf': True,
            'publish_matching_cloud_in_map': False,
            'match_rate': 3.0,
            'confidence_timeout': 0.75,
            'minimum_match_score': 0.42,
            'tracking_minimum_match_score': 0.30,
            'minimum_inlier_ratio': 0.45,
            'minimum_coverage': 0.65,
            'minimum_initial_objective_margin': 0.025,
            'initial_confirmation_matches': 3,
            'initial_max_translation_spread': 0.20,
            'initial_max_yaw_spread_deg': 4.0,
            # Zero keeps the generic operator-seed behavior. A task-aware
            # caller may hard-bound refinement around an audited semantic
            # viewpoint so repeated corridors cannot pull the solution to the
            # edge of the broad search window.
            'initial_max_translation_from_prior': 0.0,
            'initial_max_yaw_from_prior_deg': 0.0,
            # A clicked /initialpose is normally a distribution, not a
            # surveyed truth. Use its covariance to widen the search and
            # reduce regularization; only low-covariance measurements retain
            # the configured strong prior.
            'use_initial_pose_covariance': True,
            'initial_covariance_window_sigma': 2.5,
            'initial_covariance_max_linear_window': 4.0,
            'initial_covariance_max_angular_window_deg': 120.0,
            'rough_translation_prior_weight': 0.01,
            'rough_yaw_prior_weight': 0.02,
            # Zero disables motion excitation. Fixed-map deployment should
            # require either a small translation or yaw baseline before the
            # first map->odom commit; repeated static Livox scans are not
            # independent localization evidence.
            'initial_min_odom_translation_span': 0.0,
            'initial_min_odom_yaw_span_deg': 0.0,
            'initial_candidate_history_size': 60,
            'initial_consensus_window': 30,
            'initial_min_consensus_ratio': 0.70,
            # Optional task-level relation: the base must remain near and face
            # the named support object. This filters geometrically plausible
            # but semantically impossible repeated-wall hypotheses.
            'semantic_support_gate_enabled': False,
            'support_object_x': 0.0,
            'support_object_y': 0.0,
            'support_min_distance': 0.0,
            'support_max_distance': 0.0,
            'support_max_heading_error_deg': 180.0,
            'hit_sigma': 0.15,
            'inlier_distance': 0.25,
            'free_space_weight': 0.50,
            'initial_translation_prior_weight': 0.03,
            'initial_yaw_prior_weight': 0.04,
            'tracking_translation_prior_weight': 0.25,
            'tracking_yaw_prior_weight': 0.50,
            'tracking_linear_window': 0.35,
            'tracking_angular_window_deg': 8.0,
            'initial_linear_window': 3.0,
            'initial_angular_window_deg': 60.0,
            'initial_coarse_linear_step': 0.20,
            'initial_coarse_angular_step_deg': 4.0,
            'coarse_linear_step': 0.10,
            'coarse_angular_step_deg': 2.0,
            'fine_linear_window': 0.10,
            'fine_angular_window_deg': 2.0,
            'fine_linear_step': 0.025,
            'fine_angular_step_deg': 0.5,
            'correction_alpha': 0.02,
            'correction_history_size': 9,
            'maximum_correction_translation': 0.20,
            'maximum_correction_yaw_deg': 3.0,
            'assume_identity_initial_pose': False,
            # Fixed maps must reset on any edit. Live-map shadow tests may
            # override this because their crop and cells update continuously.
            'reset_on_map_change': True,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _p(self, name):
        return self.get_parameter(name).value

    def _validate_parameters(self):
        if self.maximum_scan_points < self.minimum_scan_points:
            raise ValueError(
                'maximum_scan_points must cover minimum_scan_points')
        if not 0.0 < self.correction_alpha <= 1.0:
            raise ValueError('correction_alpha must be in (0, 1]')
        if self.correction_history_size <= 0:
            raise ValueError('correction_history_size must be positive')
        if self.cloud_accumulation_frames <= 0:
            raise ValueError('cloud_accumulation_frames must be positive')
        if (
            self.stationary_cloud_accumulation_frames <= 0
            or self.stationary_max_translation <= 0.0
            or self.stationary_max_yaw <= 0.0
            or self.stationary_min_bin_observations <= 0
            or not 0.0 <= self.stationary_range_quantile <= 0.5
        ):
            raise ValueError('stationary cloud accumulation limits are invalid')
        if (
            self.maximum_cloud_odom_skew <= 0.0
            or self.sensor_input_timeout <= 0.0
        ):
            raise ValueError('sensor timing limits must be positive')
        if (
            not all(math.isfinite(value) for value in (
                self.cloud_min_height,
                self.cloud_max_height,
                self.cloud_height_x_coefficient,
                self.cloud_height_z_coefficient,
                self.cloud_height_offset,
                self.cloud_planar_x_x_coefficient,
                self.cloud_planar_x_z_coefficient,
                self.cloud_planar_x_offset,
            ))
            or self.cloud_min_height >= self.cloud_max_height
            or abs(self.cloud_height_z_coefficient) <= 1.0e-9
        ):
            raise ValueError('cloud height transform/slice is invalid')
        if self.cloud_coordinates not in {'body', 'odom_world'}:
            raise ValueError('cloud_coordinates must be body or odom_world')
        if self.initial_confirmation_matches < 2:
            raise ValueError('initial_confirmation_matches must be at least 2')
        if (self.minimum_initial_objective_margin < 0.0 or
                self.initial_max_translation_spread <= 0.0 or
                self.initial_max_yaw_spread <= 0.0):
            raise ValueError('initialization quality limits are invalid')
        if (
            self.initial_max_translation_from_prior < 0.0
            or self.initial_max_yaw_from_prior < 0.0
            or self.initial_min_odom_translation_span < 0.0
            or self.initial_min_odom_yaw_span < 0.0
            or self.initial_candidate_history_size
            < self.initial_confirmation_matches
            or self.initial_consensus_window < self.initial_confirmation_matches
            or not 0.5 <= self.initial_min_consensus_ratio <= 1.0
            or self.initial_covariance_window_sigma <= 0.0
            or self.initial_covariance_max_linear_window <= 0.0
            or self.initial_covariance_max_angular_window <= 0.0
            or self.rough_translation_prior_weight < 0.0
            or self.rough_yaw_prior_weight < 0.0
        ):
            raise ValueError('initial prior/motion limits are invalid')
        if self.semantic_support_gate_enabled and (
            self.support_min_distance < 0.0
            or self.support_max_distance <= self.support_min_distance
            or not 0.0 < self.support_max_heading_error <= math.pi
        ):
            raise ValueError('semantic support-object limits are invalid')
        if (self.maximum_correction_translation <= 0.0 or
                self.maximum_correction_yaw <= 0.0):
            raise ValueError('correction limits must be positive')
        if self.match_period <= 0.0 or self.confidence_timeout <= 0.0:
            raise ValueError('rates and timeouts must be positive')
        prior_weights = (
            self.initial_translation_prior_weight,
            self.initial_yaw_prior_weight,
            self.tracking_translation_prior_weight,
            self.tracking_yaw_prior_weight,
        )
        if any(value < 0.0 for value in prior_weights):
            raise ValueError('matcher prior weights must be non-negative')
        for value in (
                self.minimum_match_score,
                self.tracking_minimum_match_score,
                self.minimum_inlier_ratio,
                self.minimum_coverage):
            if not 0.0 <= value <= 1.0:
                raise ValueError('quality thresholds must be in [0, 1]')
        if self.tracking_minimum_match_score > self.minimum_match_score:
            raise ValueError(
                'tracking_minimum_match_score must not exceed '
                'minimum_match_score')

    def _on_map(self, message: OccupancyGrid):
        if (message.header.frame_id or '') != self.map_frame:
            self.last_reason = (
                f'map frame {message.header.frame_id!r} rejected')
            return
        orientation = message.info.origin.orientation
        cell_bytes = np.asarray(message.data, dtype=np.int8).tobytes()
        signature = (
            int(message.info.width), int(message.info.height),
            round(float(message.info.resolution), 9),
            round(float(message.info.origin.position.x), 6),
            round(float(message.info.origin.position.y), 6),
            zlib.crc32(cell_bytes),
        )
        if signature == self.map_signature:
            return
        try:
            field = DistanceFieldMap(
                message.data, message.info.width, message.info.height,
                message.info.resolution,
                (message.info.origin.position.x,
                 message.info.origin.position.y, _yaw(orientation)),
                occupancy_threshold=self.occupancy_threshold,
            )
        except (ValueError, cv2.error) as error:
            self.last_reason = f'map rejected: {error}'
            self.get_logger().error(self.last_reason)
            return
        self.matcher = CorrelativeScanMatcher(
            field, hit_sigma=self.hit_sigma,
            inlier_distance=self.inlier_distance,
            minimum_coverage=self.minimum_coverage,
            free_space_weight=self.free_space_weight)
        self.map_generation += 1
        map_changed = self.map_signature is not None
        self.map_signature = signature
        if map_changed and self.reset_on_map_change:
            self.map_to_odom = None
            self.requested_initial_pose = None
            self.correction_history.clear()
            self.cloud_history.clear()
            self.stationary_cloud_history.clear()
            self.initial_correction_candidates.clear()
            self.initial_odom_reference = None
            self.last_consensus_global_pose = None
            self.last_initial_consensus_count = 0
            self.last_initial_consensus_ratio = 0.0
            self.last_initial_candidate_translation_spread = None
            self.last_initial_candidate_yaw_spread = None
            self.last_initial_odom_translation_span = 0.0
            self.last_initial_odom_yaw_span = 0.0
            self.last_candidate_pose = None
            self.last_score = 0.0
            self.last_inlier_ratio = 0.0
            self.last_coverage = 0.0
            self.last_free_space_violation = 0.0
            self.last_objective_margin = 0.0
            self.last_prior_translation_error = None
            self.last_prior_yaw_error = None
            self.last_support_distance = None
            self.last_support_heading_error = None
            self.last_confidence = 0.0
            self.last_valid_match_time = 0.0
        self.last_reason = 'map ready; waiting for odometry and initial pose'
        self.get_logger().info(
            f'Built 2-D distance field {field.width}x{field.height}, '
            f'generation={self.map_generation}.')

    def _on_source_status(self, message):
        try:
            payload = json.loads(message.data)
            stamp = float(payload["validated_monotonic"])
            if not math.isfinite(stamp) or stamp <= self.source_status_stamp:
                return
        except (ValueError, TypeError, KeyError):
            return
        self.source_status = payload
        self.source_status_stamp = stamp
        self.source_status_received = time.monotonic()

    def _source_fresh(self):
        if not bool(self._p('require_source_freshness')):
            return True
        from g1_source_timing import status_is_fresh
        return status_is_fresh(self.source_status, time.monotonic())

    def _source_sample_fresh(self, stamp):
        if not bool(self._p('require_source_freshness')):
            return True
        from g1_source_timing import sample_is_fresh
        return sample_is_fresh(self.source_status, self._stamp_seconds(stamp), time.monotonic())

    def _on_odom(self, message: Odometry):
        with self._odom_lock:
            if not self._source_sample_fresh(message.header.stamp):
                return
            if (self.last_odom_stamp is not None and
                    self._stamp_seconds(message.header.stamp) <= self._stamp_seconds(self.last_odom_stamp)):
                return
            self.last_odom_stamp = message.header.stamp
            self.last_odom_input_time = time.monotonic()
            raw_pose = _pose(message.pose.pose)
            self.local_odom = (
                raw_pose[0], raw_pose[1],
                wrap_angle(raw_pose[2] + self.odom_yaw_offset),
            )
            if (
                self.map_to_odom is None
                and self.requested_initial_pose is not None
                and self.initial_odom_reference is not None
            ):
                self.last_initial_odom_translation_span = max(
                    self.last_initial_odom_translation_span,
                    math.hypot(
                        self.local_odom[0] - self.initial_odom_reference[0],
                        self.local_odom[1] - self.initial_odom_reference[1],
                    ),
                )
                self.last_initial_odom_yaw_span = max(
                    self.last_initial_odom_yaw_span,
                    abs(wrap_angle(
                        self.local_odom[2] - self.initial_odom_reference[2]
                    )),
                )
            self.odom_history.append((
                self._stamp_seconds(message.header.stamp), self.local_odom))
            if (self.map_to_odom is None and self.assume_identity_initial_pose and
                    self.requested_initial_pose is None):
                self.requested_initial_pose = self.local_odom
            self._publish_pose_if_valid(message.header.stamp)

    @staticmethod
    def _stamp_seconds(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9

    def _pose_at_stamp(self, stamp):
        """Interpolate odometry at a cloud stamp and report timing skew."""
        return interpolate_stamped_pose(
            self.odom_history, self._stamp_seconds(stamp))

    def _on_initial_pose(self, message: PoseWithCovarianceStamped):
        if (message.header.frame_id or '') != self.map_frame:
            self.last_reason = 'initial pose rejected: frame must be map'
            return
        self.requested_initial_pose = _pose(message.pose.pose)
        covariance = list(message.pose.covariance)
        sigma_x = math.sqrt(max(0.0, float(covariance[0])))
        sigma_y = math.sqrt(max(0.0, float(covariance[7])))
        sigma_yaw = math.sqrt(max(0.0, float(covariance[35])))
        self.initial_position_sigma = max(sigma_x, sigma_y)
        self.initial_yaw_sigma = sigma_yaw
        self.active_coarse_initial = self.coarse_initial
        self.active_initial_translation_prior_weight = (
            self.initial_translation_prior_weight)
        self.active_initial_yaw_prior_weight = self.initial_yaw_prior_weight
        self.active_max_translation_from_prior = (
            self.initial_max_translation_from_prior)
        self.active_max_yaw_from_prior = self.initial_max_yaw_from_prior
        if self.use_initial_pose_covariance and (
            self.initial_position_sigma > 0.0 or self.initial_yaw_sigma > 0.0
        ):
            linear_window = min(
                self.initial_covariance_max_linear_window,
                max(
                    self.coarse_initial.linear,
                    self.initial_covariance_window_sigma
                    * self.initial_position_sigma,
                ),
            )
            angular_window = min(
                self.initial_covariance_max_angular_window,
                max(
                    self.coarse_initial.angular,
                    self.initial_covariance_window_sigma
                    * self.initial_yaw_sigma,
                ),
            )
            self.active_coarse_initial = SearchWindow(
                linear_window,
                angular_window,
                self.coarse_initial.linear_step,
                self.coarse_initial.angular_step,
            )
            position_confidence = min(
                1.0, 0.25 / max(self.initial_position_sigma, 1.0e-6))
            yaw_confidence = min(
                1.0, math.radians(10.0) /
                max(self.initial_yaw_sigma, 1.0e-6))
            self.active_initial_translation_prior_weight = (
                self.rough_translation_prior_weight
                + (self.initial_translation_prior_weight
                   - self.rough_translation_prior_weight)
                * position_confidence * position_confidence
            )
            self.active_initial_yaw_prior_weight = (
                self.rough_yaw_prior_weight
                + (self.initial_yaw_prior_weight
                   - self.rough_yaw_prior_weight)
                * yaw_confidence * yaw_confidence
            )
            # Zero explicitly disables a hard prior bound. Covariance widens
            # a configured guard but must not silently create one for generic
            # random-start localization.
            if self.initial_max_translation_from_prior > 0.0:
                self.active_max_translation_from_prior = max(
                    self.initial_max_translation_from_prior,
                    self.initial_covariance_window_sigma
                    * self.initial_position_sigma,
                )
            if self.initial_max_yaw_from_prior > 0.0:
                self.active_max_yaw_from_prior = max(
                    self.initial_max_yaw_from_prior,
                    self.initial_covariance_window_sigma
                    * self.initial_yaw_sigma,
                )
        self.map_to_odom = None
        self.correction_history.clear()
        self.initial_correction_candidates.clear()
        # A new global seed starts an independent localization attempt. Never
        # carry motion-compensated Livox points from the previous hypothesis;
        # a bad odometry/frame convention would otherwise keep smearing new
        # candidates even after the operator reset localization.
        self.cloud_history.clear()
        self.stationary_cloud_history.clear()
        self.last_consensus_global_pose = None
        self.last_initial_consensus_count = 0
        self.last_initial_consensus_ratio = 0.0
        self.initial_odom_reference = self.local_odom
        self.last_initial_odom_translation_span = 0.0
        self.last_initial_odom_yaw_span = 0.0
        self.last_initial_candidate_translation_spread = None
        self.last_initial_candidate_yaw_spread = None
        self.last_initial_consensus_count = 0
        self.last_initial_consensus_ratio = 0.0
        self.last_confidence = 0.0
        self.last_valid_match_time = 0.0
        self.last_reason = 'initial pose accepted; waiting for a matching scan'
        self.get_logger().warn(
            'New initial pose accepted; global localization gate reset: '
            f'x={self.requested_initial_pose[0]:.3f}, '
            f'y={self.requested_initial_pose[1]:.3f}, '
            f'yaw_deg={math.degrees(self.requested_initial_pose[2]):.2f}.')

    def _scan_points(self, message: LaserScan) -> np.ndarray:
        ranges = np.asarray(message.ranges, dtype=np.float64)
        angles = (
            message.angle_min +
            np.arange(ranges.size) * message.angle_increment)
        lower = max(float(message.range_min), float(self._p('scan_range_min')))
        upper = min(float(message.range_max), float(self._p('scan_range_max')))
        valid = np.isfinite(ranges) & (ranges >= lower) & (ranges <= upper)
        ranges = ranges[valid]
        angles = angles[valid]
        if ranges.size > self.maximum_scan_points:
            indices = np.linspace(
                0, ranges.size - 1, self.maximum_scan_points).astype(np.int64)
            ranges, angles = ranges[indices], angles[indices]
        return np.column_stack((
            ranges * np.cos(angles), ranges * np.sin(angles)))

    def _on_scan(self, message: LaserScan):
        self.last_cloud_input_time = time.monotonic()
        self._process_points(
            self._scan_points(message), message.header.stamp)

    def _on_cloud(self, message: PointCloud2):
        if not self._source_sample_fresh(message.header.stamp):
            return
        self.last_cloud_input_time = time.monotonic()
        try:
            xyz = point_cloud2.read_points_numpy(
                message, field_names=['x', 'y', 'z'], skip_nans=True)
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        except Exception as error:
            self.last_reason = f'point cloud conversion failed: {error}'
            return
        if not len(xyz):
            return
        if self.local_odom is None:
            return
        with self._odom_lock:
            reference_odom = self.local_odom
            cloud_odom, skew = self._pose_at_stamp(message.header.stamp)
        self.last_cloud_odom_skew = skew
        if cloud_odom is None or skew > self.maximum_cloud_odom_skew:
            self.last_reason = (
                f'cloud/odometry timestamp skew too large ({skew:.3f}s)')
            self.last_confidence = 0.0
            return
        if self.cloud_coordinates == 'odom_world':
            # /cloud_registered has already passed through the exact live
            # lidar/head calibration used by FAST-LIO. Invert only the planar
            # odometry at the same stamp. This avoids any hard-coded or
            # competing torso-to-lidar transform.
            source_x, source_y, source_yaw = cloud_odom
            cosine = math.cos(source_yaw)
            sine = math.sin(source_yaw)
            delta_x = xyz[:, 0] - source_x
            delta_y = xyz[:, 1] - source_y
            local_x = cosine * delta_x + sine * delta_y
            local_y = -sine * delta_x + cosine * delta_y
            xyz[:, 0] = local_x
            xyz[:, 1] = local_y
            matching_height = xyz[:, 2]
        else:
            matching_height = (
                self.cloud_height_x_coefficient * xyz[:, 0]
                + self.cloud_height_z_coefficient * xyz[:, 2]
                + self.cloud_height_offset
            )
            matching_x = (
                self.cloud_planar_x_x_coefficient * xyz[:, 0]
                + self.cloud_planar_x_z_coefficient * xyz[:, 2]
                + self.cloud_planar_x_offset
            )
            xyz[:, 0] = matching_x
            if abs(self.cloud_yaw_offset) > 1.0e-12:
                cosine = math.cos(self.cloud_yaw_offset)
                sine = math.sin(self.cloud_yaw_offset)
                source_x = xyz[:, 0].copy()
                source_y = xyz[:, 1].copy()
                xyz[:, 0] = cosine * source_x - sine * source_y
                xyz[:, 1] = sine * source_x + cosine * source_y
        ranges = np.hypot(xyz[:, 0], xyz[:, 1])
        valid = (
            (matching_height >= self.cloud_min_height) &
            (matching_height <= self.cloud_max_height) &
            (ranges >= float(self._p('scan_range_min'))) &
            (ranges <= float(self._p('scan_range_max')))
        )
        xyz = xyz[valid]
        if not len(xyz):
            return
        initializing = self.map_to_odom is None
        stationary_mode = bool(
            initializing
            and self.requested_initial_pose is not None
            and self.stationary_cloud_accumulation_frames > 1
        )
        if stationary_mode:
            if self.stationary_cloud_history:
                reference_pose = self.stationary_cloud_history[0][1]
                moved = bool(
                    math.hypot(
                        cloud_odom[0] - reference_pose[0],
                        cloud_odom[1] - reference_pose[1],
                    ) > self.stationary_max_translation
                    or abs(wrap_angle(cloud_odom[2] - reference_pose[2]))
                    > self.stationary_max_yaw
                )
                if moved:
                    self.stationary_cloud_history.clear()
            self.stationary_cloud_history.append(
                (xyz[:, :2].copy(), cloud_odom)
            )
            body_points = np.concatenate(
                [sample[0] for sample in self.stationary_cloud_history],
                axis=0,
            )
            base_x, base_y = body_points[:, 0], body_points[:, 1]
            self.last_stationary_cloud_count = len(
                self.stationary_cloud_history)
            self.last_cloud_mode = 'stationary_body_frame_accumulation'
        else:
            self.stationary_cloud_history.clear()
            # Tracking may accumulate scans in odometry after the global
            # transform is committed. Table-specific commissioning currently
            # configures one frame until the axis audit is complete.
            source_x, source_y, source_yaw = cloud_odom
            cosine = math.cos(source_yaw)
            sine = math.sin(source_yaw)
            odom_points = np.column_stack((
                source_x + cosine * xyz[:, 0] - sine * xyz[:, 1],
                source_y + sine * xyz[:, 0] + cosine * xyz[:, 1],
            ))
            self.cloud_history.append(odom_points)
            accumulated = np.concatenate(tuple(self.cloud_history), axis=0)
            odom_x, odom_y, odom_yaw = reference_odom
            cosine = math.cos(odom_yaw)
            sine = math.sin(odom_yaw)
            dx = accumulated[:, 0] - odom_x
            dy = accumulated[:, 1] - odom_y
            base_x = cosine * dx + sine * dy
            base_y = -sine * dx + cosine * dy
            self.last_stationary_cloud_count = 1
            self.last_cloud_mode = 'single_or_odom_compensated'
        ranges = np.hypot(base_x, base_y)
        # A raw Livox cloud is not uniformly ordered in azimuth. Uniformly
        # slicing its array overweights whichever surface was sampled most
        # densely and can pull scan matching along a long wall. Build a
        # planar polar scan first: one nearest return per angular bin.
        bin_count = max(720, self.maximum_scan_points)
        angles = np.arctan2(base_y, base_x)
        bins = np.floor(
            (angles + math.pi) * bin_count /
            (2.0 * math.pi)).astype(np.int64)
        bins = np.clip(bins, 0, bin_count - 1)
        nearest = np.full(bin_count, np.inf, dtype=np.float64)
        if stationary_mode and len(self.stationary_cloud_history) > 1:
            for index in np.unique(bins):
                values = ranges[bins == index]
                if len(values) < self.stationary_min_bin_observations:
                    continue
                nearest[index] = float(np.quantile(
                    values, self.stationary_range_quantile))
        else:
            np.minimum.at(nearest, bins, ranges)
        occupied_bins = np.flatnonzero(np.isfinite(nearest))
        if len(occupied_bins) > self.maximum_scan_points:
            indices = np.linspace(
                0, len(occupied_bins) - 1,
                self.maximum_scan_points).astype(np.int64)
            occupied_bins = occupied_bins[indices]
        polar_angles = (
            (occupied_bins.astype(np.float64) + 0.5) *
            (2.0 * math.pi / bin_count) - math.pi)
        polar_ranges = nearest[occupied_bins]
        points = np.column_stack((
            polar_ranges * np.cos(polar_angles),
            polar_ranges * np.sin(polar_angles),
        ))
        if not self.publish_matching_cloud_in_map:
            self._publish_matching_cloud(
                points, message.header.stamp, frame_id='base_scan')
        self._process_points(points, message.header.stamp, reference_odom=reference_odom)

    def _publish_matching_cloud(
            self, points, stamp, *, frame_id, pose=None, publisher=None):
        output_points = np.asarray(points, dtype=np.float64)
        if pose is not None:
            cosine = math.cos(pose[2])
            sine = math.sin(pose[2])
            source_x = output_points[:, 0]
            source_y = output_points[:, 1]
            output_points = np.column_stack((
                pose[0] + cosine * source_x - sine * source_y,
                pose[1] + sine * source_x + cosine * source_y,
            ))
        header = Header()
        header.stamp = stamp
        header.frame_id = frame_id
        diagnostic = np.column_stack((
            output_points, np.zeros(len(output_points), dtype=np.float64)))
        (publisher or self.matching_cloud_pub).publish(
            point_cloud2.create_cloud_xyz32(header, diagnostic.tolist()))

    def _process_points(self, points: np.ndarray, stamp, reference_odom=None):
        if reference_odom is None:
            with self._odom_lock:
                reference_odom = self.local_odom
        now = time.monotonic()
        if now - self.last_match_time < self.match_period:
            return
        self.last_match_time = now
        if self.matcher is None or reference_odom is None:
            self.last_reason = 'waiting for map and local odometry'
            return
        if len(points) < self.minimum_scan_points:
            self.last_reason = f'insufficient scan points ({len(points)})'
            self.last_confidence = 0.0
            return

        initializing = self.map_to_odom is None
        if initializing:
            if self.requested_initial_pose is None:
                self.last_reason = 'waiting for /initialpose in map frame'
                return
            prediction = self.requested_initial_pose
            window = self.active_coarse_initial
        else:
            prediction = compose(self.map_to_odom, reference_odom)
            window = self.coarse_tracking

        pose_validator = None
        if initializing and (
            self.active_max_translation_from_prior > 0.0
            or self.active_max_yaw_from_prior > 0.0
            or self.semantic_support_gate_enabled
        ):
            def pose_validator(pose):
                # Search inside the admissible rough/task region instead of
                # finding an impossible repeated-wall maximum and rejecting
                # it only afterwards.  The clicked pose remains a broad prior,
                # not a surveyed truth.
                if (
                    self.active_max_translation_from_prior > 0.0
                    and math.hypot(
                        pose[0] - self.requested_initial_pose[0],
                        pose[1] - self.requested_initial_pose[1],
                    ) > self.active_max_translation_from_prior
                ):
                    return False
                if (
                    self.active_max_yaw_from_prior > 0.0
                    and abs(wrap_angle(
                        pose[2] - self.requested_initial_pose[2]
                    )) > self.active_max_yaw_from_prior
                ):
                    return False
                if self.semantic_support_gate_enabled:
                    dx = self.support_object_x - pose[0]
                    dy = self.support_object_y - pose[1]
                    distance = math.hypot(dx, dy)
                    heading_error = abs(wrap_angle(
                        pose[2] - math.atan2(dy, dx)
                    ))
                    if (
                        distance < self.support_min_distance
                        or distance > self.support_max_distance
                        or heading_error > self.support_max_heading_error
                    ):
                        return False
                return True

        search_started = time.monotonic()
        result = self.matcher.search(
            points, prediction, window, self.fine,
            translation_prior_weight=(
                self.active_initial_translation_prior_weight if initializing
                else self.tracking_translation_prior_weight),
            yaw_prior_weight=(
                self.active_initial_yaw_prior_weight if initializing
                else self.tracking_yaw_prior_weight),
            pose_validator=pose_validator,
        )
        self.last_match_duration_sec = time.monotonic() - search_started
        self.last_score = result.score
        self.last_inlier_ratio = result.inlier_ratio
        self.last_coverage = result.coverage
        self.last_free_space_violation = result.free_space_violation
        self.last_objective_margin = result.objective_margin
        self.last_candidate_pose = result.pose
        if initializing and self.publish_matching_cloud_in_map:
            # Show the operator/semantic seed independently of the optimized
            # candidate. This makes a bad initial map alignment visible rather
            # than presenting only the optimizer's best rejected hypothesis.
            self._publish_matching_cloud(
                points,
                stamp,
                frame_id=self.map_frame,
                pose=self.requested_initial_pose,
                publisher=self.prior_cloud_pub,
            )
        active_score_threshold = (
            self.minimum_match_score
            if initializing else self.tracking_minimum_match_score
        )
        valid = (
            result.score >= active_score_threshold and
            result.inlier_ratio >= self.minimum_inlier_ratio and
            result.coverage >= self.minimum_coverage and
            (not initializing or
             result.objective_margin >=
             self.minimum_initial_objective_margin)
        )
        if initializing:
            self.last_prior_translation_error = math.hypot(
                result.pose[0] - self.requested_initial_pose[0],
                result.pose[1] - self.requested_initial_pose[1])
            self.last_prior_yaw_error = abs(wrap_angle(
                result.pose[2] - self.requested_initial_pose[2]))
            if (
                self.active_max_translation_from_prior > 0.0
                and self.last_prior_translation_error
                > self.active_max_translation_from_prior
            ):
                valid = False
            if (
                self.active_max_yaw_from_prior > 0.0
                and self.last_prior_yaw_error
                > self.active_max_yaw_from_prior
            ):
                valid = False
            if self.semantic_support_gate_enabled:
                dx = self.support_object_x - result.pose[0]
                dy = self.support_object_y - result.pose[1]
                self.last_support_distance = math.hypot(dx, dy)
                expected_heading = math.atan2(dy, dx)
                self.last_support_heading_error = abs(wrap_angle(
                    result.pose[2] - expected_heading))
                if (
                    self.last_support_distance < self.support_min_distance
                    or self.last_support_distance > self.support_max_distance
                    or self.last_support_heading_error
                    > self.support_max_heading_error
                ):
                    valid = False
        if not valid:
            # Keep fail-closed localization while exposing the rejected best
            # hypothesis in map coordinates for operator diagnosis.
            if initializing and self.publish_matching_cloud_in_map:
                self._publish_matching_cloud(
                    points, stamp, frame_id=self.map_frame,
                    pose=result.pose, publisher=self.candidate_cloud_pub)
            self.last_confidence = 0.0
            self.last_reason = (
                f'match rejected: score={result.score:.3f}, '
                f'inliers={result.inlier_ratio:.3f}, '
                f'coverage={result.coverage:.3f}, '
                f'coarse_margin={result.objective_margin:.3f}, '
                f'prior_error={self.last_prior_translation_error}, '
                f'support_distance={self.last_support_distance}')
            return

        target_map_to_odom = compose(result.pose, inverse(reference_odom))
        if initializing:
            # Do not lock map->odom from one plausible-looking scan. Repeated
            # indoor walls frequently create a strong but wrong first maximum.
            # Require several independent updates to agree geometrically.
            self.initial_correction_candidates.append(target_map_to_odom)
            if (len(self.initial_correction_candidates) <
                    self.initial_confirmation_matches):
                self.last_confidence = 0.0
                self.last_reason = (
                    'initial match candidate accepted; waiting for '
                    f'{self.initial_confirmation_matches} consistent matches')
                return
            candidates = tuple(self.initial_correction_candidates)[
                -self.initial_consensus_window:
            ]
            best_cluster = max(
                (
                    tuple(
                        pose for pose in candidates
                        if (
                            math.hypot(
                                pose[0] - anchor[0], pose[1] - anchor[1]
                            ) <= self.initial_max_translation_spread
                            and abs(wrap_angle(pose[2] - anchor[2]))
                            <= self.initial_max_yaw_spread
                        )
                    )
                    for anchor in candidates
                ),
                key=len,
            )
            self.last_initial_consensus_count = len(best_cluster)
            self.last_initial_consensus_ratio = (
                len(best_cluster) / len(candidates) if candidates else 0.0
            )
            required_cluster_count = max(
                self.initial_confirmation_matches,
                int(math.ceil(
                    self.initial_min_consensus_ratio * len(candidates)
                )),
            )
            if len(best_cluster) < required_cluster_count:
                self.last_confidence = 0.0
                self.last_reason = (
                    'initial candidate consensus insufficient: '
                    f'cluster={len(best_cluster)}/{len(candidates)}, '
                    f'ratio={self.last_initial_consensus_ratio:.3f}, '
                    f'required={required_cluster_count}')
                return
            x = float(np.median([pose[0] for pose in best_cluster]))
            y = float(np.median([pose[1] for pose in best_cluster]))
            yaw_reference = best_cluster[-1][2]
            yaw = wrap_angle(yaw_reference + float(np.median([
                wrap_angle(pose[2] - yaw_reference)
                for pose in best_cluster
            ])))
            translation_spread = max(
                math.hypot(pose[0] - x, pose[1] - y)
                for pose in best_cluster)
            yaw_spread = max(
                abs(wrap_angle(pose[2] - yaw)) for pose in best_cluster)
            self.last_initial_candidate_translation_spread = translation_spread
            self.last_initial_candidate_yaw_spread = yaw_spread
            self.last_consensus_global_pose = compose(
                (x, y, yaw), reference_odom
            )
            if (translation_spread > self.initial_max_translation_spread or
                    yaw_spread > self.initial_max_yaw_spread):
                self.last_confidence = 0.0
                self.last_reason = (
                    'initial match candidates disagree: '
                    f'xy_spread={translation_spread:.3f}m, '
                    f'yaw_spread={math.degrees(yaw_spread):.2f}deg')
                return
            motion_required = bool(
                self.initial_min_odom_translation_span > 0.0
                or self.initial_min_odom_yaw_span > 0.0
            )
            motion_observed = bool(
                (
                    self.initial_min_odom_translation_span > 0.0
                    and self.last_initial_odom_translation_span
                    >= self.initial_min_odom_translation_span
                )
                or (
                    self.initial_min_odom_yaw_span > 0.0
                    and self.last_initial_odom_yaw_span
                    >= self.initial_min_odom_yaw_span
                )
            )
            if motion_required and not motion_observed:
                self.last_confidence = 0.0
                self.last_reason = (
                    'initial matches agree but motion excitation is required: '
                    f'odom_xy_span={self.last_initial_odom_translation_span:.3f}m, '
                    f'odom_yaw_span='
                    f'{math.degrees(self.last_initial_odom_yaw_span):.2f}deg')
                return
            self.map_to_odom = (x, y, yaw)
            self.correction_history.clear()
            self.correction_history.append(self.map_to_odom)
            self.initial_correction_candidates.clear()
            self.initial_odom_reference = None
        else:
            self.correction_history.append(target_map_to_odom)
            filtered_target = self._filtered_correction_target()
            self.map_to_odom = interpolate(
                self.map_to_odom, filtered_target, self.correction_alpha)
        self.last_valid_match_time = now
        # The score itself is deliberately exposed. It is interpretable and
        # lets the downstream fail-closed gateway apply an independent gate.
        self.last_confidence = min(1.0, max(0.0, result.score))
        self.last_reason = 'tracking static 2-D map'
        if self.publish_matching_cloud_in_map:
            # Visualize the same filtered pose exported to downstream users.
            # Publishing the raw per-scan result here made the green cloud
            # visibly jump even while map->odom and the global pose remained
            # stable, which was both misleading and hard to diagnose.
            filtered_global_pose = compose(
                self.map_to_odom, reference_odom)
            self._publish_matching_cloud(
                points, stamp, frame_id=self.map_frame,
                pose=filtered_global_pose)
        self.confidence_pub.publish(Float32(data=self.last_confidence))
        self._publish_pose_if_valid(stamp)

    def _filtered_correction_target(self) -> Tuple[float, float, float]:
        """Median-filter and bound the slow global correction target."""
        samples = tuple(self.correction_history)
        x = float(np.median([sample[0] for sample in samples]))
        y = float(np.median([sample[1] for sample in samples]))
        reference_yaw = self.map_to_odom[2]
        yaw_offsets = [
            wrap_angle(sample[2] - reference_yaw)
            for sample in samples
        ]
        yaw = wrap_angle(reference_yaw + float(np.median(yaw_offsets)))

        dx = x - self.map_to_odom[0]
        dy = y - self.map_to_odom[1]
        distance = math.hypot(dx, dy)
        if distance > self.maximum_correction_translation:
            scale = self.maximum_correction_translation / distance
            x = self.map_to_odom[0] + scale * dx
            y = self.map_to_odom[1] + scale * dy
        dyaw = wrap_angle(yaw - reference_yaw)
        dyaw = min(
            self.maximum_correction_yaw,
            max(-self.maximum_correction_yaw, dyaw))
        return x, y, wrap_angle(reference_yaw + dyaw)

    def _publish_pose_if_valid(self, stamp):
        with self._odom_lock:
            if self.map_to_odom is None or self.local_odom is None:
                return
            if (not self._source_fresh() or self.last_odom_stamp is None
                    or not self._source_sample_fresh(self.last_odom_stamp)):
                return
            if time.monotonic() - self.last_odom_input_time > self.sensor_input_timeout:
                return
            # Geometry is propagated to latest odometry, not the cloud timestamp.
            stamp = self.last_odom_stamp
            age = time.monotonic() - self.last_valid_match_time
            if age > self.confidence_timeout:
                return
            global_pose = compose(self.map_to_odom, self.local_odom)
            output = PoseWithCovarianceStamped()
            output.header.stamp = stamp
            output.header.frame_id = self.map_frame
            output.pose.pose.position.x = global_pose[0]
            output.pose.pose.position.y = global_pose[1]
            output.pose.pose.orientation.z = math.sin(global_pose[2] / 2.0)
            output.pose.pose.orientation.w = math.cos(global_pose[2] / 2.0)
            xy_sigma = 0.04 + 0.14 * (1.0 - self.last_confidence)
            yaw_sigma = math.radians(2.0 + 7.0 * (1.0 - self.last_confidence))
            output.pose.covariance[0] = xy_sigma * xy_sigma
            output.pose.covariance[7] = xy_sigma * xy_sigma
            output.pose.covariance[14] = 1.0e-4
            output.pose.covariance[21] = 1.0e-4
            output.pose.covariance[28] = 1.0e-4
            output.pose.covariance[35] = yaw_sigma * yaw_sigma
            self.pose_pub.publish(output)
            self.confidence_pub.publish(Float32(data=self.last_confidence))

            transform = TransformStamped()
            transform.header.stamp = stamp
            transform.header.frame_id = self.map_frame
            transform.child_frame_id = self.odom_frame
            transform.transform.translation.x = self.map_to_odom[0]
            transform.transform.translation.y = self.map_to_odom[1]
            transform.transform.rotation.z = math.sin(self.map_to_odom[2] / 2.0)
            transform.transform.rotation.w = math.cos(self.map_to_odom[2] / 2.0)
            if self.publish_tf:
                self.tf.sendTransform(transform)

    def _on_timer(self):
        now = time.monotonic()
        age = (None if not self.last_valid_match_time else
               now - self.last_valid_match_time)
        odom_input_age = (
            None if not self.last_odom_input_time
            else now - self.last_odom_input_time
        )
        cloud_input_age = (
            None if not self.last_cloud_input_time
            else now - self.last_cloud_input_time
        )
        sensor_fresh = bool(
            odom_input_age is not None
            and cloud_input_age is not None
            and odom_input_age <= self.sensor_input_timeout
            and cloud_input_age <= self.sensor_input_timeout
        )
        if not sensor_fresh:
            self.last_confidence = 0.0
            self.confidence_pub.publish(Float32(data=0.0))
            self.last_reason = (
                'sensor input stale: '
                f'odom_age={odom_input_age}, cloud_age={cloud_input_age}'
            )
        if age is not None and age > self.confidence_timeout:
            self.last_confidence = 0.0
            self.confidence_pub.publish(Float32(data=0.0))
            self.last_reason = f'2-D match stale ({age:.3f}s)'
        initial_candidate_count = len(self.initial_correction_candidates)
        source_fresh = self._source_fresh()
        if not source_fresh:
            self.last_confidence = 0.0
            self.confidence_pub.publish(Float32(data=0.0))
            self.last_reason = 'NX source data stale or timing heartbeat missing'
        gates = {
            'source_fresh': source_fresh,
            'sensor_fresh': sensor_fresh,
            'score': self.last_score >= (
                self.tracking_minimum_match_score
                if self.map_to_odom is not None
                else self.minimum_match_score
            ),
            'inlier_ratio': (
                self.last_inlier_ratio >= self.minimum_inlier_ratio),
            'coverage': self.last_coverage >= self.minimum_coverage,
            'coarse_objective_margin': (
                self.last_objective_margin
                >= self.minimum_initial_objective_margin),
            'prior_translation': bool(
                self.active_max_translation_from_prior <= 0.0
                or (
                    self.last_prior_translation_error is not None
                    and self.last_prior_translation_error
                    <= self.active_max_translation_from_prior
                )
            ),
            'prior_yaw': bool(
                self.active_max_yaw_from_prior <= 0.0
                or (
                    self.last_prior_yaw_error is not None
                    and self.last_prior_yaw_error
                    <= self.active_max_yaw_from_prior
                )
            ),
            'support_distance': bool(
                not self.semantic_support_gate_enabled
                or (
                    self.last_support_distance is not None
                    and self.support_min_distance
                    <= self.last_support_distance
                    <= self.support_max_distance
                )
            ),
            'support_heading': bool(
                not self.semantic_support_gate_enabled
                or (
                    self.last_support_heading_error is not None
                    and self.last_support_heading_error
                    <= self.support_max_heading_error
                )
            ),
            'candidate_count': (
                initial_candidate_count >= self.initial_confirmation_matches
                or self.map_to_odom is not None
            ),
            'candidate_consistency': bool(
                self.map_to_odom is not None
                or (
                    self.last_initial_candidate_translation_spread is not None
                    and self.last_initial_candidate_yaw_spread is not None
                    and self.last_initial_candidate_translation_spread
                    <= self.initial_max_translation_spread
                    and self.last_initial_candidate_yaw_spread
                    <= self.initial_max_yaw_spread
                )
            ),
            'motion_excitation': bool(
                self.map_to_odom is not None
                or (
                    self.initial_min_odom_translation_span <= 0.0
                    and self.initial_min_odom_yaw_span <= 0.0
                )
                or (
                    self.initial_min_odom_translation_span > 0.0
                    and self.last_initial_odom_translation_span
                    >= self.initial_min_odom_translation_span
                )
                or (
                    self.initial_min_odom_yaw_span > 0.0
                    and self.last_initial_odom_yaw_span
                    >= self.initial_min_odom_yaw_span
                )
            ),
        }
        status = {
            'initialized': self.map_to_odom is not None,
            'map_generation': self.map_generation,
            'confidence': self.last_confidence,
            'match_age_sec': age,
            'match_compute_sec': self.last_match_duration_sec,
            'source_timing': dict(self.source_status),
            'source_timing_receipt_age_sec': now - self.source_status_received,
            'odom_input_age_sec': odom_input_age,
            'cloud_input_age_sec': cloud_input_age,
            'score': self.last_score,
            'initial_score_threshold': self.minimum_match_score,
            'tracking_score_threshold': self.tracking_minimum_match_score,
            'inlier_ratio': self.last_inlier_ratio,
            'coverage': self.last_coverage,
            'free_space_violation': self.last_free_space_violation,
            'coarse_objective_margin': self.last_objective_margin,
            'cloud_odom_skew_sec': self.last_cloud_odom_skew,
            'cloud_mode': self.last_cloud_mode,
            'stationary_cloud_count': self.last_stationary_cloud_count,
            'prior_translation_error_m': self.last_prior_translation_error,
            'prior_yaw_error_deg': (
                None if self.last_prior_yaw_error is None
                else math.degrees(self.last_prior_yaw_error)),
            'support_distance_m': self.last_support_distance,
            'support_heading_error_deg': (
                None if self.last_support_heading_error is None
                else math.degrees(self.last_support_heading_error)),
            'initial_odom_translation_span_m': (
                self.last_initial_odom_translation_span),
            'initial_odom_yaw_span_deg': math.degrees(
                self.last_initial_odom_yaw_span),
            'initial_candidate_count': initial_candidate_count,
            'initial_candidate_translation_spread_m': (
                self.last_initial_candidate_translation_spread),
            'initial_candidate_yaw_spread_deg': (
                None
                if self.last_initial_candidate_yaw_spread is None
                else math.degrees(self.last_initial_candidate_yaw_spread)),
            'initial_consensus_count': self.last_initial_consensus_count,
            'initial_consensus_ratio': self.last_initial_consensus_ratio,
            'gates': gates,
            'failed_gates': [
                name for name, passed in gates.items() if not passed
            ],
            'ready_to_commit': all(gates.values()),
            'reason': self.last_reason,
            'requested_initial_pose': self.requested_initial_pose,
            'initial_position_sigma_m': self.initial_position_sigma,
            'initial_yaw_sigma_deg': (
                None if self.initial_yaw_sigma is None
                else math.degrees(self.initial_yaw_sigma)),
            'active_initial_linear_window_m': (
                self.active_coarse_initial.linear),
            'active_initial_angular_window_deg': math.degrees(
                self.active_coarse_initial.angular),
            'active_translation_prior_weight': (
                self.active_initial_translation_prior_weight),
            'active_yaw_prior_weight': self.active_initial_yaw_prior_weight,
            'candidate_pose': self.last_candidate_pose,
            'consensus_pose': self.last_consensus_global_pose,
        }
        self.status_pub.publish(String(
            data=json.dumps(status, ensure_ascii=False, sort_keys=True)))


def main(args=None):
    rclpy.init(args=args)
    node = Hybrid2DLocalizer()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            executor.shutdown()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
