import math
import time

from g1pilot.navigation.nav2point import (
    Nav2Point,
    nearest_forward_path_index,
    select_lookahead_point,
    supported_sector_distance,
    temporal_median_distance,
)
from g1pilot.navigation.arrival_gate import ArrivalAction, GoalArrivalGate


def test_heading_lookahead_is_independent_from_waypoint_tolerance():
    path = [(0.2, 0.04), (0.4, 0.04), (0.8, 0.04), (1.0, 0.0)]
    assert select_lookahead_point(path, 0, 0.0, 0.0, 0.70) == (0.8, 0.04)


def test_position_only_relay_gate_accepts_20cm_without_any_yaw_alignment():
    gate = GoalArrivalGate(
        trigger_tolerance_m=0.20,
        final_tolerance_m=0.35,
        dwell_time_s=1.0,
        yaw_trigger_tolerance_rad=math.radians(8.0),
        yaw_final_tolerance_rad=math.radians(15.0),
        yaw_dwell_time_s=0.4,
    )

    assert gate.update(
        0.19, math.pi, 10.0, require_yaw=False
    ) == ArrivalAction.HOLD_POSITION
    assert gate.update(
        0.19, math.pi, 11.1, require_yaw=False
    ) == ArrivalAction.REACHED


def test_nearest_forward_index_does_not_chase_passed_waypoint():
    path = [(0.0, 0.0), (0.2, 0.0), (0.4, 0.0), (0.6, 0.0)]
    assert nearest_forward_path_index(
        path, 0, 0.43, 0.03, maximum_arc_length_m=1.0
    ) == 2


def test_nearest_forward_index_respects_bounded_arc_search():
    path = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 0.05)]
    assert nearest_forward_path_index(
        path, 0, 0.0, 0.05, maximum_arc_length_m=0.75
    ) == 0


def make_controller(scan_points):
    controller = object.__new__(Nav2Point)
    controller.scan_points = list(scan_points)
    controller.avoid_radius = 1.20
    controller.emergency_distance = 0.55
    controller.turn_emergency_distance = 0.20
    controller.caution_forward_speed = 0.15
    controller.repulsion_gain = 0.85
    controller.front_obstacle_min_points = 3
    controller.front_obstacle_distance_band = 0.12
    controller.front_obstacle_half_angle = math.radians(38.0)
    controller.vx_lim = 0.25
    controller.vy_lim = 0.0
    controller.wz_lim = 0.25
    controller.scan_timeout = 0.90
    controller.last_scan_time = None
    return controller


def test_stale_scan_is_not_accepted_for_real_navigation():
    controller = make_controller([])
    assert not controller.scan_is_fresh(10.0)
    controller.last_scan_time = 9.09
    assert not controller.scan_is_fresh(10.0)
    controller.last_scan_time = 9.11
    assert controller.scan_is_fresh(10.0)


def test_emergency_obstacle_stops_instead_of_reversing_planned_turn():
    controller = make_controller([
        (0.40, 0.0),
        (0.44, math.radians(2.0)),
        (0.48, math.radians(-2.0)),
    ])
    command = controller.apply_local_avoidance(
        0.0,
        0.0,
        0.25,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert command == (0.0, 0.0, 0.0, True)


def test_turn_ignores_forward_sector_until_extreme_close_distance():
    controller = make_controller([
        (0.40, 0.0),
        (0.44, math.radians(2.0)),
        (0.48, math.radians(-2.0)),
    ])
    command = controller.apply_local_avoidance(
        0.0,
        0.0,
        -0.25,
        forward_only=True,
        stop_on_emergency=True,
        emergency_distance=controller.turn_emergency_distance,
    )
    assert command == (0.0, 0.0, -0.25, False)


def test_turn_extreme_close_cluster_still_stops():
    controller = make_controller([
        (0.14, 0.0),
        (0.16, math.radians(2.0)),
        (0.18, math.radians(-2.0)),
    ])
    command = controller.apply_local_avoidance(
        0.0,
        0.0,
        0.25,
        forward_only=True,
        stop_on_emergency=True,
        emergency_distance=controller.turn_emergency_distance,
    )
    assert command == (0.0, 0.0, 0.0, True)


def test_isolated_close_floor_return_does_not_trigger_emergency_stop():
    controller = make_controller([
        (0.40, 0.0),
        (0.72, math.radians(8.0)),
        (0.75, math.radians(-8.0)),
    ])
    vx, vy, wz, stopped = controller.apply_local_avoidance(
        0.25,
        0.0,
        0.0,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert vx > 0.0
    assert vy == 0.0
    assert wz == 0.0
    assert not stopped


def test_token_caution_band_selects_explicit_nonzero_slow_speed():
    controller = make_controller([
        (0.70, math.radians(-2.0)),
        (0.72, 0.0),
        (0.74, math.radians(2.0)),
    ])
    vx, vy, wz, stopped = controller.apply_local_avoidance(
        0.25,
        0.0,
        0.0,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert vx == 0.15
    assert vx > 0.03
    assert vy == 0.0
    assert wz == 0.0
    assert not stopped


def test_supported_sector_distance_rejects_single_near_outlier():
    distance = supported_sector_distance(
        [
            (0.40, 0.0),
            (0.70, math.radians(-4.0)),
            (0.73, 0.0),
            (0.76, math.radians(4.0)),
        ],
        angle_limit=math.radians(38.0),
        minimum_points=3,
        distance_band=0.12,
    )
    assert distance == 0.70


def test_temporal_median_rejects_one_frame_close_cluster():
    assert temporal_median_distance([0.90, 0.50, 0.92]) == 0.90
    assert temporal_median_distance([0.50, 0.52, 0.92]) == 0.52


def test_non_emergency_repulsion_preserves_turn_sign_and_no_reverse():
    controller = make_controller([(0.80, 0.0)])
    vx, vy, wz, stopped = controller.apply_local_avoidance(
        0.0,
        0.0,
        0.25,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert vx == 0.0
    assert vy == 0.0
    assert wz > 0.0
    assert not stopped


def test_supported_caution_obstacle_does_not_interrupt_in_place_turn():
    controller = make_controller([
        (0.70, math.radians(-2.0)),
        (0.72, 0.0),
        (0.74, math.radians(2.0)),
    ])
    vx, vy, wz, stopped = controller.apply_local_avoidance(
        0.0,
        0.0,
        0.25,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert vx == 0.0
    assert vy == 0.0
    assert wz == 0.25
    assert not stopped


def test_forward_only_mode_clamps_repulsion_generated_reverse_command():
    controller = make_controller([(0.80, 0.0)])
    vx, _vy, _wz, stopped = controller.apply_local_avoidance(
        0.10,
        0.0,
        0.0,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert vx >= 0.0
    assert not stopped


def test_configured_front_sector_ignores_obstacle_outside_half_angle():
    controller = make_controller([
        (0.40, math.radians(31.0)),
        (0.42, math.radians(32.0)),
        (0.44, math.radians(33.0)),
    ])
    controller.front_obstacle_half_angle = math.radians(30.0)
    vx, vy, wz, stopped = controller.apply_local_avoidance(
        0.25,
        0.0,
        0.0,
        forward_only=True,
        stop_on_emergency=True,
    )
    assert vx == 0.25
    assert vy == 0.0
    assert wz == 0.0
    assert not stopped


def test_navigation_loop_publishes_stop_when_required_scan_is_stale():
    controller = make_controller([])
    controller.path = [(1.0, 0.0)]
    controller.path_frame = "map"
    controller.frame_id = "map"
    controller.require_scan = True
    controller.last_scan_time = time.monotonic() - 1.0
    controller.last_scan_warning = time.monotonic()
    controller.turning_in_place = True
    controller.update_pose = lambda _frame: True
    controller.localization_is_valid = lambda _now: True
    controller.operator_interlock = type(
        "OpenInterlock", (), {"motion_allowed": lambda self, _now: True}
    )()
    controller.arrival_gate = type(
        "ArrivalGate", (), {"reset": lambda self: None}
    )()
    published = []
    controller.publish_velocity = lambda vx, vy, wz: published.append(
        (vx, vy, wz)
    )

    controller.loop()

    assert published == [(0.0, 0.0, 0.0)]
    assert not controller.turning_in_place
    assert controller.navigation_state == 'HOLD_SCAN_STALE'
