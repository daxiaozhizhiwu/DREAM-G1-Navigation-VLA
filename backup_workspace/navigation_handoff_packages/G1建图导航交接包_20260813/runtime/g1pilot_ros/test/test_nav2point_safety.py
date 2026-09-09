import math
import time
from types import SimpleNamespace

from g1pilot.navigation.nav2point import (
    Nav2Point,
    TerminalApproachController,
    TerminalState,
    compute_virtual_stop,
    make_terminal_final_yaw_gate,
    nearest_forward_path_index,
    predict_stop_distance,
    same_path_geometry,
    select_lookahead_point,
    supported_direction_distance,
    supported_sector_distance,
    temporal_median_distance,
)
from g1pilot.navigation.arrival_gate import ArrivalAction, GoalArrivalGate
from g1pilot.navigation.turn_execution_gate import TurnExecutionGate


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


def make_stop_prediction(*, velocity=0.15, age=0.0, phase=None):
    return predict_stop_distance(
        intent='forward_slow',
        token_phase=phase,
        velocity_along_path_mps=velocity,
        velocity_age_s=age,
        velocity_timeout_s=0.25,
        command_latency_s=0.10,
        localization_margin_m=0.03,
        intent_tail_distances={
            'forward_normal': 0.14,
            'forward_slow': 0.07,
        },
        phase_tail_distances={('forward_slow', 'exit'): 0.05},
    )


def make_terminal_controller(**overrides):
    values = {
        'entry_distance_m': 0.70,
        'settle_time_s': 0.50,
        'maximum_attempts': 2,
        'maximum_duration_s': 12.0,
        'minimum_reliable_displacement_m': 0.12,
        'minimum_final_straight_m': 0.50,
        'maximum_tail_deviation_m': 0.08,
        'heading_start_threshold_rad': math.radians(15.0),
        'heading_stop_threshold_rad': math.radians(8.0),
        'final_yaw_start_threshold_rad': math.radians(15.0),
        'final_yaw_stop_threshold_rad': math.radians(8.0),
    }
    values.update(overrides)
    return TerminalApproachController(**values)


def terminal_update(controller, *, x, now, yaw=0.0, goal_yaw=None):
    return controller.update(
        path=[(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)],
        robot_x=x,
        robot_y=0.0,
        robot_yaw=yaw,
        goal_yaw=goal_yaw,
        require_yaw=goal_yaw is not None,
        prediction=make_stop_prediction(),
        now_s=now,
        position_enter_radius_m=0.10,
        position_exit_radius_m=0.18,
        hard_failure_radius_m=0.25,
    )


def test_stop_prediction_distinguishes_intent_phase_and_latency():
    normal = predict_stop_distance(
        intent='forward_normal', token_phase=None,
        velocity_along_path_mps=0.25, velocity_age_s=0.0,
        velocity_timeout_s=0.25, command_latency_s=0.10,
        localization_margin_m=0.03,
        intent_tail_distances={
            'forward_normal': 0.14, 'forward_slow': 0.07,
        },
    )
    slow_exit = make_stop_prediction(phase='exit')
    assert normal.tail_distance_m == 0.14
    assert normal.latency_distance_m == 0.025
    assert math.isclose(normal.stop_distance_m, 0.195)
    assert slow_exit.tail_distance_m == 0.05
    assert slow_exit.reason == 'token_phase_tail'


def test_stale_velocity_omits_latency_instead_of_extrapolating():
    prediction = make_stop_prediction(velocity=99.0, age=0.26)
    assert not prediction.velocity_used
    assert prediction.latency_distance_m == 0.0
    assert math.isclose(prediction.stop_distance_m, 0.10)
    assert 'velocity_stale' in prediction.reason


def test_virtual_stop_walks_back_across_short_final_segment():
    stop = compute_virtual_stop(
        [(0.0, 0.0), (0.92, 0.0), (1.0, 0.0)],
        0.15,
        minimum_final_straight_m=0.50,
        maximum_tail_deviation_m=0.02,
    )
    assert stop.valid
    assert math.isclose(stop.x, 0.85)
    assert math.isclose(stop.y, 0.0)
    assert stop.x < 1.0
    assert stop.approach_x == 1.0


def test_virtual_stop_rejects_non_straight_terminal_tail():
    stop = compute_virtual_stop(
        [(0.0, 0.0), (0.55, 0.0), (0.75, 0.20), (1.0, 0.20)],
        0.12,
        minimum_final_straight_m=0.50,
        maximum_tail_deviation_m=0.03,
    )
    assert not stop.valid
    assert stop.reason == 'final_path_not_straight'


def test_path_geometry_refresh_detects_terminal_path_change():
    assert same_path_geometry([(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0), (1.0, 0.0)])
    assert not same_path_geometry([(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0), (1.0, 0.1)])


def stationary_update(controller, now, x=1.002, yaw=0.001):
    return controller.update(
        path=[(1.0, 1.13)], robot_x=x, robot_y=1.13,
        robot_yaw=yaw, goal_yaw=0.0, require_yaw=True,
        prediction=make_stop_prediction(), now_s=now,
        position_enter_radius_m=0.10, position_exit_radius_m=0.15,
        hard_failure_radius_m=0.23,
        stationary_yaw_tolerance_rad=math.radians(5),
        stationary_settle_time_s=1.0,
    )


def test_single_point_goal_already_reached_holds_then_confirms_real_pose():
    controller = make_terminal_controller()
    assert stationary_update(controller, 0).action == 'hold'
    assert stationary_update(controller, .9).action == 'hold'
    assert stationary_update(controller, 1.01).action == 'succeeded'
    assert controller.attempt_count == 0
    assert controller.virtual_stop is None


def test_stationary_arrival_drift_fails_and_cannot_later_succeed():
    for x, yaw in [(1.16, 0), (1.002, math.radians(6))]:
        controller = make_terminal_controller()
        assert stationary_update(controller, 0).action == 'hold'
        assert stationary_update(controller, .2, x, yaw).action == 'failed'
        assert stationary_update(controller, 2).action == 'failed'


def test_short_path_outside_pose_gate_fails_without_uninitialized_timer():
    for x, yaw in [(1.11, 0), (1.11, math.radians(6))]:
        controller = make_terminal_controller()
        first = stationary_update(controller, 0, x, yaw)
        assert first.action == 'failed'
        assert stationary_update(controller, 20, x, yaw).failure_reason == first.failure_reason


def test_short_path_at_position_can_finish_bounded_final_yaw_without_translation():
    controller = make_terminal_controller()
    assert stationary_update(controller, 0, yaw=math.radians(18)).action == 'hold'
    assert stationary_update(controller, 0.9, yaw=math.radians(18)).action == 'hold'
    decision = stationary_update(controller, 1.01, yaw=math.radians(18))
    assert decision.action == 'final_yaw'
    assert decision.heading_error_rad == -math.radians(18)
    controller.note_final_yaw_ready(1.5)
    assert stationary_update(controller, 1.6, yaw=math.radians(6)).action == 'hold'
    assert stationary_update(controller, 2.51, yaw=math.radians(6)).action == 'succeeded'
    assert stationary_update(controller, 2.6, yaw=math.radians(6)).action == 'succeeded'


def test_stationary_yaw_correction_keeps_timeout_and_position_drift_failure():
    controller = make_terminal_controller()
    stationary_update(controller, 0, yaw=math.radians(18))
    assert stationary_update(controller, 13, yaw=math.radians(18)).failure_reason == 'terminal_timeout'
    controller.reset()
    stationary_update(controller, 0, yaw=math.radians(18))
    assert stationary_update(controller, .2, x=1.21, yaw=0).action == 'failed'


def test_terminal_entry_locks_slow_advance_and_predictive_stop():
    controller = make_terminal_controller()
    assert terminal_update(controller, x=0.20, now=0.0).action == 'track'
    assert terminal_update(controller, x=0.40, now=0.1).action == 'align'
    controller.note_alignment_ready(0.1)
    controller.note_alignment_ready(0.7)
    assert controller.state == TerminalState.TERMINAL_ADVANCE
    assert terminal_update(controller, x=0.60, now=0.71).action == 'forward_slow'
    stopped = terminal_update(controller, x=0.79, now=0.8)
    assert stopped.action == 'hold'
    assert controller.state == TerminalState.PREDICTIVE_STOP


def test_short_reapproach_still_requires_room_for_one_token_and_stopping_tail():
    def update(length):
        c = make_terminal_controller()
        return c.update(path=[(0., 0.), (length, 0.)], robot_x=0., robot_y=0.,
                        robot_yaw=0., goal_yaw=0., require_yaw=True,
                        prediction=make_stop_prediction(), now_s=0.,
                        position_enter_radius_m=.15, position_exit_radius_m=.20,
                        hard_failure_radius_m=.28)
    assert update(.30).action == 'align'
    assert update(.21).action == 'failed'


def test_alignment_foot_translation_captures_position_without_chasing_path_heading():
    controller = make_terminal_controller()
    assert terminal_update(controller, x=.4, now=0., yaw=-1., goal_yaw=0.).action == 'align'
    assert terminal_update(controller, x=.92, now=1., yaw=-.2, goal_yaw=0.).action == 'hold'
    assert controller.state == TerminalState.POSITION_SETTLE
    assert controller.started_at_s == 0.  # No new timeout budget on capture.
    decision = terminal_update(controller, x=.92, now=1.51, yaw=-.2, goal_yaw=0.)
    assert decision.action == 'final_yaw'
    assert math.isclose(decision.heading_error_rad, .2)
    assert terminal_update(controller, x=.79, now=1.6, yaw=-.2, goal_yaw=0.).failure_reason == 'stationary_goal_pose_drift'


def test_captured_alignment_preserves_original_terminal_timeout():
    controller = make_terminal_controller()
    terminal_update(controller, x=.4, now=0., yaw=-1., goal_yaw=0.)
    terminal_update(controller, x=.92, now=11.9, yaw=-.2, goal_yaw=0.)
    assert terminal_update(controller, x=.92, now=12.01, yaw=-.2, goal_yaw=0.).failure_reason == 'terminal_timeout'


def test_final_yaw_gate_corrects_8_to_15_degree_gap_and_keeps_reversal_limit():
    for error_deg in (8.1, 12., 14.9, -8.1, -12., -14.9):
        gate = make_terminal_final_yaw_gate(
            acceptance_rad=math.radians(8.), trigger_rad=math.radians(5.),
            minimum_turn_time_s=.35, settle_time_s=.6, completion_hold_time_s=.06)
        assert gate.update(math.radians(error_deg), 0.).mode == 'turn'
        assert gate.maximum_reversals == 1
        assert math.isclose(gate.stop_threshold_rad, math.radians(5.))


def test_final_yaw_settle_transition_does_not_hide_28_degree_overshoot():
    controller = make_terminal_controller()
    terminal_update(controller, x=.4, now=0., goal_yaw=0.)
    controller.note_alignment_ready(0.)
    controller.note_alignment_ready(.6)
    terminal_update(controller, x=.95, now=.61, goal_yaw=0.)
    terminal_update(controller, x=1.04, now=1.20, goal_yaw=0.)
    terminal_update(controller, x=1.04, now=1.21, goal_yaw=0.)
    assert controller.state == TerminalState.FINAL_YAW
    commands = []
    node = SimpleNamespace(
        terminal_control_enabled=True, keyboard_equivalent_motion=True,
        motion_mode='forward_path', terminal_hard_failure_margin=.08,
        terminal_controller=controller, path=[(0., 0.), (.5, 0.), (1., 0.)],
        x=1.04, y=0., yaw=math.radians(20.), goal_yaw=0.,
        terminal_stop_prediction=lambda now: make_stop_prediction(),
        publish_terminal_diagnostics=lambda *args: None,
        set_navigation_state=lambda value: None, reset_turn_execution=lambda: None,
        minimum_turn_command=.1, wz_lim=.5, yaw_kp=1.5, turn_emergency_distance=.35,
        apply_local_avoidance=lambda vx, vy, wz, **kwargs: (vx, vy, wz, False),
        publish_velocity=lambda vx, vy, wz, **kwargs: commands.append((vx, vy, wz)),
        terminal_final_yaw_turn_gate=TurnExecutionGate(
            start_threshold_rad=math.radians(15.), stop_threshold_rad=math.radians(8.),
            minimum_turn_time_s=.35, settle_time_s=.60, completion_hold_time_s=.06,
            maximum_reversals=1),
    )
    arrival = SimpleNamespace(trigger_tolerance_m=.10, final_tolerance_m=.18,
                              yaw_trigger_tolerance_rad=math.radians(5.),
                              dwell_time_s=.5, yaw_dwell_time_s=.5)
    def tick(now, yaw):
        node.yaw = math.radians(yaw)
        Nav2Point.handle_terminal_navigation(node, now=now, yaw_requested=True,
                                             final_yaw_err=-node.yaw, active_arrival_gate=arrival)
    tick(2., 20.)
    tick(2.4, 3.)
    tick(2.47, 3.)
    tick(3.08, -28.)
    assert controller.state == TerminalState.FINAL_YAW
    assert commands[-1] == (0., 0., 0.)
    tick(3.10, -28.)
    assert commands[-1][2] > 0
    assert node.terminal_final_yaw_turn_gate.reversal_count == 1
    assert all(vx == 0 and vy == 0 for vx, vy, _ in commands)


def test_overshoot_never_returns_to_tracking_or_requests_180_degree_turn():
    controller = make_terminal_controller()
    terminal_update(controller, x=0.40, now=0.0)
    controller.note_alignment_ready(0.0)
    controller.note_alignment_ready(0.6)
    terminal_update(controller, x=0.95, now=0.61)
    assert controller.state == TerminalState.PREDICTIVE_STOP
    terminal_update(controller, x=1.04, now=1.20)
    completed = terminal_update(controller, x=1.04, now=1.21)
    assert completed.action == 'succeeded'
    assert controller.state == TerminalState.SUCCEEDED
    assert controller.virtual_stop.approach_heading_rad == 0.0


def test_goal_plane_crossing_inside_final_hysteresis_counts_as_position_reached():
    controller = make_terminal_controller()
    terminal_update(controller, x=.40, now=0.)
    controller.note_alignment_ready(0.)
    controller.note_alignment_ready(.6)
    terminal_update(controller, x=.82, now=.61)
    assert controller.state == TerminalState.PREDICTIVE_STOP
    terminal_update(controller, x=1.17, now=1.20)
    completed = terminal_update(controller, x=1.17, now=1.21)
    assert completed.action == 'succeeded'
    assert controller.position_latched is True
    assert controller.stop_reason == 'goal_plane_crossed_within_hysteresis'


def test_goal_plane_crossing_outside_final_hysteresis_still_fails():
    controller = make_terminal_controller()
    terminal_update(controller, x=.40, now=0.)
    controller.note_alignment_ready(0.)
    controller.note_alignment_ready(.6)
    terminal_update(controller, x=.82, now=.61)
    terminal_update(controller, x=1.19, now=1.20)
    failed = terminal_update(controller, x=1.19, now=1.21)
    assert failed.action == 'failed'
    assert failed.failure_reason == 'goal_overshot_without_reverse_token'


def test_terminal_timeout_is_latched_unreachable_and_holds():
    controller = make_terminal_controller(maximum_duration_s=2.0)
    terminal_update(controller, x=0.40, now=0.0)
    failed = terminal_update(controller, x=0.40, now=2.01)
    assert failed.action == 'failed'
    assert failed.failure_reason == 'terminal_timeout'
    assert terminal_update(controller, x=0.40, now=3.0).action == 'failed'


def test_final_yaw_has_its_own_bounded_budget_after_position_capture():
    controller = make_terminal_controller(maximum_duration_s=2.0)
    terminal_update(controller, x=.40, now=0., goal_yaw=.3)
    controller.note_alignment_ready(0.)
    controller.note_alignment_ready(.6)
    terminal_update(controller, x=.95, now=.61, goal_yaw=.3)
    terminal_update(controller, x=1.04, now=1.20, goal_yaw=.3)
    yaw = terminal_update(controller, x=1.04, now=1.21, goal_yaw=.3)
    assert yaw.action == 'final_yaw'
    assert controller.started_at_s == 1.21
    assert terminal_update(
        controller, x=1.04, now=3.20, goal_yaw=.3
    ).action == 'final_yaw'
    failed = terminal_update(controller, x=1.04, now=3.22, goal_yaw=.3)
    assert failed.action == 'failed'
    assert failed.failure_reason == 'terminal_timeout'


def test_final_yaw_uses_goal_yaw_not_goal_to_robot_bearing_and_rechecks_pose():
    controller = make_terminal_controller()
    goal_yaw = math.radians(6.0)
    terminal_update(controller, x=0.40, now=0.0, goal_yaw=goal_yaw)
    controller.note_alignment_ready(0.0)
    controller.note_alignment_ready(0.6)
    terminal_update(controller, x=0.95, now=0.61, goal_yaw=goal_yaw)
    terminal_update(controller, x=1.04, now=1.20, goal_yaw=goal_yaw)
    yaw_decision = terminal_update(
        controller, x=1.04, now=1.21, yaw=0.0, goal_yaw=goal_yaw
    )
    assert yaw_decision.action == 'final_yaw'
    assert math.isclose(yaw_decision.heading_error_rad, goal_yaw)
    assert not math.isclose(yaw_decision.heading_error_rad, math.pi)
    controller.note_final_yaw_ready(1.22)
    assert terminal_update(
        controller, x=1.04, now=1.60, yaw=goal_yaw, goal_yaw=goal_yaw
    ).action == 'hold'
    assert terminal_update(
        controller, x=1.04, now=1.73, yaw=goal_yaw, goal_yaw=goal_yaw
    ).action == 'succeeded'


def test_final_yaw_position_drift_beyond_hard_radius_fails_closed():
    controller = make_terminal_controller()
    goal_yaw = math.radians(6.0)
    terminal_update(controller, x=0.40, now=0.0, goal_yaw=goal_yaw)
    controller.note_alignment_ready(0.0)
    controller.note_alignment_ready(0.6)
    terminal_update(controller, x=0.95, now=0.61, goal_yaw=goal_yaw)
    terminal_update(controller, x=1.04, now=1.20, goal_yaw=goal_yaw)
    terminal_update(controller, x=1.04, now=1.21, goal_yaw=goal_yaw)
    controller.note_final_yaw_ready(1.22)
    failed = terminal_update(
        controller, x=1.30, now=1.80, yaw=goal_yaw, goal_yaw=goal_yaw
    )
    assert failed.action == 'failed'
    assert failed.failure_reason == 'final_yaw_position_hard_failure'


def test_final_settle_yaw_jitter_reenters_bounded_yaw_correction():
    controller = make_terminal_controller()
    terminal_update(controller, x=.4, now=0., goal_yaw=0.)
    controller.note_alignment_ready(0.)
    controller.note_alignment_ready(.6)
    terminal_update(controller, x=.95, now=.61, goal_yaw=0.)
    terminal_update(controller, x=1.04, now=1.20, goal_yaw=0.)
    terminal_update(controller, x=1.04, now=1.21, yaw=.05, goal_yaw=0.)
    controller.note_final_yaw_ready(1.22)
    decision = terminal_update(controller, x=1.04, now=1.80, yaw=.16, goal_yaw=0.)
    assert decision.action == 'final_yaw'
    assert controller.state == TerminalState.FINAL_YAW
    assert controller.started_at_s == 1.21


def test_final_settle_position_jitter_holds_without_translation_until_deadline():
    controller = make_terminal_controller(maximum_duration_s=2.)
    terminal_update(controller, x=.4, now=0., goal_yaw=0.)
    controller.note_alignment_ready(0.)
    controller.note_alignment_ready(.6)
    terminal_update(controller, x=.95, now=.61, goal_yaw=0.)
    terminal_update(controller, x=1.04, now=1.20, goal_yaw=0.)
    terminal_update(controller, x=1.04, now=1.21, goal_yaw=0.)
    controller.note_final_yaw_ready(1.22)
    waiting = terminal_update(controller, x=1.21, now=1.80, goal_yaw=0.)
    assert waiting.action == 'hold'
    assert waiting.stop_reason == 'final_position_hysteresis_wait'
    assert controller.state == TerminalState.FINAL_SETTLE
    failed = terminal_update(controller, x=1.21, now=3.22, goal_yaw=0.)
    assert failed.failure_reason == 'terminal_timeout'


def test_terminal_retry_is_bounded_and_never_pulses_inside_stop_window():
    controller = make_terminal_controller(maximum_attempts=2)
    terminal_update(controller, x=0.40, now=0.0)
    controller.note_alignment_ready(0.0)
    controller.note_alignment_ready(0.6)
    terminal_update(controller, x=0.90, now=0.61)
    terminal_update(controller, x=0.75, now=1.20)
    retry = terminal_update(controller, x=0.75, now=1.21)
    assert retry.action == 'hold'
    assert controller.attempt_count == 2
    assert controller.state == TerminalState.TERMINAL_ALIGN
    controller.note_alignment_ready(1.21)
    controller.note_alignment_ready(1.80)
    terminal_update(controller, x=0.90, now=1.81)
    terminal_update(controller, x=0.75, now=2.40)
    failed = terminal_update(controller, x=0.75, now=2.41)
    assert failed.action == 'failed'
    assert failed.failure_reason == 'maximum_terminal_attempts'


def test_nonfinite_fresh_velocity_is_rejected_fail_closed():
    try:
        make_stop_prediction(velocity=float('nan'), age=0.0)
    except ValueError as exc:
        assert 'velocity' in str(exc)
    else:
        raise AssertionError('non-finite fresh velocity must be rejected')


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


def test_lateral_obstacle_gate_checks_the_commanded_side_sector():
    points = [
        (0.26, math.radians(-92.0)),
        (0.27, math.radians(-90.0)),
        (0.28, math.radians(-88.0)),
        (0.29, math.radians(-86.0)),
        (0.10, 0.0),
    ]
    distance = supported_direction_distance(
        points,
        center_angle_rad=-math.pi / 2.0,
        half_angle_rad=math.radians(25.0),
        minimum_points=4,
        distance_band=0.10,
    )
    assert distance == 0.26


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
