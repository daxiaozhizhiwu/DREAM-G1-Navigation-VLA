import math

from g1pilot.navigation.turn_execution_gate import TurnExecutionGate


def make_gate():
    return TurnExecutionGate(
        start_threshold_rad=math.radians(10.3),
        stop_threshold_rad=math.radians(5.7),
        minimum_turn_time_s=0.60,
        settle_time_s=0.80,
        completion_hold_time_s=0.06,
    )


def test_turn_is_committed_through_waist_only_transient():
    gate = make_gate()
    assert gate.update(math.radians(12.0), 0.0).mode == "turn"
    decision = gate.update(math.radians(2.0), 0.30)
    assert decision.mode == "turn"
    assert decision.direction == 1.0


def test_turn_holds_stand_before_rechecking_heading():
    gate = make_gate()
    gate.update(math.radians(20.0), 0.0)
    assert gate.update(math.radians(4.0), 0.60).mode == "turn"
    assert gate.update(math.radians(4.0), 0.66).mode == "settle"
    assert gate.update(math.radians(14.0), 1.26).mode == "settle"
    assert gate.update(math.radians(14.0), 1.47).mode == "forward"
    restarted = gate.update(math.radians(14.0), 1.49)
    assert restarted.mode == "turn"
    assert restarted.direction == 1.0


def test_settled_small_error_resumes_forward_without_retrigger():
    gate = make_gate()
    gate.update(math.radians(-20.0), 0.0)
    assert gate.update(math.radians(-4.0), 0.60).mode == "turn"
    assert gate.update(math.radians(-4.0), 0.66).mode == "settle"
    assert gate.update(math.radians(-8.0), 1.47).mode == "forward"
    assert gate.update(math.radians(-9.0), 1.49).mode == "forward"
    assert gate.update(math.radians(-11.0), 1.51).mode == "turn"


def test_overshoot_does_not_reverse_before_stand_settle():
    gate = make_gate()
    first = gate.update(math.radians(12.0), 0.0)
    assert first.direction == 1.0
    committed = gate.update(math.radians(-3.0), 0.40)
    assert committed.mode == "turn"
    assert committed.direction == 1.0
    assert gate.update(math.radians(-3.0), 0.60).mode == "turn"
    assert gate.update(math.radians(-3.0), 0.66).mode == "settle"


def test_large_overshoot_stands_before_short_reverse_correction():
    gate = make_gate()
    gate.update(math.radians(20.0), 0.0)
    decision = gate.update(math.radians(-25.0), 0.70)
    assert decision.mode == "settle"
    assert gate.completion_started_at is None
    assert gate.update(math.radians(-20.0), 1.20).mode == "settle"
    assert gate.update(math.radians(-18.0), 1.51).mode == "forward"
    correction = gate.update(math.radians(-18.0), 1.53)
    assert correction.mode == "turn"
    assert correction.direction == -1.0


def test_final_yaw_profile_never_continues_the_long_way_after_zero_crossing():
    gate = TurnExecutionGate(
        start_threshold_rad=math.radians(8.0),
        stop_threshold_rad=math.radians(5.7),
        minimum_turn_time_s=0.35,
        settle_time_s=0.60,
        completion_hold_time_s=0.06,
    )
    assert gate.update(math.radians(12.0), 0.0).direction == 1.0
    assert gate.update(math.radians(-11.0), 0.36).mode == "settle"
    assert gate.update(math.radians(-11.0), 0.97).mode == "forward"
    reverse = gate.update(math.radians(-11.0), 0.99)
    assert reverse.mode == "turn"
    assert reverse.direction == -1.0


def test_single_imu_deadband_crossing_does_not_complete_turn():
    gate = make_gate()
    gate.update(math.radians(20.0), 0.0)
    assert gate.update(math.radians(4.0), 0.60).mode == "turn"
    assert gate.update(math.radians(7.0), 0.62).mode == "turn"
    assert gate.update(math.radians(4.0), 0.64).mode == "turn"
    assert gate.update(math.radians(4.0), 0.70).mode == "turn"
    assert gate.update(math.radians(4.0), 0.701).mode == "settle"


def test_bounded_turn_gate_allows_only_one_reverse_correction():
    gate = TurnExecutionGate(
        start_threshold_rad=math.radians(15.0),
        stop_threshold_rad=math.radians(8.0),
        minimum_turn_time_s=0.35,
        settle_time_s=0.60,
        completion_hold_time_s=0.06,
        maximum_reversals=1,
    )
    assert gate.update(math.radians(30.0), 0.0).direction == 1.0
    assert gate.update(math.radians(-30.0), 0.36).mode == 'settle'
    assert gate.update(math.radians(-30.0), 0.97).mode == 'forward'
    assert gate.update(math.radians(-30.0), 0.98).direction == -1.0
    assert gate.update(math.radians(30.0), 1.34).mode == 'settle'
    assert gate.update(math.radians(30.0), 1.95).mode == 'forward'
    assert gate.update(math.radians(30.0), 1.96).mode == 'failed'
