import pytest

from g1pilot.navigation.operator_interlock import OperatorInterlock


def test_starts_stopped():
    gate = OperatorInterlock(require_enable=True, heartbeat_timeout_s=0.5)
    assert not gate.motion_allowed(0.0)
    assert gate.reason(0.0) == "EMERGENCY_STOP"


def test_release_and_fresh_heartbeat_allows_motion():
    gate = OperatorInterlock(require_enable=True, heartbeat_timeout_s=0.5)
    gate.update_emergency_stop(False)
    gate.update_enable(True, 1.0)
    assert gate.motion_allowed(1.49)
    assert gate.reason(1.49) == "ARMED"


def test_stale_heartbeat_stops_motion():
    gate = OperatorInterlock(require_enable=True, heartbeat_timeout_s=0.5)
    gate.update_emergency_stop(False)
    gate.update_enable(True, 1.0)
    assert not gate.motion_allowed(1.51)
    assert gate.reason(1.51) == "HEARTBEAT_TIMEOUT"


def test_emergency_stop_overrides_fresh_enable():
    gate = OperatorInterlock(require_enable=True, heartbeat_timeout_s=0.5)
    gate.update_emergency_stop(False)
    gate.update_enable(True, 1.0)
    gate.update_emergency_stop(True)
    assert not gate.motion_allowed(1.1)


def test_unguarded_mode_still_honors_emergency_stop():
    gate = OperatorInterlock(require_enable=False, heartbeat_timeout_s=0.5)
    gate.update_emergency_stop(False)
    assert gate.motion_allowed(100.0)
    assert gate.reason(100.0) == "UNGUARDED"


def test_timeout_must_be_positive():
    with pytest.raises(ValueError):
        OperatorInterlock(require_enable=True, heartbeat_timeout_s=0.0)
