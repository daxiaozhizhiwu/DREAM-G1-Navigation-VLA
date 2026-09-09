import math
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from rclpy.clock import Clock
from std_msgs.msg import Bool


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = Path(
    "/home/fq/BJHYZJ_FQ/navigation_handoff_packages/"
    "G1建图导航交接包_20260813/supplements/"
    "external_navigation_interface_from_194_20260813"
)
sys.path.insert(0, str(EXTERNAL))

from g1_external_navigation import gateway as gateway_module  # noqa: E402

import importlib.util  # noqa: E402


def load_web_module():
    path = ROOT / "tools/g1_hybrid_localization_web_view.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class MatchedRecordingPublisher(RecordingPublisher):
    def __init__(self, subscriptions=0):
        super().__init__()
        self.subscriptions = subscriptions

    def get_subscription_count(self):
        return self.subscriptions


class Logger:
    def __init__(self):
        self.errors = []

    def error(self, message):
        self.errors.append(message)

    def info(self, _message):
        pass


def make_confidence_gateway(*, confidence, localization_valid):
    gateway = object.__new__(gateway_module.MapLocalizationGateway)
    gateway.geometry = object()
    gateway.map_message = object()
    gateway.mode = "fixed_relocalization"
    gateway.map_id = "map-id"
    gateway.global_pose = object()
    gateway.last_global_pose_time = 10.0
    gateway.pose_timeout = 0.5
    gateway.confidence = confidence
    gateway.last_confidence_time = 10.0
    gateway.confidence_timeout = 0.5
    gateway.confidence_threshold = 0.65
    gateway.confidence_exit_threshold = 0.60
    gateway.localization_valid = localization_valid
    return gateway


def test_confidence_hysteresis_requires_entry_but_tolerates_walking_dip():
    gateway = make_confidence_gateway(
        confidence=0.631, localization_valid=False
    )
    valid, reason = gateway._localization_inputs_valid(10.1)
    assert not valid
    assert "< 0.650" in reason

    gateway.localization_valid = True
    valid, reason = gateway._localization_inputs_valid(10.1)
    assert valid
    assert reason == "fixed-map global relocalization valid"

    gateway.confidence = 0.59
    valid, reason = gateway._localization_inputs_valid(10.1)
    assert not valid
    assert "< 0.600" in reason


def make_timer_gateway(reason):
    gateway = object.__new__(gateway_module.MapLocalizationGateway)
    gateway.localization_valid = True
    gateway.localization_candidate_since = None
    gateway.localization_loss_since = None
    gateway.localization_loss_hold_time = 0.75
    gateway.reason = "valid"
    gateway.ready = True
    gateway.mode = "fixed_relocalization"
    gateway.global_pose = object()
    gateway._localization_inputs_valid = lambda _now: (False, reason)
    gateway._publish_global_pose = lambda _pose: None
    gateway._operator_allows_motion = lambda _now: (True, "operator enabled")
    gateway._publish_status = lambda _now: None
    gateway.cancel_reasons = []
    gateway._cancel_active_goal = gateway.cancel_reasons.append
    return gateway


def test_confidence_loss_is_debounced_for_075_seconds(monkeypatch):
    gateway = make_timer_gateway("localization confidence 0.590 < 0.600")
    clock = {"now": 10.0}
    monkeypatch.setattr(
        gateway_module.time, "monotonic", lambda: clock["now"]
    )

    gateway._on_timer()
    assert gateway.localization_valid
    assert gateway.cancel_reasons == []

    clock["now"] = 10.74
    gateway._on_timer()
    assert gateway.localization_valid
    assert gateway.cancel_reasons == []

    clock["now"] = 10.76
    gateway._on_timer()
    assert not gateway.localization_valid
    assert gateway.cancel_reasons


def test_pose_staleness_still_fails_immediately(monkeypatch):
    gateway = make_timer_gateway("global pose stale (0.501s)")
    monkeypatch.setattr(gateway_module.time, "monotonic", lambda: 20.0)
    gateway._on_timer()
    assert not gateway.localization_valid
    assert gateway.cancel_reasons


def make_web_interlock(module):
    view = object.__new__(module.LocalizationView)
    view.args = SimpleNamespace(
        operator_control=True,
        no_progress_timeout_sec=10.0,
        goal_timeout_sec=180.0,
        goal_progress_min_m=0.05,
        goal_yaw_tolerance_deg=15.0,
        terminal_adjustment_no_progress_timeout_sec=35.0,
        terminal_adjustment_radius_m=0.40,
    )
    view.lock = threading.RLock()
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.token_adapter_ready = lambda: (True, "ready")
    view.localization_approved = True
    view.navigation_armed = True
    view.token_adapter_status = {}
    view.gateway_ready = True
    view.gateway_status = {}
    view.goal_in_flight = True
    view.goal_dispatched_monotonic = 1.0
    view.goal_last_progress_time = 1.0
    view.goal_current_distance_m = 0.8
    view.goal_best_distance_m = 0.8
    view.navigation_task_state = "navigating"
    view.navigation_state = "FORWARD_NORMAL"
    view.navigation_abort_reason = ""
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.cancel_pub = RecordingPublisher()
    view._logger = Logger()
    view.get_logger = lambda: view._logger
    return view


def test_ten_second_no_progress_watchdog_locks_and_cancels(monkeypatch):
    module = load_web_module()
    view = make_web_interlock(module)
    monkeypatch.setattr(module.time, "monotonic", lambda: 11.01)

    view.publish_operator_interlock()

    assert view.navigation_task_state == "stalled"
    assert not view.navigation_armed
    assert not view.goal_in_flight
    assert view.cancel_pub.messages[-1].data is True
    assert view.emergency_stop_pub.messages[-1].data is True


def test_turn_in_place_heading_improvement_counts_as_progress():
    module = load_web_module()
    view = make_web_interlock(module)
    view.args.goal_heading_progress_min_deg = 2.0
    view.accepted_pose = (0.0, 0.0, math.radians(30.0))
    view.shadow_goal = (2.0, 0.0, 0.0)
    view.shadow_path = [(0.0, 0.0), (0.5, 0.0), (2.0, 0.0)]
    view.shadow_plan = {"motion_mode": "forward_path"}
    view.navigation_state = "TURN_IN_PLACE"
    view.goal_progress_navigation_state = "TURN_IN_PLACE"
    view.goal_best_heading_error_rad = math.radians(30.0)
    view.goal_current_heading_error_rad = math.radians(30.0)
    view.goal_best_distance_m = 2.0
    view.goal_current_distance_m = 2.0
    view.goal_last_progress_time = 1.0

    view.accepted_pose = (0.0, 0.0, math.radians(26.0))
    view._update_goal_progress(5.0)

    assert view.goal_last_progress_time == 5.0
    assert view.goal_current_distance_m == 2.0
    assert math.degrees(view.goal_current_heading_error_rad) == pytest.approx(26.0)


def test_turning_away_from_path_does_not_refresh_progress():
    module = load_web_module()
    view = make_web_interlock(module)
    view.args.goal_heading_progress_min_deg = 2.0
    view.accepted_pose = (0.0, 0.0, math.radians(30.0))
    view.shadow_goal = (2.0, 0.0, 0.0)
    view.shadow_path = [(0.0, 0.0), (0.5, 0.0), (2.0, 0.0)]
    view.shadow_plan = {"motion_mode": "forward_path"}
    view.navigation_state = "TURN_IN_PLACE"
    view.goal_progress_navigation_state = "TURN_IN_PLACE"
    view.goal_best_heading_error_rad = math.radians(30.0)
    view.goal_current_heading_error_rad = math.radians(30.0)
    view.goal_best_distance_m = 2.0
    view.goal_current_distance_m = 2.0
    view.goal_last_progress_time = 1.0

    view.accepted_pose = (0.0, 0.0, math.radians(34.0))
    view._update_goal_progress(5.0)

    assert view.goal_last_progress_time == 1.0
    assert math.degrees(view.goal_current_heading_error_rad) == pytest.approx(34.0)


def test_terminal_pose_adjustment_gets_bounded_extra_time(monkeypatch):
    module = load_web_module()
    view = make_web_interlock(module)
    view.goal_best_distance_m = 0.03
    view.goal_current_distance_m = 0.14
    view.navigation_state = "ALIGN_FINAL_YAW"
    monkeypatch.setattr(module.time, "monotonic", lambda: 20.0)

    view.publish_operator_interlock()

    assert view.navigation_armed
    assert view.goal_in_flight
    assert not view.cancel_pub.messages


def test_terminal_pose_adjustment_still_has_hard_timeout(monkeypatch):
    module = load_web_module()
    view = make_web_interlock(module)
    view.goal_best_distance_m = 0.03
    view.goal_current_distance_m = 0.14
    view.navigation_state = "ALIGN_FINAL_YAW"
    monkeypatch.setattr(module.time, "monotonic", lambda: 36.01)

    view.publish_operator_interlock()

    assert view.navigation_task_state == "terminal_adjustment_stalled"
    assert not view.navigation_armed
    assert not view.goal_in_flight
    assert view.cancel_pub.messages[-1].data is True


def test_goal_timeout_is_distinct_and_fail_closed(monkeypatch):
    module = load_web_module()
    view = make_web_interlock(module)
    view.args.goal_timeout_sec = 30.0
    view.goal_last_progress_time = 30.9
    monkeypatch.setattr(module.time, "monotonic", lambda: 31.01)

    view.publish_operator_interlock()

    assert view.navigation_task_state == "timed_out"
    assert "goal timeout" in view.navigation_abort_reason
    assert not view.navigation_armed
    assert not view.goal_in_flight
    assert view.cancel_pub.messages[-1].data is True
    assert view.emergency_stop_pub.messages[-1].data is True


def test_gateway_rejection_is_visible_as_navigation_abort(monkeypatch):
    module = load_web_module()
    view = make_web_interlock(module)
    view.gateway_ready = False
    view.gateway_status = {
        "reason": "localization confidence 0.590 < 0.600"
    }
    view.goal_last_progress_time = 20.0
    monkeypatch.setattr(module.time, "monotonic", lambda: 21.0)

    view.publish_operator_interlock()

    assert view.navigation_task_state == "aborted"
    assert "confidence" in view.navigation_abort_reason
    assert view.cancel_pub.messages[-1].data is True


def test_token_input_loss_aborts_immediately_before_no_progress_timeout(
    monkeypatch,
):
    module = load_web_module()
    view = make_web_interlock(module)
    view.token_adapter_ready = lambda: (
        False,
        "Token adapter input is not ready: odom stale",
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: 2.0)

    view.publish_operator_interlock()

    assert view.navigation_task_state == "aborted"
    assert not view.navigation_armed
    assert not view.goal_in_flight
    assert "odom stale" in view.navigation_abort_reason
    assert view.cancel_pub.messages[-1].data is True
    assert view.emergency_stop_pub.messages[-1].data is True


def test_execute_ready_timeout_revokes_arm_and_asserts_estop():
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        operator_control=True,
        gateway_ready_wait_sec=0.02,
    )
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.token_adapter_ready = lambda: (False, "Token odom is stale")
    view.localization_approved = True
    view.navigation_armed = True
    view.gateway_ready = False
    view.gateway_status = {"reason": "gateway startup pending"}
    view.shadow_goal = (1.0, 2.0, 0.0)
    view.shadow_plan = {
        "localization_committed": True,
        "map_sha256": "digest",
        "path_length_m": 1.0,
        "final_orientation_required": True,
        "reviewed_queue": True,
    }
    view.map = {"pgm_sha256": "digest", "frame_id": "map"}
    view.cancel_pub = RecordingPublisher()
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()

    with pytest.raises(ValueError, match="did not become ready"):
        view.execute_shadow_goal()

    assert not view.navigation_armed
    assert not view.goal_in_flight
    assert view.navigation_task_state == "ready_timeout"
    assert view.reviewed_queue_state == "blocked"
    assert view.cancel_pub.messages[-1].data is True
    assert view.operator_enable_pub.messages[-1].data is False
    assert view.emergency_stop_pub.messages[-1].data is True


def test_pose_goal_does_not_claim_success_when_yaw_is_outside_tolerance():
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(goal_yaw_tolerance_deg=15.0)
    view.goal_in_flight = True
    view.shadow_goal = (1.0, 2.0, 0.0)
    view.accepted_pose = (1.0, 2.0, math.radians(30.0))
    view.shadow_plan = {"final_orientation_required": True}
    view.navigation_armed = True
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.cancel_pub = RecordingPublisher()
    view._logger = Logger()
    view.get_logger = lambda: view._logger

    view.on_goal_reached(Bool(data=True))

    assert view.goal_position_reached
    assert not view.goal_reached
    assert view.navigation_task_state == "position_reached_yaw_incomplete"
    assert view.goal_final_yaw_error_deg == pytest.approx(30.0)
    assert view.emergency_stop_pub.messages[-1].data is True


def test_reviewed_queue_previews_table1_after_table2_arrival():
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(goal_yaw_tolerance_deg=15.0)
    view.goal_in_flight = True
    view.shadow_goal = (1.0, 2.0, 0.0)
    view.accepted_pose = (1.0, 2.0, 0.0)
    view.shadow_plan = {
        "final_orientation_required": True,
        "reviewed_queue": True,
        "reviewed_queue_index": 0,
        "reviewed_object_id": "table_2",
        "viewpoint_id": "table_2::navigation_fixed_01",
    }
    view.reviewed_queue = [
        {"object_id": "table_2"},
        {"object_id": "table_1"},
    ]
    view.reviewed_queue_history = []
    view.reviewed_queue_state = "navigating"
    view.last_completed_reviewed_goal = None
    view.navigation_armed = True
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.cancel_pub = RecordingPublisher()
    planned = []

    def plan(index):
        planned.append(index)
        return {"reviewed_object_id": "table_1"}

    view.plan_reviewed_queue_goal = plan
    view._logger = Logger()
    view.get_logger = lambda: view._logger

    view.on_goal_reached(Bool(data=True))

    assert planned == [1]
    assert view.reviewed_queue_history[-1]["object_id"] == "table_2"
    assert view.last_completed_reviewed_goal["object_id"] == "table_2"
    assert not view.navigation_armed
    assert view.navigation_task_state == "previewed"


def test_reviewed_queue_waits_for_new_matching_fine_inspection_event(tmp_path):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(goal_yaw_tolerance_deg=15.0)
    view.goal_in_flight = True
    view.shadow_goal = (1.0, 2.0, 0.0)
    view.accepted_pose = (1.0, 2.0, 0.0)
    view.shadow_plan = {
        "final_orientation_required": True,
        "reviewed_queue": True,
        "reviewed_queue_index": 0,
        "reviewed_object_id": "table_2",
        "viewpoint_id": "table_2::navigation_fixed_01",
    }
    view.map = {"frame_id": "map", "pgm_sha256": "map-digest"}
    view.reviewed_queue = [
        {"object_id": "table_2"},
        {"object_id": "table_1"},
    ]
    view.reviewed_queue_index = 0
    view.reviewed_queue_history = []
    view.reviewed_queue_state = "navigating"
    view.last_completed_reviewed_goal = None
    view.navigation_armed = True
    view.navigation_task_state = "navigating"
    view.navigation_abort_reason = ""
    view.require_inspection_completion = True
    view.inspection_goal_path = tmp_path / "navigation_goal_latest.json"
    view.inspection_nav_map_path = tmp_path / "nav_map_latest.json"
    view.inspection_history_path = (
        tmp_path / "fine_grained_inspection_history.jsonl"
    )
    view.inspection_hold_path = tmp_path / "inspection_hold_latest.json"
    view.inspection_status_path = (
        tmp_path / "fine_grained_inspection_status.json"
    )
    view.inspection_gate_state = "idle"
    view.inspection_pending_object_id = ""
    view.inspection_count_before_arrival = 0
    view.inspection_trigger_wall_time = None
    view.inspection_completion_wall_time = None
    view.inspection_hold_status = {}
    view.inspection_status = {}
    view.inspection_error = ""
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.cancel_pub = RecordingPublisher()
    planned = []

    def plan(index):
        planned.append(index)
        view.reviewed_queue_index = index
        return {"reviewed_object_id": "table_1"}

    view.plan_reviewed_queue_goal = plan
    view._logger = Logger()
    view.get_logger = lambda: view._logger

    view.on_goal_reached(Bool(data=True))

    assert planned == []
    assert view.inspection_pending_object_id == "table_2"
    assert view.navigation_task_state == "inspection_hold"
    assert view.reviewed_queue_state == "waiting_inspection"
    assert json.loads(view.inspection_goal_path.read_text())["target_object"][
        "object_id"
    ] == "table_2"
    assert json.loads(view.inspection_nav_map_path.read_text())["robot_xyt"] == [
        1.0,
        2.0,
        0.0,
    ]

    # A terminal no-object record is auditable but must not unlock a queue
    # that explicitly requires successful fine-object/6D materialization.
    view.inspection_history_path.write_text(
        json.dumps(
            {
                "event": "inspection_completed_no_fine_objects",
                "target_object_id": "table_2",
            }
        )
        + "\n"
    )
    view.refresh_inspection_gate()
    assert planned == []

    with view.inspection_history_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "event": "inspection_completed",
                    "target_object_id": "table_1",
                }
            )
            + "\n"
        )
    view.refresh_inspection_gate()
    assert planned == []

    with view.inspection_history_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "event": "inspection_completed",
                    "target_object_id": "table_2",
                }
            )
            + "\n"
        )
    view.refresh_inspection_gate()
    assert planned == []
    assert view.inspection_pending_object_id == ""
    assert not view.navigation_armed
    assert view.navigation_task_state == "waiting_operator_confirmation"
    assert view.reviewed_queue_state == "waiting_operator_confirmation"


def test_pre_dispatch_transient_cloud_staleness_has_bounded_grace(monkeypatch):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(pre_dispatch_input_stale_grace_sec=1.0)
    view.localization_approved = True
    view.navigation_armed = True
    view.goal_in_flight = False
    view.pre_dispatch_input_stale_since_monotonic = 0.0
    view.pre_dispatch_input_stale_reason = ""
    view.pre_dispatch_input_stale_grace_active = False
    view.localization_ready_for_operator = lambda: (
        False,
        "cloud_input_age_sec is stale: 0.55",
    )
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    ready, _reason, grace = view.localization_ready_for_interlock()
    assert ready is True and grace is True
    clock["now"] = 10.8
    ready, _reason, grace = view.localization_ready_for_interlock()
    assert ready is True and grace is True
    clock["now"] = 11.1
    ready, _reason, grace = view.localization_ready_for_interlock()
    assert ready is False and grace is False
    assert module.LocalizationView.transient_input_stale_reason(
        "accepted pose is stale: 0.57"
    )
    assert module.LocalizationView.transient_input_stale_reason(
        "localization gates failed: ['sensor_fresh']"
    )


def test_inflight_navigation_never_receives_input_stale_grace(monkeypatch):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(pre_dispatch_input_stale_grace_sec=1.0)
    view.localization_approved = True
    view.navigation_armed = True
    view.goal_in_flight = True
    view.pre_dispatch_input_stale_since_monotonic = 0.0
    view.pre_dispatch_input_stale_reason = ""
    view.pre_dispatch_input_stale_grace_active = False
    view.localization_ready_for_operator = lambda: (
        False,
        "cloud_input_age_sec is stale: 0.51",
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: 20.0)

    ready, _reason, grace = view.localization_ready_for_interlock()
    assert ready is False and grace is False


def test_sustained_predispatch_staleness_disarms_but_retains_approval(
    monkeypatch,
):
    module = load_web_module()
    view = make_web_interlock(module)
    view.args.pre_dispatch_input_stale_grace_sec = 2.0
    view.goal_in_flight = False
    view.pre_dispatch_input_stale_since_monotonic = 10.0
    view.pre_dispatch_input_stale_reason = ""
    view.pre_dispatch_input_stale_grace_active = True
    view.localization_ready_for_operator = lambda: (
        False,
        "accepted pose is stale: 2.10",
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: 12.1)

    view.publish_operator_interlock()

    assert view.localization_approved is True
    assert view.navigation_armed is False
    assert view.navigation_task_state == "waiting_localization_input_recovery"
    assert view.emergency_stop_pub.messages[-1].data is True


def test_operator_can_auditably_continue_after_arrival_without_fake_completion(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        operator_control=True,
        relay_transition_settle_sec=1.5,
        relay_transition_ready_timeout_sec=15.0,
    )
    view.require_inspection_completion = True
    view.inspection_operator_decisions_path = tmp_path / "operator_queue_decisions.jsonl"
    view.inspection_hold_path = tmp_path / "inspection_hold_latest.json"
    view.inspection_pending_object_id = "table_2"
    view.inspection_gate_state = "waiting_for_inspection"
    view.inspection_error = ""
    view.inspection_operator_continue_count = 0
    view.reviewed_queue = [
        {"object_id": "table_2", "task_type": "inspection"},
        {"object_id": "relay_1", "task_type": "relay"},
        {"object_id": "table_1", "task_type": "inspection"},
    ]
    view.reviewed_queue_index = 0
    view.reviewed_queue_state = "waiting_inspection"
    view.reviewed_queue_history = [
        {"object_id": "table_2", "inspection_required": True}
    ]
    view.goal_in_flight = False
    view.navigation_armed = False
    view.goal_reached = True
    view.navigation_task_state = "inspection_hold"
    view.navigation_abort_reason = ""
    view.map = {"pgm_sha256": "digest"}
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.localization_approved = True
    view.automatic_relay_transition_index = None
    view.automatic_relay_transition_ready_monotonic = 0.0
    view.automatic_relay_transition_deadline_monotonic = 0.0
    view.automatic_relay_transition_source = ""
    planned = []

    def plan(index):
        planned.append(index)
        view.reviewed_queue_index = index
        return {"goal_xyt": [2.0, 3.0, 0.0], "reviewed_object_id": "relay_1"}

    view.plan_reviewed_queue_goal = plan
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    result = view.continue_reviewed_queue_by_operator(
        "CONFIRM_CONTINUE_TO_NEXT_VIEWPOINT"
    )

    assert result["operator_continue"] is True
    assert result["fresh_arm_required"] is False
    assert result["automatic_dispatch_scheduled"] is True
    assert planned == [1]
    assert view.automatic_relay_transition_index == 1
    assert view.navigation_task_state == "automatic_transition_settle"
    assert view.reviewed_queue_history[0]["inspection_event"] == (
        "operator_continue_without_inspection_completion"
    )
    decision = json.loads(view.inspection_operator_decisions_path.read_text())
    assert decision["event"] == "operator_continue_to_next_navigation"
    assert decision["fine_inspection_claimed_complete"] is False


def test_operator_continue_refuses_active_inspection_hold(tmp_path):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(operator_control=True)
    view.require_inspection_completion = True
    view.inspection_operator_decisions_path = tmp_path / "operator_queue_decisions.jsonl"
    view.inspection_hold_path = tmp_path / "inspection_hold_latest.json"
    view.inspection_hold_path.write_text(
        json.dumps(
            {
                "hold_position_required": True,
                "phase": "recognition_and_graph_materialization",
            }
        )
    )
    view.inspection_pending_object_id = "table_2"
    view.reviewed_queue_index = 0
    view.goal_in_flight = False
    view.navigation_armed = False
    view.goal_reached = True

    with pytest.raises(ValueError, match="stationary hold"):
        view.continue_reviewed_queue_by_operator(
            "CONFIRM_CONTINUE_TO_NEXT_VIEWPOINT"
        )
    assert not view.inspection_operator_decisions_path.exists()


def test_automatic_relocalization_reseeds_then_requires_review(monkeypatch):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        operator_control=True,
        enable_reviewed_queue=True,
        recovery_seed_delay_sec=1.0,
        recovery_retry_sec=12.0,
        recovery_maximum_attempts=3,
        recovery_stable_sec=2.0,
    )
    view.auto_relocalization_recovery = True
    view.recovery_state = "idle"
    view.recovery_reason = ""
    view.recovery_seed_pose = None
    view.recovery_started_monotonic = 0.0
    view.recovery_last_attempt_monotonic = 0.0
    view.recovery_ready_since_monotonic = 0.0
    view.recovery_attempts = 0
    view.recovery_history = []
    view.interrupted_navigation_task = None
    view.shadow_goal = (1.0, 2.0, 0.2)
    view.shadow_plan = {
        "map_sha256": "digest",
        "reviewed_queue": True,
        "reviewed_queue_index": 0,
        "reviewed_object_id": "table_2",
        "goal_xyt": [1.0, 2.0, 0.2],
    }
    view.accepted_pose = (0.4, 0.5, 0.1)
    view.map = {"frame_id": "map", "pgm_sha256": "digest"}
    view.status = {
        "initialized": True,
        "failed_gates": ["score"],
        "odom_input_age_sec": 0.01,
        "cloud_input_age_sec": 0.01,
    }
    view.reviewed_queue_state = "navigating"
    view.navigation_task_state = "navigating"
    view.navigation_armed = True
    view.initial_pose_pub = RecordingPublisher()
    view.get_clock = lambda: Clock()
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    assert view.begin_localization_recovery("confidence below threshold")
    clock["now"] = 11.1
    view.advance_localization_recovery(False)
    assert view.recovery_attempts == 1
    assert len(view.initial_pose_pub.messages) == 3
    assert view.initial_pose_pub.messages[-1].pose.pose.position.x == pytest.approx(0.4)
    assert view.navigation_task_state == "relocalizing"

    clock["now"] = 20.0
    view.advance_localization_recovery(True)
    clock["now"] = 22.1
    view.advance_localization_recovery(True)
    assert view.recovery_state == "recovered_review_required"
    assert view.navigation_task_state == "relocalization_recovered_review_required"

    planned = []

    def plan(index):
        planned.append(index)
        return {"goal_xyt": [1.0, 2.0, 0.2], "reviewed_object_id": "table_2"}

    view.plan_reviewed_queue_goal = plan
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.localization_approved = False
    result = view.approve_localization()
    assert planned == [0]
    assert result["recovered_interrupted_goal"]["reviewed_object_id"] == "table_2"
    assert view.recovery_state == "idle"
    assert view.navigation_armed is False


def test_agent_goal_recovery_preserves_command_identity():
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.map = {"pgm_sha256": "map-sha"}
    view.interrupted_navigation_task = {
        "goal_xyt": [1.0, 2.0, 0.3],
        "plan": {
            "map_sha256": "map-sha",
            "final_orientation_required": True,
            "agent_command": True,
            "agent_command_id": "nav-table2-command",
            "agent_task_id": "reception-task",
            "agent_target_id": "table_2",
            "agent_leg_index": 1,
            "agent_prearmed_by_operator": False,
            "motion_mode": "forward_path",
            "inspection_required": False,
        },
    }
    view.recovery_state = "recovered_review_required"
    view.recovery_reason = "old"
    view.recovery_seed_pose = (0.0, 0.0, 0.0)
    view.recovery_ready_since_monotonic = 1.0
    view.recovery_history = []
    view.navigation_armed = True
    view.navigation_task_state = "relocalization_recovered_review_required"
    captured = {}

    def plan(goal, *, require_final_orientation, metadata):
        captured.update(metadata)
        return {
            "goal_xyt": list(goal),
            "final_orientation_required": require_final_orientation,
            **metadata,
        }

    view._plan_world_goal = plan
    result = view.restore_interrupted_navigation_after_review()

    assert result["recovered_interrupted_goal"] is True
    assert result["agent_command_id"] == "nav-table2-command"
    assert result["agent_task_id"] == "reception-task"
    assert result["agent_target_id"] == "table_2"
    assert result["agent_leg_index"] == 1
    assert result["motion_mode"] == "forward_path"
    assert view.interrupted_navigation_task is None
    assert view.navigation_armed is False


def test_current_accepted_pose_can_replace_one_reviewed_viewpoint(tmp_path):
    module = load_web_module()
    source = ROOT / "configs/navigation/g1_reviewed_inspection_viewpoints.yaml"
    viewpoints = tmp_path / "g1_reviewed_inspection_viewpoints.yaml"
    viewpoints.write_bytes(source.read_bytes())
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        operator_control=True,
        object_id="table_2",
        robot_radius_m=0.15,
    )
    view.output_dir = tmp_path / "web"
    view.output_dir.mkdir()
    view.viewpoints_path = viewpoints
    view.viewpoint_update_history_dir = tmp_path / "viewpoint_history"
    view.viewpoint_recording_enabled = True
    view.last_viewpoint_update = None
    view.map = module.load_fixed_map(
        ROOT / "configs/navigation/active_fixed_map/active_map.yaml", "map"
    )
    view.reviewed_queue, _digest = module.load_reviewed_queue(
        viewpoints, ["table_2", "table_1"]
    )
    view.review = {"viewpoint": view.reviewed_queue[0]["goal_xyt"]}
    view.accepted_pose = tuple(view.reviewed_queue[0]["goal_xyt"])
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.navigation_armed = False
    view.goal_in_flight = False
    view.gateway_status = {
        "emergency_stopped": True,
        "localization_valid": True,
        "confidence": 0.66,
    }
    view.token_adapter_status = {"emergency_stop": True}
    view.inspection_hold_status = {}
    view.status = {"score": 0.66, "inlier_ratio": 0.7, "coverage": 0.9}
    view.shadow_goal = (9.0, 9.0, 0.0)
    view.shadow_path = [(9.0, 9.0)]
    view.shadow_plan = {"reviewed_object_id": "table_2"}
    view.goal_reached = False
    view.goal_position_reached = False
    view.navigation_task_state = "locked"
    view.reviewed_queue_state = "waiting_localization"
    view.navigation_abort_reason = ""

    result = view.record_current_pose_as_viewpoint(
        "table_1", "CONFIRM_RECORD_CURRENT_ACCEPTED_POSE"
    )

    assert result["recorded"] is True
    assert result["object_id"] == "table_1"
    document = yaml.safe_load(viewpoints.read_text())
    assert len(document["viewpoints"]["table_1"]) == 1
    saved = document["viewpoints"]["table_1"][0]
    assert saved["navigation_goal_xyt"] == pytest.approx(
        view.accepted_pose
    )
    assert saved["source"] == (
        "operator_recorded_from_live_accepted_localization"
    )
    assert list(view.viewpoint_update_history_dir.glob("*.yaml"))
    assert (view.output_dir / "viewpoint_updates.jsonl").is_file()
    assert view.shadow_plan is None
    assert view.navigation_task_state == "viewpoint_recorded_locked"
    assert not view.navigation_armed


@pytest.mark.parametrize("orientation_required", [False, True])
def test_goal_mode_controls_whether_final_orientation_is_published(
    orientation_required,
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(operator_control=True)
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.token_adapter_ready = lambda: (True, "ready")
    view.localization_approved = True
    view.navigation_armed = True
    view.gateway_ready = True
    view.shadow_goal = (1.0, 2.0, math.pi / 2.0)
    view.shadow_plan = {
        "localization_committed": True,
        "map_sha256": "digest",
        "path_length_m": 1.0,
        "final_orientation_required": orientation_required,
    }
    view.map = {"pgm_sha256": "digest", "frame_id": "map"}
    view.accepted_pose = (0.0, 0.0, 0.0)
    view.operator_goal_pub = RecordingPublisher()
    view.navigation_motion_mode_pub = RecordingPublisher()
    view.get_clock = lambda: Clock()

    view.execute_shadow_goal()

    assert [message.data for message in view.navigation_motion_mode_pub.messages] == [
        "forward_path",
        "forward_path",
        "forward_path",
    ]

    orientation = view.operator_goal_pub.messages[-1].pose.orientation
    if orientation_required:
        assert orientation.w == pytest.approx(math.cos(math.pi / 4.0))
        assert orientation.z == pytest.approx(math.sin(math.pi / 4.0))
    else:
        assert (
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        ) == (0.0, 0.0, 0.0, 0.0)


def test_reviewed_relay_transition_dispatches_after_settle_without_manual_arm(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        operator_control=True,
        relay_transition_settle_sec=1.5,
        relay_transition_ready_timeout_sec=15.0,
        gateway_ready_wait_sec=0.2,
    )
    view.reviewed_queue = [
        {"object_id": "relay_1"},
        {"object_id": "relay_2"},
        {"object_id": "table_1"},
    ]
    view.inspection_pending_object_id = ""
    view.inspection_motion_lock = lambda: (False, "")
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.token_adapter_ready = lambda: (True, "ready")
    view.localization_approved = True
    view.navigation_armed = False
    view.gateway_ready = True
    view.gateway_status = {}
    view.goal_in_flight = False
    view.shadow_goal = (3.0, 4.0, 0.0)
    view.shadow_plan = {
        "localization_committed": True,
        "map_sha256": "digest",
        "path_length_m": 2.0,
        "final_orientation_required": False,
        "reviewed_queue": True,
        "reviewed_queue_index": 2,
        "reviewed_object_id": "table_1",
    }
    view.map = {"pgm_sha256": "digest", "frame_id": "map"}
    view.accepted_pose = (1.0, 2.0, 0.0)
    view.output_dir = tmp_path
    view.operator_goal_pub = RecordingPublisher()
    view.cancel_pub = RecordingPublisher()
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.get_clock = lambda: Clock()
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    view.schedule_automatic_relay_transition(2, source="relay_2")
    view.advance_automatic_relay_transition()
    assert view.operator_goal_pub.messages == []
    assert view.navigation_task_state == "automatic_transition_settle"

    clock["now"] = 11.6
    view.advance_automatic_relay_transition()
    assert view.navigation_armed is True
    assert view.navigation_task_state == (
        "automatic_transition_armed_waiting_ready"
    )
    assert view.operator_goal_pub.messages == []

    clock["now"] = 11.7
    view.advance_automatic_relay_transition()

    assert len(view.operator_goal_pub.messages) == 1
    assert view.goal_in_flight is True
    assert view.navigation_armed is True
    assert view.reviewed_queue_state == "navigating"
    assert view.shadow_plan["automatic_relay_transition"] is True
    audit = json.loads(
        (tmp_path / "automatic_relay_transitions.jsonl").read_text().strip()
    )
    assert audit["source"] == "relay_2"
    assert audit["target"] == "table_1"


def test_automatic_relay_transition_never_bypasses_failed_safety_gate(
    monkeypatch,
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        relay_transition_settle_sec=0.5,
        relay_transition_ready_timeout_sec=2.0,
    )
    view.reviewed_queue = [{"object_id": "relay_2"}]
    view.inspection_pending_object_id = ""
    view.inspection_motion_lock = lambda: (False, "")
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.token_adapter_ready = lambda: (False, "Token odom stale")
    view.localization_approved = True
    view.navigation_armed = False
    view.gateway_ready = True
    view.gateway_status = {}
    view.goal_in_flight = False
    view.shadow_plan = {"reviewed_queue_index": 0}
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    view.schedule_automatic_relay_transition(0, source="relay_1")
    clock["now"] = 10.6
    view.advance_automatic_relay_transition()
    assert view.navigation_task_state == (
        "automatic_transition_armed_waiting_ready"
    )
    assert view.navigation_armed is True

    clock["now"] = 10.7
    view.advance_automatic_relay_transition()
    assert view.navigation_task_state == "automatic_transition_waiting_ready"
    assert view.navigation_armed is True

    clock["now"] = 12.6
    view.advance_automatic_relay_transition()
    assert view.navigation_task_state == "automatic_transition_blocked"
    assert "Token odom stale" in view.navigation_abort_reason
    assert view.navigation_armed is False


def test_automatic_relay_transition_arms_before_gateway_ready_to_break_estop_cycle(
    monkeypatch,
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        relay_transition_settle_sec=0.5,
        relay_transition_ready_timeout_sec=2.0,
    )
    view.reviewed_queue = [{"object_id": "relay_2"}]
    view.inspection_pending_object_id = ""
    view.inspection_motion_lock = lambda: (False, "")
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.token_adapter_ready = lambda: (
        False,
        "Token adapter input is not ready: emergency_stop=true",
    )
    view.localization_approved = True
    view.navigation_armed = False
    view.gateway_ready = False
    view.gateway_status = {
        "reason": "local software emergency stop is active"
    }
    view.goal_in_flight = False
    view.shadow_plan = {"reviewed_queue_index": 0}
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    view.schedule_automatic_relay_transition(0, source="relay_1")
    clock["now"] = 10.6
    view.advance_automatic_relay_transition()

    assert view.navigation_armed is True
    assert view.navigation_task_state == (
        "automatic_transition_armed_waiting_ready"
    )
    assert "waiting for Gateway and Token" in view.navigation_abort_reason


def make_safe_recovery_view(module, tmp_path):
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        enable_reviewed_queue=True,
        relay_transition_settle_sec=1.5,
        relay_transition_ready_timeout_sec=45.0,
    )
    view.reviewed_queue = [
        {"object_id": "table_2"},
        {"object_id": "relay_1"},
        {"object_id": "relay_2"},
        {"object_id": "table_1"},
    ]
    view.reviewed_queue_start_at = ""
    view.reviewed_queue_index = 1
    view.reviewed_queue_state = "blocked"
    view.reviewed_queue_history = []
    view.last_completed_reviewed_goal = None
    view.reviewed_queue_progress_path = tmp_path / "progress.jsonl"
    view.inspection_history_path = None
    view.inspection_operator_decisions_path = None
    view.inspection_pending_object_id = ""
    view.inspection_motion_lock = lambda: (False, "")
    view.localization_ready_for_operator = lambda: (True, "ready")
    view.localization_approved = False
    view.navigation_armed = False
    view.goal_in_flight = False
    view.vla_handoff_enabled = True
    view.vla_handoff_state = "navigation_released"
    view.interrupted_navigation_task = {"old": True}
    view.auto_relocalization_recovery = True
    view.recovery_state = "recovered_review_required"
    view.recovery_reason = "old failure"
    view.recovery_seed_pose = (1.0, 2.0, 0.0)
    view.recovery_ready_since_monotonic = 1.0
    view.automatic_relay_transition_index = None
    view.automatic_relay_transition_ready_monotonic = 0.0
    view.automatic_relay_transition_deadline_monotonic = 0.0
    view.automatic_relay_transition_source = ""
    view.cancel_pub = RecordingPublisher()
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.output_dir = tmp_path
    planned = []

    def plan(index):
        planned.append(index)
        view.reviewed_queue_index = index
        view.shadow_plan = {
            "reviewed_queue": True,
            "reviewed_queue_index": index,
            "reviewed_object_id": view.reviewed_queue[index]["object_id"],
            "goal_xyt": [float(index), 0.0, 0.0],
        }
        view.shadow_goal = (float(index), 0.0, 0.0)
        return dict(view.shadow_plan)

    view.plan_reviewed_queue_goal = plan
    view._planned_indices = planned
    return view


def test_operator_safe_recovery_rebuilds_first_unfinished_leg_without_sonic_restart(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = make_safe_recovery_view(module, tmp_path)
    monkeypatch.setattr(
        module,
        "reviewed_queue_completed_prefix",
        lambda *_args, **_kwargs: [
            {"object_id": "table_2"},
            {"object_id": "relay_1"},
        ],
    )

    result = view.recover_current_reviewed_leg(
        "CONFIRM_REVIEW_LOCALIZATION_AND_RESUME_CURRENT_LEG"
    )

    assert result["safe_recovery_scheduled"] is True
    assert result["target"] == "relay_2"
    assert result["sonic_kept_running"] is True
    assert result["nx_controller_kept_running"] is True
    assert view._planned_indices == [2]
    assert view.localization_approved is True
    assert view.navigation_armed is False
    assert view.automatic_relay_transition_index == 2
    assert view.automatic_relay_transition_source == "operator_safe_recover"
    assert view.navigation_task_state == "automatic_transition_settle"
    assert view.cancel_pub.messages[-1].data is True
    assert view.operator_enable_pub.messages[-1].data is False
    assert view.emergency_stop_pub.messages[-1].data is True
    audit = json.loads(
        (tmp_path / "manual_recovery_events.jsonl").read_text().strip()
    )
    assert audit["sonic_process_changed"] is False
    assert audit["nx_controller_changed"] is False


def test_operator_safe_recovery_never_bypasses_active_vla_handoff(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = make_safe_recovery_view(module, tmp_path)
    view.vla_handoff_state = "waiting_grasp_done"
    monkeypatch.setattr(
        module, "reviewed_queue_completed_prefix", lambda *_args, **_kwargs: []
    )

    with pytest.raises(ValueError, match="VLA still owns"):
        view.recover_current_reviewed_leg(
            "CONFIRM_REVIEW_LOCALIZATION_AND_RESUME_CURRENT_LEG"
        )

    assert view._planned_indices == []
    assert view.automatic_relay_transition_index is None


def test_operator_safe_recovery_waits_for_transient_localization_freshness(
    monkeypatch,
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        relay_transition_settle_sec=0.5,
        relay_transition_ready_timeout_sec=45.0,
    )
    view.reviewed_queue = [{"object_id": "relay_2"}]
    view.inspection_pending_object_id = ""
    view.inspection_motion_lock = lambda: (False, "")
    view.localization_ready_for_operator = lambda: (
        False,
        "odom_input_age_sec is stale: 0.55",
    )
    view.localization_approved = True
    view.navigation_armed = False
    view.gateway_ready = False
    view.gateway_status = {}
    view.goal_in_flight = False
    view.shadow_plan = {"reviewed_queue_index": 0}
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    view.schedule_automatic_relay_transition(
        0, source="operator_safe_recover"
    )
    clock["now"] = 10.6
    view.advance_automatic_relay_transition()

    assert view.automatic_relay_transition_index == 0
    assert view.navigation_task_state == "automatic_transition_waiting_ready"
    assert view.navigation_armed is False
    assert "waiting for fresh localization" in view.navigation_abort_reason


def make_vla_handoff_view(module, tmp_path):
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        vla_nav_done_topic="/nav_done",
        vla_grasp_done_topic="/grasp_done",
        vla_navigation_port_ready_topic="/vla/navigation_port_ready",
        vla_subscriber_wait_timeout_sec=30.0,
        vla_grasp_timeout_sec=600.0,
        vla_port_ready_timeout_sec=30.0,
    )
    view.map = {"pgm_sha256": "digest"}
    view.vla_event_audit_path = tmp_path / "vla_handoff_events.jsonl"
    view.vla_handoff_enabled = True
    view.vla_handoff_state = "idle"
    view.vla_target_object_id = ""
    view.vla_nav_done_pending_monotonic = 0.0
    view.vla_nav_done_published_monotonic = 0.0
    view.vla_nav_done_published_wall_time = None
    view.vla_nav_done_publish_count = 0
    view.vla_grasp_done_received_wall_time = None
    view.vla_grasp_done_received_monotonic = 0.0
    view.vla_grasp_done_ignored_count = 0
    view.vla_navigation_port_ready = False
    view.vla_navigation_port_ready_wall_time = None
    view.vla_handoff_after_navigation_only = False
    view.vla_failure_reason = ""
    view.vla_nav_done_pub = MatchedRecordingPublisher(0)
    view.goal_in_flight = False
    view.navigation_armed = False
    view.inspection_pending_object_id = ""
    view.inspection_hold_status = {"hold_position_required": False}
    view.reviewed_queue_state = "waiting_inspection"
    view.navigation_task_state = "inspection_hold"
    view.navigation_abort_reason = ""
    return view


def test_vla_handoff_publishes_only_after_subscriber_and_accepts_one_fresh_success(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = make_vla_handoff_view(module, tmp_path)
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])

    view.begin_vla_handoff("table_2")
    view.advance_vla_handoff()
    assert view.vla_nav_done_pub.messages == []
    assert view.vla_handoff_state == "waiting_nav_done_subscriber"

    view.vla_nav_done_pub.subscriptions = 1
    clock["now"] = 10.5
    view.advance_vla_handoff()
    assert len(view.vla_nav_done_pub.messages) == 3
    assert all(message.data for message in view.vla_nav_done_pub.messages)
    assert view.vla_handoff_state == "waiting_grasp_done"

    released = []
    view.release_table2_to_relay_chain = lambda *, source: released.append(source) or {
        "released": True
    }
    view.on_vla_grasp_done(Bool(data=True))
    assert released == []
    assert view.navigation_task_state == "waiting_vla_navigation_port_ready"
    view.on_vla_navigation_port_ready(Bool(data=True))
    view.on_vla_grasp_done(Bool(data=True))
    assert released == ["vla_grasp_done"]
    assert view.vla_grasp_done_ignored_count == 1
    events = [
        json.loads(line)
        for line in view.vla_event_audit_path.read_text().splitlines()
    ]
    assert [item["event"] for item in events] == [
        "vla_handoff_ready",
        "nav_done_published",
        "grasp_done_received",
        "navigation_port_ready_received",
        "grasp_done_ignored",
    ]


def test_vla_handoff_never_publishes_without_subscriber_and_keeps_manual_path(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = make_vla_handoff_view(module, tmp_path)
    clock = {"now": 20.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    view.begin_vla_handoff("table_2")

    clock["now"] = 50.1
    view.advance_vla_handoff()

    assert view.vla_nav_done_pub.messages == []
    assert view.vla_handoff_state == "subscriber_timeout_manual_available"
    assert view.navigation_task_state == "waiting_operator_or_vla"
    assert "no VLA" in view.vla_failure_reason


def test_vla_success_releases_only_after_navigation_port_is_restored(
    tmp_path, monkeypatch
):
    module = load_web_module()
    view = make_vla_handoff_view(module, tmp_path)
    clock = {"now": 10.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    view.begin_vla_handoff("table_2")
    view.vla_nav_done_pub.subscriptions = 1
    view.advance_vla_handoff()

    released = []
    view.release_table2_to_relay_chain = lambda *, source: released.append(source) or {
        "released": True
    }
    view.on_vla_navigation_port_ready(Bool(data=True))
    assert released == []
    view.on_vla_grasp_done(Bool(data=True))

    assert released == ["vla_grasp_done"]
    assert view.vla_navigation_port_ready is True


def test_navigation_only_vla_mode_hands_off_immediately_after_table2_arrival():
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(goal_yaw_tolerance_deg=15.0)
    view.goal_in_flight = True
    view.shadow_goal = (1.0, 2.0, 0.0)
    view.accepted_pose = (1.0, 2.0, 0.0)
    view.shadow_plan = {
        "final_orientation_required": True,
        "reviewed_queue": True,
        "reviewed_queue_index": 0,
        "reviewed_object_id": "table_2",
        "viewpoint_id": "table_2::navigation_fixed_01",
        "inspection_required": True,
        "reviewed_task_type": "inspection",
    }
    view.reviewed_queue = [
        {"object_id": "table_2"},
        {"object_id": "relay_1"},
    ]
    view.reviewed_queue_history = []
    view.reviewed_queue_state = "navigating"
    view.last_completed_reviewed_goal = None
    view.navigation_armed = True
    view.navigation_task_state = "navigating"
    view.navigation_abort_reason = ""
    view.require_inspection_completion = False
    view.vla_handoff_enabled = True
    view.vla_handoff_after_navigation_only = True
    view.operator_enable_pub = RecordingPublisher()
    view.emergency_stop_pub = RecordingPublisher()
    view.cancel_pub = RecordingPublisher()
    handed_off = []
    view.begin_vla_handoff = lambda object_id: handed_off.append(object_id)
    view.plan_reviewed_queue_goal = lambda index: pytest.fail(
        "relay must not be previewed before the VLA transaction completes"
    )
    view._logger = Logger()
    view.get_logger = lambda: view._logger

    view.on_goal_reached(Bool(data=True))

    assert handed_off == ["table_2"]
    assert view.reviewed_queue_history[-1]["inspection_required"] is False
    assert view.emergency_stop_pub.messages[-1].data is True


def test_vla_early_success_is_ignored_before_this_runs_nav_done(tmp_path):
    module = load_web_module()
    view = make_vla_handoff_view(module, tmp_path)
    released = []
    view.release_table2_to_relay_chain = lambda *, source: released.append(source)

    view.on_vla_grasp_done(Bool(data=True))

    assert released == []
    assert view.vla_grasp_done_ignored_count == 1


def test_manual_release_is_blocked_after_nav_done_while_vla_may_be_grasping(
    tmp_path,
):
    module = load_web_module()
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(operator_control=True)
    view.require_inspection_completion = True
    view.inspection_operator_decisions_path = tmp_path / "decisions.jsonl"
    view.inspection_hold_path = tmp_path / "hold.json"
    view.inspection_pending_object_id = ""
    view.reviewed_queue = [
        {"object_id": "table_2", "task_type": "inspection"},
        {"object_id": "relay_1", "task_type": "relay"},
    ]
    view.reviewed_queue_index = 0
    view.reviewed_queue_state = "waiting_vla_grasp_done"
    view.vla_handoff_state = "waiting_grasp_done"
    view.goal_in_flight = False
    view.navigation_armed = False
    view.goal_reached = True

    with pytest.raises(ValueError, match="only after a reviewed goal"):
        view.continue_reviewed_queue_by_operator(
            "CONFIRM_CONTINUE_TO_NEXT_VIEWPOINT"
        )
