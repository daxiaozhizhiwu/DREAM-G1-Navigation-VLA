from __future__ import annotations

import importlib.util
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
MODULE_PATH = TOOLS / "g1_navigation_active_bridge.py"
SPEC = importlib.util.spec_from_file_location("g1_navigation_active_bridge", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakePublisher:
    def __init__(self, topic_name: str):
        self.topic_name = topic_name
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FakeNode:
    class Clock:
        class Now:
            @staticmethod
            def to_msg():
                return SimpleNamespace(sec=1, nanosec=2)

        @staticmethod
        def now():
            return FakeNode.Clock.Now()

    @staticmethod
    def get_clock():
        return FakeNode.Clock()


def install_fake_ros_messages(monkeypatch):
    class PoseStamped:
        def __init__(self):
            self.header = SimpleNamespace(stamp=None, frame_id="")
            self.pose = SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0),
            )

    class Bool:
        def __init__(self, data=False):
            self.data = bool(data)

    geometry = types.ModuleType("geometry_msgs")
    geometry_msg = types.ModuleType("geometry_msgs.msg")
    geometry_msg.PoseStamped = PoseStamped
    geometry.msg = geometry_msg
    std = types.ModuleType("std_msgs")
    std_msg = types.ModuleType("std_msgs.msg")
    std_msg.Bool = Bool
    std.msg = std_msg
    monkeypatch.setitem(sys.modules, "geometry_msgs", geometry)
    monkeypatch.setitem(sys.modules, "geometry_msgs.msg", geometry_msg)
    monkeypatch.setitem(sys.modules, "std_msgs", std)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", std_msg)


def make_backend(*, path_timeout=1.0, result_guard=0.0, goal_timeout=10.0):
    goal_pub = FakePublisher("/g1pilot/goal")
    cancel_pub = FakePublisher("/g1pilot/cancel")
    audit = []
    backend = MODULE.RosGoalBackend(
        node=FakeNode(),
        goal_publisher=goal_pub,
        cancel_publisher=cancel_pub,
        readiness=lambda: {"ok": True},
        validate=lambda _goal: {"ok": True, "reasons": []},
        audit=audit.append,
        path_accept_timeout_sec=path_timeout,
        goal_result_guard_sec=result_guard,
        goal_timeout_sec=goal_timeout,
    )
    return backend, goal_pub, cancel_pub, audit


def goal():
    return MODULE.NavigationGoal(
        command_id="inspection:table_1:r2",
        task_id="table_1",
        x=1.25,
        y=-0.40,
        yaw=0.50,
        frame_id="map",
        map_session_id="session_active_test",
        source="inspection",
        revision=2,
    )


def test_real_backend_requires_matching_path_before_goal_reached(monkeypatch):
    install_fake_ros_messages(monkeypatch)
    backend, goal_pub, cancel_pub, audit = make_backend()
    results = []
    assert backend.start(goal(), lambda *items: results.append(items))
    assert len(goal_pub.messages) == 1
    message = goal_pub.messages[0]
    assert message.header.frame_id == "map"
    assert message.pose.position.x == 1.25
    backend.observe_goal_reached()
    assert results == []
    backend.observe_path(frame_id="odom", points=[(1.25, -0.40)])
    backend.observe_goal_reached()
    assert results == []
    backend.observe_path(frame_id="map", points=[(0.0, 0.0), (1.25, -0.40)])
    backend.observe_goal_reached()
    assert results[0][0] == "SUCCEEDED"
    assert cancel_pub.messages == []
    assert any(item["event"] == "navigation_path_accepted" for item in audit)


def test_real_backend_ignores_stale_path_and_early_goal_result(monkeypatch):
    install_fake_ros_messages(monkeypatch)
    backend, _goal_pub, _cancel_pub, audit = make_backend(result_guard=0.02)
    results = []
    assert backend.start(goal(), lambda *items: results.append(items))
    backend.observe_path(
        frame_id="map",
        points=[(0.0, 0.0), (1.25, -0.40)],
        header_stamp_sec=0.5,
    )
    backend.observe_goal_reached()
    assert results == []
    backend.observe_path(
        frame_id="map",
        points=[(0.0, 0.0), (1.25, -0.40)],
        header_stamp_sec=1.1,
    )
    backend.observe_goal_reached()
    assert results == []
    time.sleep(0.025)
    backend.observe_goal_reached()
    assert results[0][0] == "SUCCEEDED"
    assert any(item["event"] == "stale_navigation_path_ignored" for item in audit)
    assert any(item["event"] == "early_goal_reached_ignored" for item in audit)


def test_real_backend_watchdog_cancels_goal_without_path(monkeypatch):
    install_fake_ros_messages(monkeypatch)
    backend, _goal_pub, cancel_pub, _audit = make_backend(
        path_timeout=0.01, goal_timeout=1.0
    )
    results = []
    assert backend.start(goal(), lambda *items: results.append(items))
    time.sleep(0.02)
    backend.watchdog()
    assert results[0][0] == "ABORTED"
    assert len(cancel_pub.messages) == 1
    assert cancel_pub.messages[0].data is True


def test_stable_inspection_hold_cancels_planner_and_completes_goal(monkeypatch):
    install_fake_ros_messages(monkeypatch)
    backend, _goal_pub, cancel_pub, audit = make_backend()
    results = []
    assert backend.start(goal(), lambda *items: results.append(items))
    assert backend.complete_at_inspection_hold(
        {
            "hold_position_required": True,
            "phase": "arrival_stable_capture_pending",
            "target_object": {"object_id": "table_001"},
        }
    )
    assert len(cancel_pub.messages) == 1
    assert cancel_pub.messages[0].data is True
    assert results[0][0] == "SUCCEEDED"
    assert results[0][2]["completion_source"] == (
        "stable_map_pose_inspection_hold"
    )
    assert backend.active_snapshot() is None
    assert any(
        item["event"] == "navigation_inspection_hold_cancel_published"
        for item in audit
    )


def test_active_bridge_never_owns_velocity_or_operator_enable():
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert '"/g1pilot/goal"' in source
    assert '"/g1pilot/cancel"' in source
    assert '"/g1pilot/emergency_stop_request"' in source
    assert "self.goal_publisher = self.node.create_publisher" in source
    assert "self.cancel_publisher = self.node.create_publisher" in source
    assert "self.estop_request_publisher = self.node.create_publisher" in source
    assert "self.cmd_vel_publisher" not in source
    assert "self.auto_enable_publisher" not in source
    assert '"cmd_vel_publisher_created": False' in source
    assert '"auto_enable_publisher_created": False' in source


def test_navigation_state_is_observed_but_not_a_readiness_heartbeat():
    source = (TOOLS / "g1_navigation_shadow_bridge.py").read_text(
        encoding="utf-8"
    )
    assert 'default="/g1pilot/navigation_state"' in source
    assert 'String,\n                args.navigation_state_topic' in source
    readiness = source[
        source.index("    def readiness(self)"):source.index(
            "    def _validate_goal", source.index("    def readiness(self)")
        )
    ]
    assert '"navigation_state": navigation_state' in readiness
    assert 'for required in ("map", "pose", "scan", "emergency_stop", "auto_enable")' in readiness
    assert "navigation_state_missing_or_stale" not in readiness


def test_inspection_completion_requires_hold_then_release(tmp_path):
    hold_path = tmp_path / "inspection_hold_latest.json"
    node = object.__new__(MODULE.G1NavigationActiveNode)
    node.args = SimpleNamespace(
        inspection_hold_file=str(hold_path),
        inspection_hold_start_timeout_sec=20.0,
    )
    node._inspection_hold_last = {}
    node._inspection_completion_pending = {
        "command_id": "inspection:table_1:r2",
        "started_mono": time.monotonic(),
        "hold_seen": False,
    }
    node._fatal_interlock_reason = ""
    events = []
    node._audit_event = lambda event, **payload: events.append((event, payload))

    assert node._refresh_inspection_hold() == {}
    assert node._inspection_completion_pending is not None
    hold_path.write_text(
        '{"hold_position_required":true,"phase":"recognition_and_graph_materialization"}',
        encoding="utf-8",
    )
    assert node._refresh_inspection_hold()["hold_position_required"] is True
    assert node._inspection_completion_pending["hold_seen"] is True
    hold_path.write_text(
        '{"hold_position_required":false,"phase":"released"}',
        encoding="utf-8",
    )
    assert node._refresh_inspection_hold()["hold_position_required"] is False
    assert node._inspection_completion_pending is None
    assert any(event == "inspection_completion_handshake_released" for event, _ in events)


def test_queue_accepts_only_matching_active_inspection_hold():
    source = MODULE_PATH.read_text(encoding="utf-8")
    queue_tick = source[
        source.index("    def _queue_tick"):source.index("    def summary")
    ]
    assert 'arbiter_active.get("source") == "inspection"' in queue_tick
    assert "hold_target_id == active_target_id" in queue_tick
    assert "self.backend.complete_at_inspection_hold" in queue_tick


def test_two_host_active_starts_all_four_terminals_and_stops_motion_first():
    source = (TOOLS / "g1_navigation_two_host_active.py").read_text(encoding="utf-8")
    assert "def start_terminal3" in source
    assert "run_token_navigation_adapter.sh start" in source
    assert "DEFAULT_NAV_PYTHON" in source
    assert "import numpy, rclpy, zmq" in source
    assert "remote_terminal3_tail" in source
    assert "_redact_terminal1_interactive_input" in source
    assert "interactive input hidden; use terminal 1" in source
    assert "def start_terminal4" in source
    assert "run_nx_sonic_navigation.sh" in source
    assert "def request_remote_estop" in source
    assert "请在本窗口盲输 NX dev 的 sudo 密码" in source
    cleanup = source[source.index("    def cleanup"):source.index("    def write_summary")]
    assert cleanup.index("self.request_remote_estop()") < cleanup.index(
        "self.stop_remote_token_adapter()"
    )
    assert cleanup.index("self.stop_remote_token_adapter()") < cleanup.index(
        "self.stop_remote_sonic_controller()"
    )
    assert cleanup.index("self.stop_remote_sonic_controller()") < cleanup.index(
        "self._stop_managed_safely(self.terminal2"
    )


def test_two_host_shutdown_reports_unconfirmed_control_processes():
    source = (TOOLS / "g1_navigation_two_host_active.py").read_text(
        encoding="utf-8"
    )
    assert "software_estop_unconfirmed" in source
    assert "remote_token_stop_unconfirmed" in source
    assert "remote_sonic_stop_unconfirmed" in source
    assert '"shutdown_faults": self.shutdown_faults' in source


def test_complete_active_opens_dispatch_only_after_every_readiness_gate():
    source = (TOOLS / "g1_complete_active_twin.py").read_text(encoding="utf-8")
    run = source[source.index("    def run(self)"):source.index("\n\ndef main")]
    assert run.index("self.wait_navigation_ready()") < run.index(
        "self.start_semantic_mapping()"
    )
    assert run.index("self.wait_full_stack_ready()") < run.index(
        "self.enable_autonomous_dispatch()"
    )
    assert run.index("self.enable_autonomous_dispatch()") < run.index(
        "self.wait_operator_motion_enable()"
    )
    assert '"INSPECTION_HOLD_FILE"' in source
    cleanup = source[source.index("    def cleanup"):source.index("    def write_summary")]
    assert cleanup.index("self.navigation,") < cleanup.index(
        "stop_process(self.semantic"
    )
    assert "self.args.navigation_shutdown_budget_sec" in cleanup


def test_complete_active_launcher_prompts_for_key_without_shell_history_leak():
    source = (TOOLS / "run_g1_complete_active_twin.sh").read_text(
        encoding="utf-8"
    )
    assert '[[ "${ENABLE_FINE_INSPECTION:-1}" == 1' in source
    assert 'read -rsp "DashScope API Key' in source
    assert "export DASHSCOPE_API_KEY" in source
    assert "DASHSCOPE_API_KEY:?" not in source
    assert "check_g1_teleop_isolation.py" in source
    assert source.index("check_g1_teleop_isolation.py") < source.index(
        'read -rsp "DashScope API Key'
    )


def test_direction_record_fingerprint_covers_latest_navigation_control_sources():
    source = (TOOLS / "g1_navigation_two_host_active.py").read_text(
        encoding="utf-8"
    )
    preflight = source[
        source.index("    def preflight_checks"):source.index(
            "    def start_terminal1"
        )
    ]
    for path in (
        "navigation/turn_execution_gate.py",
        "g1pilot/operator_console.py",
        "navigation/token_remote.py",
        "scripts/real_navigation_estop.sh",
        "scripts/check_source_sync.py",
    ):
        assert path in preflight


def test_active_dry_run_does_not_require_a_false_physical_motion_ack():
    python_source = (TOOLS / "g1_navigation_two_host_active.py").read_text(
        encoding="utf-8"
    )
    assert "not self.args.dry_run and self.args.real_control_ack" in python_source
    shell_source = (TOOLS / "run_g1_navigation_two_host_active.sh").read_text(
        encoding="utf-8"
    )
    assert 'if [[ "${DRY_RUN:-0}" != 1 ]]' in shell_source
    assert '--real-control-ack "${SONIC_REAL_CONTROL_ACK:-}"' in shell_source
