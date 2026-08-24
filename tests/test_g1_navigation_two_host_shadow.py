import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "g1_navigation_two_host_shadow.py"
SPEC = importlib.util.spec_from_file_location("g1_two_host", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_parse_environment_preserves_values_with_equals():
    result = MODULE.parse_environment(
        "DISPLAY=:1\nDBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus=a\n"
    )
    assert result["DISPLAY"] == ":1"
    assert result["DBUS_SESSION_BUS_ADDRESS"].endswith("bus=a")


def test_safety_violations_accepts_locked_shadow_state():
    summary = {
        "readiness": {
            "emergency_stop": True,
            "auto_enable": False,
            "nonzero_cmd_vel_while_locked_count": 0,
            "cmd_vel_publisher_count": 1,
            "own_protected_output_publishers": [],
        }
    }
    assert MODULE.safety_violations(summary) == []


def test_safety_violations_fail_closed_on_every_motion_risk():
    summary = {
        "readiness": {
            "emergency_stop": False,
            "auto_enable": True,
            "nonzero_cmd_vel_while_locked_count": 1,
            "cmd_vel_publisher_count": 2,
            "own_protected_output_publishers": [{"topic": "/g1pilot/goal"}],
        }
    }
    assert set(MODULE.safety_violations(summary)) == {
        "emergency_stop_not_asserted",
        "auto_enable_not_false",
        "nonzero_cmd_vel_observed_while_locked",
        "multiple_cmd_vel_publishers",
        "shadow_bridge_has_protected_output_publisher",
    }


def test_terminal2_contract_has_no_control_adapter():
    assert MODULE.TERMINAL_2_ARGS == (
        "use_sensor_bridge:=true",
        "use_slam:=false",
        "use_rviz:=false",
        "use_operator_console:=true",
        "require_operator:=true",
    )
    assert "token" not in " ".join(MODULE.TERMINAL_2_ARGS).lower()


def test_source_does_not_start_forbidden_components_or_publish_motion():
    source = MODULE_PATH.read_text(encoding="utf-8")
    start_methods = source[source.index("    def start_terminal1"):]
    assert "run_token_navigation_adapter.sh " not in start_methods
    assert "run_nx_sonic_navigation.sh " not in start_methods
    assert "g1_deploy_onnx_ref " not in start_methods
    assert "ros2 topic pub" not in source
    assert "create_publisher" not in source
    assert "g1_deploy_onnx_ref" in MODULE.FORBIDDEN_NAV_PATTERNS


def test_terminal1_logging_has_no_cleanup_visible_tee_child(tmp_path):
    args = SimpleNamespace(
        nav_user="nav",
        nav_host="192.0.2.10",
        nav_ssh_key=str(tmp_path / "key"),
        nx_user="dev",
        nx_host="192.0.2.11",
        remote_root="/srv/navigation-runtime",
        output_dir=str(tmp_path / "out"),
    )
    orchestrator = MODULE.TwoHostShadowOrchestrator(args)
    command = orchestrator.terminal1_remote_command()
    assert "exec >>" in command
    assert "tee" not in command
    assert "> >(" not in command


def test_local_shadow_sources_ros_before_enabling_nounset():
    source = (ROOT / "tools" / "run_g1_navigation_shadow.sh").read_text(
        encoding="utf-8"
    )
    assert source.index("source /opt/ros/humble/setup.bash") < source.index("set -u")


def test_shadow_startup_failure_is_reported_with_log_tail():
    source = MODULE_PATH.read_text(encoding="utf-8")
    method = source[
        source.index("    def wait_for_shadow_ready"):source.index(
            "    def assert_forbidden_components_absent"
        )
    ]
    assert 'log_path = self.output_dir / "shadow_bridge.log"' in method
    assert ".splitlines()[-80:]" in method


def test_remote_preflight_fingerprints_latest_navigation_contract():
    source = MODULE_PATH.read_text(encoding="utf-8")
    method = source[
        source.index("    def preflight_checks"):source.index(
            "    def start_terminal1"
        )
    ]
    assert "/g1pilot/navigation_state" in method
    assert "FORWARD_SLOW_CAUTION" in method
    assert "TURN_SETTLE" in method
    assert "map_replan_near_robot_ignore_distance_m" in method
    assert "latch_turn_variant" in method
    assert "scripts/check_source_sync.py" in method
    assert "navigation_source_sync_passed" in method
    assert "['git', 'status', '--porcelain=v1']" in method
    assert "navigation_runtime_contract" in method
