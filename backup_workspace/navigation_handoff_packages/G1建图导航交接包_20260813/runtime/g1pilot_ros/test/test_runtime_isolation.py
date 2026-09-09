import importlib.util
import re
import subprocess
from pathlib import Path

from launch import LaunchContext
from launch_ros.actions import Node


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _load_navigation_launch():
    path = PACKAGE_ROOT / "launch" / "navigation_sonic.launch.py"
    spec = importlib.util.spec_from_file_location("navigation_sonic_launch", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def test_mapping_mode_disables_autonomous_navigation_nodes():
    nodes = {}
    for action in _load_navigation_launch().entities:
        if not isinstance(action, Node):
            continue
        executable = "".join(str(part) for part in action.node_executable)
        if executable in {"dijkstra_planner", "nav2point"}:
            nodes[executable] = action

    assert set(nodes) == {"dijkstra_planner", "nav2point"}
    mapping = LaunchContext()
    mapping.launch_configurations["enable_navigation"] = "false"
    navigation = LaunchContext()
    navigation.launch_configurations["enable_navigation"] = "true"
    assert all(not node.condition.evaluate(mapping) for node in nodes.values())
    assert all(node.condition.evaluate(navigation) for node in nodes.values())


def test_terminal_predictive_stop_parameters_are_declared_on_only_nav2point():
    source = (
        PACKAGE_ROOT / "launch" / "navigation_sonic.launch.py"
    ).read_text()
    required = {
        "terminal_control_enabled",
        "terminal_entry_distance",
        "terminal_heading_freeze_distance",
        "forward_normal_tail_distance",
        "forward_slow_tail_distance",
        "terminal_command_latency_sec",
        "terminal_localization_margin",
        "terminal_velocity_timeout",
        "terminal_settle_sec",
        "maximum_terminal_attempts",
        "maximum_terminal_duration",
        "minimum_reliable_token_displacement",
        "minimum_terminal_straight_distance",
        "maximum_terminal_tail_deviation",
        "terminal_hard_failure_margin",
    }
    for parameter in required:
        assert f"'{parameter}'" in source
    assert source.count("'cmd_vel_topic': '/g1pilot/cmd_vel'") == 1
    assert "'forward_slow_tail_distance': 0.07" in source
    assert "'maximum_terminal_attempts': 2" in source


def test_nx_perception_shell_and_embedded_python_are_syntactically_valid():
    script = PACKAGE_ROOT / "scripts" / "run_nx_perception.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    source = script.read_text()
    starts = len(re.findall(r"<<'PY'", source))
    blocks = re.findall(r"<<'PY'\s*&?\n(.*?)\nPY\n", source, flags=re.S)
    assert len(blocks) == starts
    for index, block in enumerate(blocks, 1):
        compile(block, f"run_nx_perception.inline.{index}.py", "exec")


def test_nx_perception_owns_one_session_and_never_kills_sonic():
    source = (
        PACKAGE_ROOT / "scripts" / "run_nx_perception.sh"
    ).read_text()
    assert "flock -n 8" in source
    assert "refuse_existing_sonic_controller" in source
    assert 'kill -KILL "${sonic_pids[@]}"' not in source


def test_mapping_perception_preserves_only_acknowledged_stable_control():
    source = (
        PACKAGE_ROOT / "scripts" / "run_nx_perception.sh"
    ).read_text()
    assert 'NX_PERCEPTION_PRESERVE_CONTROL="${' in source
    assert "SONIC_POSE_STABLE" in source
    assert "[mapping preserve-control] preserving port 5556" in source
    assert "[NX perception] preserving active SONIC controller" in source
    assert "Real Token publisher is not running" in source
    assert source.index('if [[ "$NX_PERCEPTION_MODE" == "mapping" ]]') < source.index(
        'bash "$CLEANUP_SCRIPT" --execute'
    )


def test_navigation_perception_can_preserve_acknowledged_pose_without_cleanup():
    source = (
        PACKAGE_ROOT / "scripts" / "run_nx_perception.sh"
    ).read_text()
    navigation = source[source.index("else\n  if [[ -n \"$NX_PERCEPTION_SENSOR_ONLY\""):
                        source.index('echo "Connecting to ${NX_USER}@${NX_HOST}."')]
    assert 'NX_PERCEPTION_PRESERVE_CONTROL" == "NAVIGATION_POSE_STABLE"' in navigation
    assert "[navigation preserve-control] preserving port 5556" in navigation
    assert navigation.index('[[ -z "$NX_PERCEPTION_PRESERVE_CONTROL" ]]') < navigation.index(
        'bash "$CLEANUP_SCRIPT" --execute')


def test_terminal_two_requires_an_explicit_navigation_mode():
    source = (
        PACKAGE_ROOT / "scripts" / "run_sonic_rviz.sh"
    ).read_text()
    assert 'if [[ -z "$ENABLE_NAVIGATION_MODE" ]]' in source
    assert "Refusing ambiguous terminal 2 mode." in source


def test_sonic_launcher_tracks_the_real_detached_process():
    source = (
        PACKAGE_ROOT / "scripts" / "run_nx_sonic_navigation.sh"
    ).read_text()
    assert "scan_live_pids()" in source
    assert "recover_log_pointer()" in source
    assert 'setsid --fork "${command[@]}"' in source
    assert '\npid=$!\n' not in source
    assert 'REMOTE_WORKSTATION_HOST="${WORKSTATION_HOST:-' in source
    assert '"$ACTION" "$REMOTE_WORKSTATION_HOST" "$SONIC_CHECKPOINT"' in source
    assert "ssh_opts=(-T " in source
    assert "ssh_tty" not in source
    assert "--persistent-controller" in source
    assert "NX binary does not contain persistent-controller support" in source
