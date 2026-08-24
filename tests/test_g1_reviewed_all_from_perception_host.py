from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from g1_reviewed_navigation_all_from_perception_host import (  # noqa: E402
    stale_terminal1_archive_script,
)
PYTHON_ENTRY = ROOT / "tools" / "g1_reviewed_navigation_all_from_perception_host.py"
SHELL_ENTRY = ROOT / "tools" / "run_g1_reviewed_navigation_all_from_perception_host.sh"


def method(source: str, name: str, next_name: str) -> str:
    start = source.index(f"    def {name}(")
    indented = source.find(f"    def {next_name}(", start + 1)
    top_level = source.find(f"\ndef {next_name}(", start + 1)
    candidates = [item for item in (indented, top_level) if item >= 0]
    return source[start : min(candidates)]


def test_unified_entries_have_valid_syntax() -> None:
    result = subprocess.run(
        ["python3", "-m", "py_compile", str(PYTHON_ENTRY)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_stale_terminal1_archive_command_has_valid_bash_syntax() -> None:
    script = stale_terminal1_archive_script()
    result = subprocess.run(
        ["bash", "-n"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert script.endswith('printf \'__ARCHIVE__=%s\\n\' "$dst"')
    result = subprocess.run(
        ["bash", "-n", str(SHELL_ENTRY)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_unified_live_sequence_keeps_dispatch_last() -> None:
    source = PYTHON_ENTRY.read_text(encoding="utf-8")
    run = method(source, "run_reviewed", "main")
    expected = (
        "self.preflight_checks()",
        "self.replace_stale_terminal2()",
        "self.start_terminal2()",
        "self.wait_route_scan_confirmation()",
        "self.start_complete_stack()",
        "self.wait_complete_stack_ready()",
        "self.start_terminal3()",
        "self.start_terminal4()",
        "self.wait_for_token_pose_ready()",
        "self.validate_direction_for_reviewed_flow()",
        "self.wait_gateway_and_dispatch_confirmation()",
        "self.monitor_reviewed_mission()",
    )
    offsets = [run.index(item) for item in expected]
    assert offsets == sorted(offsets)


def test_dispatch_requires_local_attestation_and_gateway_readiness() -> None:
    source = PYTHON_ENTRY.read_text(encoding="utf-8")
    dispatch = method(
        source,
        "wait_gateway_and_dispatch_confirmation",
        "session_transport_summary_path",
    )
    assert "DISPATCH_DOUBLE_TABLE_MISSION" in source
    assert dispatch.index("input(") < dispatch.index("gateway_ready")
    assert dispatch.index("gateway_ready") < dispatch.index(
        "self.dispatch_enable_file.write_text"
    )
    assert "forbidden_owned_publishers" in dispatch


def test_scoped_stale_terminal2_cleanup_does_not_target_terminal1() -> None:
    source = PYTHON_ENTRY.read_text(encoding="utf-8")
    cleanup = method(source, "replace_stale_terminal2", "verify_existing_terminal1")
    assert "perception_host_navigation.launch.py" in cleanup
    assert "perception_navigation_gateway" in cleanup
    assert "run_nx_perception.sh" not in cleanup
    assert "cleanup_navigation_runtime.sh" not in cleanup
    assert "real_navigation_estop.sh" in cleanup


def test_formal_keepouts_remain_fail_closed() -> None:
    payload = yaml.safe_load(
        (ROOT / "configs/navigation/g1_reviewed_session_keepouts.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert payload["operator_reviewed"] is False
    assert payload["polygons_reviewed_map"] == []


def test_shell_wrapper_owns_remote_start_and_private_dispatch_gate() -> None:
    source = SHELL_ENTRY.read_text(encoding="utf-8")
    assert "g1_reviewed_navigation_all_from_perception_host.py" in source
    assert 'dispatch_file="$OUT/control/double_table_dispatch.enable"' in source
    assert "ssh-agent -s" in source
    assert "ssh-add" in source
    assert "OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY" in source


def test_unreviewed_map_override_is_explicit_and_preserves_other_gates() -> None:
    shell = SHELL_ENTRY.read_text(encoding="utf-8")
    live = (ROOT / "tools/run_g1_reviewed_session_navigation_live.sh").read_text(
        encoding="utf-8"
    )
    python = PYTHON_ENTRY.read_text(encoding="utf-8")
    assert "UNREVIEWED_2D_MAP_WITH_PHYSICAL_ESTOP" in shell
    assert "--allow-unreviewed-2d-map-test" in shell
    assert "--allow-stale-terminal1-restart-test" in shell
    assert "--no-require-reviewed-keepouts" in live
    assert "未知区仍阻塞" in live
    assert "stale_terminal1_map_archive" in python
    assert "cleanup_navigation_runtime.sh --execute" in python
    assert "probe_existing_nx_mapping" in python
    assert "prepare_terminal1_reuse_runtime" in python


def test_reuse_mapping_helpers_have_valid_syntax() -> None:
    for path in (
        ROOT / "tools/g1_reuse_existing_mapping_sudo_wrapper.sh",
        ROOT / "tools/run_g1_reviewed_session_navigation_live.sh",
    ):
        result = subprocess.run(
            ["bash", "-n", str(path)], text=True, capture_output=True, check=False
        )
        assert result.returncode == 0, result.stderr
    result = subprocess.run(
        [
            "python3",
            "-m",
            "py_compile",
            str(ROOT / "tools/prepare_g1_terminal1_reuse_runtime.py"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_existing_mapping_relay_failure_never_falls_back_to_cold_start() -> None:
    source = PYTHON_ENTRY.read_text(encoding="utf-8")
    run = method(source, "run_reviewed", "main")
    preserve = method(
        source,
        "start_terminal1_preserving_existing_mapping",
        "terminal2_remote_command",
    )
    assert "self.start_terminal1_preserving_existing_mapping()" in run
    assert "退回受控冷启动" not in run
    assert "self.reuse_existing_nx_mapping = False" not in preserve
    assert "mapping owners are no longer healthy" in preserve
    assert "non-destructive retries" in preserve


def test_ephemeral_reuse_copy_relaxes_only_global_map_count_gate() -> None:
    source = (
        ROOT / "tools/prepare_g1_terminal1_reuse_runtime.py"
    ).read_text(encoding="utf-8")
    assert '\"cloud\": (60, 1.05)' in source
    assert '\"map\": (6, 2.50)' in source
    assert "map_gate_count != 1" in source


def test_stationary_reset_bridge_is_explicit_and_still_rgbd_verified() -> None:
    selector = (ROOT / "tools/select_g1_relocalization_prior.py").read_text(
        encoding="utf-8"
    )
    stack = (ROOT / "tools/g1_complete_shadow_twin.py").read_text(
        encoding="utf-8"
    )
    mapper = (ROOT / "tools/live_g1_dream_mapping.py").read_text(
        encoding="utf-8"
    )
    assert "--allow-stationary-session-reset-bridge" in selector
    assert "ROBOT_HAS_NOT_MOVED_SINCE_FAST_LIO_SESSION_RESET" in stack
    assert "fresh_rgbd_verification_required" in selector
    assert "stationary_session_reset_lidar_chain_prior" in mapper
    assert "relocalization_structural_observability" in mapper
    assert "floor_dominant_or_camera_occluded" in mapper


def test_big_table_automatic_entry_keeps_safety_and_route_gates() -> None:
    wrapper = (
        ROOT / "tools/run_g1_big_table_navigation_twin.sh"
    ).read_text(encoding="utf-8")
    python = PYTHON_ENTRY.read_text(encoding="utf-8")
    live = (
        ROOT / "tools/run_g1_reviewed_session_navigation_live.sh"
    ).read_text(encoding="utf-8")
    assert "BIG_TABLE_ONE_VIEW_AUTONOMY_WITH_PHYSICAL_ESTOP_READY" in wrapper
    assert "G1_INSPECTION_OBJECT_ORDER=table_1" in wrapper
    assert "G1_TABLE_1_REQUIRED_VIEWS=1" in wrapper
    assert "G1_POST_INSPECTION_HOLD_SEC=10" in wrapper
    assert "operator_state" in python
    assert '{"emergency_stop": False, "auto_enable": True}' in python
    assert "未知区仍阻塞" in live
    assert "--robot-radius-m" in live
    assert "--minimum-view-separation-deg" in live


def test_automatic_mode_skips_only_manual_route_ack() -> None:
    source = PYTHON_ENTRY.read_text(encoding="utf-8")
    run = method(source, "run_reviewed", "main")
    assert "self.acknowledge_automatic_route_contract()" in run
    assert "self.wait_complete_stack_ready()" in run
    assert "self.validate_direction_for_reviewed_flow()" in run
    assert "self.wait_gateway_and_dispatch_confirmation()" in run


def test_fine_inspection_advances_queue_only_after_ten_second_dwell() -> None:
    source = (ROOT / "tools/run_g1_local_inspection.py").read_text(
        encoding="utf-8"
    )
    start = source.index("post_sync_hold_sec =")
    end = source.index("result = {", start)
    stage = source[start:end]
    assert stage.index("time.sleep(post_sync_hold_sec)") < stage.index(
        "inspection_progress ="
    )
    assert stage.index("inspection_progress =") < stage.index("mark_visited(")
