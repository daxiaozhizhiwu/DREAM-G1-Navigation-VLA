from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SOURCES = load(
    "g1_teleop_perception_sources",
    ROOT / "tools" / "g1_teleop_perception_sources.py",
)
COMPLETE = load(
    "g1_complete_teleop_twin",
    ROOT / "tools" / "g1_complete_teleop_twin.py",
)
ISOLATION = load(
    "check_g1_teleop_isolation",
    ROOT / "tools" / "check_g1_teleop_isolation.py",
)


def test_teleop_source_plan_has_no_motion_or_navigation_process() -> None:
    source = (ROOT / "tools" / "g1_teleop_perception_sources.py").read_text(
        encoding="utf-8"
    )
    assert '"motion_publishers": []' in source
    assert '"navigation_components_started": []' in source
    assert "/localization/odom" in source
    assert "/lidar_odometry/pose_fixed" in source
    assert "--project-planar" not in source
    assert 'default="base_footprint"' in source
    for forbidden in (
        "run_token_navigation_adapter.sh",
        "run_nx_sonic_navigation.sh",
        "g1_navigation_two_host",
        "ros2 topic pub",
        "create_publisher(Twist",
    ):
        assert forbidden not in source


def test_remote_pose_relay_is_read_only_and_uses_lidar_domain() -> None:
    rendered = SOURCES.REMOTE_START_POSE
    SOURCES.assert_no_motion_command(rendered)
    assert "ROS_DOMAIN_ID=50" in rendered
    assert "NetworkInterface name=\\\"eth10\\\"" in rendered
    assert "--odom-topic" in rendered
    assert "--timestamp-mode wall" in rendered
    for script in (SOURCES.REMOTE_START_POSE, SOURCES.REMOTE_STOP_POSE):
        syntax = subprocess.run(
            ["bash", "-n"], input=script, text=True, capture_output=True, check=False
        )
        assert syntax.returncode == 0, syntax.stderr


def test_map_nav_export_is_scoped_read_only_and_uses_authoritative_topic() -> None:
    for script in (
        SOURCES.REMOTE_START_MAP_NAV_EXPORT,
        SOURCES.REMOTE_STOP_MAP_NAV_EXPORT,
    ):
        SOURCES.assert_no_motion_command(script)
        syntax = subprocess.run(
            ["bash", "-n"], input=script, text=True, capture_output=True, check=False
        )
        assert syntax.returncode == 0, syntax.stderr
    assert "/g1_occupancy_grid_exporter.py" in SOURCES.REMOTE_START_MAP_NAV_EXPORT
    assert "--map-topic" in SOURCES.REMOTE_START_MAP_NAV_EXPORT
    assert "http.server" in SOURCES.REMOTE_START_MAP_NAV_EXPORT


def test_map_nav_profile_requires_terminal1_and_nav_odom(tmp_path: Path) -> None:
    args = SOURCES.parse_args(
        [
            "--output-dir",
            str(tmp_path / "sources"),
            "--semantic-dir",
            str(tmp_path / "semantic"),
            "--host-ip",
            "192.0.2.10",
            "--map-source-profile",
            "navigation_map_nav",
        ]
    )
    stack = SOURCES.TeleopPerceptionSources(args)
    with mock.patch.object(stack, "capture"):
        with pytest.raises(SOURCES.SourceError, match="allow-navigation-terminal1"):
            stack.preflight()


def test_complete_teleop_terminal1_reuse_selects_map_nav_contract(tmp_path: Path) -> None:
    args = COMPLETE.parse_args(
        ["--output-dir", str(tmp_path / "run"), "--duration-sec", "10"]
    )
    stack = COMPLETE.CompleteTeleopTwin(args)
    stack.output_dir.mkdir(parents=True)
    stack.semantic_dir.mkdir(parents=True)
    with mock.patch.dict(
        COMPLETE.os.environ,
        {"DREAM_HOST_IP": "192.0.2.10", "G1_REUSE_NAVIGATION_TERMINAL1": "1"},
        clear=False,
    ), mock.patch.object(COMPLETE, "start_managed_process") as start:
        start.return_value = mock.Mock(pid=123)
        stack.start_navigation()
    command = start.call_args.args[0]
    assert command[command.index("--map-source-profile") + 1] == "navigation_map_nav"
    assert command[command.index("--source-topic") + 1] == "/localization/odom_nav"


def test_source_readiness_requires_rate_full_pose_frames_and_fresh_map(tmp_path: Path) -> None:
    args = SOURCES.parse_args(
        [
            "--output-dir",
            str(tmp_path / "sources"),
            "--semantic-dir",
            str(tmp_path / "semantic"),
            "--host-ip",
            "192.0.2.10",
        ]
    )
    stack = SOURCES.TeleopPerceptionSources(args)
    stack.output_dir.mkdir()
    stack.semantic_dir.mkdir()
    SOURCES.atomic_json(
        stack.pose_report_path,
        {
            "ready": True,
            "recent_rate_hz": 19.5,
            "latest_receive_age_sec": 0.02,
            "source_frame_id": "map",
            "source_child_frame_id": "torso_link",
            "published_frame_id": "map",
            "published_child_frame_id": "base_footprint",
            "project_planar": False,
        },
    )
    SOURCES.atomic_json(
        stack.semantic_dir / "lidar_nav_map_latest.json",
        {
            "ok": True,
            "pose_valid": True,
            "frame_id": "map",
            "map_topic": "/g1_lidar_slam/map",
            "width": 100,
            "height": 80,
            "resolution_m": 0.05,
        },
    )
    readiness = stack.current_readiness()
    assert readiness["ok"] is True
    assert readiness["map_T_base"]["projection"] == "full_6dof_source_pose_preserved"
    assert readiness["motion_publishers"] == []
    assert readiness["autonomous_navigation_started"] is False


def test_complete_teleop_run_waits_for_full_stack_without_dispatch() -> None:
    source = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    run = source[source.index("    def run(self)") : source.index("\n\ndef main")]
    assert run.index("self.wait_navigation_ready()") < run.index(
        "self.start_semantic_mapping()"
    )
    assert run.index("self.start_fine_inspection()") < run.index(
        "self.wait_full_stack_ready()"
    )
    assert "enable_autonomous_dispatch" not in run
    assert "wait_operator_motion_enable" not in run
    assert "run_g1_navigation_two_host" not in source
    assert '"motion_publishers": []' in source
    assert '"navigation_mode": "disabled_external_manual_teleoperation"' in source
    assert "omnigibson_articulation_floor_alignment" in source
    assert "articulation penetrates the map floor" in source
    assert 'os.environ.get("G1_RELOCALIZATION_ONLY", "0") == "1"' in run
    assert run.index('os.environ.get("G1_RELOCALIZATION_ONLY", "0") == "1"') < run.index(
        "self.start_twin()"
    )


def test_complete_stack_components_own_process_groups() -> None:
    inherited = (ROOT / "tools" / "g1_complete_shadow_twin.py").read_text(
        encoding="utf-8"
    )
    teleop = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    assert 'kwargs["start_new_session"] = True' in inherited
    assert "PR_SET_PDEATHSIG" in inherited
    assert 'libc.prctl(1, int(signal.SIGTERM)' in inherited
    assert "os.getppid() != expected_parent" in inherited
    assert "os.killpg(process_group" in inherited
    assert inherited.count("start_managed_process(") >= 6
    assert "self.navigation = start_managed_process(" in teleop


def test_runtime_camera_wait_fails_when_teleop_source_dies() -> None:
    source = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    method = source[
        source.index("    def wait_runtime_camera_config"):source.index(
            "    def wait_navigation_ready"
        )
    ]
    assert "self.navigation.poll() is not None" in method
    assert "teleop perception sources exited before runtime camera" in method


def test_nvblox_readiness_counts_mesh_payloads_not_subscription_events(
    tmp_path: Path,
) -> None:
    updates = tmp_path / "updates.jsonl"
    updates.write_text(
        "\n".join(
            [
                json.dumps({"message_type": "SUBSCRIPTION_EVENT"}),
                json.dumps({"message_type": "INCREMENTAL", "blocks": 2}),
                "not-json",
                json.dumps({"message_type": "FULL_SNAPSHOT_SUBSCRIPTION", "blocks": 2}),
            ]
        ),
        encoding="utf-8",
    )
    assert COMPLETE.count_nvblox_mesh_updates(updates) == 2


def test_component_exit_reports_semantic_stop_reason_and_upstream_ground_gate(
    tmp_path: Path,
) -> None:
    args = COMPLETE.parse_args(
        ["--output-dir", str(tmp_path / "run"), "--duration-sec", "10"]
    )
    stack = COMPLETE.CompleteTeleopTwin(args)
    stack.semantic_dir.mkdir(parents=True)
    (stack.semantic_dir / "run_summary.json").write_text(
        json.dumps({"stopped_reason": "rgb_depth_sync_timeout:no_odom_within_delta"}),
        encoding="utf-8",
    )
    pose_report = stack.twin_dir / "active_object" / "pose_tf" / "report.json"
    pose_report.parent.mkdir(parents=True)
    pose_report.write_text(
        json.dumps({"ground_consistency_gate": {"terminal_failure": True}}),
        encoding="utf-8",
    )
    stack.semantic = mock.Mock()
    stack.semantic.poll.return_value = 0
    error = stack._process_exit_error()
    assert error is not None
    assert "rgb_depth_sync_timeout:no_odom_within_delta" in error
    assert "map_T_camera ground-consistency gate failed" in error


def test_teleop_session_contract_selects_live_map_pose_without_static_alignment(
    tmp_path: Path,
) -> None:
    args = COMPLETE.parse_args(
        ["--output-dir", str(tmp_path / "run"), "--duration-sec", "10"]
    )
    stack = COMPLETE.CompleteTeleopTwin(args)
    with mock.patch.object(
        COMPLETE.CompleteShadowTwin, "run_preflight", autospec=True
        ) as inherited:
        with mock.patch.dict(
            COMPLETE.os.environ,
            {"FORMAL_ACCEPTANCE": "0", "MAP_REFERENCE_ALIGNMENT": ""},
            clear=False,
        ):
            stack.output_dir.mkdir(parents=True)
            (stack.output_dir / "live_map_session.json").write_text(
                json.dumps({"map_frame_id": "map", "base_frame_id": "base_footprint"}),
                encoding="utf-8",
            )
            stack.run_preflight()
            assert COMPLETE.os.environ["LIVE_MAP_POSE_TOPIC"] == (
                "/dream/teleop/fast_lio_pose_full"
            )
            assert "teleop_faster_lio" in COMPLETE.os.environ["LIVE_MAP_SESSION_SOURCE"]
            assert COMPLETE.os.environ["G1_ARTICULATION_ROOT_FRAME_ID"] == "pelvis"
            assert COMPLETE.os.environ["G1_BASE_TO_ARTICULATION_ROOT_MATRIX"].split()[11] == "0.8"
            assert COMPLETE.os.environ["ALLOW_EMPTY_OBJECT_STREAM"] == "1"
    inherited.assert_called_once_with(stack)


def test_complete_teleop_wrapper_prompts_for_key_and_never_mentions_sonic_ack() -> None:
    source = (ROOT / "tools" / "run_g1_complete_teleop_twin.sh").read_text(
        encoding="utf-8"
    )
    assert 'read -rsp "DashScope API Key' in source
    assert "export DASHSCOPE_API_KEY" in source
    assert "SONIC_REAL_CONTROL_ACK" not in source
    assert "g1_complete_teleop_twin.py" in source
    assert "check_g1_teleop_isolation.py" not in source
    assert "NAV_HOST" not in source
    assert "NAV_USER" not in source
    assert "NAV_SSH_KEY" not in source
    assert "g1_d435i_remount_20260812_charuco_ground_candidate.yaml" in source
    assert "camera_config_was_defaulted" in source
    assert "formal acceptance forbids unvalidated camera extrinsics" in source
    assert source.index("G1_REACHABILITY_OUTPUT") < source.index(
        'read -rsp "DashScope API Key'
    )
    assert "未请求 API Key、未创建运行目录、未发送运动指令" in source


def test_map_nav_rebuild_isolates_pose_and_clears_stale_frozen_inputs() -> None:
    source = (ROOT / "tools" / "run_g1_map_nav_active_mapping.sh").read_text(
        encoding="utf-8"
    )
    assert "/dream/teleop/fast_lio_pose_full" in source
    assert "G1_RAW_FULL_POSE_VISUAL_YAW_CORRECTION=1" in source
    for name in (
        "G1_FIXED_COARSE_BUNDLE",
        "G1_RESUME_MAP",
        "G1_RESUME_POSE_MODE",
        "G1_RESUME_CURRENT_MAP_XYT",
        "RELOCALIZATION_PRIOR_FILE",
        "MAP_REFERENCE_ALIGNMENT",
    ):
        assert f"unset {name}" in source


def test_teleop_sources_do_not_poll_navigation_or_nx_during_mapping() -> None:
    source = (ROOT / "tools" / "g1_teleop_perception_sources.py").read_text(
        encoding="utf-8"
    )
    complete = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    assert "def require_navigation_isolation" not in source
    assert "navigation-isolation-interval-sec" not in source
    assert 'parser.add_argument("--nav-host"' not in source
    assert 'parser.add_argument("--nav-user"' not in source
    assert '"--nav-host"' not in complete
    assert '"--nav-user"' not in complete
    assert '"--nav-ssh-key"' not in complete
    assert '"runtime_navigation_workstation_polling": False' in source
    assert '"runtime_nx_ssh_polling": False' in source


def test_navigation_isolation_probe_detects_processes_and_ready_markers() -> None:
    result = ISOLATION.parse_probe(
        json.dumps(
            {
                "processes": [
                    {
                        "pid": 123,
                        "markers": ["g1pilot_ros/launch/navigation_sonic.launch.py"],
                        "command": "ros2 launch g1pilot_ros navigation_sonic.launch.py",
                    }
                ],
                "ready_markers": ["/tmp/sonic_token_navigation_real_ready_1000"],
            }
        )
    )
    assert result.ok is False
    assert result.state == "stale_navigation_control"
    assert result.processes[0]["pid"] == 123


def test_navigation_isolation_treats_nav_host_sonic_binary_as_a_conflict() -> None:
    assert "g1_deploy_onnx_ref" in ISOLATION.PROCESS_MARKERS
    assert "g1_deploy_onnx_ref" in ISOLATION.REMOTE_PROBE


def test_navigation_isolation_fails_closed_when_host_is_unreachable() -> None:
    result = ISOLATION.classify_ssh_failure(
        "ssh: connect to host 192.168.0.194 port 22: No route to host"
    )
    assert result.ok is False
    assert result.state == "isolated_unreachable"


def test_navigation_isolation_detects_nx_sonic_and_orphaned_terminal1() -> None:
    matches = ISOLATION.parse_nx_process_listing(
        "\n".join(
            (
                "200 g1_deploy_onnx_ ./target/release/g1_deploy_onnx_ref eth10",
                "201 bash bash -c export NX_PERCEPTION_MODE=navigation; run_nx_perception.sh",
                "202 python3 /home/dev/g1_occupancy_grid_exporter.py",
            )
        )
    )
    assert [item["pid"] for item in matches] == [200, 201]


def test_g1_nx_control_process_scan_ignores_perception_and_detects_sonic() -> None:
    listing = "\n".join(
        (
            "100 python3 /home/dev/g1_odom_udp_sender.py --port 56033",
            "101 faster_lio faster_lio_node --ros-args",
            "102 g1_deploy_onnx_ref /opt/sonic/g1_deploy_onnx_ref",
        )
    )
    matches = SOURCES.find_remote_control_processes(listing)
    assert matches == [
        "102 g1_deploy_onnx_ref /opt/sonic/g1_deploy_onnx_ref"
    ]


def test_g1_nx_scan_detects_orphaned_navigation_terminal1_owner() -> None:
    listing = " ".join(
        (
            "103 bash -c export",
            "NX_PERCEPTION_MODE=navigation",
            "bash G1-Nav-master/scripts/run_nx_perception.sh",
        )
    )
    assert SOURCES.find_remote_control_processes(listing) == [listing]
    assert SOURCES.is_sonic_process_line(listing) is False


def test_g1_source_can_explicitly_reuse_terminal1_without_allowing_sonic(
    tmp_path: Path,
) -> None:
    args = SOURCES.parse_args(
        [
            "--output-dir",
            str(tmp_path / "sources"),
            "--semantic-dir",
            str(tmp_path / "semantic"),
            "--host-ip",
            "192.0.2.10",
            "--allow-navigation-terminal1-source",
        ]
    )
    stack = SOURCES.TeleopPerceptionSources(args)
    terminal1 = (
        "103 bash -c export NX_PERCEPTION_MODE=navigation; "
        "bash G1-Nav-master/scripts/run_nx_perception.sh"
    )
    completed = subprocess.CompletedProcess(["ssh"], 0, stdout=terminal1 + "\n")
    with mock.patch.object(stack, "capture", return_value=completed):
        stack.require_nx_control_preflight()
    assert stack.nx_control_preflight["navigation_terminal1_source_reused"] is True
    assert stack.nx_control_preflight["conflicting_processes"] == []


def test_g1_terminal1_reuse_never_allows_sonic_process(tmp_path: Path) -> None:
    args = SOURCES.parse_args(
        [
            "--output-dir",
            str(tmp_path / "sources"),
            "--semantic-dir",
            str(tmp_path / "semantic"),
            "--host-ip",
            "192.0.2.10",
            "--allow-navigation-terminal1-source",
        ]
    )
    stack = SOURCES.TeleopPerceptionSources(args)
    listing = "\n".join(
        (
            "103 bash -c export NX_PERCEPTION_MODE=navigation; run_nx_perception.sh",
            "104 g1_deploy_onnx_ref ./target/release/g1_deploy_onnx_ref eth10",
        )
    )
    completed = subprocess.CompletedProcess(["ssh"], 0, stdout=listing + "\n")
    with mock.patch.object(stack, "capture", return_value=completed):
        with pytest.raises(SOURCES.SourceError, match="SONIC session"):
            stack.require_nx_control_preflight()


def test_explicit_map_nav_mapping_reuse_allows_only_external_mapping_sonic(
    tmp_path: Path,
) -> None:
    args = SOURCES.parse_args(
        [
            "--output-dir",
            str(tmp_path / "sources"),
            "--semantic-dir",
            str(tmp_path / "semantic"),
            "--host-ip",
            "192.0.2.10",
            "--allow-navigation-terminal1-source",
            "--map-source-profile",
            "navigation_map_nav",
            "--source-topic",
            "/localization/odom_nav",
            "--allow-mapping-sonic-controller",
        ]
    )
    stack = SOURCES.TeleopPerceptionSources(args)
    listing = "\n".join(
        (
            "103 bash bash -c export NX_PERCEPTION_MODE=mapping; run_nx_perception.sh",
            "104 g1_deploy_onnx_ref ./target/release/g1_deploy_onnx_ref eth10",
        )
    )
    with mock.patch.object(
        stack,
        "capture",
        return_value=subprocess.CompletedProcess(["ssh"], 0, stdout=listing + "\n"),
    ):
        stack.require_nx_control_preflight()
    assert stack.nx_control_preflight["external_mapping_sonic_controller_active"] is True
    assert stack.nx_control_preflight["motion_control_by_this_process"] is False
    assert stack.nx_control_preflight["conflicting_processes"] == []


def test_omnigibson_root_alignment_has_runtime_and_final_fail_closed_gates() -> None:
    source = (ROOT / "tools" / "run_g1_omnigibson_mirror.py").read_text(
        encoding="utf-8"
    )
    assert "live_map_session.map_T_articulation_root" in source
    assert 'runtime_status_path = args.output_dir / "runtime_status.json"' in source
    assert '"articulation_floor_alignment_verified"' in source
    assert 'return 0 if report["status"] == "PASS" else 2' in source


def test_live_pose_consumers_use_latest_dds_sample_not_ten_second_backlog() -> None:
    for relative in (
        "tools/run_g1_rgbd_pose_tf_bridge.py",
        "tools/run_g1_foundationpose_operation_service.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "reliability=ReliabilityPolicy.BEST_EFFORT" in source
        assert "depth=1" in source


def test_operational_twin_allows_only_a_truly_empty_object_stream() -> None:
    mirror = (ROOT / "tools" / "run_g1_omnigibson_mirror.py").read_text(
        encoding="utf-8"
    )
    launcher = (ROOT / "tools" / "run_g1_live_twin_display.sh").read_text(
        encoding="utf-8"
    )
    assert "args.allow_empty_object_stream and object_received == 0" in mirror
    assert "object_rejected == 0" in mirror
    assert "--allow-empty-object-stream" in launcher


def test_live_map_omnigibson_holds_states_until_first_navigation_pose() -> None:
    source = (ROOT / "tools" / "run_g1_omnigibson_mirror.py").read_text(
        encoding="utf-8"
    )
    assert "live_map_session is not None and last_odom is None" in source
    assert '"startup_states_waiting_for_navigation_pose"' in source


def test_active_object_twin_owns_and_stops_its_remote_rgbd_session() -> None:
    launcher = (ROOT / "tools" / "run_g1_active_object_twin.sh").read_text(
        encoding="utf-8"
    )
    relay = (ROOT / "tools" / "run_g1_highres_rgbd_relay.sh").read_text(
        encoding="utf-8"
    )
    assert "remote_camera_pidfile=" in launcher
    assert "stop_remote_camera_session" in launcher
    assert "SESSION_PIDFILE=$remote_camera_pidfile" in launcher
    assert 'SESSION_PIDFILE="${SESSION_PIDFILE:-}"' in relay
    assert 'printf \'%s\\n\' "$$" > "$SESSION_PIDFILE"' in relay


def test_teleop_semantic_mapping_supports_browser_rerun_unless_headless() -> None:
    source = (
        ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"
    ).read_text(encoding="utf-8")
    assert 'SEMANTIC_RERUN_VIEWER="${SEMANTIC_RERUN_VIEWER:-native}"' in source
    assert '--rerun-viewer "$SEMANTIC_RERUN_VIEWER"' in source
    assert '--rerun-grpc-port "$SEMANTIC_RERUN_GRPC_PORT"' in source
    assert '--rerun-web-port "$SEMANTIC_RERUN_WEB_PORT"' in source
    assert 'if [[ "${HEADLESS:-0}" == 1 ]]' in source
    assert '"${rerun_args[@]}"' in source


def test_reviewed_pose_modes_separate_verified_marker_from_manual_initialization() -> None:
    mapping = (
        ROOT / "tools" / "live_g1_dream_mapping.py"
    ).read_text(encoding="utf-8")
    launcher = (
        ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"
    ).read_text(encoding="utf-8")
    complete = (
        ROOT / "tools" / "g1_complete_teleop_twin.py"
    ).read_text(encoding="utf-8")
    assert '"surveyed_marker_verify"' in mapping
    assert "operator_surveyed_pose_rgbd_verified" in mapping
    assert "operator_surveyed_pose_no_online_relocalization" in mapping
    assert "refusing fallback to blind global search" in mapping
    assert "G1_RESUME_CURRENT_MAP_XYT" in launcher
    assert "surveyed_marker_verify" in complete
    assert "manual_current_xyt" in complete


def test_blind_relocalization_refuses_rgbd_semantic_map_as_lidar_authority() -> None:
    source = (
        ROOT / "tools" / "g1_complete_shadow_twin.py"
    ).read_text(encoding="utf-8")
    assert 'reviewed_map.get(\n                "is_lidar_map"\n            ) is not True' in source
    assert "RGB-D semantic occupancy map (is_lidar_map=false)" in source
    assert "ROBOT_BASE_IS_AT_DECLARED_REVIEWED_MAP_XYT" in source


def test_session_local_fine_twin_forbids_unaligned_reviewed_assets(
    tmp_path: Path,
) -> None:
    args = COMPLETE.parse_args(
        ["--output-dir", str(tmp_path / "run"), "--duration-sec", "10"]
    )
    stack = COMPLETE.CompleteTeleopTwin(args)
    with mock.patch.dict(
        COMPLETE.os.environ,
        {
            "G1_SESSION_LOCAL_FINE_TWIN": "1",
            "G1_REVIEWED_INCREMENTAL": "0",
            "G1_REVIEWED_SESSION_NAVIGATION_MODE": "off",
            "G1_FIXED_COARSE_BUNDLE": "/tmp/reviewed-bundle-must-not-load.json",
            "ENABLE_FINE_INSPECTION": "1",
            "FORMAL_ACCEPTANCE": "0",
            "MAP_REFERENCE_ALIGNMENT": "",
        },
        clear=False,
    ):
        with pytest.raises(
            COMPLETE.CompleteStackError,
            match="forbids G1_FIXED_COARSE_BUNDLE",
        ):
            stack.run_preflight()


def test_session_local_fine_twin_uses_current_fast_lio_frame(
    tmp_path: Path,
) -> None:
    args = COMPLETE.parse_args(
        ["--output-dir", str(tmp_path / "run"), "--duration-sec", "10"]
    )
    stack = COMPLETE.CompleteTeleopTwin(args)
    with mock.patch.object(
        COMPLETE.CompleteShadowTwin, "run_preflight", autospec=True
    ) as inherited:
        with mock.patch.dict(
            COMPLETE.os.environ,
            {
                "G1_SESSION_LOCAL_FINE_TWIN": "1",
                "G1_REVIEWED_INCREMENTAL": "0",
                "G1_REVIEWED_SESSION_NAVIGATION_MODE": "off",
                "G1_FIXED_COARSE_BUNDLE": "",
                "ENABLE_FINE_INSPECTION": "1",
                "FORMAL_ACCEPTANCE": "0",
                "MAP_REFERENCE_ALIGNMENT": "",
            },
            clear=False,
        ):
            stack.output_dir.mkdir(parents=True)
            (stack.output_dir / "live_map_session.json").write_text(
                json.dumps(
                    {
                        "map_frame_id": "map",
                        "base_frame_id": "base_footprint",
                    }
                ),
                encoding="utf-8",
            )
            stack.run_preflight()
            assert COMPLETE.os.environ["LIVE_MAP_POSE_TOPIC"] == (
                "/dream/teleop/fast_lio_pose_full"
            )
            assert COMPLETE.os.environ["LIVE_MAP_SESSION_SOURCE"] == (
                "g1_session_local_fast_lio_no_reviewed_map_alignment"
            )
            assert COMPLETE.os.environ[
                "G1_BASE_TO_ARTICULATION_ROOT_MATRIX"
            ].split()[:6] == ["-1", "0", "0", "0", "0", "-1"]
            assert COMPLETE.os.environ[
                "G1_ARTICULATION_FORWARD_AXIS_CORRECTION"
            ] == "yaw_180_deg_raw_full_pose_to_official_usd"
    inherited.assert_called_once_with(stack)


def test_session_local_table_wrapper_clears_all_global_alignment_inputs() -> None:
    source = (
        ROOT / "tools" / "run_g1_session_local_table_fine_twin.sh"
    ).read_text(encoding="utf-8")
    for name in (
        "G1_FIXED_COARSE_BUNDLE",
        "G1_RESUME_MAP",
        "G1_RESUME_POSE_MODE",
        "G1_RESUME_CURRENT_MAP_XYT",
        "G1_SURVEYED_REVIEWED_POSE_ACK",
        "RELOCALIZATION_PRIOR_FILE",
        "DREAM_NAVIGATION_LIVE_API_ACK",
        "DISPATCH_ENABLE_FILE",
        "MAP_REFERENCE_ALIGNMENT",
    ):
        assert f"unset {name}" in source
    assert "G1_SESSION_LOCAL_FINE_TWIN=1" in source
    assert "G1_REVIEWED_INCREMENTAL=0" in source
    assert "G1_REVIEWED_SESSION_NAVIGATION_MODE=off" in source
    assert "G1_FINE_TRIGGER_MODE=startup_immediate" in source
    assert 'COKE_MOTION_PROFILE="${COKE_MOTION_PROFILE:-dynamic}"' in source
    assert 'G1_REUSE_NAVIGATION_TERMINAL1="${G1_REUSE_NAVIGATION_TERMINAL1:-0}"' in source
    assert 'G1_ALLOW_MAPPING_SONIC_CONTROLLER="${G1_ALLOW_MAPPING_SONIC_CONTROLLER:-0}"' in source
    assert "/dream/teleop/fast_lio_pose_full" in source
    assert "ENABLE_GROUND_CONSISTENCY_GATE=0" in source
    assert "AUTO_SCENE_GRAPH_EVERY=4" in source
    assert '"**/persistent_scene_objects.json"' in source
    assert '"motion_command_published": False' in source
    assert '"goal_xyt"' not in source
    assert '"goal_yaw_deg"' not in source


def test_session_local_startup_inspection_bypasses_only_navigation_arrival() -> None:
    fine = (ROOT / "tools" / "run_g1_fine_inspection_demo.sh").read_text(
        encoding="utf-8"
    )
    worker = (ROOT / "tools" / "run_g1_local_inspection.py").read_text(
        encoding="utf-8"
    )
    assert "G1_FINE_TRIGGER_MODE" in fine
    assert "--startup-immediate" in fine
    assert "args.require_arrived = not bool(args.startup_immediate)" in worker
    # Camera/depth/pose and FoundationPose handshakes remain mandatory.
    assert "--require-forced-capture" in fine
    assert "--require-capture-pose" in fine
    assert "--require-target-support-anchor" in fine
    assert "--require-foundationpose-initial-state" in fine


def test_coarse_review_taxonomy_is_closed_and_keeps_only_floor_plus_six_fixtures() -> None:
    classes = [
        line.strip()
        for line in (
            ROOT / "configs/scene_graph/g1_coarse_review_fixtures_20260812.txt"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert classes == [
        "floor",
        "table",
        "chair",
        "fridge",
        "cabinet",
        "fan",
        "television",
    ]
    assert not ({"desk", "shelf", "counter", "sofa", "bed"} & set(classes))


def test_coarse_review_profile_is_high_recall_and_does_not_merge_chairs() -> None:
    source = (
        ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"
    ).read_text(encoding="utf-8")
    live = (ROOT / "tools" / "live_g1_dream_mapping.py").read_text(
        encoding="utf-8"
    )
    assert "floor,table,chair,fridge,cabinet,fan,television" in source
    assert 'G1_COARSE_MIN_SIMILARITY:-0.11' in source
    assert 'G1_COARSE_DBSCAN_MIN_SAMPLES:-5' in source
    assert 'G1_COARSE_MIN_POINTS_PER_OBJECT:-18' in source
    assert "table=0.45,chair=0.35" in source
    assert "table=0.30,chair=0.30" in source
    assert (
        'G1_COARSE_LARGE_ASSOCIATION_CLASSES:-table,fridge,cabinet,fan,television'
        in source
    )
    assert "table,fridge,cabinet,fan,television,chair" not in source
    for flag in (
        "--scene-graph-class-min-height-m",
        "--scene-graph-class-min-horizontal-span-m",
        "--scene-graph-class-min-horizontal-minor-span-m",
    ):
        assert flag in source
        assert flag in live


def test_coarse_review_entrypoint_disables_fine_inspection_and_p100() -> None:
    source = (ROOT / "tools" / "run_g1_coarse_review_mapping.sh").read_text(
        encoding="utf-8"
    )
    mapping = (
        ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"
    ).read_text(encoding="utf-8")
    assert "export G1_COARSE_REVIEW_ONLY=1" in source
    assert "export ENABLE_FINE_INSPECTION=0" in source
    assert "run_g1_complete_teleop_twin.sh" in source
    assert 'INSPECTION_CLASSES=""' in mapping
    assert "table fine inspection and P100 planning disabled" in mapping


def test_complete_teleop_uses_one_browser_rerun_without_twin_port_conflict() -> None:
    teleop = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    twin = (ROOT / "tools" / "run_g1_live_twin_display.sh").read_text(
        encoding="utf-8"
    )
    assert 'os.environ["ENABLE_TWIN_RERUN_VIEWER"] = "0"' in teleop
    assert 'os.environ["SEMANTIC_RERUN_VIEWER"] = "browser"' in teleop
    assert 'os.environ.setdefault("SEMANTIC_RERUN_WEB_PORT", "9876")' in teleop
    assert 'os.environ.setdefault("SEMANTIC_RERUN_GRPC_PORT", "9877")' in teleop
    assert '"${ENABLE_TWIN_RERUN_VIEWER:-1}" == 1' in twin
    assert 'Twin Rerun live viewer disabled; RRD recording remains enabled.' in twin


def test_runtime_camera_wait_surfaces_ground_gate_failure_immediately() -> None:
    source = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    method = source[
        source.index("    def wait_runtime_camera_config"):source.index(
            "    def wait_navigation_ready"
        )
    ]
    assert 'ground_gate.get("terminal_failure") is True' in method
    assert "point the camera toward open floor" in method


def test_teleop_waits_for_session_ground_refined_camera_before_semantics() -> None:
    source = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    run_body = source[source.index("    def run(self)") :]
    assert "def wait_runtime_camera_config" in source
    full_stack_body = run_body[run_body.index("self.start_twin()") :]
    assert full_stack_body.index("self.start_twin()") < full_stack_body.index(
        "self.start_semantic_mapping()"
    )
    reviewed_branch, normal_branch = run_body.split("            else:", 1)
    assert reviewed_branch.index("self.start_semantic_mapping()") < reviewed_branch.index(
        "self.wait_reviewed_relocalization_ready()"
    )
    assert reviewed_branch.index("self.wait_reviewed_relocalization_ready()") < reviewed_branch.index(
        "self.wait_runtime_camera_config()"
    )
    assert normal_branch.index("self.wait_runtime_camera_config()") < normal_branch.index(
        "self.start_semantic_mapping()"
    )


def test_g1_unreachable_error_explains_wifi_without_motion_attempt(tmp_path: Path) -> None:
    args = SOURCES.parse_args(
        [
            "--output-dir",
            str(tmp_path / "sources"),
            "--semantic-dir",
            str(tmp_path / "semantic"),
            "--host-ip",
            "192.0.2.10",
        ]
    )
    stack = SOURCES.TeleopPerceptionSources(args)
    completed = subprocess.CompletedProcess(
        ["ssh"], 255, stdout="ssh: connect to host: No route to host\n"
    )
    with mock.patch.object(SOURCES.subprocess, "run", return_value=completed):
        try:
            stack.capture(["ssh", "g1-dream", "true"])
        except SOURCES.SourceError as exc:
            assert "Wi-Fi" in str(exc)
            assert "没有尝试发送任何运动指令" in str(exc)
        else:
            raise AssertionError("expected SourceError")


def test_reviewed_scene_offline_viewer_omits_robot_and_live_sources() -> None:
    launcher = (ROOT / "tools/run_g1_reviewed_scene_offline.sh").read_text(
        encoding="utf-8"
    )
    omnigibson = (
        ROOT / "tools/run_g1_reviewed_scene_omnigibson.py"
    ).read_text(encoding="utf-8")
    assert '"robots": []' in omnigibson
    assert '"robot_in_scene": False' in omnigibson
    assert '"g1_contacted": False' in omnigibson
    assert '"external_connections": []' in omnigibson
    assert "add_reference_to_stage" not in omnigibson
    assert "state-subscribe-endpoint" not in omnigibson
    assert "g1_odom_udp_sender" not in launcher
    assert "g1_joint_state_sender" not in launcher
    assert "run_g1_rgbd" not in launcher
    assert "run_g1_reviewed_scene_omnigibson.py" in launcher
    assert "extract_nvblox_mesh_from_rerun.py" in launcher
    assert '"/World/ReviewedNvbloxMesh"' in omnigibson
    assert "UsdGeom.Mesh.Define" in omnigibson
    assert "UsdGeom.Points.Define" not in omnigibson
    assert "largest_table_asset_object_id" in omnigibson
    assert "table_scene_object_configs(" in omnigibson
    assert "never mix AABB size with OBB yaw" in omnigibson


def test_reviewed_television_uses_one_coherent_manual_obb() -> None:
    reviewed = load(
        "run_g1_reviewed_scene_omnigibson_geometry",
        ROOT / "tools" / "run_g1_reviewed_scene_omnigibson.py",
    )
    center, size, yaw = reviewed.reviewed_geometry(
        {
            "object_id": "television_1",
            "bbox_min": [-13.33795, 0.4377, 0.4711],
            "bbox_max": [-12.92525, 2.2377, 1.1289],
            "geometry_stats": {
                "manual_review": {
                    "review_status": "accepted",
                    "center": [-13.1316, 1.3377, 0.8],
                    "size": [1.8, 0.4127, 0.6578],
                    "yaw_deg": 90.0,
                }
            },
        }
    )
    assert np.allclose(center, [-13.1316, 1.3377, 0.8])
    assert np.allclose(size, [1.8, 0.4127, 0.6578])
    assert yaw == pytest.approx(np.pi / 2.0)


def test_omnigibson_live_table_uses_target_specific_visual_support() -> None:
    omnigibson = load(
        "run_g1_omnigibson_live_support_test",
        ROOT / "tools" / "run_g1_omnigibson_mirror.py",
    )
    updates = omnigibson.live_support_table_update_specs(
        {
            "schema_version": "dream/support-surface/v1",
            "frame_id": "map",
            "geometry_source": "target_specific_vlm_sam2_rgbd",
            "target_specific": True,
            "source_object_id": "table_2",
            "center_xy_m": [1.6145, 1.0080],
            "size_xy_m": [0.7026, 0.7026],
            "radius_m": 0.3513,
            "surface_z_m": 0.7185,
        },
        {
            "table_2": {
                "kind": "round",
                "top_z_m": 0.7876,
                "radius_m": 0.45,
                "name_prefix": "reviewed_table_2_round",
            }
        },
    )

    assert [item["name"] for item in updates] == [
        "reviewed_table_2_round_top",
        "reviewed_table_2_round_stem",
        "reviewed_table_2_round_base",
    ]
    assert updates[0]["position"] == pytest.approx(
        [1.6145, 1.0080, 0.6910], abs=0.001
    )
    assert updates[0]["scale"][:2] == pytest.approx([0.7807, 0.7807], abs=0.002)

    class FakeVisual:
        def __init__(self) -> None:
            self.scale = None
            self.pose = None

        def set_position_orientation(self, *, position, orientation, frame):
            self.pose = (position, orientation, frame)

    class FakeTensor:
        float32 = np.float32

        @staticmethod
        def tensor(value, dtype):
            return np.asarray(value, dtype=dtype)

    visuals = {item["name"]: FakeVisual() for item in updates}
    omnigibson.apply_live_support_table_updates(updates, visuals, FakeTensor)
    assert np.allclose(
        visuals["reviewed_table_2_round_top"].pose[0],
        [1.6145, 1.0080, 0.6910],
        atol=0.001,
    )
    assert visuals["reviewed_table_2_round_top"].pose[2] == "world"


def test_fixed_map_workflow_reuses_proven_two_coke_pose_guards() -> None:
    source = (
        ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh"
    ).read_text(encoding="utf-8")
    for contract in (
        "--fine-inspection-root $fine_dir",
        "--target-goal $fine_goal",
        "--no-coarse-fallback",
        "LIVE_SUPPORT_SURFACE=$fine_dir/live_table_support.json",
        "FOUNDATIONPOSE_SUPPORT_CONTACT_FROM_ONLINE_SURFACE=1",
        "ENABLE_RED_COKE_MASK_RECOVERY=1",
        "FOUNDATIONPOSE_CURRENT_RED_BOOTSTRAP=1",
        "FOUNDATIONPOSE_BOOTSTRAP_LEVEL_CAMERA_FROM_RED_AXES=1",
        "FOUNDATIONPOSE_STATE_SYMMETRY_EQUIVALENCE=axial_z",
        "FOUNDATIONPOSE_STATE_MAXIMUM_UPRIGHT_TILT_DEG=0",
        "ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY=0",
        "HUMAN_HAND_OBJECT_MOTION=0",
        "CLAMP_BOTTOM_ORIGIN_TO_SUPPORT=0",
        "COLOR_TRACKING_MAXIMUM_ASSOCIATION_PX=100",
        "COLOR_RECOVERY_MAXIMUM_ASSOCIATION_PX=90",
        "RGBD_OPERATION_FPS=15",
        "RGBD_OPERATION_JPEG_QUALITY=92",
        "FOUNDATIONPOSE_INITIAL_MINIMUM_STATES=10",
        "FOUNDATIONPOSE_INITIAL_CONSECUTIVE_TRACKING_STATES=5",
        "FOUNDATIONPOSE_SUPPORT_CONTACT_CONFIRMATION_FRAMES=5",
    ):
        assert contract in source


def test_reviewed_incremental_rerun_reuses_prior_perception_context() -> None:
    mapping = (ROOT / "tools/live_g1_dream_mapping.py").read_text(
        encoding="utf-8"
    )
    launcher = (
        ROOT / "tools/run_g1_semantic_mapping_from_operation.sh"
    ).read_text(encoding="utf-8")
    orchestrator = (ROOT / "tools/g1_complete_shadow_twin.py").read_text(
        encoding="utf-8"
    )
    offline = (ROOT / "tools/run_g1_reviewed_scene_offline.sh").read_text(
        encoding="utf-8"
    )
    assert "--resume-review-context-dir" in mapping
    assert "robot_pose_known=False" in mapping
    assert 'rr.log("/world/robot", rr.Clear(recursive=True))' in mapping
    assert "G1_RESUME_REVIEW_CONTEXT_DIR" in launcher
    assert "G1_RESUME_REVIEW_CONTEXT_DIR" in orchestrator
    assert "--perception-layout" in offline


def test_continuous_fine_worker_passes_allowed_parent_classes_to_ready_record() -> None:
    source = (ROOT / "tools" / "run_g1_fine_inspection_demo.sh").read_text(
        encoding="utf-8"
    )
    continuous = source[
        source.index("else\n  inspection_mode_args+=(") : source.index(
            '\nif [[ "${G1_FINE_STARTUP_SMOKE_ONLY:-0}" == 1 ]]'
        )
    ]
    assert 'python - "$OUT" "$G1_ALLOWED_PARENT_CLASSES" <<\'PY\'' in continuous
    assert 'sys.argv[2].split(",")' in continuous


def test_continuous_fine_worker_startup_smoke_materializes_ready_record(
    tmp_path: Path,
) -> None:
    out = tmp_path / "fine"
    scene = tmp_path / "scene_graph"
    out.mkdir()
    scene.mkdir()
    env = os.environ.copy()
    env.update(
        {
            "OUT": str(out),
            "REL": str(scene),
            "G1_ROBOT_IP": "192.0.2.20",
            "DASHSCOPE_API_KEY": "startup-smoke-no-api-call",
            "G1_ROBOT_CONFIG": str(
                ROOT
                / "configs/robots/g1_d435i_remount_20260810_ground_multipose_candidate.yaml"
            ),
            "G1_ALLOWED_PARENT_CLASSES": "table",
            "G1_FINE_STARTUP_SMOKE_ONLY": "1",
        }
    )
    completed = subprocess.run(
        ["bash", str(ROOT / "tools/run_g1_fine_inspection_demo.sh")],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    status = json.loads((out / "fine_grained_inspection_status.json").read_text())
    assert status["worker_ready"] is True
    assert status["state"] == "waiting_for_inspection_target"
    assert status["phase"] == "continuous_multiview_worker_ready"
    assert status["allowed_parent_classes"] == ["table"]


def test_vision_support_surface_may_be_pending_during_twin_preflight() -> None:
    source = (ROOT / "tools" / "run_g1_full_twin_p4_p7.sh").read_text(
        encoding="utf-8"
    )
    preflight = source[source.index("preflight_args=(") : source.index("if ! \"$DREAM_PYTHON\"")]
    assert '"$SUPPORT_SURFACE_MODE" == surveyed' in preflight
    assert '-f "$DEPTH_RECOVERY_SUPPORT_SURFACE"' in preflight
    assert "Online visual support surface is pending" in preflight


def test_complete_stack_children_inherit_top_level_rmw_selection() -> None:
    source = (ROOT / "tools" / "g1_complete_shadow_twin.py").read_text(
        encoding="utf-8"
    )
    assert source.count(
        '"RMW_IMPLEMENTATION": environment.get('
    ) >= 2
    assert '"RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"' not in source


def test_teleop_separates_runtime_health_from_optional_target_acceptance() -> None:
    teleop = (ROOT / "tools" / "g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    launcher = (ROOT / "tools" / "run_g1_full_twin_p4_p7.sh").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.setdefault("REQUIRE_TWIN_ACCEPTANCE", "0")' in teleop
    assert '"${REQUIRE_TWIN_ACCEPTANCE:-1}" != 1' in launcher
    assert "Operational session completed; target-level acceptance was not required." in launcher


def test_teleop_pose_health_uses_startup_and_continuous_hysteresis() -> None:
    source = (ROOT / "tools" / "g1_teleop_perception_sources.py").read_text(
        encoding="utf-8"
    )
    assert 'parser.add_argument("--minimum-pose-hz", type=float, default=8.0)' in source
    assert (
        'parser.add_argument("--minimum-continuous-pose-hz", type=float, default=5.0)'
        in source
    )
    assert "minimum_pose_hz=self.args.minimum_continuous_pose_hz" in source


def test_active_object_launcher_restores_output_root_after_scene_child_fork() -> None:
    source = (ROOT / "tools" / "run_g1_active_object_twin.sh").read_text(
        encoding="utf-8"
    )
    child_start = source.index(
        'bash "$ROOT/tools/run_g1_active_scene_twin.sh"'
    )
    control_start = source.index('> "$OUT/control_start.json"')
    between = source[child_start:control_start]
    assert 'export OUT="$RUN_OUT"' in between


def test_rgbd_consumers_drain_navigation_pose_callback_backlog() -> None:
    for relative in (
        "tools/run_g1_rgbd_pose_tf_bridge.py",
        "tools/run_g1_foundationpose_operation_service.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "drain_ready_pose_callbacks(" in source


def test_shadow_session_contract_accepts_explicit_pose_source() -> None:
    source = (ROOT / "tools" / "g1_complete_shadow_twin.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.get("LIVE_MAP_POSE_TOPIC"' in source
    assert '"LIVE_MAP_SESSION_SOURCE"' in source


def test_session_local_camera_readiness_does_not_wait_for_ground_refinement_file() -> None:
    source = (ROOT / "tools/g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    assert "session-local timestamp-matched map_T_camera readiness timeout" in source
    assert '"pose_tf" / "poses.jsonl"' in source
    assert "不等待地面重标文件" in source


def test_active_twin_retains_enough_frames_for_interleaved_forced_burst() -> None:
    source = (ROOT / "tools/run_g1_active_object_twin.sh").read_text(
        encoding="utf-8"
    )
    assert '--save-recent-count "${RGBD_RECENT_FRAME_COUNT:-64}"' in source
    assert "--save-recent-count 3" not in source


def test_live_video_is_fragmented_and_nvenc_probe_is_pipefail_safe() -> None:
    source = (ROOT / "tools/run_g1_full_twin_p4_p7.sh").read_text(
        encoding="utf-8"
    )
    assert "+frag_keyframe+empty_moov+default_base_moof" in source
    assert "grep 'h264_nvenc' >/dev/null" in source
    assert "grep -q 'h264_nvenc'" not in source
