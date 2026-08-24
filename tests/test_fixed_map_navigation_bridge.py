from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "g1_fixed_map_navigation_bridge",
    ROOT / "tools/g1_fixed_map_navigation_bridge.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

ALIGNMENT_SPEC = importlib.util.spec_from_file_location(
    "create_reviewed_navigation_map_alignment",
    ROOT / "tools/create_reviewed_navigation_map_alignment.py",
)
assert ALIGNMENT_SPEC and ALIGNMENT_SPEC.loader
ALIGNMENT = importlib.util.module_from_spec(ALIGNMENT_SPEC)
ALIGNMENT_SPEC.loader.exec_module(ALIGNMENT)


def test_fixed_grid_disallows_diagonal_corner_cutting() -> None:
    grid = object.__new__(MODULE.FixedGrid)
    grid.resolution = 1.0
    grid.origin = [0.0, 0.0, 0.0]
    grid.occupancy = np.zeros((3, 3), dtype=np.int8)
    grid.safe = np.zeros((3, 3), dtype=bool)
    grid.safe[2, 0] = True
    grid.safe[1, 1] = True
    assert not grid.path_exists((0.5, 0.5), (1.5, 1.5))
    grid.safe[2, 1] = True
    assert grid.path_exists((0.5, 0.5), (1.5, 1.5))


def test_fixed_grid_preserves_nav2_unknown_205_with_free_threshold_025(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "map.pgm"
    Image.fromarray(np.asarray([[0, 205, 254]], dtype=np.uint8)).save(image_path)
    yaml_path = tmp_path / "map.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "image": image_path.name,
                "mode": "trinary",
                "resolution": 0.05,
                "origin": [0.0, 0.0, 0.0],
                "negate": 0,
                "occupied_thresh": 0.65,
                "free_thresh": 0.25,
            }
        ),
        encoding="utf-8",
    )
    grid = MODULE.FixedGrid(yaml_path, image_path, 0.05)
    assert grid.occupancy.tolist() == [[100, -1, 0]]
    assert not bool(grid.safe[0, 1])


def test_reference_alignment_is_bound_to_map_and_bundle(tmp_path: Path) -> None:
    yaw = math.radians(20.0)
    transform = MODULE.planar_matrix(1.2, -0.8, yaw)
    path = tmp_path / "alignment.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "dream/reviewed-navigation-map-alignment/v1",
                "operator_reviewed": True,
                "navigation_map_sha256": "a" * 64,
                "navigation_map_sidecar_sha256": "d" * 64,
                "reviewed_bundle_sha256": "b" * 64,
                "reviewed_map_T_navigation_map": transform.tolist(),
            }
        ),
        encoding="utf-8",
    )
    loaded = MODULE.load_reference_alignment(
        path,
        navigation_map_sha256="a" * 64,
        navigation_map_sidecar_sha256="d" * 64,
        reviewed_bundle_sha256="b" * 64,
    )
    assert np.allclose(loaded, transform)
    try:
        MODULE.load_reference_alignment(
            path,
            navigation_map_sha256="c" * 64,
            navigation_map_sidecar_sha256="d" * 64,
            reviewed_bundle_sha256="b" * 64,
        )
    except ValueError as exc:
        assert "another navigation map" in str(exc)
    else:
        raise AssertionError("map digest mismatch was accepted")


def test_reference_alignment_accepts_only_complete_same_session_provenance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "alignment.json"
    base = {
        "schema_version": "dream/reviewed-navigation-map-alignment/v1",
        "operator_reviewed": False,
        "method": (
            "same_mapping_session_frame_provenance_with_"
            "time_corrected_trajectory_crosscheck"
        ),
        "same_session_frame_provenance_validated": True,
        "time_corrected_trajectory_crosscheck_passed": True,
        "dispatch_alignment_accepted": True,
        "navigation_map_sha256": "a" * 64,
        "navigation_map_sidecar_sha256": "d" * 64,
        "reviewed_bundle_sha256": "b" * 64,
        "reviewed_map_T_navigation_map": np.eye(4).tolist(),
    }
    path.write_text(json.dumps(base), encoding="utf-8")
    loaded = MODULE.load_reference_alignment(
        path,
        navigation_map_sha256="a" * 64,
        navigation_map_sidecar_sha256="d" * 64,
        reviewed_bundle_sha256="b" * 64,
    )
    assert np.allclose(loaded, np.eye(4))
    path.write_text(
        json.dumps({**base, "time_corrected_trajectory_crosscheck_passed": False}),
        encoding="utf-8",
    )
    try:
        MODULE.load_reference_alignment(
            path,
            navigation_map_sha256="a" * 64,
            navigation_map_sidecar_sha256="d" * 64,
            reviewed_bundle_sha256="b" * 64,
        )
    except ValueError as exc:
        assert "provenance" in str(exc)
    else:
        raise AssertionError("incomplete same-session provenance was accepted")


def test_relocalization_gate_rejects_synthetic_and_requires_lidar(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    base = {
        "state": "committed",
        "verify_successes": 5,
        "verify_history": [
            {"ok": True, "drift": {"translation_m": 0.02, "yaw_deg": 0.4}}
            for _ in range(5)
        ],
        "lidar_occupancy_crosscheck": {"ok": True},
    }
    path.write_text(json.dumps({**base, "synthetic": True}), encoding="utf-8")
    assert MODULE.relocalization_quality(path)["reason"] == "synthetic_relocalization_rejected"
    path.write_text(json.dumps({**base, "lidar_occupancy_crosscheck": {"required": True, "ok": False}}), encoding="utf-8")
    assert MODULE.relocalization_quality(path)["reason"] == "lidar_crosscheck_failed"
    base["lidar_occupancy_crosscheck"] = {"required": True, "ok": True}
    path.write_text(json.dumps(base), encoding="utf-8")
    assert MODULE.relocalization_quality(path)["ok"] is True


def test_landmark_fit_recovers_navigation_to_reviewed_transform() -> None:
    navigation = np.asarray([[0.0, 0.0], [3.0, 0.2], [0.4, 2.5], [3.2, 2.7]])
    truth = MODULE.planar_matrix(1.1, -0.6, math.radians(-28.0))
    reviewed = (truth[:2, :2] @ navigation.T).T + truth[:2, 3]
    fitted, residuals = ALIGNMENT.fit_planar_alignment(navigation, reviewed)
    assert np.allclose(fitted, truth, atol=1.0e-10)
    assert float(np.max(residuals)) < 1.0e-10


def test_integrated_wrapper_has_no_known_start_pose_and_waits_for_fine() -> None:
    wrapper = (
        ROOT / "tools/run_g1_fixed_map_navigation_inspection_twin.sh"
    ).read_text(encoding="utf-8")
    bridge = (ROOT / "tools/g1_fixed_map_navigation_bridge.py").read_text(
        encoding="utf-8"
    )
    assert "unset G1_RESUME_CURRENT_MAP_XYT" in wrapper
    assert "G1_RESUME_POSE_MODE=auto_relocalize" in wrapper
    assert "--inspection-history" in wrapper
    assert "--inspection-hold-status" in wrapper
    assert "goal_reached_waiting_inspection" in bridge
    assert "hold_position_required" in bridge
    for forbidden in ("/cmd_vel", "tcp://", "zmq.PUB", "create_publisher(Joy"):
        assert forbidden not in bridge


def test_relocalization_only_holds_a_live_lease_for_navigation_only() -> None:
    orchestrator = (ROOT / "tools/g1_complete_teleop_twin.py").read_text(
        encoding="utf-8"
    )
    navigation_only = (
        ROOT / "tools/run_g1_fixed_map_navigation_only.sh"
    ).read_text(encoding="utf-8")
    assert '"relocalization_holding"' in orchestrator
    assert '"orchestrator_pid": os.getpid()' in orchestrator
    assert "self.hold_relocalization_publishers()" in orchestrator
    assert "runtime.get('phase')=='relocalization_holding'" in navigation_only
    assert "os.kill(pid,0)" in navigation_only


def test_fixed_bridge_pose_subscription_keeps_only_latest_sample() -> None:
    bridge = (ROOT / "tools/g1_fixed_map_navigation_bridge.py").read_text(
        encoding="utf-8"
    )
    assert "latest_pose = QoSProfile(depth=1" in bridge
    assert "pose_callback, latest_pose" in bridge


def test_blocking_launchers_publish_nonsecret_second_terminal_handoffs() -> None:
    expectations = {
        "run_g1_fixed_map_relocalization_only.sh": (
            "/tmp/g1_fixed_relocalization_last.env",
            "G1_FIXED_RELOCALIZATION_RUN_DIR",
        ),
        "run_g1_fixed_map_navigation_only.sh": (
            "/tmp/g1_fixed_navigation_only_last.env",
            "G1_FIXED_MAP_DISPATCH_FILE",
        ),
        "run_g1_fixed_map_navigation_inspection_twin.sh": (
            "/tmp/g1_fixed_full_chain_last.env",
            "G1_FIXED_FULL_CHAIN_STATUS",
        ),
        "run_g1_session_local_table_fine_twin.sh": (
            "/tmp/g1_session_local_fine_twin_last.env",
            "G1_SESSION_LOCAL_FINE_TWIN_RUN_DIR",
        ),
    }
    for filename, (handoff, exported_name) in expectations.items():
        source = (ROOT / "tools" / filename).read_text(encoding="utf-8")
        assert handoff in source
        assert f"printf 'export {exported_name}=%q" in source
        assert "printf 'export DASHSCOPE_API_KEY=" not in source
        assert "umask 077" in source


def test_isolated_gateway_smoke_sources_local_navigation_overlays() -> None:
    smoke = (
        ROOT / "tools/run_g1_fixed_map_gateway_isolated_smoke.py"
    ).read_text(encoding="utf-8")
    assert "G1PILOT_SETUP" in smoke
    assert "EXTERNAL_SETUP" in smoke
    assert 'source "$1"; source "$2"' in smoke
    assert 'args.domain_id == 50' in smoke


def test_shell_wrappers_do_not_break_env_continuations_with_comments() -> None:
    for path in (ROOT / "tools").glob("*.sh"):
        lines = path.read_text(encoding="utf-8").splitlines()
        offenders = [
            index + 1
            for index, line in enumerate(lines[:-1])
            if line.rstrip().endswith("\\")
            and lines[index + 1].lstrip().startswith("#")
        ]
        assert not offenders, f"{path}: continuation before comments at {offenders}"


def test_preflight_only_validates_complete_fixed_map_contract(tmp_path: Path) -> None:
    image_path = tmp_path / "clean_map.pgm"
    Image.fromarray(np.full((100, 100), 254, dtype=np.uint8)).save(image_path)
    yaml_path = tmp_path / "clean_map.yaml"
    metadata = {
        "image": image_path.name,
        "mode": "trinary",
        "resolution": 0.05,
        "origin": [0.0, 0.0, 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.25,
    }
    yaml_path.write_text(yaml.safe_dump(metadata), encoding="utf-8")
    sidecar_path = tmp_path / "clean_map.g1map.json"
    sidecar_path.write_text(
        json.dumps(
            {"format": "g1pilot-editable-map-v1", "anchor_pose": [0.0, 0.0, 0.0]}
        ),
        encoding="utf-8",
    )
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps({"bundle_id": "fixture-bundle"}), encoding="utf-8")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    viewpoints_path = tmp_path / "viewpoints.yaml"
    viewpoints_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "dream/navigation-map-inspection-viewpoints/v2",
                "frame_id": "navigation_map",
                "bundle_id": "fixture-bundle",
                "bundle_path": str(bundle_path),
                "bundle_sha256": digest(bundle_path),
                "navigation_map": {
                    "map_id": "fixture-map",
                    "content_sha256": digest(image_path),
                    "frame_id": "map",
                    "frame_semantics": "frozen-test-map",
                    "yaml": str(yaml_path),
                    "pgm": str(image_path),
                    "resolution_m": 0.05,
                    "origin": [0.0, 0.0, 0.0],
                    "mode": "trinary",
                    "negate": 0,
                    "occupied_thresh": 0.65,
                    "free_thresh": 0.25,
                    "g1map": str(sidecar_path),
                    "g1map_sha256": digest(sidecar_path),
                    "g1map_format": "g1pilot-editable-map-v1",
                    "g1map_anchor_pose": [0.0, 0.0, 0.0],
                },
                "requirements": {"table_1": 2, "table_2": 1},
                "operator_reviewed": True,
                "viewpoints": {
                    "table_1": [
                        {"viewpoint_id": "t1a", "navigation_goal_xyt": [1.0, 1.0, 0.0], "fixed_orientation": True},
                        {"viewpoint_id": "t1b", "navigation_goal_xyt": [2.0, 1.0, 0.0], "fixed_orientation": True},
                    ],
                    "table_2": [
                        {"viewpoint_id": "t2a", "navigation_goal_xyt": [1.0, 2.0, 0.0], "fixed_orientation": True}
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    alignment_path = tmp_path / "alignment.json"
    alignment_path.write_text(
        json.dumps(
            {
                "schema_version": "dream/reviewed-navigation-map-alignment/v1",
                "operator_reviewed": True,
                "navigation_map_sha256": digest(image_path),
                "navigation_map_sidecar_sha256": digest(sidecar_path),
                "reviewed_bundle_sha256": digest(bundle_path),
                "reviewed_map_T_navigation_map": np.eye(4).tolist(),
            }
        ),
        encoding="utf-8",
    )
    relocalization_path = tmp_path / "relocalization.json"
    relocalization_path.write_text(
        json.dumps(
            {
                "state": "committed",
                "verify_successes": 5,
                "verify_history": [
                    {"ok": True, "drift": {"translation_m": 0.01, "yaw_deg": 0.2}}
                    for _ in range(5)
                ],
                "lidar_occupancy_crosscheck": {
                    "required": True,
                    "ok": True,
                    "target_frame": "navigation_map",
                    "target_from_reviewed_alignment_sha256": digest(alignment_path),
                },
            }
        ),
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["ROS_DOMAIN_ID"] = "50"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/g1_fixed_map_navigation_bridge.py"),
            "--map-yaml", str(yaml_path),
            "--reviewed-viewpoints", str(viewpoints_path),
            "--reference-alignment", str(alignment_path),
            "--relocalization-result", str(relocalization_path),
            "--localization-session-id", "fixture-session",
            "--dispatch-enable-file", str(tmp_path / "absent.dispatch"),
            "--status-output", str(tmp_path / "unused-status.json"),
            "--preflight-only",
        ],
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
    assert json.loads(completed.stdout)["ok"] is True
