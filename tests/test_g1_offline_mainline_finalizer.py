from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def create_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    episode = tmp_path / "episode"
    write_json(
        episode / "episode_manifest.json",
        {
            "status": "finalized",
            "pose_protocol": "oracle",
            "sensor_contract": {"navigation_execution": "test Nav2 proxy"},
        },
    )
    write_json(
        episode / "01_capture/summary.json",
        {
            "num_frames": 20,
            "sensor_warmup": {"ready": True},
            "trajectory_quality": {
                "keyframe_spacing_pass": True,
                "oracle_random_fallback_steps": 0,
                "camera_clearance": {"passed": True},
                "lidar_navigation_warmup": {"passed": True},
            },
            "sensor_provenance": {
                "semantic_labels_used_by_algorithm": False,
                "simulator_object_state_used_by_algorithm": False,
            },
        },
    )
    write_json(
        episode / "02_mapping/run_summary.json",
        {
            "expected_frames": 20,
            "processed_frames": 20,
            "fused_rgbd_frames": 20,
            "rejected_rgbd_frame_count": 0,
            "semantic_points": 100,
            "path_length_m": 4.0,
            "frame_logs": [
                {"obs_id": 0, "seconds": 0.5},
                {"obs_id": 1, "seconds": 1.0},
                {"obs_id": 2, "seconds": 1.5},
            ],
            "navigation_map_source": "omnigibson_planar_lidar_live_occupancy",
            "live_lidar_metrics": {"ground_truth_traversability_used": False},
        },
    )
    write_json(episode / "03_scene_graph/build_summary.json", {"object_count": 2})
    write_json(
        episode / "06_evaluation/experiment_summary.json",
        {"ok": True, "metrics": {"node_detection": {"f1": 0.5}}},
    )
    write_json(
        episode / "06_evaluation/navigation_map_metrics.json",
        {
            "ground_truth_used_by_mapping": False,
            "free_space_coverage": 0.6,
            "known_cell_accuracy": 0.8,
        },
    )
    write_json(
        episode / "06_evaluation/world_model_audit.json",
        {
            "ground_truth_provenance": {
                "used_by_mapping_navigation_or_recognition": False
            }
        },
    )
    write_json(
        episode
        / "07_incremental_runs/fine_inspection/simulated_fine_inspection_summary.json",
        {
            "mode": "prepare_only",
            "ground_truth_used": False,
            "targets_prepared": 1,
            "targets_with_active_1080p_capture": 1,
            "targets_with_verified_vlm_execution": 0,
        },
    )
    bootstrap = tmp_path / "bootstrap.json"
    write_json(
        bootstrap,
        {"status": "PASS", "ground_truth_consumed": False, "candidate_count": 3},
    )
    twin = tmp_path / "twin"
    write_json(
        twin / "acceptance_report.json",
        {
            "status": "PASS",
            "checks": {
                "production_g1_foundationpose_service_exercised": True,
                "isolated_truth_protocol_audit_passed": True,
                "operation_identity_switches_zero": True,
                "official_online_nvblox_mesh_stream_passed": True,
                "omnigibson_status_pass": True,
                "g1_states_applied": True,
                "object_display_not_mesh_rate_limited": True,
            },
        },
    )
    readiness = tmp_path / "readiness.json"
    write_json(
        readiness,
        {
            "offline_ready": True,
            "live_ready": False,
            "g1_contact_attempted": False,
            "live_only_checks": {
                "camera": {"ok": False, "blocker": "calibrate", "detail": "off"}
            },
        },
    )
    return episode, bootstrap, twin, readiness, tmp_path / "acceptance.json"


def run_finalizer(paths: tuple[Path, Path, Path, Path, Path]) -> subprocess.CompletedProcess:
    episode, bootstrap, twin, readiness, output = paths
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/finalize_g1_offline_mainline.py"),
            "--semantic-episode",
            str(episode),
            "--bootstrap-report",
            str(bootstrap),
            "--twin-run",
            str(twin),
            "--readiness-report",
            str(readiness),
            "--output",
            str(output),
        ],
        check=False,
        text=True,
        capture_output=True,
    )


def test_offline_chain_pass_is_not_live_ready(tmp_path: Path) -> None:
    paths = create_inputs(tmp_path)
    completed = run_finalizer(paths)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(paths[-1].read_text(encoding="utf-8"))
    assert report["status"] == "OFFLINE_CHAIN_PASS"
    assert report["offline_chain_pass"] is True
    assert report["live_ready"] is False
    assert report["live_blockers"][0]["blocker"] == "calibrate"
    timing = report["measured"]["semantic_per_frame_compute_sec"]
    assert timing["count"] == 3
    assert timing["median"] == 1.0
    assert timing["compute_only_effective_hz"] == 1.0


def test_ground_truth_leak_fails_acceptance(tmp_path: Path) -> None:
    paths = create_inputs(tmp_path)
    audit_path = paths[0] / "06_evaluation/world_model_audit.json"
    write_json(
        audit_path,
        {
            "ground_truth_provenance": {
                "used_by_mapping_navigation_or_recognition": True
            }
        },
    )
    completed = run_finalizer(paths)
    assert completed.returncode == 2
    report = json.loads(paths[-1].read_text(encoding="utf-8"))
    assert report["offline_chain_pass"] is False
    assert report["checks"]["postrun_ground_truth_isolated"] is False


def test_audited_algorithmic_success_stop_accepts_all_captured_frames(
    tmp_path: Path,
) -> None:
    paths = create_inputs(tmp_path)
    capture_path = paths[0] / "01_capture/summary.json"
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    capture["stop_payload"] = {
        "success": True,
        "completion_status": "success",
        "processed_frames": 20,
        "reason": "world_model_converged",
    }
    write_json(capture_path, capture)
    mapping_path = paths[0] / "02_mapping/run_summary.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping["expected_frames"] = 600
    write_json(mapping_path, mapping)

    completed = run_finalizer(paths)

    assert completed.returncode == 0, completed.stderr
    report = json.loads(paths[-1].read_text(encoding="utf-8"))
    assert report["checks"]["all_expected_rgbd_processed"] is True
    assert report["measured"]["semantic_frame_ceiling"] == 600
    assert report["measured"]["semantic_algorithmic_success_stop"] is True


def test_partial_stop_does_not_accept_short_prefix(tmp_path: Path) -> None:
    paths = create_inputs(tmp_path)
    capture_path = paths[0] / "01_capture/summary.json"
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    capture["stop_payload"] = {
        "success": False,
        "completion_status": "partial_failure",
        "processed_frames": 20,
    }
    write_json(capture_path, capture)
    mapping_path = paths[0] / "02_mapping/run_summary.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping["expected_frames"] = 600
    write_json(mapping_path, mapping)

    completed = run_finalizer(paths)

    assert completed.returncode == 2
    report = json.loads(paths[-1].read_text(encoding="utf-8"))
    assert report["checks"]["all_expected_rgbd_processed"] is False
