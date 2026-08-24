from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/finalize_g1_full_twin_run.py"


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def invoke(
    tmp_path: Path,
    *,
    object_hz: float = 8.0,
    initialization_source: str = "external_segmentation_mask",
    require_nvblox: bool = False,
    mesh_bridge_p95_ms: float = 40.0,
    mesh_snapshot_period_sec: float = 60.0,
    mesh_subscription_snapshots: int = 1,
    mesh_subscription_events: int = 1,
    require_pose_accuracy: bool = False,
    pose_translation_p95_m: float = 0.02,
    require_dynamic_depth_filter: bool = False,
    filter_ground_truth_consumed: bool = False,
    ground_gate_open: bool = True,
    ground_gate_enabled: bool = True,
    pose_tf_rejected_packets: int = 0,
    pose_tf_startup_rejected_packets: int | None = None,
    max_pose_tf_rejection_ratio: float = 0.0,
    pose_topic: str = "/dream/teleop/fast_lio_pose_full",
    object_gate_policy: str = (
        "causal_se3_continuity_with_confirmed_reacquisition_and_full_se3_orientation"
    ),
) -> tuple[int, dict]:
    og = write(
        tmp_path / "og.json",
        {
            "status": "PASS",
            "elapsed_wall_sec": 10.0,
            "applied_states": 300,
            "live_g1_verified": True,
            "mock_state_consumed": False,
            "object_applied_estimates": 160,
            "object_rejected_estimates": 0,
            "object_id_to_pool_slot": {"can_1": "slot_1", "can_2": "slot_2"},
            "object_estimate_to_apply_ms": {"count": 160, "p95": 20.0},
            "measured_render_fps": 14.0,
            "nvblox_mesh_bridge_to_apply_ms": {
                "count": 20,
                "p95": mesh_bridge_p95_ms,
            },
            "nvblox_mesh_sync_verified": True,
            "nvblox_mesh_rejected": 0,
            "nvblox_collision_enabled": False,
            "nvblox_collision_api_prim_count": 0,
            "nvblox_mesh_max_updates_per_loop": 1,
        },
    )
    rerun = write(
        tmp_path / "rerun.json",
        {
            "status": "PASS",
            "live_g1_verified": True,
            "mock_state_consumed": False,
            "object_estimates_visualized": 160,
            "object_estimates_rejected": 0,
        },
    )
    pose = write(
        tmp_path / "pose.json",
        {
            "mode": "foundationpose",
            "live_g1_foundationpose_inference_claim": True,
            "foundationpose_estimates": 160,
            "map_object_twin_states": 160,
            "failed_frames": 0,
            "target_count": 2,
            "target_config": [
                {"object_id": "can_1", "initialization_source": initialization_source},
                {"object_id": "can_2", "initialization_source": initialization_source},
            ],
            "effective_estimate_hz_by_object": {"can_1": object_hz, "can_2": object_hz},
            "state_temporal_gate": {
                "policy": object_gate_policy,
                "scene_constraints_applied": False,
                "host_pipeline_age_ms": {"count": 160, "p95": 80.0},
            },
            "navigation_pose_continuity_gate": {
                "policy": "single_authority_causal_se3_continuity",
                "configured_topic": pose_topic,
            },
        },
    )
    pose_tf_payload = {
            "status": "PASS" if pose_tf_rejected_packets == 0 else "FAIL",
            "received_packets": 10000,
            "published_transforms": 10000 - pose_tf_rejected_packets,
            "rejected_packets": pose_tf_rejected_packets,
            "ground_consistency_gate": {
                "enabled": ground_gate_enabled,
                "opened": ground_gate_open,
                "terminal_failure": not ground_gate_open,
                "tf_published_before_gate_open": False,
                "passed_frames": 5 if ground_gate_open else 0,
                "required_consecutive_passes": 5,
            },
        }
    if pose_tf_startup_rejected_packets is not None:
        pose_tf_payload.update(
            {
                "status": "PASS",
                "startup_rejected_packets": pose_tf_startup_rejected_packets,
                "runtime_rejected_packets": 0,
            }
        )
    pose_tf = write(
        tmp_path / "pose_tf.json",
        pose_tf_payload,
    )
    output = tmp_path / "acceptance.json"
    command = [
        sys.executable,
        str(SCRIPT),
        "--omnigibson-report",
        str(og),
        "--rerun-report",
        str(rerun),
        "--foundationpose-report",
        str(pose),
        "--pose-tf-report",
        str(pose_tf),
        "--output",
        str(output),
        "--max-pose-tf-rejection-ratio",
        str(max_pose_tf_rejection_ratio),
    ]
    if require_nvblox:
        mesh = write(
            tmp_path / "mesh.json",
            {
                "status": "PASS",
                "source": "live_ros",
                "require_live": True,
                "measured_input_hz": 4.8,
                "full_snapshot_period_sec": mesh_snapshot_period_sec,
                "subscription_full_snapshots": mesh_subscription_snapshots,
                "subscription_events": mesh_subscription_events,
                "maximum_blocks_per_message": 64,
            },
        )
        command.extend(["--mesh-stream-report", str(mesh), "--require-nvblox"])
    if require_pose_accuracy:
        accuracy = write(
            tmp_path / "accuracy.json",
            {
                "matched_samples": 40,
                "independent_ground_truth": True,
                "ground_truth_provenance": "mocap session fixture metadata",
                "diagnostic_or_fixture_input": False,
                "real_measurement_claim_allowed": True,
                "translation_error_m": {"p95": pose_translation_p95_m},
                "rotation_error_deg": {"p95": 5.0},
            },
        )
        command.extend(
            ["--pose-accuracy-report", str(accuracy), "--require-pose-accuracy"]
        )
    if require_dynamic_depth_filter:
        depth_filter = write(
            tmp_path / "depth_filter.json",
            {
                "status": "PASS",
                "published_filtered_frames": 80,
                "filtered_publish_hz": 8.0,
                "projection_failures": 0,
                "ground_truth_consumed": filter_ground_truth_consumed,
                "raw_rgbd_to_foundationpose_unchanged": True,
                "missing_pose_policy": "do_not_publish_that_depth_frame_to_nvblox",
                "removed_valid_depth_pixels": {"count": 80, "median": 1200},
            },
        )
        command.extend(
            [
                "--dynamic-depth-filter-report",
                str(depth_filter),
                "--require-dynamic-depth-filter",
            ]
        )
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode, json.loads(output.read_text(encoding="utf-8"))


def test_full_twin_finalizer_accepts_measured_nonformal_run(tmp_path: Path) -> None:
    returncode, report = invoke(tmp_path)
    assert returncode == 0
    assert report["status"] == "PASS"
    assert report["pose_accuracy"]["status"] == "NOT_MEASURED"


def test_finalizer_rejects_old_shared_pose_topic(tmp_path: Path) -> None:
    returncode, report = invoke(
        tmp_path, pose_topic="/lidar_odometry/pose_fixed"
    )
    assert returncode == 2
    assert report["checks"]["navigation_pose_topic_isolated"] is False


def test_finalizer_rejects_missing_full_se3_output_gate(tmp_path: Path) -> None:
    returncode, report = invoke(tmp_path, object_gate_policy="legacy_ungated")
    assert returncode == 2
    assert report["checks"]["object_full_se3_temporal_gate_enabled"] is False


def test_nonformal_finalizer_accepts_explicit_small_fail_closed_pose_drop_budget(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        pose_tf_rejected_packets=2,
        max_pose_tf_rejection_ratio=0.001,
    )
    assert returncode == 0
    assert report["checks"]["pose_tf_rejections_within_limit"] is True
    assert report["measured"]["pose_tf_rejection_ratio"] == 0.0002


def test_finalizer_audits_but_excludes_pose_startup_warmup_drops(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        pose_tf_rejected_packets=6,
        pose_tf_startup_rejected_packets=6,
    )
    assert returncode == 0
    assert report["checks"]["pose_tf_rejections_within_limit"] is True
    assert report["measured"]["pose_tf_rejection_ratio"] == 0.0
    assert report["measured"]["pose_tf_startup_rejected_packets"] == 6


def test_nonformal_nvblox_accepts_explicitly_disabled_open_ground_gate(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        require_nvblox=True,
        ground_gate_enabled=False,
    )
    assert returncode == 0
    assert report["checks"]["nvblox_ground_consistency_gate_open"] is True


def test_full_twin_finalizer_rejects_object_rate_below_threshold(tmp_path: Path) -> None:
    returncode, report = invoke(tmp_path, object_hz=3.0)
    assert returncode == 2
    assert "object_rate_meets_minimum" in report["failure_reasons"]


def test_full_twin_finalizer_rejects_manual_roi_as_instance_segmentation(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path, initialization_source="manual_roi_diagnostic_not_segmentation"
    )
    assert returncode == 2
    assert "per_instance_external_masks" in report["failure_reasons"]


def test_full_twin_finalizer_accepts_bounded_nvblox_queue_latency(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(tmp_path, require_nvblox=True)
    assert returncode == 0
    assert report["checks"]["nvblox_queue_latency_measured"] is True


def test_full_twin_finalizer_accepts_subscription_only_mesh_recovery(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        require_nvblox=True,
        mesh_snapshot_period_sec=0.0,
        mesh_subscription_snapshots=1,
    )
    assert returncode == 0
    assert report["checks"]["nvblox_optimized_snapshot_period"] is True
    assert report["checks"]["nvblox_snapshot_recovery_available"] is True


def test_full_twin_finalizer_rejects_mesh_without_recovery_snapshot(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        require_nvblox=True,
        mesh_snapshot_period_sec=0.0,
        mesh_subscription_snapshots=0,
        mesh_subscription_events=0,
    )
    assert returncode == 2
    assert "nvblox_snapshot_recovery_available" in report["failure_reasons"]


def test_full_twin_finalizer_rejects_nvblox_queue_backlog(tmp_path: Path) -> None:
    returncode, report = invoke(
        tmp_path, require_nvblox=True, mesh_bridge_p95_ms=750.0
    )
    assert returncode == 2
    assert "nvblox_queue_latency_within_limit" in report["failure_reasons"]


def test_full_twin_finalizer_rejects_nvblox_when_ground_gate_did_not_open(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path, require_nvblox=True, ground_gate_open=False
    )
    assert returncode == 2
    assert "nvblox_ground_consistency_gate_open" in report["failure_reasons"]


def test_full_twin_finalizer_accepts_independent_pose_accuracy_within_limits(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(tmp_path, require_pose_accuracy=True)
    assert returncode == 0
    assert report["checks"]["pose_accuracy_has_independent_truth"] is True


def test_full_twin_finalizer_rejects_pose_accuracy_outside_limit(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        require_pose_accuracy=True,
        pose_translation_p95_m=0.05,
    )
    assert returncode == 2
    assert "pose_translation_p95_within_limit" in report["failure_reasons"]


def test_full_twin_finalizer_accepts_dynamic_depth_filter(tmp_path: Path) -> None:
    returncode, report = invoke(tmp_path, require_dynamic_depth_filter=True)
    assert returncode == 0
    assert report["checks"]["dynamic_depth_filter_no_ground_truth"] is True
    assert report["measured"]["dynamic_depth_filtered_hz"] == 8.0


def test_full_twin_finalizer_rejects_truth_assisted_depth_filter(
    tmp_path: Path,
) -> None:
    returncode, report = invoke(
        tmp_path,
        require_dynamic_depth_filter=True,
        filter_ground_truth_consumed=True,
    )
    assert returncode == 2
    assert "dynamic_depth_filter_no_ground_truth" in report["failure_reasons"]
