#!/usr/bin/env python3
"""Aggregate the G1-offline world-model and object-twin acceptance evidence.

This tool deliberately separates an executable offline chain from live G1
readiness.  Simulator ground truth may be read here because this is a post-run
auditor; it is never an input to mapping, detection, FoundationPose, or the
twin runtime.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-episode", required=True, type=Path)
    parser.add_argument("--bootstrap-report", required=True, type=Path)
    parser.add_argument("--twin-run", required=True, type=Path)
    parser.add_argument("--readiness-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-scene-graph-f1", type=float)
    parser.add_argument("--minimum-free-space-coverage", type=float)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    source = path.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {source}")
    return payload


def nested(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def summarize_positive_seconds(records: Any) -> dict[str, Any]:
    """Summarize per-frame compute time without adding a NumPy dependency."""

    values = sorted(
        float(record["seconds"])
        for record in records or []
        if isinstance(record, dict)
        and isinstance(record.get("seconds"), (int, float))
        and math.isfinite(float(record["seconds"]))
        and float(record["seconds"]) > 0.0
    )
    if not values:
        return {
            "count": 0,
            "median": None,
            "p95": None,
            "max": None,
            "compute_only_effective_hz": None,
        }

    def percentile(fraction: float) -> float:
        position = (len(values) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        weight = position - lower
        return values[lower] * (1.0 - weight) + values[upper] * weight

    return {
        "count": len(values),
        "median": percentile(0.5),
        "p95": percentile(0.95),
        "max": values[-1],
        "compute_only_effective_hz": len(values) / sum(values),
    }


def main() -> int:
    args = parse_args()
    episode = args.semantic_episode.expanduser().resolve()
    twin = args.twin_run.expanduser().resolve()
    paths = {
        "manifest": episode / "episode_manifest.json",
        "capture": episode / "01_capture/summary.json",
        "mapping": episode / "02_mapping/run_summary.json",
        "scene_graph": episode / "03_scene_graph/build_summary.json",
        "experiment": episode / "06_evaluation/experiment_summary.json",
        "navigation": episode / "06_evaluation/navigation_map_metrics.json",
        "world_model_audit": episode / "06_evaluation/world_model_audit.json",
        "fine_inspection": episode
        / "07_incremental_runs/fine_inspection/simulated_fine_inspection_summary.json",
        "bootstrap": args.bootstrap_report.expanduser().resolve(),
        "twin": twin / "acceptance_report.json",
        "readiness": args.readiness_report.expanduser().resolve(),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing acceptance inputs: " + ", ".join(missing))

    data = {name: load(path) for name, path in paths.items()}
    manifest = data["manifest"]
    capture = data["capture"]
    mapping = data["mapping"]
    scene_graph = data["scene_graph"]
    experiment = data["experiment"]
    navigation = data["navigation"]
    audit = data["world_model_audit"]
    fine = data["fine_inspection"]
    bootstrap = data["bootstrap"]
    twin_report = data["twin"]
    readiness = data["readiness"]

    expected_frames = int(mapping.get("expected_frames", 0))
    processed_frames = int(mapping.get("processed_frames", 0))
    fused_frames = int(mapping.get("fused_rgbd_frames", 0))
    captured_frames = int(capture.get("num_frames", 0))
    stop_payload = capture.get("stop_payload") or {}
    algorithmic_success_stop = bool(
        stop_payload.get("success") is True
        and stop_payload.get("completion_status") == "success"
        and int(stop_payload.get("processed_frames", -1)) == captured_frames
    )
    live_lidar = mapping.get("live_lidar_metrics") or {}
    twin_checks = twin_report.get("checks") or {}
    truth_isolation = nested(
        audit,
        "ground_truth_provenance",
        "used_by_mapping_navigation_or_recognition",
        default=True,
    )
    fine_mode = str(fine.get("mode") or "")

    checks: dict[str, bool] = {
        "semantic_episode_finalized": manifest.get("status") == "finalized",
        "capture_completed": int(capture.get("num_frames", 0)) > 0,
        "capture_sensor_warmup_ready": nested(
            capture, "sensor_warmup", "ready", default=False
        )
        is True,
        "capture_keyframe_spacing_passed": nested(
            capture, "trajectory_quality", "keyframe_spacing_pass", default=False
        )
        is True,
        "capture_camera_clearance_passed": nested(
            capture,
            "trajectory_quality",
            "camera_clearance",
            "passed",
            default=False,
        )
        is True,
        "capture_lidar_navigation_warmup_passed": nested(
            capture,
            "trajectory_quality",
            "lidar_navigation_warmup",
            "passed",
            default=False,
        )
        is True,
        "capture_has_no_simulator_selected_fallback_goals": int(
            nested(
                capture,
                "trajectory_quality",
                "oracle_random_fallback_steps",
                default=-1,
            )
        )
        == 0,
        "capture_semantic_labels_not_used": nested(
            capture,
            "sensor_provenance",
            "semantic_labels_used_by_algorithm",
            default=True,
        )
        is False,
        "capture_object_state_not_used": nested(
            capture,
            "sensor_provenance",
            "simulator_object_state_used_by_algorithm",
            default=True,
        )
        is False,
        # A bounded profile may stop before its hard frame ceiling after the
        # sensor-only convergence policy has emitted an audited success stop.
        # In either case every frame actually captured must be processed and
        # fused; a partial/crashed prefix never qualifies through this path.
        "all_expected_rgbd_processed": expected_frames > 0
        and captured_frames > 0
        and processed_frames == captured_frames
        and fused_frames == captured_frames
        and (
            captured_frames == expected_frames
            or algorithmic_success_stop
        ),
        "semantic_rgbd_rejections_zero": int(
            mapping.get("rejected_rgbd_frame_count", -1)
        )
        == 0,
        "semantic_map_nonempty": int(mapping.get("semantic_points", 0)) > 0,
        "sensor_lidar_navigation_used": str(
            mapping.get("navigation_map_source") or ""
        )
        == "omnigibson_planar_lidar_live_occupancy",
        "lidar_ground_truth_not_used": live_lidar.get(
            "ground_truth_traversability_used"
        )
        is False,
        "postrun_navigation_truth_not_used_by_mapping": navigation.get(
            "ground_truth_used_by_mapping"
        )
        is False,
        "scene_graph_nonempty": int(scene_graph.get("object_count", 0)) > 0,
        "postrun_ground_truth_isolated": truth_isolation is False,
        "experiment_finalizer_passed": experiment.get("ok") is True,
        "fine_inspection_is_prepare_only": fine_mode == "prepare_only",
        "active_1080p_inspection_prepared": int(
            fine.get("targets_with_active_1080p_capture", 0)
        )
        > 0
        and int(fine.get("targets_prepared", 0)) > 0,
        "offline_fine_inspection_made_no_vlm_claim": int(
            fine.get("targets_with_verified_vlm_execution", -1)
        )
        == 0,
        "fine_inspection_ground_truth_not_used": fine.get("ground_truth_used")
        is False,
        "coke_bootstrap_passed": bootstrap.get("status") == "PASS",
        "coke_bootstrap_ground_truth_not_used": bootstrap.get(
            "ground_truth_consumed"
        )
        is False,
        "coke_count_is_two_or_three": int(bootstrap.get("candidate_count", 0))
        in {2, 3},
        "object_twin_acceptance_passed": twin_report.get("status") == "PASS",
        "foundationpose_production_service_exercised": twin_checks.get(
            "production_g1_foundationpose_service_exercised"
        )
        is True,
        "foundationpose_truth_isolated": twin_checks.get(
            "isolated_truth_protocol_audit_passed"
        )
        is True,
        "foundationpose_identity_switches_zero": twin_checks.get(
            "operation_identity_switches_zero"
        )
        is True,
        "official_nvblox_online_path_passed": twin_checks.get(
            "official_online_nvblox_mesh_stream_passed"
        )
        is True,
        "omnigibson_twin_passed": twin_checks.get("omnigibson_status_pass")
        is True,
        "g1_joint_stream_applied": twin_checks.get("g1_states_applied") is True,
        "split_rate_object_display_verified": twin_checks.get(
            "object_display_not_mesh_rate_limited"
        )
        is True,
        "offline_workstation_ready": readiness.get("offline_ready") is True,
        "g1_not_contacted_by_offline_audit": readiness.get(
            "g1_contact_attempted"
        )
        is False,
    }

    node_metrics = nested(experiment, "metrics", "node_detection", default={}) or {}
    node_metrics_by_class = (
        nested(experiment, "metrics", "node_detection_by_class", default={}) or {}
    )
    scene_f1 = float(node_metrics.get("f1", 0.0))
    free_coverage = float(navigation.get("free_space_coverage", 0.0))
    optional_quality_gates: dict[str, dict[str, Any]] = {
        "scene_graph_f1": {
            "measured": scene_f1,
            "required": args.minimum_scene_graph_f1,
            "passed": args.minimum_scene_graph_f1 is None
            or scene_f1 >= args.minimum_scene_graph_f1,
        },
        "free_space_coverage": {
            "measured": free_coverage,
            "required": args.minimum_free_space_coverage,
            "passed": args.minimum_free_space_coverage is None
            or free_coverage >= args.minimum_free_space_coverage,
        },
    }
    chain_pass = all(checks.values())
    optional_quality_pass = all(
        bool(value["passed"]) for value in optional_quality_gates.values()
    )
    offline_pass = chain_pass and optional_quality_pass

    live_blockers = [
        {
            "check": name,
            "blocker": value.get("blocker"),
            "detail": value.get("detail"),
        }
        for name, value in (readiness.get("live_only_checks") or {}).items()
        if not value.get("ok", False)
    ]
    fp_eval = twin_report.get("foundationpose_simulated_evaluation") or {}
    fp_metrics = fp_eval.get("metrics") or {}
    environment = twin_report.get("environment_geometry_quality") or {}
    output_payload = {
        "schema_version": "dream/g1-offline-mainline-acceptance/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "OFFLINE_CHAIN_PASS" if offline_pass else "FAIL",
        "offline_chain_pass": offline_pass,
        "live_ready": bool(readiness.get("live_ready", False)),
        "scope": (
            "G1-offline simulator validation only; this report is not evidence of "
            "live sensor, calibration, wireless, localization, or physical pose accuracy."
        ),
        "checks": checks,
        "optional_quality_gates": optional_quality_gates,
        "measured": {
            "semantic_frames": processed_frames,
            "semantic_frame_ceiling": expected_frames,
            "semantic_algorithmic_success_stop": algorithmic_success_stop,
            "semantic_points": int(mapping.get("semantic_points", 0)),
            "semantic_path_length_m": mapping.get("path_length_m"),
            "semantic_per_frame_compute_sec": summarize_positive_seconds(
                mapping.get("frame_logs")
            ),
            "capture_camera_clearance": nested(
                capture, "trajectory_quality", "camera_clearance", default={}
            ),
            "capture_lidar_navigation_warmup": nested(
                capture,
                "trajectory_quality",
                "lidar_navigation_warmup",
                default={},
            ),
            "scene_graph_objects": int(scene_graph.get("object_count", 0)),
            "scene_graph_node_detection": node_metrics,
            "scene_graph_node_detection_by_class": node_metrics_by_class,
            "navigation_free_space_coverage": free_coverage,
            "navigation_known_cell_accuracy": navigation.get(
                "known_cell_accuracy"
            ),
            "fine_inspection_targets_prepared": int(
                fine.get("targets_prepared", 0)
            ),
            "foundationpose_effective_hz_by_target": fp_eval.get(
                "effective_update_rate_hz_by_target"
            ),
            "foundationpose_translation_error_m": fp_metrics.get(
                "translation_error_m"
            ),
            "foundationpose_axial_adds_m": fp_metrics.get(
                "adds_m_axial_symmetry"
            ),
            "foundationpose_sensor_to_estimate_ms": fp_metrics.get(
                "sensor_to_estimate_ms"
            ),
            "nvblox_vertices": environment.get("vertices"),
            "nvblox_triangles": environment.get("triangles"),
            "nvblox_extent_m": environment.get("extent_m"),
            "omnigibson": twin_report.get("omnigibson"),
        },
        "simulation_truth_usage": {
            "algorithm_path": False,
            "postrun_auditor": True,
            "pose_protocol": manifest.get("pose_protocol"),
            "navigation_executor": nested(
                manifest, "sensor_contract", "navigation_execution"
            ),
        },
        "live_blockers": live_blockers,
        "inputs": {name: str(path) for name, path in paths.items()},
    }
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(output_payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output_payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if offline_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
