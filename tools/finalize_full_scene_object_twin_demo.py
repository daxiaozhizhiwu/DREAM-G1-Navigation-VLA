#!/usr/bin/env python3
"""Validate and summarize an existing full-scene twin demonstration run."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report is not an object: {path}")
    return value


def video_probe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,avg_frame_rate,duration,nb_frames",
            "-show_entries", "format=duration,size", "-of", "json", str(path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--allow-missing-video",
        action="store_true",
        help="Performance/regression mode only; do not require a desktop recording.",
    )
    args = parser.parse_args()
    run = args.run_dir.expanduser().resolve()
    output = args.output or run / "report.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    og = load(run / "omnigibson/report.json")
    pose = load(run / "foundationpose/service_report.json")
    rerun = load(run / "rerun/report.json")
    online_mesh_path = run / "nvblox_mesh_stream/report.json"
    mesh_replay_path = run / "nvblox_mesh_replay/report.json"
    if online_mesh_path.is_file():
        environment_mode = "online_nvblox"
        scene = load(online_mesh_path)
    elif mesh_replay_path.is_file():
        environment_mode = "saved_nvblox_mesh"
        scene = load(mesh_replay_path)
    else:
        environment_mode = "pointcloud"
        scene = load(run / "scene_evidence_report.json")
    source = load(run / "rgbd_source/source_report.json")
    scene_profile = str(source.get("scene_profile") or "tabletop")
    invalid_mesh_suppressed = bool(
        environment_mode == "saved_nvblox_mesh"
        and scene.get("invalid_geometry_suppressed") is True
    )
    video = run / "full_scene_g1_foundationpose_twin.mp4"
    probe = video_probe(video)
    checks = {
        "omnigibson_status_pass": og.get("status") == "PASS",
        "g1_states_applied": int(og.get("applied_states", 0)) > 0,
        "g1_states_rejected_zero": int(og.get("rejected_states", -1)) == 0,
        "objects_applied": int(og.get("object_applied_estimates", 0)) > 0,
        "objects_rejected_zero": int(og.get("object_rejected_estimates", -1)) == 0,
        "scene_updates_applied": (
            int(og.get("nvblox_mesh_applied", 0)) > 0
            if environment_mode != "pointcloud"
            else int(og.get("scene_evidence_applied", 0)) > 0
        ),
        "scene_updates_rejected_zero": (
            int(og.get("nvblox_mesh_rejected", -1)) == 0
            if environment_mode != "pointcloud"
            else int(og.get("scene_evidence_rejected", -1)) == 0
        ),
        "map_collision_disabled": og.get("map_evidence_collision_enabled") is False,
        "foundationpose_estimates": int(pose.get("estimates", 0)) > 0,
        "foundationpose_failures_zero": int(pose.get("failed_frames", -1)) == 0,
        "estimator_ground_truth_disabled": pose.get("ground_truth_consumed") is False,
        "source_oracle_fields_absent": (
            source.get("frame_contains_instance_mask") is False
            and source.get("frame_contains_object_id") is False
            and source.get("frame_contains_object_pose") is False
        ),
        "rerun_objects_visualized": int(rerun.get("object_estimates_visualized", 0)) > 0,
        "bounded_object_display_interpolation": og.get(
            "object_interpolation_enabled"
        )
        is True
        and int(og.get("object_display_pose_writes", 0)) > 0,
        "visibility_policy_verified": (
            int(source.get("visibility_blackout_frames", 0)) == 0
            if float(source.get("visibility_blackout_sec_per_object", 0.0)) == 0.0
            else int(source.get("visibility_blackout_frames", 0)) > 0
            and int(pose.get("incomplete_proposal_frames", 0)) > 0
        ),
        "video_valid": probe is not None or args.allow_missing_video,
    }
    g1_room_scan = None
    pose_accuracy = None
    production_pose_evaluation = None
    if scene_profile == "room_scan":
        g1_room_scan = load(run / "g1_room_scan/report.json")
        pose_accuracy_path = run / "foundationpose_accuracy.json"
        if pose_accuracy_path.is_file():
            pose_accuracy = load(pose_accuracy_path)
        operation_audit = (
            {} if pose_accuracy is None else pose_accuracy.get("operation_audit") or {}
        )
        operation_translation = operation_audit.get("translation_error_m") or {}
        span = g1_room_scan.get("root_position_span_m") or [0.0, 0.0, 0.0]
        checks.update(
            {
                "room_scan_profile_recorded": source.get("scene_profile")
                == "room_scan",
                "head_camera_follows_scan_trajectory": source.get(
                    "head_camera_pose_source"
                )
                == "shared_room_scan_trajectory"
                and float(source.get("head_camera_path_length_m", 0.0)) >= 8.0,
                "g1_uses_same_source_clock": g1_room_scan.get("clock_source")
                == "omnigibson_rgbd_source"
                and int(g1_room_scan.get("received_clock_messages", 0)) > 0,
                "g1_large_range_scan_measured": float(
                    g1_room_scan.get("root_path_length_m", 0.0)
                )
                >= 8.0
                and float(span[0]) >= 3.5
                and float(span[1]) >= 2.8,
                "object_display_not_mesh_rate_limited": float(
                    og.get("object_display_pose_write_hz", 0.0)
                )
                >= 10.0,
                "omnigibson_switches_to_operation_closeup": og.get(
                    "viewer_operation_camera_switched"
                )
                is True
                and int(og.get("viewer_operation_camera_switch_seq", -1))
                >= int(og.get("viewer_operation_camera_switch_requested_seq", 0)),
            }
        )
        if pose_accuracy is not None:
            checks.update(
                {
                    "operation_identity_switches_zero": int(
                        operation_audit.get("assignment_mismatches", -1)
                    )
                    == 0
                    and int(operation_audit.get("assignment_events", 0)) > 0,
                    "operation_translation_accuracy_measured": float(
                        operation_translation.get("median", float("inf"))
                    )
                    <= 0.03
                    and float(operation_translation.get("p95", float("inf")))
                    <= 0.15,
                }
            )
        else:
            production_evaluation_path = (
                run / "foundationpose_simulated_evaluation.json"
            )
            if production_evaluation_path.is_file():
                production_pose_evaluation = load(production_evaluation_path)
            production_metrics = (
                {}
                if production_pose_evaluation is None
                else production_pose_evaluation.get("metrics") or {}
            )
            production_translation = production_metrics.get(
                "translation_error_m"
            ) or {}
            production_adds = production_metrics.get(
                "adds_m_axial_symmetry"
            ) or {}
            checks.update(
                {
                    "production_g1_foundationpose_service_exercised": (
                        pose.get("mode") == "foundationpose"
                        and int(pose.get("target_count", 0)) in {2, 3}
                        and int(pose.get("foundationpose_estimates", 0)) > 0
                    ),
                    "production_transport_contract_exercised": int(
                        pose.get("g1_transport_contract_frames", 0)
                    )
                    > 0,
                    "simulated_transport_not_claimed_live": (
                        int(pose.get("synthetic_input_frames", 0)) > 0
                        and pose.get("live_g1_foundationpose_inference_claim") is False
                    ),
                    "exact_bootstrap_frame_hash_verified": pose.get(
                        "bootstrap_exact_frame_hash_verified"
                    )
                    is True,
                    "map_pose_published_without_frame_relabelling": int(
                        pose.get("map_pose_available_frames", 0)
                    )
                    > 0
                    and int(
                        (pose.get("map_pose_rules") or {}).get("map_direct", 0)
                    )
                    > 0,
                    "depth_consistency_recovery_enabled": pose.get(
                        "depth_recovery_enabled"
                    )
                    is True,
                    "depth_consistency_recovery_exercised": int(
                        pose.get("depth_reinitializations", 0)
                    )
                    > 0,
                    "depth_recovery_unrecovered_errors_zero": int(
                        pose.get("unrecovered_tracking_errors", -1)
                    )
                    == 0,
                    "isolated_truth_protocol_audit_passed": (
                        production_pose_evaluation is not None
                        and production_pose_evaluation.get("status") == "PASS"
                        and production_pose_evaluation.get(
                            "ground_truth_consumed_by_estimator_or_twin"
                        )
                        is False
                    ),
                    "operation_identity_switches_zero": (
                        production_pose_evaluation is not None
                        and int(
                            production_pose_evaluation.get(
                                "assignment_mismatches", -1
                            )
                        )
                        == 0
                        and int(
                            production_pose_evaluation.get("assignment_events", 0)
                        )
                        > 0
                    ),
                    "operation_translation_accuracy_measured": (
                        float(production_translation.get("median", float("inf")))
                        <= 0.03
                        and float(
                            production_translation.get("p95", float("inf"))
                        )
                        <= 0.15
                    ),
                    "operation_axial_symmetric_adds_measured": float(
                        production_adds.get("p95", float("inf"))
                    )
                    <= 0.15,
                }
            )
    if environment_mode == "online_nvblox":
        bridge = load(run / "nvblox_rgbd_bridge/report.json")
        scene_quality = load(run / "nvblox_scene_quality.json")
        checks.update(
            {
                "official_online_nvblox_mesh_stream_passed": scene.get("status")
                == "PASS",
                "mesh_provenance_is_same_source_simulated_rgbd": scene.get("source")
                == "simulated_rgbd",
                "same_source_rgbd_bridge_passed": bridge.get("status") == "PASS",
                "mapping_camera_pose_from_simulator_sensor": bridge.get(
                    "camera_pose_source"
                )
                == "simulator_sensor_pose_required_for_mapping",
                "mapping_ground_truth_disabled": bridge.get("ground_truth_consumed")
                is False,
                "online_mesh_geometry_matches_source_scene": scene_quality.get(
                    "status"
                )
                == "PASS",
                "online_mesh_ply_saved": (
                    run / "nvblox/reconstruction_mesh.ply"
                ).is_file(),
                "nvblox_triangle_mesh_written_in_omnigibson": int(
                    og.get("nvblox_mesh_written_blocks", 0)
                )
                > 0,
                "nvblox_triangle_blocks_visible_in_rerun": (
                    int(rerun.get("nvblox_mesh_visualized", 0)) > 0
                    and int(rerun.get("nvblox_mesh_current_blocks", 0)) > 0
                ),
                "online_mesh_not_suppressed": scene.get(
                    "invalid_geometry_suppressed"
                )
                is not True,
                "nvblox_triangle_mesh_visual_only": og.get(
                    "nvblox_collision_enabled"
                )
                is False
                and int(og.get("nvblox_collision_api_prim_count", -1)) == 0,
            }
        )
    elif environment_mode == "saved_nvblox_mesh":
        checks.update(
            {
                "saved_nvblox_mesh_replay_passed": scene.get("status") == "PASS",
                "saved_mesh_not_claimed_live": scene.get("live_sensor_claim") is False,
                "saved_mesh_ground_truth_disabled": scene.get("ground_truth_consumed")
                is False,
                "nvblox_triangle_mesh_visual_only": og.get(
                    "nvblox_collision_enabled"
                )
                is False
                and int(og.get("nvblox_collision_api_prim_count", -1)) == 0,
            }
        )
        if invalid_mesh_suppressed:
            checks.update(
                {
                    "invalid_nvblox_geometry_detected": (
                        (scene.get("geometry_quality") or {}).get("status") == "FAIL"
                    ),
                    "invalid_nvblox_mesh_safely_suppressed": (
                        scene.get("safe_visualization") is True
                        and int(scene.get("visualized_triangles", -1)) == 0
                        and int(og.get("nvblox_mesh_written_blocks", -1)) == 0
                        and int(rerun.get("nvblox_mesh_current_blocks", -1)) == 0
                    ),
                }
            )
        else:
            checks["nvblox_triangle_blocks_visible_in_rerun"] = (
                int(rerun.get("nvblox_mesh_visualized", 0)) > 0
                and int(rerun.get("nvblox_mesh_current_blocks", 0)) > 0
            )
    summary = {
        "schema_version": "dream/full-scene-object-twin-demo-report/v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "offline simulation validation; G1 state source is synthetic_mock",
        "checks": checks,
        "ground_truth_consumed_by_estimator_or_twin": False,
        "map_evidence_collision_enabled": False,
        "environment_mode": environment_mode,
        "scene_profile": scene_profile,
        "g1_room_scan": g1_room_scan,
        "foundationpose_accuracy": pose_accuracy,
        "foundationpose_simulated_evaluation": production_pose_evaluation,
        "environment_visualization_action": (
            "online_nvblox_triangle_mesh_displayed"
            if environment_mode == "online_nvblox"
            else scene.get("visualization_action")
        ),
        "environment_geometry_quality": (
            load(run / "nvblox_scene_quality.json")
            if environment_mode == "online_nvblox"
            else scene.get("geometry_quality")
        ),
        "table_asset": og.get("table_asset"),
        "foundationpose": {
            "processed_frames": pose.get("processed_frames"),
            "estimates": pose.get("estimates"),
            "failed_frames": pose.get("failed_frames"),
            "tracking_ms_per_object": pose.get("tracking_ms_per_object"),
            "registration_ms": pose.get("registration_ms"),
            "source_to_estimate_ms": pose.get("source_to_estimate_ms"),
            "association_distance_m": pose.get("association_distance_m"),
            "production_deployment_claim": pose.get("production_deployment_claim"),
        },
        "omnigibson": {
            "applied_g1_states": og.get("applied_states"),
            "applied_object_estimates": og.get("object_applied_estimates"),
            "scene_evidence_applied": og.get("scene_evidence_applied"),
            "nvblox_mesh_applied": og.get("nvblox_mesh_applied"),
            "nvblox_mesh_written_blocks": og.get("nvblox_mesh_written_blocks"),
            "measured_render_fps": og.get("measured_render_fps"),
            "object_estimate_to_apply_ms": og.get("object_estimate_to_apply_ms"),
            "object_display_pose_write_hz": og.get("object_display_pose_write_hz"),
            "object_interpolation_policy": og.get("object_interpolation_policy"),
            "scene_evidence_apply_ms": og.get("scene_evidence_apply_ms"),
            "viewer_sync_verified": og.get("viewer_sync_verified"),
        },
        "rerun": {
            "fk_received": rerun.get("fk_received"),
            "objects_visualized": rerun.get("object_estimates_visualized"),
            "scene_evidence_visualized": rerun.get("scene_evidence_visualized"),
            "nvblox_mesh_visualized": rerun.get("nvblox_mesh_visualized"),
        },
        "scene": scene,
        "video": str(video) if probe is not None else None,
        "video_probe": probe,
        "video_required": not args.allow_missing_video,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
