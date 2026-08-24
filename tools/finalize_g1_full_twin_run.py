#!/usr/bin/env python3
"""Strict P4-P7 acceptance for one live G1 object-level digital-twin run."""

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
        raise ValueError(f"report is not a JSON object: {path}")
    return value


def optional_load(path: Path | None) -> dict[str, Any] | None:
    return None if path is None else load(path)


def minimum_numeric(values: Any) -> float | None:
    if not isinstance(values, dict) or not values:
        return None
    numeric = [float(value) for value in values.values() if value is not None]
    return min(numeric) if numeric else None


def video_probe(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omnigibson-report", type=Path, required=True)
    parser.add_argument("--rerun-report", type=Path, required=True)
    parser.add_argument("--foundationpose-report", type=Path, required=True)
    parser.add_argument("--pose-tf-report", type=Path, required=True)
    parser.add_argument("--attachment-report", type=Path)
    parser.add_argument("--mesh-stream-report", type=Path)
    parser.add_argument("--dynamic-depth-filter-report", type=Path)
    parser.add_argument("--fault-report", type=Path)
    parser.add_argument("--fault-recovery-report", type=Path)
    parser.add_argument("--scene-diff-report", type=Path)
    parser.add_argument("--pose-accuracy-report", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-manipulation", action="store_true")
    parser.add_argument("--require-nvblox", action="store_true")
    parser.add_argument("--require-dynamic-depth-filter", action="store_true")
    parser.add_argument("--require-fault", action="store_true")
    parser.add_argument("--require-scene-diff", action="store_true")
    parser.add_argument("--require-pose-accuracy", action="store_true")
    parser.add_argument("--require-video", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--min-g1-apply-hz", type=float, default=20.0)
    parser.add_argument("--min-object-hz", type=float, default=5.0)
    parser.add_argument("--min-mesh-hz", type=float, default=3.0)
    parser.add_argument("--min-render-fps", type=float, default=10.0)
    parser.add_argument("--max-object-bridge-p95-ms", type=float, default=100.0)
    parser.add_argument("--max-mesh-bridge-p95-ms", type=float, default=500.0)
    parser.add_argument("--max-pose-tf-rejection-ratio", type=float, default=0.0)
    parser.add_argument("--min-pose-accuracy-samples", type=int, default=30)
    parser.add_argument("--max-pose-translation-p95-m", type=float, default=0.03)
    parser.add_argument("--max-pose-rotation-p95-deg", type=float, default=10.0)
    parser.add_argument("--min-video-duration-sec", type=float, default=30.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")
    for name in (
        "min_g1_apply_hz",
        "min_object_hz",
        "min_mesh_hz",
        "min_render_fps",
        "max_object_bridge_p95_ms",
        "max_mesh_bridge_p95_ms",
        "max_pose_translation_p95_m",
        "max_pose_rotation_p95_deg",
        "min_video_duration_sec",
    ):
        if float(getattr(args, name)) <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.min_pose_accuracy_samples < 1:
        parser.error("--min-pose-accuracy-samples must be positive")
    if not 0.0 <= args.max_pose_tf_rejection_ratio <= 1.0:
        parser.error("--max-pose-tf-rejection-ratio must be within [0, 1]")
    if args.require_manipulation and args.attachment_report is None:
        parser.error("--require-manipulation requires --attachment-report")
    if args.require_nvblox and args.mesh_stream_report is None:
        parser.error("--require-nvblox requires --mesh-stream-report")
    if args.require_dynamic_depth_filter and args.dynamic_depth_filter_report is None:
        parser.error(
            "--require-dynamic-depth-filter requires --dynamic-depth-filter-report"
        )
    if args.require_fault and (
        args.fault_report is None or args.fault_recovery_report is None
    ):
        parser.error(
            "--require-fault requires --fault-report and --fault-recovery-report"
        )
    if args.require_scene_diff and args.scene_diff_report is None:
        parser.error("--require-scene-diff requires --scene-diff-report")
    if args.require_pose_accuracy and args.pose_accuracy_report is None:
        parser.error("--require-pose-accuracy requires --pose-accuracy-report")
    if args.require_video and args.video is None:
        parser.error("--require-video requires --video")

    og = load(args.omnigibson_report)
    rerun = load(args.rerun_report)
    pose = load(args.foundationpose_report)
    pose_tf = load(args.pose_tf_report)
    attachment = optional_load(args.attachment_report)
    mesh = optional_load(args.mesh_stream_report)
    depth_filter = optional_load(args.dynamic_depth_filter_report)
    fault = optional_load(args.fault_report)
    fault_recovery = optional_load(args.fault_recovery_report)
    scene_diff = optional_load(args.scene_diff_report)
    accuracy = optional_load(args.pose_accuracy_report)
    probe = video_probe(args.video)

    elapsed = max(float(og.get("elapsed_wall_sec") or 0.0), 1.0e-9)
    g1_apply_hz = int(og.get("applied_states", 0)) / elapsed
    object_hz = minimum_numeric(pose.get("effective_estimate_hz_by_object"))
    render_fps = float(og.get("measured_render_fps") or 0.0)
    bridge_p95 = (og.get("object_estimate_to_apply_ms") or {}).get("p95")
    pose_tf_received = int(pose_tf.get("received_packets", 0))
    pose_tf_published = int(pose_tf.get("published_transforms", 0))
    pose_tf_rejected = int(
        pose_tf.get("runtime_rejected_packets", pose_tf.get("rejected_packets", -1))
    )
    pose_tf_startup_rejected = int(pose_tf.get("startup_rejected_packets", 0))
    pose_tf_runtime_received = max(
        0, pose_tf_received - max(0, pose_tf_startup_rejected)
    )
    pose_tf_rejection_ratio = (
        None
        if pose_tf_runtime_received <= 0 or pose_tf_rejected < 0
        else float(pose_tf_rejected) / float(pose_tf_runtime_received)
    )
    ground_gate = pose_tf.get("ground_consistency_gate") or {}
    ground_gate_enabled = ground_gate.get("enabled") is True
    ground_gate_policy_satisfied = (
        ground_gate.get("opened") is True
        and ground_gate.get("terminal_failure") is False
        and ground_gate.get("tf_published_before_gate_open") is False
        and (
            not ground_gate_enabled
            or int(ground_gate.get("passed_frames", 0))
            >= int(ground_gate.get("required_consecutive_passes", 1))
        )
    )
    pose_tf_rejections_within_limit = (
        pose_tf_rejection_ratio is not None
        and pose_tf_rejection_ratio <= args.max_pose_tf_rejection_ratio
    )
    # A pose packet rejected before publication is fail-closed.  Non-formal,
    # stationary visualization runs may explicitly budget a very small drop
    # ratio without pretending that the rejected packet was synchronized.
    pose_tf_operational = (
        pose_tf_published > 0
        and pose_tf_rejections_within_limit
        and ground_gate_policy_satisfied
    )
    target_count = int(pose.get("target_count", 0))
    target_config = pose.get("target_config") or []
    object_pool = og.get("object_id_to_pool_slot") or {}
    object_temporal_gate = pose.get("state_temporal_gate") or {}
    navigation_pose_gate = pose.get("navigation_pose_continuity_gate") or {}
    configured_pose_topic = navigation_pose_gate.get("configured_topic")

    checks: dict[str, bool] = {
        "foundationpose_real_mode": pose.get("mode") == "foundationpose",
        "foundationpose_live_g1_input": pose.get("live_g1_foundationpose_inference_claim")
        is True,
        "foundationpose_estimates_present": int(pose.get("foundationpose_estimates", 0))
        > 0,
        "foundationpose_failures_zero": int(pose.get("failed_frames", -1)) == 0,
        "foundationpose_map_states_present": int(pose.get("map_object_twin_states", 0))
        > 0,
        "object_full_se3_temporal_gate_enabled": object_temporal_gate.get(
            "policy"
        )
        == "causal_se3_continuity_with_confirmed_reacquisition_and_full_se3_orientation",
        "object_pose_has_no_scene_result_constraints": object_temporal_gate.get(
            "scene_constraints_applied"
        )
        is False,
        "navigation_pose_continuity_gate_enabled": navigation_pose_gate.get(
            "policy"
        )
        == "single_authority_causal_se3_continuity",
        "navigation_pose_topic_isolated": isinstance(configured_pose_topic, str)
        and configured_pose_topic.startswith("/")
        and configured_pose_topic != "/lidar_odometry/pose_fixed",
        "host_pipeline_age_measured": int(
            (object_temporal_gate.get("host_pipeline_age_ms") or {}).get(
                "count", 0
            )
        )
        > 0,
        "target_count_within_supported_dynamic_range": 1 <= target_count <= 32,
        "per_instance_external_masks": len(target_config) == target_count
        and all(
            isinstance(target, dict)
            and target.get("initialization_source") == "external_segmentation_mask"
            for target in target_config
        ),
        "object_rate_meets_minimum": object_hz is not None
        and object_hz >= args.min_object_hz,
        "pose_tf_passed": pose_tf.get("status") == "PASS"
        or (not args.formal and pose_tf_operational),
        "pose_tf_rejections_within_limit": pose_tf_rejections_within_limit,
        "omnigibson_passed": og.get("status") == "PASS",
        "omnigibson_live_g1_verified": og.get("live_g1_verified") is True
        and og.get("mock_state_consumed") is False,
        "g1_rate_meets_minimum": g1_apply_hz >= args.min_g1_apply_hz,
        "objects_applied": int(og.get("object_applied_estimates", 0)) > 0,
        "objects_rejected_zero": int(og.get("object_rejected_estimates", -1)) == 0,
        "object_identity_pool_stable": len(object_pool) == target_count
        and len(set(object_pool.values())) == target_count,
        "object_bridge_latency_measured": bridge_p95 is not None,
        "object_bridge_latency_within_limit": bridge_p95 is not None
        and float(bridge_p95) <= args.max_object_bridge_p95_ms,
        "render_rate_meets_minimum": render_fps >= args.min_render_fps,
        "rerun_passed": rerun.get("status") == "PASS",
        "rerun_live_g1_verified": rerun.get("live_g1_verified") is True
        and rerun.get("mock_state_consumed") is False,
        "rerun_objects_visualized": int(rerun.get("object_estimates_visualized", 0))
        > 0,
        "rerun_object_rejections_zero": int(rerun.get("object_estimates_rejected", -1))
        == 0,
    }
    if pose.get("static_supported_objects") is True:
        checks.update(
            {
                "static_supported_pose_gate_passed": pose.get(
                    "static_supported_output_gate"
                )
                is True,
                "all_static_instances_latched": int(
                    pose.get("static_pose_latches", 0)
                )
                == target_count,
                "static_pose_rejections_zero": not bool(
                    pose.get("static_pose_rejections")
                ),
            }
        )

    if args.require_nvblox:
        assert mesh is not None
        mesh_hz = mesh.get("measured_input_hz")
        snapshot_period_sec = float(mesh.get("full_snapshot_period_sec") or 0.0)
        mesh_bridge_p95 = (og.get("nvblox_mesh_bridge_to_apply_ms") or {}).get(
            "p95"
        )
        checks.update(
            {
                "nvblox_stream_passed": mesh.get("status") == "PASS",
                "nvblox_live_source": mesh.get("source") == "live_ros"
                and mesh.get("require_live") is True,
                "nvblox_rate_meets_minimum": mesh_hz is not None
                and float(mesh_hz) >= args.min_mesh_hz,
                "nvblox_optimized_snapshot_period": snapshot_period_sec == 0.0
                or snapshot_period_sec >= 30.0,
                "nvblox_snapshot_recovery_available": snapshot_period_sec >= 30.0
                or int(mesh.get("subscription_events") or 0) >= 1,
                "nvblox_bounded_chunks": 1
                <= int(mesh.get("maximum_blocks_per_message") or 0)
                <= 64,
                "nvblox_consumer_sync": og.get("nvblox_mesh_sync_verified") is True,
                "nvblox_rejections_zero": int(og.get("nvblox_mesh_rejected", -1))
                == 0,
                "nvblox_queue_latency_measured": mesh_bridge_p95 is not None,
                "nvblox_queue_latency_within_limit": mesh_bridge_p95 is not None
                and float(mesh_bridge_p95) <= args.max_mesh_bridge_p95_ms,
                "nvblox_visual_only": og.get("nvblox_collision_enabled") is False
                and int(og.get("nvblox_collision_api_prim_count", -1)) == 0,
                "nvblox_bounded_consumer_schedule": int(
                    og.get("nvblox_mesh_max_updates_per_loop") or 0
                )
                >= 1,
                "nvblox_ground_consistency_gate_open": (
                    ground_gate_policy_satisfied
                    and (ground_gate_enabled or not args.formal)
                ),
            }
        )
    else:
        mesh_hz = None

    if args.require_dynamic_depth_filter:
        assert depth_filter is not None
        checks.update(
            {
                "dynamic_depth_filter_passed": depth_filter.get("status") == "PASS",
                "dynamic_depth_filter_published": int(
                    depth_filter.get("published_filtered_frames", 0)
                )
                > 0,
                "dynamic_depth_filter_projection_failures_zero": int(
                    depth_filter.get("projection_failures", -1)
                )
                == 0,
                "dynamic_depth_filter_no_ground_truth": depth_filter.get(
                    "ground_truth_consumed"
                )
                is False,
                "dynamic_depth_filter_raw_pose_input_preserved": depth_filter.get(
                    "raw_rgbd_to_foundationpose_unchanged"
                )
                is True,
                "dynamic_depth_filter_fail_closed_on_missing_pose": depth_filter.get(
                    "missing_pose_policy"
                )
                == "do_not_publish_that_depth_frame_to_nvblox",
            }
        )

    if args.require_manipulation:
        assert attachment is not None
        transitions = og.get("object_parent_transitions") or []
        checks.update(
            {
                "attachment_tracker_passed": attachment.get("status") == "PASS",
                "attachment_uses_verified_fk": attachment.get("fk_verified") is True
                and attachment.get("input_authority")
                == "confirmed_grasp_release_plus_verified_g1_fk"
                and int(attachment.get("explicit_map_hand_poses_consumed", -1)) == 0,
                "attach_observed": int(attachment.get("attach_events", 0)) > 0,
                "carried_observed": int(attachment.get("carried_states", 0)) > 0,
                "detach_observed": int(attachment.get("detach_events", 0)) > 0,
                "visual_relocalization_observed": int(
                    attachment.get("visual_relocalizations", 0)
                )
                > 0,
                "support_repair_observed": int(attachment.get("support_repairs", 0))
                > 0,
                "lifecycle_closed": not attachment.get("remaining_attachments")
                and not attachment.get("release_pending_objects"),
                "sim_parent_transition_observed": any(
                    item.get("attachment_link") for item in transitions
                )
                and any(
                    item.get("attachment_link") is None
                    and item.get("tracking_state") == "PLACED"
                    for item in transitions
                ),
            }
        )

    if args.require_fault:
        assert fault is not None
        assert fault_recovery is not None
        checks.update(
            {
                "fault_run_passed": fault.get("status") == "PASS",
                "faults_actually_injected": int(fault.get("dropped_messages", 0)) > 0,
                "fault_transport_resumed": fault.get(
                    "transport_resumption_observed"
                )
                is True,
                "fault_downstream_recovery_verified": fault_recovery.get(
                    "status"
                )
                == "PASS"
                and fault_recovery.get("downstream_twin_recovery_verified") is True,
                "fault_identity_preserved": int(fault.get("id_mutations", -1)) == 0,
                "fault_downstream_identity_preserved": int(
                    fault_recovery.get("identity_mutations", -1)
                )
                == 0,
            }
        )

    if args.require_scene_diff:
        assert scene_diff is not None
        checks.update(
            {
                "pre_post_scene_diff_passed": scene_diff.get("status") == "PASS",
                "pre_post_snapshot_ids_distinct": scene_diff.get("previous_snapshot_id")
                != scene_diff.get("current_snapshot_id"),
                "scene_diff_not_claimed_as_truth": scene_diff.get("interpretation")
                == "scene_graph_delta_not_physical_ground_truth",
            }
        )

    if args.require_pose_accuracy:
        assert accuracy is not None
        translation_p95 = (accuracy.get("translation_error_m") or {}).get("p95")
        rotation_p95 = (accuracy.get("rotation_error_deg") or {}).get("p95")
        checks.update(
            {
                "pose_accuracy_samples_present": int(
                    accuracy.get("matched_samples", 0)
                )
                >= args.min_pose_accuracy_samples,
                "pose_accuracy_has_independent_truth": accuracy.get(
                    "independent_ground_truth"
                )
                is True
                and bool(str(accuracy.get("ground_truth_provenance") or "").strip()),
                "pose_accuracy_not_diagnostic": accuracy.get(
                    "diagnostic_or_fixture_input"
                )
                is False
                and accuracy.get("real_measurement_claim_allowed") is True,
                "pose_translation_p95_within_limit": translation_p95 is not None
                and float(translation_p95) <= args.max_pose_translation_p95_m,
                "pose_rotation_p95_within_limit": rotation_p95 is not None
                and float(rotation_p95) <= args.max_pose_rotation_p95_deg,
            }
        )

    if args.require_video:
        video_streams = [] if probe is None else probe.get("streams") or []
        video_format = {} if probe is None else probe.get("format") or {}
        duration = float(video_format.get("duration") or 0.0)
        checks["video_valid"] = bool(video_streams) and duration >= args.min_video_duration_sec

    if args.formal:
        camera = pose_tf.get("camera_extrinsic") or {}
        alignment = pose_tf.get("map_reference_alignment") or {}
        support_surface = pose.get("depth_recovery_support_surface") or {}
        checks.update(
            {
                "camera_extrinsic_formally_validated": camera.get(
                    "physically_validated_complete_6dof"
                )
                is True,
                "map_reference_alignment_surveyed": alignment.get("readiness")
                == "surveyed",
                "sim_map_calibration_surveyed": og.get("calibration_readiness")
                == "surveyed",
                "source_host_clock_sync_verified": pose.get(
                    "source_host_clock_sync_verified"
                )
                is True,
                "depth_consistency_recovery_enabled": pose.get(
                    "depth_recovery_enabled"
                )
                is True,
                "depth_recovery_support_surface_surveyed": support_surface.get(
                    "readiness"
                )
                == "surveyed",
                "depth_recovery_unrecovered_errors_zero": int(
                    pose.get("unrecovered_tracking_errors", -1)
                )
                == 0,
            }
        )

    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "schema_version": "dream/g1-full-twin-p4-p7-acceptance/v1",
        "status": "PASS" if not failed else "FAIL",
        "formal_acceptance": args.formal,
        "checks": checks,
        "failure_reasons": failed,
        "measured": {
            "g1_apply_hz": g1_apply_hz,
            "object_effective_hz_min": object_hz,
            "nvblox_mesh_input_hz": mesh_hz,
            "nvblox_mesh_block_size_m": (
                None if mesh is None else mesh.get("block_size_m")
            ),
            "render_fps": render_fps,
        "object_state_producer_to_sim_apply_ms": og.get(
            "object_estimate_to_apply_ms"
        ),
        "pose_tf_rejected_packets": pose_tf_rejected,
        "pose_tf_startup_rejected_packets": pose_tf_startup_rejected,
        "pose_tf_rejection_ratio": pose_tf_rejection_ratio,
            "foundationpose_inference_ms": pose.get("foundationpose_inference_ms"),
            "foundationpose_processed_hz": pose.get("measured_processed_hz"),
            "fk_hz": None if attachment is None else attachment.get("measured_fk_hz"),
            "nvblox_mesh_apply_ms": og.get("nvblox_mesh_apply_ms"),
            "nvblox_mesh_bridge_to_apply_ms": og.get(
                "nvblox_mesh_bridge_to_apply_ms"
            ),
            "nvblox_blocks_written": og.get("nvblox_mesh_written_blocks"),
            "nvblox_ground_consistency_gate": pose_tf.get(
                "ground_consistency_gate"
            ),
            "nvblox_identical_blocks_skipped": og.get(
                "nvblox_mesh_skipped_identical_blocks"
            ),
            "dynamic_depth_filtered_hz": (
                None
                if depth_filter is None
                else depth_filter.get("filtered_publish_hz")
            ),
            "dynamic_depth_removed_valid_pixels": (
                None
                if depth_filter is None
                else depth_filter.get("removed_valid_depth_pixels")
            ),
        },
        "targets": {
            "g1_apply_hz_min": args.min_g1_apply_hz,
            "active_object_hz_min": args.min_object_hz,
            "nvblox_mesh_hz_min": args.min_mesh_hz if args.require_nvblox else None,
            "render_fps_min": args.min_render_fps,
        "object_state_producer_to_sim_apply_p95_ms_max": args.max_object_bridge_p95_ms,
        "pose_tf_rejection_ratio_max": args.max_pose_tf_rejection_ratio,
            "nvblox_bridge_to_sim_apply_p95_ms_max": (
                args.max_mesh_bridge_p95_ms if args.require_nvblox else None
            ),
            "pose_accuracy_samples_min": (
                args.min_pose_accuracy_samples
                if args.require_pose_accuracy
                else None
            ),
            "pose_translation_p95_m_max": (
                args.max_pose_translation_p95_m
                if args.require_pose_accuracy
                else None
            ),
            "pose_rotation_p95_deg_max": (
                args.max_pose_rotation_p95_deg
                if args.require_pose_accuracy
                else None
            ),
            "video_duration_sec_min": (
                args.min_video_duration_sec if args.require_video else None
            ),
            "note": "targets are acceptance thresholds; only values under measured are achieved results",
        },
        "pose_accuracy": (
            accuracy
            if accuracy is not None
            else {
                "status": "NOT_MEASURED",
                "reason": "no independently sourced ground-truth stream was supplied",
            }
        ),
        "video": None if args.video is None else str(args.video.resolve()),
        "video_probe": probe,
        "inputs": {
            key: None if value is None else str(value.resolve())
            for key, value in {
                "omnigibson_report": args.omnigibson_report,
                "rerun_report": args.rerun_report,
                "foundationpose_report": args.foundationpose_report,
                "pose_tf_report": args.pose_tf_report,
                "attachment_report": args.attachment_report,
                "mesh_stream_report": args.mesh_stream_report,
                "dynamic_depth_filter_report": args.dynamic_depth_filter_report,
                "fault_report": args.fault_report,
                "fault_recovery_report": args.fault_recovery_report,
                "scene_diff_report": args.scene_diff_report,
                "pose_accuracy_report": args.pose_accuracy_report,
            }.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
