#!/usr/bin/env python3
"""Evaluate identical-object tracking with a fixed offline ID mapping."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    IDENTICAL_ESTIMATE_SCHEMA_VERSION,
    SOURCE_TRUTH_IDS,
    TRACK_IDS,
)
from dream.twin.pose_validation_demo import angular_error_deg, pose_matrix  # noqa: E402
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def truth_poses(item: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        str(obj["source_truth_id"]): np.asarray(obj["world_T_object"], dtype=np.float64)
        for obj in item["objects"]
    }


def predicted_pose(item: dict[str, Any]) -> np.ndarray:
    state = ObjectTwinState.from_dict(item["state"])
    return pose_matrix(state.position_m, state.quaternion_xyzw)


def fixed_initial_mapping(
    estimates_by_frame: dict[int, list[dict[str, Any]]],
    truth_by_frame: dict[int, dict[str, Any]],
) -> tuple[int, dict[str, str], dict[str, float]]:
    for frame_seq in sorted(estimates_by_frame):
        items = estimates_by_frame[frame_seq]
        by_track = {str(item["state"]["object_id"]): item for item in items}
        if set(by_track) != set(TRACK_IDS) or frame_seq not in truth_by_frame:
            continue
        actual = truth_poses(truth_by_frame[frame_seq])
        if set(actual) != set(SOURCE_TRUTH_IDS):
            continue
        predicted = np.asarray(
            [predicted_pose(by_track[track])[:3, 3] for track in TRACK_IDS], dtype=np.float64
        )
        truth_positions = np.asarray(
            [actual[truth_id][:3, 3] for truth_id in SOURCE_TRUTH_IDS], dtype=np.float64
        )
        costs = np.linalg.norm(predicted[:, None, :] - truth_positions[None, :, :], axis=2)
        rows, cols = linear_sum_assignment(costs)
        mapping = {TRACK_IDS[row]: SOURCE_TRUTH_IDS[col] for row, col in zip(rows, cols)}
        distances = {TRACK_IDS[row]: float(costs[row, col]) for row, col in zip(rows, cols)}
        return frame_seq, mapping, distances
    raise RuntimeError("no frame contains all three track estimates and all three truth instances")


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--estimates", required=True, type=Path)
    parser.add_argument("--twin-acks", type=Path)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--source-report", required=True, type=Path)
    parser.add_argument("--service-report", required=True, type=Path)
    parser.add_argument("--twin-report", type=Path)
    parser.add_argument("--omnigibson-object-states", type=Path)
    parser.add_argument("--omnigibson-report", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--operation-start-frame",
        type=int,
        default=0,
        help="First source frame included in the operation-only identity/pose audit.",
    )
    parser.add_argument(
        "--asset-profile",
        choices=("temporary_proxy", "coke_can_v1"),
        default="temporary_proxy",
    )
    args = parser.parse_args()
    legacy_twin = args.twin_acks is not None or args.twin_report is not None
    omnigibson_twin = (
        args.omnigibson_object_states is not None or args.omnigibson_report is not None
    )
    if legacy_twin == omnigibson_twin:
        parser.error(
            "provide either --twin-acks/--twin-report or "
            "--omnigibson-object-states/--omnigibson-report"
        )
    if legacy_twin and (args.twin_acks is None or args.twin_report is None):
        parser.error("legacy evaluation requires both twin inputs")
    if omnigibson_twin and (
        args.omnigibson_object_states is None or args.omnigibson_report is None
    ):
        parser.error("OmniGibson evaluation requires both OmniGibson inputs")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation: {args.output}")

    truth_by_frame = {
        int(item["source_frame_seq"]): item
        for item in read_jsonl(args.ground_truth)
        if item.get("message_type") == "GROUND_TRUTH"
    }
    estimates = [
        item
        for item in read_jsonl(args.estimates)
        if item.get("message_type") == "ESTIMATE"
        and item.get("schema_version") == IDENTICAL_ESTIMATE_SCHEMA_VERSION
    ]
    estimates_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in estimates:
        estimates_by_frame[int(item["source_frame_seq"])].append(item)
    if args.twin_acks is not None:
        acks = {
            int(item["estimate_seq"]): item
            for item in read_jsonl(args.twin_acks)
            if item.get("message_type") == "TWIN_ACK"
            and item.get("estimate_seq") is not None
        }
    else:
        assert args.omnigibson_object_states is not None
        estimate_key_to_seq = {
            (
                int(item["source_frame_seq"]),
                str(item["state"]["object_id"]),
                int(item["inference_finished_ns"]),
            ): int(item["estimate_seq"])
            for item in estimates
        }
        acks = {}
        for item in read_jsonl(args.omnigibson_object_states):
            key = (
                int(item.get("source_frame_seq", -1)),
                str(item.get("object_id") or ""),
                int(item.get("estimate_finished_ns") or -1),
            )
            estimate_seq = estimate_key_to_seq.get(key)
            if estimate_seq is None:
                continue
            acks[estimate_seq] = {
                "message_type": "TWIN_ACK",
                "estimate_seq": estimate_seq,
                "status": item.get("status"),
                "applied_ns": item.get("applied_ns"),
            }
    source_report = read_json(args.source_report)
    service_report = read_json(args.service_report)
    twin_report = read_json(
        args.twin_report
        if args.twin_report is not None
        else args.omnigibson_report  # type: ignore[arg-type]
    )
    mapping_frame, locked_mapping, mapping_distances = fixed_initial_mapping(
        estimates_by_frame, truth_by_frame
    )

    mesh = trimesh.load(args.mesh, force="mesh")
    mesh_points = np.asarray(mesh.vertices, dtype=np.float64)
    if len(mesh_points) > 2000:
        mesh_points = mesh_points[
            np.linspace(0, len(mesh_points) - 1, 2000).astype(np.int64)
        ]
    translation_errors: list[float] = []
    rotation_errors: list[float] = []
    add_errors: list[float] = []
    adds_errors: list[float] = []
    sensor_to_estimate: list[float] = []
    estimate_to_twin: list[float] = []
    sensor_to_twin: list[float] = []
    association_distances: list[float] = []
    per_track_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    stamps_by_track: dict[str, list[int]] = defaultdict(list)
    matched_frames_by_track: dict[str, set[int]] = defaultdict(set)
    unmatched_estimates = 0
    exact_pose_matches = 0
    acknowledged = 0
    rejected_acks = 0
    estimate_oracle_flags = 0
    frame_assignment_mismatches = 0
    frame_assignment_events = 0
    mismatch_by_track = {track_id: 0 for track_id in TRACK_IDS}
    previous_instant_mapping: dict[str, str] | None = None
    mapping_change_events = 0
    operation_translation_errors: list[float] = []
    operation_assignment_events = 0
    operation_assignment_mismatches = 0

    for frame_seq in sorted(estimates_by_frame):
        items = estimates_by_frame[frame_seq]
        gt_item = truth_by_frame.get(frame_seq)
        if gt_item is None:
            unmatched_estimates += len(items)
            continue
        actual_by_truth = truth_poses(gt_item)
        by_track = {str(item["state"]["object_id"]): item for item in items}
        common_tracks = [track for track in TRACK_IDS if track in by_track]
        if common_tracks:
            predicted_positions = np.asarray(
                [predicted_pose(by_track[track])[:3, 3] for track in common_tracks],
                dtype=np.float64,
            )
            actual_positions = np.asarray(
                [actual_by_truth[truth_id][:3, 3] for truth_id in SOURCE_TRUTH_IDS],
                dtype=np.float64,
            )
            costs = np.linalg.norm(
                predicted_positions[:, None, :] - actual_positions[None, :, :], axis=2
            )
            rows, cols = linear_sum_assignment(costs)
            instantaneous = {
                common_tracks[row]: SOURCE_TRUTH_IDS[col] for row, col in zip(rows, cols)
            }
            frame_assignment_events += len(instantaneous)
            if frame_seq >= args.operation_start_frame:
                operation_assignment_events += len(instantaneous)
            for track, truth_id in instantaneous.items():
                if locked_mapping.get(track) != truth_id:
                    frame_assignment_mismatches += 1
                    mismatch_by_track[track] += 1
                    if frame_seq >= args.operation_start_frame:
                        operation_assignment_mismatches += 1
            if previous_instant_mapping is not None:
                mapping_change_events += sum(
                    previous_instant_mapping.get(track) != instantaneous.get(track)
                    for track in set(previous_instant_mapping).intersection(instantaneous)
                )
            previous_instant_mapping = instantaneous

        for item in items:
            state = ObjectTwinState.from_dict(item["state"])
            track_id = state.object_id
            truth_id = locked_mapping.get(track_id)
            actual = actual_by_truth.get(truth_id) if truth_id is not None else None
            if actual is None:
                unmatched_estimates += 1
                continue
            predicted = pose_matrix(state.position_m, state.quaternion_xyzw)
            translation = float(np.linalg.norm(predicted[:3, 3] - actual[:3, 3]))
            rotation = angular_error_deg(predicted, actual)
            predicted_points = transform_points(predicted, mesh_points)
            actual_points = transform_points(actual, mesh_points)
            add = float(np.mean(np.linalg.norm(predicted_points - actual_points, axis=1)))
            adds = float(np.mean(cKDTree(actual_points).query(predicted_points, k=1)[0]))
            if np.array_equal(predicted, actual):
                exact_pose_matches += 1
            translation_errors.append(translation)
            if frame_seq >= args.operation_start_frame:
                operation_translation_errors.append(translation)
            rotation_errors.append(rotation)
            add_errors.append(add)
            adds_errors.append(adds)
            per_track_values[track_id]["translation_error_m"].append(translation)
            per_track_values[track_id]["rotation_error_deg"].append(rotation)
            per_track_values[track_id]["add_m"].append(add)
            per_track_values[track_id]["adds_m"].append(adds)
            sensor_to_estimate.append(float(item["source_to_estimate_ms"]))
            distance = item.get("association", {}).get("distance_m")
            if distance is not None:
                association_distances.append(float(distance))
            stamps_by_track[track_id].append(int(item["sensor_stamp_ns"]))
            matched_frames_by_track[track_id].add(frame_seq)
            if (
                item.get("object_identity_received_from_source") is not False
                or item.get("instance_mask_received_from_source") is not False
                or item.get("ground_truth_consumed") is not False
            ):
                estimate_oracle_flags += 1
            ack = acks.get(int(item["estimate_seq"]))
            if ack is not None:
                if ack.get("status") == "APPLIED":
                    acknowledged += 1
                    estimate_to_twin.append(
                        max(
                            0.0,
                            (int(ack["applied_ns"]) - int(item["inference_finished_ns"]))
                            * 1.0e-6,
                        )
                    )
                    sensor_to_twin.append(
                        max(
                            0.0,
                            (int(ack["applied_ns"]) - int(item["sensor_stamp_ns"]))
                            * 1.0e-6,
                        )
                    )
                else:
                    rejected_acks += 1

    update_rates: dict[str, float | None] = {}
    frame_coverage: dict[str, float] = {}
    source_frame_count = int(source_report.get("frames", len(truth_by_frame)))
    for track_id in TRACK_IDS:
        stamps = sorted(set(stamps_by_track[track_id]))
        duration = (stamps[-1] - stamps[0]) * 1.0e-9 if len(stamps) > 1 else 0.0
        update_rates[track_id] = None if duration <= 0 else (len(stamps) - 1) / duration
        frame_coverage[track_id] = len(matched_frames_by_track[track_id]) / max(
            1, source_frame_count
        )

    source_contract_ok = all(
        source_report.get(key) is expected
        for key, expected in {
            "all_instances_same_geometry": True,
            "all_instances_same_color": True,
            "all_instances_same_semantic_class": True,
            "frame_contains_object_id": False,
            "frame_contains_instance_mask": False,
            "frame_contains_object_pose": False,
            "ground_truth_used_by_estimator": False,
        }.items()
    )
    service_contract_ok = (
        service_report.get("forbidden_oracle_fields_seen") == []
        and service_report.get("object_identity_received_from_source") is False
        and service_report.get("instance_mask_received_from_source") is False
        and service_report.get("ground_truth_consumed") is False
    )
    twin_contract_ok = (
        twin_report.get("ground_truth_consumed") is False
        and twin_report.get("rejected") == 0
        if args.twin_report is not None
        else int(twin_report.get("object_rejected_estimates", -1)) == 0
    )
    identity_oracle_audit_passed = (
        source_contract_ok
        and service_contract_ok
        and twin_contract_ok
        and estimate_oracle_flags == 0
        and exact_pose_matches == 0
    )
    report = {
        "schema_version": "dream/foundationpose-identical-twin-evaluation/v1",
        "scope": (
            "three identical measured Coke-can assets; real FoundationPose runtime on OmniGibson synthetic RGB-D"
            if args.asset_profile == "coke_can_v1"
            else "three identical temporary bottles; real FoundationPose runtime on OmniGibson synthetic RGB-D"
        ),
        "matched_estimates": len(translation_errors),
        "unmatched_estimates": unmatched_estimates,
        "source_frames": source_frame_count,
        "fixed_identity_mapping": locked_mapping,
        "mapping_locked_at_source_frame": mapping_frame,
        "mapping_lock_translation_distance_m": mapping_distances,
        "identity_switch_audit": {
            "method": "fixed initial mapping compared with per-frame global Hungarian mapping",
            "assignment_events": frame_assignment_events,
            "assignment_mismatches": frame_assignment_mismatches,
            "assignment_mismatch_rate": (
                None
                if frame_assignment_events == 0
                else frame_assignment_mismatches / frame_assignment_events
            ),
            "mapping_change_events": mapping_change_events,
            "mismatches_by_track": mismatch_by_track,
        },
        "operation_audit": {
            "start_source_frame": args.operation_start_frame,
            "translation_error_m": stats(operation_translation_errors),
            "assignment_events": operation_assignment_events,
            "assignment_mismatches": operation_assignment_mismatches,
            "assignment_mismatch_rate": (
                None
                if operation_assignment_events == 0
                else operation_assignment_mismatches / operation_assignment_events
            ),
        },
        "translation_error_m": stats(translation_errors),
        "rotation_error_deg": stats(rotation_errors),
        "add_m": stats(add_errors),
        "adds_m": stats(adds_errors),
        "association_distance_m": stats(association_distances),
        "sensor_to_estimate_ms": stats(sensor_to_estimate),
        "estimate_to_twin_ms": stats(estimate_to_twin),
        "sensor_to_twin_ms": stats(sensor_to_twin),
        "effective_update_rate_hz_by_track": update_rates,
        "source_frame_coverage_by_track": frame_coverage,
        "acknowledged_estimates": acknowledged,
        "missing_acknowledgements": len(translation_errors) - acknowledged - rejected_acks,
        "rejected_acknowledgements": rejected_acks,
        "per_track": {
            track_id: {metric: stats(values) for metric, values in metrics.items()}
            for track_id, metrics in sorted(per_track_values.items())
        },
        "anti_cheat_audit": {
            "passed": identity_oracle_audit_passed,
            "source_contract_passed": source_contract_ok,
            "service_contract_passed": service_contract_ok,
            "twin_contract_passed": twin_contract_ok,
            "estimate_oracle_flag_violations": estimate_oracle_flags,
            "exact_predicted_ground_truth_pose_matches": exact_pose_matches,
            "estimator_ground_truth_endpoint": None,
            "ground_truth_provenance": "separate source log/port; consumed only by this offline evaluator",
        },
        "identity_oracle_audit_passed": identity_oracle_audit_passed,
        "temporary_asset": args.asset_profile == "temporary_proxy",
        "real_g1_claim": False,
        "production_deployment_claim": False,
        "real_measurement_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    success = (
        bool(translation_errors)
        and unmatched_estimates == 0
        and acknowledged == len(translation_errors)
        and rejected_acks == 0
        and set(locked_mapping) == set(TRACK_IDS)
        and identity_oracle_audit_passed
    )
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
