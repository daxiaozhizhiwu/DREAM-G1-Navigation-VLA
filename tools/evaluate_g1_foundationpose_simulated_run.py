#!/usr/bin/env python3
"""Evaluate the production G1 FoundationPose service on isolated sim truth.

Ground truth is read only by this post-run evaluator.  The service and both
visualizers receive no object identity or pose oracle.
"""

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
from scipy.spatial.transform import Rotation


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pose_metrics(
    predicted: np.ndarray, actual: np.ndarray, vertices: np.ndarray
) -> dict[str, float]:
    translation = float(np.linalg.norm(predicted[:3, 3] - actual[:3, 3]))
    rotation = float(
        np.degrees(
            Rotation.from_matrix(predicted[:3, :3] @ actual[:3, :3].T).magnitude()
        )
    )
    predicted_points = vertices @ predicted[:3, :3].T + predicted[:3, 3]
    actual_points = vertices @ actual[:3, :3].T + actual[:3, 3]
    add = float(np.mean(np.linalg.norm(predicted_points - actual_points, axis=1)))
    adds = float(np.mean(cKDTree(actual_points).query(predicted_points, k=1)[0]))
    return {
        "translation_error_m": translation,
        "rotation_error_deg_raw": rotation,
        "add_m": add,
        "adds_m_axial_symmetry": adds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--service-frames", required=True, type=Path)
    parser.add_argument("--service-report", required=True, type=Path)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--motion-start-frame", type=int, default=384)
    parser.add_argument("--source-rate-hz", type=float, default=8.0)
    parser.add_argument("--phase-duration-sec", type=float, default=16.0)
    parser.add_argument("--maximum-mesh-samples", type=int, default=1200)
    parser.add_argument("--maximum-translation-median-m", type=float, default=0.03)
    parser.add_argument("--maximum-translation-p95-m", type=float, default=0.15)
    parser.add_argument("--maximum-axial-adds-p95-m", type=float, default=0.15)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing existing output: {args.output}")

    truth = {
        int(item["source_frame_seq"]): {
            str(obj["source_truth_id"]): np.asarray(
                obj["world_T_object"], dtype=np.float64
            )
            for obj in item["objects"]
        }
        for item in read_jsonl(args.ground_truth)
        if item.get("message_type") == "GROUND_TRUTH"
    }
    records = read_jsonl(args.service_frames)
    estimates_by_frame: dict[int, dict[str, dict[str, Any]]] = {}
    for record in records:
        estimates = record.get("estimates") or []
        if not estimates:
            continue
        seq = int(record["seq"])
        estimates_by_frame[seq] = {
            str(value["object_id"]): value
            for value in estimates
            if value.get("map_T_object") is not None
        }
    first_seq = next(
        (
            seq
            for seq in sorted(estimates_by_frame)
            if seq in truth and len(estimates_by_frame[seq]) >= 2
        ),
        None,
    )
    if first_seq is None:
        raise RuntimeError("no frame contains map-frame estimates and isolated truth")
    target_ids = sorted(estimates_by_frame[first_seq])
    truth_ids = sorted(truth[first_seq])
    predicted_positions = np.asarray(
        [
            np.asarray(estimates_by_frame[first_seq][key]["map_T_object"])[
                :3, 3
            ]
            for key in target_ids
        ]
    )
    actual_positions = np.asarray([truth[first_seq][key][:3, 3] for key in truth_ids])
    costs = np.linalg.norm(
        predicted_positions[:, None, :] - actual_positions[None, :, :], axis=2
    )
    rows, cols = linear_sum_assignment(costs)
    locked_mapping = {target_ids[row]: truth_ids[col] for row, col in zip(rows, cols)}

    mesh = trimesh.load(args.mesh.expanduser().resolve(), force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) > args.maximum_mesh_samples:
        indices = np.linspace(
            0, len(vertices) - 1, args.maximum_mesh_samples, dtype=np.int64
        )
        vertices = vertices[indices]
    values: dict[str, list[float]] = defaultdict(list)
    by_target: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_phase: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    assignment_events = 0
    assignment_mismatches = 0
    matched_frames: set[int] = set()
    stamps_by_target: dict[str, list[int]] = defaultdict(list)
    for seq in sorted(estimates_by_frame):
        if seq not in truth:
            continue
        frame_values = estimates_by_frame[seq]
        current_targets = [key for key in target_ids if key in frame_values]
        if not current_targets:
            continue
        predicted = np.asarray(
            [np.asarray(frame_values[key]["map_T_object"])[:3, 3] for key in current_targets]
        )
        actual_ids = sorted(truth[seq])
        actual = np.asarray([truth[seq][key][:3, 3] for key in actual_ids])
        frame_costs = np.linalg.norm(predicted[:, None, :] - actual[None, :, :], axis=2)
        frame_rows, frame_cols = linear_sum_assignment(frame_costs)
        instantaneous = {
            current_targets[row]: actual_ids[col]
            for row, col in zip(frame_rows, frame_cols)
        }
        assignment_events += len(instantaneous)
        assignment_mismatches += sum(
            locked_mapping.get(key) != value for key, value in instantaneous.items()
        )
        matched_frames.add(seq)
        if seq < args.motion_start_frame:
            phase_name = "bootstrap_static"
        else:
            phase_index = int(
                ((seq - args.motion_start_frame) / args.source_rate_hz)
                // args.phase_duration_sec
            )
            phase_name = f"can_{min(phase_index + 1, len(target_ids)):03d}_motion"
        for target_id in current_targets:
            truth_id = locked_mapping[target_id]
            estimate = frame_values[target_id]
            metric = pose_metrics(
                np.asarray(estimate["map_T_object"], dtype=np.float64),
                truth[seq][truth_id],
                vertices,
            )
            for name, number in metric.items():
                values[name].append(number)
                by_target[target_id][name].append(number)
                by_phase[phase_name][name].append(number)
            stamp = estimate.get("sensor_stamp") or {}
            sensor_ns = int(stamp.get("sec", 0)) * 1_000_000_000 + int(
                stamp.get("nanosec", 0)
            )
            finished_ns = int(estimate.get("finished_ns") or 0)
            if sensor_ns > 0:
                stamps_by_target[target_id].append(sensor_ns)
                if finished_ns >= sensor_ns:
                    latency = (finished_ns - sensor_ns) * 1.0e-6
                    values["sensor_to_estimate_ms"].append(latency)
                    by_target[target_id]["sensor_to_estimate_ms"].append(latency)

    service = json.loads(args.service_report.read_text(encoding="utf-8"))
    rates = {}
    for target_id, stamps in stamps_by_target.items():
        unique = sorted(set(stamps))
        duration = (unique[-1] - unique[0]) * 1.0e-9 if len(unique) > 1 else 0.0
        rates[target_id] = None if duration <= 0.0 else (len(unique) - 1) / duration
    checks = {
        "production_service_mode": service.get("mode") == "foundationpose",
        "map_pose_available": int(service.get("map_pose_available_frames", 0)) > 0,
        "exact_bootstrap_hash_verified": service.get(
            "bootstrap_exact_frame_hash_verified"
        )
        is True,
        "ground_truth_not_consumed_by_service": service.get("ground_truth_consumed")
        is False,
        "synthetic_input_not_claimed_live": int(
            service.get("synthetic_input_frames", 0)
        )
        > 0
        and service.get("live_g1_foundationpose_inference_claim") is False,
        "identity_assignment_events_present": assignment_events > 0,
        "identity_assignment_mismatches_zero": assignment_mismatches == 0,
    }
    measured_metrics = {
        name: distribution(items) for name, items in values.items()
    }
    translation = measured_metrics.get("translation_error_m") or {}
    axial_adds = measured_metrics.get("adds_m_axial_symmetry") or {}
    checks.update(
        {
            "translation_median_within_simulation_gate": float(
                translation.get("median", float("inf"))
            )
            <= args.maximum_translation_median_m,
            "translation_p95_within_simulation_gate": float(
                translation.get("p95", float("inf"))
            )
            <= args.maximum_translation_p95_m,
            "axial_adds_p95_within_simulation_gate": float(
                axial_adds.get("p95", float("inf"))
            )
            <= args.maximum_axial_adds_p95_m,
        }
    )
    report = {
        "schema_version": "dream/g1-foundationpose-simulated-evaluation/v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "production G1 service on synthetic RGB-D; post-run truth only",
        "checks": checks,
        "real_g1_claim": False,
        "real_pose_accuracy_claim": False,
        "ground_truth_consumed_by_estimator_or_twin": False,
        "locked_identity_mapping": locked_mapping,
        "first_evaluated_source_frame": first_seq,
        "matched_source_frames": len(matched_frames),
        "assignment_events": assignment_events,
        "assignment_mismatches": assignment_mismatches,
        "metrics": measured_metrics,
        "simulation_accuracy_gate": {
            "maximum_translation_median_m": args.maximum_translation_median_m,
            "maximum_translation_p95_m": args.maximum_translation_p95_m,
            "maximum_axial_adds_p95_m": args.maximum_axial_adds_p95_m,
        },
        "per_target": {
            target: {name: distribution(items) for name, items in metrics.items()}
            for target, metrics in by_target.items()
        },
        "per_motion_phase": {
            phase: {name: distribution(items) for name, items in metrics.items()}
            for phase, metrics in by_phase.items()
        },
        "effective_update_rate_hz_by_target": rates,
        "metric_mesh_samples": len(vertices),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
