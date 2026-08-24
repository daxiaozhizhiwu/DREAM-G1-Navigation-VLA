#!/usr/bin/env python3
"""Evaluate FoundationPose estimates against withheld simulator ground truth."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import trimesh
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.pose_validation_demo import angular_error_deg, pose_matrix  # noqa: E402
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--estimates", required=True, type=Path)
    parser.add_argument("--twin-acks", required=True, type=Path)
    parser.add_argument("--asset-dir", required=True, type=Path)
    parser.add_argument("--source-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation: {args.output}")

    truth = {
        int(item["source_frame_seq"]): item
        for item in read_jsonl(args.ground_truth)
        if item.get("message_type") == "GROUND_TRUTH"
    }
    estimates = [
        item for item in read_jsonl(args.estimates) if item.get("message_type") == "ESTIMATE"
    ]
    acks = {
        int(item["source_frame_seq"]): item
        for item in read_jsonl(args.twin_acks)
        if item.get("message_type") == "TWIN_ACK" and item.get("source_frame_seq") is not None
    }
    mesh_points: dict[str, np.ndarray] = {}
    translation_errors: list[float] = []
    rotation_errors: list[float] = []
    add_errors: list[float] = []
    adds_errors: list[float] = []
    inference_times: list[float] = []
    sensor_to_estimate: list[float] = []
    estimate_to_twin: list[float] = []
    sensor_to_twin: list[float] = []
    per_object_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    stamp_by_object: dict[str, list[int]] = defaultdict(list)
    unmatched = 0
    for item in estimates:
        frame_seq = int(item["source_frame_seq"])
        gt = truth.get(frame_seq)
        if gt is None:
            unmatched += 1
            continue
        state = ObjectTwinState.from_dict(item["state"])
        predicted = pose_matrix(state.position_m, state.quaternion_xyzw)
        actual = np.asarray(gt["world_T_object"], dtype=np.float64)
        translation = float(np.linalg.norm(predicted[:3, 3] - actual[:3, 3]))
        rotation = angular_error_deg(predicted, actual)
        if state.object_id not in mesh_points:
            mesh = trimesh.load(args.asset_dir / f"{state.object_id}.obj", force="mesh")
            points = np.asarray(mesh.vertices, dtype=np.float64)
            if len(points) > 2000:
                points = points[np.linspace(0, len(points) - 1, 2000).astype(int)]
            mesh_points[state.object_id] = points
        points = mesh_points[state.object_id]
        predicted_points = transform_points(predicted, points)
        actual_points = transform_points(actual, points)
        add = float(np.mean(np.linalg.norm(predicted_points - actual_points, axis=1)))
        adds = float(np.mean(cKDTree(actual_points).query(predicted_points, k=1)[0]))
        translation_errors.append(translation)
        rotation_errors.append(rotation)
        add_errors.append(add)
        adds_errors.append(adds)
        per_object_values[state.object_id]["translation_error_m"].append(translation)
        per_object_values[state.object_id]["rotation_error_deg"].append(rotation)
        per_object_values[state.object_id]["add_m"].append(add)
        per_object_values[state.object_id]["adds_m"].append(adds)
        inference_times.append(float(item["inference_duration_ms"]))
        sensor_to_estimate.append(float(item["source_to_estimate_ms"]))
        stamp_by_object[state.object_id].append(int(item["sensor_stamp_ns"]))
        ack = acks.get(frame_seq)
        if ack is not None and ack.get("status") == "APPLIED":
            estimate_to_twin.append(
                max(0.0, (int(ack["applied_ns"]) - int(item["inference_finished_ns"])) * 1.0e-6)
            )
            sensor_to_twin.append(
                max(0.0, (int(ack["applied_ns"]) - int(item["sensor_stamp_ns"])) * 1.0e-6)
            )

    update_rates: dict[str, float | None] = {}
    for object_id, stamps in stamp_by_object.items():
        stamps = sorted(set(stamps))
        duration = (stamps[-1] - stamps[0]) * 1.0e-9 if len(stamps) > 1 else 0.0
        update_rates[object_id] = None if duration <= 0.0 else (len(stamps) - 1) / duration
    source_report = json.loads(args.source_report.read_text(encoding="utf-8"))
    report = {
        "schema_version": "dream/foundationpose-sim-twin-evaluation/v1",
        "scope": "real FoundationPose research runtime on OmniGibson synthetic RGB-D with oracle initialization mask",
        "matched_estimates": len(translation_errors),
        "unmatched_estimates": unmatched,
        "source_frames": int(source_report["frames"]),
        "translation_error_m": stats(translation_errors),
        "rotation_error_deg": stats(rotation_errors),
        "add_m": stats(add_errors),
        "adds_m": stats(adds_errors),
        "inference_ms": stats(inference_times),
        "sensor_to_estimate_ms": stats(sensor_to_estimate),
        "estimate_to_twin_ms": stats(estimate_to_twin),
        "sensor_to_twin_ms": stats(sensor_to_twin),
        "effective_update_rate_hz_by_object": update_rates,
        "per_object": {
            object_id: {metric: stats(values) for metric, values in metrics.items()}
            for object_id, metrics in sorted(per_object_values.items())
        },
        "ground_truth_provenance": "separate source-simulator endpoint and JSONL; not subscribed by estimator or twin",
        "mask_scope": "oracle OmniGibson semantic mask; pose-only, not segmentation evaluation",
        "temporary_asset": True,
        "real_g1_claim": False,
        "production_deployment_claim": False,
        "real_measurement_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if translation_errors and not unmatched else 2


if __name__ == "__main__":
    raise SystemExit(main())
