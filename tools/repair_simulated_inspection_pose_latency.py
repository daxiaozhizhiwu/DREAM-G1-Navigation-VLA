#!/usr/bin/env python3
"""Repair legacy high-resolution inspection graphs with one-packet pose latency.

OmniGibson / Hydra inspection captures produced before the sensor flush fix can
pair candidate ``i`` RGB-D with candidate ``i`` camera pose even though the
render product still contains candidate ``i - 1``.  This tool leaves all raw
captures and predictions untouched.  It only re-backprojects already accepted
fine-object masks with the preceding recorded candidate pose and writes an
audited derived graph.

The repair is ground-truth independent.  Ground truth may be used afterwards
by the normal evaluator, but it is never read here.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def local_capture_and_object_id(node_id: str) -> tuple[str, str] | None:
    marker = "::local::"
    if marker not in node_id:
        return None
    suffix = node_id.split(marker, 1)[1]
    if "::" not in suffix:
        return None
    capture_name, object_id = suffix.split("::", 1)
    if not capture_name or not object_id:
        return None
    return capture_name, object_id


def local_object(capture_dir: Path, object_id: str) -> dict[str, Any] | None:
    candidates = (
        capture_dir / "local_relation_mllm" / "local_scene_graph.json",
        capture_dir / "local_relation_reused" / "local_scene_graph.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        for item in read_json(path).get("objects") or []:
            if isinstance(item, dict) and str(item.get("object_id")) == object_id:
                return item
    return None


def reproject_object(
    *,
    obj: dict[str, Any],
    depth_path: Path,
    intrinsics_path: Path,
    corrected_pose_path: Path,
) -> tuple[list[float], dict[str, Any]]:
    depth = np.asarray(Image.open(depth_path), dtype=np.float32) / 1000.0
    intrinsics = np.load(intrinsics_path).astype(np.float64)
    camera_pose = np.load(corrected_pose_path).astype(np.float64)
    x1, y1, x2, y2 = [int(round(float(value))) for value in obj["bbox_xyxy"]]
    height, width = depth.shape[:2]
    x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
    y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
    patch = depth[y1 : y2 + 1, x1 : x2 + 1]
    valid_patch = np.isfinite(patch) & (patch > 0.05) & (patch < 8.0)
    attributes = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
    mask_path = Path(str(attributes.get("mask_path") or "")).expanduser()
    mask_used = False
    if mask_path.is_file():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape[:2] == depth.shape[:2]:
            valid_patch &= mask[y1 : y2 + 1, x1 : x2 + 1] > 0
            mask_used = True
    valid_depth = patch[valid_patch]
    if valid_depth.size == 0:
        raise ValueError("accepted local object has no valid depth pixels")
    median_depth = float(np.median(valid_depth))
    if mask_used:
        ys, xs = np.nonzero(valid_patch)
        pixel_x = float(np.median(xs + x1))
        pixel_y = float(np.median(ys + y1))
    else:
        center_xy = obj.get("center_xy") or [
            (float(x1) + float(x2)) * 0.5,
            (float(y1) + float(y2)) * 0.5,
        ]
        pixel_x, pixel_y = float(center_xy[0]), float(center_xy[1])
    camera_point = np.asarray(
        [
            (pixel_x - intrinsics[0, 2]) * median_depth / intrinsics[0, 0],
            (pixel_y - intrinsics[1, 2]) * median_depth / intrinsics[1, 1],
            median_depth,
            1.0,
        ],
        dtype=np.float64,
    )
    world_point = camera_pose @ camera_point
    return world_point[:3].astype(float).tolist(), {
        "bbox_xyxy": [float(value) for value in obj["bbox_xyxy"]],
        "pixel_xy": [pixel_x, pixel_y],
        "median_depth_m": median_depth,
        "valid_depth_pixels": int(valid_depth.size),
        "mask_used": mask_used,
        "mask_path": str(mask_path) if mask_used else "",
    }


def repair_graph(episode: Path, source_graph: Path, output_graph: Path) -> dict[str, Any]:
    graph = read_json(source_graph)
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        raise ValueError("source graph must use a node dictionary")
    local_root = episode / "07_incremental_runs" / "fine_inspection" / "local_captures"
    producer_root = episode / "01_capture" / "inspection_captures"
    repairs: list[dict[str, Any]] = []
    skips: list[dict[str, Any]] = []
    for node_id, node in nodes.items():
        if not isinstance(node, dict):
            continue
        parsed = local_capture_and_object_id(str(node_id))
        if parsed is None:
            continue
        capture_name, object_id = parsed
        local_capture = local_root / capture_name
        producer_capture = producer_root / capture_name.replace("online_", "", 1)
        info_path = producer_capture / "capture_info.json"
        if not info_path.is_file():
            skips.append({"node_id": node_id, "reason": "missing_producer_capture_info"})
            continue
        info = read_json(info_path)
        selected_index = int(info.get("selected_burst_index", 0))
        candidates = info.get("candidates") or []
        selected_candidate = (
            candidates[selected_index]
            if 0 <= selected_index < len(candidates)
            and isinstance(candidates[selected_index], dict)
            else {}
        )
        if int(selected_candidate.get("sensor_sync_flush_reads", 0)) >= 1:
            skips.append({"node_id": node_id, "reason": "capture_already_sensor_synchronized"})
            continue
        if selected_index <= 0:
            skips.append({"node_id": node_id, "reason": "no_preceding_candidate_pose"})
            continue
        obj = local_object(local_capture, object_id)
        if obj is None:
            skips.append({"node_id": node_id, "reason": "missing_local_object_geometry"})
            continue
        corrected_index = selected_index - 1
        corrected_pose_path = (
            producer_capture
            / "burst"
            / f"frame_{corrected_index:03d}_camera_pose.npy"
        )
        if not corrected_pose_path.is_file():
            skips.append({"node_id": node_id, "reason": "missing_preceding_candidate_pose"})
            continue
        new_center, geometry = reproject_object(
            obj=obj,
            depth_path=local_capture / "depth.png",
            intrinsics_path=local_capture / "intrinsics.npy",
            corrected_pose_path=corrected_pose_path,
        )
        old_center = np.asarray(node.get("center"), dtype=np.float64).reshape(3)
        new_center_array = np.asarray(new_center, dtype=np.float64)
        delta = new_center_array - old_center
        node["center"] = new_center
        for bound_name in ("bbox_min", "bbox_max"):
            bound = np.asarray(node.get(bound_name), dtype=np.float64).reshape(3)
            node[bound_name] = (bound + delta).astype(float).tolist()
        node["position_source"] = "depth_backprojection_sensor_sync_repaired"
        node["sensor_sync_pose_latency_repair"] = {
            "schema_version": "dream/inspection-pose-latency-repair/v1",
            "selected_candidate_index": selected_index,
            "corrected_pose_candidate_index": corrected_index,
            "assumed_render_product_latency_packets": 1,
            "ground_truth_used": False,
            **geometry,
        }
        repairs.append(
            {
                "node_id": node_id,
                "capture_name": capture_name,
                "object_id": object_id,
                "selected_candidate_index": selected_index,
                "corrected_pose_candidate_index": corrected_index,
                "old_center": old_center.astype(float).tolist(),
                "new_center": new_center,
                "center_shift_m": float(np.linalg.norm(delta)),
                "ground_truth_used": False,
            }
        )
    metadata = graph.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
        graph["metadata"] = metadata
    metadata["sensor_sync_pose_latency_repair"] = {
        "schema_version": "dream/inspection-pose-latency-repair/v1",
        "source_graph": str(source_graph),
        "repair_count": len(repairs),
        "skip_count": len(skips),
        "policy": "legacy_selected_rgbd_reprojected_with_preceding_pan_tilt_candidate_pose",
        "raw_capture_mutated": False,
        "ground_truth_used": False,
    }
    atomic_json(output_graph, graph)
    audit = {
        **metadata["sensor_sync_pose_latency_repair"],
        "output_graph": str(output_graph),
        "repairs": repairs,
        "skips": skips,
    }
    atomic_json(output_graph.parent / "sensor_sync_pose_latency_repair_audit.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--source-graph", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    episode = args.episode_dir.expanduser().resolve()
    source = (
        args.source_graph.expanduser().resolve()
        if args.source_graph is not None
        else episode
        / "07_incremental_runs"
        / "fine_inspection"
        / "total_scene_graph_sanitized.json"
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else episode / "06_evaluation" / "fine_offline_sensor_sync_repair"
    )
    audit = repair_graph(
        episode,
        source,
        output_dir / "total_scene_graph_sensor_sync_repaired.json",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
