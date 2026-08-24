#!/usr/bin/env python3
"""Finalize stored local fine observations with GT-free 3D reconciliation."""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def canonical(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def groups(self) -> list[list[int]]:
        grouped: dict[int, list[int]] = {}
        for item in range(len(self.parent)):
            grouped.setdefault(self.find(item), []).append(item)
        return list(grouped.values())


def estimate_center_3d(
    obj: dict[str, Any], capture_dir: Path
) -> tuple[list[float] | None, dict[str, Any]]:
    depth_path = capture_dir / "depth.png"
    intrinsics_path = capture_dir / "intrinsics.npy"
    pose_path = capture_dir / "camera_pose.npy"
    if not all(path.exists() for path in (depth_path, intrinsics_path, pose_path)):
        return None, {"method": "unavailable", "reason": "missing_rgbd_calibration"}
    try:
        depth = np.asarray(Image.open(depth_path), dtype=np.float32) / 1000.0
        intrinsics = np.load(intrinsics_path).astype(np.float32)
        camera_pose = np.load(pose_path).astype(np.float32)
        x1, y1, x2, y2 = [int(round(float(v))) for v in obj["bbox_xyxy"]]
        height, width = depth.shape[:2]
        x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
        y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
        patch = depth[y1 : y2 + 1, x1 : x2 + 1]
        valid_patch = np.isfinite(patch) & (patch > 0.05) & (patch < 8.0)
        attributes = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
        mask_path = Path(str(attributes.get("mask_path") or "")).expanduser()
        mask_used = False
        if str(mask_path) and mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.shape[:2] == depth.shape[:2]:
                valid_patch &= mask[y1 : y2 + 1, x1 : x2 + 1] > 0
                mask_used = True
        valid = patch[valid_patch]
        if not valid.size:
            return None, {"method": "unavailable", "reason": "no_valid_depth"}
        depth_m = float(np.median(valid))
        ys, xs = np.nonzero(valid_patch)
        if mask_used:
            pixel_x = float(np.median(xs + x1))
            pixel_y = float(np.median(ys + y1))
        else:
            pixel_x = 0.5 * (x1 + x2)
            pixel_y = 0.5 * (y1 + y2)
        camera_point = np.array(
            [
                (pixel_x - intrinsics[0, 2]) * depth_m / intrinsics[0, 0],
                (pixel_y - intrinsics[1, 2]) * depth_m / intrinsics[1, 1],
                depth_m,
                1.0,
            ],
            dtype=np.float32,
        )
        world_point = camera_pose @ camera_point
        return world_point[:3].astype(float).tolist(), {
            "method": (
                "depth_sam2_mask_median_backprojection"
                if mask_used
                else "depth_bbox_median_backprojection"
            ),
            "valid_depth_pixels": int(valid.size),
            "median_depth_m": depth_m,
        }
    except Exception as exc:  # retain the rejected observation in the audit
        return None, {"method": "unavailable", "reason": repr(exc)}


def support_surface_z(node: dict[str, Any]) -> float | None:
    evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
    geometry = (
        evidence.get("geometry_stats")
        if isinstance(evidence.get("geometry_stats"), dict)
        else {}
    )
    for value in (
        node.get("support_surface_z"),
        evidence.get("support_surface_z"),
        geometry.get("support_surface_z"),
    ):
        try:
            result = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(result):
            return result
    bbox_max = node.get("bbox_max")
    if isinstance(bbox_max, (list, tuple)) and len(bbox_max) >= 3:
        try:
            result = float(bbox_max[2])
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None
    return None


def support_bounds(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    envelope = node.get("fine_support_envelope")
    if isinstance(envelope, dict):
        validation = envelope.get("validation")
        if (
            envelope.get("source") == "online_temporal_association_bbox"
            and isinstance(validation, dict)
            and validation.get("accepted") is True
        ):
            lower, upper = envelope.get("bbox_min"), envelope.get("bbox_max")
        else:
            lower, upper = node.get("bbox_min"), node.get("bbox_max")
    else:
        lower, upper = node.get("bbox_min"), node.get("bbox_max")
    if not all(isinstance(value, (list, tuple)) and len(value) >= 3 for value in (lower, upper)):
        return None
    bounds_min = np.asarray(lower[:3], dtype=np.float64)
    bounds_max = np.asarray(upper[:3], dtype=np.float64)
    if not np.all(np.isfinite(np.r_[bounds_min, bounds_max])):
        return None
    return bounds_min, bounds_max


def point_to_bounds_xy_distance(
    point: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]
) -> float:
    lower, upper = bounds
    delta = np.maximum(np.maximum(lower[:2] - point[:2], point[:2] - upper[:2]), 0.0)
    return float(np.linalg.norm(delta))


def collect_observations(
    episode_dir: Path, fine_classes: set[str], config: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    captures_root = episode_dir / config["captures_relative_dir"]
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    class_min_confidence = {
        canonical(key): float(value)
        for key, value in config.get("class_min_confidence", {}).items()
    }
    default_min_confidence = float(config["min_confidence"])
    for capture_dir in sorted(captures_root.glob("online_capture_*")):
        local_path = capture_dir / "local_relation_mllm" / "local_scene_graph.json"
        local_graph = load_json(local_path, {})
        objects = local_graph.get("objects") if isinstance(local_graph, dict) else []
        if not isinstance(objects, list):
            continue
        capture_target = capture_dir.name.split("_", 3)[-1]
        for object_index, obj in enumerate(objects):
            if not isinstance(obj, dict):
                continue
            class_name = canonical(obj.get("class_name"))
            confidence = float(obj.get("confidence") or 0.0)
            audit = {
                "capture": capture_dir.name,
                "capture_target": capture_target,
                "local_object_id": obj.get("object_id"),
                "class_name": class_name,
                "confidence": confidence,
            }
            if class_name not in fine_classes:
                audit["reason"] = "class_not_in_frozen_fine_vocabulary"
                rejected.append(audit)
                continue
            if confidence < class_min_confidence.get(class_name, default_min_confidence):
                audit["reason"] = "below_frozen_confidence_threshold"
                rejected.append(audit)
                continue
            center, projection = estimate_center_3d(obj, capture_dir)
            if center is None:
                audit.update({"reason": "no_metric_3d_center", "projection": projection})
                rejected.append(audit)
                continue
            accepted.append(
                {
                    **audit,
                    "observation_index": object_index,
                    "center": center,
                    "projection": projection,
                    "bbox_xyxy": copy.deepcopy(obj.get("bbox_xyxy")),
                    "attributes": copy.deepcopy(obj.get("attributes", {})),
                    "source": obj.get("source"),
                    "image_path": obj.get("image_path"),
                }
            )
    return accepted, rejected


def cluster_instances(
    observations: list[dict[str, Any]], max_distance_m: float
) -> list[dict[str, Any]]:
    union = UnionFind(len(observations))
    for left in range(len(observations)):
        for right in range(left + 1, len(observations)):
            if observations[left]["class_name"] != observations[right]["class_name"]:
                continue
            if math.dist(observations[left]["center"], observations[right]["center"]) <= max_distance_m:
                union.union(left, right)
    instances: list[dict[str, Any]] = []
    for member_indices in union.groups():
        members = [observations[index] for index in member_indices]
        weights = np.asarray(
            [max(float(member["confidence"]), 1e-6) for member in members],
            dtype=np.float64,
        )
        centers = np.asarray([member["center"] for member in members], dtype=np.float64)
        center = np.average(centers, axis=0, weights=weights)
        instances.append(
            {
                "class_name": members[0]["class_name"],
                "center": center.astype(float).tolist(),
                "confidence": max(float(member["confidence"]) for member in members),
                "observations": members,
            }
        )
    return instances


def group_support_surfaces(
    instances: list[dict[str, Any]], max_xy_distance_m: float, max_z_delta_m: float
) -> list[list[int]]:
    union = UnionFind(len(instances))
    for left in range(len(instances)):
        left_center = np.asarray(instances[left]["center"], dtype=np.float64)
        for right in range(left + 1, len(instances)):
            right_center = np.asarray(instances[right]["center"], dtype=np.float64)
            if abs(float(left_center[2] - right_center[2])) > max_z_delta_m:
                continue
            if float(np.linalg.norm(left_center[:2] - right_center[:2])) <= max_xy_distance_m:
                union.union(left, right)
    return union.groups()


def compatible_with_support(
    instance: dict[str, Any],
    support: dict[str, Any],
    *,
    min_center_above_m: float,
    max_center_above_m: float,
    max_horizontal_distance_m: float,
) -> tuple[bool, dict[str, float]]:
    center = np.asarray(instance["center"], dtype=np.float64)
    surface_z = support_surface_z(support)
    bounds = support_bounds(support)
    if surface_z is None or bounds is None:
        return False, {"vertical_delta_m": math.inf, "horizontal_distance_m": math.inf}
    vertical_delta = float(center[2] - surface_z)
    horizontal_distance = point_to_bounds_xy_distance(center, bounds)
    return (
        min_center_above_m <= vertical_delta <= max_center_above_m
        and horizontal_distance <= max_horizontal_distance_m
    ), {
        "vertical_delta_m": vertical_delta,
        "horizontal_distance_m": horizontal_distance,
    }


def choose_supports(
    instances: list[dict[str, Any]],
    groups: list[list[int]],
    coarse_nodes: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    support_classes = {canonical(value) for value in config["support_classes"]}
    candidates = {
        node_id: node
        for node_id, node in coarse_nodes.items()
        if canonical(node.get("class_name")) in support_classes
        and support_surface_z(node) is not None
        and support_bounds(node) is not None
    }
    assignments: dict[int, str] = {}
    group_audit: list[dict[str, Any]] = []
    for group_index, member_indices in enumerate(groups):
        scored: list[tuple[tuple[float, ...], str, list[int], list[dict[str, float]]]] = []
        for support_id, support in candidates.items():
            compatible_members: list[int] = []
            geometry: list[dict[str, float]] = []
            inspection_target_votes = 0
            for member_index in member_indices:
                compatible, metrics = compatible_with_support(
                    instances[member_index],
                    support,
                    min_center_above_m=float(config["min_center_above_support_m"]),
                    max_center_above_m=float(config["max_center_above_support_m"]),
                    max_horizontal_distance_m=float(config["max_horizontal_support_distance_m"]),
                )
                if compatible:
                    compatible_members.append(member_index)
                    geometry.append(metrics)
                    inspection_target_votes += sum(
                        str(observation.get("capture_target") or "") == support_id
                        for observation in instances[member_index].get(
                            "observations", []
                        )
                    )
            if not compatible_members:
                continue
            median_vertical = float(
                np.median([abs(item["vertical_delta_m"]) for item in geometry])
            )
            mean_horizontal = float(
                np.mean([item["horizontal_distance_m"] for item in geometry])
            )
            score = (
                -float(len(compatible_members)),
                -float(inspection_target_votes),
                median_vertical,
                mean_horizontal,
            )
            scored.append((score, support_id, compatible_members, geometry))
        scored.sort(key=lambda item: (item[0], item[1]))
        if not scored:
            group_audit.append(
                {
                    "group_index": group_index,
                    "member_indices": member_indices,
                    "status": "dropped_no_compatible_observed_coarse_support",
                }
            )
            continue
        score, support_id, compatible_members, geometry = scored[0]
        for member_index in compatible_members:
            assignments[member_index] = support_id
        group_audit.append(
            {
                "group_index": group_index,
                "member_indices": member_indices,
                "status": "assigned",
                "parent_id": support_id,
                "compatible_member_indices": compatible_members,
                "score": list(score),
                "geometry": geometry,
                "candidate_count": len(scored),
            }
        )
    return assignments, group_audit


def rebuild_children(nodes: dict[str, dict[str, Any]], edges: list[dict[str, Any]]) -> None:
    for node in nodes.values():
        node["children"] = []
    for edge in edges:
        parent_id = str(edge.get("parent_id") or edge.get("source") or "")
        child_id = str(edge.get("child_id") or edge.get("target") or "")
        if parent_id in nodes and child_id in nodes:
            nodes[parent_id].setdefault("children", []).append(child_id)


def build_final_graph(
    coarse_graph: dict[str, Any],
    instances: list[dict[str, Any]],
    assignments: dict[int, str],
    config: dict[str, Any],
) -> dict[str, Any]:
    nodes = {
        str(node_id): copy.deepcopy(node)
        for node_id, node in coarse_graph.get("nodes", {}).items()
        if "::local::" not in str(node_id)
        and not (
            isinstance(node, dict)
            and node.get("source") == "local_fine_grained_image"
        )
    }
    edges = [
        copy.deepcopy(edge)
        for edge in coarse_graph.get("edges", [])
        if str(edge.get("child_id") or edge.get("target") or "") in nodes
    ]
    counters: Counter[tuple[str, str]] = Counter()
    extents = config.get("fine_object_extents_m", {})
    for instance_index, parent_id in sorted(assignments.items()):
        instance = instances[instance_index]
        class_name = instance["class_name"]
        counters[(parent_id, class_name)] += 1
        suffix = class_name.replace(" ", "_")
        node_id = (
            f"{parent_id}::local::multiview_reconciled::"
            f"{suffix}_{counters[(parent_id, class_name)]:02d}"
        )
        center = np.asarray(instance["center"], dtype=np.float64)
        extent = np.asarray(
            extents.get(class_name, config["default_fine_object_extent_m"]),
            dtype=np.float64,
        )
        sources = [
            {
                "capture": observation["capture"],
                "capture_target": observation["capture_target"],
                "local_object_id": observation["local_object_id"],
                "confidence": observation["confidence"],
                "center": observation["center"],
                "projection": observation["projection"],
                "image_path": observation["image_path"],
            }
            for observation in instance["observations"]
        ]
        nodes[node_id] = {
            "object_id": node_id,
            "class_name": class_name,
            "confidence": float(instance["confidence"]),
            "center": center.astype(float).tolist(),
            "bbox_min": (center - 0.5 * extent).astype(float).tolist(),
            "bbox_max": (center + 0.5 * extent).astype(float).tolist(),
            "source": "local_fine_grained_image",
            "parent_id": parent_id,
            "parent_relation": "on",
            "children": [],
            "evidence": {
                "method": "frozen_multiview_rgbd_reconciliation",
                "ground_truth_used": False,
                "observation_count": len(sources),
                "source_observations": sources,
                "config_schema": config["schema_version"],
            },
        }
        edges.append(
            {
                "parent_id": parent_id,
                "child_id": node_id,
                "relation": "on",
                "source": "frozen_multiview_rgbd_reconciliation",
            }
        )
    rebuild_children(nodes, edges)
    result = copy.deepcopy(coarse_graph)
    result["nodes"] = nodes
    result["edges"] = edges
    result["fine_graph_finalization"] = {
        "method": "frozen_multiview_rgbd_reconciliation",
        "ground_truth_used": False,
        "fine_instance_count": len(assignments),
        "config_schema": config["schema_version"],
    }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config: {args.config}")
    coarse_path = args.episode_dir / config["coarse_graph_relative_path"]
    coarse_graph = load_json(coarse_path)
    if not isinstance(coarse_graph, dict):
        raise FileNotFoundError(coarse_path)
    fine_classes = {canonical(value) for value in config["fine_classes"]}
    observations, rejected = collect_observations(args.episode_dir, fine_classes, config)
    instances = cluster_instances(
        observations, float(config["same_class_instance_merge_distance_m"])
    )
    groups = group_support_surfaces(
        instances,
        float(config["support_group_max_xy_distance_m"]),
        float(config["support_group_max_z_delta_m"]),
    )
    assignments, group_audit = choose_supports(
        instances, groups, coarse_graph.get("nodes", {}), config
    )
    final_graph = build_final_graph(coarse_graph, instances, assignments, config)
    output_dir = args.output_dir
    dump_json(output_dir / "scene_graph.json", final_graph)
    dump_json(
        output_dir / "reconciliation_summary.json",
        {
            "schema_version": "dream/multiview_fine_reconciliation_summary/v1",
            "episode_dir": str(args.episode_dir.resolve()),
            "coarse_graph_path": str(coarse_path.resolve()),
            "config_path": str(args.config.resolve()),
            "ground_truth_used": False,
            "accepted_observation_count": len(observations),
            "rejected_observation_count": len(rejected),
            "clustered_instance_count": len(instances),
            "assigned_instance_count": len(assignments),
            "unassigned_instance_count": len(instances) - len(assignments),
            "instances": instances,
            "assignments": {
                str(instance_index): parent_id
                for instance_index, parent_id in sorted(assignments.items())
            },
            "support_groups": group_audit,
            "rejected_observations": rejected,
        },
    )
    print(
        json.dumps(
            {
                "accepted_observations": len(observations),
                "clustered_instances": len(instances),
                "assigned_instances": len(assignments),
                "output": str((output_dir / "scene_graph.json").resolve()),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
