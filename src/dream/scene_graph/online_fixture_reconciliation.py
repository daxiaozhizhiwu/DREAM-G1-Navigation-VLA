from __future__ import annotations

import copy
import json
import os
import pickle
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from dream.scene_graph.graph_store import jsonable
from dream.scene_graph.schema import (
    DreamSceneGraph,
    DreamSceneGraphNode,
    DreamSceneObject,
    RelationEdge,
)


@dataclass(frozen=True)
class OnlineFixtureReconciliationConfig:
    """Geometry gates for assigning batch fragments to online fixture IDs."""

    max_center_distance_m: float = 1.60
    min_footprint_overlap_ratio: float = 0.05
    retain_unmatched_batch_fixtures: bool = False
    merge_duplicate_online_fixtures: bool = False
    duplicate_max_center_distance_m: float = 1.50
    duplicate_min_footprint_overlap_ratio: float = 0.45
    duplicate_min_source_observation_jaccard: float = 0.35
    duplicate_min_iou_3d: float = 0.20
    duplicate_min_vertical_overlap_ratio: float = 0.55
    duplicate_max_position_history_distance_m: float = 0.65
    # Beds and sofas are commonly segmented into adjacent, non-overlapping
    # upholstered/frame fragments.  This second, geometry-only gate is kept
    # separate from the ordinary overlapping-track duplicate rule so that
    # nearby tables, shelves, and cabinets are never joined merely because
    # they stand next to one another.
    duplicate_fragment_classes: tuple[str, ...] = ("bed", "sofa")
    duplicate_fragment_max_center_distance_m: float = 2.00
    duplicate_fragment_max_axis_gap_m: float = 0.55
    duplicate_fragment_min_cross_axis_overlap_ratio: float = 0.60
    duplicate_fragment_min_source_observation_jaccard: float = 0.05
    duplicate_fragment_min_vertical_overlap_ratio: float = 0.55
    duplicate_fragment_max_position_history_distance_m: float = 0.75


TERMINAL_ONLINE_SEMANTIC_STATES = frozenset(
    {
        "deleted",
        "inactive",
        "invalid",
        "rejected",
        "removed",
        "superseded",
    }
)

FINE_SUPPORT_ENVELOPE_SOURCE = "online_temporal_association_bbox"
FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_SIDE_EXPANSION_M = 2.0
FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_EXTENT_SCALE = 3.0
FINE_SUPPORT_ENVELOPE_MAX_VERTICAL_SIDE_EXPANSION_M = 1.0
FINE_SUPPORT_ENVELOPE_CONTAINMENT_TOLERANCE_M = 1.0e-3


def canonical_class_name(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def split_class_names(values: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        raw_values = values.split(",")
    else:
        raw_values = list(values)
    return tuple(
        dict.fromkeys(
            name
            for value in raw_values
            if (name := canonical_class_name(value))
        )
    )


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pickle(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        return pickle.load(handle)


def _atomic_write_many(payloads: dict[Path, tuple[str, Any]]) -> None:
    """Serialize every payload before replacing any destination file."""

    staged: dict[Path, Path] = {}
    try:
        for path, (kind, payload) in payloads.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.reconcile.tmp")
            if kind == "pickle":
                with temporary.open("wb") as handle:
                    pickle.dump(payload, handle)
            elif kind == "json":
                temporary.write_text(
                    json.dumps(jsonable(payload), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            else:
                raise ValueError(f"unsupported serialization kind: {kind}")
            staged[path] = temporary
        for path, temporary in staged.items():
            os.replace(temporary, path)
    finally:
        for temporary in staged.values():
            if temporary.exists():
                temporary.unlink()


def _array3(value: Any) -> np.ndarray | None:
    try:
        result = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if result.size < 3 or not np.isfinite(result[:3]).all():
        return None
    return result[:3].copy()


def validate_fine_support_envelope(
    current_bbox_min: Any,
    current_bbox_max: Any,
    envelope_bbox_min: Any,
    envelope_bbox_max: Any,
) -> dict[str, Any]:
    """Validate a temporal association bbox as a bounded fine-support envelope.

    The current online bbox remains the authoritative coarse geometry.  This
    helper only decides whether a historical association extent is safe to
    retain as additional evidence for fine-object support checks.
    """

    current_min = _array3(current_bbox_min)
    current_max = _array3(current_bbox_max)
    envelope_min = _array3(envelope_bbox_min)
    envelope_max = _array3(envelope_bbox_max)
    policy = {
        "must_contain_current_bbox": True,
        "containment_tolerance_m": (
            FINE_SUPPORT_ENVELOPE_CONTAINMENT_TOLERANCE_M
        ),
        "max_horizontal_side_expansion_m": (
            FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_SIDE_EXPANSION_M
        ),
        "max_horizontal_extent_scale": (
            FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_EXTENT_SCALE
        ),
        "max_vertical_side_expansion_m": (
            FINE_SUPPORT_ENVELOPE_MAX_VERTICAL_SIDE_EXPANSION_M
        ),
    }
    audit: dict[str, Any] = {
        "schema_version": "dream/fine_support_envelope_validation/v1",
        "accepted": False,
        "reason": "",
        "source": FINE_SUPPORT_ENVELOPE_SOURCE,
        "source_fields": [
            "association_bbox_min",
            "association_bbox_max",
        ],
        "policy": policy,
        "ground_truth_used": False,
    }
    if (
        current_min is None
        or current_max is None
        or np.any(current_max < current_min)
    ):
        audit["reason"] = "invalid_current_bbox"
        return audit
    audit["current_bbox_min"] = current_min.astype(float).tolist()
    audit["current_bbox_max"] = current_max.astype(float).tolist()
    if (
        envelope_min is None
        or envelope_max is None
        or np.any(envelope_max < envelope_min)
    ):
        audit["reason"] = "invalid_association_bbox"
        return audit
    audit["envelope_bbox_min"] = envelope_min.astype(float).tolist()
    audit["envelope_bbox_max"] = envelope_max.astype(float).tolist()

    tolerance = float(FINE_SUPPORT_ENVELOPE_CONTAINMENT_TOLERANCE_M)
    contains_current = bool(
        np.all(envelope_min <= current_min + tolerance)
        and np.all(envelope_max >= current_max - tolerance)
    )
    lower_expansion = np.maximum(current_min - envelope_min, 0.0)
    upper_expansion = np.maximum(envelope_max - current_max, 0.0)
    current_extent = np.maximum(current_max - current_min, 0.0)
    envelope_extent = np.maximum(envelope_max - envelope_min, 0.0)
    horizontal_extent_scale = envelope_extent[:2] / np.maximum(
        current_extent[:2],
        0.10,
    )
    audit.update(
        {
            "contains_current_bbox": contains_current,
            "lower_side_expansion_m": lower_expansion.astype(float).tolist(),
            "upper_side_expansion_m": upper_expansion.astype(float).tolist(),
            "current_bbox_extent_m": current_extent.astype(float).tolist(),
            "envelope_bbox_extent_m": envelope_extent.astype(float).tolist(),
            "horizontal_extent_scale": (
                horizontal_extent_scale.astype(float).tolist()
            ),
        }
    )
    if not contains_current:
        audit["reason"] = "association_bbox_does_not_contain_current_bbox"
        return audit
    if bool(
        np.any(
            lower_expansion[:2]
            > FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_SIDE_EXPANSION_M
        )
        or np.any(
            upper_expansion[:2]
            > FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_SIDE_EXPANSION_M
        )
    ):
        audit["reason"] = "association_bbox_horizontal_expansion_exceeds_limit"
        return audit
    if bool(
        np.any(
            horizontal_extent_scale
            > FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_EXTENT_SCALE
        )
    ):
        audit["reason"] = "association_bbox_horizontal_scale_exceeds_limit"
        return audit
    if bool(
        lower_expansion[2]
        > FINE_SUPPORT_ENVELOPE_MAX_VERTICAL_SIDE_EXPANSION_M
        or upper_expansion[2]
        > FINE_SUPPORT_ENVELOPE_MAX_VERTICAL_SIDE_EXPANSION_M
    ):
        audit["reason"] = "association_bbox_vertical_expansion_exceeds_limit"
        return audit

    audit["accepted"] = True
    audit["reason"] = "bounded_temporal_association_envelope"
    return audit


def _validated_online_fine_support_envelope(
    online: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    validation = validate_fine_support_envelope(
        online.get("bbox_min"),
        online.get("bbox_max"),
        online.get("association_bbox_min"),
        online.get("association_bbox_max"),
    )
    if (
        online.get("association_bbox_min") is None
        and online.get("association_bbox_max") is None
    ):
        validation["reason"] = "association_bbox_not_available"
    if not bool(validation.get("accepted")):
        return None, validation
    envelope = {
        "schema_version": "dream/fine_support_envelope/v1",
        "bbox_min": copy.deepcopy(validation["envelope_bbox_min"]),
        "bbox_max": copy.deepcopy(validation["envelope_bbox_max"]),
        "source": FINE_SUPPORT_ENVELOPE_SOURCE,
        "source_fields": [
            "association_bbox_min",
            "association_bbox_max",
        ],
        "validation": copy.deepcopy(validation),
        "ground_truth_used": False,
    }
    return envelope, validation


def _online_geometry(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    bbox_min = _array3(node.get("bbox_min"))
    bbox_max = _array3(node.get("bbox_max"))
    if bbox_min is None or bbox_max is None or np.any(bbox_max < bbox_min):
        return None
    center = _array3(node.get("center"))
    if center is None:
        center = (bbox_min + bbox_max) * 0.5
    return bbox_min, bbox_max, center


def _bbox_corners(bbox_min: np.ndarray, bbox_max: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            [x, y, z]
            for x in (float(bbox_min[0]), float(bbox_max[0]))
            for y in (float(bbox_min[1]), float(bbox_max[1]))
            for z in (float(bbox_min[2]), float(bbox_max[2]))
        ],
        dtype=np.float32,
    )


def _footprint_overlap_over_smaller(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
) -> float:
    intersection_extent = np.maximum(
        np.minimum(a_max[:2], b_max[:2]) - np.maximum(a_min[:2], b_min[:2]),
        0.0,
    )
    intersection = float(np.prod(intersection_extent))
    a_area = float(np.prod(np.maximum(a_max[:2] - a_min[:2], 0.0)))
    b_area = float(np.prod(np.maximum(b_max[:2] - b_min[:2], 0.0)))
    denominator = min(a_area, b_area)
    if denominator <= 1.0e-9:
        return 0.0
    return float(np.clip(intersection / denominator, 0.0, 1.0))


def _bbox_iou_3d(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
) -> float:
    intersection_extent = np.maximum(
        np.minimum(a_max, b_max) - np.maximum(a_min, b_min),
        0.0,
    )
    intersection = float(np.prod(intersection_extent))
    first_volume = float(np.prod(np.maximum(a_max - a_min, 0.0)))
    second_volume = float(np.prod(np.maximum(b_max - b_min, 0.0)))
    union = first_volume + second_volume - intersection
    return intersection / union if union > 1.0e-9 else 0.0


def _vertical_overlap_ratio(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
) -> float:
    intersection = max(
        0.0,
        min(float(a_max[2]), float(b_max[2]))
        - max(float(a_min[2]), float(b_min[2])),
    )
    denominator = min(
        max(0.0, float(a_max[2] - a_min[2])),
        max(0.0, float(b_max[2] - b_min[2])),
    )
    return intersection / denominator if denominator > 1.0e-9 else 0.0


def _footprint_axis_adjacency(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
) -> dict[str, float | int]:
    """Return the strongest axis-aligned adjacency evidence in the XY plane.

    A fragmented rectangular support has a small gap along one horizontal axis
    and strong overlap along the other.  The calculation is deliberately
    rotation-agnostic at the scene level: both XY axis assignments are tested
    and the one with the strongest cross-axis overlap, then smallest gap, wins.
    """

    candidates: list[dict[str, float | int]] = []
    for gap_axis in (0, 1):
        cross_axis = 1 - gap_axis
        gap = max(
            0.0,
            float(a_min[gap_axis] - b_max[gap_axis]),
            float(b_min[gap_axis] - a_max[gap_axis]),
        )
        cross_intersection = max(
            0.0,
            min(float(a_max[cross_axis]), float(b_max[cross_axis]))
            - max(float(a_min[cross_axis]), float(b_min[cross_axis])),
        )
        cross_denominator = min(
            max(0.0, float(a_max[cross_axis] - a_min[cross_axis])),
            max(0.0, float(b_max[cross_axis] - b_min[cross_axis])),
        )
        cross_overlap = (
            cross_intersection / cross_denominator
            if cross_denominator > 1.0e-9
            else 0.0
        )
        candidates.append(
            {
                "gap_axis": gap_axis,
                "cross_axis": cross_axis,
                "axis_gap_m": gap,
                "cross_axis_overlap_ratio": float(
                    np.clip(cross_overlap, 0.0, 1.0)
                ),
            }
        )
    return max(
        candidates,
        key=lambda item: (
            float(item["cross_axis_overlap_ratio"]),
            -float(item["axis_gap_m"]),
        ),
    )


def _position_history_min_distance(
    first: dict[str, Any],
    second: dict[str, Any],
) -> float:
    def centers(node: dict[str, Any]) -> list[np.ndarray]:
        result: list[np.ndarray] = []
        for item in node.get("position_history") or []:
            if not isinstance(item, dict):
                continue
            center = _array3(item.get("center"))
            if center is not None:
                result.append(center)
        if not result:
            center = _array3(node.get("center"))
            if center is not None:
                result.append(center)
        return result

    first_centers = centers(first)
    second_centers = centers(second)
    if not first_centers or not second_centers:
        return float("inf")
    return min(
        float(np.linalg.norm(first_center[:2] - second_center[:2]))
        for first_center in first_centers
        for second_center in second_centers
    )


def _center_inside_footprint(center: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray) -> bool:
    return bool(np.all(center[:2] >= bbox_min[:2]) and np.all(center[:2] <= bbox_max[:2]))


def _support_surface_z(node: dict[str, Any], bbox_max: np.ndarray) -> float:
    value = node.get("support_surface_z")
    if value is None and isinstance(node.get("geometry_stats"), dict):
        value = node["geometry_stats"].get("support_surface_z")
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = float(bbox_max[2])
    return result if np.isfinite(result) else float(bbox_max[2])


def _online_node_items(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    nodes = payload.get("nodes") or {}
    if isinstance(nodes, dict):
        return [
            (str(node_id), dict(node))
            for node_id, node in nodes.items()
            if isinstance(node, dict)
        ]
    if isinstance(nodes, list):
        return [
            (str(node.get("node_id") or node.get("object_id") or ""), dict(node))
            for node in nodes
            if isinstance(node, dict)
        ]
    return []


def _source_observation_jaccard(first: dict[str, Any], second: dict[str, Any]) -> float:
    first_ids = {
        int(value)
        for value in first.get("source_obs_ids") or []
        if isinstance(value, (int, np.integer))
    }
    second_ids = {
        int(value)
        for value in second.get("source_obs_ids") or []
        if isinstance(value, (int, np.integer))
    }
    union = first_ids | second_ids
    return len(first_ids & second_ids) / len(union) if union else 0.0


def consolidate_duplicate_online_fixtures(
    online_nodes: Iterable[dict[str, Any]],
    config: OnlineFixtureReconciliationConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge explicit online-track duplicates without consulting ground truth.

    Two same-class tracks must be spatially close and must additionally share
    either substantial footprint overlap or substantial source-observation
    history. Connected components are consolidated to the strongest track ID,
    while their conservative union bbox remains available for batch matching.
    The feature is opt-in because adjacent fixtures can be genuinely distinct.
    """

    config = config or OnlineFixtureReconciliationConfig()
    nodes = [copy.deepcopy(node) for node in online_nodes]
    if not config.merge_duplicate_online_fixtures or len(nodes) < 2:
        return nodes, []

    parent = list(range(len(nodes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    pair_audit: list[dict[str, Any]] = []
    for first_index, first in enumerate(nodes):
        first_geometry = _online_geometry(first)
        if first_geometry is None:
            continue
        first_min, first_max, first_center = first_geometry
        for second_index in range(first_index + 1, len(nodes)):
            second = nodes[second_index]
            if canonical_class_name(first.get("class_name")) != canonical_class_name(
                second.get("class_name")
            ):
                continue
            second_geometry = _online_geometry(second)
            if second_geometry is None:
                continue
            second_min, second_max, second_center = second_geometry
            distance = float(np.linalg.norm(first_center[:2] - second_center[:2]))
            overlap = _footprint_overlap_over_smaller(
                first_min,
                first_max,
                second_min,
                second_max,
            )
            iou_3d = _bbox_iou_3d(
                first_min,
                first_max,
                second_min,
                second_max,
            )
            vertical_overlap = _vertical_overlap_ratio(
                first_min,
                first_max,
                second_min,
                second_max,
            )
            source_jaccard = _source_observation_jaccard(first, second)
            position_history_distance = _position_history_min_distance(
                first,
                second,
            )
            overlap_duplicate_eligible = bool(
                distance <= float(config.duplicate_max_center_distance_m)
                and position_history_distance
                <= float(config.duplicate_max_position_history_distance_m)
                and vertical_overlap
                >= float(config.duplicate_min_vertical_overlap_ratio)
                and source_jaccard
                >= float(config.duplicate_min_source_observation_jaccard)
                and (
                    iou_3d >= float(config.duplicate_min_iou_3d)
                    or overlap
                    >= float(config.duplicate_min_footprint_overlap_ratio)
                )
            )
            adjacency = _footprint_axis_adjacency(
                first_min,
                first_max,
                second_min,
                second_max,
            )
            fragment_classes = set(
                split_class_names(config.duplicate_fragment_classes)
            )
            fragment_duplicate_eligible = bool(
                canonical_class_name(first.get("class_name")) in fragment_classes
                and distance
                <= float(config.duplicate_fragment_max_center_distance_m)
                and position_history_distance
                <= float(
                    config.duplicate_fragment_max_position_history_distance_m
                )
                and vertical_overlap
                >= float(config.duplicate_fragment_min_vertical_overlap_ratio)
                and source_jaccard
                >= float(
                    config.duplicate_fragment_min_source_observation_jaccard
                )
                and float(adjacency["axis_gap_m"])
                <= float(config.duplicate_fragment_max_axis_gap_m)
                and float(adjacency["cross_axis_overlap_ratio"])
                >= float(
                    config.duplicate_fragment_min_cross_axis_overlap_ratio
                )
            )
            eligible = overlap_duplicate_eligible or fragment_duplicate_eligible
            if eligible:
                union(first_index, second_index)
            pair_audit.append(
                {
                    "first_object_id": str(first.get("object_id")),
                    "second_object_id": str(second.get("object_id")),
                    "class_name": canonical_class_name(first.get("class_name")),
                    "center_distance_m": distance,
                    "footprint_overlap_over_smaller": overlap,
                    "iou_3d": iou_3d,
                    "vertical_overlap_ratio": vertical_overlap,
                    "source_observation_jaccard": source_jaccard,
                    "position_history_min_distance_m": (
                        position_history_distance
                    ),
                    "adjacent_fragment_axis_gap_m": float(
                        adjacency["axis_gap_m"]
                    ),
                    "adjacent_fragment_gap_axis": int(
                        adjacency["gap_axis"]
                    ),
                    "adjacent_fragment_cross_axis_overlap_ratio": float(
                        adjacency["cross_axis_overlap_ratio"]
                    ),
                    "overlap_duplicate_eligible": overlap_duplicate_eligible,
                    "fragment_duplicate_eligible": fragment_duplicate_eligible,
                    "merged": eligible,
                }
            )

    components: dict[int, list[dict[str, Any]]] = {}
    for index, node in enumerate(nodes):
        components.setdefault(find(index), []).append(node)

    consolidated: list[dict[str, Any]] = []
    component_audit: list[dict[str, Any]] = []
    for members in components.values():
        if len(members) == 1:
            consolidated.append(members[0])
            continue
        dominant = max(
            members,
            key=lambda item: (
                len(item.get("source_obs_ids") or []),
                int(item.get("num_points") or 0),
                float(item.get("confidence") or 0.0),
                str(item.get("object_id")),
            ),
        )
        merged = copy.deepcopy(dominant)
        geometries = [_online_geometry(item) for item in members]
        valid_geometries = [item for item in geometries if item is not None]
        bbox_min = np.min([item[0] for item in valid_geometries], axis=0)
        bbox_max = np.max([item[1] for item in valid_geometries], axis=0)
        merged["bbox_min"] = bbox_min.astype(float).tolist()
        merged["bbox_max"] = bbox_max.astype(float).tolist()
        merged["center"] = ((bbox_min + bbox_max) * 0.5).astype(float).tolist()
        merged["source_obs_ids"] = sorted(
            {
                int(value)
                for item in members
                for value in item.get("source_obs_ids") or []
                if isinstance(value, (int, np.integer))
            }
        )
        merged["first_seen_frame"] = min(
            [
                int(item["first_seen_frame"])
                for item in members
                if isinstance(item.get("first_seen_frame"), (int, np.integer))
            ]
            or [0]
        )
        merged["last_seen_frame"] = max(
            [
                int(item["last_seen_frame"])
                for item in members
                if isinstance(item.get("last_seen_frame"), (int, np.integer))
            ]
            or [0]
        )
        merged["num_points"] = max(int(item.get("num_points") or 0) for item in members)
        merged["confidence"] = max(float(item.get("confidence") or 0.0) for item in members)
        merged["position_history"] = sorted(
            [
                copy.deepcopy(history)
                for item in members
                for history in item.get("position_history") or []
                if isinstance(history, dict)
            ],
            key=lambda item: int(item.get("frame", -1)),
        )[-64:]
        member_ids = sorted(str(item.get("object_id")) for item in members)
        merged["online_duplicate_consolidation"] = {
            "canonical_object_id": str(dominant.get("object_id")),
            "merged_object_ids": member_ids,
            "geometry": "union_bbox",
            "ground_truth_used": False,
        }
        consolidated.append(merged)
        component_audit.append(
            {
                "canonical_object_id": str(dominant.get("object_id")),
                "class_name": canonical_class_name(dominant.get("class_name")),
                "merged_object_ids": member_ids,
                "bbox_min": merged["bbox_min"],
                "bbox_max": merged["bbox_max"],
                "source_observation_count": len(merged["source_obs_ids"]),
            }
        )

    consolidated.sort(
        key=lambda item: (
            canonical_class_name(item.get("class_name")),
            str(item.get("object_id")),
        )
    )
    return consolidated, [
        *sorted(
            component_audit,
            key=lambda item: (item["class_name"], item["canonical_object_id"]),
        ),
        {
            "pairwise_decisions": pair_audit,
            "policy": {
                "max_center_distance_m": float(
                    config.duplicate_max_center_distance_m
                ),
                "min_footprint_overlap_ratio": float(
                    config.duplicate_min_footprint_overlap_ratio
                ),
                "min_source_observation_jaccard": float(
                    config.duplicate_min_source_observation_jaccard
                ),
                "min_iou_3d": float(config.duplicate_min_iou_3d),
                "min_vertical_overlap_ratio": float(
                    config.duplicate_min_vertical_overlap_ratio
                ),
                "max_position_history_distance_m": float(
                    config.duplicate_max_position_history_distance_m
                ),
                "fragment_classes": list(
                    split_class_names(config.duplicate_fragment_classes)
                ),
                "fragment_max_center_distance_m": float(
                    config.duplicate_fragment_max_center_distance_m
                ),
                "fragment_max_axis_gap_m": float(
                    config.duplicate_fragment_max_axis_gap_m
                ),
                "fragment_min_cross_axis_overlap_ratio": float(
                    config.duplicate_fragment_min_cross_axis_overlap_ratio
                ),
                "fragment_min_source_observation_jaccard": float(
                    config.duplicate_fragment_min_source_observation_jaccard
                ),
                "fragment_min_vertical_overlap_ratio": float(
                    config.duplicate_fragment_min_vertical_overlap_ratio
                ),
                "fragment_max_position_history_distance_m": float(
                    config.duplicate_fragment_max_position_history_distance_m
                ),
                "ground_truth_used": False,
            },
        },
    ]


def select_authoritative_online_fixtures(
    online_graph: dict[str, Any],
    fixture_classes: str | Iterable[str],
    *,
    semantic_rejection_ids: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select online fixtures without conflating inspection failure and semantics.

    Navigation, camera-contract, and VLM retry exhaustion may mark a fixture
    ``abandoned`` in controller-side files, but none of those outcomes refutes
    the coarse semantic observation. Only an explicit caller rejection or a
    terminal state carried by the online node itself is a semantic exclusion.
    Structurally unusable geometry is reported separately as a validation
    exclusion.
    """

    allowed_classes = set(split_class_names(fixture_classes))
    explicit_rejections = {
        str(value).strip()
        for value in semantic_rejection_ids
        if str(value).strip()
    }
    selected: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for node_key, raw_node in _online_node_items(online_graph):
        class_name = canonical_class_name(raw_node.get("class_name"))
        if class_name not in allowed_classes:
            continue
        object_id = str(raw_node.get("object_id") or raw_node.get("node_id") or node_key).strip()
        track_state = canonical_class_name(raw_node.get("online_track_state"))
        semantic_state = canonical_class_name(raw_node.get("semantic_state"))
        lifecycle_state = canonical_class_name(
            raw_node.get("lifecycle_state") or raw_node.get("state")
        )
        source = canonical_class_name(raw_node.get("source"))
        reason = ""
        exclusion_category = ""
        state_field = ""
        state_value = ""
        if not object_id:
            reason = "missing_object_id"
            exclusion_category = "invalid_online_node"
        elif object_id in seen_ids:
            reason = "duplicate_online_object_id"
            exclusion_category = "invalid_online_node"
        elif object_id in explicit_rejections:
            reason = "explicit_semantic_rejection_id"
            exclusion_category = "semantic_rejection"
        elif bool(raw_node.get("semantic_rejected")) or bool(raw_node.get("rejected")):
            reason = "explicit_node_semantic_rejection"
            exclusion_category = "semantic_rejection"
        elif semantic_state in TERMINAL_ONLINE_SEMANTIC_STATES:
            reason = "terminal_online_semantic_state"
            exclusion_category = "semantic_rejection"
            state_field = "semantic_state"
            state_value = semantic_state
        elif lifecycle_state in TERMINAL_ONLINE_SEMANTIC_STATES:
            reason = "terminal_online_lifecycle_state"
            exclusion_category = "semantic_rejection"
            state_field = (
                "lifecycle_state" if raw_node.get("lifecycle_state") is not None else "state"
            )
            state_value = lifecycle_state
        elif track_state in TERMINAL_ONLINE_SEMANTIC_STATES:
            reason = "terminal_online_track_state"
            exclusion_category = "semantic_rejection"
            state_field = "online_track_state"
            state_value = track_state
        elif _online_geometry(raw_node) is None:
            reason = "invalid_geometry"
            exclusion_category = "invalid_online_node"

        if reason:
            record = {
                "object_id": object_id,
                "class_name": class_name,
                "online_track_state": raw_node.get("online_track_state"),
                "semantic_state": raw_node.get("semantic_state"),
                "lifecycle_state": raw_node.get("lifecycle_state"),
                "state": raw_node.get("state"),
                "source": raw_node.get("source"),
                "exclusion_category": exclusion_category,
                "reason": reason,
            }
            if state_field:
                record["terminal_state_field"] = state_field
                record["terminal_state_value"] = state_value
            excluded.append(record)
            continue
        node = dict(raw_node)
        node["object_id"] = object_id
        node["node_id"] = object_id
        node["class_name"] = class_name
        selected.append(node)
        seen_ids.add(object_id)

    selected.sort(key=lambda item: (item["class_name"], item["object_id"]))
    excluded.sort(key=lambda item: (item.get("class_name", ""), item.get("object_id", "")))
    return selected, excluded


def assign_batch_fixture_fragments(
    batch_objects: Iterable[DreamSceneObject],
    online_nodes: Iterable[dict[str, Any]],
    fixture_classes: str | Iterable[str],
    config: OnlineFixtureReconciliationConfig | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Assign each batch fixture fragment to at most one online canonical ID.

    Multiple batch fragments may intentionally select the same online ID.  This
    is what collapses a fragmented final batch extraction without allowing one
    batch fragment to duplicate itself across several online fixtures.
    """

    config = config or OnlineFixtureReconciliationConfig()
    fixture_set = set(split_class_names(fixture_classes))
    online_by_class: dict[str, list[dict[str, Any]]] = {}
    for node in online_nodes:
        online_by_class.setdefault(canonical_class_name(node.get("class_name")), []).append(node)

    assignments: dict[str, str] = {}
    audit: list[dict[str, Any]] = []
    for batch in batch_objects:
        class_name = canonical_class_name(batch.class_name)
        if class_name not in fixture_set:
            continue
        candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        candidate_audit: list[dict[str, Any]] = []
        for online in online_by_class.get(class_name, []):
            geometry = _online_geometry(online)
            if geometry is None:
                continue
            online_min, online_max, online_center = geometry
            distance = float(np.linalg.norm(np.asarray(batch.center)[:2] - online_center[:2]))
            overlap = _footprint_overlap_over_smaller(
                np.asarray(batch.bbox_min),
                np.asarray(batch.bbox_max),
                online_min,
                online_max,
            )
            center_inside = _center_inside_footprint(
                np.asarray(batch.center), online_min, online_max
            )
            eligible = bool(
                distance <= float(config.max_center_distance_m)
                or overlap >= float(config.min_footprint_overlap_ratio)
            )
            evidence = {
                "online_object_id": str(online["object_id"]),
                "center_distance_m": distance,
                "footprint_overlap_over_smaller": overlap,
                "batch_center_inside_online_footprint": center_inside,
                "eligible": eligible,
            }
            candidate_audit.append(evidence)
            if eligible:
                rank = (
                    1 if center_inside else 0,
                    overlap,
                    -distance,
                    str(online["object_id"]),
                )
                candidates.append((rank, evidence))

        selected = max(candidates, key=lambda item: item[0])[1] if candidates else None
        if selected is not None:
            assignments[batch.object_id] = str(selected["online_object_id"])
        audit.append(
            {
                "batch_object_id": batch.object_id,
                "class_name": class_name,
                "selected_online_object_id": (
                    str(selected["online_object_id"]) if selected is not None else None
                ),
                "selection": selected,
                "candidates": sorted(
                    candidate_audit,
                    key=lambda item: str(item["online_object_id"]),
                ),
            }
        )
    audit.sort(key=lambda item: item["batch_object_id"])
    return assignments, audit


def _combined_feature_mean(objects: list[DreamSceneObject]) -> np.ndarray | None:
    usable = [obj for obj in objects if obj.feature_mean is not None]
    if not usable:
        return None
    dimensions = {int(np.asarray(obj.feature_mean).size) for obj in usable}
    if len(dimensions) != 1:
        return np.asarray(usable[0].feature_mean, dtype=np.float32).copy()
    weights = np.asarray([max(obj.num_points, 1) for obj in usable], dtype=np.float64)
    features = np.stack(
        [np.asarray(obj.feature_mean, dtype=np.float64).reshape(-1) for obj in usable],
        axis=0,
    )
    return np.average(features, axis=0, weights=weights).astype(np.float32)


def _combined_colors(objects: list[DreamSceneObject]) -> np.ndarray | None:
    if not objects or any(
        obj.colors is None or np.asarray(obj.colors).shape[0] != obj.num_points
        for obj in objects
    ):
        return None
    return np.concatenate([np.asarray(obj.colors) for obj in objects], axis=0)


def _canonical_fixture_object(
    online: dict[str, Any],
    matched_batch: list[DreamSceneObject],
) -> DreamSceneObject:
    geometry = _online_geometry(online)
    if geometry is None:
        raise ValueError(f"invalid online fixture geometry: {online.get('object_id')}")
    bbox_min, bbox_max, center = geometry
    if matched_batch:
        points = np.concatenate([np.asarray(obj.points) for obj in matched_batch], axis=0)
        point_indices = np.concatenate(
            [np.asarray(obj.point_indices, dtype=np.int64) for obj in matched_batch], axis=0
        )
        colors = _combined_colors(matched_batch)
        feature_mean = _combined_feature_mean(matched_batch)
    else:
        points = _bbox_corners(bbox_min, bbox_max)
        point_indices = np.empty((0,), dtype=np.int64)
        colors = None
        feature_mean = None

    support_surface_z = _support_surface_z(online, bbox_max)
    batch_ids = [obj.object_id for obj in matched_batch]
    aliases = sorted(
        {
            canonical_class_name(alias)
            for obj in matched_batch
            for alias in obj.aliases
            if canonical_class_name(alias)
        }
        | {canonical_class_name(value) for value in online.get("aliases") or [] if canonical_class_name(value)}
    )
    source_obs_ids = sorted(
        {
            int(value)
            for obj in matched_batch
            for value in obj.source_obs_ids
        }
        | {
            int(value)
            for value in online.get("source_obs_ids") or []
            if isinstance(value, (int, np.integer))
        }
    )
    geometry_stats = copy.deepcopy(matched_batch[0].geometry_stats) if matched_batch else {}
    geometry_stats.pop("fine_support_envelope", None)
    fine_support_envelope, fine_support_envelope_validation = (
        _validated_online_fine_support_envelope(online)
    )
    if fine_support_envelope is not None:
        geometry_stats["fine_support_envelope"] = copy.deepcopy(
            fine_support_envelope
        )
    geometry_stats["support_surface_z"] = support_surface_z
    geometry_stats["online_fixture_reconciliation"] = {
        "canonical_online_object_id": str(online["object_id"]),
        "merged_online_object_ids": list(
            (
                online.get("online_duplicate_consolidation") or {}
            ).get("merged_object_ids")
            or [str(online["object_id"])]
        ),
        "matched_batch_object_ids": batch_ids,
        "geometry_source": "batch_fragments" if matched_batch else "online_bbox_corners",
        "online_num_points_reported": int(online.get("num_points") or 0),
        "online_track_state": online.get("online_track_state"),
        "fine_support_envelope_validation": (
            fine_support_envelope_validation
        ),
        "ground_truth_used": False,
    }
    batch_weights = np.asarray([max(obj.num_points, 1) for obj in matched_batch], dtype=np.float64)
    semantic_mean = (
        float(
            np.average(
                [float(obj.semantic_score_mean) for obj in matched_batch],
                weights=batch_weights,
            )
        )
        if matched_batch
        else float(online.get("mean_similarity") or 0.0)
    )
    semantic_max = (
        max(float(obj.semantic_score_max) for obj in matched_batch)
        if matched_batch
        else float(online.get("confidence") or online.get("mean_similarity") or 0.0)
    )
    updated_values = [float(obj.updated_at) for obj in matched_batch]
    try:
        updated_values.append(float(online.get("updated_at")))
    except (TypeError, ValueError):
        pass
    result = DreamSceneObject(
        object_id=str(online["object_id"]),
        class_name=canonical_class_name(online.get("class_name")),
        points=points,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        center=center,
        point_indices=point_indices,
        colors=colors,
        aliases=aliases,
        is_part=False,
        semantic_score_max=semantic_max,
        semantic_score_mean=semantic_mean,
        confidence=float(online.get("confidence") or 0.0),
        feature_mean=feature_mean,
        source_obs_ids=source_obs_ids,
        geometry_stats=geometry_stats,
        state=(
            str(online.get("state"))
            if canonical_class_name(online.get("state")) in {"active", "confirmed"}
            else "active"
        ),
        version=max([int(obj.version) for obj in matched_batch] or [1]),
        updated_at=max(updated_values or [time.time()]),
    )
    # Dataclasses are intentionally not slotted.  Persisting this online-only
    # scalar on the pickle object keeps it available without changing the
    # project-wide DreamSceneObject constructor contract.
    result.support_surface_z = support_surface_z
    if fine_support_envelope is not None:
        result.fine_support_envelope = copy.deepcopy(fine_support_envelope)
    return result


def _edge_by_child(graph: DreamSceneGraph) -> dict[str, RelationEdge]:
    return {edge.child_id: edge for edge in graph.edges}


def _build_reconciled_graph(
    batch_graph: DreamSceneGraph,
    objects: list[DreamSceneObject],
    online_by_id: dict[str, dict[str, Any]],
    batch_to_online: dict[str, str],
    removed_batch_fixture_ids: set[str],
) -> DreamSceneGraph:
    graph = DreamSceneGraph(
        graph_id=batch_graph.graph_id,
        root_id=batch_graph.root_id,
        map_version=int(batch_graph.map_version),
        obs_watermark=int(batch_graph.obs_watermark),
        created_at=float(batch_graph.created_at),
    )
    if batch_graph.root_id in batch_graph.nodes:
        root = copy.deepcopy(batch_graph.nodes[batch_graph.root_id])
        root.parent_id = None
        root.parent_relation = None
        root.children = []
        graph.add_node(root)
    else:
        graph.ensure_root()

    object_ids = {obj.object_id for obj in objects}
    for obj in objects:
        if obj.object_id in online_by_id:
            node = DreamSceneGraphNode.from_object(obj)
            online = online_by_id[obj.object_id]
            support_z = _support_surface_z(online, np.asarray(obj.bbox_max))
            object_reconciliation = obj.geometry_stats.get(
                "online_fixture_reconciliation",
                {},
            )
            if not isinstance(object_reconciliation, dict):
                object_reconciliation = {}
            fine_support_envelope = obj.geometry_stats.get(
                "fine_support_envelope"
            )
            node.evidence["support_surface_z"] = support_z
            node.evidence["online_fixture_reconciliation"] = {
                "canonical_online_object_id": obj.object_id,
                "online_track_state": online.get("online_track_state"),
                "source": online.get("source"),
                "matched_batch_object_ids": list(
                    object_reconciliation.get(
                        "matched_batch_object_ids", []
                    )
                ),
                "merged_online_object_ids": list(
                    object_reconciliation.get(
                        "merged_online_object_ids", [obj.object_id]
                    )
                ),
                "fine_support_envelope_validation": copy.deepcopy(
                    object_reconciliation.get(
                        "fine_support_envelope_validation",
                        {},
                    )
                ),
                "ground_truth_used": False,
            }
            if isinstance(fine_support_envelope, dict):
                node.evidence["fine_support_envelope"] = copy.deepcopy(
                    fine_support_envelope
                )
                node.fine_support_envelope = copy.deepcopy(
                    fine_support_envelope
                )
            node.support_surface_z = support_z
        else:
            original = batch_graph.nodes.get(obj.object_id)
            node = copy.deepcopy(original) if original is not None else DreamSceneGraphNode.from_object(obj)
        node.node_id = obj.object_id
        node.object_id = obj.object_id
        node.parent_id = None
        node.parent_relation = None
        node.children = []
        graph.add_node(node)

    original_edges = _edge_by_child(batch_graph)
    for obj in sorted(objects, key=lambda item: item.object_id):
        object_id = obj.object_id
        if object_id in online_by_id:
            online = online_by_id[object_id]
            requested_parent = str(online.get("parent_id") or graph.root_id)
            parent_id = batch_to_online.get(requested_parent, requested_parent)
            relation = str(online.get("parent_relation") or "on")
            confidence = float(online.get("confidence") or obj.confidence)
            evidence = {
                "source": "authoritative_online_fixture_track",
                "online_parent_id": requested_parent,
                "ground_truth_used": False,
            }
        else:
            original_node = batch_graph.nodes.get(object_id)
            original_edge = original_edges.get(object_id)
            requested_parent = str(
                (original_node.parent_id if original_node is not None else None)
                or (original_edge.parent_id if original_edge is not None else None)
                or graph.root_id
            )
            parent_id = batch_to_online.get(requested_parent, requested_parent)
            relation = str(
                (original_edge.relation if original_edge is not None else None)
                or (original_node.parent_relation if original_node is not None else None)
                or "on"
            )
            confidence = float(
                original_edge.confidence if original_edge is not None else obj.confidence
            )
            evidence = copy.deepcopy(original_edge.evidence) if original_edge is not None else {}
            if requested_parent != parent_id:
                evidence["online_fixture_parent_remap"] = {
                    "batch_parent_id": requested_parent,
                    "canonical_online_parent_id": parent_id,
                }
            elif requested_parent in removed_batch_fixture_ids:
                evidence["online_fixture_parent_remap"] = {
                    "batch_parent_id": requested_parent,
                    "canonical_online_parent_id": graph.root_id,
                    "reason": "removed_unmatched_batch_fixture_parent",
                }
                parent_id = graph.root_id

        if parent_id not in graph.nodes or parent_id == object_id:
            parent_id = graph.root_id
            relation = "on"
            evidence["reparented_to_root"] = True
        graph.attach_child(object_id, parent_id, relation, confidence, evidence)

    seen_secondary: set[tuple[str, str, str]] = set()
    for edge in batch_graph.secondary_edges:
        child_id = batch_to_online.get(edge.child_id, edge.child_id)
        parent_id = batch_to_online.get(edge.parent_id, edge.parent_id)
        identity = (child_id, parent_id, edge.relation)
        if (
            child_id not in object_ids
            or parent_id not in graph.nodes
            or child_id == parent_id
            or identity in seen_secondary
        ):
            continue
        seen_secondary.add(identity)
        graph.add_secondary_edge(
            child_id,
            parent_id,
            edge.relation,
            edge.confidence,
            copy.deepcopy(edge.evidence),
        )

    source_obs = [value for obj in objects for value in obj.source_obs_ids]
    online_frames = [
        int(value)
        for value in [
            online.get("last_seen_frame") for online in online_by_id.values()
        ]
        if isinstance(value, (int, np.integer))
    ]
    graph.obs_watermark = max(
        [int(batch_graph.obs_watermark), *source_obs, *online_frames], default=0
    )
    graph.updated_at = time.time()
    for node in graph.nodes.values():
        node.children = sorted(dict.fromkeys(node.children))
    graph.nodes = dict(sorted(graph.nodes.items(), key=lambda item: item[0]))
    graph.edges.sort(key=lambda edge: (edge.parent_id, edge.relation, edge.child_id))
    graph.secondary_edges.sort(
        key=lambda edge: (edge.parent_id, edge.relation, edge.child_id)
    )
    return graph


def _scene_objects_payload(objects: list[DreamSceneObject]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for obj in objects:
        row = obj.to_dict(include_points=False)
        if hasattr(obj, "support_surface_z"):
            row["support_surface_z"] = float(obj.support_surface_z)
        if hasattr(obj, "fine_support_envelope"):
            row["fine_support_envelope"] = copy.deepcopy(
                obj.fine_support_envelope
            )
        rows.append(row)
    return {"object_count": len(rows), "objects": rows}


def _scene_graph_payload(graph: DreamSceneGraph) -> dict[str, Any]:
    payload = graph.to_dict()
    for node_id, node in graph.nodes.items():
        if hasattr(node, "support_surface_z"):
            payload["nodes"][node_id]["support_surface_z"] = float(
                node.support_surface_z
            )
        if hasattr(node, "fine_support_envelope"):
            payload["nodes"][node_id]["fine_support_envelope"] = copy.deepcopy(
                node.fine_support_envelope
            )
    return payload


def reconcile_online_fixture_outputs(
    *,
    scene_graph_dir: str | Path,
    online_fixture_graph_path: str | Path,
    fixture_classes: str | Iterable[str],
    semantic_rejection_ids: Iterable[str] = (),
    config: OnlineFixtureReconciliationConfig | None = None,
) -> dict[str, Any]:
    """Rewrite a final batch graph so online fixture identities are canonical.

    Batch geometry remains the preferred point/feature source. Fixture
    identities and the current coarse bbox come from the online graph; a
    validated temporal association bbox is persisted separately for fine
    support checks and never replaces that coarse bbox. All non-fixture batch
    objects are retained unchanged.
    """

    config = config or OnlineFixtureReconciliationConfig()
    scene_graph_dir = Path(scene_graph_dir).expanduser().resolve()
    online_fixture_graph_path = Path(online_fixture_graph_path).expanduser().resolve()
    objects_path = scene_graph_dir / "scene_objects.pkl"
    graph_path = scene_graph_dir / "scene_graph.pkl"
    batch_objects = _load_pickle(objects_path)
    batch_graph = _load_pickle(graph_path)
    if not isinstance(batch_objects, list) or not all(
        isinstance(obj, DreamSceneObject) for obj in batch_objects
    ):
        raise TypeError("scene_objects.pkl must contain list[DreamSceneObject]")
    if not isinstance(batch_graph, DreamSceneGraph):
        raise TypeError("scene_graph.pkl must contain DreamSceneGraph")
    online_graph = _load_json(online_fixture_graph_path)
    if not isinstance(online_graph, dict):
        raise TypeError("online fixture graph must be a JSON object")

    fixture_names = split_class_names(fixture_classes)
    if not fixture_names:
        raise ValueError("fixture_classes must contain at least one class")
    explicit_semantic_rejections = {
        str(value).strip()
        for value in semantic_rejection_ids
        if str(value).strip()
    }
    online_nodes, excluded_online = select_authoritative_online_fixtures(
        online_graph,
        fixture_names,
        semantic_rejection_ids=explicit_semantic_rejections,
    )
    online_nodes, duplicate_online_audit = consolidate_duplicate_online_fixtures(
        online_nodes,
        config,
    )
    assignments, assignment_audit = assign_batch_fixture_fragments(
        batch_objects,
        online_nodes,
        fixture_names,
        config,
    )
    online_by_id = {str(node["object_id"]): node for node in online_nodes}
    fixture_set = set(fixture_names)
    batch_fixture_objects = [
        obj for obj in batch_objects if canonical_class_name(obj.class_name) in fixture_set
    ]
    nonfixture_objects = [
        obj for obj in batch_objects if canonical_class_name(obj.class_name) not in fixture_set
    ]
    matched_by_online: dict[str, list[DreamSceneObject]] = {
        object_id: [] for object_id in online_by_id
    }
    for obj in batch_fixture_objects:
        canonical_id = assignments.get(obj.object_id)
        if canonical_id is not None:
            matched_by_online[canonical_id].append(obj)

    canonical_fixture_objects = [
        _canonical_fixture_object(online_by_id[object_id], matched_by_online[object_id])
        for object_id in sorted(online_by_id)
    ]
    retained_unmatched_batch_objects: list[DreamSceneObject] = []
    retained_unmatched_batch_original_ids: set[str] = set()
    retained_unmatched_batch_id_remap: dict[str, str] = {}
    if config.retain_unmatched_batch_fixtures:
        reserved_ids = {
            *online_by_id,
            *(obj.object_id for obj in nonfixture_objects),
        }
        for batch_obj in batch_fixture_objects:
            if batch_obj.object_id in assignments:
                continue
            original_id = batch_obj.object_id
            retained_obj = copy.deepcopy(batch_obj)
            if retained_obj.object_id in reserved_ids:
                stem = f"batch_recovered_{retained_obj.object_id}"
                recovered_id = stem
                suffix = 2
                while recovered_id in reserved_ids:
                    recovered_id = f"{stem}_{suffix}"
                    suffix += 1
                retained_obj.object_id = recovered_id
                retained_unmatched_batch_id_remap[original_id] = recovered_id
            reserved_ids.add(retained_obj.object_id)
            retained_unmatched_batch_objects.append(retained_obj)
            retained_unmatched_batch_original_ids.add(original_id)
    normalized_objects = sorted(
        [
            *nonfixture_objects,
            *canonical_fixture_objects,
            *retained_unmatched_batch_objects,
        ],
        key=lambda obj: (canonical_class_name(obj.class_name), obj.object_id),
    )
    retained_unmatched_batch_ids = {
        obj.object_id for obj in retained_unmatched_batch_objects
    }
    removed_batch_fixture_ids = {
        obj.object_id
        for obj in batch_fixture_objects
        if obj.object_id not in retained_unmatched_batch_original_ids
    }
    normalized_graph = _build_reconciled_graph(
        batch_graph,
        normalized_objects,
        online_by_id,
        assignments,
        removed_batch_fixture_ids,
    )

    unmatched_online_ids = sorted(
        object_id for object_id, matches in matched_by_online.items() if not matches
    )
    unmatched_batch_ids = sorted(
        obj.object_id for obj in batch_fixture_objects if obj.object_id not in assignments
    )
    relation_counts: dict[str, int] = {}
    for edge in normalized_graph.edges:
        relation_counts[edge.relation] = relation_counts.get(edge.relation, 0) + 1
    fine_support_envelope_validation_by_online_id = {
        obj.object_id: copy.deepcopy(
            (
                obj.geometry_stats.get("online_fixture_reconciliation")
                if isinstance(
                    obj.geometry_stats.get("online_fixture_reconciliation"),
                    dict,
                )
                else {}
            ).get("fine_support_envelope_validation", {})
        )
        for obj in canonical_fixture_objects
    }
    accepted_fine_support_envelope_ids = sorted(
        object_id
        for object_id, validation in (
            fine_support_envelope_validation_by_online_id.items()
        )
        if bool(validation.get("accepted"))
    )
    audit_path = scene_graph_dir / "online_fixture_reconciliation.json"
    audit = {
        "schema_version": "dream/online_fixture_reconciliation/v2",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ground_truth_used": False,
        "inputs": {
            "scene_objects_pkl": str(objects_path),
            "scene_graph_pkl": str(graph_path),
            "online_fixture_graph": str(online_fixture_graph_path),
        },
        "policy": {
            "fixture_classes": list(fixture_names),
            "max_center_distance_m": float(config.max_center_distance_m),
            "min_footprint_overlap_ratio": float(
                config.min_footprint_overlap_ratio
            ),
            "online_identity_authoritative": True,
            "batch_geometry_preferred": True,
            "retain_unmatched_batch_fixtures": bool(
                config.retain_unmatched_batch_fixtures
            ),
            "merge_duplicate_online_fixtures": bool(
                config.merge_duplicate_online_fixtures
            ),
            "duplicate_max_center_distance_m": float(
                config.duplicate_max_center_distance_m
            ),
            "duplicate_min_footprint_overlap_ratio": float(
                config.duplicate_min_footprint_overlap_ratio
            ),
            "duplicate_min_source_observation_jaccard": float(
                config.duplicate_min_source_observation_jaccard
            ),
            "duplicate_min_iou_3d": float(config.duplicate_min_iou_3d),
            "duplicate_min_vertical_overlap_ratio": float(
                config.duplicate_min_vertical_overlap_ratio
            ),
            "duplicate_max_position_history_distance_m": float(
                config.duplicate_max_position_history_distance_m
            ),
            "duplicate_fragment_classes": list(
                split_class_names(config.duplicate_fragment_classes)
            ),
            "duplicate_fragment_max_center_distance_m": float(
                config.duplicate_fragment_max_center_distance_m
            ),
            "duplicate_fragment_max_axis_gap_m": float(
                config.duplicate_fragment_max_axis_gap_m
            ),
            "duplicate_fragment_min_cross_axis_overlap_ratio": float(
                config.duplicate_fragment_min_cross_axis_overlap_ratio
            ),
            "duplicate_fragment_min_source_observation_jaccard": float(
                config.duplicate_fragment_min_source_observation_jaccard
            ),
            "duplicate_fragment_min_vertical_overlap_ratio": float(
                config.duplicate_fragment_min_vertical_overlap_ratio
            ),
            "duplicate_fragment_max_position_history_distance_m": float(
                config.duplicate_fragment_max_position_history_distance_m
            ),
            "terminal_online_semantic_states_excluded": sorted(
                TERMINAL_ONLINE_SEMANTIC_STATES
            ),
            "inspection_retry_abandonment_is_semantic_rejection": False,
            "neighboring_inspection_state_consulted": False,
            "coarse_bbox_replaced_by_association_bbox": False,
            "fine_support_envelope_source": FINE_SUPPORT_ENVELOPE_SOURCE,
            "fine_support_envelope_max_horizontal_side_expansion_m": (
                FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_SIDE_EXPANSION_M
            ),
            "fine_support_envelope_max_horizontal_extent_scale": (
                FINE_SUPPORT_ENVELOPE_MAX_HORIZONTAL_EXTENT_SCALE
            ),
            "fine_support_envelope_max_vertical_side_expansion_m": (
                FINE_SUPPORT_ENVELOPE_MAX_VERTICAL_SIDE_EXPANSION_M
            ),
        },
        "batch": {
            "object_count_before": len(batch_objects),
            "fixture_object_ids_removed": sorted(removed_batch_fixture_ids),
            "nonfixture_object_ids_preserved": sorted(
                obj.object_id for obj in nonfixture_objects
            ),
            "unmatched_fixture_object_ids_removed": sorted(
                set(unmatched_batch_ids) - retained_unmatched_batch_original_ids
            ),
            "unmatched_fixture_object_ids_retained": sorted(
                retained_unmatched_batch_original_ids
            ),
            "retained_fixture_id_remap": dict(
                sorted(retained_unmatched_batch_id_remap.items())
            ),
        },
        "online": {
            "accepted_fixture_ids": sorted(online_by_id),
            "excluded_fixture_nodes": excluded_online,
            "semantic_rejections": [
                item
                for item in excluded_online
                if item["exclusion_category"] == "semantic_rejection"
            ],
            "invalid_online_nodes": [
                item
                for item in excluded_online
                if item["exclusion_category"] == "invalid_online_node"
            ],
            "explicit_semantic_rejection_ids": sorted(
                explicit_semantic_rejections
            ),
            "unmatched_online_fixture_ids_constructed_from_bbox": unmatched_online_ids,
            "duplicate_track_consolidation": duplicate_online_audit,
            "fine_support_envelope_validation_by_fixture_id": (
                fine_support_envelope_validation_by_online_id
            ),
            "accepted_fine_support_envelope_ids": (
                accepted_fine_support_envelope_ids
            ),
        },
        "assignments": assignment_audit,
        "matched_batch_object_ids_by_online_id": {
            object_id: sorted(obj.object_id for obj in objects)
            for object_id, objects in sorted(matched_by_online.items())
        },
        "output": {
            "object_count": len(normalized_objects),
            "node_count": len(normalized_graph.nodes),
            "edge_count": len(normalized_graph.edges),
            "canonical_fixture_ids": sorted(online_by_id),
            "fine_parent_ids_directly_reusable": sorted(online_by_id),
            "fine_support_envelope_ids": accepted_fine_support_envelope_ids,
            "relation_counts": dict(sorted(relation_counts.items())),
        },
    }

    build_summary_path = scene_graph_dir / "build_summary.json"
    build_summary = _load_json(build_summary_path, {})
    if not isinstance(build_summary, dict):
        build_summary = {}
    build_summary.update(
        {
            "object_count": len(normalized_objects),
            "node_count": len(normalized_graph.nodes),
            "edge_count": len(normalized_graph.edges),
            "relation_counts": dict(sorted(relation_counts.items())),
            "online_fixture_reconciliation": {
                "enabled": True,
                "canonical_fixture_count": len(online_by_id),
                "canonical_fixture_ids": sorted(online_by_id),
                "removed_batch_fixture_count": len(removed_batch_fixture_ids),
                "unmatched_online_fixture_count": len(unmatched_online_ids),
                "fine_support_envelope_count": len(
                    accepted_fine_support_envelope_ids
                ),
                "audit_path": str(audit_path),
            },
        }
    )
    paths = dict(build_summary.get("paths") or {})
    paths.update(
        {
            "scene_objects_pkl": str(objects_path),
            "scene_objects_json": str(scene_graph_dir / "scene_objects.json"),
            "scene_graph_pkl": str(graph_path),
            "scene_graph_json": str(scene_graph_dir / "scene_graph.json"),
            "online_fixture_reconciliation_json": str(audit_path),
            "build_summary_json": str(build_summary_path),
        }
    )
    build_summary["paths"] = paths

    _atomic_write_many(
        {
            objects_path: ("pickle", normalized_objects),
            scene_graph_dir / "scene_objects.json": (
                "json",
                _scene_objects_payload(normalized_objects),
            ),
            graph_path: ("pickle", normalized_graph),
            scene_graph_dir / "scene_graph.json": (
                "json",
                _scene_graph_payload(normalized_graph),
            ),
            audit_path: ("json", audit),
            build_summary_path: ("json", build_summary),
        }
    )
    return {
        "enabled": True,
        "audit_path": str(audit_path),
        "canonical_fixture_ids": sorted(online_by_id),
        "object_count": len(normalized_objects),
        "node_count": len(normalized_graph.nodes),
        "edge_count": len(normalized_graph.edges),
        "fine_support_envelope_ids": accepted_fine_support_envelope_ids,
        "unmatched_online_fixture_ids": unmatched_online_ids,
        "unmatched_batch_fixture_ids": unmatched_batch_ids,
    }


__all__ = [
    "FINE_SUPPORT_ENVELOPE_SOURCE",
    "OnlineFixtureReconciliationConfig",
    "assign_batch_fixture_fragments",
    "consolidate_duplicate_online_fixtures",
    "reconcile_online_fixture_outputs",
    "select_authoritative_online_fixtures",
    "split_class_names",
    "validate_fine_support_envelope",
]
