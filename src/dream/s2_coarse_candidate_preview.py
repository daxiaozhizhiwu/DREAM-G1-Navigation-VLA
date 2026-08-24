"""Fail-closed helpers for S2 image-plane coarse-fixture previews.

This module intentionally stops before metric mapping.  The current S2 camera
extrinsic has not been physically validated, so detections may be shown as
real image evidence but may not become authoritative scene-graph nodes or
navigation goals.
"""

from __future__ import annotations

import math
from typing import Any, Iterable


def _label(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def _box(value: Any) -> list[float] | None:
    try:
        box = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if len(box) != 4 or not all(math.isfinite(item) for item in box):
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_over_smaller(left: list[float], right: list[float]) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    denominator = min(_area(left), _area(right))
    return float(width * height / denominator) if denominator > 0.0 else 0.0


def bbox_iou(left: list[float], right: list[float]) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    union = _area(left) + _area(right) - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def select_image_plane_candidates(
    detections: Iterable[dict[str, Any]],
    *,
    fixture_labels: Iterable[str],
    distractor_labels: Iterable[str],
    min_score: float = 0.35,
    distractor_overlap: float = 0.55,
    duplicate_iou: float = 0.55,
    max_candidates: int = 8,
) -> dict[str, Any]:
    """Select conservative 2D fixture candidates with explicit rejection audit."""

    fixtures = {_label(item) for item in fixture_labels if _label(item)}
    distractors = {_label(item) for item in distractor_labels if _label(item)}
    if not fixtures:
        raise ValueError("fixture_labels must not be empty")
    if fixtures & distractors:
        raise ValueError("fixture and distractor taxonomies must be disjoint")
    if not 0.0 <= float(min_score) <= 1.0:
        raise ValueError("min_score must be in [0,1]")

    normalized: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, raw in enumerate(detections):
        label = _label(raw.get("class_name"))
        box = _box(raw.get("bbox_xyxy"))
        try:
            score = float(raw.get("score"))
        except (TypeError, ValueError):
            score = float("nan")
        if (
            not label
            or box is None
            or not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            rejected.append(
                {
                    "input_index": index,
                    "class_name": label,
                    "reason": "malformed_detection",
                }
            )
            continue
        normalized.append(
            {
                "input_index": index,
                "class_name": label,
                "score": score,
                "bbox_xyxy": box,
            }
        )

    ordered = sorted(
        normalized,
        key=lambda item: (-item["score"], item["class_name"], item["input_index"]),
    )
    selected: list[dict[str, Any]] = []
    for detection in ordered:
        label = detection["class_name"]
        if label not in fixtures:
            continue
        if detection["score"] < float(min_score):
            rejected.append({**detection, "reason": "below_preview_score"})
            continue
        conflicting = next(
            (
                other
                for other in ordered
                if other["class_name"] in distractors
                and other["score"] >= detection["score"]
                and intersection_over_smaller(
                    detection["bbox_xyxy"], other["bbox_xyxy"]
                )
                >= float(distractor_overlap)
            ),
            None,
        )
        if conflicting is not None:
            rejected.append(
                {
                    **detection,
                    "reason": "higher_scoring_distractor_overlap",
                    "conflicting_class": conflicting["class_name"],
                    "conflicting_score": conflicting["score"],
                }
            )
            continue
        duplicate = next(
            (
                kept
                for kept in selected
                if kept["class_name"] == label
                and bbox_iou(detection["bbox_xyxy"], kept["bbox_xyxy"])
                >= float(duplicate_iou)
            ),
            None,
        )
        if duplicate is not None:
            rejected.append({**detection, "reason": "duplicate_2d_detection"})
            continue
        selected.append(
            {
                "candidate_id": f"image_candidate_{len(selected) + 1:02d}",
                "class_name": label,
                "score": detection["score"],
                "bbox_xyxy": detection["bbox_xyxy"],
                "authoritative": False,
                "metric_geometry_admissible": False,
                "ground_truth_used": False,
            }
        )
        if len(selected) >= max(1, int(max_candidates)):
            break
    return {
        "candidates": selected,
        "rejected": sorted(
            rejected,
            key=lambda item: (
                str(item.get("reason") or ""),
                -float(item.get("score", 0.0) or 0.0),
            ),
        ),
        "normalized_detections": ordered,
    }


def build_preview_artifacts(
    selection: dict[str, Any],
    *,
    source_image: str,
    inference: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build non-authoritative graph/queue artifacts that cannot dispatch."""

    candidates = [dict(item) for item in selection.get("candidates") or []]
    nodes: dict[str, dict[str, Any]] = {
        "floor_0": {
            "node_id": "floor_0",
            "class_name": "floor",
            "authoritative": True,
            "source": "display_root_only",
        }
    }
    for item in candidates:
        nodes[item["candidate_id"]] = {
            **item,
            "node_id": item["candidate_id"],
            "parent_id": None,
            "parent_relation": None,
            "source": "real_rgb_open_vocabulary_2d_preview",
        }
    graph = {
        "schema_version": "dream/s2-coarse-candidate-preview-graph/v1",
        "mode": "stationary_shadow_image_plane_only",
        "authoritative_only": False,
        "formal_result": False,
        "metric_geometry_admissible": False,
        "extrinsic_used": False,
        "ground_truth_used": False,
        "source_image": str(source_image),
        "inference": dict(inference),
        "nodes": nodes,
        "edges": [],
        "warning": (
            "Candidate nodes are real 2D detections, not authoritative fixtures. "
            "No spatial/support relation is asserted before physical extrinsic "
            "validation and cross-frame confirmation."
        ),
    }
    queue = {
        "schema_version": "dream/s2-coarse-candidate-preview-queue/v1",
        "mode": "stationary_shadow_image_plane_only",
        "advisory_only": True,
        "motion_authorized": False,
        "dispatch_enabled": False,
        "contains_navigation_commands": False,
        "ground_truth_used": False,
        "items": [
            {
                "track_id": item["candidate_id"],
                "class_name": item["class_name"],
                "bbox_xyxy": item["bbox_xyxy"],
                "score": item["score"],
                "reasons": [
                    "requires_cross_frame_confirmation",
                    "requires_physically_validated_camera_extrinsic",
                    "requires_reachable_fixture_view",
                ],
                "navigation_goal": None,
                "advisory_only": True,
                "motion_authorized": False,
                "ground_truth_used": False,
            }
            for item in candidates
        ],
    }
    return graph, queue


def build_viewer_safe_artifacts(
    selection: dict[str, Any],
    *,
    source_image: str,
    inference: dict[str, Any],
    map_binding: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the strict graph/queue pair accepted by the shadow viewer.

    The authoritative graph deliberately contains only its canonical floor
    root.  Real image-plane candidates are carried exclusively in the
    advisory queue and can therefore never be mistaken for baseline nodes.
    """

    binding = dict(map_binding or {})
    candidates = [dict(item) for item in selection.get("candidates") or []]
    graph = {
        "schema_version": "dream/s2-shadow-authoritative-relation-graph/v1",
        "mode": "stationary_shadow_image_plane_only",
        "semantic_adapter_status": "preview_candidates_not_authoritative",
        "authoritative_only": True,
        "formal_result": False,
        "metric_geometry_admissible": False,
        "ground_truth_used": False,
        "map_binding_available": bool(binding),
        "map_session_id": binding.get("session_id"),
        "map_revision": binding.get("map_revision"),
        "map_content_sha256": binding.get("map_content_sha256"),
        "source_image": str(source_image),
        "inference": dict(inference),
        "root_id": "floor_0",
        "nodes": {
            "floor_0": {
                "node_id": "floor_0",
                "object_id": "floor_0",
                "class_name": "floor",
                "parent_id": None,
                "parent_relation": None,
                "children": [],
                "authoritative": True,
                "source": "canonical_root",
            }
        },
        "edges": [],
        "warning": (
            "The authoritative graph intentionally excludes all unconfirmed "
            "image-plane candidates."
        ),
    }
    queue = {
        "schema_version": "dream/s2-shadow-candidate-inspection-queue/v1",
        "mode": "stationary_shadow_image_plane_only",
        "semantic_adapter_status": "preview_candidates_not_authoritative",
        "map_session_id": binding.get("session_id"),
        "map_revision": binding.get("map_revision"),
        "advisory_only": True,
        "motion_authorized": False,
        "dispatch_enabled": False,
        "contains_navigation_commands": False,
        "ground_truth_used": False,
        "items": [
            {
                "track_id": item["candidate_id"],
                "class_name": item["class_name"],
                "bbox_xyxy": item["bbox_xyxy"],
                "score": item["score"],
                "verification_status": "image_plane_candidate",
                "reasons": [
                    "requires_cross_frame_confirmation",
                    "requires_physically_validated_camera_extrinsic",
                    "requires_reachable_fixture_view",
                ],
                "navigation_goal": None,
                "advisory_only": True,
                "motion_authorized": False,
                "authoritative": False,
                "metric_geometry_admissible": False,
                "ground_truth_used": False,
            }
            for item in candidates
        ],
    }
    return graph, queue


__all__ = [
    "bbox_iou",
    "build_preview_artifacts",
    "build_viewer_safe_artifacts",
    "intersection_over_smaller",
    "select_image_plane_candidates",
]
