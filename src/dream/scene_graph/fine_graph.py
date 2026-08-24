"""Validation and cleanup helpers for cumulative fine-grained scene graphs."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from .instance_extractor import canonical_class_name
from .online_fixture_reconciliation import (
    FINE_SUPPORT_ENVELOPE_SOURCE,
    validate_fine_support_envelope,
)


CONTAINER_PARENTS = {"fridge", "refrigerator", "cabinet", "drawer", "box", "basket", "bin"}
GLOBAL_SUPPORT_PARENT_CLASSES = {
    "table",
    "desk",
    "counter",
    "countertop",
    "nightstand",
    "stand",
    "shelf",
    "bed",
    "chair",
    "sofa",
    *CONTAINER_PARENTS,
}
PARENT_SUPPORT_MIN_HORIZONTAL_MARGIN_M = {
    # Online bed tracks are commonly assembled from complementary mattress
    # fragments.  A slightly larger edge allowance preserves real objects near
    # the observed mattress boundary.  The competing-support check still wins
    # when the point lies strictly inside a neighboring bed/nightstand.
    "bed": 0.35,
}
FINE_OBJECT_MAX_CENTER_ABOVE_SUPPORT_SURFACE_M = {
    # A notebook attached with relation ``on`` is a thin portable object.  A
    # depth-mask median more than 25 cm above the observed support surface is
    # therefore much more likely to be a vertical headboard/wall localization
    # than the notebook itself.  The bound still permits a notebook propped
    # upright (its center is normally below half of its long side).
    "notebook": 0.25,
    # Pens are compact support-surface objects even when stored upright.  A
    # mask center tens of centimetres above the observed surface is normally a
    # lamp finial, handle, or wall edge winning the open-vocabulary query.
    "pen": 0.20,
}
DEFAULT_FINE_OBJECT_MAX_CENTER_ABOVE_SUPPORT_SURFACE_M = 1.50


def _is_local_node(node_id: str, node: dict[str, Any]) -> bool:
    return "::local::" in node_id or node.get("source") == "local_fine_grained_image"


def _node_support_surface_z(node: dict[str, Any]) -> float | None:
    evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
    geometry = (
        evidence.get("geometry_stats")
        if isinstance(evidence.get("geometry_stats"), dict)
        else {}
    )
    for raw_value in (
        node.get("support_surface_z"),
        evidence.get("support_surface_z"),
        geometry.get("support_surface_z"),
    ):
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return value
    return None


def parent_support_horizontal_margin_m(parent: dict[str, Any]) -> float:
    """Return the shared merge/sanitization horizontal support tolerance."""

    lower = parent.get("bbox_min")
    upper = parent.get("bbox_max")
    extent_margin = 0.0
    if all(
        isinstance(value, (list, tuple)) and len(value) >= 2
        for value in (lower, upper)
    ):
        bounds_min = np.asarray(lower[:2], dtype=np.float64)
        bounds_max = np.asarray(upper[:2], dtype=np.float64)
        if np.all(np.isfinite(np.concatenate([bounds_min, bounds_max]))):
            extent = np.maximum(bounds_max - bounds_min, 0.0)
            extent_margin = 0.10 * float(max(extent[0], extent[1]))
    parent_class = canonical_class_name(parent.get("class_name") or "")
    return max(
        0.18,
        parent_support_class_min_horizontal_margin_m(parent),
        extent_margin,
    )


def parent_support_class_min_horizontal_margin_m(parent: dict[str, Any]) -> float:
    parent_class = canonical_class_name(parent.get("class_name") or "")
    return float(PARENT_SUPPORT_MIN_HORIZONTAL_MARGIN_M.get(parent_class, 0.0))


def fine_object_max_center_above_support_surface_m(class_name: Any) -> float:
    """Return an auditable physical-height prior for an ``on`` relation."""

    normalized = canonical_class_name(class_name or "")
    return float(
        FINE_OBJECT_MAX_CENTER_ABOVE_SUPPORT_SURFACE_M.get(
            normalized,
            DEFAULT_FINE_OBJECT_MAX_CENTER_ABOVE_SUPPORT_SURFACE_M,
        )
    )


def _valid_bbox3(
    lower: Any,
    upper: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not all(
        isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 3
        for value in (lower, upper)
    ):
        return None
    bounds_min = np.asarray(lower[:3], dtype=np.float64)
    bounds_max = np.asarray(upper[:3], dtype=np.float64)
    if not np.all(
        np.isfinite(np.concatenate([bounds_min, bounds_max]))
    ) or np.any(bounds_max < bounds_min):
        return None
    return bounds_min, bounds_max


def _validated_parent_fine_support_envelope(
    parent: dict[str, Any],
) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict[str, Any]]:
    evidence = (
        parent.get("evidence")
        if isinstance(parent.get("evidence"), dict)
        else {}
    )
    geometry_stats = (
        evidence.get("geometry_stats")
        if isinstance(evidence.get("geometry_stats"), dict)
        else {}
    )
    candidates = (
        ("node.fine_support_envelope", parent.get("fine_support_envelope")),
        (
            "node.evidence.fine_support_envelope",
            evidence.get("fine_support_envelope"),
        ),
        (
            "node.evidence.geometry_stats.fine_support_envelope",
            geometry_stats.get("fine_support_envelope"),
        ),
    )
    raw_envelope: dict[str, Any] | None = None
    source_path = ""
    for candidate_path, candidate in candidates:
        if isinstance(candidate, dict):
            raw_envelope = candidate
            source_path = candidate_path
            break
    if raw_envelope is None:
        return None, {
            "available": False,
            "accepted": False,
            "reason": "fine_support_envelope_not_available",
        }

    envelope_audit: dict[str, Any] = {
        "available": True,
        "accepted": False,
        "source_path": source_path,
        "source": raw_envelope.get("source"),
        "reason": "",
    }
    if str(raw_envelope.get("source") or "") != FINE_SUPPORT_ENVELOPE_SOURCE:
        envelope_audit["reason"] = "untrusted_fine_support_envelope_source"
        return None, envelope_audit
    persisted_validation = raw_envelope.get("validation")
    if not isinstance(persisted_validation, dict) or not bool(
        persisted_validation.get("accepted")
    ):
        envelope_audit["reason"] = "fine_support_envelope_not_prevalidated"
        return None, envelope_audit

    runtime_validation = validate_fine_support_envelope(
        parent.get("bbox_min"),
        parent.get("bbox_max"),
        raw_envelope.get("bbox_min"),
        raw_envelope.get("bbox_max"),
    )
    envelope_audit["runtime_validation"] = runtime_validation
    if not bool(runtime_validation.get("accepted")):
        envelope_audit["reason"] = str(
            runtime_validation.get("reason")
            or "fine_support_envelope_runtime_validation_failed"
        )
        return None, envelope_audit
    bounds = _valid_bbox3(
        raw_envelope.get("bbox_min"),
        raw_envelope.get("bbox_max"),
    )
    if bounds is None:
        envelope_audit["reason"] = "invalid_fine_support_envelope_bbox"
        return None, envelope_audit
    envelope_audit.update(
        {
            "accepted": True,
            "reason": "bounded_online_temporal_association_bbox",
            "bbox_min": bounds[0].astype(float).tolist(),
            "bbox_max": bounds[1].astype(float).tolist(),
        }
    )
    return bounds, envelope_audit


def validated_parent_fine_support_envelope(
    parent: dict[str, Any],
) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """Expose the shared, GT-free temporal support-envelope validation.

    Online local-graph insertion and final graph sanitization must apply the
    same geometry contract.  This wrapper prevents an early insertion gate
    from dropping an object that the later sanitizer would accept inside an
    already prevalidated, bounded association envelope.
    """

    return _validated_parent_fine_support_envelope(parent)


def _point_inside_xy(
    point: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> bool:
    return bool(
        bounds_min[0] <= point[0] <= bounds_max[0]
        and bounds_min[1] <= point[1] <= bounds_max[1]
    )


def _point_to_bbox_xy_distance(
    point: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> float:
    """Return the horizontal distance from a point to an observed bbox."""

    delta = np.maximum(
        np.maximum(bounds_min[:2] - point[:2], point[:2] - bounds_max[:2]),
        0.0,
    )
    return float(np.linalg.norm(delta))


def _support_match_priority(match_source: str) -> int:
    """Rank current observed geometry above increasingly indirect evidence."""

    return {
        "current_bbox": 3,
        "current_bbox_horizontal_margin": 2,
        "fine_support_envelope": 1,
    }.get(str(match_source), 0)


def _support_match_is_strictly_better(
    *,
    candidate_priority: int,
    candidate_bbox_distance_m: float,
    candidate_center_distance_m: float,
    requested_priority: int,
    requested_bbox_distance_m: float,
    requested_center_distance_m: float,
    tolerance_m: float = 1.0e-6,
) -> bool:
    """Whether a competing support has strictly stronger geometric evidence.

    The inspected parent already has image-level target-anchor evidence, so an
    equally plausible coarse support must not steal its child merely because
    the support happens to be visited later.  A neighbor can override that
    association only with a stronger geometry source, or with a genuinely
    closer match when both sources have equal strength.
    """

    if candidate_priority != requested_priority:
        return candidate_priority > requested_priority
    if candidate_bbox_distance_m + tolerance_m < requested_bbox_distance_m:
        return True
    return bool(
        abs(candidate_bbox_distance_m - requested_bbox_distance_m) <= tolerance_m
        and candidate_center_distance_m + tolerance_m
        < requested_center_distance_m
    )


def _support_volume_compatible(
    node: dict[str, Any],
    parent: dict[str, Any],
    *,
    all_nodes: dict[str, Any] | None = None,
    parent_id: str = "",
    audit: dict[str, Any] | None = None,
) -> bool | None:
    evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
    projection = evidence.get("projection") if isinstance(evidence.get("projection"), dict) else {}
    if not str(projection.get("method") or "").startswith("depth_"):
        return None
    center = node.get("center")
    if not isinstance(center, (list, tuple, np.ndarray)) or len(center) < 3:
        return None
    point = np.asarray(center[:3], dtype=np.float64)
    parent_bounds = _valid_bbox3(
        parent.get("bbox_min"),
        parent.get("bbox_max"),
    )
    if parent_bounds is None or not np.all(np.isfinite(point)):
        return None
    bounds_min, bounds_max = parent_bounds
    margin = parent_support_horizontal_margin_m(parent)
    strict_inside_xy = _point_inside_xy(point, bounds_min, bounds_max)
    inside_current_margin_xy = bool(
        bounds_min[0] - margin <= point[0] <= bounds_max[0] + margin
        and bounds_min[1] - margin <= point[1] <= bounds_max[1] + margin
    )
    fine_support_bounds, fine_support_envelope_audit = (
        _validated_parent_fine_support_envelope(parent)
    )
    inside_fine_support_envelope_xy = bool(
        fine_support_bounds is not None
        and _point_inside_xy(point, fine_support_bounds[0], fine_support_bounds[1])
    )
    inside_xy = (
        inside_current_margin_xy or inside_fine_support_envelope_xy
    )
    allowed_geometry_source = (
        "current_bbox"
        if strict_inside_xy
        else (
            "current_bbox_horizontal_margin"
            if inside_current_margin_xy
            else (
                "fine_support_envelope"
                if inside_fine_support_envelope_xy
                else "none"
            )
        )
    )
    requested_bbox_distance_m = _point_to_bbox_xy_distance(
        point,
        bounds_min,
        bounds_max,
    )
    requested_center_distance_m = float(
        np.linalg.norm(point[:2] - (bounds_min[:2] + bounds_max[:2]) * 0.5)
    )
    requested_support_match = {
        "parent_id": str(parent_id),
        "match_source": allowed_geometry_source,
        "match_priority": _support_match_priority(allowed_geometry_source),
        "distance_to_current_bbox_xy_m": requested_bbox_distance_m,
        "distance_to_current_bbox_center_xy_m": requested_center_distance_m,
    }
    relation = str(node.get("parent_relation") or "on")
    support_surface_z = _node_support_surface_z(parent)
    object_class = canonical_class_name(node.get("class_name") or "")
    max_center_above_support_m = (
        fine_object_max_center_above_support_surface_m(object_class)
    )
    vertical_delta_from_support_m: float | None = None
    if relation == "inside":
        vertical_ok = bool(bounds_min[2] - 0.15 <= point[2] <= bounds_max[2] + 0.15)
    elif support_surface_z is not None:
        vertical_delta_from_support_m = float(point[2] - support_surface_z)
        vertical_ok = bool(
            -0.30
            <= vertical_delta_from_support_m
            <= max_center_above_support_m
        )
    elif strict_inside_xy:
        vertical_ok = bool(bounds_min[2] - 0.15 <= point[2] <= bounds_max[2] + 1.50)
    else:
        vertical_ok = bool(bounds_max[2] - 0.30 <= point[2] <= bounds_max[2] + 1.50)
    vertical_failure_reason = "outside_parent_support_volume"
    if (
        not vertical_ok
        and relation != "inside"
        and vertical_delta_from_support_m is not None
        and max_center_above_support_m
        < DEFAULT_FINE_OBJECT_MAX_CENTER_ABOVE_SUPPORT_SURFACE_M
        and vertical_delta_from_support_m > max_center_above_support_m
    ):
        vertical_failure_reason = "object_center_above_class_support_limit"
    compatible = inside_xy and vertical_ok
    competing_support: dict[str, Any] | None = None
    if not compatible or strict_inside_xy or not isinstance(all_nodes, dict):
        if isinstance(audit, dict):
            audit.update(
                {
                    "checked": True,
                    "compatible": compatible,
                    "reason": (
                        "compatible"
                        if compatible
                        else vertical_failure_reason
                    ),
                    "horizontal_margin_m": margin,
                    "parent_bbox_min": bounds_min.astype(float).tolist(),
                    "parent_bbox_max": bounds_max.astype(float).tolist(),
                    "object_center": point.astype(float).tolist(),
                    "strict_inside_xy": strict_inside_xy,
                    "inside_current_margin_xy": inside_current_margin_xy,
                    "inside_fine_support_envelope_xy": (
                        inside_fine_support_envelope_xy
                    ),
                    "inside_xy": inside_xy,
                    "allowed_geometry_source": allowed_geometry_source,
                    "requested_support_match": requested_support_match,
                    "fine_support_envelope": fine_support_envelope_audit,
                    "vertical_ok": vertical_ok,
                    "parent_support_surface_z": support_surface_z,
                    "vertical_delta_from_support_m": vertical_delta_from_support_m,
                    "object_max_center_above_support_m": (
                        max_center_above_support_m
                    ),
                    "competing_global_support": None,
                }
            )
        return compatible
    competing_candidates: list[
        tuple[int, float, float, str, dict[str, Any]]
    ] = []
    for candidate_id, candidate in all_nodes.items():
        if str(candidate_id) == str(parent_id) or not isinstance(candidate, dict):
            continue
        if _is_local_node(str(candidate_id), candidate):
            continue
        candidate_class = canonical_class_name(candidate.get("class_name") or "")
        if candidate_class not in GLOBAL_SUPPORT_PARENT_CLASSES:
            continue
        candidate_bounds = _valid_bbox3(
            candidate.get("bbox_min"),
            candidate.get("bbox_max"),
        )
        if candidate_bounds is None:
            continue
        candidate_min, candidate_max = candidate_bounds
        candidate_strict_inside = _point_inside_xy(
            point,
            candidate_min,
            candidate_max,
        )
        candidate_fine_support_bounds, candidate_envelope_audit = (
            _validated_parent_fine_support_envelope(candidate)
        )
        candidate_inside_envelope = bool(
            candidate_fine_support_bounds is not None
            and _point_inside_xy(
                point,
                candidate_fine_support_bounds[0],
                candidate_fine_support_bounds[1],
            )
        )
        if not candidate_strict_inside and not candidate_inside_envelope:
            continue
        if candidate_class in CONTAINER_PARENTS:
            candidate_vertical_ok = bool(
                candidate_min[2] - 0.15 <= point[2] <= candidate_max[2] + 0.50
            )
        else:
            candidate_surface_z = _node_support_surface_z(candidate)
            vertical_delta = float(
                point[2]
                - (
                    candidate_surface_z
                    if candidate_surface_z is not None
                    else candidate_max[2]
                )
            )
            candidate_vertical_ok = bool(-0.30 <= vertical_delta <= 1.50)
        if candidate_vertical_ok:
            match_source = (
                "current_bbox"
                if candidate_strict_inside
                else "fine_support_envelope"
            )
            candidate_record = {
                "parent_id": str(candidate_id),
                "class_name": candidate_class,
                "bbox_min": candidate_min.astype(float).tolist(),
                "bbox_max": candidate_max.astype(float).tolist(),
                "match_source": match_source,
                "strict_inside_current_bbox": candidate_strict_inside,
                "inside_fine_support_envelope": candidate_inside_envelope,
                "fine_support_envelope": candidate_envelope_audit,
            }
            candidate_bbox_distance_m = _point_to_bbox_xy_distance(
                point,
                candidate_min,
                candidate_max,
            )
            center_distance = float(
                np.linalg.norm(
                    point[:2] - (candidate_min[:2] + candidate_max[:2]) * 0.5
                )
            )
            candidate_priority = _support_match_priority(match_source)
            candidate_record.update(
                {
                    "match_priority": candidate_priority,
                    "distance_to_current_bbox_xy_m": candidate_bbox_distance_m,
                    "distance_to_current_bbox_center_xy_m": center_distance,
                }
            )
            if not _support_match_is_strictly_better(
                candidate_priority=candidate_priority,
                candidate_bbox_distance_m=candidate_bbox_distance_m,
                candidate_center_distance_m=center_distance,
                requested_priority=int(
                    requested_support_match["match_priority"]
                ),
                requested_bbox_distance_m=requested_bbox_distance_m,
                requested_center_distance_m=requested_center_distance_m,
            ):
                continue
            competing_candidates.append(
                (
                    candidate_priority,
                    -candidate_bbox_distance_m,
                    -center_distance,
                    str(candidate_id),
                    candidate_record,
                )
            )
    if competing_candidates:
        competing_support = max(
            competing_candidates,
            key=lambda item: (item[0], item[1], item[2], item[3]),
        )[4]
        compatible = False
    if isinstance(audit, dict):
        audit.update(
            {
                "checked": True,
                "compatible": compatible,
                "reason": (
                    "compatible"
                    if compatible
                    else (
                        "better_matching_global_support"
                        if competing_support is not None
                        else vertical_failure_reason
                    )
                ),
                "horizontal_margin_m": margin,
                "parent_bbox_min": bounds_min.astype(float).tolist(),
                "parent_bbox_max": bounds_max.astype(float).tolist(),
                "object_center": point.astype(float).tolist(),
                "strict_inside_xy": strict_inside_xy,
                "inside_current_margin_xy": inside_current_margin_xy,
                "inside_fine_support_envelope_xy": (
                    inside_fine_support_envelope_xy
                ),
                "inside_xy": inside_xy,
                "allowed_geometry_source": allowed_geometry_source,
                "requested_support_match": requested_support_match,
                "fine_support_envelope": fine_support_envelope_audit,
                "vertical_ok": vertical_ok,
                "parent_support_surface_z": support_surface_z,
                "vertical_delta_from_support_m": vertical_delta_from_support_m,
                "object_max_center_above_support_m": (
                    max_center_above_support_m
                ),
                "competing_global_support": competing_support,
            }
        )
    return compatible


def _reevaluate_pending_fine_objects(
    cleaned: dict[str, Any],
    nodes: dict[str, Any],
) -> dict[str, Any]:
    """Reconsider algorithm-verified objects against the newest parent map.

    Pending records contain immutable detector/VLM evidence and a depth-derived
    world point.  Only parent geometry is recomputed here; no detector or VLM
    call is repeated.  A point claimed by a neighboring global support remains
    pending and is never attached to the requested parent.
    """

    raw_pending = cleaned.get("pending_fine_objects")
    pending = raw_pending if isinstance(raw_pending, list) else []
    remaining: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    reevaluated: list[dict[str, Any]] = []
    edges = cleaned.get("edges") if isinstance(cleaned.get("edges"), list) else []
    edge_keys = {
        (
            str(edge.get("child_id") or edge.get("target") or ""),
            str(edge.get("parent_id") or edge.get("source") or ""),
            str(edge.get("relation") or ""),
        )
        for edge in edges
        if isinstance(edge, dict)
    }
    for raw_record in pending:
        if not isinstance(raw_record, dict):
            continue
        record = copy.deepcopy(raw_record)
        node = record.get("node") if isinstance(record.get("node"), dict) else {}
        node_id = str(record.get("node_id") or node.get("node_id") or "")
        parent_id = str(record.get("parent_id") or node.get("parent_id") or "")
        parent = nodes.get(parent_id) if isinstance(nodes.get(parent_id), dict) else None
        support_audit: dict[str, Any] = {}
        compatible = (
            _support_volume_compatible(
                node,
                parent,
                all_nodes=nodes,
                parent_id=parent_id,
                audit=support_audit,
            )
            if node_id and parent is not None
            else None
        )
        record["reevaluation_count"] = int(record.get("reevaluation_count") or 0) + 1
        record["latest_support_check"] = support_audit
        audit_entry = {
            "node_id": node_id,
            "parent_id": parent_id,
            "compatible": compatible,
            "support_check": support_audit,
        }
        if compatible is True:
            restored = copy.deepcopy(node)
            restored_evidence = (
                restored.setdefault("evidence", {})
                if isinstance(restored.get("evidence"), dict)
                else {}
            )
            if not isinstance(restored.get("evidence"), dict):
                restored["evidence"] = restored_evidence
            restored_evidence["geometry_reevaluation"] = {
                "state": "recovered_after_parent_geometry_update",
                "reevaluation_count": record["reevaluation_count"],
                "support_check": support_audit,
            }
            nodes[node_id] = restored
            edge = record.get("edge") if isinstance(record.get("edge"), dict) else {
                "child_id": node_id,
                "parent_id": parent_id,
                "relation": str(node.get("parent_relation") or "on"),
                "confidence": float(node.get("confidence") or 0.0),
            }
            edge_key = (
                str(edge.get("child_id") or edge.get("target") or ""),
                str(edge.get("parent_id") or edge.get("source") or ""),
                str(edge.get("relation") or ""),
            )
            if edge_key not in edge_keys:
                edges.append(copy.deepcopy(edge))
                edge_keys.add(edge_key)
            recovered.append(audit_entry)
            continue
        reason = str(support_audit.get("reason") or "parent_geometry_unavailable")
        record["state"] = (
            "blocked_by_competing_global_support"
            if reason == "better_matching_global_support"
            else "awaiting_parent_geometry_update"
        )
        remaining.append(record)
        reevaluated.append(audit_entry)
    cleaned["pending_fine_objects"] = remaining
    cleaned["edges"] = edges
    return {
        "source_count": len(pending),
        "recovered_count": len(recovered),
        "remaining_count": len(remaining),
        "recovered": recovered,
        "remaining": reevaluated,
    }


def refresh_global_parent_geometry(
    fine_graph: dict[str, Any],
    finalized_coarse_graph: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refresh matching global nodes from the finalized coarse graph.

    Fine inspections can finish before online fixture geometry converges.  The
    immutable fine evidence stays unchanged, while exact-ID global parents are
    replaced with their finalized geometry immediately before pending-object
    reconciliation.  Local nodes and fine edges are never sourced from the
    coarse graph.
    """

    refreshed = copy.deepcopy(fine_graph)
    fine_nodes = (
        refreshed.get("nodes") if isinstance(refreshed.get("nodes"), dict) else {}
    )
    final_nodes = (
        finalized_coarse_graph.get("nodes")
        if isinstance(finalized_coarse_graph.get("nodes"), dict)
        else {}
    )
    updated: list[dict[str, Any]] = []
    for node_id, final_node in final_nodes.items():
        current = fine_nodes.get(node_id)
        if (
            not isinstance(current, dict)
            or not isinstance(final_node, dict)
            or _is_local_node(str(node_id), current)
            or _is_local_node(str(node_id), final_node)
        ):
            continue
        before_min = copy.deepcopy(current.get("bbox_min"))
        before_max = copy.deepcopy(current.get("bbox_max"))
        before_envelope = copy.deepcopy(
            current.get("fine_support_envelope")
            or (
                current.get("evidence", {}).get("fine_support_envelope")
                if isinstance(current.get("evidence"), dict)
                else None
            )
        )
        preserved_children = copy.deepcopy(current.get("children", []))
        replacement = copy.deepcopy(final_node)
        replacement["children"] = preserved_children
        fine_nodes[node_id] = replacement
        updated.append(
            {
                "node_id": str(node_id),
                "class_name": replacement.get("class_name"),
                "bbox_min_before": before_min,
                "bbox_max_before": before_max,
                "bbox_min_final": copy.deepcopy(replacement.get("bbox_min")),
                "bbox_max_final": copy.deepcopy(replacement.get("bbox_max")),
                "fine_support_envelope_before": before_envelope,
                "fine_support_envelope_final": copy.deepcopy(
                    replacement.get("fine_support_envelope")
                    or (
                        replacement.get("evidence", {}).get(
                            "fine_support_envelope"
                        )
                        if isinstance(replacement.get("evidence"), dict)
                        else None
                    )
                ),
            }
        )
    refreshed["nodes"] = fine_nodes
    report = {
        "source": "finalized_coarse_scene_graph_exact_node_id",
        "updated_parent_count": len(updated),
        "updated_parents": updated,
        "local_evidence_changed": False,
    }
    refreshed["finalized_parent_geometry_refresh"] = report
    return refreshed, report


def _has_valid_capture_time_geometry_corroboration(
    node_id: str,
    node: dict[str, Any],
    current_support_audit: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Validate a previously persisted same-capture depth corroboration.

    A finalized coarse parent can have a lower support-surface estimate than
    the online parent used for the immutable RGB-D capture.  The initial merge
    independently validates that narrow discrepancy against the exact online
    node.  Later cumulative sanitization must revalidate, rather than erase,
    the persisted decision.
    """

    result: dict[str, Any] = {
        "checked": True,
        "accepted": False,
        "reason": "",
        "ground_truth_used": False,
    }
    evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
    projection = (
        evidence.get("projection")
        if isinstance(evidence.get("projection"), dict)
        else {}
    )
    previous_check = (
        projection.get("parent_support_check")
        if isinstance(projection.get("parent_support_check"), dict)
        else {}
    )
    corroboration = (
        previous_check.get("online_capture_geometry_corroboration")
        if isinstance(
            previous_check.get("online_capture_geometry_corroboration"), dict
        )
        else {}
    )
    capture_name = str(evidence.get("capture_dir") or "").rstrip("/").rsplit("/", 1)[-1]

    def finite_float(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    center_delta_m = finite_float(corroboration.get("center_delta_m"))
    support_drift_m = finite_float(corroboration.get("support_surface_drift_m"))
    accepted = bool(
        current_support_audit.get("reason")
        == "object_center_above_class_support_limit"
        and current_support_audit.get("strict_inside_xy") is True
        and str(projection.get("method") or "").startswith("depth_")
        and previous_check.get("compatible") is True
        and previous_check.get("strict_inside_xy") is True
        and previous_check.get("vertical_ok") is True
        and previous_check.get("reason")
        == "capture_time_depth_geometry_corroboration"
        and corroboration.get("accepted") is True
        and corroboration.get("ground_truth_used") is False
        and corroboration.get("source")
        == "online_runtime_immutable_rgbd_geometry"
        and bool(capture_name)
        and f"::{capture_name}::" in str(node_id)
        and center_delta_m is not None
        and center_delta_m <= 0.08
        and support_drift_m is not None
        and support_drift_m >= 0.08
    )
    result.update(
        {
            "accepted": accepted,
            "reason": (
                "persisted_same_capture_depth_corroboration_valid"
                if accepted
                else "persisted_capture_geometry_contract_failed"
            ),
            "capture_name": capture_name,
            "center_delta_m": center_delta_m,
            "support_surface_drift_m": support_drift_m,
            "source": corroboration.get("source"),
        }
    )
    return accepted, result


def sanitize_fine_scene_graph(graph: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a cleaned copy while preserving the source graph unchanged."""

    cleaned = copy.deepcopy(graph)
    nodes = cleaned.get("nodes") if isinstance(cleaned.get("nodes"), dict) else {}
    pending_report = _reevaluate_pending_fine_objects(cleaned, nodes)
    dropped: list[dict[str, Any]] = []
    for node_id, node in list(nodes.items()):
        if not isinstance(node, dict) or not _is_local_node(str(node_id), node):
            continue
        parent_id = str(node.get("parent_id") or "")
        parent = nodes.get(parent_id) if isinstance(nodes.get(parent_id), dict) else None
        evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
        attributes = evidence.get("attributes") if isinstance(evidence.get("attributes"), dict) else {}
        reason = ""
        support_audit: dict[str, Any] = {}
        if attributes.get("proposal_group") == "support_anchor":
            reason = "support_anchor_not_a_fine_object"
        elif parent is not None and canonical_class_name(node.get("class_name")) == canonical_class_name(
            parent.get("class_name")
        ):
            reason = "same_class_as_global_parent"
        elif parent is not None:
            support_compatible = _support_volume_compatible(
                node,
                parent,
                all_nodes=nodes,
                parent_id=parent_id,
                audit=support_audit,
            )
            if support_compatible is False:
                corroborated, corroboration_audit = (
                    _has_valid_capture_time_geometry_corroboration(
                        str(node_id),
                        node,
                        support_audit,
                    )
                )
                support_audit["persisted_capture_time_geometry_corroboration"] = (
                    corroboration_audit
                )
                if corroborated:
                    support_audit["compatible"] = True
                    support_audit["reason"] = (
                        "capture_time_depth_geometry_corroboration"
                    )
                else:
                    reason = "outside_global_parent_support_volume"
        if reason:
            drop = {
                "node_id": str(node_id),
                "class_name": node.get("class_name"),
                "parent_id": parent_id,
                "reason": reason,
            }
            if support_audit:
                drop["support_check"] = support_audit
            dropped.append(drop)
            nodes.pop(node_id, None)

    retained_ids = set(nodes)
    edges = [
        edge
        for edge in cleaned.get("edges", [])
        if isinstance(edge, dict)
        and str(edge.get("child_id") or edge.get("target") or "") in retained_ids
        and str(edge.get("parent_id") or edge.get("source") or "") in retained_ids
    ]
    for node in nodes.values():
        if isinstance(node, dict):
            node["children"] = []
    for edge in edges:
        child = str(edge.get("child_id") or edge.get("target") or "")
        parent_id = str(edge.get("parent_id") or edge.get("source") or "")
        parent = nodes.get(parent_id)
        if isinstance(parent, dict) and child not in parent["children"]:
            parent["children"].append(child)
    report = {
        "source_node_count": len((graph.get("nodes") or {})),
        "sanitized_node_count": len(nodes),
        "dropped_count": len(dropped),
        "dropped": dropped,
        "pending_geometry": pending_report,
        "policy": [
            "exclude_support_anchors",
            "exclude_same_class_as_parent",
            "exclude_depth_points_outside_parent_support_volume",
            "exclude_class_impossible_height_above_observed_support_surface",
            "exclude_depth_points_claimed_by_neighboring_global_support",
            "allow_only_prevalidated_bounded_online_temporal_support_envelopes",
            "prefer_current_parent_bbox_over_support_envelope",
            "retain_only_revalidated_same_capture_depth_support_drift_corroboration",
        ],
    }
    cleaned["nodes"] = nodes
    cleaned["edges"] = edges
    cleaned["sanitization"] = report
    return cleaned, report
