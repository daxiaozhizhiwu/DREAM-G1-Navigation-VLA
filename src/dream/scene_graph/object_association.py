from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from dream.scene_graph.instance_extractor import (
    bbox_iou_3d,
    canonical_class_name,
    interval_overlap_ratio,
    merge_scene_objects,
    slugify,
)
from dream.scene_graph.schema import DreamSceneObject


@dataclass
class ObjectAssociationConfig:
    enabled: bool = False
    same_class_only: bool = True
    spatial_weight: float = 1.0
    visual_weight: float = 0.35
    text_weight: float = 0.15
    min_overall_similarity: float = 0.35
    min_visual_similarity: float = 0.55
    max_center_distance: float = 0.75
    min_iou: float = 0.05
    large_object_long_range: bool = False
    large_object_classes: tuple[str, ...] = (
        "cabinet",
        "fridge",
        "refrigerator",
        "television",
        "table",
        "desk",
        "door",
        "shelf",
        "bed",
    )
    large_object_max_center_distance: float = 4.5
    large_object_min_visual_similarity: float = 0.82
    large_object_min_vertical_overlap: float = 0.55
    large_object_min_extent_similarity: float = 0.45
    fragment_merge_enabled: bool = False
    fragment_merge_classes: tuple[str, ...] = ("bed", "table", "desk")
    fragment_max_axis_gap: float = 0.55
    fragment_min_cross_axis_overlap: float = 0.60
    fragment_min_vertical_overlap: float = 0.10
    fragment_min_visual_similarity: float = 0.75
    direction_aware_fragment_merge: bool = True
    fragment_min_axis_alignment: float = 0.93
    shared_bridge_fragment_min_extent_similarity: float = 0.75
    shared_bridge_fragment_max_normalized_axis_gap: float = 0.25


def _round_list(value: np.ndarray | list[float], digits: int = 6) -> list[float]:
    return [round(float(x), digits) for x in np.asarray(value, dtype=np.float32).reshape(-1).tolist()]


def _feature_cosine(a: DreamSceneObject, b: DreamSceneObject) -> float:
    if a.feature_mean is None or b.feature_mean is None:
        return 0.0
    av = np.asarray(a.feature_mean, dtype=np.float32).reshape(-1)
    bv = np.asarray(b.feature_mean, dtype=np.float32).reshape(-1)
    if av.size == 0 or bv.size == 0 or av.shape != bv.shape:
        return 0.0
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom <= 1e-9:
        return 0.0
    return float(np.clip(np.dot(av, bv) / denom, -1.0, 1.0))


def _extent_similarity(a: DreamSceneObject, b: DreamSceneObject) -> float:
    a_extent = np.maximum(np.asarray(a.extent, dtype=np.float32), 1e-6)
    b_extent = np.maximum(np.asarray(b.extent, dtype=np.float32), 1e-6)
    ratios = np.minimum(a_extent, b_extent) / np.maximum(a_extent, b_extent)
    return float(np.clip(np.mean(ratios), 0.0, 1.0))


def _center_similarity(distance: float, max_distance: float) -> float:
    if max_distance <= 1e-6:
        return 0.0
    return float(np.clip(1.0 - distance / max_distance, 0.0, 1.0))


def _xy_overlap_ratio(a: DreamSceneObject, b: DreamSceneObject) -> float:
    x_overlap = interval_overlap_ratio(a.bbox_min[0], a.bbox_max[0], b.bbox_min[0], b.bbox_max[0])
    y_overlap = interval_overlap_ratio(a.bbox_min[1], a.bbox_max[1], b.bbox_min[1], b.bbox_max[1])
    return float(np.sqrt(max(0.0, x_overlap) * max(0.0, y_overlap)))


def _interval_gap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    return max(0.0, max(float(a_min), float(b_min)) - min(float(a_max), float(b_max)))


def _normalized_axis_gap(gap: float, a_extent: float, b_extent: float) -> float:
    shorter_extent = max(1e-6, min(float(a_extent), float(b_extent)))
    return float(gap) / shorter_extent


def _oriented_fragment_evidence(
    candidate: DreamSceneObject,
    existing: DreamSceneObject,
    config: ObjectAssociationConfig,
) -> dict[str, Any]:
    first = candidate.geometry_stats.get("oriented_bbox_xy")
    second = existing.geometry_stats.get("oriented_bbox_xy")
    unavailable = {
        "available": False,
        "eligible": False,
        "axis_alignment": 0.0,
        "major_axis_gap_m": float("inf"),
        "minor_axis_overlap_ratio": 0.0,
    }
    if not isinstance(first, dict) or not isinstance(second, dict):
        return unavailable
    try:
        first_axis = np.asarray(first["major_axis_xy"], dtype=np.float64)
        second_axis = np.asarray(second["major_axis_xy"], dtype=np.float64)
        first_center = np.asarray(first["center_xy"], dtype=np.float64)
        second_center = np.asarray(second["center_xy"], dtype=np.float64)
        first_major = float(first["major_extent_m"])
        second_major = float(second["major_extent_m"])
        first_minor = float(first["minor_extent_m"])
        second_minor = float(second["minor_extent_m"])
    except (KeyError, TypeError, ValueError):
        return unavailable
    if (
        first_axis.shape != (2,)
        or second_axis.shape != (2,)
        or first_center.shape != (2,)
        or second_center.shape != (2,)
        or min(first_major, second_major, first_minor, second_minor) <= 0.0
    ):
        return unavailable
    if float(np.dot(first_axis, second_axis)) < 0.0:
        second_axis = -second_axis
    shared_major = first_axis + second_axis
    shared_major /= max(float(np.linalg.norm(shared_major)), 1.0e-9)
    shared_minor = np.asarray(
        [-shared_major[1], shared_major[0]],
        dtype=np.float64,
    )
    delta = second_center - first_center
    major_distance = abs(float(np.dot(delta, shared_major)))
    minor_distance = abs(float(np.dot(delta, shared_minor)))
    major_gap = max(
        0.0,
        major_distance - 0.5 * (first_major + second_major),
    )
    minor_intersection = max(
        0.0,
        0.5 * (first_minor + second_minor) - minor_distance,
    )
    minor_overlap = minor_intersection / max(
        min(first_minor, second_minor),
        1.0e-9,
    )
    alignment = abs(float(np.dot(first_axis, second_axis)))
    eligible = bool(
        config.direction_aware_fragment_merge
        and alignment >= float(config.fragment_min_axis_alignment)
        and major_gap <= float(config.fragment_max_axis_gap)
        and minor_overlap >= float(config.fragment_min_cross_axis_overlap)
    )
    return {
        "available": True,
        "eligible": eligible,
        "axis_alignment": round(alignment, 6),
        "major_axis_gap_m": round(major_gap, 6),
        "minor_axis_overlap_ratio": round(
            float(np.clip(minor_overlap, 0.0, 1.0)),
            6,
        ),
        "shared_major_axis_xy": _round_list(shared_major),
    }


def association_similarity(
    candidate: DreamSceneObject,
    existing: DreamSceneObject,
    config: ObjectAssociationConfig,
) -> dict[str, Any]:
    candidate_class = canonical_class_name(candidate.class_name)
    existing_class = canonical_class_name(existing.class_name)
    same_class = candidate_class == existing_class
    center_distance = float(np.linalg.norm(candidate.center - existing.center))
    iou = bbox_iou_3d(candidate.bbox_min, candidate.bbox_max, existing.bbox_min, existing.bbox_max)
    center_sim = _center_similarity(center_distance, float(config.max_center_distance))
    visual_sim = _feature_cosine(candidate, existing)
    text_sim = 1.0 if same_class else 0.0
    z_overlap = interval_overlap_ratio(
        candidate.bbox_min[2],
        candidate.bbox_max[2],
        existing.bbox_min[2],
        existing.bbox_max[2],
    )
    xy_overlap = _xy_overlap_ratio(candidate, existing)
    extent_sim = _extent_similarity(candidate, existing)
    oriented_fragment = _oriented_fragment_evidence(
        candidate,
        existing,
        config,
    )
    x_overlap = interval_overlap_ratio(
        candidate.bbox_min[0], candidate.bbox_max[0], existing.bbox_min[0], existing.bbox_max[0]
    )
    y_overlap = interval_overlap_ratio(
        candidate.bbox_min[1], candidate.bbox_max[1], existing.bbox_min[1], existing.bbox_max[1]
    )
    x_gap = _interval_gap(
        candidate.bbox_min[0], candidate.bbox_max[0], existing.bbox_min[0], existing.bbox_max[0]
    )
    y_gap = _interval_gap(
        candidate.bbox_min[1], candidate.bbox_max[1], existing.bbox_min[1], existing.bbox_max[1]
    )
    x_gap_normalized = _normalized_axis_gap(x_gap, candidate.extent[0], existing.extent[0])
    y_gap_normalized = _normalized_axis_gap(y_gap, candidate.extent[1], existing.extent[1])
    spatial_sim = float(max(iou, center_sim, 0.5 * xy_overlap + 0.5 * z_overlap * xy_overlap))
    total_weight = max(
        1e-6,
        float(config.spatial_weight) + float(config.visual_weight) + float(config.text_weight),
    )
    overall = float(
        (
            float(config.spatial_weight) * spatial_sim
            + float(config.visual_weight) * visual_sim
            + float(config.text_weight) * text_sim
        )
        / total_weight
    )
    candidate_split_sources = set(candidate.geometry_stats.get("bridge_split_sources", []))
    existing_split_sources = set(existing.geometry_stats.get("bridge_split_sources", []))
    candidate_split = candidate.geometry_stats.get("bridge_split", {}).get("source_cluster")
    existing_split = existing.geometry_stats.get("bridge_split", {}).get("source_cluster")
    if candidate_split:
        candidate_split_sources.add(str(candidate_split))
    if existing_split:
        existing_split_sources.add(str(existing_split))
    same_split_source = bool(candidate_split_sources & existing_split_sources)

    large_classes = {canonical_class_name(name) for name in config.large_object_classes}
    fragment_classes = {canonical_class_name(name) for name in config.fragment_merge_classes}
    shared_bridge_fragment_candidate = (
        bool(config.large_object_long_range)
        and bool(config.fragment_merge_enabled)
        and same_class
        and candidate_class in fragment_classes
        and same_split_source
        and visual_sim
        >= max(
            float(config.fragment_min_visual_similarity),
            float(config.large_object_min_visual_similarity),
        )
        and z_overlap
        >= max(
            float(config.fragment_min_vertical_overlap),
            float(config.large_object_min_vertical_overlap),
        )
        and extent_sim >= float(config.shared_bridge_fragment_min_extent_similarity)
    )
    shared_bridge_fragment_spatial_support = bool(
        (
            x_gap <= float(config.fragment_max_axis_gap)
            and x_gap_normalized <= float(config.shared_bridge_fragment_max_normalized_axis_gap)
            and y_overlap >= float(config.fragment_min_cross_axis_overlap)
        )
        or (
            y_gap <= float(config.fragment_max_axis_gap)
            and y_gap_normalized <= float(config.shared_bridge_fragment_max_normalized_axis_gap)
            and x_overlap >= float(config.fragment_min_cross_axis_overlap)
        )
    )
    shared_bridge_fragment_match = bool(
        shared_bridge_fragment_candidate and shared_bridge_fragment_spatial_support
    )
    long_range_large_candidate = (
        bool(config.large_object_long_range)
        and same_class
        and candidate_class in large_classes
        and center_distance <= float(config.large_object_max_center_distance)
        and visual_sim >= float(config.large_object_min_visual_similarity)
        and z_overlap >= float(config.large_object_min_vertical_overlap)
        and extent_sim >= float(config.large_object_min_extent_similarity)
    )
    # Two separate fixtures of the same model (for example adjacent hotel
    # beds) can have almost identical visual embeddings. Appearance and a
    # shared pre-split DBSCAN cluster are therefore not sufficient by
    # themselves: a same-source sibling must also look like two complementary
    # fragments (small absolute and scale-normalized gap, overlap on the other
    # axis, compatible vertical support, and similar extents). Actual 3-D
    # overlap remains independent spatial evidence.
    long_range_spatial_support = bool(
        float(iou) > 1e-6 or shared_bridge_fragment_match
    )
    long_range_large_match = bool(long_range_large_candidate and long_range_spatial_support)
    local_match = (
        same_class
        and (
            center_distance <= float(config.max_center_distance)
            or iou >= float(config.min_iou)
        )
        and visual_sim >= float(config.min_visual_similarity)
        and overall >= float(config.min_overall_similarity)
    )
    fragment_candidate = (
        bool(config.fragment_merge_enabled)
        and same_class
        and candidate_class in fragment_classes
        and not same_split_source
        and visual_sim >= float(config.fragment_min_visual_similarity)
        and z_overlap >= float(config.fragment_min_vertical_overlap)
        and (
            bool(oriented_fragment["eligible"])
            or
            (
                x_gap <= float(config.fragment_max_axis_gap)
                and y_overlap >= float(config.fragment_min_cross_axis_overlap)
            )
            or (
                y_gap <= float(config.fragment_max_axis_gap)
                and x_overlap >= float(config.fragment_min_cross_axis_overlap)
            )
        )
    )
    # A small one-axis gap plus overlap on the other axis also describes two
    # complete, adjacent fixtures (the two beds in hotel_suite_large are the
    # concrete failure case).  For candidates without shared split provenance,
    # require their robust 3-D boxes to overlap, or their centers to remain in
    # the normal local-association radius, as evidence that they are
    # duplicate/partial observations of one fixture.  Shared bridge-split
    # fragments are handled independently by the long-range path above.
    fragment_spatial_support = bool(
        float(iou) > 1e-6 or center_distance <= float(config.max_center_distance)
    )
    fragment_match = bool(fragment_candidate and fragment_spatial_support)
    eligible = (same_class or not config.same_class_only) and (
        local_match
        or long_range_large_match
        or shared_bridge_fragment_match
        or fragment_match
    )
    if shared_bridge_fragment_match and not (local_match or long_range_large_match):
        reason = "shared_bridge_fragment_association"
    elif fragment_match and not (local_match or long_range_large_match):
        reason = "same_fixture_fragment_association"
    elif long_range_large_match and not local_match:
        reason = "large_object_visual_association"
    else:
        reason = "dovsg_style_association"
    return {
        "eligible": bool(eligible),
        "reason": reason,
        "overall": round(overall, 6),
        "spatial": round(spatial_sim, 6),
        "visual": round(visual_sim, 6),
        "text": round(text_sim, 6),
        "iou_3d": round(float(iou), 6),
        "center_distance": round(center_distance, 6),
        "xy_overlap": round(float(xy_overlap), 6),
        "z_overlap": round(float(z_overlap), 6),
        "extent_similarity": round(float(extent_sim), 6),
        "x_overlap": round(float(x_overlap), 6),
        "y_overlap": round(float(y_overlap), 6),
        "x_gap": round(float(x_gap), 6),
        "y_gap": round(float(y_gap), 6),
        "x_gap_normalized": round(float(x_gap_normalized), 6),
        "y_gap_normalized": round(float(y_gap_normalized), 6),
        "same_bridge_split_source": same_split_source,
        "shared_bridge_fragment_candidate": bool(shared_bridge_fragment_candidate),
        "shared_bridge_fragment_spatial_support": shared_bridge_fragment_spatial_support,
        "shared_bridge_fragment_match": shared_bridge_fragment_match,
        "long_range_large_candidate": bool(long_range_large_candidate),
        "long_range_spatial_support": long_range_spatial_support,
        "fragment_candidate": bool(fragment_candidate),
        "fragment_spatial_support": fragment_spatial_support,
        "oriented_fragment": oriented_fragment,
        "candidate_class": candidate.class_name,
        "existing_class": existing.class_name,
        "candidate_center": _round_list(candidate.center),
        "existing_center": _round_list(existing.center),
    }


def _object_priority(obj: DreamSceneObject) -> tuple[int, int, float]:
    return (len(set(obj.source_obs_ids)), obj.num_points, float(obj.confidence))


def _deterministic_object_order_key(obj: DreamSceneObject) -> tuple[Any, ...]:
    priority = _object_priority(obj)
    return (
        -priority[0],
        -priority[1],
        -priority[2],
        canonical_class_name(obj.class_name),
        str(obj.object_id),
        tuple(_round_list(obj.center)),
        tuple(_round_list(obj.bbox_min)),
        tuple(_round_list(obj.bbox_max)),
    )


def _fuse_with_association_audit(
    target: DreamSceneObject,
    candidate: DreamSceneObject,
    evidence: dict[str, Any],
    *,
    pass_index: int,
    stage: str,
) -> tuple[DreamSceneObject, dict[str, Any]]:
    before_id = target.object_id
    before_points = target.num_points
    candidate_id = candidate.object_id
    candidate_points = candidate.num_points
    target_history = list(target.geometry_stats.get("object_association", []))
    candidate_history = list(candidate.geometry_stats.get("object_association", []))
    fused = merge_scene_objects(target, candidate, evidence["reason"])
    history_entry = {
        "merged_object_id": candidate_id,
        "target_object_id_before_renumber": before_id,
        "reason": evidence["reason"],
        "association_pass": int(pass_index),
        "stage": stage,
        "evidence": evidence,
    }
    # A fixed-point merge can absorb an object that was itself fused in an
    # earlier pass. Preserve both branches of the audit trail on the surviving
    # object instead of discarding the secondary branch's history.
    fused.geometry_stats["object_association"] = (
        target_history + candidate_history + [history_entry]
    )
    return fused, {
        "target_object_id_before_renumber": before_id,
        "merged_object_id": candidate_id,
        "class_name": candidate.class_name,
        "target_points_before": before_points,
        "merged_points": candidate_points,
        "target_points_after": fused.num_points,
        "association_pass": int(pass_index),
        "stage": stage,
        "evidence": evidence,
    }


def _renumber_objects(objects: list[DreamSceneObject]) -> None:
    counts: dict[str, int] = {}
    for obj in sorted(objects, key=lambda item: (canonical_class_name(item.class_name), item.object_id)):
        key = slugify(obj.class_name)
        counts[key] = counts.get(key, 0) + 1
        obj.object_id = f"{key}_{counts[key]}"


def associate_and_fuse_objects(
    objects: list[DreamSceneObject],
    config: ObjectAssociationConfig,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[DreamSceneObject], dict[str, Any]]:
    if not config.enabled:
        return objects, {"enabled": False}

    accepted: list[DreamSceneObject] = []
    merges: list[dict[str, Any]] = []
    created: list[dict[str, Any]] = []
    comparisons = 0
    association_passes: list[dict[str, Any]] = []

    initial_comparisons = 0
    initial_merge_count = 0
    for candidate in sorted(objects, key=_deterministic_object_order_key):
        best_index: int | None = None
        best_evidence: dict[str, Any] | None = None
        for index, existing in enumerate(accepted):
            if config.same_class_only and canonical_class_name(
                candidate.class_name
            ) != canonical_class_name(existing.class_name):
                continue
            evidence = association_similarity(candidate, existing, config)
            comparisons += 1
            initial_comparisons += 1
            if not evidence["eligible"]:
                continue
            if best_evidence is None or float(evidence["overall"]) > float(best_evidence["overall"]):
                best_index = index
                best_evidence = evidence

        if best_index is None or best_evidence is None:
            accepted.append(candidate)
            created.append(
                {
                    "object_id": candidate.object_id,
                    "class_name": candidate.class_name,
                    "num_points": candidate.num_points,
                    "source_obs_ids": list(candidate.source_obs_ids),
                    "center": _round_list(candidate.center),
                }
            )
            continue

        fused, merge_audit = _fuse_with_association_audit(
            accepted[best_index],
            candidate,
            best_evidence,
            pass_index=1,
            stage="initial_greedy",
        )
        accepted[best_index] = fused
        merges.append(merge_audit)
        initial_merge_count += 1

    association_passes.append(
        {
            "pass_index": 1,
            "stage": "initial_greedy",
            "input_count": len(objects),
            "output_count": len(accepted),
            "comparisons": initial_comparisons,
            "merge_count": initial_merge_count,
            "converged": False,
        }
    )

    # The initial greedy scan never revisits objects that were accepted before
    # another object grew through fusion. Re-evaluate every surviving pair
    # after each subsequent fusion. At most ``len(objects) - 1`` such passes
    # can merge, so convergence is deterministic and does not need a heuristic
    # iteration cap.
    fixed_point_merge_count = 0
    pass_index = 2
    while True:
        ordered_indices = sorted(
            range(len(accepted)),
            key=lambda index: _deterministic_object_order_key(accepted[index]),
        )
        best_pair: tuple[int, int] | None = None
        best_pair_evidence: dict[str, Any] | None = None
        best_pair_rank: tuple[float, ...] | None = None
        pass_comparisons = 0

        for target_position, target_index in enumerate(ordered_indices):
            target = accepted[target_index]
            for candidate_index in ordered_indices[target_position + 1 :]:
                candidate = accepted[candidate_index]
                if config.same_class_only and canonical_class_name(
                    candidate.class_name
                ) != canonical_class_name(target.class_name):
                    continue
                evidence = association_similarity(candidate, target, config)
                comparisons += 1
                pass_comparisons += 1
                if not evidence["eligible"]:
                    continue
                rank = (
                    float(evidence["overall"]),
                    float(evidence["spatial"]),
                    float(evidence["visual"]),
                    float(evidence["iou_3d"]),
                    -float(evidence["center_distance"]),
                )
                if best_pair_rank is None or rank > best_pair_rank:
                    best_pair = (target_index, candidate_index)
                    best_pair_evidence = evidence
                    best_pair_rank = rank

        input_count = len(accepted)
        if best_pair is None or best_pair_evidence is None:
            association_passes.append(
                {
                    "pass_index": pass_index,
                    "stage": "fixed_point",
                    "input_count": input_count,
                    "output_count": input_count,
                    "comparisons": pass_comparisons,
                    "merge_count": 0,
                    "converged": True,
                }
            )
            break

        target_index, candidate_index = best_pair
        fused, merge_audit = _fuse_with_association_audit(
            accepted[target_index],
            accepted[candidate_index],
            best_pair_evidence,
            pass_index=pass_index,
            stage="fixed_point",
        )
        accepted[target_index] = fused
        accepted.pop(candidate_index)
        merges.append(merge_audit)
        fixed_point_merge_count += 1
        association_passes.append(
            {
                "pass_index": pass_index,
                "stage": "fixed_point",
                "input_count": input_count,
                "output_count": len(accepted),
                "comparisons": pass_comparisons,
                "merge_count": 1,
                "converged": False,
            }
        )
        pass_index += 1

    _renumber_objects(accepted)
    report = {
        "enabled": True,
        "config": asdict(config),
        "input_count": len(objects),
        "output_count": len(accepted),
        "comparisons": comparisons,
        "merge_count": len(merges),
        "initial_merge_count": initial_merge_count,
        "fixed_point_merge_count": fixed_point_merge_count,
        "created_count": len(created),
        "merges": merges,
        "created": created,
        "association_passes": association_passes,
        "converged": True,
    }
    if progress is not None:
        progress(
            "[association] "
            f"input={len(objects)}, output={len(accepted)}, "
            f"merged={len(merges)} (fixed_point={fixed_point_merge_count}), "
            f"comparisons={comparisons}, passes={len(association_passes)}"
        )
    return accepted, report
