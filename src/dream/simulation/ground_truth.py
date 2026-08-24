from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
import cv2
from PIL import Image


CLASS_ALIASES = {
    "floors": "floor",
    "flooring": "floor",
    "walls": "wall",
    "ceilings": "ceiling",
    "refrigerator": "fridge",
    "wall mounted tv": "television",
    "tv": "television",
    "table lamp": "lamp",
}


def canonical_class_name(value: Any) -> str:
    name = " ".join(str(value or "").lower().replace("_", " ").split())
    return CLASS_ALIASES.get(name, name)


def _normalized_class_aliases(class_aliases: dict[str, str] | None) -> dict[str, str]:
    return {
        canonical_class_name(source): canonical_class_name(target)
        for source, target in (class_aliases or {}).items()
        if canonical_class_name(source) and canonical_class_name(target)
    }


def _canonical_with_aliases(value: Any, class_aliases: dict[str, str]) -> str:
    name = canonical_class_name(value)
    visited: set[str] = set()
    while name in class_aliases and name not in visited:
        visited.add(name)
        target = class_aliases[name]
        if target == name:
            break
        name = target
    return name


def safe_node_id(value: Any, fallback: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value or "").strip()).strip("_")
    return text or fallback


def _vector(value: Any, length: int = 3) -> list[float] | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size < length or not np.all(np.isfinite(array[:length])):
        return None
    return [float(item) for item in array[:length]]


def _bbox(record: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    lower = _vector(record.get("bbox_min"))
    upper = _vector(record.get("bbox_max"))
    if lower is None or upper is None:
        aabb = record.get("aabb")
        if isinstance(aabb, (list, tuple)) and len(aabb) == 2:
            lower, upper = _vector(aabb[0]), _vector(aabb[1])
    if lower is None or upper is None:
        return None
    if any(upper[index] < lower[index] for index in range(3)):
        return None
    return lower, upper


def _bbox_overlap_over_smaller_3d(
    first: dict[str, Any],
    second: dict[str, Any],
) -> float:
    """Return 3D AABB intersection volume divided by the smaller box volume."""

    first_bounds = _bbox(first)
    second_bounds = _bbox(second)
    if first_bounds is None or second_bounds is None:
        return 0.0
    first_lower, first_upper = np.asarray(first_bounds[0]), np.asarray(first_bounds[1])
    second_lower, second_upper = np.asarray(second_bounds[0]), np.asarray(second_bounds[1])
    first_extent = np.maximum(0.0, first_upper - first_lower)
    second_extent = np.maximum(0.0, second_upper - second_lower)
    first_volume = float(np.prod(first_extent))
    second_volume = float(np.prod(second_extent))
    smaller_volume = min(first_volume, second_volume)
    if smaller_volume <= 1e-12:
        return 0.0
    intersection_extent = np.maximum(
        0.0,
        np.minimum(first_upper, second_upper) - np.maximum(first_lower, second_lower),
    )
    return float(np.prod(intersection_extent)) / smaller_volume


def _center(record: dict[str, Any], bounds: tuple[list[float], list[float]] | None) -> list[float] | None:
    center_value = record.get("center")
    if center_value is None:
        center_value = record.get("position")
    center = _vector(center_value)
    if center is not None:
        return center
    if bounds is None:
        return None
    lower, upper = bounds
    return [(lower[index] + upper[index]) * 0.5 for index in range(3)]


def _object_key(record: dict[str, Any], index: int) -> str:
    return safe_node_id(
        record.get("node_id") or record.get("object_id") or record.get("name"),
        f"object_{index:04d}",
    )


def _room_instances(record: dict[str, Any]) -> tuple[str, ...]:
    values = record.get("room_instances") or record.get("in_rooms") or []
    if isinstance(values, str):
        values = [values]
    return tuple(sorted(str(item) for item in values if str(item)))


def _fixture_axis_yaw(record: dict[str, Any]) -> float | None:
    """Return the undirected horizontal fixture axis from an XYZW quaternion."""

    orientation = _vector(record.get("orientation_xyzw"), length=4)
    if orientation is None:
        return None
    x, y, z, w = orientation
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-9:
        return None
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    yaw = math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    # Furniture axes are undirected: 0 and 180 degrees describe the same
    # assembly direction.
    return float(yaw % math.pi)


def _fixture_axes_compatible(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    max_yaw_difference_deg: float,
) -> bool:
    first_yaw = _fixture_axis_yaw(first)
    second_yaw = _fixture_axis_yaw(second)
    # Retain compatibility with exported assets that do not expose an
    # orientation. Direction gating is enforced whenever both poses exist.
    if first_yaw is None or second_yaw is None:
        return True
    difference = abs(first_yaw - second_yaw)
    difference = min(difference, math.pi - difference)
    return difference <= math.radians(max(0.0, float(max_yaw_difference_deg)))


def _xy_box_gap(
    first: tuple[list[float], list[float]],
    second: tuple[list[float], list[float]],
) -> float:
    gaps = []
    for axis in range(2):
        gaps.append(
            max(
                0.0,
                float(first[0][axis]) - float(second[1][axis]),
                float(second[0][axis]) - float(first[1][axis]),
            )
        )
    return float(math.hypot(*gaps))


def _aggregate_fixture_assemblies(
    records: list[dict[str, Any]],
    *,
    classes: set[str],
    xy_gap_m: float,
    max_yaw_difference_deg: float,
    class_aliases: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge co-located fixture parts into operational fixture assemblies.

    Some OmniGibson scenes model every shelf board as an independent object.
    Navigation and inspection, however, operate on the complete shelving unit.
    Parts are merged only when they share a semantic class and room and their XY
    footprints overlap or are separated by at most ``xy_gap_m``.
    """

    if not classes:
        return records, {"enabled": False, "groups": []}
    alias_map = class_aliases or {}

    def aggregate_class(record: dict[str, Any]) -> str:
        return _canonical_with_aliases(
            record.get("category") or record.get("class_name"),
            alias_map,
        )

    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        left, right = find(first), find(second)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for first in range(len(records)):
        first_class = aggregate_class(records[first])
        first_bounds = _bbox(records[first])
        first_rooms = _room_instances(records[first])
        if first_class not in classes or first_bounds is None or not first_rooms:
            continue
        for second in range(first + 1, len(records)):
            second_class = aggregate_class(records[second])
            second_bounds = _bbox(records[second])
            if second_class != first_class or second_bounds is None:
                continue
            if not set(first_rooms).intersection(_room_instances(records[second])):
                continue
            if not _fixture_axes_compatible(
                records[first],
                records[second],
                max_yaw_difference_deg=max_yaw_difference_deg,
            ):
                continue
            if _xy_box_gap(first_bounds, second_bounds) <= float(xy_gap_m):
                union(first, second)

    grouped: dict[int, list[int]] = {}
    for index in range(len(records)):
        grouped.setdefault(find(index), []).append(index)
    output: list[dict[str, Any]] = []
    report_groups: list[dict[str, Any]] = []
    assembly_index = 0
    for indices in grouped.values():
        members = [records[index] for index in indices]
        class_name = aggregate_class(members[0])
        if len(members) == 1 or class_name not in classes:
            output.extend(members)
            continue
        bounds = [_bbox(member) for member in members]
        bounds = [item for item in bounds if item is not None]
        if not bounds:
            output.extend(members)
            continue
        assembly_index += 1
        lower = np.min(np.asarray([item[0] for item in bounds], dtype=np.float64), axis=0)
        upper = np.max(np.asarray([item[1] for item in bounds], dtype=np.float64), axis=0)
        member_names = sorted(str(member.get("name") or member.get("node_id") or "") for member in members)
        merged = dict(members[0])
        merged.update(
            {
                "name": f"{class_name}_assembly_{assembly_index:03d}",
                "category": class_name,
                "class_name": class_name,
                "position": ((lower + upper) * 0.5).astype(float).tolist(),
                "bbox_min": lower.astype(float).tolist(),
                "bbox_max": upper.astype(float).tolist(),
                "room_instances": sorted({room for member in members for room in _room_instances(member)}),
                "_source_aliases": member_names,
                "_assembly_members": member_names,
            }
        )
        output.append(merged)
        report_groups.append(
            {
                "assembly_name": merged["name"],
                "class_name": class_name,
                "members": member_names,
                "bbox_min": merged["bbox_min"],
                "bbox_max": merged["bbox_max"],
            }
        )
    return output, {
        "enabled": True,
        "classes": sorted(classes),
        "xy_gap_m": float(xy_gap_m),
        "max_yaw_difference_deg": float(max_yaw_difference_deg),
        "groups": report_groups,
        "merged_source_objects": sum(max(0, len(item["members"]) - 1) for item in report_groups),
    }


def build_ground_truth_scene_graph(
    object_summary: dict[str, Any],
    *,
    fixture_classes: Iterable[str],
    evaluated_classes: Iterable[str] | None = None,
    graph_id: str = "omnigibson_ground_truth",
    aggregate_fixture_classes: Iterable[str] | None = None,
    fixture_assembly_xy_gap_m: float = 0.15,
    fixture_assembly_max_yaw_difference_deg: float = 20.0,
    max_fixture_horizontal_span_m: float | None = None,
    class_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert simulator object state into the DREAM scene-graph contract.

    Simulator IDs are retained as node IDs. Explicit OnTop / Inside relations
    win; fixture objects without an explicit parent are attached to floor_0.
    """

    class_alias_map = {
        canonical_class_name(source): canonical_class_name(target)
        for source, target in (class_aliases or {}).items()
        if canonical_class_name(source) and canonical_class_name(target)
    }
    fixtures = {canonical_class_name(item) for item in fixture_classes if canonical_class_name(item)}
    selected = (
        {canonical_class_name(item) for item in evaluated_classes if canonical_class_name(item)}
        if evaluated_classes is not None
        else set()
    )
    source_records = [item for item in object_summary.get("objects", []) if isinstance(item, dict)]
    aggregate_classes = {
        canonical_class_name(item)
        for item in aggregate_fixture_classes or []
        if canonical_class_name(item)
    }
    records, assembly_report = _aggregate_fixture_assemblies(
        source_records,
        classes=aggregate_classes,
        xy_gap_m=fixture_assembly_xy_gap_m,
        max_yaw_difference_deg=fixture_assembly_max_yaw_difference_deg,
        class_aliases=class_alias_map,
    )
    indexed: dict[str, dict[str, Any]] = {}
    name_to_id: dict[str, str] = {}
    floor_heights: list[float] = []
    excluded_fixtures: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        node_id = _object_key(record, index)
        source_class_name = canonical_class_name(
            record.get("category") or record.get("class_name")
        )
        class_name = class_alias_map.get(source_class_name, source_class_name)
        bounds = _bbox(record)
        center = _center(record, bounds)
        if class_name == "floor":
            if bounds is not None:
                floor_heights.append(float(bounds[1][2]))
            elif center is not None:
                floor_heights.append(float(center[2]))
            continue
        if not class_name or bounds is None or center is None:
            continue
        horizontal_span = max(
            float(bounds[1][0]) - float(bounds[0][0]),
            float(bounds[1][1]) - float(bounds[0][1]),
        )
        if (
            max_fixture_horizontal_span_m is not None
            and class_name in fixtures
            and horizontal_span > float(max_fixture_horizontal_span_m)
        ):
            excluded_fixtures.append(
                {
                    "source_name": record.get("name"),
                    "class_name": class_name,
                    "horizontal_span_m": horizontal_span,
                    "reason": "scene_spanning_fixture_geometry",
                }
            )
            continue
        indexed[node_id] = {
            "node_id": node_id,
            "object_id": node_id,
            "class_name": class_name,
            "parent_id": None,
            "parent_relation": None,
            "children": [],
            "is_part": False,
            "center": center,
            "bbox_min": bounds[0],
            "bbox_max": bounds[1],
            "nav_pose": None,
            "confidence": 1.0,
            "evidence": {
                "source": "omnigibson_ground_truth",
                "source_name": record.get("name"),
                "source_class_name": source_class_name,
                "room_instances": record.get("room_instances") or record.get("in_rooms"),
                "assembly_members": list(record.get("_assembly_members") or []),
            },
        }
        object_aliases = [record.get("name"), record.get("node_id"), record.get("object_id"), node_id]
        object_aliases.extend(record.get("_source_aliases") or [])
        for alias in object_aliases:
            if alias:
                name_to_id[str(alias)] = node_id

    floor_height = float(np.median(floor_heights)) if floor_heights else 0.0
    nodes: dict[str, dict[str, Any]] = {
        "floor_0": {
            "node_id": "floor_0",
            "object_id": None,
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
            "children": [],
            "is_part": False,
            "center": [0.0, 0.0, floor_height],
            "bbox_min": [0.0, 0.0, floor_height],
            "bbox_max": [0.0, 0.0, floor_height],
            "nav_pose": None,
            "confidence": 1.0,
            "evidence": {"source": "omnigibson_ground_truth", "floor_height": floor_height},
        }
    }
    nodes.update(indexed)

    # Only support/containment edges define the hierarchy. NextTo remains in
    # the raw simulator relation export and can later become a secondary edge.
    relation_priority = {"inside": 3, "on": 2, "on top": 2}
    parent_choice: dict[str, tuple[int, str, str, dict[str, Any]]] = {}
    for relation in object_summary.get("relations", []):
        if not isinstance(relation, dict):
            continue
        child_id = name_to_id.get(str(relation.get("child_id") or relation.get("child") or ""))
        parent_id = name_to_id.get(str(relation.get("parent_id") or relation.get("parent") or ""))
        relation_name = canonical_class_name(relation.get("relation"))
        if child_id not in indexed or parent_id not in indexed or child_id == parent_id:
            continue
        score = relation_priority.get(relation_name)
        if score is None:
            continue
        previous = parent_choice.get(child_id)
        if previous is None or score > previous[0]:
            normalized_relation = "inside" if relation_name == "inside" else "on" if relation_name in {"on", "on top"} else relation_name
            parent_choice[child_id] = (score, parent_id, normalized_relation, relation)

    for node_id, node in indexed.items():
        class_name = node["class_name"]
        choice = parent_choice.get(node_id)
        if choice is not None:
            _, parent_id, relation_name, evidence = choice
        elif class_name in fixtures:
            parent_id, relation_name = "floor_0", "on"
            evidence = {"source": "fixture_floor_default"}
        else:
            continue
        node["parent_id"] = parent_id
        node["parent_relation"] = relation_name
        node["evidence"]["parent_evidence"] = evidence
        nodes[parent_id]["children"].append(node_id)

    keep = {"floor_0"}
    keep.update(node_id for node_id, node in nodes.items() if node.get("class_name") in fixtures or node.get("class_name") in selected)
    changed = True
    while changed:
        changed = False
        for node_id in tuple(keep):
            parent_id = nodes.get(node_id, {}).get("parent_id")
            if parent_id and parent_id in nodes and parent_id not in keep:
                keep.add(parent_id)
                changed = True
    if fixtures or selected:
        nodes = {node_id: node for node_id, node in nodes.items() if node_id in keep}
        for node in nodes.values():
            node["children"] = [child for child in node.get("children", []) if child in nodes]
            if node.get("parent_id") not in nodes:
                node["parent_id"] = None
                node["parent_relation"] = None

    edges = [
        {
            "child_id": node_id,
            "parent_id": node["parent_id"],
            "relation": node["parent_relation"],
            "confidence": 1.0,
            "evidence": {"source": "omnigibson_ground_truth"},
        }
        for node_id, node in nodes.items()
        if node.get("parent_id") in nodes
    ]
    return {
        "graph_id": graph_id,
        "root_id": "floor_0",
        "nodes": nodes,
        "edges": edges,
        "secondary_edges": [],
        "ground_truth": True,
        "metadata": {
            "fixture_classes": sorted(fixtures),
            "evaluated_classes": sorted(selected),
            "source_object_count": len(source_records),
            "evaluated_node_count": max(0, len(nodes) - 1),
            "relation_source": "simulator_object_states_with_fixture_floor_fallback",
            "fixture_assembly_aggregation": assembly_report,
            "excluded_fixtures": excluded_fixtures,
            "max_fixture_horizontal_span_m": max_fixture_horizontal_span_m,
            "class_aliases": class_alias_map,
        },
    }


def build_fine_grained_ground_truth(
    object_summary: dict[str, Any],
    coarse_ground_truth: dict[str, Any],
    *,
    fixture_classes: Iterable[str],
    horizontal_margin_m: float = 0.08,
    support_contact_tolerance_m: float = 0.18,
    evaluated_classes: Iterable[str] | None = None,
    class_aliases: dict[str, str] | None = None,
    graph_id: str = "omnigibson_fine_ground_truth",
) -> dict[str, Any]:
    """Build evaluation-only small-object GT attached to coarse fixtures.

    Explicit simulator support relations are preferred. Missing support states
    are completed with a conservative geometric contact test, which is needed
    for fixed hotel assets such as table lamps whose ``OnTop`` state is absent.
    """

    class_alias_map = _normalized_class_aliases(class_aliases)

    def canonical(value: Any) -> str:
        return _canonical_with_aliases(value, class_alias_map)

    fixtures = {canonical(item) for item in fixture_classes if canonical(item)}
    fine_classes = {
        canonical(item)
        for item in evaluated_classes or []
        if canonical(item)
    }
    coarse_nodes = _nodes(coarse_ground_truth)
    alias_to_parent: dict[str, str] = {}
    fixture_nodes: dict[str, dict[str, Any]] = {}
    for node_id, node in coarse_nodes.items():
        if canonical(node.get("class_name")) not in fixtures:
            continue
        fixture_nodes[node_id] = node
        evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
        aliases = [node_id, node.get("object_id"), evidence.get("source_name")]
        aliases.extend(evidence.get("assembly_members") or [])
        for alias in aliases:
            if alias:
                alias_to_parent[str(alias)] = node_id

    records = [item for item in object_summary.get("objects", []) if isinstance(item, dict)]
    explicit_parent: dict[str, tuple[str, str]] = {}
    for relation in object_summary.get("relations", []):
        if not isinstance(relation, dict):
            continue
        child = str(relation.get("child_id") or relation.get("child") or "")
        parent_alias = str(relation.get("parent_id") or relation.get("parent") or "")
        relation_name = canonical_class_name(relation.get("relation"))
        if child and parent_alias in alias_to_parent and relation_name in {"inside", "on", "on top"}:
            explicit_parent[child] = (
                alias_to_parent[parent_alias],
                "inside" if relation_name == "inside" else "on",
            )

    structural_classes = {
        "agent",
        "ceiling",
        "door",
        "downlight",
        "fixed window",
        "floor",
        "room light",
        "robot visualization",
        "wall",
        "wall mounted sink",
        "window",
    }
    fine_nodes: dict[str, dict[str, Any]] = {}
    inferred_count = 0
    explicit_count = 0
    for index, record in enumerate(records):
        node_id = _object_key(record, index)
        raw_class_name = (
            record.get("evaluation_class_name")
            or record.get("category")
            or record.get("class_name")
        )
        source_class_name = canonical_class_name(raw_class_name)
        class_name = canonical(raw_class_name)
        bounds = _bbox(record)
        center = _center(record, bounds)
        if (
            not class_name
            or class_name in fixtures
            or class_name in structural_classes
            or (fine_classes and class_name not in fine_classes)
            or bounds is None
            or center is None
        ):
            continue
        parent_choice = explicit_parent.get(node_id)
        evidence_source = "simulator_support_relation"
        if parent_choice is None:
            candidates: list[tuple[float, str]] = []
            child_bottom = float(bounds[0][2])
            child_center = np.asarray(center, dtype=np.float64)
            for parent_id, parent in fixture_nodes.items():
                parent_bounds = _bbox(parent)
                if parent_bounds is None:
                    continue
                lower, upper = np.asarray(parent_bounds[0]), np.asarray(parent_bounds[1])
                inside_xy = bool(
                    lower[0] - horizontal_margin_m <= child_center[0] <= upper[0] + horizontal_margin_m
                    and lower[1] - horizontal_margin_m <= child_center[1] <= upper[1] + horizontal_margin_m
                )
                vertical_gap = abs(child_bottom - float(upper[2]))
                if inside_xy and vertical_gap <= float(support_contact_tolerance_m):
                    candidates.append((vertical_gap, parent_id))
            if not candidates:
                continue
            candidates.sort()
            parent_choice = (candidates[0][1], "on")
            evidence_source = "geometric_support_contact"
            inferred_count += 1
        else:
            explicit_count += 1
        parent_id, relation_name = parent_choice
        fine_nodes[node_id] = {
            "node_id": node_id,
            "object_id": node_id,
            "class_name": class_name,
            "parent_id": parent_id,
            "parent_relation": relation_name,
            "children": [],
            "is_part": False,
            "center": center,
            "bbox_min": bounds[0],
            "bbox_max": bounds[1],
            "confidence": 1.0,
            "source": "omnigibson_fine_ground_truth",
            "evidence": {
                "source": evidence_source,
                "source_name": record.get("name"),
                "source_class_name": source_class_name,
                "simulator_asset_category": record.get("simulator_asset_category")
                or record.get("category"),
                "room_instances": record.get("room_instances") or record.get("in_rooms"),
                "fine_grained_evaluation_node": True,
            },
        }

    nodes = {key: dict(value) for key, value in coarse_nodes.items()}
    for node in nodes.values():
        node["children"] = list(node.get("children") or [])
    nodes.update(fine_nodes)
    for node_id, node in fine_nodes.items():
        parent = nodes.get(str(node.get("parent_id")))
        if parent is not None and node_id not in parent["children"]:
            parent["children"].append(node_id)
    edges = [dict(item) for item in coarse_ground_truth.get("edges", []) if isinstance(item, dict)]
    edges.extend(
        {
            "child_id": node_id,
            "parent_id": node["parent_id"],
            "relation": node["parent_relation"],
            "confidence": 1.0,
            "evidence": {"source": node["evidence"]["source"]},
        }
        for node_id, node in fine_nodes.items()
    )
    return {
        "graph_id": graph_id,
        "root_id": coarse_ground_truth.get("root_id", "floor_0"),
        "nodes": nodes,
        "edges": edges,
        "secondary_edges": [],
        "ground_truth": True,
        "metadata": {
            "fine_grained_node_ids": sorted(fine_nodes),
            "fine_grained_node_count": len(fine_nodes),
            "explicit_support_relations": explicit_count,
            "inferred_support_relations": inferred_count,
            "ground_truth_used_by_algorithm": False,
            "evaluated_classes": sorted(fine_classes),
            "class_aliases": class_alias_map,
        },
    }


def write_navigation_ground_truth(
    traversability: np.ndarray,
    *,
    resolution_m: float,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Write an OmniGibson traversability map as a Nav2-compatible PGM/YAML pair."""

    array = np.asarray(traversability).squeeze()
    if array.ndim != 2 or array.size == 0:
        raise ValueError("traversability map must be a non-empty 2D array")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # OmniGibson row increases with world +Y; ROS map images use row 0 at +Y.
    free = np.flipud(array > 0)
    pgm = np.where(free, 254, 0).astype(np.uint8)
    pgm_path = output / "map_gt.pgm"
    Image.fromarray(pgm, mode="L").save(pgm_path)
    height, width = pgm.shape
    origin = [-0.5 * width * float(resolution_m), -0.5 * height * float(resolution_m), 0.0]
    yaml_payload = {
        "image": pgm_path.name,
        "mode": "trinary",
        "resolution": float(resolution_m),
        "origin": origin,
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }
    yaml_path = output / "map_gt.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    metadata = {
        "map_yaml": str(yaml_path),
        "map_pgm": str(pgm_path),
        "width": width,
        "height": height,
        "resolution_m": float(resolution_m),
        "origin": origin,
        "free_cells": int(np.count_nonzero(free)),
        "occupied_cells": int(free.size - np.count_nonzero(free)),
        "coordinate_convention": "ROS map; world +X right, +Y up, image row 0 at maximum Y",
    }
    (output / "navigation_gt_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def evaluate_navigation_occupancy(
    predicted_yaml: str | Path,
    ground_truth_yaml: str | Path,
    *,
    obstacle_tolerance_m: float = 0.15,
) -> dict[str, Any]:
    """Evaluate a partial sensor map against GT in metric world coordinates.

    A lidar map represents obstacle *surfaces*, while a simulator
    traversability map marks every non-traversable cell, including solid
    interiors and out-of-scene background. The report therefore keeps strict
    global occupancy metrics as a completeness diagnostic and adds the primary
    surface metric on observable GT boundaries with a metric tolerance.
    """

    def load_map(path_value: str | Path) -> tuple[np.ndarray, dict[str, Any], Path]:
        yaml_path = Path(path_value).expanduser().resolve()
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        image_path = Path(str(payload["image"]))
        if not image_path.is_absolute():
            image_path = yaml_path.parent / image_path
        return np.asarray(Image.open(image_path), dtype=np.uint8), payload, image_path

    predicted, pred_meta, pred_image = load_map(predicted_yaml)
    expected, gt_meta, gt_image = load_map(ground_truth_yaml)
    pred_resolution = float(pred_meta["resolution"])
    gt_resolution = float(gt_meta["resolution"])
    pred_origin = np.asarray(pred_meta["origin"][:2], dtype=np.float64)
    gt_origin = np.asarray(gt_meta["origin"][:2], dtype=np.float64)
    gt_height, gt_width = expected.shape

    # Rasterize every predicted cell center into the GT grid. Sampling only the
    # GT cell center loses thin 5 cm lidar hit lines when GT uses 10 cm cells.
    pred_rows, pred_cols = np.indices(predicted.shape)
    world_x = pred_origin[0] + (pred_cols + 0.5) * pred_resolution
    world_y = pred_origin[1] + (predicted.shape[0] - pred_rows - 0.5) * pred_resolution
    gt_cols = np.floor((world_x - gt_origin[0]) / gt_resolution).astype(np.int64)
    gt_rows_bottom = np.floor((world_y - gt_origin[1]) / gt_resolution).astype(np.int64)
    gt_rows = gt_height - 1 - gt_rows_bottom
    inside = (
        (gt_cols >= 0)
        & (gt_cols < gt_width)
        & (gt_rows >= 0)
        & (gt_rows < gt_height)
    )
    sampled = np.full(expected.shape, 205, dtype=np.uint8)
    free_source = inside & (predicted >= 250)
    sampled[gt_rows[free_source], gt_cols[free_source]] = 254
    occupied_source = inside & (predicted <= 50)
    # Obstacle wins if free rays and a hit fall into the same coarser GT cell.
    sampled[gt_rows[occupied_source], gt_cols[occupied_source]] = 0
    pred_free = sampled >= 250
    pred_occupied = sampled <= 50
    pred_known = pred_free | pred_occupied
    gt_free = expected >= 250
    gt_occupied = expected <= 50
    gt_known = gt_free | gt_occupied

    def binary_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | int]:
        true_positive = int(np.count_nonzero(prediction & target))
        predicted_count = int(np.count_nonzero(prediction))
        expected_count = int(np.count_nonzero(target))
        union = int(np.count_nonzero(prediction | target))
        return {
            "true_positive": true_positive,
            "predicted": predicted_count,
            "expected": expected_count,
            "precision": true_positive / predicted_count if predicted_count else 0.0,
            "recall": true_positive / expected_count if expected_count else 0.0,
            "iou": true_positive / union if union else 0.0,
        }

    evaluated = pred_known & gt_known
    correct = (pred_free & gt_free) | (pred_occupied & gt_occupied)
    strict_occupied = binary_metrics(pred_occupied & gt_known, gt_occupied)

    adjacency_kernel = np.ones((3, 3), dtype=np.uint8)
    gt_obstacle_boundary = gt_occupied & (
        cv2.dilate(gt_free.astype(np.uint8), adjacency_kernel, iterations=1) > 0
    )
    tolerance_cells = max(1, int(math.ceil(float(obstacle_tolerance_m) / gt_resolution)))
    tolerance_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * tolerance_cells + 1, 2 * tolerance_cells + 1),
    )
    near_gt_boundary = cv2.dilate(
        gt_obstacle_boundary.astype(np.uint8), tolerance_kernel, iterations=1
    ).astype(bool)
    near_predicted_obstacle = cv2.dilate(
        pred_occupied.astype(np.uint8), tolerance_kernel, iterations=1
    ).astype(bool)
    near_observed = cv2.dilate(
        pred_known.astype(np.uint8), tolerance_kernel, iterations=1
    ).astype(bool)
    observable_gt_boundary = gt_obstacle_boundary & near_observed
    matched_predicted_surface = pred_occupied & near_gt_boundary
    matched_gt_surface = observable_gt_boundary & near_predicted_obstacle
    surface_precision = float(
        np.count_nonzero(matched_predicted_surface) / max(1, np.count_nonzero(pred_occupied))
    )
    surface_recall = float(
        np.count_nonzero(matched_gt_surface) / max(1, np.count_nonzero(observable_gt_boundary))
    )
    surface_f1 = (
        2.0 * surface_precision * surface_recall / (surface_precision + surface_recall)
        if surface_precision + surface_recall
        else 0.0
    )
    occupied_surface = {
        "predicted_surface_cells": int(np.count_nonzero(pred_occupied)),
        "observable_ground_truth_boundary_cells": int(np.count_nonzero(observable_gt_boundary)),
        "matched_predicted_surface_cells": int(np.count_nonzero(matched_predicted_surface)),
        "matched_ground_truth_boundary_cells": int(np.count_nonzero(matched_gt_surface)),
        "precision": surface_precision,
        "recall": surface_recall,
        "f1": surface_f1,
        "tolerance_m": float(obstacle_tolerance_m),
        "protocol": "observable_gt_obstacle_boundary_distance_tolerant",
    }
    return {
        "protocol": "world_coordinate_area_preserving_rasterization",
        "predicted_map": str(Path(predicted_yaml).expanduser().resolve()),
        "predicted_image": str(pred_image),
        "ground_truth_map": str(Path(ground_truth_yaml).expanduser().resolve()),
        "ground_truth_image": str(gt_image),
        "ground_truth_used_by_mapping": False,
        "known_coverage": float(np.count_nonzero(evaluated) / max(1, np.count_nonzero(gt_known))),
        "known_coverage_interpretation": "strict global completeness; includes GT solid/background occupied cells",
        "free_space_coverage": float(
            np.count_nonzero(pred_known & gt_free) / max(1, np.count_nonzero(gt_free))
        ),
        "known_cell_accuracy": float(np.count_nonzero(correct & evaluated) / max(1, np.count_nonzero(evaluated))),
        "free": binary_metrics(pred_free & gt_known, gt_free),
        "occupied": strict_occupied,
        "occupied_strict_global": strict_occupied,
        "occupied_surface": occupied_surface,
        "recommended_obstacle_quality_metric": "occupied_surface.f1",
        "evaluated_known_cells": int(np.count_nonzero(evaluated)),
        "ground_truth_known_cells": int(np.count_nonzero(gt_known)),
        "ground_truth_obstacle_boundary_cells": int(np.count_nonzero(gt_obstacle_boundary)),
    }


def _nodes(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = payload.get("nodes")
    if isinstance(raw, dict):
        return {str(key): value for key, value in raw.items() if isinstance(value, dict)}
    if isinstance(raw, list):
        return {
            str(item.get("node_id") or item.get("object_id") or index): item
            for index, item in enumerate(raw)
            if isinstance(item, dict)
        }
    return {}


def _prf(true_positive: int, predicted: int, expected: int) -> dict[str, float | int]:
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / expected if expected else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": int(true_positive),
        "predicted": int(predicted),
        "expected": int(expected),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def frustum_exposed_node_ids(
    ground_truth: dict[str, Any],
    frames: Iterable[dict[str, Any]],
) -> tuple[set[str], dict[str, Any]]:
    """Return GT nodes whose 3D box intersects at least one camera frustum.

    This is an exposure proxy, not an occlusion-aware visibility label. It is
    useful for separating trajectory coverage from recognition failures when
    pixel segmentation GT is unavailable.
    """

    frame_inputs: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    for frame in frames:
        try:
            pose = np.load(frame["camera_pose_path"]).astype(np.float64)
            intrinsics = np.load(frame["intrinsics_path"]).astype(np.float64)
            width = int(frame["width"])
            height = int(frame["height"])
        except (KeyError, OSError, TypeError, ValueError):
            continue
        if pose.shape == (4, 4) and intrinsics.shape == (3, 3):
            frame_inputs.append((np.linalg.inv(pose), intrinsics, width, height))

    exposed: set[str] = set()
    exposure_frames: dict[str, list[int]] = {}
    for node_id, node in _nodes(ground_truth).items():
        if canonical_class_name(node.get("class_name")) == "floor":
            continue
        bounds = _bbox(node)
        if bounds is None:
            continue
        lower, upper = np.asarray(bounds[0]), np.asarray(bounds[1])
        points = np.asarray(
            [[x, y, z, 1.0] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])],
            dtype=np.float64,
        )
        hit_frames: list[int] = []
        for frame_index, (world_to_camera, intrinsics, width, height) in enumerate(frame_inputs):
            camera = (world_to_camera @ points.T).T[:, :3]
            camera = camera[camera[:, 2] > 1e-4]
            if camera.size == 0:
                continue
            u = intrinsics[0, 0] * camera[:, 0] / camera[:, 2] + intrinsics[0, 2]
            v = intrinsics[1, 1] * camera[:, 1] / camera[:, 2] + intrinsics[1, 2]
            if float(u.max()) >= 0.0 and float(u.min()) < width and float(v.max()) >= 0.0 and float(v.min()) < height:
                hit_frames.append(frame_index)
        if hit_frames:
            exposed.add(node_id)
            exposure_frames[node_id] = hit_frames
    return exposed, {
        "method": "3d_aabb_camera_frustum_intersection",
        "occlusion_aware": False,
        "valid_frames": len(frame_inputs),
        "exposed_count": len(exposed),
        "exposure_frames": exposure_frames,
    }


def _bbox_surface_samples(
    lower: np.ndarray,
    upper: np.ndarray,
    samples_per_axis: int,
) -> np.ndarray:
    """Sample the six surfaces of an AABB without using simulator masks."""

    sample_count = max(2, int(samples_per_axis))
    axes = [
        np.linspace(float(lower[index]), float(upper[index]), sample_count)
        for index in range(3)
    ]
    points: list[list[float]] = []
    for fixed_axis in range(3):
        variable_axes = [index for index in range(3) if index != fixed_axis]
        for fixed_value in (float(lower[fixed_axis]), float(upper[fixed_axis])):
            for first in axes[variable_axes[0]]:
                for second in axes[variable_axes[1]]:
                    point = [0.0, 0.0, 0.0]
                    point[fixed_axis] = fixed_value
                    point[variable_axes[0]] = float(first)
                    point[variable_axes[1]] = float(second)
                    points.append(point)
    # Repeated edge/corner samples would otherwise overweight the boundary.
    return np.unique(np.asarray(points, dtype=np.float64), axis=0)


def observable_ground_truth_node_ids(
    ground_truth: dict[str, Any],
    frames: Iterable[dict[str, Any]],
    *,
    depth_scale: float = 1000.0,
    depth_tolerance_m: float = 0.18,
    samples_per_axis: int = 4,
    min_visible_samples: int = 2,
    min_visible_ratio: float = 0.05,
    frame_stride: int = 1,
    depth_neighborhood_radius_px: int = 1,
) -> tuple[set[str], dict[str, Any]]:
    """Freeze GT objects that had depth-supported line of sight in the episode.

    This protocol is deliberately evaluation-only. It projects sampled GT AABB
    surfaces into the recorded camera and accepts a node only when the measured
    RGB-D depth does not contain a closer occluder at enough projected samples.
    No simulator instance mask, object identity, or GT position is exposed to
    mapping, navigation, stopping, or recognition.
    """

    scale = max(float(depth_scale), 1.0e-9)
    tolerance = max(0.0, float(depth_tolerance_m))
    required_samples = max(1, int(min_visible_samples))
    required_ratio = float(np.clip(min_visible_ratio, 0.0, 1.0))
    stride = max(1, int(frame_stride))
    neighborhood = max(0, int(depth_neighborhood_radius_px))

    sampled_nodes: dict[str, dict[str, Any]] = {}
    for node_id, node in _nodes(ground_truth).items():
        if canonical_class_name(node.get("class_name")) == "floor":
            continue
        bounds = _bbox(node)
        if bounds is None:
            continue
        lower = np.asarray(bounds[0], dtype=np.float64)
        upper = np.asarray(bounds[1], dtype=np.float64)
        if np.any(upper < lower):
            continue
        points = _bbox_surface_samples(lower, upper, samples_per_axis)
        homogeneous = np.concatenate(
            [points, np.ones((points.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        sampled_nodes[node_id] = {
            "class_name": canonical_class_name(node.get("class_name")),
            "points": homogeneous,
            "sample_count": int(points.shape[0]),
        }

    observable: set[str] = set()
    per_node: dict[str, dict[str, Any]] = {
        node_id: {
            "class_name": item["class_name"],
            "sample_count": item["sample_count"],
            "first_observable_frame": None,
            "best_visible_samples": 0,
            "best_projected_samples": 0,
            "best_visible_ratio": 0.0,
        }
        for node_id, item in sampled_nodes.items()
    }
    valid_frames = 0
    skipped_frames = 0
    depth_read_failures = 0
    for source_frame_index, frame in enumerate(frames):
        if source_frame_index % stride:
            continue
        try:
            pose = np.load(frame["camera_pose_path"]).astype(np.float64)
            intrinsics = np.load(frame["intrinsics_path"]).astype(np.float64)
            depth_path = Path(str(frame["depth_path"])).expanduser()
            depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        except (KeyError, OSError, TypeError, ValueError):
            skipped_frames += 1
            continue
        if (
            pose.shape != (4, 4)
            or intrinsics.shape != (3, 3)
            or depth_raw is None
            or depth_raw.ndim != 2
        ):
            if depth_raw is None:
                depth_read_failures += 1
            skipped_frames += 1
            continue
        valid_frames += 1
        world_to_camera = np.linalg.inv(pose)
        depth_m = depth_raw.astype(np.float32) / scale
        height, width = depth_m.shape

        for node_id, item in sampled_nodes.items():
            if node_id in observable:
                continue
            camera = (world_to_camera @ item["points"].T).T[:, :3]
            camera = camera[camera[:, 2] > 1.0e-4]
            if camera.size == 0:
                continue
            u = intrinsics[0, 0] * camera[:, 0] / camera[:, 2] + intrinsics[0, 2]
            v = intrinsics[1, 1] * camera[:, 1] / camera[:, 2] + intrinsics[1, 2]
            inside = (
                (u >= 0.0)
                & (u < float(width))
                & (v >= 0.0)
                & (v < float(height))
            )
            projected = camera[inside]
            projected_u = np.rint(u[inside]).astype(np.int64)
            projected_v = np.rint(v[inside]).astype(np.int64)
            if projected.shape[0] == 0:
                continue

            visible_samples = 0
            valid_depth_samples = 0
            for point, pixel_u, pixel_v in zip(
                projected,
                projected_u,
                projected_v,
            ):
                x0 = max(0, int(pixel_u) - neighborhood)
                x1 = min(width, int(pixel_u) + neighborhood + 1)
                y0 = max(0, int(pixel_v) - neighborhood)
                y1 = min(height, int(pixel_v) + neighborhood + 1)
                patch = depth_m[y0:y1, x0:x1]
                usable = patch[np.isfinite(patch) & (patch > 0.0)]
                if usable.size == 0:
                    continue
                valid_depth_samples += 1
                # A high local quantile tolerates one foreground boundary pixel
                # while still rejecting a region covered by a closer occluder.
                measured_depth = float(np.percentile(usable, 75.0))
                if measured_depth + tolerance >= float(point[2]):
                    visible_samples += 1

            ratio = (
                visible_samples / valid_depth_samples
                if valid_depth_samples
                else 0.0
            )
            node_audit = per_node[node_id]
            if (
                visible_samples > int(node_audit["best_visible_samples"])
                or ratio > float(node_audit["best_visible_ratio"])
            ):
                node_audit.update(
                    {
                        "best_visible_samples": int(visible_samples),
                        "best_projected_samples": int(valid_depth_samples),
                        "best_visible_ratio": float(ratio),
                    }
                )
            if (
                visible_samples >= required_samples
                and ratio >= required_ratio
            ):
                observable.add(node_id)
                node_audit["first_observable_frame"] = int(
                    frame.get("frame_id", source_frame_index)
                )

    class_counts: dict[str, int] = {}
    for node_id in observable:
        class_name = str(per_node[node_id]["class_name"])
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    return observable, {
        "schema_version": "dream/observable_ground_truth/v1",
        "method": "recorded_depth_aabb_surface_line_of_sight",
        "occlusion_aware": True,
        "ground_truth_used_for_algorithm": False,
        "valid_frames": valid_frames,
        "skipped_frames": skipped_frames,
        "depth_read_failures": depth_read_failures,
        "observable_count": len(observable),
        "observable_node_ids": sorted(observable),
        "class_counts": dict(sorted(class_counts.items())),
        "per_node": per_node,
        "policy": {
            "depth_scale": scale,
            "depth_tolerance_m": tolerance,
            "samples_per_axis": max(2, int(samples_per_axis)),
            "min_visible_samples": required_samples,
            "min_visible_ratio": required_ratio,
            "frame_stride": stride,
            "depth_neighborhood_radius_px": neighborhood,
            "simulator_instance_masks_used": False,
        },
    }


def evaluate_scene_graph(
    predicted: dict[str, Any],
    ground_truth: dict[str, Any],
    *,
    classes: Iterable[str] | None = None,
    max_center_distance_m: float = 1.0,
    min_bbox_overlap_over_smaller: float = 0.0,
    ground_truth_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    class_filter = {canonical_class_name(item) for item in classes or [] if canonical_class_name(item)}
    id_filter = {str(item) for item in ground_truth_ids} if ground_truth_ids is not None else None
    pred_all_nodes = _nodes(predicted)
    gt_all_nodes = _nodes(ground_truth)
    pred_nodes = {
        key: value
        for key, value in pred_all_nodes.items()
        if canonical_class_name(value.get("class_name")) != "floor"
        and (not class_filter or canonical_class_name(value.get("class_name")) in class_filter)
    }
    gt_nodes = {
        key: value
        for key, value in gt_all_nodes.items()
        if canonical_class_name(value.get("class_name")) != "floor"
        and (not class_filter or canonical_class_name(value.get("class_name")) in class_filter)
        and (id_filter is None or key in id_filter)
    }
    overlap_threshold = max(0.0, min(1.0, float(min_bbox_overlap_over_smaller)))
    center_threshold = max(0.0, float(max_center_distance_m))
    candidates: list[tuple[float, float, str, str, float, str]] = []
    for gt_id, gt_node in gt_nodes.items():
        gt_center = _vector(gt_node.get("center"))
        if gt_center is None:
            continue
        for pred_id, pred_node in pred_nodes.items():
            if canonical_class_name(gt_node.get("class_name")) != canonical_class_name(pred_node.get("class_name")):
                continue
            pred_center = _vector(pred_node.get("center"))
            if pred_center is None:
                continue
            distance = math.dist(gt_center, pred_center)
            overlap = (
                _bbox_overlap_over_smaller_3d(gt_node, pred_node)
                if overlap_threshold > 0.0
                else 0.0
            )
            center_match = distance <= center_threshold
            overlap_match = overlap_threshold > 0.0 and overlap >= overlap_threshold
            if not center_match and not overlap_match:
                continue
            if center_match and overlap_match:
                match_basis = "center_and_bbox_overlap"
            elif overlap_match:
                match_basis = "bbox_overlap"
            else:
                match_basis = "center_distance"
            if center_threshold > 0.0 and center_match:
                center_quality = max(0.0, 1.0 - distance / center_threshold)
            else:
                center_quality = 1.0 if center_match and distance <= 1e-12 else 0.0
            match_quality = max(center_quality, overlap)
            candidates.append(
                (-match_quality, distance, gt_id, pred_id, overlap, match_basis)
            )
    candidates.sort()
    matches: list[dict[str, Any]] = []
    used_gt: set[str] = set()
    used_pred: set[str] = set()
    for _negative_quality, distance, gt_id, pred_id, overlap, match_basis in candidates:
        if gt_id in used_gt or pred_id in used_pred:
            continue
        used_gt.add(gt_id)
        used_pred.add(pred_id)
        matches.append(
            {
                "ground_truth_id": gt_id,
                "predicted_id": pred_id,
                "class_name": canonical_class_name(gt_nodes[gt_id].get("class_name")),
                "center_error_m": distance,
                "bbox_overlap_over_smaller": overlap,
                "match_basis": match_basis,
            }
        )

    gt_to_pred = {item["ground_truth_id"]: item["predicted_id"] for item in matches}
    parent_checked = 0
    parent_correct = 0
    relation_correct = 0
    for item in matches:
        gt_node = gt_nodes[item["ground_truth_id"]]
        pred_node = pred_nodes[item["predicted_id"]]
        gt_parent = gt_node.get("parent_id")
        if not gt_parent:
            continue
        gt_parent_class = canonical_class_name(gt_all_nodes.get(str(gt_parent), {}).get("class_name"))
        if str(gt_parent) == "floor_0" or gt_parent_class == "floor":
            parent_checked += 1
            pred_parent = pred_node.get("parent_id")
            pred_parent_class = canonical_class_name(
                pred_all_nodes.get(str(pred_parent), {}).get("class_name")
            )
            if str(pred_parent) == "floor_0" or pred_parent_class == "floor":
                parent_correct += 1
                if str(pred_node.get("parent_relation") or "") == str(gt_node.get("parent_relation") or ""):
                    relation_correct += 1
            continue
        if gt_parent not in gt_to_pred:
            continue
        parent_checked += 1
        if pred_node.get("parent_id") == gt_to_pred[gt_parent]:
            parent_correct += 1
            if str(pred_node.get("parent_relation") or "") == str(gt_node.get("parent_relation") or ""):
                relation_correct += 1

    errors = [float(item["center_error_m"]) for item in matches]
    class_names = sorted(
        {
            canonical_class_name(node.get("class_name"))
            for node in [*pred_nodes.values(), *gt_nodes.values()]
            if canonical_class_name(node.get("class_name"))
        }
    )
    node_detection_by_class = {
        class_name: _prf(
            sum(1 for item in matches if item["class_name"] == class_name),
            sum(
                1
                for node in pred_nodes.values()
                if canonical_class_name(node.get("class_name")) == class_name
            ),
            sum(
                1
                for node in gt_nodes.values()
                if canonical_class_name(node.get("class_name")) == class_name
            ),
        )
        for class_name in class_names
    }
    return {
        "node_detection": _prf(len(matches), len(pred_nodes), len(gt_nodes)),
        "node_detection_by_class": node_detection_by_class,
        "center_error_m": {
            "mean": float(np.mean(errors)) if errors else None,
            "median": float(np.median(errors)) if errors else None,
            "max": max(errors) if errors else None,
            "count": len(errors),
        },
        "parent_relation": {
            "evaluated": parent_checked,
            "parent_accuracy": parent_correct / parent_checked if parent_checked else None,
            "relation_accuracy": relation_correct / parent_checked if parent_checked else None,
        },
        "matches": matches,
        "unmatched_ground_truth": sorted(set(gt_nodes) - used_gt),
        "unmatched_predictions": sorted(set(pred_nodes) - used_pred),
        "settings": {
            "classes": sorted(class_filter),
            "max_center_distance_m": center_threshold,
            "min_bbox_overlap_over_smaller": overlap_threshold,
            "matching": (
                "class_constrained_greedy_center_or_3d_bbox_overlap"
                if overlap_threshold > 0.0
                else "class_constrained_greedy_center_distance"
            ),
            "ground_truth_id_filter": sorted(id_filter) if id_filter is not None else None,
        },
    }


def evaluate_fine_grained_scene_graph(
    predicted: dict[str, Any],
    ground_truth: dict[str, Any],
    *,
    coarse_matches: Iterable[dict[str, Any]],
    inspected_predicted_parent_ids: Iterable[str] | None = None,
    class_aliases: dict[str, str] | None = None,
    max_center_distance_m: float = 0.50,
) -> dict[str, Any]:
    """Evaluate local fine objects with class, parent, and 3D constraints.

    The paper-default protocol leaves ``inspected_predicted_parent_ids`` unset
    and evaluates every frozen fine-grained GT node.  A missed coarse parent or
    failed inspection therefore remains a legitimate fine-grained false
    negative instead of silently shrinking the denominator.

    When ``inspected_predicted_parent_ids`` is provided, the metric is a
    diagnostic conditioned on successful active inspections: only local
    predictions under those fixtures and GT children of their coarse-matched
    fixtures are in scope.  This subset measures observation/recognition
    quality after arrival, but must not replace the full frozen-GT result.
    """

    pred_all = _nodes(predicted)
    gt_all = _nodes(ground_truth)
    class_alias_map = _normalized_class_aliases(class_aliases)

    def canonical(value: Any) -> str:
        return _canonical_with_aliases(value, class_alias_map)

    all_pred_nodes = {
        node_id: node
        for node_id, node in pred_all.items()
        if "::local::" in node_id or node.get("source") == "local_fine_grained_image"
    }
    fine_ids = set((ground_truth.get("metadata") or {}).get("fine_grained_node_ids") or [])
    all_gt_nodes = {node_id: node for node_id, node in gt_all.items() if node_id in fine_ids}
    predicted_parent_to_gt = {
        str(item.get("predicted_id")): str(item.get("ground_truth_id"))
        for item in coarse_matches
        if isinstance(item, dict) and item.get("predicted_id") and item.get("ground_truth_id")
    }
    requested_inspected_parents = (
        {str(item) for item in inspected_predicted_parent_ids if str(item)}
        if inspected_predicted_parent_ids is not None
        else None
    )
    if requested_inspected_parents is None:
        matched_inspected_predicted_parents = set(predicted_parent_to_gt)
        matched_inspected_gt_parents = set(predicted_parent_to_gt.values())
        pred_nodes = all_pred_nodes
        gt_nodes = all_gt_nodes
        scope_mode = "full_frozen_fine_gt"
    else:
        matched_inspected_predicted_parents = requested_inspected_parents.intersection(
            predicted_parent_to_gt
        )
        matched_inspected_gt_parents = {
            predicted_parent_to_gt[parent_id]
            for parent_id in matched_inspected_predicted_parents
        }
        pred_nodes = {
            node_id: node
            for node_id, node in all_pred_nodes.items()
            if str(node.get("parent_id")) in matched_inspected_predicted_parents
        }
        gt_nodes = {
            node_id: node
            for node_id, node in all_gt_nodes.items()
            if str(node.get("parent_id")) in matched_inspected_gt_parents
        }
        scope_mode = "successful_active_inspections_with_coarse_gt_match"
    candidates: list[tuple[float, str, str]] = []
    parent_rejected = 0
    for gt_id, gt_node in gt_nodes.items():
        gt_center = _vector(gt_node.get("center"))
        if gt_center is None:
            continue
        for pred_id, pred_node in pred_nodes.items():
            if canonical(gt_node.get("class_name")) != canonical(pred_node.get("class_name")):
                continue
            mapped_parent = predicted_parent_to_gt.get(str(pred_node.get("parent_id")))
            if mapped_parent != str(gt_node.get("parent_id")):
                parent_rejected += 1
                continue
            pred_center = _vector(pred_node.get("center"))
            if pred_center is None:
                continue
            distance = math.dist(gt_center, pred_center)
            if distance <= float(max_center_distance_m):
                candidates.append((distance, gt_id, pred_id))
    candidates.sort()
    used_gt: set[str] = set()
    used_pred: set[str] = set()
    matches: list[dict[str, Any]] = []
    for distance, gt_id, pred_id in candidates:
        if gt_id in used_gt or pred_id in used_pred:
            continue
        used_gt.add(gt_id)
        used_pred.add(pred_id)
        matches.append(
            {
                "ground_truth_id": gt_id,
                "predicted_id": pred_id,
                "class_name": canonical(gt_nodes[gt_id].get("class_name")),
                "parent_ground_truth_id": gt_nodes[gt_id].get("parent_id"),
                "parent_predicted_id": pred_nodes[pred_id].get("parent_id"),
                "center_error_m": float(distance),
            }
        )
    errors = [item["center_error_m"] for item in matches]
    gt_counts: dict[str, int] = {}
    pred_counts: dict[str, int] = {}
    matched_counts: dict[str, int] = {}
    for node in gt_nodes.values():
        label = canonical(node.get("class_name"))
        gt_counts[label] = gt_counts.get(label, 0) + 1
    for node in pred_nodes.values():
        label = canonical(node.get("class_name"))
        pred_counts[label] = pred_counts.get(label, 0) + 1
    for item in matches:
        label = item["class_name"]
        matched_counts[label] = matched_counts.get(label, 0) + 1
    labels = sorted(set(gt_counts) | set(pred_counts))
    per_class = {
        label: _prf(matched_counts.get(label, 0), pred_counts.get(label, 0), gt_counts.get(label, 0))
        for label in labels
    }
    return {
        "node_detection": _prf(len(matches), len(pred_nodes), len(gt_nodes)),
        "center_error_m": {
            "mean": float(np.mean(errors)) if errors else None,
            "median": float(np.median(errors)) if errors else None,
            "max": max(errors) if errors else None,
            "count": len(errors),
        },
        "parent_relation": {
            "evaluated": len(matches),
            "parent_accuracy": 1.0 if matches else None,
            "relation_accuracy": (
                sum(
                    str(pred_nodes[item["predicted_id"]].get("parent_relation"))
                    == str(gt_nodes[item["ground_truth_id"]].get("parent_relation"))
                    for item in matches
                )
                / len(matches)
                if matches
                else None
            ),
        },
        "matches": matches,
        "unmatched_ground_truth": sorted(set(gt_nodes) - used_gt),
        "unmatched_predictions": sorted(set(pred_nodes) - used_pred),
        "per_class": per_class,
        "count_error_by_class": {
            label: pred_counts.get(label, 0) - gt_counts.get(label, 0) for label in labels
        },
        "settings": {
            "max_center_distance_m": float(max_center_distance_m),
            "matching": "class_and_coarse_parent_constrained_greedy_center_distance",
            "coarse_parent_matches": len(predicted_parent_to_gt),
            "parent_mismatch_candidates_rejected": parent_rejected,
            "evaluation_scope": scope_mode,
            "requested_inspected_predicted_parent_ids": (
                sorted(requested_inspected_parents)
                if requested_inspected_parents is not None
                else None
            ),
            "matched_inspected_predicted_parent_ids": sorted(
                matched_inspected_predicted_parents
            ),
            "matched_inspected_ground_truth_parent_ids": sorted(matched_inspected_gt_parents),
            "unmatched_inspected_predicted_parent_ids": (
                sorted(requested_inspected_parents - matched_inspected_predicted_parents)
                if requested_inspected_parents is not None
                else []
            ),
            "class_aliases": class_alias_map,
            "ground_truth_used_by_algorithm": False,
        },
    }
