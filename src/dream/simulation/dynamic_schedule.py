from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


VALID_EVENTS = {"appear", "disappear", "move", "reparent"}
STORAGE_POSITION = [0.0, 0.0, -100.0]
IDENTITY_QUATERNION = [0.0, 0.0, 0.0, 1.0]
_QUARTER_TURN = float(np.sqrt(0.5))
RESTING_ORIENTATION_CANDIDATES = (
    ("identity", [0.0, 0.0, 0.0, 1.0]),
    ("x+90", [_QUARTER_TURN, 0.0, 0.0, _QUARTER_TURN]),
    ("x-90", [-_QUARTER_TURN, 0.0, 0.0, _QUARTER_TURN]),
    ("y+90", [0.0, _QUARTER_TURN, 0.0, _QUARTER_TURN]),
    ("y-90", [0.0, -_QUARTER_TURN, 0.0, _QUARTER_TURN]),
    ("z+90", [0.0, 0.0, _QUARTER_TURN, _QUARTER_TURN]),
)

UPRIGHT_SURFACE_CLASSES = {
    "bottle",
    "bottle of water",
    "coffee cup",
    "cup",
    "mug",
    "teacup",
    "water bottle",
}
FLAT_SURFACE_CLASSES = {
    "book",
    "magazine",
    "notebook",
    "pen",
    "pencil",
}


def _surface_placement(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    parent_id = str(value.get("parent_id") or "").strip()
    surface_uv = value.get("surface_uv")
    if not parent_id or not isinstance(surface_uv, (list, tuple)) or len(surface_uv) != 2:
        return None
    u, v = (float(surface_uv[0]), float(surface_uv[1]))
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        raise ValueError("surface placement coordinates must be normalized to [0, 1]")
    support_height_offset_m = float(value.get("support_height_offset_m", 0.0))
    if not np.isfinite(support_height_offset_m):
        raise ValueError("surface placement support_height_offset_m must be finite")
    return {
        "parent_id": parent_id,
        "surface_uv": [u, v],
        "edge_margin_m": max(0.0, float(value.get("edge_margin_m", 0.08))),
        "clearance_m": max(0.0, float(value.get("clearance_m", 0.01))),
        # Some articulated supports (for example beds with tall headboards)
        # have an AABB top that is not their usable horizontal support plane.
        # A frozen, scene-level offset keeps benchmark props on the actual
        # support without exposing their identities to the online algorithm.
        "support_height_offset_m": support_height_offset_m,
    }


def parent_class_name(parent_id: Any) -> str | None:
    value = str(parent_id or "").strip().lower()
    if not value:
        return None
    return value.split("_", 1)[0].replace(" ", "_")


def canonical_dynamic_class(value: Any) -> str:
    return " ".join(str(value or "").lower().replace("_", " ").split())


def resting_orientation_mode(class_name: Any) -> str:
    """Return the stable support-surface pose family for a fine object."""

    canonical = canonical_dynamic_class(class_name)
    if canonical in UPRIGHT_SURFACE_CLASSES:
        return "upright"
    if canonical in FLAT_SURFACE_CLASSES:
        return "flat"
    return "configured"


def select_resting_orientation(
    *,
    class_name: Any,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select an upright or flat orientation from measured simulator AABBs.

    The meshes in BEHAVIOR-1K do not share a universal semantic up axis.  The
    selection therefore consumes AABBs measured after applying each candidate
    quaternion instead of assuming that an identity quaternion is physically
    meaningful.
    """

    if not candidates:
        raise ValueError("at least one resting-orientation candidate is required")
    mode = resting_orientation_mode(class_name)
    normalized: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        extent = np.asarray(candidate.get("bbox_extent"), dtype=np.float64).reshape(3)
        if np.any(~np.isfinite(extent)) or np.any(extent <= 0.0):
            raise ValueError("resting-orientation candidates require positive finite extents")
        record = dict(candidate)
        record["_index"] = index
        record["_extent"] = extent
        normalized.append(record)

    if mode == "upright":
        # Prefer the pose whose semantic body is most vertically elongated.
        # Candidate order is the final deterministic tie-break.
        selected = max(
            normalized,
            key=lambda item: (
                float(item["_extent"][2] / max(item["_extent"][0], item["_extent"][1])),
                float(item["_extent"][2]),
                -int(item["_index"]),
            ),
        )
    elif mode == "flat":
        # Books and writing tools should expose their thinnest axis vertically.
        selected = min(
            normalized,
            key=lambda item: (
                float(item["_extent"][2] / max(item["_extent"][0], item["_extent"][1])),
                float(item["_extent"][2]),
                int(item["_index"]),
            ),
        )
    else:
        selected = normalized[0]

    result = {key: value for key, value in selected.items() if not key.startswith("_")}
    result["orientation_mode"] = mode
    return result


def build_surface_placement_manifest(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the auditable manifest used to gate formal fine-object runs."""

    placements = [dict(record) for record in records]
    invalid = [
        str(record.get("object_id") or "<unknown>")
        for record in placements
        if record.get("placement_valid") is not True
    ]
    return {
        "schema_version": "pbd-ag/surface-placement/v2",
        "ground_truth_used_by_algorithm": False,
        "all_placements_valid": not invalid,
        "invalid_placements": invalid,
        "placements": placements,
    }


def require_valid_surface_placement_manifest(
    manifest: dict[str, Any],
) -> None:
    """Fail closed when any scheduled object's resolved placement is invalid."""

    if manifest.get("all_placements_valid") is True:
        return
    invalid = [
        str(object_id)
        for object_id in (manifest.get("invalid_placements") or [])
    ]
    detail = ", ".join(invalid) if invalid else "unknown objects"
    raise RuntimeError(
        "surface placement validation failed; refusing to start the formal "
        f"simulation run (invalid placements: {detail})"
    )


def resolve_surface_position(
    *,
    parent_bbox_min: Any,
    parent_bbox_max: Any,
    child_bbox_min: Any,
    child_bbox_max: Any,
    child_root_position: Any,
    placement: dict[str, Any],
) -> list[float]:
    """Place a child's AABB bottom on a normalized point of a parent top surface."""
    parent_min = np.asarray(parent_bbox_min, dtype=np.float64).reshape(3)
    parent_max = np.asarray(parent_bbox_max, dtype=np.float64).reshape(3)
    child_min = np.asarray(child_bbox_min, dtype=np.float64).reshape(3)
    child_max = np.asarray(child_bbox_max, dtype=np.float64).reshape(3)
    child_root = np.asarray(child_root_position, dtype=np.float64).reshape(3)
    if np.any(parent_max <= parent_min) or np.any(child_max <= child_min):
        raise ValueError("surface placement requires non-degenerate parent and child bounds")

    margin = float(placement.get("edge_margin_m", 0.08))
    child_half_extent = 0.5 * (child_max[:2] - child_min[:2])
    # The target is the child's AABB centre, so reserve both the requested
    # margin and the child's own footprint.  The previous centre-only clamp
    # could leave half of a notebook outside a small round table.
    usable_min = parent_min[:2] + margin + child_half_extent
    usable_max = parent_max[:2] - margin - child_half_extent
    if np.any(usable_max < usable_min):
        usable_min = parent_min[:2]
        usable_max = parent_max[:2]
    uv = np.asarray(placement["surface_uv"], dtype=np.float64)
    target_xy = usable_min + uv * (usable_max - usable_min)

    child_bbox_center = 0.5 * (child_min + child_max)
    root_to_bbox_center = child_root - child_bbox_center
    root_to_bottom = float(child_root[2] - child_min[2])
    root_xy = target_xy + root_to_bbox_center[:2]
    support_surface_z = float(parent_max[2]) + float(
        placement.get("support_height_offset_m", 0.0)
    )
    if support_surface_z <= float(parent_min[2]):
        raise ValueError("surface placement support plane must lie above the parent AABB bottom")
    root_z = support_surface_z + float(placement.get("clearance_m", 0.01)) + root_to_bottom
    return [float(root_xy[0]), float(root_xy[1]), root_z]


def load_dynamic_schedule(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dynamic schedule must be a JSON object")
    objects = payload.get("objects") or {}
    events = payload.get("events") or []
    if not isinstance(objects, dict) or not objects:
        raise ValueError("dynamic schedule requires a non-empty objects dictionary")
    if not isinstance(events, list):
        raise ValueError("dynamic schedule events must be a list")
    for object_id, item in objects.items():
        if not isinstance(item, dict) or not item.get("category") or not item.get("model"):
            raise ValueError(f"dynamic object {object_id} requires category and model")
        initial = item.get("initial") or {}
        placement = _surface_placement(initial.get("surface_placement"))
        if bool(initial.get("present", True)) and len(initial.get("position") or []) != 3 and placement is None:
            raise ValueError(
                f"present dynamic object {object_id} requires an initial position "
                "or surface_placement"
            )
        if placement is not None and initial.get("parent_id") not in {None, placement["parent_id"]}:
            raise ValueError(
                f"dynamic object {object_id} has inconsistent parent_id and surface_placement"
            )
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"dynamic event {index} must be an object")
        event_type = str(event.get("type") or "")
        object_id = str(event.get("object_id") or "")
        if event_type not in VALID_EVENTS or object_id not in objects or int(event.get("frame", -1)) < 0:
            raise ValueError(f"invalid dynamic event {index}: {event}")
        if event_type in {"appear", "move", "reparent"} and len(event.get("position") or []) != 3:
            raise ValueError(f"dynamic event {index} requires a position")
    result = deepcopy(payload)
    result["source_path"] = str(source)
    result["events"] = sorted(events, key=lambda item: (int(item["frame"]), str(item["object_id"])))
    return result


def initial_states(schedule: dict[str, Any]) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for object_id, item in schedule["objects"].items():
        initial = item.get("initial") or {}
        present = bool(initial.get("present", True))
        placement = _surface_placement(initial.get("surface_placement"))
        parent_id = initial.get("parent_id") or (placement or {}).get("parent_id")
        states[str(object_id)] = {
            "class_name": str(item["category"]),
            # DatasetObject.category selects the simulator asset. Some assets
            # do not expose their contents visually (for example an opaque
            # bottle_of_water mesh). Keep an optional observable evaluation
            # label separate instead of teaching the recognizer an
            # asset-specific answer.
            "evaluation_class_name": str(
                item.get("evaluation_class_name") or item["category"]
            ),
            "simulator_name": str(item.get("name") or f"dynamic_{object_id}"),
            "model": str(item["model"]),
            "present": present,
            "center": list(initial.get("position") or STORAGE_POSITION),
            "orientation_xyzw": list(initial.get("orientation_xyzw") or IDENTITY_QUATERNION),
            "parent_id": parent_id,
            "parent_class_name": initial.get("parent_class_name")
            or parent_class_name(parent_id),
            "parent_relation": initial.get("parent_relation") or "on",
            "surface_placement": placement,
            "position_source": "configured_world_position" if initial.get("position") else "pending_surface_placement",
        }
    return states


def apply_state_event(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    updated = deepcopy(state)
    event_type = str(event["type"])
    if event_type == "disappear":
        updated["present"] = False
    else:
        updated["present"] = True
        updated["center"] = [float(value) for value in event["position"]]
        updated["surface_placement"] = None
        updated["position_source"] = "scheduled_world_position"
        if event.get("orientation_xyzw") is not None:
            updated["orientation_xyzw"] = [float(value) for value in event["orientation_xyzw"]]
    if event_type == "reparent" or event.get("parent_id") is not None:
        updated["parent_id"] = event.get("parent_id")
        updated["parent_class_name"] = event.get("parent_class_name") or parent_class_name(
            event.get("parent_id")
        )
        updated["parent_relation"] = event.get("parent_relation") or "on"
    updated["last_event"] = event_type
    updated["last_event_frame"] = int(event["frame"])
    return updated


def object_configs(schedule: dict[str, Any]) -> list[dict[str, Any]]:
    configs = []
    schedule_fixed_base = bool(schedule.get("fixed_base", False))
    for object_id, item in schedule["objects"].items():
        initial = item.get("initial") or {}
        present = bool(initial.get("present", True))
        has_world_position = len(initial.get("position") or []) == 3
        fixed_base = bool(item.get("fixed_base", schedule_fixed_base))
        configs.append(
            {
                "type": "DatasetObject",
                "name": str(item.get("name") or f"dynamic_{object_id}"),
                "category": str(item["category"]),
                "model": str(item["model"]),
                # OmniGibson's compute_kinematic_only() deliberately returns
                # False whenever fixed_base=False, even if kinematic_only=True
                # is requested.  Static benchmark props therefore need an
                # explicit fixed base; otherwise they slowly fall off their
                # support while the robot explores.
                "fixed_base": fixed_base,
                "kinematic_only": True if fixed_base else None,
                "include_default_states": False,
                "position": (
                    list(initial["position"])
                    if present and has_world_position
                    else STORAGE_POSITION
                ),
                "orientation": list(initial.get("orientation_xyzw") or IDENTITY_QUATERNION),
                "visible": present,
            }
        )
    return configs
