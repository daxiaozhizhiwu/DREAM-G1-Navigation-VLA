"""Validated movable-object handoff for the navigation group.

The semantic scene graph is updated much more slowly than a local costmap, so
this module does not pretend to be a collision-avoidance controller.  It emits
persistent map-frame obstacle tracks with conservative footprints, velocity,
age and TTL.  Navigation remains responsible for sensor-rate obstacle fusion,
footprint inflation and emergency stopping.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Mapping, Sequence

import numpy as np


DEFAULT_MOVABLE_CLASSES = (
    "chair",
    "office chair",
    "cart",
    "trolley",
    "trash bin",
    "person",
)


def _canonical(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def _nodes(graph: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    values = graph.get("nodes")
    if isinstance(values, Mapping):
        return [
            (str(node_id), node)
            for node_id, node in values.items()
            if isinstance(node, Mapping)
        ]
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        result = []
        for index, node in enumerate(values):
            if not isinstance(node, Mapping):
                continue
            node_id = node.get("node_id") or node.get("object_id") or f"node_{index:04d}"
            result.append((str(node_id), node))
        return result
    raise ValueError("scene graph has no nodes mapping/list")


def _vector(value: Any, length: int) -> np.ndarray | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) < length:
        return None
    try:
        array = np.asarray([float(value[index]) for index in range(length)], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if np.all(np.isfinite(array)) else None


def _footprint(node: Mapping[str, Any], center: np.ndarray) -> tuple[list[list[float]], str]:
    low = _vector(node.get("bbox_min"), 3)
    high = _vector(node.get("bbox_max"), 3)
    if low is not None and high is not None:
        lo = np.minimum(low[:2], high[:2])
        hi = np.maximum(low[:2], high[:2])
        if np.all(hi - lo >= 0.05):
            return (
                [
                    [float(lo[0]), float(lo[1])],
                    [float(hi[0]), float(lo[1])],
                    [float(hi[0]), float(hi[1])],
                    [float(lo[0]), float(hi[1])],
                ],
                "scene_graph_bbox_xy",
            )
    # A conservative proxy is explicitly labelled and never presented as a
    # measured object extent.  0.35 m half-width covers ordinary office-chair
    # seats while the navigation costmap still applies its robot footprint.
    half = 0.35
    return (
        [
            [float(center[0] - half), float(center[1] - half)],
            [float(center[0] + half), float(center[1] - half)],
            [float(center[0] + half), float(center[1] + half)],
            [float(center[0] - half), float(center[1] + half)],
        ],
        "conservative_class_proxy_0.70m",
    )


def build_dynamic_obstacle_snapshot(
    graph: Mapping[str, Any],
    *,
    previous: Mapping[str, Any] | None = None,
    stamp_sec: float,
    frame_id: str = "map",
    map_frame_validated: bool,
    movable_classes: Sequence[str] = DEFAULT_MOVABLE_CLASSES,
    stale_after_sec: float = 1.0,
    expire_after_sec: float = 3.0,
    moved_distance_m: float = 0.15,
) -> dict[str, Any]:
    """Build one dynamic-obstacle revision without inventing map alignment."""

    stamp = float(stamp_sec)
    if not math.isfinite(stamp):
        raise ValueError("stamp_sec must be finite")
    if stale_after_sec <= 0.0 or expire_after_sec < stale_after_sec:
        raise ValueError("dynamic obstacle TTLs are inconsistent")
    allowed = {_canonical(value) for value in movable_classes if _canonical(value)}
    previous_tracks = {
        str(track.get("object_id")): track
        for track in (previous or {}).get("tracks", [])
        if isinstance(track, Mapping) and track.get("object_id")
    }
    tracks: list[dict[str, Any]] = []
    observed_ids: set[str] = set()
    invalid: list[str] = []
    for source_id, node in _nodes(graph):
        class_name = _canonical(node.get("class_name") or node.get("semantic_class"))
        if class_name not in allowed:
            continue
        object_id = str(
            node.get("persistent_id")
            or node.get("object_id")
            or node.get("node_id")
            or source_id
        )
        center = _vector(node.get("center"), 3)
        if center is None:
            invalid.append(f"{object_id}: missing finite 3-D center")
            continue
        previous_track = previous_tracks.get(object_id)
        previous_center = (
            _vector(previous_track.get("center_m"), 3)
            if isinstance(previous_track, Mapping)
            else None
        )
        previous_stamp = (
            float(previous_track.get("last_seen_sec", stamp))
            if isinstance(previous_track, Mapping)
            else stamp
        )
        dt = max(0.0, stamp - previous_stamp)
        displacement = (
            0.0
            if previous_center is None
            else float(np.linalg.norm(center[:2] - previous_center[:2]))
        )
        velocity = (
            np.zeros(2, dtype=np.float64)
            if previous_center is None or dt <= 1.0e-6
            else (center[:2] - previous_center[:2]) / dt
        )
        footprint, footprint_source = _footprint(node, center)
        tracks.append(
            {
                "object_id": object_id,
                "source_node_id": source_id,
                "class_name": class_name,
                "state": "active",
                "navigation_active": True,
                "center_m": center.tolist(),
                "velocity_xy_mps": velocity.astype(float).tolist(),
                "speed_mps": float(np.linalg.norm(velocity)),
                "displacement_since_previous_m": displacement,
                "moved": bool(displacement >= float(moved_distance_m)),
                "footprint_xy_m": footprint,
                "footprint_source": footprint_source,
                "confidence": node.get("confidence"),
                "last_seen_sec": stamp,
                "age_sec": 0.0,
                "stale_after_sec": float(stale_after_sec),
                "expire_after_sec": float(expire_after_sec),
            }
        )
        observed_ids.add(object_id)

    for object_id, old in previous_tracks.items():
        if object_id in observed_ids:
            continue
        last_seen = float(old.get("last_seen_sec", stamp))
        age = max(0.0, stamp - last_seen)
        if age > expire_after_sec:
            continue
        retained = dict(old)
        retained.update(
            {
                "state": "stale",
                "navigation_active": True,
                "velocity_xy_mps": [0.0, 0.0],
                "speed_mps": 0.0,
                "age_sec": age,
                "stale_after_sec": float(stale_after_sec),
                "expire_after_sec": float(expire_after_sec),
            }
        )
        tracks.append(retained)

    tracks.sort(key=lambda item: str(item["object_id"]))
    active_count = sum(track["state"] == "active" for track in tracks)
    stale_count = sum(track["state"] == "stale" for track in tracks)
    return {
        "schema_version": "dream/dynamic-obstacles/v1",
        "frame_id": str(frame_id),
        "stamp_sec": stamp,
        "updated_at": datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(),
        "map_frame_validated": bool(map_frame_validated),
        "ready_for_navigation": bool(map_frame_validated and not invalid),
        "tracks": tracks,
        "summary": {
            "active_count": active_count,
            "stale_retained_count": stale_count,
            "navigation_active_count": len(tracks),
            "moved_count": sum(bool(track.get("moved")) for track in tracks),
            "invalid_count": len(invalid),
        },
        "invalid_tracks": invalid,
        "navigation_contract": (
            "semantic-rate advisory tracks; navigation must fuse live local sensors, "
            "inflate the robot footprint, enforce TTL and retain emergency stop"
        ),
    }


__all__ = [
    "DEFAULT_MOVABLE_CLASSES",
    "build_dynamic_obstacle_snapshot",
]
