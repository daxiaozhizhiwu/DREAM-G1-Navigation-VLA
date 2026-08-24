#!/usr/bin/env python3
"""Recommend a manual inspection viewpoint for support/container objects."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_SUPPORT_CLASSES = (
    "table,desk,counter,cabinet,shelf,fridge,refrigerator,television,"
    "box,basket,bed,sofa,chair"
)


def split_names(raw: str) -> set[str]:
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def load_objects(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        objects = payload.get("objects", [])
        if isinstance(objects, list):
            return [item for item in objects if isinstance(item, dict)]
    raise ValueError(f"Unsupported scene object JSON: {path}")


def parse_xyt(raw: str) -> list[float] | None:
    if not raw.strip():
        return None
    parts = [float(item.strip()) for item in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("--robot-xyt must be x,y,yaw_deg")
    parts[2] = math.radians(parts[2])
    return parts


def load_robot_xyt(nav_map_json: Path | None, robot_xyt: str) -> list[float] | None:
    parsed = parse_xyt(robot_xyt)
    if parsed is not None:
        return parsed
    if nav_map_json and nav_map_json.exists():
        payload = json.loads(nav_map_json.read_text(encoding="utf-8"))
        value = payload.get("robot_xyt")
        if isinstance(value, list) and len(value) >= 3:
            return [float(value[0]), float(value[1]), float(value[2])]
    return None


def object_center_xy(obj: dict[str, Any]) -> tuple[float, float] | None:
    center = obj.get("center")
    if isinstance(center, list) and len(center) >= 2:
        return float(center[0]), float(center[1])
    bbox_min = obj.get("bbox_min")
    bbox_max = obj.get("bbox_max")
    if isinstance(bbox_min, list) and isinstance(bbox_max, list) and len(bbox_min) >= 2 and len(bbox_max) >= 2:
        return (float(bbox_min[0]) + float(bbox_max[0])) * 0.5, (float(bbox_min[1]) + float(bbox_max[1])) * 0.5
    latest = obj.get("latest_object")
    if isinstance(latest, dict):
        return object_center_xy(latest)
    return None


def object_label(obj: dict[str, Any]) -> str:
    return str(obj.get("persistent_id") or obj.get("object_id") or obj.get("id") or "object")


def choose_viewpoint(
    obj_xy: tuple[float, float],
    robot_xyt: list[float] | None,
    standoff_m: float,
) -> list[float]:
    ox, oy = obj_xy
    if robot_xyt is None:
        direction = (1.0, 0.0)
    else:
        dx = float(robot_xyt[0]) - ox
        dy = float(robot_xyt[1]) - oy
        norm = math.hypot(dx, dy)
        direction = (dx / norm, dy / norm) if norm > 1e-6 else (1.0, 0.0)
    gx = ox + direction[0] * standoff_m
    gy = oy + direction[1] * standoff_m
    yaw = math.atan2(oy - gy, ox - gx)
    return [float(gx), float(gy), float(yaw)]


def arrival_status(robot_xyt: list[float] | None, goal_xyt: list[float], distance_threshold: float, yaw_threshold_deg: float) -> dict[str, Any]:
    if robot_xyt is None:
        return {"known": False, "arrived": False, "reason": "robot_pose_unknown"}
    dx = goal_xyt[0] - robot_xyt[0]
    dy = goal_xyt[1] - robot_xyt[1]
    distance = math.hypot(dx, dy)
    yaw_err = math.atan2(math.sin(goal_xyt[2] - robot_xyt[2]), math.cos(goal_xyt[2] - robot_xyt[2]))
    yaw_err_deg = abs(math.degrees(yaw_err))
    return {
        "known": True,
        "arrived": bool(distance <= distance_threshold and yaw_err_deg <= yaw_threshold_deg),
        "distance_m": float(distance),
        "yaw_error_deg": float(yaw_err_deg),
        "distance_threshold_m": float(distance_threshold),
        "yaw_threshold_deg": float(yaw_threshold_deg),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-objects-json", required=True)
    parser.add_argument("--nav-map-json", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--support-classes", default=DEFAULT_SUPPORT_CLASSES)
    parser.add_argument("--visited-ids", default="", help="Comma-separated object ids that have already been inspected.")
    parser.add_argument("--robot-xyt", default="", help="Manual robot pose in map frame: x,y,yaw_deg. Overrides nav-map JSON pose.")
    parser.add_argument("--standoff-m", type=float, default=0.85)
    parser.add_argument("--arrival-distance-m", type=float, default=0.35)
    parser.add_argument("--arrival-yaw-deg", type=float, default=25.0)
    args = parser.parse_args()

    objects = load_objects(Path(args.scene_objects_json).expanduser())
    support_classes = split_names(args.support_classes)
    visited_ids = split_names(args.visited_ids)
    robot_xyt = load_robot_xyt(Path(args.nav_map_json).expanduser() if args.nav_map_json else None, args.robot_xyt)

    candidates: list[dict[str, Any]] = []
    for obj in objects:
        class_name = str(obj.get("class_name", "")).strip().lower()
        obj_id = object_label(obj)
        if class_name not in support_classes or obj_id.lower() in visited_ids:
            continue
        center_xy = object_center_xy(obj)
        if center_xy is None:
            continue
        goal_xyt = choose_viewpoint(center_xy, robot_xyt, float(args.standoff_m))
        distance_to_robot = None
        if robot_xyt is not None:
            distance_to_robot = math.hypot(center_xy[0] - robot_xyt[0], center_xy[1] - robot_xyt[1])
        candidates.append(
            {
                "object_id": obj_id,
                "class_name": class_name,
                "state": obj.get("state", "unknown"),
                "center_xy": [float(center_xy[0]), float(center_xy[1])],
                "goal_xyt": goal_xyt,
                "goal_yaw_deg": float(math.degrees(goal_xyt[2])),
                "distance_to_robot_m": None if distance_to_robot is None else float(distance_to_robot),
                "arrival": arrival_status(robot_xyt, goal_xyt, float(args.arrival_distance_m), float(args.arrival_yaw_deg)),
                "num_points": obj.get("num_points"),
                "confidence": obj.get("confidence"),
            }
        )

    candidates.sort(key=lambda item: (item["distance_to_robot_m"] is None, item["distance_to_robot_m"] or 0.0))
    result = {
        "ok": bool(candidates),
        "mode": "manual_move_recommendation",
        "robot_xyt": robot_xyt,
        "scene_objects_json": str(Path(args.scene_objects_json).expanduser()),
        "nav_map_json": args.nav_map_json,
        "support_classes": sorted(support_classes),
        "visited_ids": sorted(visited_ids),
        "selected": candidates[0] if candidates else None,
        "candidates": candidates,
        "usage": "Manually drive G1 to selected.goal_xyt. Re-run this tool or check live odom until selected.arrival.arrived becomes true, then capture a local RGB-D snapshot.",
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["selected"], indent=2, ensure_ascii=False) if result["selected"] else "no support/container target found")
    print(f"[inspection] wrote {output}")


if __name__ == "__main__":
    main()
