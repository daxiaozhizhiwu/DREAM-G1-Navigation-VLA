from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pickle
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from dream.scene_graph.graph_store import save_scene_graph, save_scene_objects, write_json
from dream.scene_graph.schema import DreamSceneGraph, DreamSceneGraphNode, DreamSceneObject
from dream.scene_graph.visualization import write_visualizations


ALLOWED_COARSE_CLASSES = (
    "table",
    "chair",
    "fridge",
    "cabinet",
    "fan",
    "television",
)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "table": (255, 153, 51),
    "chair": (51, 170, 255),
    "fridge": (102, 204, 153),
    "cabinet": (180, 120, 255),
    "fan": (255, 105, 180),
    "television": (255, 220, 70),
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def resolve_review_artifacts(run_dir: str | Path) -> dict[str, Path]:
    run = Path(run_dir).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run}")
    semantic_roots = sorted(
        path for path in (run / "semantic").glob("*") if path.is_dir()
    )
    if len(semantic_roots) != 1:
        raise ValueError(
            f"Expected exactly one semantic session under {run / 'semantic'}, "
            f"found {len(semantic_roots)}"
        )
    semantic = semantic_roots[0]
    required = {
        "run_dir": run,
        "semantic_dir": semantic,
        "semantic_map": semantic / "semantic_map.pkl",
        "scene_objects": semantic / "scene_graph" / "scene_objects.json",
        "scene_graph": semantic / "scene_graph" / "scene_graph.json",
        "nav_map_pgm": semantic / "nav_map_latest.pgm",
        "nav_map_yaml": semantic / "nav_map_latest.yaml",
        "nav_map_json": semantic / "nav_map_latest.json",
        "run_summary": semantic / "run_summary.json",
        "complete_summary": run / "complete_stack_summary.json",
        "mesh_report": run / "twin" / "nvblox" / "mesh_stream" / "report.json",
        "pose_report": run / "twin" / "active_object" / "pose_tf" / "report.json",
        "omnigibson_report": (
            run
            / "twin"
            / "active_object"
            / "twin"
            / "live"
            / "omnigibson"
            / "report.json"
        ),
        "workspace": run / "manual_review",
    }
    for name in ("semantic_map", "scene_objects", "scene_graph"):
        if not required[name].is_file():
            raise FileNotFoundError(f"Required review artifact is missing: {required[name]}")
    return required


def _oriented_geometry(obj: dict[str, Any]) -> tuple[list[float], list[float], float]:
    bbox_min = np.asarray(obj["bbox_min"], dtype=np.float64)
    bbox_max = np.asarray(obj["bbox_max"], dtype=np.float64)
    center = (bbox_min + bbox_max) * 0.5
    size = np.maximum(bbox_max - bbox_min, 1e-3)
    yaw = 0.0
    oriented = (
        (obj.get("geometry_stats") or {}).get("oriented_bbox_xy") or {}
    )
    if oriented:
        center_xy = oriented.get("center_xy")
        if isinstance(center_xy, list) and len(center_xy) >= 2:
            center[:2] = np.asarray(center_xy[:2], dtype=np.float64)
        size[0] = max(float(oriented.get("major_extent_m") or size[0]), 1e-3)
        size[1] = max(float(oriented.get("minor_extent_m") or size[1]), 1e-3)
        size[2] = max(float(oriented.get("height_m") or size[2]), 1e-3)
        yaw = math.degrees(float(oriented.get("yaw_rad") or 0.0))
    return center.tolist(), size.tolist(), float(yaw)


def _initial_state(artifacts: dict[str, Path]) -> dict[str, Any]:
    scene_objects = _json(artifacts["scene_objects"])
    graph = _json(artifacts["scene_graph"])
    nodes = graph.get("nodes") or {}
    raw_objects = scene_objects.get("objects", scene_objects)
    objects: list[dict[str, Any]] = []
    for raw in raw_objects:
        object_id = str(raw["object_id"])
        node = nodes.get(object_id) or {}
        center, size, yaw_deg = _oriented_geometry(raw)
        objects.append(
            {
                "object_id": object_id,
                "class_name": str(raw["class_name"]).strip().lower(),
                "center": center,
                "size": size,
                "yaw_deg": yaw_deg,
                "parent_id": str(node.get("parent_id") or "floor_0"),
                "relation": str(node.get("parent_relation") or "on"),
                "review_status": "pending",
                "human_reviewed": False,
                "notes": "",
                "provenance": {
                    "source": "automatic_scene_graph",
                    "original_object_id": object_id,
                    "original_class_name": raw.get("class_name"),
                    "original_bbox_min": raw.get("bbox_min"),
                    "original_bbox_max": raw.get("bbox_max"),
                    "confidence": raw.get("confidence"),
                    "semantic_score_mean": raw.get("semantic_score_mean"),
                    "num_points": raw.get("num_points"),
                    "source_obs_ids": raw.get("source_obs_ids") or [],
                    "geometry_stats": raw.get("geometry_stats") or {},
                },
                "updated_at": _now(),
            }
        )
    floor_node = nodes.get("floor_0") or {}
    floor_height = float(
        ((floor_node.get("evidence") or {}).get("floor_height"))
        if (floor_node.get("evidence") or {}).get("floor_height") is not None
        else (floor_node.get("center") or [0.0, 0.0, 0.0])[2]
    )
    return {
        "schema_version": "dream/manual-coarse-scene-review/v1",
        "created_at": _now(),
        "updated_at": _now(),
        "revision": 0,
        "allowed_classes": list(ALLOWED_COARSE_CLASSES),
        "floor_height_m": floor_height,
        "source": {
            "run_dir": str(artifacts["run_dir"]),
            "semantic_map": _file_identity(artifacts["semantic_map"]),
            "scene_objects": _file_identity(artifacts["scene_objects"]),
            "scene_graph": _file_identity(artifacts["scene_graph"]),
        },
        "objects": objects,
    }


def prepare_review_workspace(run_dir: str | Path, *, reset: bool = False) -> dict[str, Any]:
    artifacts = resolve_review_artifacts(run_dir)
    workspace = artifacts["workspace"]
    workspace.mkdir(parents=True, exist_ok=True)
    state_path = workspace / "review_state.json"
    if state_path.exists() and not reset:
        state = _json(state_path)
    else:
        state = _initial_state(artifacts)
        _atomic_json(state_path, state)
        append_audit_event(
            workspace,
            {
                "action": "initialize",
                "object_count": len(state["objects"]),
                "source_scene_graph": str(artifacts["scene_graph"]),
            },
        )
    return {"artifacts": artifacts, "state": state, "state_path": state_path}


def append_audit_event(workspace: Path, event: dict[str, Any]) -> None:
    payload = {
        "schema_version": "dream/manual-coarse-scene-review-audit/v1",
        "time": _now(),
        **event,
    }
    with (workspace / "audit_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def state_object(state: dict[str, Any], object_id: str) -> dict[str, Any]:
    for obj in state.get("objects") or []:
        if obj.get("object_id") == object_id:
            return obj
    raise KeyError(f"Unknown object_id: {object_id}")


def validate_review_state(state: dict[str, Any], *, require_reviewed: bool = False) -> list[str]:
    errors: list[str] = []
    allowed = set(state.get("allowed_classes") or ALLOWED_COARSE_CLASSES)
    objects = state.get("objects") or []
    ids = [str(obj.get("object_id") or "") for obj in objects]
    if len(ids) != len(set(ids)):
        errors.append("duplicate object_id")
    active_ids = {
        str(obj.get("object_id"))
        for obj in objects
        if obj.get("review_status") != "deleted"
    }
    for obj in objects:
        object_id = str(obj.get("object_id") or "")
        if not object_id:
            errors.append("empty object_id")
            continue
        if obj.get("review_status") == "deleted":
            continue
        if obj.get("class_name") not in allowed:
            errors.append(f"{object_id}: class is not allowed: {obj.get('class_name')}")
        try:
            center = np.asarray(obj.get("center"), dtype=float).reshape(3)
            size = np.asarray(obj.get("size"), dtype=float).reshape(3)
            yaw = float(obj.get("yaw_deg", 0.0))
            if not np.isfinite(center).all() or not np.isfinite(size).all() or not math.isfinite(yaw):
                errors.append(f"{object_id}: non-finite box value")
            if np.any(size <= 0.02):
                errors.append(f"{object_id}: every box dimension must exceed 0.02 m")
        except Exception:
            errors.append(f"{object_id}: center/size/yaw is invalid")
        parent = str(obj.get("parent_id") or "floor_0")
        if parent != "floor_0" and parent not in active_ids:
            errors.append(f"{object_id}: parent is missing or deleted: {parent}")
        if parent == object_id:
            errors.append(f"{object_id}: object cannot parent itself")
        if str(obj.get("relation") or "") not in {"on", "inside", "belong"}:
            errors.append(f"{object_id}: invalid relation: {obj.get('relation')}")
        if require_reviewed and obj.get("review_status") != "accepted":
            errors.append(f"{object_id}: review_status is not accepted")

    parents = {
        str(obj["object_id"]): str(obj.get("parent_id") or "floor_0")
        for obj in objects
        if obj.get("review_status") != "deleted"
    }
    for child in parents:
        seen: set[str] = set()
        current = child
        while current != "floor_0":
            if current in seen:
                errors.append(f"{child}: parent cycle detected")
                break
            seen.add(current)
            current = parents.get(current, "floor_0")
    return sorted(set(errors))


def save_review_state(
    artifacts: dict[str, Path],
    state: dict[str, Any],
    *,
    action: str,
    detail: dict[str, Any],
) -> dict[str, Any]:
    errors = validate_review_state(state)
    if errors:
        raise ValueError("; ".join(errors))
    state["updated_at"] = _now()
    _atomic_json(artifacts["workspace"] / "review_state.json", state)
    append_audit_event(artifacts["workspace"], {"action": action, **detail})
    return state


def update_object(
    artifacts: dict[str, Path],
    state: dict[str, Any],
    object_id: str,
    *,
    class_name: str,
    center: list[float],
    size: list[float],
    yaw_deg: float,
    parent_id: str,
    relation: str,
    review_status: str,
    notes: str = "",
) -> dict[str, Any]:
    updated = copy.deepcopy(state)
    obj = state_object(updated, object_id)
    before = copy.deepcopy(obj)
    obj.update(
        {
            "class_name": str(class_name).strip().lower(),
            "center": [float(v) for v in center],
            "size": [float(v) for v in size],
            "yaw_deg": float(yaw_deg),
            "parent_id": str(parent_id or "floor_0"),
            "relation": str(relation or "on"),
            "review_status": str(review_status or "accepted"),
            "human_reviewed": True,
            "notes": str(notes or ""),
            "updated_at": _now(),
        }
    )
    return save_review_state(
        artifacts,
        updated,
        action="update_object",
        detail={"object_id": object_id, "before": before, "after": obj},
    )


def add_object(
    artifacts: dict[str, Path],
    state: dict[str, Any],
    *,
    class_name: str,
    center: list[float],
    size: list[float],
    yaw_deg: float = 0.0,
    notes: str = "",
) -> tuple[dict[str, Any], str]:
    updated = copy.deepcopy(state)
    prefix = f"manual_{str(class_name).strip().lower()}_"
    used = {str(obj.get("object_id")) for obj in updated.get("objects") or []}
    index = 1
    while f"{prefix}{index:03d}" in used:
        index += 1
    object_id = f"{prefix}{index:03d}"
    obj = {
        "object_id": object_id,
        "class_name": str(class_name).strip().lower(),
        "center": [float(v) for v in center],
        "size": [float(v) for v in size],
        "yaw_deg": float(yaw_deg),
        "parent_id": "floor_0",
        "relation": "on",
        "review_status": "accepted",
        "human_reviewed": True,
        "notes": str(notes or ""),
        "provenance": {"source": "human_added"},
        "updated_at": _now(),
    }
    updated.setdefault("objects", []).append(obj)
    state = save_review_state(
        artifacts,
        updated,
        action="add_object",
        detail={"object_id": object_id, "after": obj},
    )
    return state, object_id


def set_object_review_status(
    artifacts: dict[str, Path],
    state: dict[str, Any],
    object_id: str,
    status: str,
) -> dict[str, Any]:
    if status not in {"pending", "accepted", "deleted"}:
        raise ValueError(f"Unsupported review status: {status}")
    updated = copy.deepcopy(state)
    obj = state_object(updated, object_id)
    before = obj.get("review_status")
    obj["review_status"] = status
    obj["human_reviewed"] = status != "pending"
    obj["updated_at"] = _now()
    return save_review_state(
        artifacts,
        updated,
        action="set_review_status",
        detail={"object_id": object_id, "before": before, "after": status},
    )


def oriented_box_corners(obj: dict[str, Any]) -> np.ndarray:
    center = np.asarray(obj["center"], dtype=np.float64)
    size = np.asarray(obj["size"], dtype=np.float64)
    yaw = math.radians(float(obj.get("yaw_deg") or 0.0))
    local_xy = np.asarray(
        [
            [-size[0] / 2, -size[1] / 2],
            [size[0] / 2, -size[1] / 2],
            [size[0] / 2, size[1] / 2],
            [-size[0] / 2, size[1] / 2],
        ]
    )
    rotation = np.asarray(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    )
    xy = local_xy @ rotation.T + center[:2]
    z0, z1 = center[2] - size[2] / 2, center[2] + size[2] / 2
    return np.vstack(
        [
            np.column_stack([xy, np.full(4, z0)]),
            np.column_stack([xy, np.full(4, z1)]),
        ]
    )


def _box_assignment(points: np.ndarray, objects: list[dict[str, Any]]) -> np.ndarray:
    assignment = np.full(points.shape[0], -1, dtype=np.int32)
    best = np.full(points.shape[0], np.inf, dtype=np.float32)
    for index, obj in enumerate(objects):
        center = np.asarray(obj["center"], dtype=np.float32)
        size = np.maximum(np.asarray(obj["size"], dtype=np.float32), 1e-3)
        yaw = math.radians(float(obj.get("yaw_deg") or 0.0))
        delta = points - center
        local_x = math.cos(yaw) * delta[:, 0] + math.sin(yaw) * delta[:, 1]
        local_y = -math.sin(yaw) * delta[:, 0] + math.cos(yaw) * delta[:, 1]
        normalized = np.column_stack(
            [local_x / size[0], local_y / size[1], delta[:, 2] / size[2]]
        )
        inside = np.all(np.abs(normalized) <= 0.5, axis=1)
        distance = np.sum(normalized * normalized, axis=1)
        take = inside & (distance < best)
        assignment[take] = index
        best[take] = distance[take]
    return assignment


def _objects_from_review(
    review_objects: list[dict[str, Any]],
    points: np.ndarray,
    colors: np.ndarray,
    features: np.ndarray | None,
    assignment: np.ndarray,
) -> list[DreamSceneObject]:
    output: list[DreamSceneObject] = []
    for index, item in enumerate(review_objects):
        point_indices = np.flatnonzero(assignment == index)
        object_points = points[point_indices]
        object_colors = colors[point_indices]
        corners = oriented_box_corners(item)
        bbox_min = corners.min(axis=0)
        bbox_max = corners.max(axis=0)
        provenance = item.get("provenance") or {}
        feature_mean = None
        if features is not None and point_indices.size:
            feature_mean = features[point_indices].mean(axis=0)
        geometry_stats = copy.deepcopy(provenance.get("geometry_stats") or {})
        geometry_stats["manual_review"] = {
            "schema_version": "dream/manual-oriented-bbox/v1",
            "center": [float(v) for v in item["center"]],
            "size": [float(v) for v in item["size"]],
            "yaw_deg": float(item.get("yaw_deg") or 0.0),
            "review_status": item["review_status"],
            "notes": item.get("notes") or "",
        }
        confidence = 1.0 if item.get("human_reviewed") else float(
            provenance.get("confidence") or 0.0
        )
        output.append(
            DreamSceneObject(
                object_id=str(item["object_id"]),
                class_name=str(item["class_name"]),
                points=object_points,
                colors=object_colors,
                point_indices=point_indices,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                center=np.asarray(item["center"], dtype=np.float32),
                semantic_score_max=float(provenance.get("confidence") or 0.0),
                semantic_score_mean=float(provenance.get("semantic_score_mean") or 0.0),
                confidence=confidence,
                feature_mean=feature_mean,
                source_obs_ids=[int(v) for v in provenance.get("source_obs_ids") or []],
                geometry_stats=geometry_stats,
                state="active",
                version=2,
                updated_at=time.time(),
            )
        )
    return output


def _build_review_graph(
    state: dict[str, Any], objects: list[DreamSceneObject]
) -> DreamSceneGraph:
    graph = DreamSceneGraph(
        graph_id=f"dream_manual_review::{Path(state['source']['run_dir']).name}",
        map_version=int(state.get("revision", 0)) + 1,
    )
    graph.ensure_root(floor_height=float(state.get("floor_height_m") or 0.0))
    by_id = {obj.object_id: obj for obj in objects}
    review_by_id = {
        str(obj["object_id"]): obj
        for obj in state.get("objects") or []
        if obj.get("review_status") != "deleted"
    }
    for obj in objects:
        node = DreamSceneGraphNode.from_object(obj)
        node.evidence["human_reviewed"] = bool(
            review_by_id[obj.object_id].get("human_reviewed")
        )
        graph.add_node(node)
    pending = set(by_id)
    while pending:
        progressed = False
        for object_id in sorted(pending):
            item = review_by_id[object_id]
            parent = str(item.get("parent_id") or "floor_0")
            if parent != "floor_0" and parent in pending:
                continue
            graph.attach_child(
                object_id,
                parent if parent in graph.nodes else "floor_0",
                str(item.get("relation") or "on"),
                1.0,
                {"source": "human_review"},
            )
            pending.remove(object_id)
            progressed = True
            break
        if not progressed:
            raise ValueError("Cannot materialize cyclic manual relation graph")
    graph.obs_watermark = max(
        [max(obj.source_obs_ids or [0]) for obj in objects], default=0
    )
    return graph


def _load_map_data(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict):
        raise TypeError("semantic_map.pkl must contain a dictionary")
    return data


def _write_semantic_review(
    path: Path,
    base_data: dict[str, Any],
    assignment: np.ndarray,
    objects: list[dict[str, Any]],
    revision: int,
    source_map: Path,
) -> dict[str, Any]:
    class_index = np.full(assignment.shape, -1, dtype=np.int16)
    semantic_rgb = np.zeros((assignment.size, 3), dtype=np.uint8)
    for object_index, obj in enumerate(objects):
        hit = assignment == object_index
        class_index[hit] = ALLOWED_COARSE_CLASSES.index(obj["class_name"])
        semantic_rgb[hit] = CLASS_COLORS[obj["class_name"]]
    payload = dict(base_data)
    payload.update(
        {
            "manual_object_index": assignment,
            "manual_class_index": class_index,
            "manual_semantic_rgb": semantic_rgb,
            "manual_review": {
                "schema_version": "dream/reviewed-semantic-map/v1",
                "revision": revision,
                "created_at": _now(),
                "source_semantic_map": _file_identity(source_map),
                "object_ids": [obj["object_id"] for obj in objects],
                "class_names": list(ALLOWED_COARSE_CLASSES),
                "assignment_policy": (
                    "inside human oriented 3-D bbox; overlapping boxes choose "
                    "minimum normalized center distance"
                ),
            },
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)
    return payload["manual_review"]


def _map_pixel(x: float, y: float, origin: list[float], resolution: float, height: int) -> tuple[int, int]:
    return (
        int(round((x - origin[0]) / resolution)),
        int(round(height - 1 - (y - origin[1]) / resolution)),
    )


def _write_2d_products(
    output_dir: Path,
    artifacts: dict[str, Path],
    points: np.ndarray,
    assignment: np.ndarray,
    objects: list[dict[str, Any]],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    map_path = artifacts["nav_map_pgm"]
    metadata_path = artifacts["nav_map_json"]
    if not map_path.exists() or not metadata_path.exists():
        return {"status": "unavailable"}
    metadata = _json(metadata_path)
    resolution = float(
        metadata.get("exported_resolution_m_per_pixel")
        or metadata.get("grid_resolution_m")
        or 0.05
    )
    origin = [float(v) for v in (metadata.get("origin_xy_m") or [0.0, 0.0])]
    base = Image.open(map_path).convert("RGB")
    width, height = base.size
    overlay = base.copy()
    draw = ImageDraw.Draw(overlay)
    semantic = np.zeros((height, width, 3), dtype=np.uint8)
    legend: dict[str, Any] = {}
    for object_index, obj in enumerate(objects):
        color = CLASS_COLORS[obj["class_name"]]
        legend[str(object_index + 1)] = {
            "object_id": obj["object_id"],
            "class_name": obj["class_name"],
            "rgb": list(color),
        }
        indices = np.flatnonzero(assignment == object_index)
        if indices.size:
            px = np.rint((points[indices, 0] - origin[0]) / resolution).astype(int)
            py = np.rint(height - 1 - (points[indices, 1] - origin[1]) / resolution).astype(int)
            valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
            semantic[py[valid], px[valid]] = color
        corners = oriented_box_corners(obj)[:4]
        polygon = [_map_pixel(float(v[0]), float(v[1]), origin, resolution, height) for v in corners]
        polygon.append(polygon[0])
        draw.line(polygon, fill=color, width=3)
        center_px = _map_pixel(
            float(obj["center"][0]), float(obj["center"][1]), origin, resolution, height
        )
        draw.ellipse(
            [center_px[0] - 3, center_px[1] - 3, center_px[0] + 3, center_px[1] + 3],
            fill=color,
        )
        draw.text((center_px[0] + 5, center_px[1] - 9), obj["object_id"], fill=color)
    semantic_image = Image.fromarray(semantic, mode="RGB")
    reviewed_pgm = output_dir / "nav_map_reviewed.pgm"
    shutil.copy2(map_path, reviewed_pgm)
    yaml_payload = {
        "image": reviewed_pgm.name,
        "mode": "trinary",
        "resolution": resolution,
        "origin": [origin[0], origin[1], 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
        "manual_semantic_overlay": "semantic_objects_2d.png",
    }
    try:
        import yaml

        (output_dir / "nav_map_reviewed.yaml").write_text(
            yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    except Exception:
        _atomic_json(output_dir / "nav_map_reviewed.yaml.json", yaml_payload)
    overlay.save(output_dir / "nav_map_reviewed_overlay.png")
    semantic_image.save(output_dir / "semantic_objects_2d.png")
    _atomic_json(
        output_dir / "reviewed_2d_objects.json",
        {
            "schema_version": "dream/manual-semantic-2d-overlay/v1",
            "base_occupancy_preserved": True,
            "frame_id": "map",
            "resolution_m_per_pixel": resolution,
            "origin_xy_m": origin,
            "image_size": [width, height],
            "legend": legend,
        },
    )
    return {
        "nav_map_reviewed_pgm": str(reviewed_pgm),
        "nav_map_reviewed_overlay_png": str(output_dir / "nav_map_reviewed_overlay.png"),
        "semantic_objects_2d_png": str(output_dir / "semantic_objects_2d.png"),
        "reviewed_2d_objects_json": str(output_dir / "reviewed_2d_objects.json"),
    }


def commit_review(
    artifacts: dict[str, Path],
    state: dict[str, Any],
    *,
    require_all_reviewed: bool = True,
    materialize_semantic_map: bool = True,
) -> dict[str, Any]:
    errors = validate_review_state(state, require_reviewed=require_all_reviewed)
    if errors:
        raise ValueError("Cannot commit review: " + "; ".join(errors))
    workspace = artifacts["workspace"]
    revision = int(state.get("revision") or 0) + 1
    final_revision_dir = workspace / "revisions" / f"rev_{revision:04d}"
    revision_dir = workspace / "revisions" / f".rev_{revision:04d}.incomplete"
    if final_revision_dir.exists():
        raise FileExistsError(f"Review revision already exists: {final_revision_dir}")
    if revision_dir.exists():
        raise FileExistsError(
            f"An incomplete review revision needs inspection before retry: {revision_dir}"
        )
    revision_dir.mkdir(parents=True)
    base_data = _load_map_data(artifacts["semantic_map"])
    points = _to_numpy(base_data["combined_xyz"]).astype(np.float32, copy=False)
    colors = _to_numpy(base_data["combined_rgb"])
    if colors.size and colors.max() <= 1.0:
        colors = colors * 255.0
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    features = None
    if "combined_feats" in base_data:
        features = _to_numpy(base_data["combined_feats"]).astype(np.float32, copy=False)
    active = [
        copy.deepcopy(obj)
        for obj in state.get("objects") or []
        if obj.get("review_status") != "deleted"
    ]
    assignment = _box_assignment(points, active)
    scene_objects = _objects_from_review(active, points, colors, features, assignment)
    graph = _build_review_graph(state, scene_objects)
    paths: dict[str, Any] = {}
    paths.update(save_scene_objects(revision_dir, scene_objects))
    paths.update(save_scene_graph(revision_dir, graph))
    paths.update(
        write_visualizations(
            revision_dir,
            graph,
            scene_objects,
            render_png=True,
            write_ply=True,
            max_ply_points=200000,
        )
    )
    paths.update(_write_2d_products(revision_dir, artifacts, points, assignment, active))
    semantic_manifest: dict[str, Any] = {"materialized": False}
    if materialize_semantic_map:
        reviewed_map_path = workspace / "materialized" / "semantic_map_reviewed.pkl"
        semantic_manifest = _write_semantic_review(
            reviewed_map_path,
            base_data,
            assignment,
            active,
            revision,
            artifacts["semantic_map"],
        )
        semantic_manifest["materialized"] = True
        semantic_manifest["path"] = str(reviewed_map_path)
        paths["semantic_map_reviewed_pkl"] = str(reviewed_map_path)
    class_counts = Counter(obj["class_name"] for obj in active)
    def final_path(value: Any) -> Any:
        if isinstance(value, str) and value.startswith(str(revision_dir)):
            return str(final_revision_dir) + value[len(str(revision_dir)) :]
        if isinstance(value, dict):
            return {key: final_path(item) for key, item in value.items()}
        if isinstance(value, list):
            return [final_path(item) for item in value]
        return value

    paths = final_path(paths)
    bundle = {
        "schema_version": "dream/manual-coarse-scene-review-bundle/v1",
        "created_at": _now(),
        "revision": revision,
        "source_run_dir": str(artifacts["run_dir"]),
        "source_artifacts_immutable": True,
        "review_complete": all(obj.get("review_status") == "accepted" for obj in active),
        "active_object_count": len(active),
        "deleted_object_count": sum(
            obj.get("review_status") == "deleted" for obj in state.get("objects") or []
        ),
        "class_counts": dict(sorted(class_counts.items())),
        "semantic_point_assignment": {
            "assigned_points": int(np.count_nonzero(assignment >= 0)),
            "total_points": int(assignment.size),
            "coverage_ratio": float(np.mean(assignment >= 0)) if assignment.size else 0.0,
        },
        "semantic_map": semantic_manifest,
        "paths": paths,
    }
    _atomic_json(revision_dir / "review_bundle.json", bundle)
    os.replace(revision_dir, final_revision_dir)
    state["revision"] = revision
    state["updated_at"] = _now()
    _atomic_json(workspace / "review_state.json", state)
    _atomic_json(
        workspace / "latest_review.json",
        {
            "schema_version": "dream/manual-coarse-scene-review-latest/v1",
            "revision": revision,
            "revision_dir": str(final_revision_dir),
            "review_bundle": str(final_revision_dir / "review_bundle.json"),
            "semantic_map_reviewed": paths.get("semantic_map_reviewed_pkl"),
        },
    )
    append_audit_event(
        workspace,
        {
            "action": "commit",
            "revision": revision,
            "class_counts": dict(class_counts),
            "review_bundle": str(final_revision_dir / "review_bundle.json"),
        },
    )
    return bundle


def evaluate_mapping_quality(
    artifacts: dict[str, Path],
    *,
    points: np.ndarray | None = None,
) -> dict[str, Any]:
    if points is None:
        data = _load_map_data(artifacts["semantic_map"])
        points = _to_numpy(data["combined_xyz"]).astype(np.float32, copy=False)
    objects_payload = _json(artifacts["scene_objects"])
    objects = objects_payload.get("objects", objects_payload)
    graph = _json(artifacts["scene_graph"])
    run = _json(artifacts["run_summary"]) if artifacts["run_summary"].exists() else {}
    mesh = _json(artifacts["mesh_report"]) if artifacts["mesh_report"].exists() else {}
    pose = _json(artifacts["pose_report"]) if artifacts["pose_report"].exists() else {}
    omni = (
        _json(artifacts["omnigibson_report"])
        if artifacts["omnigibson_report"].exists()
        else {}
    )
    persistent_path = artifacts["scene_objects"].parent / "persistent_scene_objects.json"
    persistent = _json(persistent_path) if persistent_path.exists() else {"objects": []}
    persistent_objects = persistent.get("objects", persistent)
    class_counts = Counter(str(obj.get("class_name")) for obj in objects)
    floor = (graph.get("nodes") or {}).get("floor_0") or {}
    floor_height = float(
        ((floor.get("evidence") or {}).get("floor_height"))
        if ((floor.get("evidence") or {}).get("floor_height")) is not None
        else 0.0
    )
    bounds_min = points.min(axis=0) if points.size else np.zeros(3)
    bounds_max = points.max(axis=0) if points.size else np.zeros(3)
    pose_received = int(pose.get("received_packets") or 0)
    pose_rejected = int(pose.get("rejected_packets") or 0)
    stale_count = sum(obj.get("state") == "stale" for obj in persistent_objects)
    requirements = {
        "at_least_two_tables": class_counts.get("table", 0) >= 2,
        "at_least_three_chairs": class_counts.get("chair", 0) >= 3,
        "fridge_present": class_counts.get("fridge", 0) >= 1,
        "television_present": class_counts.get("television", 0) >= 1,
    }
    warnings: list[str] = []
    if not requirements["fridge_present"]:
        warnings.append("fridge is missing and may have been confused with cabinet")
    visible_height = float(bounds_max[2] - floor_height)
    if visible_height < 1.6:
        warnings.append(
            f"semantic cloud reaches only {visible_height:.2f} m above the estimated floor"
        )
    if stale_count:
        warnings.append(f"persistent registry contains {stale_count} stale objects")
    if omni and not omni.get("articulation_floor_alignment_verified", False):
        warnings.append("final OmniGibson articulation/floor alignment report is FAIL")
    if not any(artifacts["run_dir"].rglob("*mesh*.ply")):
        warnings.append("no offline nvblox mesh PLY was finalized; review uses semantic cloud")
    report = {
        "schema_version": "dream/g1-mapping-quality-review/v1",
        "created_at": _now(),
        "overall": "REVIEW_REQUIRED" if warnings or not all(requirements.values()) else "PASS",
        "capture": {
            "stopped_reason": run.get("stopped_reason"),
            "processed_keyframes": int(run.get("processed_keyframes") or 0),
            "semantic_points": int(points.shape[0]),
            "map_bounds_min_m": bounds_min.astype(float).round(4).tolist(),
            "map_bounds_max_m": bounds_max.astype(float).round(4).tolist(),
            "map_extent_m": (bounds_max - bounds_min).astype(float).round(4).tolist(),
            "estimated_floor_height_m": floor_height,
            "visible_height_above_floor_m": visible_height,
        },
        "coarse_objects": {
            "count": len(objects),
            "class_counts": dict(sorted(class_counts.items())),
            "stale_persistent_count": stale_count,
            "requirements": requirements,
            "single_observation_objects": [
                obj.get("object_id")
                for obj in objects
                if len(obj.get("source_obs_ids") or []) <= 1
            ],
        },
        "timing_and_mesh": {
            "pose_transforms_published": int(pose.get("published_transforms") or 0),
            "pose_packets_received": pose_received,
            "pose_packets_rejected": pose_rejected,
            "pose_rejection_ratio": (
                float(pose_rejected / pose_received) if pose_received else None
            ),
            "rgb_pose_delta_ms": pose.get("rgb_base_pose_delta_ms"),
            "ground_gate": pose.get("ground_consistency_gate"),
            "nvblox_status": mesh.get("status"),
            "nvblox_input_hz": mesh.get("measured_input_hz"),
            "nvblox_vertices": mesh.get("vertices"),
            "nvblox_triangles": mesh.get("triangles"),
            "nvblox_rejected_updates": mesh.get("rejected_updates"),
        },
        "omnigibson": {
            "status": omni.get("status"),
            "render_fps": omni.get("measured_render_fps"),
            "articulation_floor_alignment_verified": omni.get(
                "articulation_floor_alignment_verified"
            ),
            "minimum_link_origin_z_m": (
                omni.get("map_root_minimum_link_origin_z_m") or {}
            ).get("min"),
        },
        "warnings": warnings,
    }
    _atomic_json(artifacts["workspace"] / "mapping_quality_report.json", report)
    return report


class ReviewSession:
    def __init__(self, run_dir: str | Path, *, reset: bool = False) -> None:
        prepared = prepare_review_workspace(run_dir, reset=reset)
        self.artifacts: dict[str, Path] = prepared["artifacts"]
        self.state: dict[str, Any] = prepared["state"]
        self.map_data = _load_map_data(self.artifacts["semantic_map"])
        self.points = _to_numpy(self.map_data["combined_xyz"]).astype(
            np.float32, copy=False
        )
        self.colors = _to_numpy(self.map_data["combined_rgb"])
        if self.colors.size and self.colors.max() <= 1.0:
            self.colors = self.colors * 255.0
        self.colors = np.clip(self.colors, 0, 255).astype(np.uint8)
        self.quality = evaluate_mapping_quality(
            self.artifacts, points=self.points
        )

    def reload(self) -> dict[str, Any]:
        self.state = _json(self.artifacts["workspace"] / "review_state.json")
        return self.state

    def update(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.state = update_object(self.artifacts, self.state, *args, **kwargs)
        return self.state

    def add(self, **kwargs: Any) -> tuple[dict[str, Any], str]:
        self.state, object_id = add_object(
            self.artifacts, self.state, **kwargs
        )
        return self.state, object_id

    def set_status(self, object_id: str, status: str) -> dict[str, Any]:
        self.state = set_object_review_status(
            self.artifacts, self.state, object_id, status
        )
        return self.state

    def commit(self, *, require_all_reviewed: bool = True) -> dict[str, Any]:
        bundle = commit_review(
            self.artifacts,
            self.state,
            require_all_reviewed=require_all_reviewed,
            materialize_semantic_map=True,
        )
        self.reload()
        return bundle
