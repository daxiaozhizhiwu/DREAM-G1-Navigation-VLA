from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from dream.scene_graph.instance_extractor import bbox_iou_3d, canonical_class_name, slugify


DEFAULT_STATIC_CLASSES = (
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
DEFAULT_MOVABLE_CLASSES = (
    "towel",
    "cup",
    "chair",
    "box",
)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def object_list(scene_objects_json: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(scene_objects_json, dict):
        return list(scene_objects_json.get("objects", []))
    return list(scene_objects_json)


def arr(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32).reshape(3)


def class_set(text_or_values: str | list[str] | tuple[str, ...]) -> set[str]:
    if isinstance(text_or_values, str):
        values = [item for item in text_or_values.split(",") if item.strip()]
    else:
        values = list(text_or_values)
    return {canonical_class_name(item) for item in values if canonical_class_name(item)}


def next_persistent_id(registry: dict[str, Any], class_name: str) -> str:
    counters = registry.setdefault("class_counters", {})
    key = slugify(class_name)
    counters[key] = int(counters.get(key, 0)) + 1
    return f"{key}_{counters[key]:03d}"


def match_score(candidate: dict[str, Any], entry: dict[str, Any], center_weight: float = 1.0) -> float:
    c_center = arr(candidate["center"])
    e_center = arr(entry["center"])
    center_distance = float(np.linalg.norm(c_center - e_center))
    c_min = arr(candidate["bbox_min"])
    c_max = arr(candidate["bbox_max"])
    e_min = arr(entry["bbox_min"])
    e_max = arr(entry["bbox_max"])
    iou = bbox_iou_3d(c_min, c_max, e_min, e_max)
    return center_distance * center_weight - iou


def find_match(
    obj: dict[str, Any],
    entries: list[dict[str, Any]],
    used_ids: set[str],
    *,
    max_center_distance: float,
    min_iou: float,
) -> dict[str, Any] | None:
    class_name = canonical_class_name(obj["class_name"])
    candidates: list[tuple[float, dict[str, Any]]] = []
    center = arr(obj["center"])
    bbox_min = arr(obj["bbox_min"])
    bbox_max = arr(obj["bbox_max"])
    for entry in entries:
        if entry.get("persistent_id") in used_ids:
            continue
        if canonical_class_name(entry.get("class_name", "")) != class_name:
            continue
        entry_center = arr(entry["center"])
        center_distance = float(np.linalg.norm(center - entry_center))
        iou = bbox_iou_3d(bbox_min, bbox_max, arr(entry["bbox_min"]), arr(entry["bbox_max"]))
        if center_distance <= max_center_distance or iou >= min_iou:
            candidates.append((match_score(obj, entry), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def update_entry_from_object(
    entry: dict[str, Any],
    obj: dict[str, Any],
    *,
    snapshot_id: str,
    now: float,
) -> None:
    entry.update(
        {
            "class_name": canonical_class_name(obj["class_name"]),
            "latest_object_id": obj["object_id"],
            "center": obj["center"],
            "bbox_min": obj["bbox_min"],
            "bbox_max": obj["bbox_max"],
            "bbox_extent": obj.get("bbox_extent"),
            "confidence": obj.get("confidence", obj.get("semantic_score_max", 0.0)),
            "semantic_score_max": obj.get("semantic_score_max", 0.0),
            "semantic_score_mean": obj.get("semantic_score_mean", 0.0),
            "num_points": obj.get("num_points", 0),
            "source_obs_ids": obj.get("source_obs_ids", []),
            "state": "active",
            "missed_snapshots": 0,
            "last_seen_snapshot": snapshot_id,
            "last_seen_at": now,
            "updated_at": now,
            "latest_object": obj,
        }
    )
    entry["observed_snapshots"] = int(entry.get("observed_snapshots", 0)) + 1
    entry["version"] = int(entry.get("version", 0)) + 1
    history = list(entry.get("history", []))
    history.append(
        {
            "snapshot_id": snapshot_id,
            "object_id": obj["object_id"],
            "center": obj["center"],
            "num_points": obj.get("num_points", 0),
            "confidence": obj.get("confidence", obj.get("semantic_score_max", 0.0)),
            "event": "observed",
            "time": now,
        }
    )
    entry["history"] = history[-20:]


def update_persistent_registry(
    *,
    scene_objects_path: str | Path,
    registry_path: str | Path,
    output_dir: str | Path | None = None,
    snapshot_id: str = "",
    static_classes: str | list[str] | tuple[str, ...] = DEFAULT_STATIC_CLASSES,
    movable_classes: str | list[str] | tuple[str, ...] = DEFAULT_MOVABLE_CLASSES,
    max_center_distance: float = 0.75,
    min_iou: float = 0.15,
    static_remove_after_misses: int = 999,
    movable_remove_after_misses: int = 3,
    update_classes: str | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    scene_objects_path = Path(scene_objects_path)
    registry_path = Path(registry_path)
    output_dir = Path(output_dir) if output_dir is not None else scene_objects_path.parent
    now = time.time()
    if not snapshot_id:
        snapshot_id = scene_objects_path.parent.name

    scene_objects_json = load_json(scene_objects_path, {"objects": []})
    observed_objects = object_list(scene_objects_json)
    registry = load_json(
        registry_path,
        {
            "registry_version": 1,
            "created_at": now,
            "updated_at": now,
            "class_counters": {},
            "objects": [],
            "snapshots": [],
        },
    )
    entries = list(registry.get("objects", []))
    used_ids: set[str] = set()
    matched = 0
    created = 0
    static_set = class_set(static_classes)
    movable_set = class_set(movable_classes)
    update_set = class_set(update_classes) if update_classes else None

    for obj in observed_objects:
        obj = dict(obj)
        obj["class_name"] = canonical_class_name(obj["class_name"])
        if update_set is not None and obj["class_name"] not in update_set:
            continue
        match = find_match(
            obj,
            entries,
            used_ids,
            max_center_distance=max_center_distance,
            min_iou=min_iou,
        )
        if match is None:
            match = {
                "persistent_id": next_persistent_id(registry, obj["class_name"]),
                "class_name": obj["class_name"],
                "created_at": now,
                "observed_snapshots": 0,
                "missed_snapshots": 0,
                "state": "active",
                "history": [],
            }
            entries.append(match)
            created += 1
        else:
            matched += 1
        used_ids.add(match["persistent_id"])
        update_entry_from_object(match, obj, snapshot_id=snapshot_id, now=now)

    missed = 0
    removed = 0
    for entry in entries:
        if entry.get("persistent_id") in used_ids:
            continue
        if entry.get("state") == "removed":
            continue
        class_name = canonical_class_name(entry.get("class_name", ""))
        if update_set is not None and class_name not in update_set:
            continue
        entry["missed_snapshots"] = int(entry.get("missed_snapshots", 0)) + 1
        entry["updated_at"] = now
        remove_after = static_remove_after_misses if class_name in static_set else movable_remove_after_misses
        if class_name in movable_set:
            remove_after = movable_remove_after_misses
        if int(entry["missed_snapshots"]) >= int(remove_after):
            entry["state"] = "removed"
            removed += 1
        else:
            entry["state"] = "stale"
            missed += 1
        history = list(entry.get("history", []))
        history.append(
            {
                "snapshot_id": snapshot_id,
                "event": entry["state"],
                "missed_snapshots": entry["missed_snapshots"],
                "time": now,
            }
        )
        entry["history"] = history[-20:]

    registry["objects"] = sorted(entries, key=lambda item: (item.get("class_name", ""), item.get("persistent_id", "")))
    registry["updated_at"] = now
    snapshot_record = {
        "snapshot_id": snapshot_id,
        "time": now,
        "scene_objects_path": str(scene_objects_path),
        "observed_count": len(observed_objects),
        "matched_count": matched,
        "created_count": created,
        "stale_count": missed,
        "removed_count": removed,
        "update_classes": sorted(update_set) if update_set is not None else None,
    }
    snapshots = list(registry.get("snapshots", []))
    snapshots.append(snapshot_record)
    registry["snapshots"] = snapshots[-100:]
    save_json(registry_path, registry)

    persistent_objects = [
        entry for entry in registry["objects"] if entry.get("state") in {"active", "stale"}
    ]
    result = {
        "registry_path": str(registry_path),
        "snapshot": snapshot_record,
        "active_count": sum(1 for item in registry["objects"] if item.get("state") == "active"),
        "stale_count": sum(1 for item in registry["objects"] if item.get("state") == "stale"),
        "removed_count": sum(1 for item in registry["objects"] if item.get("state") == "removed"),
        "persistent_objects_path": str(Path(output_dir) / "persistent_scene_objects.json"),
    }
    save_json(Path(output_dir) / "object_registry_update.json", result)
    save_json(Path(output_dir) / "object_registry.json", registry)
    save_json(
        Path(output_dir) / "persistent_scene_objects.json",
        {
            "source_registry": str(registry_path),
            "snapshot_id": snapshot_id,
            "objects": persistent_objects,
        },
    )
    return result
