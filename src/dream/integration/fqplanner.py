"""Publish DREAM map, scene graph, and pose for FQPlanner ``serve_dream``.

The compatibility surface intentionally stays file based.  FQPlanner can consume
the four root files with its existing HTTP adapter, while versioned snapshots and
validation reports remain available for operators and regression tests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import mimetypes
import os
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import yaml

from .dynamic_obstacles import (
    DEFAULT_MOVABLE_CLASSES,
    build_dynamic_obstacle_snapshot,
)


FQPLANNER_COMMIT = "0499ec5cf8ce0dcad8f18f91c12a86214d36ffcf"
WORLD_FILES = ("map.yaml", "map.pgm", "total_scene_graph_latest.json")
DYNAMIC_OBSTACLE_FILE = "dynamic_obstacles_latest.json"
ROOT_FILES = (*WORLD_FILES, "nav_map_latest.json", DYNAMIC_OBSTACLE_FILE)
SUPPORT_CLASS_ALIASES = {
    "desk": "table",
    "refrigerator": "fridge",
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_text(path: Path, content: str) -> None:
    _atomic_write_bytes(path, content.encode("utf-8"))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _atomic_copy(source: Path, destination: Path) -> None:
    _atomic_write_bytes(destination, source.read_bytes())


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_class(value: Any) -> str:
    text = str(value or "object").strip().lower().replace("_", " ")
    text = " ".join(text.split())
    return SUPPORT_CLASS_ALIASES.get(text, text)


def _slug(value: Any) -> str:
    text = _canonical_class(value)
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in text)
    return "_".join(part for part in cleaned.split("_") if part) or "object"


def _vector3(value: Any, default: Sequence[float] = (0.0, 0.0, 0.0)) -> list[float]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 3:
        try:
            return [float(value[0]), float(value[1]), float(value[2])]
        except (TypeError, ValueError):
            pass
    return [float(item) for item in default]


def _center_distance(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    a = np.asarray(_vector3(left.get("center")), dtype=np.float64)
    b = np.asarray(_vector3(right.get("center")), dtype=np.float64)
    return float(np.linalg.norm(a - b))


def _load_registry(path: Path, map_session_id: str) -> dict[str, Any]:
    registry = _load_json(path, {})
    if not isinstance(registry, dict) or registry.get("map_session_id") != map_session_id:
        registry = {
            "schema_version": "g1_fqplanner_external_id_registry/v1",
            "map_session_id": map_session_id,
            "class_counters": {},
            "objects": [],
            "created_at": _now_iso(),
        }
    registry.setdefault("class_counters", {})
    registry.setdefault("objects", [])
    return registry


def _allocate_id(registry: dict[str, Any], class_name: str) -> str:
    key = _slug(class_name)
    counters = registry["class_counters"]
    counters[key] = int(counters.get(key, 0)) + 1
    return f"{key}_{counters[key]}"


def _match_registry_entry(
    registry: dict[str, Any],
    node: Mapping[str, Any],
    *,
    kind: str,
    parent_external_id: str | None,
    used_ids: set[str],
) -> dict[str, Any] | None:
    class_name = _canonical_class(node.get("class_name"))
    source_id = str(node.get("node_id") or "")
    persistent_id = str(node.get("persistent_id") or node.get("source_persistent_id") or "")
    max_distance = 1.25 if kind == "fixture" else 0.35
    candidates: list[tuple[float, dict[str, Any]]] = []
    for entry in registry.get("objects", []):
        if entry.get("external_id") in used_ids:
            continue
        if entry.get("kind") != kind or _canonical_class(entry.get("class_name")) != class_name:
            continue
        if kind == "object" and entry.get("parent_external_id") != parent_external_id:
            continue
        persistent_ids = {str(value) for value in entry.get("source_persistent_ids", []) if value}
        source_ids = {str(value) for value in entry.get("source_node_ids", []) if value}
        if persistent_id and persistent_id in persistent_ids:
            return entry
        if source_id and source_id in source_ids:
            return entry
        distance = _center_distance(node, entry)
        if distance <= max_distance:
            candidates.append((distance, entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1].get("external_id", "")))
    return candidates[0][1]


def _position_evidence(node: Mapping[str, Any], kind: str) -> tuple[str, bool]:
    if kind == "fixture":
        return "global_semantic_map", True
    evidence = node.get("evidence") if isinstance(node.get("evidence"), Mapping) else {}
    projection = evidence.get("projection") if isinstance(evidence.get("projection"), Mapping) else {}
    method = str(projection.get("method") or "unknown")
    if method.startswith("depth_"):
        return "depth_backprojection", True
    if method == "parent_proxy_layout":
        return method, False
    return method, False


def normalize_scene_graph(
    graph: Mapping[str, Any],
    registry: dict[str, Any],
    *,
    support_classes: Sequence[str] = ("table", "fridge"),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an FQPlanner-safe graph and the updated external-ID registry."""

    source_nodes = graph.get("nodes") if isinstance(graph.get("nodes"), Mapping) else {}
    support_set = {_canonical_class(item) for item in support_classes}
    root_source_id = str(graph.get("root_id") or "floor_0")
    root_source = source_nodes.get(root_source_id, {}) if isinstance(source_nodes, Mapping) else {}
    root = copy.deepcopy(root_source) if isinstance(root_source, Mapping) else {}
    root.update(
        {
            "node_id": "floor_0",
            "object_id": None,
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
            "children": [],
        }
    )

    fixture_sources: list[tuple[str, Mapping[str, Any]]] = []
    for node_id, raw in source_nodes.items():
        if not isinstance(raw, Mapping):
            continue
        if _canonical_class(raw.get("class_name")) not in support_set:
            continue
        if str(raw.get("parent_id") or "") != root_source_id:
            continue
        fixture_sources.append((str(node_id), raw))
    fixture_sources.sort(key=lambda item: (_canonical_class(item[1].get("class_name")), _vector3(item[1].get("center"))))

    registry = copy.deepcopy(registry)
    used_ids: set[str] = set()
    source_to_external: dict[str, str] = {root_source_id: "floor_0"}
    nodes: dict[str, dict[str, Any]] = {"floor_0": root}

    def register(
        source_id: str,
        source_node: Mapping[str, Any],
        *,
        kind: str,
        parent_external_id: str | None,
    ) -> str:
        class_name = _canonical_class(source_node.get("class_name"))
        entry = _match_registry_entry(
            registry,
            source_node,
            kind=kind,
            parent_external_id=parent_external_id,
            used_ids=used_ids,
        )
        if entry is None:
            entry = {
                "external_id": _allocate_id(registry, class_name),
                "kind": kind,
                "class_name": class_name,
                "parent_external_id": parent_external_id,
                "created_at": _now_iso(),
                "source_node_ids": [],
            }
            registry["objects"].append(entry)
        entry.update(
            {
                "class_name": class_name,
                "parent_external_id": parent_external_id,
                "center": _vector3(source_node.get("center")),
                "last_seen_at": _now_iso(),
                "state": "active",
            }
        )
        source_ids = list(entry.get("source_node_ids") or [])
        if source_id not in source_ids:
            source_ids.append(source_id)
        entry["source_node_ids"] = source_ids[-20:]
        persistent_id = source_node.get("persistent_id") or source_node.get("source_persistent_id")
        persistent_ids = list(entry.get("source_persistent_ids") or [])
        if persistent_id and persistent_id not in persistent_ids:
            persistent_ids.append(persistent_id)
        entry["source_persistent_ids"] = persistent_ids[-20:]
        external_id = str(entry["external_id"])
        used_ids.add(external_id)
        source_to_external[source_id] = external_id
        return external_id

    for source_id, source_node in fixture_sources:
        external_id = register(source_id, source_node, kind="fixture", parent_external_id="floor_0")
        output = copy.deepcopy(dict(source_node))
        position_source, position_valid = _position_evidence(source_node, "fixture")
        output.update(
            {
                "node_id": external_id,
                "object_id": external_id,
                "class_name": _canonical_class(source_node.get("class_name")),
                "parent_id": "floor_0",
                "children": [],
                "source_node_id": source_id,
                "source_object_id": source_node.get("object_id"),
                "source_persistent_id": source_node.get("persistent_id"),
                "position_source": position_source,
                "position_valid_for_navigation": position_valid,
            }
        )
        nodes[external_id] = output
        root["children"].append(external_id)

    fine_sources: list[tuple[str, Mapping[str, Any], str]] = []
    for node_id, raw in source_nodes.items():
        if not isinstance(raw, Mapping):
            continue
        parent_source = str(raw.get("parent_id") or "")
        parent_external = source_to_external.get(parent_source)
        if not parent_external or parent_external == "floor_0":
            continue
        fine_sources.append((str(node_id), raw, parent_external))
    fine_sources.sort(
        key=lambda item: (item[2], _canonical_class(item[1].get("class_name")), _vector3(item[1].get("center")))
    )

    for source_id, source_node, parent_external in fine_sources:
        external_id = register(
            source_id,
            source_node,
            kind="object",
            parent_external_id=parent_external,
        )
        output = copy.deepcopy(dict(source_node))
        position_source, position_valid = _position_evidence(source_node, "object")
        output.update(
            {
                "node_id": external_id,
                "object_id": external_id,
                "class_name": _canonical_class(source_node.get("class_name")),
                "parent_id": parent_external,
                "children": [],
                "source_node_id": source_id,
                "source_object_id": source_node.get("object_id"),
                "source_persistent_id": source_node.get("persistent_id"),
                "position_source": position_source,
                "position_valid_for_navigation": position_valid,
            }
        )
        nodes[external_id] = output
        nodes[parent_external]["children"].append(external_id)

    for entry in registry.get("objects", []):
        if entry.get("external_id") not in used_ids:
            entry["state"] = "not_observed_in_latest_revision"

    edges: list[dict[str, Any]] = []
    for node_id, node in nodes.items():
        parent_id = node.get("parent_id")
        if not parent_id:
            continue
        edges.append(
            {
                "child_id": node_id,
                "parent_id": parent_id,
                "relation": node.get("parent_relation") or ("on" if parent_id == "floor_0" else "on"),
                "confidence": node.get("confidence"),
                "evidence": {"source": "fqplanner_export_normalization"},
            }
        )

    normalized = {
        "schema_version": "g1_fqplanner_scene_graph/v1",
        "graph_id": graph.get("graph_id"),
        "root_id": "floor_0",
        "created_at": graph.get("created_at") or _now_iso(),
        "exported_at": _now_iso(),
        "nodes": dict(sorted(nodes.items())),
        "edges": edges,
        "summary": {
            "fixture_count": len(fixture_sources),
            "fine_grained_object_count": len(fine_sources),
            "source_node_count": len(source_nodes),
            "exported_node_count": len(nodes),
        },
    }
    registry["updated_at"] = _now_iso()
    return normalized, registry


def _read_pgm(path: Path) -> tuple[int, int, np.ndarray]:
    with path.open("rb") as handle:
        if handle.readline().strip() != b"P5":
            raise ValueError(f"FQPlanner requires binary PGM (P5): {path}")
        line = handle.readline()
        while line.startswith(b"#"):
            line = handle.readline()
        width, height = (int(value) for value in line.split())
        max_value = int(handle.readline())
        data = handle.read()
    if max_value != 255:
        raise ValueError(f"FQPlanner requires PGM max value 255: {path}")
    if len(data) != width * height:
        raise ValueError(f"PGM data size mismatch: {path}")
    return width, height, np.frombuffer(data, dtype=np.uint8).reshape(height, width)


def _bbox_distance_xy(point_xy: np.ndarray, node: Mapping[str, Any]) -> float:
    bbox_min = np.asarray(_vector3(node.get("bbox_min")), dtype=np.float64)[:2]
    bbox_max = np.asarray(_vector3(node.get("bbox_max")), dtype=np.float64)[:2]
    low = np.minimum(bbox_min, bbox_max)
    high = np.maximum(bbox_min, bbox_max)
    delta = np.maximum(np.maximum(low - point_xy, point_xy - high), 0.0)
    return float(np.linalg.norm(delta))


def validate_export(
    map_yaml_path: Path,
    map_pgm_path: Path,
    graph: Mapping[str, Any],
    *,
    spacing_m: float,
    clearance_m: float,
    min_distance_m: float,
    max_reach_m: float,
) -> dict[str, Any]:
    map_config = yaml.safe_load(map_yaml_path.read_text(encoding="utf-8")) or {}
    resolution = float(map_config["resolution"])
    origin = list(map_config["origin"])
    width, height, image = _read_pgm(map_pgm_path)
    values = sorted(int(value) for value in np.unique(image))
    format_errors: list[str] = []
    if not set(values).issubset({0, 205, 254}):
        format_errors.append(f"unexpected occupancy values: {values}")
    if str(map_config.get("image")) != "map.pgm":
        format_errors.append("map.yaml image must be map.pgm")

    free = (image >= 250).astype(np.uint8)
    clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5) * resolution
    step = max(1, int(round(float(spacing_m) / resolution)))
    candidates: list[tuple[np.ndarray, float]] = []
    for row in range(0, height, step):
        for col in range(0, width, step):
            if not free[row, col] or float(clearance[row, col]) < float(clearance_m):
                continue
            x = float(origin[0]) + (col + 0.5) * resolution
            y = float(origin[1]) + height * resolution - (row + 0.5) * resolution
            candidates.append((np.asarray([x, y], dtype=np.float64), float(clearance[row, col])))

    fixture_reports: list[dict[str, Any]] = []
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), Mapping) else {}
    for node in nodes.values():
        if not isinstance(node, Mapping) or node.get("parent_id") != "floor_0":
            continue
        center = np.asarray(_vector3(node.get("center")), dtype=np.float64)
        col = int(math.floor((center[0] - float(origin[0])) / resolution))
        row = int(math.floor(height - 1 - (center[1] - float(origin[1])) / resolution))
        center_in_map = 0 <= row < height and 0 <= col < width
        bbox_min = np.asarray(_vector3(node.get("bbox_min"), center), dtype=np.float64)
        bbox_max = np.asarray(_vector3(node.get("bbox_max"), center), dtype=np.float64)
        map_min = np.asarray([float(origin[0]), float(origin[1])], dtype=np.float64)
        map_max = map_min + np.asarray([width * resolution, height * resolution], dtype=np.float64)
        bbox_low = np.minimum(bbox_min[:2], bbox_max[:2])
        bbox_high = np.maximum(bbox_min[:2], bbox_max[:2])
        bbox_in_map = bool(np.all(bbox_low >= map_min) and np.all(bbox_high <= map_max))
        center_candidates = 0
        bbox_candidates = 0
        nearest_center = None
        nearest_bbox = None
        for point, _point_clearance in candidates:
            center_distance = float(np.linalg.norm(point - center[:2]))
            bbox_distance = _bbox_distance_xy(point, node)
            nearest_center = center_distance if nearest_center is None else min(nearest_center, center_distance)
            nearest_bbox = bbox_distance if nearest_bbox is None else min(nearest_bbox, bbox_distance)
            if min_distance_m <= center_distance <= max_reach_m:
                center_candidates += 1
            if min_distance_m <= bbox_distance <= max_reach_m:
                bbox_candidates += 1
        fixture_reports.append(
            {
                "object_id": node.get("object_id") or node.get("node_id"),
                "class_name": node.get("class_name"),
                "center_xy": center[:2].tolist(),
                "center_in_map": center_in_map,
                "bbox_xy_in_map": bbox_in_map,
                "fqplanner_center_distance_candidate_count": center_candidates,
                "bbox_surface_candidate_count": bbox_candidates,
                "nearest_sampled_center_distance_m": nearest_center,
                "nearest_sampled_bbox_distance_m": nearest_bbox,
                "ready": bool(center_in_map and bbox_in_map and center_candidates > 0),
            }
        )

    proxy_objects = [
        node.get("object_id") or node_id
        for node_id, node in nodes.items()
        if isinstance(node, Mapping)
        and node.get("parent_id") not in {None, "floor_0"}
        and not bool(node.get("position_valid_for_navigation"))
    ]
    depth_objects = [
        node.get("object_id") or node_id
        for node_id, node in nodes.items()
        if isinstance(node, Mapping)
        and node.get("parent_id") not in {None, "floor_0"}
        and node.get("position_source") == "depth_backprojection"
    ]
    ready = not format_errors and bool(fixture_reports) and all(item["ready"] for item in fixture_reports)
    return {
        "schema_version": "g1_fqplanner_validation/v1",
        "created_at": _now_iso(),
        "ready_for_workpoint_generation": ready,
        "map": {
            "width": width,
            "height": height,
            "resolution_m_per_pixel": resolution,
            "origin_xy": [float(origin[0]), float(origin[1])],
            "occupancy_values": values,
            "known_free_candidate_count": len(candidates),
            "format_errors": format_errors,
        },
        "parameters": {
            "spacing_m": spacing_m,
            "clearance_m": clearance_m,
            "min_distance_m": min_distance_m,
            "max_reach_m": max_reach_m,
            "unknown_counts_as_nonfree_for_clearance": True,
        },
        "fixtures": fixture_reports,
        "fine_grained_depth_position_ids": depth_objects,
        "fine_grained_proxy_position_ids": proxy_objects,
        "warnings": (["one or more fixtures have no candidate under current FQPlanner center-distance settings"] if fixture_reports and not ready else []),
    }


def publish_pose(
    export_dir: str | Path,
    robot_xyt: Sequence[float] | None,
    *,
    map_session_id: str,
    source_stamp: float | None = None,
    source: str = "",
    pose_seq: int | None = None,
    pose_valid: bool | None = None,
) -> dict[str, Any]:
    export_path = Path(export_dir).expanduser().resolve()
    destination = export_path / "nav_map_latest.json"
    payload = _load_json(destination, {})
    if not isinstance(payload, dict):
        payload = {}
    previous_seq = int(payload.get("pose_seq", 0))
    valid = robot_xyt is not None if pose_valid is None else bool(pose_valid)
    payload.update(
        {
            "frame_id": "map",
            "map_session_id": map_session_id,
            "pose_seq": int(pose_seq if pose_seq is not None else previous_seq + 1),
            "source_stamp": source_stamp,
            "updated_at": _now_iso(),
            "pose_valid": valid,
            "odom_source": source,
            "robot_xyt": ([float(robot_xyt[0]), float(robot_xyt[1]), float(robot_xyt[2])] if valid and robot_xyt is not None else None),
        }
    )
    _atomic_write_json(destination, payload)
    return payload


def start_pose_exporter(
    latest_odom: Callable[[], tuple[float, np.ndarray, str] | None],
    export_dir: str | Path,
    *,
    map_session_id: str,
    frequency_hz: float = 1.0,
    stale_after_sec: float = 2.0,
) -> tuple[threading.Event, threading.Thread]:
    """Mirror the latest G1 odometry to FQPlanner without keyframe coupling."""

    stop_event = threading.Event()

    def run() -> None:
        period = 1.0 / max(0.1, float(frequency_hz))
        last_key: tuple[float, float, float, float] | None = None
        last_change_wall: float | None = None
        pose_seq = 0
        while not stop_event.is_set():
            latest = latest_odom()
            robot_xyt: list[float] | None = None
            source_stamp: float | None = None
            source = ""
            if latest is not None:
                source_stamp, pose, source = latest
                yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
                robot_xyt = [float(pose[0, 3]), float(pose[1, 3]), yaw]
                key = (float(source_stamp), robot_xyt[0], robot_xyt[1], robot_xyt[2])
                if key != last_key:
                    last_key = key
                    last_change_wall = time.monotonic()
            fresh = last_change_wall is not None and time.monotonic() - last_change_wall <= float(stale_after_sec)
            pose_seq += 1
            publish_pose(
                export_dir,
                robot_xyt if fresh else None,
                map_session_id=map_session_id,
                source_stamp=source_stamp,
                source=source,
                pose_seq=pose_seq,
                pose_valid=fresh,
            )
            stop_event.wait(period)

    thread = threading.Thread(target=run, name="fqplanner_pose_exporter", daemon=True)
    thread.start()
    return stop_event, thread


@dataclass(frozen=True)
class FQPlannerPublisher:
    run_dir: Path
    export_dir: Path
    scene_graph_path: Path | None = None
    map_yaml_path: Path | None = None
    map_pgm_path: Path | None = None
    pose_json_path: Path | None = None
    map_session_id: str = ""
    support_classes: tuple[str, ...] = ("table", "fridge")
    validation_spacing_m: float = 0.20
    validation_clearance_m: float = 0.25
    validation_min_distance_m: float = 0.10
    validation_max_reach_m: float = 0.90
    map_crop_padding_m: float = 2.0
    pose_stale_after_sec: float = 2.0
    advertised_base_url: str = "http://<DREAM_HOST_IP>:8000"
    advertised_nav_url: str = "http://<NAVIGATION_HOST_IP>:5102"
    movable_classes: tuple[str, ...] = DEFAULT_MOVABLE_CLASSES
    dynamic_obstacle_stale_after_sec: float = 1.0
    dynamic_obstacle_expire_after_sec: float = 3.0
    map_frame_validated: bool | None = None

    def _session_id(self) -> str:
        return self.map_session_id or self.run_dir.name

    def source_paths(self) -> tuple[Path, Path, Path, Path]:
        run_dir = self.run_dir.expanduser().resolve()
        nav_json = (self.pose_json_path or run_dir / "nav_map_latest.json").expanduser().resolve()
        metadata = _load_json(nav_json, {})
        paths = metadata.get("paths") if isinstance(metadata, Mapping) else {}
        if not isinstance(paths, Mapping):
            paths = {}
        map_yaml = (self.map_yaml_path or Path(str(paths.get("yaml") or run_dir / "nav_map_latest.yaml"))).expanduser()
        map_pgm = (self.map_pgm_path or Path(str(paths.get("pgm") or run_dir / "nav_map_latest.pgm"))).expanduser()
        graph = (self.scene_graph_path or run_dir / "total_scene_graph_latest.json").expanduser()
        return map_yaml.resolve(), map_pgm.resolve(), graph.resolve(), nav_json.resolve()

    def source_signature(self) -> tuple[tuple[str, int, int], ...]:
        signature = []
        for path in self.source_paths()[:3]:
            stat = path.stat()
            signature.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
        return tuple(signature)

    def publish(self) -> dict[str, Any]:
        export_dir = self.export_dir.expanduser().resolve()
        revisions = export_dir / "revisions"
        revisions.mkdir(parents=True, exist_ok=True)
        map_yaml_source, map_pgm_source, graph_source, nav_json_source = self.source_paths()
        for source in (map_yaml_source, map_pgm_source, graph_source, nav_json_source):
            if not source.exists():
                raise FileNotFoundError(source)

        session_id = self._session_id()
        latest = _load_json(export_dir / "latest.json", {})
        previous_revision = int(latest.get("world_revision", 0)) if latest.get("map_session_id") == session_id else 0
        revision = previous_revision + 1
        revision_name = f"{_slug(session_id)}_r{revision:04d}"
        final_dir = revisions / revision_name
        while final_dir.exists():
            revision += 1
            revision_name = f"{_slug(session_id)}_r{revision:04d}"
            final_dir = revisions / revision_name
        temporary = revisions / f".{revision_name}.{os.getpid()}.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)

        source_map = yaml.safe_load(map_yaml_source.read_text(encoding="utf-8")) or {}
        source_width, source_height, source_image = _read_pgm(map_pgm_source)
        source_resolution = float(source_map["resolution"])
        source_origin = [float(value) for value in source_map["origin"]]
        active_rows, active_cols = np.where(source_image != 205)
        if active_rows.size:
            padding_px = max(0, int(math.ceil(float(self.map_crop_padding_m) / source_resolution)))
            row0 = max(0, int(active_rows.min()) - padding_px)
            row1 = min(source_height, int(active_rows.max()) + 1 + padding_px)
            col0 = max(0, int(active_cols.min()) - padding_px)
            col1 = min(source_width, int(active_cols.max()) + 1 + padding_px)
        else:
            row0, row1, col0, col1 = 0, source_height, 0, source_width
        cropped_image = source_image[row0:row1, col0:col1]
        cropped_origin = [
            source_origin[0] + col0 * source_resolution,
            source_origin[1] + (source_height - row1) * source_resolution,
            float(source_origin[2]) if len(source_origin) >= 3 else 0.0,
        ]
        map_payload = {
            "image": "map.pgm",
            "mode": source_map.get("mode", "trinary"),
            "resolution": source_resolution,
            "origin": cropped_origin,
            "negate": int(source_map.get("negate", 0)),
            "occupied_thresh": float(source_map.get("occupied_thresh", 0.65)),
            "free_thresh": float(source_map.get("free_thresh", 0.196)),
        }
        (temporary / "map.yaml").write_text(
            yaml.safe_dump(map_payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        if not cv2.imwrite(str(temporary / "map.pgm"), cropped_image):
            raise OSError(f"Failed to write cropped PGM: {temporary / 'map.pgm'}")

        source_graph = _load_json(graph_source)
        if not isinstance(source_graph, Mapping):
            raise ValueError(f"Expected scene graph JSON object: {graph_source}")
        registry_path = export_dir / "fqplanner_external_id_registry.json"
        registry = _load_registry(registry_path, session_id)
        normalized_graph, updated_registry = normalize_scene_graph(
            source_graph,
            registry,
            support_classes=self.support_classes,
        )
        normalized_graph["map_session_id"] = session_id
        normalized_graph["world_revision"] = revision
        (temporary / "total_scene_graph_latest.json").write_text(
            json.dumps(normalized_graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        source_pose = _load_json(nav_json_source, {})
        pose_payload = copy.deepcopy(source_pose) if isinstance(source_pose, Mapping) else {}
        source_pose_age_sec = max(0.0, time.time() - nav_json_source.stat().st_mtime)
        source_robot_xyt = pose_payload.get("robot_xyt")
        source_pose_valid = (
            isinstance(source_robot_xyt, Sequence)
            and not isinstance(source_robot_xyt, (str, bytes))
            and len(source_robot_xyt) >= 3
            and source_pose_age_sec <= float(self.pose_stale_after_sec)
            and pose_payload.get("pose_valid", True) is not False
        )
        pose_payload.update(
            {
                "frame_id": "map",
                "map_session_id": session_id,
                "world_revision": revision,
                "pose_valid": source_pose_valid,
                "robot_xyt": list(source_robot_xyt[:3]) if source_pose_valid else None,
                "source_file_age_sec": source_pose_age_sec,
                "updated_at": _now_iso(),
            }
        )
        (temporary / "nav_map_latest.json").write_text(
            json.dumps(pose_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        alignment = (
            pose_payload.get("semantic_alignment")
            if isinstance(pose_payload.get("semantic_alignment"), Mapping)
            else {}
        )
        map_frame_validated = (
            bool(self.map_frame_validated)
            if self.map_frame_validated is not None
            else bool(
                pose_payload.get("map_frame_validated") is True
                or alignment.get("physically_validated") is True
            )
        )
        previous_dynamic = _load_json(export_dir / DYNAMIC_OBSTACLE_FILE, {})
        dynamic_obstacles = build_dynamic_obstacle_snapshot(
            source_graph,
            previous=previous_dynamic if isinstance(previous_dynamic, Mapping) else None,
            stamp_sec=time.time(),
            frame_id="map",
            map_frame_validated=map_frame_validated,
            movable_classes=self.movable_classes,
            stale_after_sec=self.dynamic_obstacle_stale_after_sec,
            expire_after_sec=self.dynamic_obstacle_expire_after_sec,
        )
        dynamic_obstacles["map_session_id"] = session_id
        dynamic_obstacles["world_revision"] = revision
        (temporary / DYNAMIC_OBSTACLE_FILE).write_text(
            json.dumps(dynamic_obstacles, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        validation = validate_export(
            temporary / "map.yaml",
            temporary / "map.pgm",
            normalized_graph,
            spacing_m=self.validation_spacing_m,
            clearance_m=self.validation_clearance_m,
            min_distance_m=self.validation_min_distance_m,
            max_reach_m=self.validation_max_reach_m,
        )
        validation["map_session_id"] = session_id
        validation["world_revision"] = revision
        (temporary / "fqplanner_validation_latest.json").write_text(
            json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        fixtures = {
            str(node.get("class_name")): str(node.get("object_id"))
            for node in normalized_graph["nodes"].values()
            if isinstance(node, Mapping) and node.get("parent_id") == "floor_0"
        }
        mapping = {
            "fixtures": fixtures,
            "recommended_nav2_config": {
                "free_points": {
                    "spacing": self.validation_spacing_m,
                    "clearance": self.validation_clearance_m,
                },
                "waypoints": {
                    "min_dist": self.validation_min_distance_m,
                    "max_reach": self.validation_max_reach_m,
                    "fixtures": fixtures,
                },
            },
        }
        (temporary / "fqplanner_fixture_mapping.yaml").write_text(
            yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

        file_names = [*ROOT_FILES, "fqplanner_validation_latest.json", "fqplanner_fixture_mapping.yaml"]
        file_hashes = {name: _sha256(temporary / name) for name in file_names}
        manifest = {
            "schema_version": "g1_fqplanner_export_manifest/v1",
            "fqplanner_reference_commit": FQPLANNER_COMMIT,
            "map_session_id": session_id,
            "world_revision": revision,
            "created_at": _now_iso(),
            "revision_dir": f"revisions/{revision_name}",
            "source": {
                "run_dir": str(self.run_dir.expanduser().resolve()),
                "map_yaml": str(map_yaml_source),
                "map_pgm": str(map_pgm_source),
                "scene_graph": str(graph_source),
                "pose": str(nav_json_source),
            },
            "map_crop": {
                "source_size": [source_width, source_height],
                "pixel_rows": [row0, row1],
                "pixel_cols": [col0, col1],
                "padding_m": self.map_crop_padding_m,
            },
            "sha256": file_hashes,
            "ready_for_workpoint_generation": validation["ready_for_workpoint_generation"],
            "dynamic_obstacles_ready_for_navigation": dynamic_obstacles[
                "ready_for_navigation"
            ],
            "dynamic_obstacle_count": dynamic_obstacles["summary"][
                "navigation_active_count"
            ],
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        readme = self._readme(manifest, mapping, validation)
        (temporary / "README_FQPlanner_接入说明.txt").write_text(readme, encoding="utf-8")
        os.replace(temporary, final_dir)

        # Publish compatibility files one by one with atomic replacement.  The
        # HTTP compatibility server pins the world revision for sequential GETs.
        for name in (*ROOT_FILES, "manifest.json", "fqplanner_fixture_mapping.yaml", "fqplanner_validation_latest.json", "README_FQPlanner_接入说明.txt"):
            _atomic_copy(final_dir / name, export_dir / name)
        latest_payload = {
            "schema_version": "g1_fqplanner_latest/v1",
            "map_session_id": session_id,
            "world_revision": revision,
            "revision_dir": f"revisions/{revision_name}",
            "updated_at": _now_iso(),
        }
        _atomic_write_json(export_dir / "latest.json", latest_payload)
        _atomic_write_json(registry_path, updated_registry)
        return manifest

    def _readme(
        self,
        manifest: Mapping[str, Any],
        mapping: Mapping[str, Any],
        validation: Mapping[str, Any],
    ) -> str:
        fixtures = mapping.get("fixtures", {})
        fixture_lines = "\n".join(f"  {key}: {value}" for key, value in fixtures.items()) or "  (none)"
        proxy_ids = validation.get("fine_grained_proxy_position_ids", [])
        depth_ids = validation.get("fine_grained_depth_position_ids", [])
        hash_lines = "\n".join(
            f"  {name}: {digest}" for name, digest in manifest.get("sha256", {}).items()
        ) or "  (none)"
        return f"""FQPlanner DREAM 数据接入说明

数据服务: {self.advertised_base_url}
导航服务: {self.advertised_nav_url}  (由导航组维护，DREAM 不执行机器人运动)

FQPlanner serve_dream/config.yaml:
  exchange.mode: http
  exchange.base_url: {self.advertised_base_url}
  exchange.nav_url: {self.advertised_nav_url}

坐标约定:
  frame: map
  position: metres
  yaw: radians, counter-clockwise about +Z

会话与版本:
  map_session_id: {manifest['map_session_id']}
  world_revision: {manifest['world_revision']}
  created_at: {manifest['created_at']}
  ready_for_workpoint_generation: {str(validation['ready_for_workpoint_generation']).lower()}

文件 SHA256:
{hash_lines}

fixture 映射:
{fixture_lines}

建议参数:
  spacing: {self.validation_spacing_m}
  clearance: {self.validation_clearance_m}
  min_dist: {self.validation_min_distance_m}
  max_reach: {self.validation_max_reach_m}

细粒度坐标说明:
  depth_backprojection 表示由 RGB-D 和 SAM2 mask 反投影得到。
  parent_proxy_layout 仅表示父子关系，不适合精确操作。
  当前真实深度坐标对象: {', '.join(str(item) for item in depth_ids) if depth_ids else '(none)'}
  当前代理坐标对象: {', '.join(str(item) for item in proxy_ids) if proxy_ids else '(none)'}

FQPlanner 固定读取文件:
  map.yaml
  map.pgm
  total_scene_graph_latest.json
  nav_map_latest.json
  dynamic_obstacles_latest.json  (语义频率提示；局部避障仍须融合实时传感器)
"""


class _LeaseStore:
    def __init__(self, export_dir: Path, lease_seconds: float):
        self.export_dir = export_dir
        self.lease_seconds = float(lease_seconds)
        self._lock = threading.Lock()
        self._leases: dict[str, tuple[float, Path]] = {}

    def revision_for(self, client_key: str) -> Path:
        now = time.monotonic()
        with self._lock:
            current = self._leases.get(client_key)
            if current is not None and current[0] >= now and current[1].exists():
                return current[1]
            latest = _load_json(self.export_dir / "latest.json", {})
            relative = str(latest.get("revision_dir") or "")
            revision = (self.export_dir / relative).resolve()
            if not relative or not revision.is_dir() or self.export_dir not in revision.parents:
                raise FileNotFoundError("No published FQPlanner revision")
            self._leases[client_key] = (now + self.lease_seconds, revision)
            return revision


class FQPlannerCompatibilityHandler(BaseHTTPRequestHandler):
    server_version = "DREAM-FQPlanner/1.0"

    def _serve(self, include_body: bool) -> None:
        server = self.server
        assert isinstance(server, FQPlannerCompatibilityServer)
        requested = unquote(urlparse(self.path).path).lstrip("/")
        if requested == "health":
            payload = _load_json(server.export_dir / "manifest.json", {})
            content = json.dumps({"success": True, "manifest": payload}, ensure_ascii=False).encode("utf-8")
            self._reply(content, "application/json; charset=utf-8", include_body)
            return
        if requested == "":
            content = json.dumps({"files": list(ROOT_FILES), "health": "/health"}).encode("utf-8")
            self._reply(content, "application/json; charset=utf-8", include_body)
            return
        allowed = {
            *ROOT_FILES,
            "manifest.json",
            "latest.json",
            "fqplanner_fixture_mapping.yaml",
            "fqplanner_validation_latest.json",
            "README_FQPlanner_接入说明.txt",
        }
        if requested not in allowed:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            if requested in WORLD_FILES or requested in {
                DYNAMIC_OBSTACLE_FILE,
                "manifest.json",
                "fqplanner_fixture_mapping.yaml",
                "fqplanner_validation_latest.json",
                "README_FQPlanner_接入说明.txt",
            }:
                base = server.leases.revision_for(self.client_address[0])
            else:
                base = server.export_dir
            path = base / requested
            content = path.read_bytes()
        except (FileNotFoundError, OSError):
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "FQPlanner export is not ready")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix in {".json", ".yaml"}:
            content_type += "; charset=utf-8"
        self._reply(content, content_type, include_body)

    def _reply(self, content: bytes, content_type: str, include_body: bool) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if include_body:
            self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        self._serve(True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(False)

    def log_message(self, fmt: str, *args: Any) -> None:
        server = self.server
        if isinstance(server, FQPlannerCompatibilityServer) and server.access_log:
            print(f"[fqplanner-http] {self.address_string()} {fmt % args}")


class FQPlannerCompatibilityServer(ThreadingHTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        export_dir: Path,
        lease_seconds: float,
        access_log: bool,
    ):
        self.export_dir = export_dir.expanduser().resolve()
        self.leases = _LeaseStore(self.export_dir, lease_seconds)
        self.access_log = bool(access_log)
        super().__init__(address, FQPlannerCompatibilityHandler)


def create_compatibility_server(
    export_dir: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    lease_seconds: float = 5.0,
    access_log: bool = False,
) -> FQPlannerCompatibilityServer:
    return FQPlannerCompatibilityServer((host, int(port)), Path(export_dir), lease_seconds, access_log)
