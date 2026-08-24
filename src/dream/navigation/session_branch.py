"""Fail-closed reviewed-scene to transient-session navigation projection.

The reviewed DREAM scene lives in a persistent metric frame ``R`` while a
fresh FAST-LIO run owns a transient navigation frame ``N``.  RGB-D
relocalization estimates ``R_T_N``.  This module keeps the LiDAR map and robot
pose in ``N`` and projects only reviewed obstacles and inspection targets into
that frame.  Unknown LiDAR cells are never promoted to free space.

There are deliberately no ROS imports here.  Transport is implemented by a
separate adapter so the geometry and safety gates can be replay-tested without
creating a publisher.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import yaml

from dream.navigation.reviewed_viewpoints import (
    NAVIGATION_MAP_SCHEMA_VERSION,
    load_document,
)


def normalize_angle(value: float) -> float:
    return math.atan2(math.sin(float(value)), math.cos(float(value)))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load_json_object(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {resolved}")
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _pgm_bytes(image: np.ndarray) -> bytes:
    image = np.asarray(image, dtype=np.uint8)
    height, width = image.shape
    return f"P5\n{width} {height}\n255\n".encode("ascii") + image.tobytes()


@dataclass(frozen=True)
class PlanarTransform:
    """A planar ``target_T_source`` transform."""

    x: float
    y: float
    yaw: float

    @classmethod
    def from_matrix(cls, matrix: Sequence[Sequence[float]]) -> "PlanarTransform":
        value = np.asarray(matrix, dtype=np.float64).reshape((4, 4))
        if not np.isfinite(value).all():
            raise ValueError("relocalization transform contains non-finite values")
        yaw = math.atan2(float(value[1, 0]), float(value[0, 0]))
        return cls(float(value[0, 3]), float(value[1, 3]), yaw)

    def inverse(self) -> "PlanarTransform":
        cosine = math.cos(self.yaw)
        sine = math.sin(self.yaw)
        return PlanarTransform(
            -(cosine * self.x + sine * self.y),
            -(-sine * self.x + cosine * self.y),
            normalize_angle(-self.yaw),
        )

    def point(self, xy: Sequence[float]) -> tuple[float, float]:
        cosine = math.cos(self.yaw)
        sine = math.sin(self.yaw)
        x, y = float(xy[0]), float(xy[1])
        return (
            self.x + cosine * x - sine * y,
            self.y + sine * x + cosine * y,
        )

    def xyt(self, pose: Sequence[float]) -> list[float]:
        x, y = self.point(pose[:2])
        return [x, y, normalize_angle(self.yaw + float(pose[2]))]

    def as_matrix(self) -> list[list[float]]:
        cosine = math.cos(self.yaw)
        sine = math.sin(self.yaw)
        return [
            [cosine, -sine, 0.0, self.x],
            [sine, cosine, 0.0, self.y],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]


def load_committed_reviewed_from_session(
    path: str | Path,
) -> tuple[PlanarTransform, dict[str, Any]]:
    """Load a verified ``reviewed_T_session`` from either live/offline output."""

    payload = _load_json_object(path)
    state = str(payload.get("state") or "").strip().lower()
    matrix = payload.get("map_from_odom")
    confidence_source: Mapping[str, Any] = payload
    if matrix is None and isinstance(payload.get("result"), dict):
        result = payload["result"]
        # The standalone relocalizer has no live verification state.  Accept
        # it only when it explicitly reports ok; live operation requires the
        # mapper's committed state below.
        if result.get("ok") is True:
            matrix = result.get("transform")
            confidence_source = result
            state = state or "offline_verified"
    if matrix is None:
        raise ValueError("relocalization has no map_from_odom/verified transform")
    if state not in {"committed", "offline_verified"}:
        raise ValueError(f"relocalization is not committed: state={state or 'missing'}")
    transform = PlanarTransform.from_matrix(matrix)

    verify_history = payload.get("verify_history") or []
    successful = [
        item.get("evaluation") or {}
        for item in verify_history
        if isinstance(item, dict) and item.get("ok") is True
    ]
    fitness_values = [
        float(item["fitness"])
        for item in successful
        if item.get("fitness") is not None
    ]
    rmse_values = [
        float(item["inlier_rmse"])
        for item in successful
        if item.get("inlier_rmse") is not None
    ]
    if not fitness_values and confidence_source.get("fitness") is not None:
        fitness_values = [float(confidence_source["fitness"])]
    if not rmse_values and confidence_source.get("inlier_rmse") is not None:
        rmse_values = [float(confidence_source["inlier_rmse"])]
    confidence = min(fitness_values) if fitness_values else 0.0
    rmse = max(rmse_values) if rmse_values else float("inf")
    verification = {
        "state": state,
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "max_inlier_rmse_m": None if not math.isfinite(rmse) else float(rmse),
        "verify_successes": int(payload.get("verify_successes") or len(successful)),
        "source": str(Path(path).expanduser().resolve()),
    }
    return transform, verification


@dataclass
class SessionGrid:
    """ROS-map-convention occupancy backed by a top-left image."""

    image: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    source_yaml: Path
    source_pgm: Path

    @classmethod
    def load(cls, yaml_path: str | Path, pgm_path: str | Path = "") -> "SessionGrid":
        resolved_yaml = Path(yaml_path).expanduser().resolve()
        metadata = yaml.safe_load(resolved_yaml.read_text(encoding="utf-8")) or {}
        resolved_pgm = (
            Path(pgm_path).expanduser().resolve()
            if str(pgm_path).strip()
            else (resolved_yaml.parent / str(metadata["image"])).resolve()
        )
        image = cv2.imread(str(resolved_pgm), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(resolved_pgm)
        origin = metadata.get("origin") or [0.0, 0.0, 0.0]
        resolution = float(metadata.get("resolution") or 0.0)
        if resolution <= 0.0:
            raise ValueError("navigation map resolution must be positive")
        return cls(
            image=image,
            resolution=resolution,
            origin_x=float(origin[0]),
            origin_y=float(origin[1]),
            origin_yaw=float(origin[2]),
            source_yaml=resolved_yaml,
            source_pgm=resolved_pgm,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.image.shape[0]), int(self.image.shape[1])

    def world_to_rc(self, xy: Sequence[float]) -> tuple[int, int] | None:
        # Current FAST-LIO exports are axis-aligned.  Refuse a silently wrong
        # conversion if a future map introduces an origin rotation.
        if abs(normalize_angle(self.origin_yaw)) > 1.0e-5:
            raise ValueError("rotated OccupancyGrid origins are not supported")
        col = int(math.floor((float(xy[0]) - self.origin_x) / self.resolution))
        row_bottom = int(math.floor((float(xy[1]) - self.origin_y) / self.resolution))
        row = self.image.shape[0] - 1 - row_bottom
        if 0 <= row < self.image.shape[0] and 0 <= col < self.image.shape[1]:
            return row, col
        return None

    def rc_to_world(self, rc: Sequence[int]) -> tuple[float, float]:
        row, col = int(rc[0]), int(rc[1])
        return (
            self.origin_x + (col + 0.5) * self.resolution,
            self.origin_y
            + (self.image.shape[0] - 1 - row + 0.5) * self.resolution,
        )

    def ros_values(self) -> np.ndarray:
        values_top = np.full(self.image.shape, -1, dtype=np.int8)
        values_top[self.image >= 250] = 0
        values_top[self.image <= 50] = 100
        return np.flipud(values_top).reshape(-1)

    def bounds(self) -> list[float]:
        return [
            self.origin_x,
            self.origin_y,
            self.origin_x + self.image.shape[1] * self.resolution,
            self.origin_y + self.image.shape[0] * self.resolution,
        ]


def _manual_obb(obj: Mapping[str, Any]) -> tuple[list[float], list[float], float] | None:
    geometry = obj.get("geometry_stats") or {}
    review = geometry.get("manual_review") or {}
    center = review.get("center") or obj.get("center")
    size = review.get("size") or obj.get("bbox_extent")
    yaw_deg = review.get("yaw_deg")
    if not (
        isinstance(center, Sequence)
        and len(center) >= 2
        and isinstance(size, Sequence)
        and len(size) >= 2
    ):
        return None
    return (
        [float(center[0]), float(center[1])],
        [max(0.02, float(size[0])), max(0.02, float(size[1]))],
        math.radians(float(yaw_deg or 0.0)),
    )


def _obb_corners(
    center: Sequence[float], size: Sequence[float], yaw: float
) -> np.ndarray:
    half_x, half_y = float(size[0]) * 0.5, float(size[1]) * 0.5
    local = np.asarray(
        [[-half_x, -half_y], [half_x, -half_y], [half_x, half_y], [-half_x, half_y]],
        dtype=np.float64,
    )
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    return local @ rotation.T + np.asarray(center[:2], dtype=np.float64)


def _project_obb(
    obj: Mapping[str, Any], session_from_reviewed: PlanarTransform
) -> dict[str, Any] | None:
    manual = _manual_obb(obj)
    if manual is None:
        return None
    center_r, size, yaw_r = manual
    center_n = session_from_reviewed.point(center_r)
    yaw_n = normalize_angle(session_from_reviewed.yaw + yaw_r)
    return {
        "object_id": str(obj.get("object_id") or obj.get("persistent_id") or "object"),
        "class_name": str(obj.get("class_name") or "object").lower(),
        "reviewed_center_xy": center_r,
        "session_center_xy": [float(center_n[0]), float(center_n[1])],
        "size_xy_m": size,
        "reviewed_yaw_rad": yaw_r,
        "session_yaw_rad": yaw_n,
        "session_corners_xy": _obb_corners(center_n, size, yaw_n).astype(float).tolist(),
    }


def _load_scene_objects(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    record = (bundle.get("artifacts") or {}).get("scene_objects_json") or {}
    path = Path(str(record.get("path") or "")).expanduser().resolve()
    payload = _load_json_object(path)
    values = payload.get("objects") or []
    return [dict(item) for item in values if isinstance(item, dict)]


def _draw_world_polygon(
    mask: np.ndarray, grid: SessionGrid, vertices: Sequence[Sequence[float]], value: int
) -> bool:
    pixels: list[list[int]] = []
    for xy in vertices:
        rc = grid.world_to_rc(xy)
        if rc is None:
            # Clip through OpenCV only after conversion.  Coordinates outside
            # the grid are still expressible in pixel space.
            col = int(round((float(xy[0]) - grid.origin_x) / grid.resolution))
            row = int(round(grid.image.shape[0] - 1 - (float(xy[1]) - grid.origin_y) / grid.resolution))
        else:
            row, col = rc
        pixels.append([col, row])
    if len(pixels) < 3:
        return False
    cv2.fillPoly(mask, [np.asarray(pixels, dtype=np.int32)], int(value))
    return True


def _connected_component(free: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    count, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    del count
    label = int(labels[start])
    return labels == label if label > 0 else np.zeros_like(free, dtype=bool)


def _dijkstra_path(
    free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> tuple[list[tuple[int, int]], float] | None:
    if not free[start] or not free[goal]:
        return None
    height, width = free.shape
    queue: list[tuple[float, int, int]] = [(0.0, start[0], start[1])]
    distance = np.full((height, width), np.inf, dtype=np.float64)
    distance[start] = 0.0
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    while queue:
        cost, row, col = heapq.heappop(queue)
        if cost != float(distance[row, col]):
            continue
        if (row, col) == goal:
            path = [(row, col)]
            while path[-1] != start:
                path.append(previous[path[-1]])
            path.reverse()
            return path, cost
        for dr, dc, step in (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        ):
            nr, nc = row + dr, col + dc
            if not (0 <= nr < height and 0 <= nc < width) or not free[nr, nc]:
                continue
            candidate = cost + step
            if candidate + 1.0e-9 < distance[nr, nc]:
                distance[nr, nc] = candidate
                previous[(nr, nc)] = (row, col)
                heapq.heappush(queue, (candidate, nr, nc))
    return None


def _distance_to_obb(
    points: np.ndarray, center: Sequence[float], size: Sequence[float], yaw: float
) -> np.ndarray:
    delta = points - np.asarray(center[:2], dtype=np.float64).reshape((1, 2))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    local_x = cosine * delta[:, 0] + sine * delta[:, 1]
    local_y = -sine * delta[:, 0] + cosine * delta[:, 1]
    dx = np.maximum(np.abs(local_x) - float(size[0]) * 0.5, 0.0)
    dy = np.maximum(np.abs(local_y) - float(size[1]) * 0.5, 0.0)
    return np.hypot(dx, dy)


def _angle_separation(a: float, b: float) -> float:
    return abs(normalize_angle(a - b))


def _select_viewpoints(
    *,
    grid: SessionGrid,
    reachable: np.ndarray,
    start_rc: tuple[int, int],
    target: Mapping[str, Any],
    required_views: int,
    min_standoff_m: float,
    max_standoff_m: float,
    minimum_separation_deg: float,
) -> tuple[list[dict[str, Any]], str]:
    cells = np.argwhere(reachable)
    if cells.size == 0:
        return [], "robot_free_component_empty"
    points = np.asarray([grid.rc_to_world(rc) for rc in cells], dtype=np.float64)
    center = target["session_center_xy"]
    size = target["size_xy_m"]
    yaw = float(target["session_yaw_rad"])
    clearance = _distance_to_obb(points, center, size, yaw)
    valid = (clearance >= float(min_standoff_m)) & (clearance <= float(max_standoff_m))
    candidate_indices = np.flatnonzero(valid)
    if candidate_indices.size == 0:
        return [], "no_known_reachable_free_standoff_cell"
    start_xy = np.asarray(grid.rc_to_world(start_rc), dtype=np.float64)
    candidates: list[dict[str, Any]] = []
    for index in candidate_indices:
        point = points[int(index)]
        angle = math.atan2(float(point[1] - center[1]), float(point[0] - center[0]))
        travel = float(np.linalg.norm(point - start_xy))
        standoff_error = abs(float(clearance[int(index)]) - 0.5 * (min_standoff_m + max_standoff_m))
        candidates.append(
            {
                "rc": (int(cells[int(index), 0]), int(cells[int(index), 1])),
                "xy": [float(point[0]), float(point[1])],
                "angle": angle,
                "score": travel + 2.0 * standoff_error,
                "clearance_m": float(clearance[int(index)]),
            }
        )
    candidates.sort(key=lambda item: float(item["score"]))
    selected: list[dict[str, Any]] = []
    minimum_separation = math.radians(float(minimum_separation_deg))
    for candidate in candidates:
        if any(
            _angle_separation(float(candidate["angle"]), float(item["angle"]))
            < minimum_separation
            for item in selected
        ):
            continue
        path_result = _dijkstra_path(reachable, start_rc, candidate["rc"])
        if path_result is None:
            continue
        path, length_cells = path_result
        candidate["path_length_m"] = float(length_cells * grid.resolution)
        candidate["path_cell_count"] = len(path)
        selected.append(candidate)
        if len(selected) >= max(1, int(required_views)):
            break
    if len(selected) < max(1, int(required_views)):
        return selected, "insufficient_angularly_separated_reachable_views"
    return selected, "ok"


def _parse_keepouts(path: str | Path) -> tuple[list[list[list[float]]], dict[str, Any]]:
    if not str(path).strip():
        return [], {"source": None, "reviewed": False, "reason": "keepout_file_missing"}
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        return [], {"source": str(resolved), "reviewed": False, "reason": "keepout_file_missing"}
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    polygons = payload.get("polygons_reviewed_map") or []
    valid = [
        [[float(x), float(y)] for x, y in polygon]
        for polygon in polygons
        if isinstance(polygon, list) and len(polygon) >= 3
    ]
    reviewed = bool(payload.get("operator_reviewed"))
    return valid, {
        "source": str(resolved),
        "reviewed": reviewed,
        "reason": "ok" if reviewed else "keepouts_not_operator_reviewed",
        "polygon_count": len(valid),
    }


def build_session_navigation_contract(
    *,
    bundle_path: str | Path,
    lidar_yaml_path: str | Path,
    lidar_pgm_path: str | Path,
    lidar_metadata_path: str | Path,
    relocalization_path: str | Path,
    output_dir: str | Path,
    session_id: str,
    keepouts_path: str | Path = "",
    reviewed_viewpoints_path: str | Path = "",
    object_order: Sequence[str] = ("table_1", "table_2"),
    object_view_counts: Mapping[str, int] | None = None,
    overlay_classes: Iterable[str] = ("table", "chair", "cabinet", "television", "fan"),
    robot_radius_m: float = 0.50,
    min_standoff_m: float = 0.75,
    max_standoff_m: float = 1.40,
    minimum_view_separation_deg: float = 55.0,
    require_reviewed_keepouts: bool = True,
    maximum_snapshot_age_sec: float = 3.0,
    maximum_source_pose_age_sec: float = 0.50,
) -> dict[str, Any]:
    """Build one immutable shadow snapshot and its ordered inspection queue."""

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = _load_json_object(bundle_path)
    lidar_metadata_resolved = Path(lidar_metadata_path).expanduser().resolve()
    lidar_metadata = _load_json_object(lidar_metadata_resolved)
    grid = SessionGrid.load(lidar_yaml_path, lidar_pgm_path)
    reviewed_from_session, relocalization = load_committed_reviewed_from_session(
        relocalization_path
    )
    session_from_reviewed = reviewed_from_session.inverse()
    synthetic_fixture = lidar_metadata.get("synthetic") is True
    snapshot_age_sec = max(
        0.0, time.time() - lidar_metadata_resolved.stat().st_mtime
    )
    source_pose_age = lidar_metadata.get("pose_age_sec")
    map_updated_age_sec: float | None = None
    map_updated_at = str(lidar_metadata.get("map_updated_at") or "").strip()
    if map_updated_at:
        try:
            parsed = datetime.fromisoformat(map_updated_at)
            if parsed.tzinfo is None:
                raise ValueError("timezone missing")
            map_updated_age_sec = time.time() - parsed.timestamp()
        except ValueError as exc:
            if not synthetic_fixture:
                raise ValueError(
                    f"LiDAR session metadata has invalid map_updated_at={map_updated_at!r}"
                ) from exc
    freshness = {
        "synthetic_fixture_exempt": synthetic_fixture,
        "local_snapshot_age_sec": snapshot_age_sec,
        "maximum_snapshot_age_sec": float(maximum_snapshot_age_sec),
        "source_pose_age_sec": source_pose_age,
        "maximum_source_pose_age_sec": float(maximum_source_pose_age_sec),
        "map_updated_age_sec": map_updated_age_sec,
        "map_geometry_changed_age_sec": map_updated_age_sec,
        "map_geometry_timestamp_is_liveness_authority": False,
    }
    if not synthetic_fixture:
        if snapshot_age_sec > float(maximum_snapshot_age_sec):
            raise ValueError(
                f"LiDAR session snapshot is stale ({snapshot_age_sec:.3f}s)"
            )
        if source_pose_age is None or not math.isfinite(float(source_pose_age)):
            raise ValueError("LiDAR session metadata has no finite pose_age_sec")
        if not 0.0 <= float(source_pose_age) <= float(maximum_source_pose_age_sec):
            raise ValueError(
                f"LiDAR session source pose is stale ({float(source_pose_age):.3f}s)"
            )
        # ``map_updated_at`` is the last geometry change, not the exporter
        # heartbeat.  A stationary robot can keep a fresh 2 Hz pose and a
        # coherently mirrored map while this value legitimately remains
        # unchanged for minutes.  Fresh local metadata plus a fresh source
        # pose are the liveness authority; retain geometry age for diagnostics
        # without terminating a stationary inspection session.
    freshness["ok"] = True
    if lidar_metadata.get("pose_valid") is not True:
        raise ValueError(
            "LiDAR session pose is invalid: "
            + str(lidar_metadata.get("pose_validation_reason") or "unknown")
        )
    robot_xyt = lidar_metadata.get("robot_xyt")
    if not isinstance(robot_xyt, list) or len(robot_xyt) < 3:
        raise ValueError("LiDAR session metadata has no robot_xyt")
    robot_xyt = [float(value) for value in robot_xyt[:3]]

    original_image = grid.image.copy()
    combined_image = original_image.copy()
    projected_objects: list[dict[str, Any]] = []
    overlay_set = {str(value).strip().lower() for value in overlay_classes}
    scene_objects = _load_scene_objects(bundle)
    by_id = {
        str(item.get("object_id") or item.get("persistent_id") or ""): item
        for item in scene_objects
    }
    for obj in scene_objects:
        projected = _project_obb(obj, session_from_reviewed)
        if projected is None:
            continue
        projected_objects.append(projected)
        if projected["class_name"] in overlay_set:
            _draw_world_polygon(
                combined_image,
                grid,
                projected["session_corners_xy"],
                0,
            )

    keepout_polygons_r, keepout_status = _parse_keepouts(keepouts_path)
    projected_keepouts: list[list[list[float]]] = []
    for polygon in keepout_polygons_r:
        projected = [list(session_from_reviewed.point(point)) for point in polygon]
        projected_keepouts.append(projected)
        _draw_world_polygon(combined_image, grid, projected, 0)

    known_free = combined_image >= 250
    obstacle_or_unknown = ~known_free
    clearance_cells = max(1, int(math.ceil(float(robot_radius_m) / grid.resolution)))
    distance_pixels = cv2.distanceTransform(
        (~obstacle_or_unknown).astype(np.uint8), cv2.DIST_L2, 5
    )
    safe_free = known_free & (distance_pixels >= float(clearance_cells))
    robot_rc = grid.world_to_rc(robot_xyt[:2])
    start_ready = robot_rc is not None and bool(safe_free[robot_rc])
    reachable = (
        _connected_component(safe_free, robot_rc)
        if start_ready and robot_rc is not None
        else np.zeros_like(safe_free, dtype=bool)
    )

    counts = {"table_1": 1, "table_2": 1}
    counts.update({str(key): int(value) for key, value in (object_view_counts or {}).items()})
    fixed_viewpoints: Mapping[str, Any] | None = None
    fixed_viewpoints_source: str | None = None
    fixed_viewpoints_frame = "reviewed_map"
    fixed_navigation_map_contract: Mapping[str, Any] | None = None
    if str(reviewed_viewpoints_path).strip():
        fixed_viewpoints_resolved, fixed_viewpoint_document = load_document(
            reviewed_viewpoints_path,
            bundle=bundle,
            required_counts={
                str(object_id): max(1, int(counts.get(str(object_id), 1)))
                for object_id in object_order
            },
            require_operator_reviewed=True,
        )
        fixed_viewpoints = fixed_viewpoint_document.get("viewpoints") or {}
        fixed_viewpoints_source = str(fixed_viewpoints_resolved)
        if fixed_viewpoint_document.get("schema_version") == NAVIGATION_MAP_SCHEMA_VERSION:
            fixed_viewpoints_frame = "navigation_map"
            fixed_navigation_map_contract = (
                fixed_viewpoint_document.get("navigation_map") or {}
            )
    queue: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for task_sequence, object_id in enumerate(object_order, start=1):
        obj = by_id.get(str(object_id))
        if obj is None:
            blocked.append({"object_id": str(object_id), "reason": "reviewed_object_missing"})
            continue
        projected = _project_obb(obj, session_from_reviewed)
        assert projected is not None
        center_in_map = grid.world_to_rc(projected["session_center_xy"]) is not None
        if not center_in_map:
            blocked.append(
                {
                    "object_id": str(object_id),
                    "reason": "target_outside_current_session_map",
                    "session_center_xy": projected["session_center_xy"],
                }
            )
            continue
        if not start_ready or robot_rc is None:
            blocked.append(
                {
                    "object_id": str(object_id),
                    "reason": "robot_not_in_inflated_known_free_space",
                    "robot_xyt": robot_xyt,
                }
            )
            continue
        required_views = max(1, int(counts.get(str(object_id), 1)))
        if fixed_viewpoints is not None:
            views = []
            reason = "ok"
            reviewed_items = fixed_viewpoints.get(str(object_id)) or []
            for reviewed_item in reviewed_items:
                if fixed_viewpoints_frame == "navigation_map":
                    goal_n = [
                        float(value)
                        for value in reviewed_item["navigation_goal_xyt"]
                    ]
                    goal_r = reviewed_from_session.xyt(goal_n)
                else:
                    goal_r = [
                        float(value)
                        for value in reviewed_item["reviewed_goal_xyt"]
                    ]
                    goal_n = session_from_reviewed.xyt(goal_r)
                goal_rc = grid.world_to_rc(goal_n[:2])
                if goal_rc is None:
                    reason = "operator_reviewed_viewpoint_outside_current_session_map"
                    continue
                if not bool(safe_free[goal_rc]):
                    reason = "operator_reviewed_viewpoint_not_in_inflated_known_free_space"
                    continue
                if not bool(reachable[goal_rc]):
                    reason = "operator_reviewed_viewpoint_not_reachable_from_current_pose"
                    continue
                path_result = _dijkstra_path(reachable, robot_rc, goal_rc)
                if path_result is None:
                    reason = "operator_reviewed_viewpoint_has_no_known_free_route"
                    continue
                path, length_cells = path_result
                views.append(
                    {
                        "rc": goal_rc,
                        "xy": goal_n[:2],
                        "fixed_goal_xyt": goal_n,
                        "reviewed_goal_xyt": goal_r,
                        "viewpoint_id": str(reviewed_item["viewpoint_id"]),
                        "source": "operator_reviewed_fixed_pose",
                        "path_length_m": float(length_cells * grid.resolution),
                        "path_cell_count": len(path),
                    }
                )
        else:
            views, reason = _select_viewpoints(
                grid=grid,
                reachable=reachable,
                start_rc=robot_rc,
                target=projected,
                required_views=required_views,
                min_standoff_m=float(min_standoff_m),
                max_standoff_m=float(max_standoff_m),
                minimum_separation_deg=float(minimum_view_separation_deg),
            )
        if len(views) < required_views:
            blocked.append(
                {
                    "object_id": str(object_id),
                    "reason": reason,
                    "required_view_count": required_views,
                    "available_view_count": len(views),
                    "session_center_xy": projected["session_center_xy"],
                }
            )
            continue
        for view_index, view in enumerate(views, start=1):
            if "fixed_goal_xyt" in view:
                goal_n = [float(value) for value in view["fixed_goal_xyt"]]
                goal_r = [float(value) for value in view["reviewed_goal_xyt"]]
                viewpoint_id = str(view["viewpoint_id"])
                viewpoint_source = "operator_reviewed_fixed_pose"
            else:
                gx, gy = view["xy"]
                yaw = math.atan2(
                    float(projected["session_center_xy"][1]) - gy,
                    float(projected["session_center_xy"][0]) - gx,
                )
                goal_n = [gx, gy, normalize_angle(yaw)]
                goal_r = reviewed_from_session.xyt(goal_n)
                viewpoint_id = f"{object_id}::session_view_{view_index:02d}"
                viewpoint_source = "automatic_known_free_search"
            queue.append(
                {
                    "task_id": f"inspect_{object_id}",
                    "task_sequence": task_sequence,
                    "object_id": str(object_id),
                    "class_name": str(obj.get("class_name") or "table"),
                    "viewpoint_id": viewpoint_id,
                    "viewpoint_source": viewpoint_source,
                    "fixed_orientation": viewpoint_source == "operator_reviewed_fixed_pose",
                    "view_index": view_index,
                    "required_view_count": required_views,
                    "multiview_inspection": {
                        "schema_version": "dream/multiview-inspection-view/v1",
                        "viewpoint_id": viewpoint_id,
                        "view_index": view_index - 1,
                        "required_view_count": required_views,
                        "required_combined_coverage": 1.0,
                        "planned_combined_coverage": 1.0,
                        "surface_sample_count": required_views,
                        "visible_surface_indices": [view_index - 1],
                        "partial_view": required_views > 1,
                        "per_view_surface_coverage": 1.0 / required_views,
                        "fusion_policy": "map_frame_rgbd_cluster_then_persistent_id",
                        "coverage_semantics": "angular_sector_proxy_until_live_camera_visibility_recheck",
                    },
                    "goal_xyt": goal_n,
                    "goal_frame_id": "map",
                    "goal_frame_semantics": "transient_fast_lio_session_N",
                    "reviewed_goal_xyt": goal_r,
                    "path_length_m": float(view["path_length_m"]),
                    "path_cell_count": int(view["path_cell_count"]),
                    "known_free_route_verified": True,
                    "dispatch_ready": False,
                    "dispatch_state": "shadow_would_send",
                }
            )

    # Preserve unknown cells exactly.  Semantic overlays and keepouts may only
    # add occupied evidence, never manufacture traversable floor.
    unknown_promoted = int(
        np.count_nonzero((original_image == 205) & (combined_image >= 250))
    )
    if unknown_promoted:
        raise AssertionError("semantic overlay promoted unknown LiDAR cells to free")
    free_cells = int(np.count_nonzero(combined_image >= 250))
    unknown_cells = int(np.count_nonzero(combined_image == 205))
    occupied_cells = int(combined_image.size - free_cells - unknown_cells)
    content_sha = _sha256_bytes(_pgm_bytes(combined_image))
    fixed_navigation_map_digest_matches = True
    if fixed_navigation_map_contract is not None:
        expected_digest = str(
            fixed_navigation_map_contract.get("content_sha256") or ""
        )
        fixed_navigation_map_digest_matches = expected_digest == content_sha
        if not fixed_navigation_map_digest_matches:
            blocked.append(
                {
                    "object_id": "navigation_map_contract",
                    "reason": "operator_viewpoints_bound_to_different_navigation_map",
                    "expected_content_sha256": expected_digest,
                    "actual_content_sha256": content_sha,
                }
            )
    transform_sha = _sha256_bytes(
        json.dumps(reviewed_from_session.as_matrix(), separators=(",", ":")).encode("utf-8")
    )
    clean_session_id = str(session_id).strip()
    if not clean_session_id:
        raise ValueError("a stable non-empty session_id is required")
    # The navigation map is an immutable mission snapshot.  Include the
    # raster digest in its identity so a gateway can never mistake a later
    # FAST-LIO export for the map on which the ordered inspection routes were
    # verified.
    map_id = f"dream-session-{clean_session_id}-{content_sha[:12]}"
    localization_session_id = f"{map_id}-loc-{transform_sha[:12]}"
    keepout_gate = bool(keepout_status.get("reviewed")) or not require_reviewed_keepouts
    confidence_gate = float(relocalization["confidence"]) >= 0.70
    queue_gate = (
        bool(queue)
        and not blocked
        and fixed_navigation_map_digest_matches
    )
    ready_for_live_dispatch = bool(
        start_ready and keepout_gate and confidence_gate and queue_gate
    )
    for item in queue:
        item["dispatch_ready"] = ready_for_live_dispatch
        item["dispatch_state"] = (
            "eligible_for_separately_armed_live_api"
            if ready_for_live_dispatch
            else "shadow_blocked_by_session_gate"
        )

    output_pgm = output / "session_navigation_map.pgm"
    output_yaml = output / "session_navigation_map.yaml"
    output_json = output / "session_navigation_map.json"
    output_pgm.write_bytes(_pgm_bytes(combined_image))
    output_yaml.write_text(
        yaml.safe_dump(
            {
                "image": output_pgm.name,
                "mode": "trinary",
                "resolution": grid.resolution,
                "origin": [grid.origin_x, grid.origin_y, grid.origin_yaw],
                "negate": 0,
                "occupied_thresh": 0.65,
                "free_thresh": 0.196,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    map_payload = {
        "schema_version": "dream/reviewed-session-navigation-map/v1",
        "map_id": map_id,
        "frame_id": "map",
        "frame_semantics": "transient_fast_lio_session_N_not_reviewed_map_R",
        "content_sha256": content_sha,
        "width": int(combined_image.shape[1]),
        "height": int(combined_image.shape[0]),
        "resolution_m": grid.resolution,
        "origin": [grid.origin_x, grid.origin_y, grid.origin_yaw],
        "bounds_xyxy_m": grid.bounds(),
        "counts": {
            "free": free_cells,
            "unknown": unknown_cells,
            "occupied": occupied_cells,
        },
        "unknown_remains_blocked": True,
        "unknown_promoted_to_free_cells": unknown_promoted,
        "semantic_overlay_policy": "occupied_only_never_free",
        "robot_xyt": robot_xyt,
        "robot_in_inflated_known_free": bool(start_ready),
        "projected_object_count": len(projected_objects),
        "keepouts": {**keepout_status, "projected_polygons_session": projected_keepouts},
        "paths": {
            "pgm": str(output_pgm),
            "yaml": str(output_yaml),
            "json": str(output_json),
        },
        "source": {
            "pgm": str(grid.source_pgm),
            "yaml": str(grid.source_yaml),
            "metadata": str(Path(lidar_metadata_path).expanduser().resolve()),
        },
        "source_freshness": freshness,
    }
    _atomic_json(output_json, map_payload)

    queue_payload = {
        "schema_version": "dream/reviewed-session-inspection-queue/v1",
        "map_id": map_id,
        "localization_session_id": localization_session_id,
        "object_order": [str(value) for value in object_order],
        "selected": queue[0] if queue else None,
        "queue": queue,
        "blocked_objects": blocked,
        "ready_for_live_dispatch": ready_for_live_dispatch,
        "dispatch_enabled_by_this_build": False,
        "reason": (
            "ready_for_separately_armed_live_api"
            if ready_for_live_dispatch
            else "session_navigation_gate_blocked"
        ),
    }
    _atomic_json(output / "inspection_navigation_queue_latest.json", queue_payload)
    gates = {
        "relocalization_committed": True,
        "relocalization_confidence_at_least_0_70": confidence_gate,
        "robot_in_inflated_known_free": bool(start_ready),
        "all_ordered_targets_have_routes": queue_gate,
        "reviewed_glass_keepouts": keepout_gate,
        "unknown_never_promoted_to_free": unknown_promoted == 0,
        "source_snapshot_fresh": bool(freshness["ok"]),
        "operator_reviewed_fixed_viewpoints": (
            fixed_viewpoints is not None if fixed_viewpoints_source else True
        ),
        "fixed_viewpoints_navigation_map_matches": fixed_navigation_map_digest_matches,
    }
    contract = {
        "schema_version": "dream/perception-navigation-session-contract/v1",
        "ok": bool(all(gates.values())),
        "transport_mode": "contract_only_shadow",
        "motion_command_published": False,
        "direct_g1_connection": False,
        "navigation_host_modified": False,
        "map_id": map_id,
        "localization_session_id": localization_session_id,
        "navigation_frame_id": "map",
        "navigation_frame_semantics": "transient_fast_lio_session_N",
        "reviewed_frame_id": str(bundle.get("frame_id") or "map"),
        "reviewed_T_session": reviewed_from_session.as_matrix(),
        "session_T_reviewed": session_from_reviewed.as_matrix(),
        "relocalization": relocalization,
        "pose_covariance": {
            "x_variance": min(0.04, max(0.0025, float(relocalization.get("max_inlier_rmse_m") or 0.20) ** 2)),
            "y_variance": min(0.04, max(0.0025, float(relocalization.get("max_inlier_rmse_m") or 0.20) ** 2)),
            "yaw_variance": math.radians(5.0) ** 2,
        },
        "confidence": float(relocalization["confidence"]),
        "map": map_payload,
        "inspection_queue": queue_payload,
        "reviewed_inspection_viewpoints": {
            "mode": (
                "operator_reviewed_navigation_map_fixed_pose"
                if fixed_viewpoints is not None
                and fixed_viewpoints_frame == "navigation_map"
                else "operator_reviewed_fixed_pose"
                if fixed_viewpoints is not None
                else "automatic_known_free_search"
            ),
            "source": fixed_viewpoints_source,
            "coordinate_frame": fixed_viewpoints_frame,
            "navigation_map": (
                dict(fixed_navigation_map_contract)
                if fixed_navigation_map_contract is not None
                else None
            ),
        },
        "gates": gates,
        "official_api_topics": {
            "map_id": "/perception_navigation/map_id",
            "map": "/perception_navigation/map",
            "localization_session_id": "/perception_navigation/localization_session_id",
            "pose": "/perception_navigation/pose",
            "confidence": "/perception_navigation/confidence",
            "heartbeat": "/perception_navigation/heartbeat",
            "goal": "/perception_navigation/goal",
            "cancel": "/perception_navigation/cancel",
            "ready": "/perception_navigation/ready",
            "status": "/perception_navigation/status",
            "goal_reached": "/perception_navigation/goal_reached",
        },
        "forbidden_publish_topics": [
            "/cmd_vel",
            "/g1pilot/cmd_vel",
            "/g1pilot/goal",
            "/g1pilot/cancel",
            "/g1pilot/auto_enable",
            "/g1pilot/emergency_stop",
        ],
        "safe_test_endpoint": "official gateway plus planner only in isolated ROS_DOMAIN_ID; nav2point/Token/SONIC omitted",
    }
    _atomic_json(output / "perception_navigation_contract.json", contract)
    _atomic_json(
        output / "would_send_latest.json",
        {
            "schema_version": "dream/reviewed-session-navigation-would-send/v1",
            "motion_command_published": False,
            "messages": [
                "map_id",
                "map",
                "localization_session_id",
                "pose",
                "confidence",
                "heartbeat",
            ]
            + (["goal"] if queue else []),
            "selected_goal": queue_payload["selected"],
            "blocked_objects": blocked,
            "live_dispatch_gate": gates,
        },
    )
    return contract


__all__ = [
    "PlanarTransform",
    "SessionGrid",
    "build_session_navigation_contract",
    "load_committed_reviewed_from_session",
    "normalize_angle",
]
