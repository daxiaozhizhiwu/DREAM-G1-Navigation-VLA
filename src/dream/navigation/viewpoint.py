from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


# Exploration RGB-D uses one fixed calibrated pitch, whereas nearby horizontal
# supports need a target-aware inspection pitch.  Keep this small default set
# deliberately explicit: other horizontal classes retain the calibrated pose
# until their framing has been validated scene-by-scene.
DEFAULT_INSPECTION_SUPPORT_FOCUS_CLASSES = ("bed", "nightstand")
DEFAULT_INSPECTION_SUPPORT_FOCUS_HEIGHT_OFFSETS_M = {"nightstand": 0.08}


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    intrinsics: np.ndarray
    t_base_camera: np.ndarray
    min_depth_m: float = 0.25
    max_depth_m: float = 5.0
    image_margin_ratio: float = 0.10


@dataclass(frozen=True)
class OccupancyMap:
    image: np.ndarray
    resolution: float
    origin_xyt: tuple[float, float, float]
    clearance_m: np.ndarray

    def world_to_pixel(self, x: float, y: float) -> tuple[int, int] | None:
        ox, oy, yaw = self.origin_xyt
        dx, dy = float(x) - ox, float(y) - oy
        cosine, sine = math.cos(yaw), math.sin(yaw)
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        col = int(math.floor(local_x / self.resolution))
        map_row = int(math.floor(local_y / self.resolution))
        row = self.image.shape[0] - 1 - map_row
        if row < 0 or col < 0 or row >= self.image.shape[0] or col >= self.image.shape[1]:
            return None
        return row, col

    def free_clearance(self, x: float, y: float) -> float | None:
        pixel = self.world_to_pixel(x, y)
        if pixel is None or int(self.image[pixel]) < 250:
            return None
        return float(self.clearance_m[pixel])


def load_occupancy_map(yaml_path: str | Path) -> OccupancyMap:
    path = Path(yaml_path).expanduser().resolve()
    metadata = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    image_path = Path(str(metadata["image"]))
    if not image_path.is_absolute():
        image_path = path.parent / image_path
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(image_path)
    resolution = float(metadata["resolution"])
    origin = list(metadata.get("origin") or [0.0, 0.0, 0.0])
    while len(origin) < 3:
        origin.append(0.0)
    free = image >= 250
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * resolution
    return OccupancyMap(image, resolution, (float(origin[0]), float(origin[1]), float(origin[2])), clearance)


def camera_from_config(path: str | Path) -> CameraModel:
    payload = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    if payload.get("calibrated") is not True:
        raise ValueError("camera configuration is not marked calibrated=true")
    return CameraModel(
        width=int(payload["image_width"]),
        height=int(payload["image_height"]),
        intrinsics=np.asarray(payload["K"], dtype=np.float64).reshape((3, 3)),
        t_base_camera=np.asarray(payload["T_base_camera"], dtype=np.float64).reshape((4, 4)),
        min_depth_m=float(payload.get("min_depth_m", 0.25)),
        max_depth_m=float(payload.get("max_depth_m", 5.0)),
        image_margin_ratio=float(payload.get("image_margin_ratio", 0.10)),
    )


def fixture_from_graph(path: str | Path, fixture_id: str) -> dict[str, Any]:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    nodes = payload.get("nodes") if isinstance(payload, dict) else None
    if isinstance(nodes, dict) and fixture_id in nodes:
        return dict(nodes[fixture_id])
    objects = payload.get("objects") if isinstance(payload, dict) else payload
    if isinstance(objects, list):
        for obj in objects:
            if str(obj.get("node_id") or obj.get("object_id") or obj.get("id")) == fixture_id:
                return dict(obj)
    raise KeyError(f"fixture not found: {fixture_id}")


def fixture_bounds(fixture: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    minimum = fixture.get("bbox_min")
    maximum = fixture.get("bbox_max")
    if not (isinstance(minimum, list) and isinstance(maximum, list) and len(minimum) >= 3 and len(maximum) >= 3):
        raise ValueError("fixture requires bbox_min and bbox_max in map frame")
    lower = np.asarray(minimum[:3], dtype=np.float64)
    upper = np.asarray(maximum[:3], dtype=np.float64)
    if not np.all(upper > lower):
        raise ValueError("fixture bounding box is invalid")
    return lower, upper


def tabletop_samples(lower: np.ndarray, upper: np.ndarray, grid_size: int = 11) -> np.ndarray:
    xs = np.linspace(lower[0], upper[0], max(2, int(grid_size)))
    ys = np.linspace(lower[1], upper[1], max(2, int(grid_size)))
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, upper[2])
    return np.column_stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)))


def circular_tabletop_samples(
    center_xy: Sequence[float], radius_m: float, surface_z_m: float, grid_size: int = 21
) -> np.ndarray:
    radius = float(radius_m)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("circular tabletop radius must be positive")
    center = np.asarray(center_xy, dtype=np.float64)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("circular tabletop center must contain two finite values")
    values = np.linspace(-radius, radius, max(3, int(grid_size)))
    xx, yy = np.meshgrid(values, values)
    inside = xx * xx + yy * yy <= radius * radius + 1.0e-9
    return np.column_stack(
        (
            center[0] + xx[inside],
            center[1] + yy[inside],
            np.full(int(np.count_nonzero(inside)), float(surface_z_m)),
        )
    )


def is_horizontal_support_class(class_name: str) -> bool:
    normalized = " ".join(str(class_name).strip().lower().replace("_", " ").split())
    if normalized in {
        "countertop",
        "shelf",
        "bed",
        "stand",
        "nightstand",
        "cabinet",
        "dresser",
    }:
        return True
    support_tokens = {"table", "desk", "counter"}
    return bool(support_tokens.intersection(normalized.split()))


def _canonical_fixture_class(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def parse_inspection_support_focus_classes(value: Any) -> tuple[str, ...]:
    """Parse the auditable class allow-list shared by planning and capture."""

    if value is None:
        values: Sequence[Any] = DEFAULT_INSPECTION_SUPPORT_FOCUS_CLASSES
    elif isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, Sequence):
        values = value
    else:
        raise ValueError(
            "inspection support focus classes must be a sequence or comma-separated text"
        )
    parsed: list[str] = []
    for raw_value in values:
        class_name = _canonical_fixture_class(raw_value)
        if class_name and class_name not in parsed:
            parsed.append(class_name)
    return tuple(parsed)


def serialize_inspection_support_focus_classes(value: Any) -> str:
    return ",".join(parse_inspection_support_focus_classes(value))


def parse_inspection_support_focus_height_offsets(value: Any) -> dict[str, float]:
    """Parse ``class=metres`` support-focus offsets with conservative bounds."""

    if value is None:
        entries = list(DEFAULT_INSPECTION_SUPPORT_FOCUS_HEIGHT_OFFSETS_M.items())
    elif value == "":
        entries = []
    elif isinstance(value, Mapping):
        entries = list(value.items())
    elif isinstance(value, str):
        entries = []
        for raw_item in value.split(","):
            item = raw_item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    "inspection support focus height offsets must use class_name=metres"
                )
            entries.append(item.rsplit("=", 1))
    else:
        raise ValueError(
            "inspection support focus height offsets must be a mapping or "
            "comma-separated class_name=metres text"
        )

    parsed: dict[str, float] = {}
    for raw_class, raw_offset in entries:
        class_name = _canonical_fixture_class(raw_class)
        if not class_name:
            raise ValueError("inspection support focus height offsets contain an empty class")
        try:
            offset_m = float(raw_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"inspection support focus offset for {class_name!r} must be finite metres"
            ) from exc
        if not math.isfinite(offset_m) or abs(offset_m) > 1.0:
            raise ValueError(
                f"inspection support focus offset for {class_name!r} must be finite and "
                "within [-1, 1] metres"
            )
        parsed[class_name] = offset_m
    return dict(sorted(parsed.items()))


def serialize_inspection_support_focus_height_offsets(value: Any) -> str:
    parsed = parse_inspection_support_focus_height_offsets(value)
    return ",".join(f"{name}={offset:.12g}" for name, offset in parsed.items())


def inspection_support_focus(
    target: Mapping[str, Any] | None,
    *,
    focus_classes: Any = None,
    focus_height_offsets_m: Any = None,
    camera_position: tuple[float, float, float] | list[float] | None = None,
    min_focus_distance_m: float = 0.25,
    min_horizontal_distance_m: float = 0.10,
) -> dict[str, Any]:
    """Resolve the shared support-aware look-at target for plan and capture.

    The focus uses the observed bbox footprint rather than a point-weighted
    centroid (which is often biased by a bed headboard), and the observed
    support height rather than ``bbox_max.z``.  A small audited per-class
    vertical offset can reserve image space above a support.  Invalid or unsafe
    geometry fails closed to the fixed calibrated mapping orientation.
    """

    item = target if isinstance(target, Mapping) else {}
    class_name = _canonical_fixture_class(item.get("class_name"))
    enabled_classes = set(parse_inspection_support_focus_classes(focus_classes))
    height_offsets = parse_inspection_support_focus_height_offsets(
        focus_height_offsets_m
    )
    evidence: dict[str, Any] = {
        "applied": False,
        "target_class": class_name,
        "focus_classes": sorted(enabled_classes),
        "focus_height_offsets_m": height_offsets,
        "orientation_source": "mapping_viewpoint",
        "restore_policy": "inspection_only_then_restore_mapping_viewpoint",
    }
    if class_name not in enabled_classes:
        evidence["reason"] = "target_class_not_enabled"
        return evidence
    if not is_horizontal_support_class(class_name):
        evidence["reason"] = "target_class_not_horizontal_support"
        return evidence

    lower = item.get("bbox_min")
    upper = item.get("bbox_max")
    if not (
        isinstance(lower, (list, tuple))
        and isinstance(upper, (list, tuple))
        and len(lower) >= 3
        and len(upper) >= 3
    ):
        evidence["reason"] = "target_bounds_unavailable"
        return evidence
    try:
        bounds_min = [float(component) for component in lower[:3]]
        bounds_max = [float(component) for component in upper[:3]]
        support_z = float(item.get("support_surface_z"))
    except (TypeError, ValueError):
        evidence["reason"] = "support_surface_unavailable"
        return evidence
    if not all(math.isfinite(component) for component in (*bounds_min, *bounds_max, support_z)):
        evidence["reason"] = "non_finite_support_geometry"
        return evidence
    if any(bounds_max[index] <= bounds_min[index] for index in range(3)):
        evidence["reason"] = "invalid_target_bounds"
        return evidence
    if not bounds_min[2] <= support_z <= bounds_max[2]:
        evidence["reason"] = "support_surface_outside_target_bounds"
        return evidence

    height_offset_m = float(height_offsets.get(class_name, 0.0))
    focus_z = support_z + height_offset_m
    focus_point = [
        0.5 * (bounds_min[0] + bounds_max[0]),
        0.5 * (bounds_min[1] + bounds_max[1]),
        focus_z,
    ]
    evidence.update(
        {
            "support_surface_z": support_z,
            "support_focus_height_offset_m": height_offset_m,
            "focus_above_target_bbox_m": max(0.0, focus_z - bounds_max[2]),
        }
    )
    if camera_position is not None:
        try:
            camera_xyz = [float(component) for component in camera_position[:3]]
        except (TypeError, ValueError):
            evidence["reason"] = "invalid_camera_position"
            return evidence
        if len(camera_xyz) < 3 or not all(math.isfinite(component) for component in camera_xyz):
            evidence["reason"] = "invalid_camera_position"
            return evidence
        delta = [focus_point[index] - camera_xyz[index] for index in range(3)]
        horizontal_distance = math.hypot(delta[0], delta[1])
        focus_distance = math.sqrt(sum(component * component for component in delta))
        evidence.update(
            {
                "camera_position": camera_xyz,
                "focus_distance_m": focus_distance,
                "focus_horizontal_distance_m": horizontal_distance,
                "focus_pitch_deg": math.degrees(math.atan2(delta[2], horizontal_distance)),
            }
        )
        if focus_distance < float(min_focus_distance_m):
            evidence["reason"] = "focus_target_too_close"
            return evidence
        if horizontal_distance < float(min_horizontal_distance_m):
            evidence["reason"] = "focus_target_nearly_vertical"
            return evidence

    reason = "bbox_xy_center_plus_observed_support_surface"
    if abs(height_offset_m) > 1.0e-9:
        reason += "_plus_class_height_offset"
    evidence.update(
        {
            "applied": True,
            "reason": reason,
            "orientation_source": "inspection_support_look_at",
            "focus_point": focus_point,
            "target_bbox_min": bounds_min,
            "target_bbox_max": bounds_max,
        }
    )
    return evidence


def fixture_inspection_samples(
    fixture: dict[str, Any],
    grid_size: int = 11,
) -> tuple[np.ndarray, str]:
    """Return the fixture surface that should fit inside an inspection image."""
    lower, upper = fixture_bounds(fixture)
    class_name = str(fixture.get("class_name") or "").strip().lower()
    if is_horizontal_support_class(class_name):
        support_z = fixture.get("support_surface_z")
        if support_z is not None and np.isfinite(float(support_z)):
            upper = upper.copy()
            upper[2] = float(np.clip(float(support_z), lower[2], upper[2]))
        if str(fixture.get("footprint_shape") or "") == "circle":
            radius = float(
                fixture.get("radius_m")
                or 0.25 * ((upper[0] - lower[0]) + (upper[1] - lower[1]))
            )
            return (
                circular_tabletop_samples(
                    [0.5 * (lower[0] + upper[0]), 0.5 * (lower[1] + upper[1])],
                    radius,
                    upper[2],
                    max(11, int(grid_size)),
                ),
                "circular_top_surface",
            )
        return tabletop_samples(lower, upper, grid_size), "top_surface"
    corners = np.asarray(
        [
            [x, y, z]
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
            for z in (lower[2], upper[2])
        ],
        dtype=np.float64,
    )
    return corners, "full_3d_bbox"


def base_pose_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    transform[:3, 3] = [x, y, 0.0]
    return transform


def camera_pose_for_inspection(
    pose_xyt: tuple[float, float, float],
    camera: CameraModel,
    fixture: Mapping[str, Any] | None,
    *,
    support_focus_classes: Any = None,
    support_focus_height_offsets_m: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the effective OpenCV camera-to-map pose used for inspection.

    Translation always comes from the calibrated base-to-camera transform.
    Only orientation is temporarily replaced, matching the high-resolution
    simulator capture path.  The returned audit documents every safe fallback.
    """

    t_map_camera = base_pose_matrix(*pose_xyt) @ camera.t_base_camera
    camera_position = t_map_camera[:3, 3].astype(np.float64)
    framing = inspection_support_focus(
        fixture,
        focus_classes=support_focus_classes,
        focus_height_offsets_m=support_focus_height_offsets_m,
        camera_position=camera_position.astype(float).tolist(),
    )
    if not framing["applied"]:
        return t_map_camera, framing

    focus_point = np.asarray(framing["focus_point"], dtype=np.float64)
    forward = focus_point - camera_position
    forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.95:
        world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    camera_right = np.cross(forward, world_up)
    camera_right /= max(float(np.linalg.norm(camera_right)), 1.0e-12)
    camera_down = np.cross(forward, camera_right)
    camera_down /= max(float(np.linalg.norm(camera_down)), 1.0e-12)
    t_map_camera = t_map_camera.copy()
    # OpenCV camera axes are x=right, y=down, z=forward.  This is exactly the
    # OpenGL look-at rotation after the exporter's GL-to-CV axis conversion.
    t_map_camera[:3, :3] = np.stack(
        [camera_right, camera_down, forward], axis=1
    )
    return t_map_camera, framing


def _project_surface_from_camera_pose(
    points_map: np.ndarray,
    t_map_camera: np.ndarray,
    camera: CameraModel,
) -> tuple[np.ndarray, np.ndarray, float]:
    points_map = np.asarray(points_map, dtype=np.float64).reshape((-1, 3))
    t_camera_map = np.linalg.inv(t_map_camera)
    homogeneous = np.column_stack((points_map, np.ones(points_map.shape[0])))
    points_camera = (t_camera_map @ homogeneous.T).T[:, :3]
    z = points_camera[:, 2]
    projected = np.full((points_map.shape[0], 2), np.nan, dtype=np.float64)
    positive = z > 1.0e-6
    projected[positive, 0] = (
        camera.intrinsics[0, 0] * points_camera[positive, 0] / z[positive]
        + camera.intrinsics[0, 2]
    )
    projected[positive, 1] = (
        camera.intrinsics[1, 1] * points_camera[positive, 1] / z[positive]
        + camera.intrinsics[1, 2]
    )
    margin_x = camera.width * camera.image_margin_ratio
    margin_y = camera.height * camera.image_margin_ratio
    visible = (
        positive
        & (z >= camera.min_depth_m)
        & (z <= camera.max_depth_m)
        & (projected[:, 0] >= margin_x)
        & (projected[:, 0] <= camera.width - margin_x)
        & (projected[:, 1] >= margin_y)
        & (projected[:, 1] <= camera.height - margin_y)
    )
    coverage = float(np.mean(visible)) if visible.size else 0.0
    return visible, projected, coverage


def projected_surface_framing_audit(
    projected: np.ndarray,
    camera: CameraModel,
) -> dict[str, Any]:
    """Summarize predicted crop and the configured image-margin clearance."""

    projected = np.asarray(projected, dtype=np.float64).reshape((-1, 2))
    finite = np.isfinite(projected).all(axis=1)
    margin_x = float(camera.width) * float(camera.image_margin_ratio)
    margin_y = float(camera.height) * float(camera.image_margin_ratio)
    audit: dict[str, Any] = {
        "predicted_projected_bbox_xyxy": None,
        "predicted_projected_bbox_xyxy_unclipped": None,
        "predicted_projected_support_area_ratio": 0.0,
        "required_image_margin_px": [margin_x, margin_y, margin_x, margin_y],
        "predicted_bbox_border_clearance_px": None,
        "predicted_bbox_margin_clearance_px": None,
        "predicted_bbox_within_required_image_margin": False,
    }
    if not np.any(finite):
        return audit
    values = projected[finite]
    raw_bbox = [
        float(np.min(values[:, 0])),
        float(np.min(values[:, 1])),
        float(np.max(values[:, 0])),
        float(np.max(values[:, 1])),
    ]
    clipped_bbox = [
        float(np.clip(raw_bbox[0], 0.0, camera.width)),
        float(np.clip(raw_bbox[1], 0.0, camera.height)),
        float(np.clip(raw_bbox[2], 0.0, camera.width)),
        float(np.clip(raw_bbox[3], 0.0, camera.height)),
    ]
    border_clearance = [
        raw_bbox[0],
        raw_bbox[1],
        float(camera.width) - raw_bbox[2],
        float(camera.height) - raw_bbox[3],
    ]
    margin_clearance = [
        border_clearance[0] - margin_x,
        border_clearance[1] - margin_y,
        border_clearance[2] - margin_x,
        border_clearance[3] - margin_y,
    ]
    margin_valid = bool(
        all(float(clearance) >= -1.0e-6 for clearance in margin_clearance)
    )
    area_ratio = (
        max(0.0, clipped_bbox[2] - clipped_bbox[0])
        * max(0.0, clipped_bbox[3] - clipped_bbox[1])
        / max(float(camera.width * camera.height), 1.0)
    )
    audit.update(
        {
            "predicted_projected_bbox_xyxy": clipped_bbox,
            "predicted_projected_bbox_xyxy_unclipped": raw_bbox,
            "predicted_projected_support_area_ratio": float(area_ratio),
            "predicted_bbox_border_clearance_px": border_clearance,
            "predicted_bbox_margin_clearance_px": margin_clearance,
            "predicted_bbox_within_required_image_margin": margin_valid,
        }
    )
    return audit


def project_surface(
    points_map: np.ndarray,
    pose_xyt: tuple[float, float, float],
    camera: CameraModel,
) -> tuple[np.ndarray, np.ndarray, float]:
    t_map_camera = base_pose_matrix(*pose_xyt) @ camera.t_base_camera
    return _project_surface_from_camera_pose(points_map, t_map_camera, camera)


def project_surface_for_inspection(
    points_map: np.ndarray,
    pose_xyt: tuple[float, float, float],
    camera: CameraModel,
    fixture: Mapping[str, Any] | None,
    *,
    support_focus_classes: Any = None,
    support_focus_height_offsets_m: Any = None,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Project with the same target-aware orientation used by capture."""

    t_map_camera, framing = camera_pose_for_inspection(
        pose_xyt,
        camera,
        fixture,
        support_focus_classes=support_focus_classes,
        support_focus_height_offsets_m=support_focus_height_offsets_m,
    )
    visible, projected, coverage = _project_surface_from_camera_pose(
        points_map, t_map_camera, camera
    )
    framing = {**framing, **projected_surface_framing_audit(projected, camera)}
    return visible, projected, coverage, framing


def _rectangle_boundary_radius(half_x: float, half_y: float, dx: float, dy: float) -> float:
    values = []
    if abs(dx) > 1.0e-9:
        values.append(half_x / abs(dx))
    if abs(dy) > 1.0e-9:
        values.append(half_y / abs(dy))
    return min(values) if values else max(half_x, half_y)


def plan_fixture_viewpoints(
    fixture: dict[str, Any],
    occupancy: OccupancyMap,
    camera: CameraModel,
    *,
    robot_xyt: tuple[float, float, float] | None = None,
    standoff_m: float = 0.75,
    angle_samples: int = 48,
    robot_radius_m: float = 0.46,
    safety_margin_m: float = 0.10,
    surface_grid_size: int = 11,
    required_coverage: float = 0.90,
    max_views: int = 3,
    allow_partial_views: bool = False,
    minimum_view_coverage: float = 0.08,
    support_focus_classes: Any = None,
    support_focus_height_offsets_m: Any = None,
) -> dict[str, Any]:
    lower, upper = fixture_bounds(fixture)
    center = (lower + upper) * 0.5
    half_x = (upper[0] - lower[0]) * 0.5
    half_y = (upper[1] - lower[1]) * 0.5
    surface, inspection_surface = fixture_inspection_samples(fixture, surface_grid_size)
    required_clearance = float(robot_radius_m) + float(safety_margin_m)
    candidates: list[dict[str, Any]] = []

    for index in range(max(8, int(angle_samples))):
        angle = 2.0 * math.pi * index / max(8, int(angle_samples))
        direction_x, direction_y = math.cos(angle), math.sin(angle)
        if str(fixture.get("footprint_shape") or "") == "circle":
            boundary = float(
                fixture.get("radius_m") or 0.5 * (half_x + half_y)
            )
        else:
            boundary = _rectangle_boundary_radius(
                half_x, half_y, direction_x, direction_y
            )
        radius = boundary + float(standoff_m)
        x = float(center[0] + direction_x * radius)
        y = float(center[1] + direction_y * radius)
        yaw = math.atan2(float(center[1]) - y, float(center[0]) - x)
        clearance = occupancy.free_clearance(x, y)
        if clearance is None or clearance + 1.0e-6 < required_clearance:
            continue
        visible, projected, coverage, camera_framing = project_surface_for_inspection(
            surface,
            (x, y, yaw),
            camera,
            fixture,
            support_focus_classes=support_focus_classes,
            support_focus_height_offsets_m=support_focus_height_offsets_m,
        )
        travel = 0.0 if robot_xyt is None else math.hypot(x - robot_xyt[0], y - robot_xyt[1])
        score = 4.0 * coverage + min(clearance, 1.0) - 0.08 * travel
        candidates.append(
            {
                "candidate_id": f"view_{index:03d}",
                "pose_xyt": [x, y, yaw],
                "yaw_deg": math.degrees(yaw),
                "clearance_m": clearance,
                "travel_distance_m": travel,
                "surface_coverage": coverage,
                "visible_surface_indices": np.flatnonzero(visible).astype(int).tolist(),
                "projected_uv_bounds": (
                    [
                        float(np.nanmin(projected[visible, 0])),
                        float(np.nanmin(projected[visible, 1])),
                        float(np.nanmax(projected[visible, 0])),
                        float(np.nanmax(projected[visible, 1])),
                    ]
                    if np.any(visible)
                    else None
                ),
                "camera_framing": camera_framing,
                "image_margin_valid": bool(
                    camera_framing[
                        "predicted_bbox_within_required_image_margin"
                    ]
                ),
                "score": score,
            }
        )
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)

    selected: list[dict[str, Any]] = []
    covered: set[int] = set()
    # Coverage alone permits a small number of sampled support points to fall
    # inside the configured safety margin.  That is useful for the arrival
    # audit, but a planner with many candidate poses must choose a view whose
    # whole predicted support bbox respects the requested image margin.
    if allow_partial_views:
        remaining = [
            item
            for item in candidates
            if float(item["surface_coverage"]) >= float(minimum_view_coverage)
        ]
    else:
        remaining = [
            item for item in candidates if bool(item["image_margin_valid"])
        ]
    image_margin_valid_candidate_count = len(remaining)
    total_points = surface.shape[0]
    while remaining and len(selected) < max(1, int(max_views)):
        best = max(
            remaining,
            key=lambda item: (
                len(set(item["visible_surface_indices"]) - covered),
                float(item["score"]),
            ),
        )
        gain = set(best["visible_surface_indices"]) - covered
        if not gain and selected:
            break
        selected.append(best)
        covered.update(gain)
        remaining.remove(best)
        if len(covered) / max(1, total_points) >= float(required_coverage):
            break

    combined_coverage = len(covered) / max(1, total_points)
    return {
        "ok": bool(selected) and combined_coverage >= float(required_coverage),
        "fixture_id": str(fixture.get("node_id") or fixture.get("object_id") or "fixture"),
        "fixture_class": str(fixture.get("class_name") or ""),
        "fixture_bbox_min": lower.astype(float).tolist(),
        "fixture_bbox_max": upper.astype(float).tolist(),
        "required_coverage": float(required_coverage),
        "combined_surface_coverage": float(combined_coverage),
        "required_clearance_m": required_clearance,
        "inspection_surface": inspection_surface,
        "surface_sample_count": int(total_points),
        "selected_viewpoints": selected,
        "candidate_count": len(candidates),
        "image_margin_valid_candidate_count": image_margin_valid_candidate_count,
        "partial_views_allowed": bool(allow_partial_views),
        "minimum_view_coverage": float(minimum_view_coverage),
        "candidates": candidates,
        "limitations": [
            "Coverage is geometric frustum coverage; live occlusion must be checked after arrival.",
            "Final results require calibrated base_link-to-camera extrinsics from the assembled S2 platform.",
        ],
    }
