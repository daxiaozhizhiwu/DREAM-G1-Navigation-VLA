"""Geometry and collision utilities for the isolated active-inspection branch."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    forward_offset_m: float
    downward_pitch_rad: float
    min_depth_m: float
    max_depth_m: float
    image_margin_px: int

    @classmethod
    def from_config(cls, payload: dict) -> "Camera":
        return cls(
            width=int(payload["width"]),
            height=int(payload["height"]),
            fx=float(payload["fx"]),
            fy=float(payload["fy"]),
            cx=float(payload["cx"]),
            cy=float(payload["cy"]),
            height_m=float(payload["height_m"]),
            forward_offset_m=float(payload.get("forward_offset_m", 0.0)),
            downward_pitch_rad=math.radians(float(payload["downward_pitch_deg"])),
            min_depth_m=float(payload["min_depth_m"]),
            max_depth_m=float(payload["max_depth_m"]),
            image_margin_px=int(payload.get("image_margin_px", 0)),
        )

    @property
    def intrinsics(self) -> np.ndarray:
        return np.asarray(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SurfaceGrid:
    """Stable coverage lattice anchored to the coarse table observation."""

    x_values: np.ndarray
    y_values: np.ndarray
    z_m: float

    @classmethod
    def from_bounds(
        cls,
        bounds_xyxy: Sequence[float],
        z_m: float,
        resolution_m: float,
    ) -> "SurfaceGrid":
        x0, y0, x1, y1 = (float(value) for value in bounds_xyxy)
        if not x1 > x0 or not y1 > y0 or resolution_m <= 0:
            raise ValueError("invalid surface-grid geometry")
        nx = max(2, int(math.ceil((x1 - x0) / resolution_m)) + 1)
        ny = max(2, int(math.ceil((y1 - y0) / resolution_m)) + 1)
        return cls(
            x_values=np.linspace(x0, x1, nx, dtype=np.float64),
            y_values=np.linspace(y0, y1, ny, dtype=np.float64),
            z_m=float(z_m),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.y_values.size), int(self.x_values.size))

    @property
    def points(self) -> np.ndarray:
        xx, yy = np.meshgrid(self.x_values, self.y_values)
        return np.column_stack(
            (xx.reshape(-1), yy.reshape(-1), np.full(xx.size, self.z_m))
        )

    @property
    def count(self) -> int:
        return int(self.x_values.size * self.y_values.size)

    def indices_for_points(self, points_map: np.ndarray) -> set[int]:
        points = np.asarray(points_map, dtype=np.float64).reshape((-1, 3))
        if points.size == 0:
            return set()
        ix = np.rint(
            (points[:, 0] - self.x_values[0])
            / max(self.x_values[1] - self.x_values[0], 1.0e-9)
        ).astype(np.int64)
        iy = np.rint(
            (points[:, 1] - self.y_values[0])
            / max(self.y_values[1] - self.y_values[0], 1.0e-9)
        ).astype(np.int64)
        valid = (
            (ix >= 0)
            & (iy >= 0)
            & (ix < self.x_values.size)
            & (iy < self.y_values.size)
        )
        return {
            int(row * self.x_values.size + col)
            for col, row in zip(ix[valid], iy[valid])
        }


def camera_pose_map(robot_xyt: Sequence[float], camera: Camera) -> np.ndarray:
    """Return OpenCV ``map_T_camera`` for a fixed, downward-looking head camera."""

    x, y, yaw = (float(value) for value in robot_xyt[:3])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    pitch = camera.downward_pitch_rad
    # Base axes: x forward, y left, z up. Camera axes: x right, y down, z forward.
    camera_x_base = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    camera_y_base = np.asarray([-math.sin(pitch), 0.0, -math.cos(pitch)])
    camera_z_base = np.asarray([math.cos(pitch), 0.0, -math.sin(pitch)])
    base_R_camera = np.stack(
        (camera_x_base, camera_y_base, camera_z_base), axis=1
    )
    map_R_base = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = map_R_base @ base_R_camera
    transform[:3, 3] = [
        x + camera.forward_offset_m * cosine,
        y + camera.forward_offset_m * sine,
        camera.height_m,
    ]
    return transform


def project_points(
    points_map: np.ndarray,
    map_T_camera: np.ndarray,
    camera: Camera,
    *,
    use_margin: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_map, dtype=np.float64).reshape((-1, 3))
    homogeneous = np.column_stack((points, np.ones(points.shape[0])))
    points_camera = (np.linalg.inv(map_T_camera) @ homogeneous.T).T[:, :3]
    z = points_camera[:, 2]
    uv = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    positive = z > 1.0e-8
    uv[positive, 0] = camera.fx * points_camera[positive, 0] / z[positive] + camera.cx
    uv[positive, 1] = camera.fy * points_camera[positive, 1] / z[positive] + camera.cy
    margin = float(camera.image_margin_px if use_margin else 0)
    visible = (
        positive
        & (z >= camera.min_depth_m)
        & (z <= camera.max_depth_m)
        & (uv[:, 0] >= margin)
        & (uv[:, 0] < camera.width - margin)
        & (uv[:, 1] >= margin)
        & (uv[:, 1] < camera.height - margin)
    )
    return uv, z, visible


def depth_to_map_points(
    depth_m: np.ndarray,
    map_T_camera: np.ndarray,
    camera: Camera,
    *,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deproject depth and return map points plus their source pixel coordinates."""

    depth = np.asarray(depth_m, dtype=np.float64)
    rows = np.arange(0, camera.height, max(1, int(stride)))
    cols = np.arange(0, camera.width, max(1, int(stride)))
    uu, vv = np.meshgrid(cols, rows)
    zz = depth[vv, uu]
    valid = np.isfinite(zz) & (zz >= camera.min_depth_m) & (zz <= camera.max_depth_m)
    uu = uu[valid]
    vv = vv[valid]
    zz = zz[valid]
    points_camera = np.column_stack(
        (
            (uu - camera.cx) * zz / camera.fx,
            (vv - camera.cy) * zz / camera.fy,
            zz,
            np.ones(zz.size),
        )
    )
    points_map = (map_T_camera @ points_camera.T).T[:, :3]
    return points_map, uu.astype(np.int32), vv.astype(np.int32)


def segment_intersects_rect(
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    rect_xyxy: Sequence[float],
    *,
    samples: int = 80,
) -> bool:
    x0, y0, x1, y1 = (float(value) for value in rect_xyxy)
    alpha = np.linspace(0.0, 1.0, max(2, int(samples)))
    x = float(start_xy[0]) + alpha * (float(end_xy[0]) - float(start_xy[0]))
    y = float(start_xy[1]) + alpha * (float(end_xy[1]) - float(start_xy[1]))
    return bool(np.any((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)))


def astar_path(
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    *,
    room_xyxy: Sequence[float],
    obstacle_xyxy: Sequence[float],
    resolution_m: float = 0.15,
) -> tuple[list[list[float]], float]:
    """Small deterministic A* used for travel-aware NBV selection and animation."""

    rx0, ry0, rx1, ry1 = (float(value) for value in room_xyxy)
    ox0, oy0, ox1, oy1 = (float(value) for value in obstacle_xyxy)
    nx = int(math.floor((rx1 - rx0) / resolution_m)) + 1
    ny = int(math.floor((ry1 - ry0) / resolution_m)) + 1

    def cell(point: Sequence[float]) -> tuple[int, int]:
        return (
            int(np.clip(round((float(point[0]) - rx0) / resolution_m), 0, nx - 1)),
            int(np.clip(round((float(point[1]) - ry0) / resolution_m), 0, ny - 1)),
        )

    def point(index: tuple[int, int]) -> tuple[float, float]:
        return rx0 + index[0] * resolution_m, ry0 + index[1] * resolution_m

    def free(index: tuple[int, int]) -> bool:
        px, py = point(index)
        return not (ox0 <= px <= ox1 and oy0 <= py <= oy1)

    def continuous_free(value: Sequence[float]) -> bool:
        px, py = float(value[0]), float(value[1])
        return not (ox0 <= px <= ox1 and oy0 <= py <= oy1)

    def nearest_free_cell(
        value: Sequence[float], initial: tuple[int, int]
    ) -> tuple[int, int]:
        if free(initial):
            return initial
        candidates: list[tuple[float, tuple[int, int]]] = []
        # A continuously valid goal can round onto the obstacle boundary. Search
        # outward instead of rejecting a safe inspection pose because of grid aliasing.
        for radius in range(1, 4):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    candidate = (initial[0] + dx, initial[1] + dy)
                    if not (0 <= candidate[0] < nx and 0 <= candidate[1] < ny):
                        continue
                    if not free(candidate):
                        continue
                    px, py = point(candidate)
                    candidates.append(
                        (math.hypot(px - float(value[0]), py - float(value[1])), candidate)
                    )
            if candidates:
                candidates.sort(key=lambda item: (item[0], item[1]))
                return candidates[0][1]
        raise ValueError("A* could not discretize a free start or goal")

    if not continuous_free(start_xy) or not continuous_free(goal_xy):
        raise ValueError("A* start or goal lies inside the inflated table")
    start = nearest_free_cell(start_xy, cell(start_xy))
    goal = nearest_free_cell(goal_xy, cell(goal_xy))
    queue: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {start: 0.0}
    moves = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ]
    closed: set[tuple[int, int]] = set()
    while queue:
        _priority, cost, current = heapq.heappop(queue)
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            break
        for dx, dy, multiplier in moves:
            neighbor = (current[0] + dx, current[1] + dy)
            if not (0 <= neighbor[0] < nx and 0 <= neighbor[1] < ny):
                continue
            if not free(neighbor):
                continue
            step = multiplier * resolution_m
            tentative = cost + step
            if tentative + 1.0e-9 >= g_score.get(neighbor, math.inf):
                continue
            g_score[neighbor] = tentative
            came_from[neighbor] = current
            heuristic = math.hypot(neighbor[0] - goal[0], neighbor[1] - goal[1]) * resolution_m
            heapq.heappush(queue, (tentative + heuristic, tentative, neighbor))
    if goal not in g_score:
        raise RuntimeError("no collision-free path to inspection candidate")
    chain = [goal]
    while chain[-1] != start:
        chain.append(came_from[chain[-1]])
    chain.reverse()
    raw = [list(point(index)) for index in chain]
    if raw:
        raw[0] = [float(start_xy[0]), float(start_xy[1])]
        raw[-1] = [float(goal_xy[0]), float(goal_xy[1])]
    simplified: list[list[float]] = []
    for candidate in raw:
        if len(simplified) < 2:
            simplified.append(candidate)
            continue
        first, second = np.asarray(simplified[-2]), np.asarray(simplified[-1])
        third = np.asarray(candidate)
        prior = second - first
        current = third - second
        if abs(float(prior[0] * current[1] - prior[1] * current[0])) < 1.0e-8:
            simplified[-1] = candidate
        else:
            simplified.append(candidate)
    return simplified, float(g_score[goal])


def union_bounds(points: Iterable[np.ndarray]) -> list[float] | None:
    values = [np.asarray(value, dtype=np.float64).reshape((-1, 3)) for value in points]
    values = [value for value in values if value.size]
    if not values:
        return None
    merged = np.concatenate(values, axis=0)
    return [
        float(np.min(merged[:, 0])),
        float(np.min(merged[:, 1])),
        float(np.max(merged[:, 0])),
        float(np.max(merged[:, 1])),
    ]
