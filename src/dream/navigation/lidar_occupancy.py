"""Incremental 2D occupancy accumulation from planar lidar scans."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


def lidar_navigation_readiness(
    *,
    accumulated_frames: int,
    min_occupied_hits: int,
    configured_warmup_frames: int,
) -> dict[str, Any]:
    """Gate navigation until repeated scans can confirm occupied endpoints."""

    if int(accumulated_frames) < 0:
        raise ValueError("accumulated_frames must be non-negative")
    if int(min_occupied_hits) < 1:
        raise ValueError("min_occupied_hits must be positive")
    if int(configured_warmup_frames) < 1:
        raise ValueError("configured_warmup_frames must be positive")
    required = max(int(min_occupied_hits), int(configured_warmup_frames))
    ready = int(accumulated_frames) >= required
    return {
        "ready": ready,
        "accumulated_frames": int(accumulated_frames),
        "required_frames": required,
        "min_occupied_hits": int(min_occupied_hits),
        "reason": (
            "repeated_lidar_endpoints_available"
            if ready
            else "waiting_for_repeated_lidar_endpoints"
        ),
        "ground_truth_used": False,
    }


def bresenham(x0: int, y0: int, x1: int, y1: int) -> Iterable[tuple[int, int]]:
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            return
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x0 += sx
        if doubled <= dx:
            error += dx
            y0 += sy


class SparseLidarOccupancy:
    """Sparse world-grid map suitable for live visualization and export."""

    def __init__(
        self,
        resolution_m: float = 0.05,
        min_occupied_hits: int = 2,
        max_range_hit_ratio: float = 0.985,
        ray_stride: int = 2,
    ) -> None:
        self.resolution_m = float(resolution_m)
        self.min_occupied_hits = max(1, int(min_occupied_hits))
        self.max_range_hit_ratio = float(max_range_hit_ratio)
        self.ray_stride = max(1, int(ray_stride))
        self.free_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.hit_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.frames = 0
        self.rays = 0
        self.hit_rays = 0
        self.latest_origin = np.zeros(2, dtype=np.float32)
        self.latest_endpoints = np.empty((0, 3), dtype=np.float32)
        self.trajectory: list[list[float]] = []

    def _grid(self, xy: np.ndarray) -> tuple[int, int]:
        return (
            int(math.floor(float(xy[0]) / self.resolution_m)),
            int(math.floor(float(xy[1]) / self.resolution_m)),
        )

    def update_frame(self, frame: dict[str, Any]) -> bool:
        lidar = frame.get("lidar") if isinstance(frame, dict) else None
        if not isinstance(lidar, dict):
            return False
        scan_path = Path(str(lidar.get("scan_path", "")))
        pose_path = Path(str(lidar.get("pose_path", "")))
        if not scan_path.is_file() or not pose_path.is_file():
            return False
        scan = np.load(scan_path).astype(np.float64).reshape(-1)
        pose = np.load(pose_path).astype(np.float64)
        if pose.shape != (4, 4) or scan.size < 2:
            return False

        fov = math.radians(float(lidar.get("horizontal_fov_deg", 360.0)))
        angles = np.linspace(-0.5 * fov, 0.5 * fov, scan.size)
        indices = np.arange(0, scan.size, self.ray_stride)
        ranges = scan[indices]
        angles = angles[indices]
        min_range = float(lidar.get("min_range_m", 0.1))
        max_range = float(lidar.get("max_range_m", 12.0))
        valid = np.isfinite(ranges) & (ranges >= min_range) & (ranges <= max_range)
        ranges = ranges[valid]
        angles = angles[valid]
        if not ranges.size:
            return False

        local = np.stack(
            (ranges * np.cos(angles), ranges * np.sin(angles), np.zeros_like(ranges)),
            axis=1,
        )
        world = (pose[:3, :3] @ local.T).T + pose[:3, 3]
        origin = pose[:2, 3]
        origin_grid = self._grid(origin)
        for endpoint, distance in zip(world[:, :2], ranges):
            endpoint_grid = self._grid(endpoint)
            cells = list(bresenham(*origin_grid, *endpoint_grid))
            endpoint_is_hit = bool(distance < max_range * self.max_range_hit_ratio)
            for cell in cells[:-1] if endpoint_is_hit else cells:
                self.free_counts[cell] += 1
            if endpoint_is_hit:
                self.hit_counts[endpoint_grid] += 1
                self.hit_rays += 1
            self.rays += 1

        self.frames += 1
        self.latest_origin = origin.astype(np.float32)
        self.latest_endpoints = world.astype(np.float32)
        self.trajectory.append(origin.astype(float).tolist())
        return True

    def _bounds(self, padding_m: float) -> tuple[np.ndarray, np.ndarray]:
        keys = set(self.free_counts) | set(self.hit_counts)
        if not keys:
            return np.asarray([0, 0], dtype=np.int64), np.asarray([0, 0], dtype=np.int64)
        cells = np.asarray(list(keys), dtype=np.int64)
        padding = int(math.ceil(float(padding_m) / self.resolution_m))
        return cells.min(axis=0) - padding, cells.max(axis=0) + padding

    def planning_grid(
        self,
        *,
        padding_m: float = 1.0,
        obstacle_inflation_m: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Return an x/y-axis occupancy grid matching DREAM frontier conventions.

        Unlike :meth:`render`, axis 0 is world x and axis 1 is world y. Unknown
        cells are not marked explored, and unconfirmed single lidar hits remain
        unknown rather than becoming navigable free space.
        """

        lower, upper = self._bounds(padding_m)
        width, height = (upper - lower + 1).astype(int).tolist()
        obstacles = np.zeros((width, height), dtype=bool)
        explored = np.zeros_like(obstacles)
        history = np.zeros((width, height), dtype=np.float32)

        max_free_count = max(self.free_counts.values(), default=1)
        history_scale = max(math.log1p(max_free_count), 1e-6)
        for (gx, gy), count in self.free_counts.items():
            x_index = gx - int(lower[0])
            y_index = gy - int(lower[1])
            if 0 <= x_index < width and 0 <= y_index < height and count > 0:
                explored[x_index, y_index] = True
                history[x_index, y_index] = float(math.log1p(count) / history_scale)
        for (gx, gy), count in self.hit_counts.items():
            if count < self.min_occupied_hits:
                continue
            x_index = gx - int(lower[0])
            y_index = gy - int(lower[1])
            if 0 <= x_index < width and 0 <= y_index < height:
                obstacles[x_index, y_index] = True
                explored[x_index, y_index] = True

        inflation_cells = max(0, int(math.ceil(float(obstacle_inflation_m) / self.resolution_m)))
        if inflation_cells > 0 and np.any(obstacles):
            kernel_size = 2 * inflation_cells + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            obstacles = cv2.dilate(obstacles.astype(np.uint8), kernel, iterations=1).astype(bool)
            explored |= obstacles

        # frontier_policy uses world_xy = (local_cell - grid_origin) * resolution.
        grid_origin = -lower.astype(np.float32)
        metadata = self.metadata(tuple(lower.tolist()), width, height)
        metadata.update(
            {
                "planning_axis_order": "world_x_world_y",
                "planning_obstacle_inflation_m": float(obstacle_inflation_m),
                "planning_inflation_cells": int(inflation_cells),
                "planning_free_cells": int(np.count_nonzero(explored & ~obstacles)),
                "planning_obstacle_cells": int(np.count_nonzero(obstacles)),
            }
        )
        return obstacles, explored, history, grid_origin, metadata

    def render(
        self,
        padding_m: float = 1.0,
        robot_xy: np.ndarray | None = None,
        goal_xy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        keys = set(self.free_counts) | set(self.hit_counts)
        if not keys:
            empty = np.full((1, 1), 205, dtype=np.uint8)
            return empty, np.repeat(empty[:, :, None], 3, axis=2), self.metadata((0, 0), 1, 1)
        lower, upper = self._bounds(padding_m)
        width, height = (upper - lower + 1).astype(int).tolist()
        pgm = np.full((height, width), 205, dtype=np.uint8)
        for (gx, gy), count in self.free_counts.items():
            if count > 0:
                pgm[gy - lower[1], gx - lower[0]] = 254
        for (gx, gy), count in self.hit_counts.items():
            if count >= self.min_occupied_hits:
                pgm[gy - lower[1], gx - lower[0]] = 0

        display = cvt = np.repeat(pgm[:, :, None], 3, axis=2)
        display = cvt.copy()
        if robot_xy is not None:
            gx, gy = self._grid(np.asarray(robot_xy))
            if lower[0] <= gx <= upper[0] and lower[1] <= gy <= upper[1]:
                display[max(0, gy-lower[1]-2):gy-lower[1]+3, max(0, gx-lower[0]-2):gx-lower[0]+3] = [0, 190, 230]
        if goal_xy is not None:
            gx, gy = self._grid(np.asarray(goal_xy))
            if lower[0] <= gx <= upper[0] and lower[1] <= gy <= upper[1]:
                display[max(0, gy-lower[1]-2):gy-lower[1]+3, max(0, gx-lower[0]-2):gx-lower[0]+3] = [235, 75, 65]
        metadata = self.metadata(tuple(lower.tolist()), width, height)
        return np.flipud(pgm), np.flipud(display), metadata

    def metadata(self, lower: tuple[int, int], width: int, height: int) -> dict[str, Any]:
        occupied = sum(count >= self.min_occupied_hits for count in self.hit_counts.values())
        return {
            "schema_version": "dream/live_lidar_occupancy/v1",
            "source": "omnigibson_scan_sensor_ranges_and_sensor_poses",
            "ground_truth_traversability_used": False,
            "resolution_m": self.resolution_m,
            "origin_xy": [lower[0] * self.resolution_m, lower[1] * self.resolution_m],
            "width": int(width),
            "height": int(height),
            "frames": int(self.frames),
            "rays": int(self.rays),
            "hit_rays": int(self.hit_rays),
            "occupied_cells": int(occupied),
            "observed_free_cells": int(len(self.free_counts)),
            "ray_stride": int(self.ray_stride),
            "min_occupied_hits": int(self.min_occupied_hits),
        }
