"""Deterministic metric RGB-D simulator for a long conference table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from .geometry import Camera, camera_pose_map, project_points


@dataclass(frozen=True)
class SimCapture:
    capture_id: str
    robot_xyt: tuple[float, float, float]
    map_T_camera: np.ndarray
    rgb: np.ndarray
    depth_m: np.ndarray
    instance_id: np.ndarray
    true_visible_can_ids: tuple[int, ...]


class LargeTableRGBDSimulator:
    """CPU ray caster whose depth is metric OpenCV camera-z depth.

    The mission receives only ``rgb``, ``depth_m`` and calibrated pose.  The
    instance image and true can IDs are retained solely by the evaluator.
    """

    def __init__(self, config: dict[str, Any], camera: Camera):
        self.config = config
        self.camera = camera
        table = config["table"]
        center = np.asarray(table["true_center_xy_m"], dtype=np.float64)
        size = np.asarray(table["true_size_xy_m"], dtype=np.float64)
        self.table_bounds = np.asarray(
            [
                center[0] - 0.5 * size[0],
                center[1] - 0.5 * size[1],
                center[0] + 0.5 * size[0],
                center[1] + 0.5 * size[1],
            ],
            dtype=np.float64,
        )
        self.table_z = float(table["top_z_m"])
        simulation = config["simulation"]
        self.can_xy = np.asarray(
            simulation["coke_can_positions_xy_m"], dtype=np.float64
        ).reshape((-1, 2))
        self.can_radius = float(simulation["can_radius_m"])
        self.can_height = float(simulation["can_height_m"])
        uu, vv = np.meshgrid(
            np.arange(camera.width, dtype=np.float64),
            np.arange(camera.height, dtype=np.float64),
        )
        self.rays_camera = np.stack(
            (
                (uu - camera.cx) / camera.fx,
                (vv - camera.cy) / camera.fy,
                np.ones_like(uu),
            ),
            axis=-1,
        )
        self._rng = np.random.default_rng(int(config.get("seed", 0)))

    @property
    def true_can_count(self) -> int:
        return int(self.can_xy.shape[0])

    def _base_scene(
        self,
        origin: np.ndarray,
        rays_map: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = rays_map.shape[:2]
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        vertical = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
        rgb[..., 0] = np.clip(228 - 35 * vertical, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(232 - 31 * vertical, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(236 - 25 * vertical, 0, 255).astype(np.uint8)
        depth = np.full((height, width), np.inf, dtype=np.float64)
        instance = np.zeros((height, width), dtype=np.int16)

        dz = rays_map[..., 2]
        downward = dz < -1.0e-8
        floor_t = np.where(downward, (0.0 - origin[2]) / dz, np.inf)
        floor_valid = downward & (floor_t > 0.0)
        if np.any(floor_valid):
            floor_points = origin[None, None, :] + floor_t[..., None] * rays_map
            checker = (
                np.floor(floor_points[..., 0] * 2.0)
                + np.floor(floor_points[..., 1] * 2.0)
            ).astype(np.int64)
            tone = np.where(checker % 2 == 0, 190, 178).astype(np.uint8)
            for channel, offset in enumerate((6, 9, 13)):
                rgb[..., channel][floor_valid] = np.clip(
                    tone[floor_valid].astype(np.int16) + offset, 0, 255
                ).astype(np.uint8)
            depth[floor_valid] = floor_t[floor_valid]

        table_t = np.where(downward, (self.table_z - origin[2]) / dz, np.inf)
        table_points = origin[None, None, :] + table_t[..., None] * rays_map
        x0, y0, x1, y1 = self.table_bounds
        table_valid = (
            downward
            & (table_t > 0.0)
            & (table_t < depth)
            & (table_points[..., 0] >= x0)
            & (table_points[..., 0] <= x1)
            & (table_points[..., 1] >= y0)
            & (table_points[..., 1] <= y1)
        )
        if np.any(table_valid):
            grain = 7.0 * np.sin(7.0 * table_points[..., 0]) + 4.0 * np.sin(
                31.0 * table_points[..., 1]
            )
            table_rgb = np.stack(
                (
                    126.0 + grain,
                    164.0 + 0.7 * grain,
                    188.0 + 0.45 * grain,
                ),
                axis=-1,
            )
            rgb[table_valid] = np.clip(table_rgb[table_valid], 0, 255).astype(np.uint8)
            depth[table_valid] = table_t[table_valid]
            instance[table_valid] = 1
        return rgb, depth, instance

    def _render_can(
        self,
        *,
        can_index: int,
        center_xy: np.ndarray,
        origin: np.ndarray,
        rays_map: np.ndarray,
        rgb: np.ndarray,
        depth: np.ndarray,
        instance: np.ndarray,
    ) -> None:
        ox = origin[0] - center_xy[0]
        oy = origin[1] - center_xy[1]
        dx = rays_map[..., 0]
        dy = rays_map[..., 1]
        dz = rays_map[..., 2]
        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - self.can_radius * self.can_radius
        discriminant = b * b - 4.0 * a * c
        has_side = (a > 1.0e-12) & (discriminant >= 0.0)
        root = np.sqrt(np.maximum(discriminant, 0.0))
        side_t = np.where(has_side, (-b - root) / (2.0 * a), np.inf)
        side_z = origin[2] + side_t * dz
        side_valid = (
            has_side
            & (side_t > 0.0)
            & (side_z >= self.table_z)
            & (side_z <= self.table_z + self.can_height)
        )
        top_t = np.where(
            np.abs(dz) > 1.0e-12,
            (self.table_z + self.can_height - origin[2]) / dz,
            np.inf,
        )
        top_x = origin[0] + top_t * dx - center_xy[0]
        top_y = origin[1] + top_t * dy - center_xy[1]
        top_valid = (
            (top_t > 0.0)
            & (top_x * top_x + top_y * top_y <= self.can_radius * self.can_radius)
        )
        hit_t = np.where(side_valid, side_t, np.inf)
        top_is_nearer = top_valid & (top_t < hit_t)
        hit_t = np.where(top_is_nearer, top_t, hit_t)
        hit = np.isfinite(hit_t) & (hit_t < depth)
        if not np.any(hit):
            return

        safe_t = np.where(np.isfinite(hit_t), hit_t, 0.0)
        hit_x = origin[0] + safe_t * dx - center_xy[0]
        hit_y = origin[1] + safe_t * dy - center_xy[1]
        radial = np.sqrt(np.maximum(hit_x * hit_x + hit_y * hit_y, 1.0e-12))
        normal_x = np.divide(hit_x, radial, out=np.zeros_like(hit_x), where=radial > 0)
        normal_y = np.divide(hit_y, radial, out=np.zeros_like(hit_y), where=radial > 0)
        light = np.clip(0.55 + 0.35 * (0.4 * normal_x - 0.9 * normal_y), 0.25, 1.0)
        red = np.stack((35.0 * light, 48.0 * light, 232.0 * light), axis=-1)
        silver = np.stack(
            (np.full_like(light, 186.0), np.full_like(light, 194.0), np.full_like(light, 202.0)),
            axis=-1,
        )
        color = np.where(top_is_nearer[..., None], silver, red)
        rgb[hit] = np.clip(color[hit], 0, 255).astype(np.uint8)
        depth[hit] = hit_t[hit]
        instance[hit] = int(can_index + 2)

    def _add_can_markings(
        self,
        rgb: np.ndarray,
        instance: np.ndarray,
        map_T_camera: np.ndarray,
    ) -> None:
        for can_index, center_xy in enumerate(self.can_xy):
            mask = instance == can_index + 2
            if int(np.count_nonzero(mask)) < 24:
                continue
            rows, cols = np.nonzero(mask)
            x0, x1 = int(cols.min()), int(cols.max())
            y0, y1 = int(rows.min()), int(rows.max())
            height = y1 - y0 + 1
            if height < 12:
                continue
            overlay = rgb.copy()
            scale = max(0.22, min(0.55, height / 90.0))
            thickness = 1 if height < 65 else 2
            text = "COKE"
            text_size, _baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
            )
            tx = max(x0, (x0 + x1 - text_size[0]) // 2)
            ty = int(np.clip((y0 + y1) // 2, y0 + text_size[1], y1))
            cv2.putText(
                overlay,
                text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (245, 245, 245),
                thickness,
                cv2.LINE_AA,
            )
            rgb[mask] = overlay[mask]

    def render(self, robot_xyt: Sequence[float], capture_index: int) -> SimCapture:
        pose = tuple(float(value) for value in robot_xyt[:3])
        map_T_camera = camera_pose_map(pose, self.camera)
        rotation = map_T_camera[:3, :3]
        origin = map_T_camera[:3, 3]
        rays_map = self.rays_camera @ rotation.T
        rgb, depth, instance = self._base_scene(origin, rays_map)
        for can_index, center_xy in enumerate(self.can_xy):
            self._render_can(
                can_index=can_index,
                center_xy=center_xy,
                origin=origin,
                rays_map=rays_map,
                rgb=rgb,
                depth=depth,
                instance=instance,
            )
        self._add_can_markings(rgb, instance, map_T_camera)
        finite = np.isfinite(depth)
        # Repeatable depth noise emulates a D435-class observation without
        # corrupting the evaluator's instance truth.
        local_rng = np.random.default_rng(
            int(self.config.get("seed", 0)) * 1009 + int(capture_index)
        )
        noise = local_rng.normal(0.0, 0.0015, size=depth.shape)
        depth = np.where(finite, depth + noise, 0.0).astype(np.float32)
        rgb = cv2.GaussianBlur(rgb, (3, 3), 0.35)
        rgb = np.clip(
            rgb.astype(np.float32)
            + local_rng.normal(0.0, 1.2, size=rgb.shape),
            0,
            255,
        ).astype(np.uint8)
        visible = tuple(
            index
            for index in range(self.true_can_count)
            if int(np.count_nonzero(instance == index + 2)) >= 24
        )
        return SimCapture(
            capture_id=f"capture_{capture_index:02d}",
            robot_xyt=pose,
            map_T_camera=map_T_camera,
            rgb=rgb,
            depth_m=depth,
            instance_id=instance,
            true_visible_can_ids=visible,
        )

    def evaluation_visibility(self, robot_xyt: Sequence[float]) -> tuple[int, ...]:
        capture = self.render(robot_xyt, 9999)
        return capture.true_visible_can_ids

    def projected_true_can_centers(self, robot_xyt: Sequence[float]) -> np.ndarray:
        points = np.column_stack(
            (
                self.can_xy,
                np.full(self.true_can_count, self.table_z + 0.5 * self.can_height),
            )
        )
        uv, _depth, _visible = project_points(
            points, camera_pose_map(robot_xyt, self.camera), self.camera, use_margin=False
        )
        return uv
