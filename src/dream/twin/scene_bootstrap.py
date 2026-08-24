"""Configuration helpers for the initial object-level twin scene."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


DEFAULT_TABLE_CATEGORY = "breakfast_table"
DEFAULT_TABLE_MODEL = "nvoqyl"
DEFAULT_TABLE_SIZE_M = (1.20, 0.76, 0.74)


def round_table_scene_object_configs(
    *,
    center_xy_m: Sequence[float],
    top_z_m: float,
    radius_m: float = 0.45,
    top_thickness_m: float = 0.055,
    pedestal_radius_m: float = 0.075,
    base_radius_m: float = 0.26,
    name_prefix: str = "g1_demo_round_table",
) -> list[dict[str, Any]]:
    """Return a visual-only white round pedestal table for live demos."""

    center = np.asarray(center_xy_m, dtype=np.float64)
    values = np.asarray(
        [top_z_m, radius_m, top_thickness_m, pedestal_radius_m, base_radius_m],
        dtype=np.float64,
    )
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("center_xy_m must contain finite x and y")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("round-table dimensions must be positive and finite")
    if top_thickness_m >= top_z_m or pedestal_radius_m >= radius_m:
        raise ValueError("round-table proportions are invalid")
    normalized_prefix = str(name_prefix).strip()
    if not normalized_prefix:
        raise ValueError("name_prefix must not be empty")
    base_thickness = min(0.045, top_z_m * 0.08)
    stem_height = top_z_m - top_thickness_m - base_thickness
    white = [0.92, 0.92, 0.92, 1.0]
    common = {
        "type": "PrimitiveObject",
        "category": "demo_round_table",
        "primitive_type": "Cylinder",
        "rgba": white,
        "visible": True,
        "fixed_base": True,
        "visual_only": True,
        "include_default_states": False,
        "orientation": [0.0, 0.0, 0.0, 1.0],
    }
    return [
        {
            **common,
            "name": f"{normalized_prefix}_top",
            "radius": float(radius_m),
            "height": float(top_thickness_m),
            "position": [
                float(center[0]),
                float(center[1]),
                float(top_z_m - top_thickness_m * 0.5),
            ],
        },
        {
            **common,
            "name": f"{normalized_prefix}_stem",
            "radius": float(pedestal_radius_m),
            "height": float(stem_height),
            "position": [
                float(center[0]),
                float(center[1]),
                float(base_thickness + stem_height * 0.5),
            ],
        },
        {
            **common,
            "name": f"{normalized_prefix}_base",
            "radius": float(base_radius_m),
            "height": float(base_thickness),
            "position": [
                float(center[0]),
                float(center[1]),
                float(base_thickness * 0.5),
            ],
        },
    ]


def table_scene_object_configs(
    *,
    center_xy_m: Sequence[float] = (0.8, 0.0),
    top_z_m: float = 0.74,
    size_m: Sequence[float] = DEFAULT_TABLE_SIZE_M,
    category: str = DEFAULT_TABLE_CATEGORY,
    model: str = DEFAULT_TABLE_MODEL,
    include_collision_proxy: bool = True,
) -> list[dict[str, Any]]:
    """Return a visual DatasetObject and optional hidden box colliders.

    The DatasetObject provides appearance.  Stable collision ownership stays
    explicit: one tabletop and four legs.  The scanned background therefore
    never participates in physics and cannot double-collide with this table.
    """

    center = np.asarray(center_xy_m, dtype=np.float64)
    size = np.asarray(size_m, dtype=np.float64)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("center_xy_m must contain finite x and y")
    if size.shape != (3,) or not np.all(np.isfinite(size)) or np.any(size <= 0.0):
        raise ValueError("size_m must contain three positive finite metres")
    if not np.isfinite(top_z_m) or top_z_m <= 0.0:
        raise ValueError("top_z_m must be positive and finite")
    width, depth, height = size.astype(float)
    configs: list[dict[str, Any]] = [
        {
            "type": "DatasetObject",
            "name": "g1_twin_table_visual",
            "category": str(category),
            "model": str(model),
            "bounding_box": [width, depth, height],
            "visible": True,
            "fixed_base": True,
            "visual_only": True,
            "include_default_states": False,
            # Corrected to bounding-box centre after the environment loads.
            "position": [float(center[0]), float(center[1]), float(top_z_m - height * 0.5)],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }
    ]
    if not include_collision_proxy:
        return configs

    tabletop_thickness = min(0.06, max(0.035, height * 0.07))
    leg_width = min(0.07, max(0.045, min(width, depth) * 0.075))
    leg_height = max(0.05, top_z_m - tabletop_thickness)
    proxy_specs = [
        (
            "g1_twin_table_collision_top",
            (width, depth, tabletop_thickness),
            (float(center[0]), float(center[1]), top_z_m - tabletop_thickness * 0.5),
        )
    ]
    leg_x = width * 0.5 - leg_width * 1.1
    leg_y = depth * 0.5 - leg_width * 1.1
    for index, (offset_x, offset_y) in enumerate(
        ((-leg_x, -leg_y), (-leg_x, leg_y), (leg_x, -leg_y), (leg_x, leg_y)),
        start=1,
    ):
        proxy_specs.append(
            (
                f"g1_twin_table_collision_leg_{index}",
                (leg_width, leg_width, leg_height),
                (float(center[0] + offset_x), float(center[1] + offset_y), leg_height * 0.5),
            )
        )
    for name, scale, position in proxy_specs:
        configs.append(
            {
                "type": "PrimitiveObject",
                "name": name,
                "category": "twin_collision_proxy",
                "primitive_type": "Cube",
                "scale": list(scale),
                "rgba": [0.10, 0.55, 0.85, 0.0],
                "visible": False,
                "fixed_base": True,
                "visual_only": False,
                "kinematic_only": True,
                "include_default_states": False,
                "position": list(position),
                "orientation": [0.0, 0.0, 0.0, 1.0],
            }
        )
    return configs


def table_bbox_center_m(
    center_xy_m: Sequence[float], top_z_m: float, size_m: Sequence[float]
) -> np.ndarray:
    center = np.asarray(center_xy_m, dtype=np.float32)
    size = np.asarray(size_m, dtype=np.float32)
    if center.shape != (2,) or size.shape != (3,):
        raise ValueError("invalid table centre or size")
    return np.asarray([center[0], center[1], float(top_z_m) - size[2] * 0.5], dtype=np.float32)


__all__ = [
    "DEFAULT_TABLE_CATEGORY",
    "DEFAULT_TABLE_MODEL",
    "DEFAULT_TABLE_SIZE_M",
    "round_table_scene_object_configs",
    "table_bbox_center_m",
    "table_scene_object_configs",
]
