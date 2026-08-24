"""Simulation-only Coke-can scenario using the measured runtime asset.

Ground-truth poses are owned by the RGB-D source process.  They are never
included in the estimator transport and are only published to the isolated
evaluation endpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .pose_validation_demo import (
    BottleSpec,
    TABLE_CENTER_Z_M,
    TABLE_SIZE_M,
    TABLE_SURFACE_Z_M,
    pose_matrix,
)


COKE_CAN_ASSET_ID = "coke_can_v1"
COKE_CAN_SEMANTIC_CLASS = "cola_can"
COKE_CAN_EXTENTS_M = (0.058, 0.058, 0.096)
COKE_CAN_DIAMETER_M = 0.058
COKE_CAN_HEIGHT_M = 0.096
COKE_CAN_PHASE_DURATION_SEC = 16.0


COKE_CAN_SOURCE_SPECS = tuple(
    BottleSpec(
        object_id=truth_id,
        semantic_class=COKE_CAN_SEMANTIC_CLASS,
        color_rgb=(194, 36, 42),
        initial_position_m=(x, 0.04, TABLE_SURFACE_Z_M),
        motion_variant=variant,
    )
    for truth_id, x, variant in zip(
        ("truth_instance_a", "truth_instance_b", "truth_instance_c"),
        (-0.28, 0.0, 0.28),
        (0, 1, 2),
        strict=True,
    )
)


def _smoothstep(value: float) -> float:
    bounded = min(1.0, max(0.0, float(value)))
    return bounded * bounded * (3.0 - 2.0 * bounded)


def _keyframes(spec: BottleSpec) -> list[tuple[float, np.ndarray, np.ndarray]]:
    initial = np.asarray(spec.initial_position_m, dtype=np.float64)
    variants = (
        [
            (0.0, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0)),
            (3.0, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0)),
            (5.0, (0.02, 0.02, 0.24), (40.0, 10.0, 60.0)),
            (7.5, (0.22, 0.15, 0.31), (95.0, -30.0, 135.0)),
            (10.0, (-0.16, 0.22, 0.37), (165.0, 35.0, 225.0)),
            (12.5, (0.12, -0.12, 0.20), (255.0, -20.0, 310.0)),
            (15.0, (0.00, 0.00, 0.00), (360.0, 0.0, 360.0)),
            (16.0, (0.00, 0.00, 0.00), (360.0, 0.0, 360.0)),
        ],
        [
            (0.0, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0)),
            (3.0, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0)),
            (5.0, (-0.03, -0.02, 0.21), (-35.0, 42.0, -55.0)),
            (7.5, (-0.20, 0.17, 0.35), (-105.0, 68.0, -140.0)),
            (10.0, (0.18, 0.19, 0.27), (-180.0, 12.0, -225.0)),
            (12.5, (-0.12, -0.14, 0.33), (-260.0, -42.0, -310.0)),
            (15.0, (0.00, 0.00, 0.00), (-360.0, 0.0, -360.0)),
            (16.0, (0.00, 0.00, 0.00), (-360.0, 0.0, -360.0)),
        ],
        [
            (0.0, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0)),
            (3.0, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0)),
            (5.0, (0.03, 0.03, 0.28), (25.0, -50.0, 70.0)),
            (7.5, (-0.22, -0.12, 0.25), (80.0, -115.0, 150.0)),
            (10.0, (0.17, 0.18, 0.39), (150.0, -170.0, 230.0)),
            (12.5, (-0.15, 0.21, 0.18), (235.0, -100.0, 315.0)),
            (15.0, (0.00, 0.00, 0.00), (360.0, 0.0, 360.0)),
            (16.0, (0.00, 0.00, 0.00), (360.0, 0.0, 360.0)),
        ],
    )
    return [
        (
            stamp,
            initial + np.asarray(offset, dtype=np.float64),
            Rotation.from_euler("xyz", angles, degrees=True).as_quat(),
        )
        for stamp, offset, angles in variants[spec.motion_variant]
    ]


def interpolate_coke_can_pose(spec: BottleSpec, phase_time_sec: float) -> np.ndarray:
    keyframes = _keyframes(spec)
    stamp = min(COKE_CAN_PHASE_DURATION_SEC, max(0.0, float(phase_time_sec)))
    for left, right in zip(keyframes, keyframes[1:]):
        if stamp <= right[0] + 1.0e-9:
            alpha = _smoothstep((stamp - left[0]) / (right[0] - left[0]))
            position = (1.0 - alpha) * left[1] + alpha * right[1]
            rotations = Rotation.from_quat(np.stack([left[2], right[2]], axis=0))
            quaternion = Slerp([0.0, 1.0], rotations)([alpha]).as_quat()[0]
            return pose_matrix(position, quaternion)
    return pose_matrix(keyframes[-1][1], keyframes[-1][2])


def coke_can_scenario_state(elapsed_sec: float) -> dict[str, np.ndarray]:
    duration = COKE_CAN_PHASE_DURATION_SEC
    bounded = min(max(0.0, float(elapsed_sec)), len(COKE_CAN_SOURCE_SPECS) * duration - 1e-9)
    active_index = min(len(COKE_CAN_SOURCE_SPECS) - 1, int(bounded // duration))
    phase_time = bounded - active_index * duration
    poses = {
        spec.object_id: pose_matrix(spec.initial_position_m, (0.0, 0.0, 0.0, 1.0))
        for spec in COKE_CAN_SOURCE_SPECS
    }
    active = COKE_CAN_SOURCE_SPECS[active_index]
    poses[active.object_id] = interpolate_coke_can_pose(active, phase_time)
    return poses


def coke_can_object_configs(
    object_ids: Sequence[str],
    visual_usd: str | Path,
    *,
    include_table: bool = True,
) -> list[dict[str, Any]]:
    if not object_ids or len(object_ids) > 32:
        raise ValueError("Coke-can object pool must contain between one and 32 ids")
    usd = Path(visual_usd).expanduser().resolve()
    if not usd.is_file():
        raise FileNotFoundError(usd)
    configs: list[dict[str, Any]] = []
    if include_table:
        configs.append(
            {
                "type": "PrimitiveObject",
                "name": "validation_table",
                "category": "coffee_table",
                "primitive_type": "Cube",
                "scale": list(TABLE_SIZE_M),
                "rgba": [0.42, 0.25, 0.12, 1.0],
                "fixed_base": True,
                "visual_only": True,
                "include_default_states": False,
                "position": [0.0, 0.04, TABLE_CENTER_Z_M],
                "orientation": [0.0, 0.0, 0.0, 1.0],
            }
        )
    for index, object_id in enumerate(object_ids):
        if index < len(COKE_CAN_SOURCE_SPECS):
            initial_position = COKE_CAN_SOURCE_SPECS[index].initial_position_m
        else:
            initial_position = (0.0, 0.04, TABLE_SURFACE_Z_M)
        configs.append(
            {
                "type": "USDObject",
                "name": object_id,
                "category": COKE_CAN_SEMANTIC_CLASS,
                "usd_path": str(usd),
                "fixed_base": True,
                "visual_only": True,
                "include_default_states": False,
                "position": list(initial_position),
                "orientation": [0.0, 0.0, 0.0, 1.0],
            }
        )
    return configs


__all__ = [
    "COKE_CAN_ASSET_ID",
    "COKE_CAN_DIAMETER_M",
    "COKE_CAN_EXTENTS_M",
    "COKE_CAN_HEIGHT_M",
    "COKE_CAN_PHASE_DURATION_SEC",
    "COKE_CAN_SEMANTIC_CLASS",
    "COKE_CAN_SOURCE_SPECS",
    "coke_can_object_configs",
    "coke_can_scenario_state",
    "interpolate_coke_can_pose",
]
