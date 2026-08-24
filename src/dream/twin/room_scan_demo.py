"""Deterministic full-room scan geometry shared by the source and G1 replay.

The source simulator and the displayed G1 deliberately evaluate the same
trajectory function from the same source clock.  This keeps the moving RGB-D
sensor extrinsic, robot root pose, and nvblox map frame mutually consistent
without exposing object poses to either FoundationPose or the digital twin.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ROOM_SIZE_M = (6.0, 5.0, 2.6)
ROOM_SCAN_DURATION_SEC = 40.0
ROOM_SETTLE_DURATION_SEC = 5.0
ROOM_OPERATION_START_SEC = ROOM_SCAN_DURATION_SEC + ROOM_SETTLE_DURATION_SEC
ROOM_CENTER_M = np.asarray((0.0, 0.04, 0.0), dtype=np.float64)
ROOM_SCAN_RADII_M = (2.05, 1.62)
G1_ROOT_Z_M = 0.80
G1_HEAD_CAMERA_Z_M = 1.55


@dataclass(frozen=True)
class RoomScanPose:
    elapsed_sec: float
    root_position_m: tuple[float, float, float]
    root_quaternion_xyzw: tuple[float, float, float, float]
    world_T_camera_cv: np.ndarray
    camera_quaternion_opengl_xyzw: tuple[float, float, float, float]
    phase: str


def _smoothstep(value: float) -> float:
    bounded = min(1.0, max(0.0, float(value)))
    return bounded * bounded * (3.0 - 2.0 * bounded)


def look_at_camera_transform_cv(
    position_m: np.ndarray, target_m: np.ndarray
) -> np.ndarray:
    """Return world_T_camera for OpenCV axes: x right, y down, z forward."""

    position = np.asarray(position_m, dtype=np.float64).reshape(3)
    target = np.asarray(target_m, dtype=np.float64).reshape(3)
    forward = target - position
    norm = float(np.linalg.norm(forward))
    if norm <= 1.0e-9:
        raise ValueError("camera position and target must differ")
    forward /= norm
    world_up = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = float(np.linalg.norm(right))
    if right_norm <= 1.0e-9:
        raise ValueError("camera forward direction cannot be parallel to world up")
    right /= right_norm
    down = np.cross(forward, right)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = np.column_stack((right, down, forward))
    result[:3, 3] = position
    return result


def room_scan_pose(elapsed_sec: float) -> RoomScanPose:
    """Return synchronized G1 root and head-camera poses for the demo clock."""

    elapsed = max(0.0, float(elapsed_sec))
    front_position = np.asarray((0.0, -1.58, G1_ROOT_Z_M), dtype=np.float64)
    if elapsed < ROOM_SCAN_DURATION_SEC:
        phase = "large_room_scan"
        theta = -0.5 * math.pi + 2.0 * math.pi * elapsed / ROOM_SCAN_DURATION_SEC
        root_position = np.asarray(
            (
                ROOM_SCAN_RADII_M[0] * math.cos(theta),
                ROOM_CENTER_M[1] + ROOM_SCAN_RADII_M[1] * math.sin(theta),
                G1_ROOT_Z_M,
            ),
            dtype=np.float64,
        )
    elif elapsed < ROOM_OPERATION_START_SEC:
        phase = "return_to_table"
        alpha = _smoothstep(
            (elapsed - ROOM_SCAN_DURATION_SEC) / ROOM_SETTLE_DURATION_SEC
        )
        scan_end = np.asarray(
            (0.0, ROOM_CENTER_M[1] - ROOM_SCAN_RADII_M[1], G1_ROOT_Z_M),
            dtype=np.float64,
        )
        root_position = (1.0 - alpha) * scan_end + alpha * front_position
    else:
        phase = "tabletop_operation"
        root_position = front_position

    yaw = math.atan2(
        ROOM_CENTER_M[1] - float(root_position[1]),
        ROOM_CENTER_M[0] - float(root_position[0]),
    )
    root_quaternion = Rotation.from_euler("z", yaw).as_quat()
    camera_position = root_position.copy()
    camera_position[:2] += 0.10 * np.asarray((math.cos(yaw), math.sin(yaw)))
    camera_position[2] = G1_HEAD_CAMERA_Z_M
    # During the orbit, looking through the table toward the opposite wall
    # captures floor, furniture and walls.  The final pose matches the
    # tabletop operation view used for the three-can 6D validation.
    if elapsed < ROOM_SCAN_DURATION_SEC:
        # Three pitch sweeps during the orbit cover floor, furniture, and the
        # upper wall surfaces.  The initial angle still sees the table/cans so
        # FoundationPose can bootstrap before the scan begins.
        target_z = 1.15 + 0.85 * math.sin(
            6.0 * math.pi * elapsed / ROOM_SCAN_DURATION_SEC - 0.55
        )
    else:
        target_z = 0.72
    camera_target = np.asarray((0.0, 0.04, target_z), dtype=np.float64)
    world_T_camera = look_at_camera_transform_cv(camera_position, camera_target)
    cv_to_gl = np.diag((1.0, -1.0, -1.0))
    camera_quaternion = Rotation.from_matrix(
        world_T_camera[:3, :3] @ cv_to_gl
    ).as_quat()
    return RoomScanPose(
        elapsed_sec=elapsed,
        root_position_m=tuple(root_position.astype(float)),
        root_quaternion_xyzw=tuple(root_quaternion.astype(float)),
        world_T_camera_cv=world_T_camera,
        camera_quaternion_opengl_xyzw=tuple(camera_quaternion.astype(float)),
        phase=phase,
    )


def full_room_object_configs() -> list[dict[str, Any]]:
    """Return inexpensive visual-only room fixtures for online reconstruction."""

    width, depth, height = ROOM_SIZE_M

    def cube(
        name: str,
        category: str,
        scale: tuple[float, float, float],
        position: tuple[float, float, float],
        rgba: tuple[float, float, float, float],
    ) -> dict[str, Any]:
        return {
            "type": "PrimitiveObject",
            "name": name,
            "category": category,
            "primitive_type": "Cube",
            "scale": list(scale),
            "rgba": list(rgba),
            "fixed_base": True,
            "visual_only": True,
            "include_default_states": False,
            "position": list(position),
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }

    wall = (0.72, 0.76, 0.80, 1.0)
    return [
        cube("room_wall_north", "wall", (width, 0.08, height), (0.0, depth / 2.0, height / 2.0), wall),
        cube("room_wall_south", "wall", (width, 0.08, height), (0.0, -depth / 2.0, height / 2.0), wall),
        cube("room_wall_west", "wall", (0.08, depth, height), (-width / 2.0, 0.0, height / 2.0), wall),
        cube("room_wall_east", "wall", (0.08, depth, height), (width / 2.0, 0.0, height / 2.0), wall),
        cube("room_sofa", "sofa", (1.35, 0.62, 0.72), (-2.15, 1.55, 0.36), (0.15, 0.34, 0.52, 1.0)),
        cube("room_cabinet", "cabinet", (0.52, 1.15, 1.70), (2.55, 1.55, 0.85), (0.45, 0.25, 0.12, 1.0)),
        cube("room_low_console", "cabinet", (1.30, 0.38, 0.72), (1.75, -2.15, 0.36), (0.33, 0.30, 0.24, 1.0)),
        cube("room_side_table", "table", (0.62, 0.62, 0.52), (-2.45, -1.55, 0.26), (0.55, 0.35, 0.18, 1.0)),
        cube("room_partition", "partition", (0.08, 1.15, 1.65), (1.35, 1.78, 0.825), (0.38, 0.55, 0.42, 1.0)),
    ]


__all__ = [
    "G1_HEAD_CAMERA_Z_M",
    "G1_ROOT_Z_M",
    "ROOM_OPERATION_START_SEC",
    "ROOM_SCAN_DURATION_SEC",
    "ROOM_SCAN_RADII_M",
    "ROOM_SETTLE_DURATION_SEC",
    "ROOM_SIZE_M",
    "RoomScanPose",
    "full_room_object_configs",
    "look_at_camera_transform_cv",
    "room_scan_pose",
]
