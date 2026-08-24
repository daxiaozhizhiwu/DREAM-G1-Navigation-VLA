"""Rigid-transform helpers using left_from_right matrix names throughout."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def finite_vector(value: Sequence[float], length: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain {length} finite values")
    return result


def validate_rigid_transform(value: np.ndarray, name: str = "transform") -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-6):
        raise ValueError(f"{name} must have homogeneous bottom row [0, 0, 0, 1]")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2.0e-3):
        raise ValueError(f"{name} rotation must be orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=2.0e-3):
        raise ValueError(f"{name} rotation must have determinant +1")
    return transform


def quaternion_xyzw_to_matrix(value: Sequence[float]) -> np.ndarray:
    x, y, z, w = finite_vector(value, 4, "quaternion_xyzw").tolist()
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1.0e-12 or not 0.99 <= norm <= 1.01:
        raise ValueError("quaternion_xyzw must be normalized within one percent")
    x, y, z, w = (component / norm for component in (x, y, z, w))
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quaternion_xyzw(value: np.ndarray) -> tuple[float, float, float, float]:
    rotation = np.eye(4, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.shape == (3, 3):
        rotation[:3, :3] = array
    elif array.shape == (4, 4):
        rotation = validate_rigid_transform(array)
    else:
        raise ValueError("rotation must be a 3x3 matrix or rigid 4x4 transform")
    r = rotation[:3, :3]
    trace = float(np.trace(r))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (r[2, 1] - r[1, 2]) / scale
        y = (r[0, 2] - r[2, 0]) / scale
        z = (r[1, 0] - r[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(r)))
        if index == 0:
            scale = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w = (r[2, 1] - r[1, 2]) / scale
            x = 0.25 * scale
            y = (r[0, 1] + r[1, 0]) / scale
            z = (r[0, 2] + r[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w = (r[0, 2] - r[2, 0]) / scale
            x = (r[0, 1] + r[1, 0]) / scale
            y = 0.25 * scale
            z = (r[1, 2] + r[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w = (r[1, 0] - r[0, 1]) / scale
            x = (r[0, 2] + r[2, 0]) / scale
            y = (r[1, 2] + r[2, 1]) / scale
            z = 0.25 * scale
    quaternion = np.asarray([x, y, z, w], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return tuple(float(component) for component in quaternion)  # type: ignore[return-value]


def pose_matrix(
    position_m: Sequence[float], quaternion_xyzw: Sequence[float]
) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = quaternion_xyzw_to_matrix(quaternion_xyzw)
    result[:3, 3] = finite_vector(position_m, 3, "position_m")
    return result


def pose_components(value: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    transform = validate_rigid_transform(value)
    position = tuple(float(component) for component in transform[:3, 3])
    return position, matrix_to_quaternion_xyzw(transform)


def invert_transform(value: np.ndarray, name: str = "transform") -> np.ndarray:
    transform = validate_rigid_transform(value, name)
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def map_from_object(
    map_from_base: np.ndarray,
    base_from_camera: np.ndarray,
    camera_from_object: np.ndarray,
) -> np.ndarray:
    return validate_rigid_transform(
        validate_rigid_transform(map_from_base, "map_T_base")
        @ validate_rigid_transform(base_from_camera, "base_T_camera")
        @ validate_rigid_transform(camera_from_object, "camera_T_object"),
        "map_T_object",
    )


def map_from_object_direct(
    map_from_camera: np.ndarray, camera_from_object: np.ndarray
) -> np.ndarray:
    return validate_rigid_transform(
        validate_rigid_transform(map_from_camera, "map_T_camera")
        @ validate_rigid_transform(camera_from_object, "camera_T_object"),
        "map_T_object",
    )


def sim_from_asset(
    sim_from_map: np.ndarray,
    map_from_object_transform: np.ndarray,
    object_from_asset: np.ndarray,
) -> np.ndarray:
    return validate_rigid_transform(
        validate_rigid_transform(sim_from_map, "sim_T_map")
        @ validate_rigid_transform(map_from_object_transform, "map_T_object")
        @ validate_rigid_transform(object_from_asset, "object_T_asset"),
        "sim_T_asset",
    )


__all__ = [
    "invert_transform",
    "map_from_object",
    "map_from_object_direct",
    "matrix_to_quaternion_xyzw",
    "pose_components",
    "pose_matrix",
    "quaternion_xyzw_to_matrix",
    "sim_from_asset",
    "validate_rigid_transform",
]
