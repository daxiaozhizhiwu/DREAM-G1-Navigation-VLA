"""Per-frame RGB-D/camera-pose consistency check for a visible floor plane."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .frame_conventions import validate_rigid_transform
from .nvblox_geometry_quality import fit_plane_ransac


@dataclass(frozen=True)
class GroundConsistencyConfig:
    depth_unit_m: float = 0.001
    minimum_depth_m: float = 0.25
    maximum_depth_m: float = 3.5
    roi_top_fraction: float = 0.15
    maximum_points: int = 6000
    minimum_points: int = 500
    ransac_threshold_m: float = 0.025
    ransac_iterations: int = 500
    minimum_inlier_ratio: float = 0.55
    maximum_plane_rms_m: float = 0.03
    maximum_world_tilt_deg: float = 3.0
    expected_ground_z_m: float = 0.0
    maximum_ground_height_error_m: float = 0.15
    random_seed: int = 17


def backproject_depth_candidates(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    config: GroundConsistencyConfig,
) -> np.ndarray:
    values = np.asarray(depth)
    if values.ndim != 2:
        raise ValueError("depth must be HxW")
    depth_m = values.astype(np.float64) * float(config.depth_unit_m)
    k = np.asarray(intrinsics, dtype=np.float64).reshape((3, 3))
    if k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
        raise ValueError("camera intrinsics have invalid focal length")
    height, width = depth_m.shape
    rows, cols = np.indices((height, width))
    valid = (
        (rows >= int(round(height * float(config.roi_top_fraction))))
        & np.isfinite(depth_m)
        & (depth_m >= float(config.minimum_depth_m))
        & (depth_m <= float(config.maximum_depth_m))
    )
    z = depth_m[valid]
    x = (cols[valid] - k[0, 2]) * z / k[0, 0]
    y = (rows[valid] - k[1, 2]) * z / k[1, 1]
    points = np.column_stack((x, y, z))
    if len(points) > int(config.maximum_points) > 0:
        rng = np.random.default_rng(int(config.random_seed))
        points = points[
            rng.choice(len(points), int(config.maximum_points), replace=False)
        ]
    return points


def audit_rgbd_ground_consistency(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    world_T_camera: np.ndarray,
    *,
    config: GroundConsistencyConfig | None = None,
) -> dict[str, Any]:
    cfg = config or GroundConsistencyConfig()
    transform = validate_rigid_transform(world_T_camera, "world_T_camera")
    points_camera = backproject_depth_candidates(depth, intrinsics, cfg)
    blockers: list[str] = []
    if len(points_camera) < int(cfg.minimum_points):
        blockers.append("insufficient_depth_points")
        return {
            "schema_version": "dream/g1-rgbd-ground-consistency/v1",
            "status": "FAIL",
            "config": asdict(cfg),
            "candidate_points": int(len(points_camera)),
            "blockers": blockers,
        }
    normal_camera, offset_camera, inliers = fit_plane_ransac(
        points_camera,
        threshold_m=cfg.ransac_threshold_m,
        iterations=cfg.ransac_iterations,
        random_seed=cfg.random_seed,
    )
    if float(np.mean(inliers)) < float(cfg.minimum_inlier_ratio):
        blockers.append("dominant_plane_inlier_ratio_too_low")
    inlier_camera = points_camera[inliers]
    inlier_world = (
        inlier_camera @ transform[:3, :3].T + transform[:3, 3]
    )
    normal_world = transform[:3, :3] @ normal_camera
    normal_world /= max(float(np.linalg.norm(normal_world)), 1.0e-12)
    if normal_world[2] < 0.0:
        normal_world = -normal_world
        normal_camera = -normal_camera
        offset_camera = -offset_camera
    centroid_world = inlier_world.mean(axis=0)
    offset_world = -float(np.dot(normal_world, centroid_world))
    residuals = np.abs(inlier_world @ normal_world + offset_world)
    rms_m = float(np.sqrt(np.mean(np.square(residuals))))
    tilt_deg = float(
        np.degrees(np.arccos(np.clip(float(normal_world[2]), -1.0, 1.0)))
    )
    ground_z_m = float(-offset_world / max(abs(normal_world[2]), 1.0e-12))
    height_error_m = abs(ground_z_m - float(cfg.expected_ground_z_m))
    if rms_m > float(cfg.maximum_plane_rms_m):
        blockers.append("dominant_plane_rms_too_large")
    if tilt_deg > float(cfg.maximum_world_tilt_deg):
        blockers.append("world_ground_tilt_too_large")
    if height_error_m > float(cfg.maximum_ground_height_error_m):
        blockers.append("world_ground_height_error_too_large")
    return {
        "schema_version": "dream/g1-rgbd-ground-consistency/v1",
        "status": "PASS" if not blockers else "FAIL",
        "config": asdict(cfg),
        "candidate_points": int(len(points_camera)),
        "inlier_points": int(inliers.sum()),
        "inlier_ratio": float(np.mean(inliers)),
        "normal_camera": normal_camera.astype(float).tolist(),
        "plane_offset_camera_m": float(offset_camera),
        "normal_world": normal_world.astype(float).tolist(),
        "plane_offset_world_m": offset_world,
        "world_tilt_deg": tilt_deg,
        "ground_z_m": ground_z_m,
        "ground_height_error_m": height_error_m,
        "plane_rms_m": rms_m,
        "blockers": blockers,
    }


__all__ = [
    "GroundConsistencyConfig",
    "audit_rgbd_ground_consistency",
    "backproject_depth_candidates",
]
