from __future__ import annotations

import numpy as np

from dream.twin.g1_ground_consistency import (
    GroundConsistencyConfig,
    audit_rgbd_ground_consistency,
)
from dream.twin.nvblox_geometry_quality import audit_mesh_ground_geometry


def grid_mesh(z_function) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-2.0, 2.0, 25)
    ys = np.linspace(-2.0, 2.0, 25)
    vertices = np.array(
        [[x, y, z_function(x, y)] for x in xs for y in ys], dtype=np.float32
    )
    faces = []
    width = len(ys)
    for x in range(len(xs) - 1):
        for y in range(len(ys) - 1):
            a = x * width + y
            b = a + 1
            c = a + width
            d = c + 1
            faces.extend(((a, c, b), (b, c, d)))
    return vertices, np.asarray(faces, dtype=np.int32)


def test_flat_mesh_passes_ground_quality_gate() -> None:
    vertices, faces = grid_mesh(lambda _x, _y: 0.0)
    report = audit_mesh_ground_geometry(vertices, faces)
    assert report["status"] == "PASS"
    assert report["safe_to_display_as_environment"] is True


def test_bowl_mesh_fails_ground_quality_gate() -> None:
    vertices, faces = grid_mesh(lambda x, y: 0.12 * (x * x + y * y))
    report = audit_mesh_ground_geometry(vertices, faces)
    assert report["status"] == "FAIL"
    assert "lower_surface_plane_residual_too_large" in report["blockers"]


def synthetic_floor_depth(
    world_T_camera: np.ndarray, intrinsics: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    height, width = shape
    rows, cols = np.indices(shape)
    rays = np.stack(
        (
            (cols - intrinsics[0, 2]) / intrinsics[0, 0],
            (rows - intrinsics[1, 2]) / intrinsics[1, 1],
            np.ones(shape),
        ),
        axis=-1,
    )
    origins_z = float(world_T_camera[2, 3])
    ray_world_z = rays @ world_T_camera[:3, 2]
    depth_m = -origins_z / ray_world_z
    depth_m[(ray_world_z >= -1.0e-6) | (depth_m <= 0.0)] = 0.0
    return np.rint(depth_m * 1000.0).astype(np.uint16)


def test_rgbd_pose_ground_gate_accepts_consistent_floor() -> None:
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    world_T_camera = np.eye(4)
    world_T_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
    world_T_camera[2, 3] = 1.0
    depth = synthetic_floor_depth(world_T_camera, k, (240, 320))
    report = audit_rgbd_ground_consistency(
        depth,
        k,
        world_T_camera,
        config=GroundConsistencyConfig(maximum_points=3000),
    )
    assert report["status"] == "PASS"
    assert report["world_tilt_deg"] < 0.1


def test_rgbd_pose_ground_gate_rejects_wrong_camera_rotation() -> None:
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    true_pose = np.eye(4)
    true_pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    true_pose[2, 3] = 1.0
    depth = synthetic_floor_depth(true_pose, k, (240, 320))
    angle = np.deg2rad(20.0)
    wrong_pose = true_pose.copy()
    wrong_pose[:3, :3] = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]]
    ) @ true_pose[:3, :3]
    report = audit_rgbd_ground_consistency(
        depth,
        k,
        wrong_pose,
        config=GroundConsistencyConfig(maximum_points=3000),
    )
    assert report["status"] == "FAIL"
    assert "world_ground_tilt_too_large" in report["blockers"]
