from __future__ import annotations

import math

import numpy as np

from dream.relocalization import evaluate_fixed_alignment, project_transform_to_planar


def test_project_transform_to_planar_removes_tilt_and_height() -> None:
    yaw = math.radians(-37.0)
    roll = math.radians(21.0)
    pitch = math.radians(-13.0)
    rz = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    ry = np.asarray(
        [
            [math.cos(pitch), 0.0, math.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-math.sin(pitch), 0.0, math.cos(pitch)],
        ]
    )
    rx = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(roll), -math.sin(roll)],
            [0.0, math.sin(roll), math.cos(roll)],
        ]
    )
    transform = np.eye(4)
    transform[:3, :3] = rz @ ry @ rx
    transform[:3, 3] = [3.25, -1.75, 0.42]

    planar = project_transform_to_planar(transform)

    assert np.allclose(planar[:2, 3], [3.25, -1.75])
    assert planar[2, 3] == 0.0
    assert np.allclose(planar[2, :3], [0.0, 0.0, 1.0])
    assert np.allclose(planar[:2, 2], [0.0, 0.0])
    assert np.isclose(
        math.atan2(planar[1, 0], planar[0, 0]), yaw, atol=1.0e-9
    )


def test_alignment_requires_two_dimensional_spatial_support() -> None:
    x = np.linspace(-1.0, 1.0, 80)
    thin = np.stack([x, np.zeros_like(x), np.full_like(x, 0.7)], axis=1)
    thin_eval = evaluate_fixed_alignment(
        source_points=thin,
        target_points=thin,
        transform=np.eye(4),
        threshold=0.05,
        min_fitness=0.9,
        max_rmse=0.02,
        min_inlier_points=50,
        min_inlier_xy_span_m=0.5,
        min_inlier_xy_sectors=3,
    )
    assert thin_eval.fitness == 1.0
    assert not thin_eval.ok
    assert thin_eval.reason == "spatial_support_gate_failed"

    xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, 20), np.linspace(-0.8, 0.8, 18))
    patch = np.stack(
        [xx.reshape(-1), yy.reshape(-1), np.full(xx.size, 0.7)], axis=1
    )
    patch_eval = evaluate_fixed_alignment(
        source_points=patch,
        target_points=patch,
        transform=np.eye(4),
        threshold=0.05,
        min_fitness=0.9,
        max_rmse=0.02,
        min_inlier_points=300,
        min_inlier_xy_span_m=0.5,
        min_inlier_xy_sectors=3,
    )
    assert patch_eval.ok
    assert patch_eval.inlier_points == patch.shape[0]
    assert patch_eval.inlier_xy_sectors == 4
