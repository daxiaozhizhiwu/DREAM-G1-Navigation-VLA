import numpy as np
import pytest

from g1pilot.navigation.pointcloud_to_occupancy import rasterize_points


def test_rasterize_marks_only_configured_obstacle_height():
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.5],
        [2.0, 2.0, 3.0],
    ], dtype=np.float32)
    grid, origin_x, origin_y = rasterize_points(
        points, 0.5, 0.0, 0.15, 2.2, 1000)
    assert grid.shape == (4, 4)
    assert np.count_nonzero(grid == 100) == 1
    assert (origin_x, origin_y) == (0.0, 0.0)


def test_rasterize_filters_single_point_noise():
    points = np.array([
        [0.10, 0.10, 0.5],
        [0.15, 0.15, 0.6],
        [1.10, 1.10, 0.5],
        [2.00, 2.00, 0.0],
    ], dtype=np.float32)
    grid, _, _ = rasterize_points(
        points, 0.5, 0.0, 0.15, 2.2, 1000, 2)
    assert np.count_nonzero(grid == 100) == 1


def test_rasterize_rejects_unbounded_grid():
    points = np.array([
        [0.0, 0.0, 0.0],
        [100.0, 100.0, 1.0],
    ], dtype=np.float32)
    with pytest.raises(ValueError, match='crop the point map'):
        rasterize_points(points, 0.1, 0.0, 0.15, 2.2, 1000)
