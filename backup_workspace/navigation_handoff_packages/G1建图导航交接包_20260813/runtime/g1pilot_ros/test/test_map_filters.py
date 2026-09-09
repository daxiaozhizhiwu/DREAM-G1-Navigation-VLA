import numpy as np
import pytest

from g1pilot.navigation.map_filters import (
    occupancy_support_mask_from_world_points,
    persistent_spatial_voxel_points,
    remove_isolated_occupied_cells,
    remove_unsupported_small_occupied_components,
)


def test_world_obstacle_support_projection_honors_map_origin_yaw():
    support = occupancy_support_mask_from_world_points(
        [[9.5, 21.5], [9.5, 20.5], [100.0, 100.0]],
        width=4,
        height=4,
        resolution=1.0,
        origin_x=10.0,
        origin_y=20.0,
        origin_yaw=np.pi / 2.0,
    )
    assert np.argwhere(support).tolist() == [[0, 0], [0, 1]]


def test_occupancy_filter_removes_only_single_cell_speckles():
    grid = np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 100, 0, 100, 100, 0],
        [0, 0, 0, 0, 0, 0],
        [-1, -1, 0, 100, 0, 0],
    ], dtype=np.int8)
    filtered, removed = remove_isolated_occupied_cells(
        grid.reshape(-1), width=6, height=4
    )
    filtered = filtered.reshape(4, 6)
    assert removed == 2
    assert filtered[1, 1] == 0
    assert filtered[3, 3] == 0
    assert filtered[1, 3] == 100
    assert filtered[1, 4] == 100
    assert np.array_equal(filtered[3, :2], [-1, -1])


def test_occupancy_filter_rejects_bad_dimensions():
    with pytest.raises(ValueError, match="expected 6"):
        remove_isolated_occupied_cells([0, 100], width=3, height=2)


def test_small_component_filter_removes_only_unsupported_tiny_clusters():
    grid = np.zeros((6, 9), dtype=np.int8)
    grid[1, 1:3] = 100  # Unsupported two-cell ground speckle.
    grid[1:3, 5:7] = 100  # Supported four-cell small obstacle.
    grid[4, 1:6] = 100  # Unsupported but sufficiently large thin wall.
    grid[0, 8] = -1
    support = np.zeros_like(grid, dtype=bool)
    support[3, 7] = True  # One-cell tolerance reaches the four-cell object.

    filtered, removed_cells, removed_components = (
        remove_unsupported_small_occupied_components(
            grid.reshape(-1), width=9, height=6, support_mask=support
        )
    )
    filtered = filtered.reshape(grid.shape)
    assert removed_cells == 2
    assert removed_components == 1
    assert np.all(filtered[1, 1:3] == 0)
    assert np.all(filtered[1:3, 5:7] == 100)
    assert np.all(filtered[4, 1:6] == 100)
    assert filtered[0, 8] == -1


def test_small_component_filter_can_disable_support_tolerance():
    grid = np.array([[100, 100, 0]], dtype=np.int8)
    support = np.array([[False, False, True]])
    filtered, removed_cells, removed_components = (
        remove_unsupported_small_occupied_components(
            grid, width=3, height=1, support_mask=support,
            support_radius_cells=0,
        )
    )
    assert np.array_equal(filtered, [0, 0, 0])
    assert (removed_cells, removed_components) == (2, 1)


def test_small_component_filter_rejects_bad_support_shape():
    with pytest.raises(ValueError, match="support mask"):
        remove_unsupported_small_occupied_components(
            [0, 100], width=2, height=1,
            support_mask=np.zeros((2, 1), dtype=bool),
        )


def test_voxel_filter_requires_temporal_and_airborne_spatial_support():
    voxels = {
        # Three persistent voxels in one 6-cm cell: retained obstacle surface.
        (0, 0, 10): [0.01, 0.01, 0.21, 1],
        (1, 0, 10): [0.03, 0.01, 0.21, 1],
        (2, 0, 10): [0.05, 0.01, 0.21, 1],
        # A persistent but spatially isolated airborne return: rejected.
        (15, 15, 10): [0.31, 0.31, 0.21, 1],
        # Floor geometry is retained even when spatially isolated.
        (18, 18, 2): [0.37, 0.37, 0.05, 1],
        # Spatially supported but observed in too few scans: rejected.
        (30, 0, 10): [0.61, 0.01, 0.21, 1],
    }
    confirmations = {
        (0, 0, 3): 4,
        (5, 5, 3): 4,
        (6, 6, 0): 4,
        (10, 0, 3): 2,
    }
    points, rejected_spatial = persistent_spatial_voxel_points(
        voxels,
        confirmations,
        confirmation_ratio=3,
        minimum_scan_observations=3,
        floor_max_z=0.12,
        minimum_air_voxels_per_confirmation_cell=3,
    )
    assert rejected_spatial == 1
    assert points.shape == (4, 4)
    assert np.count_nonzero(points[:, 2] > 0.12) == 3
    assert np.count_nonzero(points[:, 2] <= 0.12) == 1
