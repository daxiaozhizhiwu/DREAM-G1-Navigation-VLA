import numpy as np

from g1pilot.navigation.dynamic_occupancy import (
    DynamicOccupancyMap,
    filter_occupied_outliers,
)


def test_temporal_confirmation_rejects_one_scan_speckle():
    mapper = DynamicOccupancyMap(map_size_m=10.0)
    point = np.asarray([[1.0, 0.0, 0.20]])
    assert mapper.integrate_scan((0.0, 0.0), point)["integrated"]
    first = mapper.snapshot()[0]
    assert np.count_nonzero(first == 100) == 0

    mapper.integrate_scan((0.0, 0.0), point)
    second = mapper.snapshot()[0]
    assert np.count_nonzero(second == 100) >= 1


def test_ground_returns_do_not_create_obstacles():
    mapper = DynamicOccupancyMap(map_size_m=10.0)
    ground = np.asarray([
        [1.0, 0.0, 0.02],
        [1.5, 0.2, 0.05],
        [2.0, -0.2, 0.08],
    ])
    result = mapper.integrate_scan((0.0, 0.0), ground)
    assert not result["integrated"]
    assert result["reason"] == "no_obstacle_slice"
    assert mapper.snapshot() is None


def test_ray_misses_clear_a_moved_low_obstacle():
    mapper = DynamicOccupancyMap(map_size_m=10.0)
    old = np.asarray([[1.0, 0.0, 0.20]])
    background = np.asarray([[2.0, 0.0, 0.20]])
    for _ in range(3):
        mapper.integrate_scan((0.0, 0.0), old)
    old_cell = mapper.cell(1.0, 0.0)
    assert old_cell is not None
    assert mapper.log_odds[old_cell] >= mapper.occupied_log_odds

    for _ in range(7):
        mapper.integrate_scan((0.0, 0.0), background)
    assert mapper.log_odds[old_cell] < mapper.occupied_log_odds


def test_elevated_obstacle_layer_decays_moving_object_but_keeps_wall():
    mapper = DynamicOccupancyMap(map_size_m=12.0)
    wall = np.asarray([[1.0, 0.0, 1.00]])
    old_person = np.asarray([[2.0, 0.5, 1.00]])
    for _ in range(3):
        mapper.integrate_scan(
            (0.0, 0.0), np.vstack((wall, old_person))
        )
    wall_cell = mapper.cell(1.0, 0.0)
    old_person_cell = mapper.cell(2.0, 0.5)
    assert wall_cell is not None and old_person_cell is not None
    assert mapper.overhang_log_odds[wall_cell] >= 1.10
    assert mapper.overhang_log_odds[old_person_cell] >= 1.10

    for step in range(8):
        moved_person = np.asarray([[2.0, 0.9 + 0.1 * step, 1.00]])
        mapper.integrate_scan(
            (0.0, 0.0), np.vstack((wall, moved_person))
        )
    assert mapper.overhang_log_odds[wall_cell] >= 1.10
    assert mapper.overhang_log_odds[old_person_cell] < 1.10


def test_spatial_filter_removes_sparse_known_space_noise_only():
    grid = np.zeros((9, 12), dtype=np.int8)
    grid[4, 2] = 100
    grid[4, 6:10] = 100
    grid[:, 11] = -1
    grid[3, 10] = 100
    filtered, stats = filter_occupied_outliers(grid)
    assert filtered[4, 2] == 0
    assert np.all(filtered[4, 6:10] == 100)
    assert filtered[3, 10] == 100
    assert stats["removed_sparse_cells"] == 1


def test_snapshot_is_cropped_and_origin_remains_metric_correct():
    mapper = DynamicOccupancyMap(
        resolution=0.05, map_size_m=20.0, crop_padding_m=0.50
    )
    points = np.asarray([[1.0, 0.0, 0.20], [1.0, 0.1, 0.20]])
    for _ in range(2):
        mapper.integrate_scan((0.0, 0.0), points)
    grid, origin_x, origin_y, _ = mapper.snapshot()
    assert grid.shape[0] < mapper.size
    assert grid.shape[1] < mapper.size
    row, column = mapper.cell(1.0, 0.0)
    reconstructed_x = mapper.origin_x + column * mapper.resolution
    reconstructed_y = mapper.origin_y + row * mapper.resolution
    assert origin_x <= reconstructed_x < origin_x + grid.shape[1] * 0.05
    assert origin_y <= reconstructed_y < origin_y + grid.shape[0] * 0.05
