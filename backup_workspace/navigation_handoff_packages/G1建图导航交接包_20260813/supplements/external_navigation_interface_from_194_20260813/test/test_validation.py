import math

import pytest

from g1_external_navigation.validation import (
    ANCHOR_ALIGNMENT,
    FIXED_RELOCALIZATION,
    LIVE_MAPPING,
    mode_uses_global_relocalization,
    normalize_localization_mode,
    pose_covariance_is_valid,
    pose_jump_is_valid,
    source_stamp_is_valid,
    validate_grid,
    validate_map_position,
    world_to_grid,
)


def test_navigation_modes_are_explicit_and_mutually_exclusive():
    assert normalize_localization_mode(' LIVE_MAPPING ') == LIVE_MAPPING
    assert normalize_localization_mode(ANCHOR_ALIGNMENT) == ANCHOR_ALIGNMENT
    assert mode_uses_global_relocalization(FIXED_RELOCALIZATION)
    assert not mode_uses_global_relocalization(LIVE_MAPPING)
    with pytest.raises(ValueError, match='unsupported localization mode'):
        normalize_localization_mode('move_map_and_relocalize_at_once')


def make_grid(*, yaw=0.0, cells=None):
    if cells is None:
        cells = [0] * 12
    geometry, error = validate_grid(
        frame_id='map',
        resolution=0.5,
        width=4,
        height=3,
        origin=(
            1.0,
            -2.0,
            0.0,
            0.0,
            0.0,
            math.sin(yaw / 2.0),
            math.cos(yaw / 2.0),
        ),
        cells=cells,
        expected_frame='map',
        maximum_cells=100,
    )
    assert not error
    return geometry


def test_grid_rejects_wrong_frame_and_bad_data_length():
    geometry, error = validate_grid(
        frame_id='odom',
        resolution=0.1,
        width=2,
        height=2,
        origin=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        cells=[0, 0, 0, 0],
        expected_frame='map',
        maximum_cells=100,
    )
    assert geometry is None
    assert 'frame' in error

    geometry, error = validate_grid(
        frame_id='map',
        resolution=0.1,
        width=2,
        height=2,
        origin=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        cells=[0, 0, 0],
        expected_frame='map',
        maximum_cells=100,
    )
    assert geometry is None
    assert 'expected 4' in error


def test_oriented_grid_world_conversion():
    geometry = make_grid(yaw=math.pi / 2.0)
    # Grid-local (0.25, 0.25) rotates to map (-0.25, +0.25).
    assert world_to_grid(geometry, 0.75, -1.75) == (0, 0)
    assert world_to_grid(geometry, 5.0, 5.0) is None


def test_position_rejects_unknown_and_occupied_cells():
    cells = [0] * 12
    cells[1] = -1
    cells[2] = 80
    geometry = make_grid(cells=cells)
    assert validate_map_position(
        geometry,
        1.75,
        -1.75,
        occupancy_threshold=50,
        allow_unknown=False,
    ) == 'position is in an unknown map cell'
    assert 'occupied' in validate_map_position(
        geometry,
        2.25,
        -1.75,
        occupancy_threshold=50,
        allow_unknown=False,
    )
    assert validate_map_position(
        geometry,
        1.75,
        -1.75,
        occupancy_threshold=50,
        allow_unknown=True,
    ) == ''


def test_covariance_gate_uses_planar_entries():
    covariance = [0.0] * 36
    covariance[0] = 0.01
    covariance[7] = 0.02
    covariance[35] = math.radians(5.0) ** 2
    valid, error = pose_covariance_is_valid(
        covariance,
        maximum_xy_variance=0.04,
        maximum_yaw_variance=math.radians(10.0) ** 2,
    )
    assert valid
    assert error == ''

    covariance[35] = math.radians(20.0) ** 2
    valid, error = pose_covariance_is_valid(
        covariance,
        maximum_xy_variance=0.04,
        maximum_yaw_variance=math.radians(10.0) ** 2,
    )
    assert not valid
    assert 'yaw' in error


def test_pose_jump_gate_wraps_yaw_and_rejects_translation():
    valid, _ = pose_jump_is_valid(
        (0.0, 0.0, math.radians(179.0)),
        (0.1, 0.1, math.radians(-179.0)),
        maximum_distance=0.5,
        maximum_yaw=math.radians(10.0),
    )
    assert valid

    valid, error = pose_jump_is_valid(
        (0.0, 0.0, 0.0),
        (0.8, 0.0, 0.0),
        maximum_distance=0.5,
        maximum_yaw=math.radians(30.0),
    )
    assert not valid
    assert 'jumped' in error


def test_cross_host_source_timestamp_gate():
    valid, error = source_stamp_is_valid(
        100.0,
        100.2,
        maximum_age=0.5,
        maximum_future_offset=0.1,
    )
    assert valid
    assert error == ''

    valid, error = source_stamp_is_valid(
        99.0,
        100.0,
        maximum_age=0.5,
        maximum_future_offset=0.1,
    )
    assert not valid
    assert 'stale' in error

    valid, error = source_stamp_is_valid(
        100.5,
        100.0,
        maximum_age=0.5,
        maximum_future_offset=0.1,
    )
    assert not valid
    assert 'future' in error
