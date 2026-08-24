from __future__ import annotations

import numpy as np

from dream.twin.room_scan_demo import (
    ROOM_OPERATION_START_SEC,
    ROOM_SCAN_DURATION_SEC,
    ROOM_SIZE_M,
    full_room_object_configs,
    room_scan_pose,
)


def test_room_scan_is_large_and_returns_to_operation_pose() -> None:
    samples = [room_scan_pose(t) for t in np.linspace(0.0, ROOM_SCAN_DURATION_SEC, 401)]
    positions = np.asarray([item.root_position_m for item in samples])
    path_length = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()
    assert path_length > 10.0
    assert np.ptp(positions[:, 0]) > 4.0
    assert np.ptp(positions[:, 1]) > 3.1
    settled = room_scan_pose(ROOM_OPERATION_START_SEC + 5.0)
    assert settled.phase == "tabletop_operation"
    assert np.allclose(settled.root_position_m, (0.0, -1.58, 0.80))


def test_camera_transform_is_rigid_and_follows_head() -> None:
    for elapsed in (0.0, 7.0, 19.0, 39.9, ROOM_OPERATION_START_SEC):
        pose = room_scan_pose(elapsed)
        transform = pose.world_T_camera_cv
        assert transform.shape == (4, 4)
        assert np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3))
        assert np.isclose(np.linalg.det(transform[:3, :3]), 1.0)
        assert np.isclose(transform[2, 3], 1.55)
        assert np.linalg.norm(transform[:2, 3] - np.asarray(pose.root_position_m[:2])) < 0.11


def test_full_room_contains_four_walls_and_furniture() -> None:
    configs = full_room_object_configs()
    names = {item["name"] for item in configs}
    assert {
        "room_wall_north",
        "room_wall_south",
        "room_wall_west",
        "room_wall_east",
    }.issubset(names)
    assert len(configs) >= 8
    assert ROOM_SIZE_M == (6.0, 5.0, 2.6)
    assert all(item["visual_only"] is True for item in configs)
