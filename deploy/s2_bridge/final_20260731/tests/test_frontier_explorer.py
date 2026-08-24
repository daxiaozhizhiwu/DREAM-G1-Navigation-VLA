#!/usr/bin/env python3
# Geometry-level regression tests for the frozen fail-closed frontier selector.

import json
from pathlib import Path
import tempfile

import numpy as np

from tools.s2_frontier_explorer import (
    approach_cell,
    atomic_json,
    bounded_progress_cell,
    clearance_free_mask,
    connected_components,
    frontier_mask,
    path_from_tree,
    reachable_free_mask,
    reachable_free_tree,
    select_frontier_goal,
)


def main() -> None:
    grid = np.full((12, 12), -1, dtype=np.int16)
    grid[3:9, 3:9] = 0
    grid[5, 5] = 100
    mask = frontier_mask(grid)
    assert not mask[5, 5]
    assert int(mask.sum()) == 20
    components = connected_components(mask)
    assert len(components) == 1
    assert len(components[0]) == 20

    diagonal_mask = np.zeros((4, 4), dtype=bool)
    diagonal_mask[1, 1] = True
    diagonal_mask[2, 2] = True
    assert len(connected_components(diagonal_mask)) == 2
    assert len(connected_components(diagonal_mask, diagonal=True)) == 1
    selected = approach_cell(
        grid, np.asarray([3, 6]), (8.0, 6.0), standoff_cells=2.0, clearance_cells=0
    )
    assert selected == (5, 6)
    selected = approach_cell(
        grid, np.asarray([3, 6]), (8.0, 6.0), standoff_cells=2.0, clearance_cells=1
    )
    assert selected is not None
    row, col = selected
    assert np.all(grid[row - 1 : row + 2, col - 1 : col + 2] == 0)

    islands = np.full((9, 13), -1, dtype=np.int16)
    islands[2:7, 1:5] = 0
    islands[2:7, 8:12] = 0
    islands[:, 6] = 100
    reachable = reachable_free_mask(islands, (4.0, 2.0))
    assert np.all(reachable[2:7, 1:5])
    assert not np.any(reachable[2:7, 8:12])

    assert not np.any(reachable_free_mask(np.zeros((5, 5), dtype=np.int16), (-1.0, 2.0)))
    blocked_start = np.zeros((5, 5), dtype=np.int16)
    blocked_start[2, 2] = 100
    assert not np.any(reachable_free_mask(blocked_start, (2.0, 2.0)))

    rooms = np.full((15, 21), 100, dtype=np.int16)
    rooms[2:13, 1:8] = 0
    rooms[2:13, 13:20] = 0
    rooms[7, 8:13] = 0
    reachable = reachable_free_mask(rooms, (7.0, 4.0), clearance_cells=1)
    assert not np.any(reachable[:, 13:20])

    diagonal = np.full((5, 5), 100, dtype=np.int16)
    diagonal[1, 1] = 0
    diagonal[2, 2] = 0
    reachable = reachable_free_mask(diagonal, (1.0, 1.0))
    assert reachable[1, 1] and not reachable[2, 2]

    edge_grid = np.zeros((4, 4), dtype=np.int16)
    assert not clearance_free_mask(edge_grid, 2).any()
    edge_selected = approach_cell(
        edge_grid,
        np.asarray([0, 1]),
        (3.0, 1.0),
        standoff_cells=0.0,
        clearance_cells=2,
    )
    assert edge_selected is None

    corridor = np.full((30, 80), 100, dtype=np.int16)
    corridor[8:22, 2:70] = 0
    corridor[8:22, 70:] = -1
    corridor_robot = (0.55, 1.55)
    selected, stats = select_frontier_goal(
        grid=corridor,
        robot_xy=corridor_robot,
        origin_x=0.0,
        origin_y=0.0,
        resolution=0.10,
        min_frontier_cells=10,
        goal_clearance_m=0.30,
        min_goal_distance_m=0.60,
        max_goal_distance_m=1.50,
        frontier_standoff_m=0.60,
    )
    assert selected is not None
    assert stats["accepted_direct"] == 0
    assert stats["accepted_progress"] == 1
    assert selected.kind == "progress"
    assert selected.path_distance_m <= 1.50 + 1e-9
    assert abs(selected.yaw) <= 1e-9
    selected_col = int(np.floor(selected[0] / 0.10))
    selected_row = int(np.floor(selected[1] / 0.10))
    assert np.all(
        corridor[
            selected_row - 3 : selected_row + 4,
            selected_col - 3 : selected_col + 4,
        ]
        == 0
    )
    corridor_robot_cell = (
        corridor_robot[1] / 0.10 - 0.5,
        corridor_robot[0] / 0.10 - 0.5,
    )
    _, corridor_tree = reachable_free_tree(
        corridor,
        corridor_robot_cell,
        clearance_cells=3,
    )
    corridor_path = path_from_tree(
        corridor_tree,
        (selected_row, selected_col),
    )
    assert corridor_path
    assert (len(corridor_path) - 1) * 0.10 <= 1.50 + 1e-9
    accounted = sum(
        stats[key]
        for key in (
            "small",
            "no_safe_approach",
            "unreachable",
            "too_near",
            "progress_failed",
            "blacklisted",
            "accepted_direct",
            "accepted_progress",
        )
    )
    assert accounted == stats["components"]

    direct_selected, direct_stats = select_frontier_goal(
        grid=corridor,
        robot_xy=(5.55, 1.55),
        origin_x=0.0,
        origin_y=0.0,
        resolution=0.10,
        min_frontier_cells=10,
        goal_clearance_m=0.30,
        min_goal_distance_m=0.60,
        max_goal_distance_m=1.50,
        frontier_standoff_m=0.60,
    )
    assert direct_selected is not None
    assert direct_stats["accepted_direct"] == 1
    assert direct_selected.kind == "direct"
    assert direct_selected.path_distance_m <= 1.50 + 1e-9
    assert abs(direct_selected.yaw) <= 1e-9

    u_shape = np.full((24, 30), 100, dtype=np.int16)
    u_shape[3:6, 3:25] = 0
    u_shape[3:16, 22:25] = 0
    u_shape[13:16, 3:25] = 0
    u_shape[13:16, 2] = -1
    u_robot = (0.45, 0.45)
    u_selected, u_stats = select_frontier_goal(
        grid=u_shape,
        robot_xy=u_robot,
        origin_x=0.0,
        origin_y=0.0,
        resolution=0.10,
        min_frontier_cells=1,
        goal_clearance_m=0.0,
        min_goal_distance_m=0.60,
        max_goal_distance_m=1.50,
        frontier_standoff_m=0.0,
    )
    assert u_selected is not None
    assert u_stats["accepted_direct"] == 0
    assert u_stats["accepted_progress"] == 1
    assert u_selected.kind == "progress"
    u_col = int(np.floor(u_selected[0] / 0.10))
    u_row = int(np.floor(u_selected[1] / 0.10))
    u_robot_cell = (
        u_robot[1] / 0.10 - 0.5,
        u_robot[0] / 0.10 - 0.5,
    )
    _, u_tree = reachable_free_tree(u_shape, u_robot_cell)
    u_path = path_from_tree(u_tree, (u_row, u_col))
    assert u_path
    assert (len(u_path) - 1) * 0.10 <= 1.50 + 1e-9
    expected_yaw = np.arctan2(
        u_selected.y - u_robot[1],
        u_selected.x - u_robot[0],
    )
    assert abs(
        np.arctan2(
            np.sin(u_selected.yaw - expected_yaw),
            np.cos(u_selected.yaw - expected_yaw),
        )
    ) <= 1e-9

    bounded = bounded_progress_cell(
        u_path,
        robot_xy=u_robot,
        origin_x=0.0,
        origin_y=0.0,
        resolution=0.10,
        min_distance_m=0.60,
        max_distance_m=1.50,
    )
    assert bounded is not None

    with tempfile.TemporaryDirectory() as directory:
        status_path = Path(directory) / "frontier_status.json"
        atomic_json(
            status_path,
            {
                "schema_version": "dream/s2-frontier-status/v1",
                "event": "test",
            },
        )
        status = json.loads(status_path.read_text(encoding="utf-8"))
        assert status["event"] == "test"
    print("frontier exploration safety geometry: PASS")


if __name__ == "__main__":
    main()
