#!/usr/bin/env python3
"""Fail-closed autonomous frontier exploration for the S2 live occupancy mapper."""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np


class FrontierGoal(NamedTuple):
    x: float
    y: float
    yaw: float
    kind: str
    path_distance_m: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-topic", default="/s2_lidar_slam/map")
    parser.add_argument("--odom-topic", default="/s2_lidar_slam/odom")
    parser.add_argument("--action-name", default="/navigate_to_pose")
    parser.add_argument("--min-frontier-cells", type=int, default=10)
    parser.add_argument("--goal-clearance-m", type=float, default=0.20)
    parser.add_argument("--min-goal-distance-m", type=float, default=0.75)
    parser.add_argument("--max-goal-distance-m", type=float, default=7.0)
    parser.add_argument("--goal-timeout-sec", type=float, default=90.0)
    parser.add_argument("--inspection-pause-sec", type=float, default=2.0)
    parser.add_argument("--retry-radius-m", type=float, default=0.75)
    parser.add_argument("--blacklist-timeout-sec", type=float, default=300.0)
    parser.add_argument("--frontier-standoff-m", type=float, default=0.50)
    parser.add_argument("--input-timeout-sec", type=float, default=3.0)
    parser.add_argument("--max-goals", type=int, default=20)
    parser.add_argument("--startup-delay-sec", type=float, default=15.0)
    parser.add_argument("--no-frontier-cycles", type=int, default=30)
    parser.add_argument("--status-json", default="")
    parser.add_argument(
        "--execution-mode",
        choices=("preview", "real"),
        default="preview",
    )
    return parser.parse_args()


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    """Write one replace-only status snapshot for audit/display sidecars."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def frontier_mask(grid: np.ndarray) -> np.ndarray:
    """Return free cells with at least one 4-connected unknown neighbor."""
    free = grid == 0
    unknown = grid < 0
    adjacent_unknown = np.zeros_like(free)
    adjacent_unknown[1:, :] |= unknown[:-1, :]
    adjacent_unknown[:-1, :] |= unknown[1:, :]
    adjacent_unknown[:, 1:] |= unknown[:, :-1]
    adjacent_unknown[:, :-1] |= unknown[:, 1:]
    return free & adjacent_unknown


def connected_components(
    mask: np.ndarray,
    *,
    diagonal: bool = False,
) -> list[np.ndarray]:
    """Return connected foreground components.

    Frontier grouping may opt into 8-connectivity so one-cell diagonal gaps in
    a noisy live occupancy boundary do not fragment one physical frontier.
    This only changes grouping: every navigation goal is still checked against
    the original known-free grid, clearance mask and robot-connected region.
    """
    seen = np.zeros_like(mask, dtype=bool)
    components: list[np.ndarray] = []
    height, width = mask.shape
    neighbor_offsets = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]
    if diagonal:
        neighbor_offsets.extend(
            [
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ]
        )
    for start_row, start_col in np.argwhere(mask):
        if seen[start_row, start_col]:
            continue
        queue = deque([(int(start_row), int(start_col))])
        seen[start_row, start_col] = True
        cells: list[tuple[int, int]] = []
        while queue:
            row, col = queue.popleft()
            cells.append((row, col))
            for row_offset, col_offset in neighbor_offsets:
                next_row = row + row_offset
                next_col = col + col_offset
                if (
                    0 <= next_row < height
                    and 0 <= next_col < width
                    and mask[next_row, next_col]
                    and not seen[next_row, next_col]
                ):
                    seen[next_row, next_col] = True
                    queue.append((next_row, next_col))
        components.append(np.asarray(cells, dtype=np.int32))
    return components


def cells_to_world(cells: np.ndarray, origin_x: float, origin_y: float, resolution: float) -> np.ndarray:
    result = np.empty((len(cells), 2), dtype=np.float64)
    result[:, 0] = origin_x + (cells[:, 1] + 0.5) * resolution
    result[:, 1] = origin_y + (cells[:, 0] + 0.5) * resolution
    return result


def clearance_free_mask(grid: np.ndarray, clearance_cells: int) -> np.ndarray:
    """Return cells whose complete square clearance window is known free."""
    height, width = grid.shape
    radius = max(0, int(clearance_cells))
    if radius == 0:
        return grid == 0
    safe = np.zeros_like(grid, dtype=bool)
    window = 2 * radius + 1
    if height < window or width < window:
        return safe
    blocked = (grid != 0).astype(np.int32)
    integral = np.pad(blocked, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    blocked_count = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    safe[radius : height - radius, radius : width - radius] = blocked_count == 0
    return safe


def reachable_free_mask(
    grid: np.ndarray,
    robot_cell: tuple[float, float],
    clearance_cells: int = 0,
) -> np.ndarray:
    """Return clearance-safe known-free cells connected to the robot."""
    reachable, _ = reachable_free_tree(
        grid,
        robot_cell,
        clearance_cells,
    )
    return reachable


_CARDINAL_OFFSETS = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def reachable_free_tree(
    grid: np.ndarray,
    robot_cell: tuple[float, float],
    clearance_cells: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one clearance-safe BFS tree rooted at the robot.

    ``parent_direction`` stores the cardinal step from each reached cell back
    to its parent.  One int8 grid is bounded and substantially cheaper than a
    Python parent dictionary on large maps.
    """
    height, width = grid.shape
    reachable = np.zeros_like(grid, dtype=bool)
    parent_direction = np.full(grid.shape, -2, dtype=np.int8)
    if not np.isfinite(robot_cell[0]) or not np.isfinite(robot_cell[1]):
        return reachable, parent_direction
    start = (
        int(math.floor(robot_cell[0] + 0.5)),
        int(math.floor(robot_cell[1] + 0.5)),
    )
    if (
        not (0 <= start[0] < height and 0 <= start[1] < width)
        or grid[start] != 0
    ):
        return reachable, parent_direction
    safe = clearance_free_mask(grid, clearance_cells)
    queue = deque([start])
    reachable[start] = True
    parent_direction[start] = -1
    while queue:
        row, col = queue.popleft()
        for direction_index, (row_offset, col_offset) in enumerate(_CARDINAL_OFFSETS):
            next_row = row + row_offset
            next_col = col + col_offset
            if (
                0 <= next_row < height
                and 0 <= next_col < width
                and safe[next_row, next_col]
                and not reachable[next_row, next_col]
            ):
                reachable[next_row, next_col] = True
                parent_direction[next_row, next_col] = direction_index ^ 1
                queue.append((next_row, next_col))
    return reachable, parent_direction


def path_from_tree(
    parent_direction: np.ndarray,
    goal_cell: tuple[int, int],
) -> list[tuple[int, int]]:
    """Reconstruct a root-to-goal path from ``reachable_free_tree``."""
    height, width = parent_direction.shape
    current = (int(goal_cell[0]), int(goal_cell[1]))
    if (
        not (0 <= current[0] < height and 0 <= current[1] < width)
        or int(parent_direction[current]) == -2
    ):
        return []
    reverse_path: list[tuple[int, int]] = []
    for _ in range(parent_direction.size + 1):
        reverse_path.append(current)
        direction = int(parent_direction[current])
        if direction == -1:
            reverse_path.reverse()
            return reverse_path
        if not 0 <= direction < len(_CARDINAL_OFFSETS):
            return []
        row_offset, col_offset = _CARDINAL_OFFSETS[direction]
        current = (current[0] + row_offset, current[1] + col_offset)
    return []


def known_free_path(
    grid: np.ndarray,
    robot_cell: tuple[float, float],
    goal_cell: tuple[int, int],
    clearance_cells: int,
) -> list[tuple[int, int]]:
    """Find a 4-connected path through clearance-safe, observed free cells."""
    goal = (int(goal_cell[0]), int(goal_cell[1]))
    _, parent_direction = reachable_free_tree(
        grid,
        robot_cell,
        clearance_cells,
    )
    return path_from_tree(parent_direction, goal)


def bounded_progress_cell(
    path: list[tuple[int, int]],
    *,
    robot_xy: tuple[float, float],
    origin_x: float,
    origin_y: float,
    resolution: float,
    min_distance_m: float,
    max_distance_m: float,
) -> tuple[int, int] | None:
    """Return the furthest path-progress cell inside the per-goal distance bound."""
    selected: tuple[int, int] | None = None
    for path_index, (row, col) in enumerate(path[1:], start=1):
        x = origin_x + (float(col) + 0.5) * resolution
        y = origin_y + (float(row) + 0.5) * resolution
        euclidean_distance = math.hypot(x - robot_xy[0], y - robot_xy[1])
        path_distance = float(path_index) * resolution
        if path_distance > max_distance_m:
            break
        if (
            min_distance_m <= euclidean_distance <= max_distance_m
            and min_distance_m <= path_distance <= max_distance_m
        ):
            selected = (row, col)
    return selected


def sampled_component_cells(
    component: np.ndarray,
    *,
    max_samples: int = 192,
) -> np.ndarray:
    """Sample a frontier component without trusting only its centroid cell."""
    if len(component) <= max(1, int(max_samples)):
        return component
    indices = np.linspace(
        0,
        len(component) - 1,
        num=max(1, int(max_samples)),
        dtype=np.int64,
    )
    return component[indices]


def approach_cell(
    grid: np.ndarray,
    frontier_cell: np.ndarray,
    robot_cell: tuple[float, float],
    standoff_cells: float,
    clearance_cells: int,
) -> tuple[int, int] | None:
    """Choose a safe known-free cell behind a frontier, toward the robot."""
    frontier = np.asarray(frontier_cell, dtype=np.float64)
    robot = np.asarray(robot_cell, dtype=np.float64)
    direction = robot - frontier
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return None
    target = frontier + direction / norm * standoff_cells
    search_radius = max(2, int(math.ceil(standoff_cells * 0.75)))
    best: tuple[float, int, int] | None = None
    height, width = grid.shape
    for row in range(max(0, int(target[0]) - search_radius), min(height, int(target[0]) + search_radius + 1)):
        for col in range(max(0, int(target[1]) - search_radius), min(width, int(target[1]) + search_radius + 1)):
            if grid[row, col] != 0:
                continue
            if (
                row - clearance_cells < 0
                or row + clearance_cells >= height
                or col - clearance_cells < 0
                or col + clearance_cells >= width
            ):
                continue
            row0, row1 = max(0, row - clearance_cells), min(height, row + clearance_cells + 1)
            col0, col1 = max(0, col - clearance_cells), min(width, col + clearance_cells + 1)
            neighborhood = grid[row0:row1, col0:col1]
            # A navigation goal must sit wholly in observed free space. This
            # avoids Nav2 rejecting poses placed directly on the unknown edge.
            if np.any(neighborhood != 0):
                continue
            score = (row - target[0]) ** 2 + (col - target[1]) ** 2
            if best is None or score < best[0]:
                best = (float(score), row, col)
    return None if best is None else (best[1], best[2])


def select_frontier_goal(
    *,
    grid: np.ndarray,
    robot_xy: tuple[float, float],
    origin_x: float,
    origin_y: float,
    resolution: float,
    min_frontier_cells: int,
    goal_clearance_m: float,
    min_goal_distance_m: float,
    max_goal_distance_m: float,
    frontier_standoff_m: float,
    blacklist_xy: list[tuple[float, float]] | None = None,
    retry_radius_m: float = 0.35,
) -> tuple[FrontierGoal | None, dict[str, int]]:
    """Select one safe frontier or bounded progress goal with audit counters."""
    stats = {
        "frontier_cells": 0,
        "components": 0,
        "small": 0,
        "no_safe_approach": 0,
        "unreachable": 0,
        "too_near": 0,
        "distant_components": 0,
        "progress_failed": 0,
        "blacklisted": 0,
        "accepted_direct": 0,
        "accepted_progress": 0,
        "candidates": 0,
    }
    if resolution <= 0.0 or not np.all(np.isfinite(robot_xy)):
        return None, stats
    mask = frontier_mask(grid)
    stats["frontier_cells"] = int(mask.sum())
    components = connected_components(mask, diagonal=True)
    stats["components"] = len(components)
    robot_cell = (
        (robot_xy[1] - origin_y) / resolution - 0.5,
        (robot_xy[0] - origin_x) / resolution - 0.5,
    )
    clearance_cells = int(math.ceil(goal_clearance_m / resolution))
    reachable, parent_direction = reachable_free_tree(
        grid,
        robot_cell,
        clearance_cells,
    )
    blacklist = blacklist_xy or []
    candidates: list[tuple[float, FrontierGoal]] = []

    for component in components:
        if len(component) < int(min_frontier_cells):
            stats["small"] += 1
            continue

        approach_cells: dict[tuple[int, int], tuple[int, int]] = {}
        for frontier_cell in sampled_component_cells(component):
            selected_cell = approach_cell(
                grid,
                frontier_cell,
                robot_cell,
                frontier_standoff_m / resolution,
                clearance_cells,
            )
            if selected_cell is not None:
                frontier_tuple = (
                    int(frontier_cell[0]),
                    int(frontier_cell[1]),
                )
                previous = approach_cells.get(selected_cell)
                if previous is None:
                    approach_cells[selected_cell] = frontier_tuple
                else:
                    previous_distance = (
                        (previous[0] - selected_cell[0]) ** 2
                        + (previous[1] - selected_cell[1]) ** 2
                    )
                    new_distance = (
                        (frontier_tuple[0] - selected_cell[0]) ** 2
                        + (frontier_tuple[1] - selected_cell[1]) ** 2
                    )
                    if new_distance < previous_distance:
                        approach_cells[selected_cell] = frontier_tuple
        if not approach_cells:
            stats["no_safe_approach"] += 1
            continue

        reachable_approaches = [
            (cell, approach_cells[cell])
            for cell in approach_cells
            if reachable[cell]
        ]
        if not reachable_approaches:
            stats["unreachable"] += 1
            continue

        direct: list[
            tuple[
                float,
                float,
                tuple[int, int],
                tuple[int, int],
                float,
                float,
                list[tuple[int, int]],
            ]
        ] = []
        distant: list[
            tuple[
                float,
                float,
                tuple[int, int],
                tuple[int, int],
                float,
                float,
                list[tuple[int, int]],
            ]
        ] = []
        for (row, col), frontier_cell in reachable_approaches:
            x = origin_x + (float(col) + 0.5) * resolution
            y = origin_y + (float(row) + 0.5) * resolution
            euclidean_distance = math.hypot(
                x - robot_xy[0],
                y - robot_xy[1],
            )
            path = path_from_tree(parent_direction, (row, col))
            if not path:
                continue
            path_distance = float(len(path) - 1) * resolution
            record = (
                path_distance,
                euclidean_distance,
                (row, col),
                frontier_cell,
                x,
                y,
                path,
            )
            if (
                euclidean_distance < min_goal_distance_m
                or path_distance < min_goal_distance_m
            ):
                continue
            if (
                euclidean_distance <= max_goal_distance_m
                and path_distance <= max_goal_distance_m
            ):
                direct.append(record)
            else:
                distant.append(record)

        chosen: FrontierGoal | None = None
        if direct:
            (
                path_distance,
                _,
                _,
                frontier_cell,
                x,
                y,
                _,
            ) = min(
                direct,
                key=lambda item: (item[0], item[1]),
            )
            frontier_x = (
                origin_x + (float(frontier_cell[1]) + 0.5) * resolution
            )
            frontier_y = (
                origin_y + (float(frontier_cell[0]) + 0.5) * resolution
            )
            chosen = FrontierGoal(
                x=x,
                y=y,
                yaw=math.atan2(frontier_y - y, frontier_x - x),
                kind="direct",
                path_distance_m=path_distance,
            )
        elif distant:
            stats["distant_components"] += 1
            _, _, _, frontier_cell, _, _, path = min(
                distant,
                key=lambda item: (item[0], item[1]),
            )
            progress_cell = bounded_progress_cell(
                path,
                robot_xy=robot_xy,
                origin_x=origin_x,
                origin_y=origin_y,
                resolution=resolution,
                min_distance_m=min_goal_distance_m,
                max_distance_m=max_goal_distance_m,
            )
            if progress_cell is None:
                stats["progress_failed"] += 1
                continue
            row, col = progress_cell
            x = origin_x + (float(col) + 0.5) * resolution
            y = origin_y + (float(row) + 0.5) * resolution
            progress_index = path.index(progress_cell)
            route_distance = float(progress_index) * resolution
            chosen = FrontierGoal(
                x=x,
                y=y,
                # A single 4-connected path step quantizes yaw to
                # 0/+-pi/2/pi and made the real chassis repeatedly turn in
                # place as goals changed.  A progress goal is only an
                # intermediate waypoint, so use the continuous direction from
                # the current robot position to that waypoint.  Direct
                # frontier goals still face the observed unknown boundary.
                yaw=math.atan2(y - robot_xy[1], x - robot_xy[0]),
                kind="progress",
                path_distance_m=route_distance,
            )
        else:
            stats["too_near"] += 1
            continue

        x, y = chosen.x, chosen.y
        if any(
            math.hypot(x - old_x, y - old_y) < retry_radius_m
            for old_x, old_y in blacklist
        ):
            stats["blacklisted"] += 1
            continue
        score = (
            float(len(component)) * resolution
            - 0.35 * chosen.path_distance_m
        )
        candidates.append((score, chosen))
        stats[f"accepted_{chosen.kind}"] += 1

    stats["candidates"] = len(candidates)
    if not candidates:
        return None, stats
    return max(candidates, key=lambda item: item[0])[1], stats


def main() -> None:
    args = parse_args()
    import rclpy
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import NavigateToPose
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.action import ActionClient
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    class Explorer(Node):
        def __init__(self) -> None:
            super().__init__("s2_frontier_explorer")
            self.grid: OccupancyGrid | None = None
            self.robot_xy: tuple[float, float] | None = None
            self.goal_handle = None
            self.goal_pending = False
            self.cancel_requested = False
            self.cancel_when_accepted = False
            self.goal_started_at = 0.0
            self.next_goal_after = 0.0
            self.no_frontier_count = 0
            self.blacklist: list[tuple[float, float, float]] = []
            self.current_goal: FrontierGoal | None = None
            self.goals_sent = 0
            self.started_at = time.monotonic()
            self.last_map_at = 0.0
            self.last_odom_at = 0.0
            self.last_stale_warning_at = 0.0
            self.selection_round = 0
            self.last_selection_log_at = 0.0
            self.last_selection_signature = None
            self.status_path = (
                Path(args.status_json).expanduser().resolve()
                if str(args.status_json).strip()
                else None
            )
            map_qos = QoSProfile(depth=1)
            map_qos.reliability = ReliabilityPolicy.RELIABLE
            map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
            self.create_subscription(OccupancyGrid, args.map_topic, self.on_map, map_qos)
            self.create_subscription(Odometry, args.odom_topic, self.on_odom, 10)
            self.client = ActionClient(self, NavigateToPose, args.action_name)
            self.create_timer(1.0, self.tick)
            self.write_status("started")

        def write_status(self, event: str, **extra: object) -> None:
            if self.status_path is None:
                return
            now = time.monotonic()
            payload: dict[str, object] = {
                "schema_version": "dream/s2-frontier-status/v1",
                "event": str(event),
                "wall_time": time.time(),
                "execution_mode": str(args.execution_mode),
                "motion_authorized": args.execution_mode == "real",
                "goals_sent": int(self.goals_sent),
                "goal_pending": bool(self.goal_pending),
                "goal_active": self.goal_handle is not None,
                "current_goal_xy": (
                    None
                    if self.current_goal is None
                    else [float(self.current_goal.x), float(self.current_goal.y)]
                ),
                "current_goal_yaw": (
                    None
                    if self.current_goal is None
                    else float(self.current_goal.yaw)
                ),
                "current_goal_kind": (
                    None
                    if self.current_goal is None
                    else str(self.current_goal.kind)
                ),
                "map_age_sec": (
                    None
                    if self.last_map_at <= 0.0
                    else max(0.0, now - self.last_map_at)
                ),
                "odom_age_sec": (
                    None
                    if self.last_odom_at <= 0.0
                    else max(0.0, now - self.last_odom_at)
                ),
            }
            payload.update(extra)
            atomic_json(self.status_path, payload)

        def on_map(self, message: OccupancyGrid) -> None:
            self.grid = message
            self.last_map_at = time.monotonic()

        def on_odom(self, message: Odometry) -> None:
            position = message.pose.pose.position
            self.robot_xy = (float(position.x), float(position.y))
            self.last_odom_at = time.monotonic()

        def choose_goal(self) -> FrontierGoal | None:
            if self.grid is None or self.robot_xy is None:
                return None
            info = self.grid.info
            values = np.asarray(self.grid.data, dtype=np.int16).reshape(
                int(info.height), int(info.width)
            )
            now = time.monotonic()
            self.blacklist = [entry for entry in self.blacklist if entry[2] > now]
            selected, stats = select_frontier_goal(
                grid=values,
                robot_xy=self.robot_xy,
                origin_x=float(info.origin.position.x),
                origin_y=float(info.origin.position.y),
                resolution=float(info.resolution),
                min_frontier_cells=int(args.min_frontier_cells),
                goal_clearance_m=float(args.goal_clearance_m),
                min_goal_distance_m=float(args.min_goal_distance_m),
                max_goal_distance_m=float(args.max_goal_distance_m),
                frontier_standoff_m=float(args.frontier_standoff_m),
                blacklist_xy=[
                    (old_x, old_y) for old_x, old_y, _ in self.blacklist
                ],
                retry_radius_m=float(args.retry_radius_m),
            )
            self.selection_round += 1
            selected_text = (
                "none"
                if selected is None
                else (
                    f"({selected.x:.2f},{selected.y:.2f},"
                    f"yaw={selected.yaw:.2f},kind={selected.kind},"
                    f"path={selected.path_distance_m:.2f}m)"
                )
            )
            signature = (
                tuple(sorted(stats.items())),
                (
                    None
                    if selected is None
                    else (
                        round(selected.x, 2),
                        round(selected.y, 2),
                        round(selected.yaw, 2),
                        selected.kind,
                    )
                ),
            )
            if (
                signature != self.last_selection_signature
                or now - self.last_selection_log_at >= 5.0
            ):
                reject_total = (
                    stats["small"]
                    + stats["no_safe_approach"]
                    + stats["unreachable"]
                    + stats["too_near"]
                    + stats["progress_failed"]
                    + stats["blacklisted"]
                )
                accounted = (
                    reject_total
                    + stats["accepted_direct"]
                    + stats["accepted_progress"]
                )
                self.get_logger().info(
                    "Frontier scan "
                    f"round={self.selection_round} "
                    f"cells={stats['frontier_cells']} "
                    f"components={stats['components']} "
                    "reject{"
                    f"small={stats['small']},"
                    f"no_safe_approach={stats['no_safe_approach']},"
                    f"unreachable={stats['unreachable']},"
                    f"too_near={stats['too_near']},"
                    f"progress_failed={stats['progress_failed']},"
                    f"blacklisted={stats['blacklisted']}"
                    "} "
                    "accept{"
                    f"direct={stats['accepted_direct']},"
                    f"progress={stats['accepted_progress']}"
                    "} "
                    f"distant={stats['distant_components']} "
                    f"accounted={accounted}/{stats['components']} "
                    f"selected={selected_text}"
                )
                self.last_selection_signature = signature
                self.last_selection_log_at = now
            self.write_status(
                "selection",
                selected_goal_xy=(
                    None
                    if selected is None
                    else [float(selected.x), float(selected.y)]
                ),
                selected_goal_yaw=(
                    None if selected is None else float(selected.yaw)
                ),
                selected_goal_kind=(
                    None if selected is None else str(selected.kind)
                ),
                selected_goal_path_distance_m=(
                    None
                    if selected is None
                    else float(selected.path_distance_m)
                ),
                selection_stats=stats,
                selection_round=int(self.selection_round),
            )
            return selected

        def tick(self) -> None:
            now = time.monotonic()
            if (
                self.goals_sent >= max(1, int(args.max_goals))
                and self.goal_handle is None
                and not self.goal_pending
                and not self.cancel_when_accepted
                and now >= self.next_goal_after
            ):
                self.get_logger().info(
                    f"Reached the bounded goal budget ({self.goals_sent}); stopping"
                )
                self.write_status("goal_budget_reached")
                rclpy.shutdown()
                return
            if now - self.started_at < float(args.startup_delay_sec):
                return
            inputs_fresh = (
                self.last_map_at > 0.0
                and self.last_odom_at > 0.0
                and now - self.last_map_at <= float(args.input_timeout_sec)
                and now - self.last_odom_at <= float(args.input_timeout_sec)
            )
            if not inputs_fresh:
                if self.goal_handle is not None:
                    if not self.cancel_requested:
                        self.get_logger().error(
                            "Map/odometry became stale; canceling the active frontier goal"
                        )
                        self.goal_handle.cancel_goal_async()
                        self.cancel_requested = True
                elif self.goal_pending:
                    if not self.cancel_when_accepted:
                        self.get_logger().error(
                            "Map/odometry became stale while a goal was pending; "
                            "it will be canceled immediately if accepted"
                        )
                    self.cancel_when_accepted = True
                if now - self.last_stale_warning_at >= 5.0:
                    self.get_logger().warning(
                        "Waiting for fresh map and odometry before selecting a goal"
                    )
                    self.last_stale_warning_at = now
                    self.write_status("inputs_stale")
                return
            if self.goal_handle is not None:
                if (
                    not self.cancel_requested
                    and now - self.goal_started_at > float(args.goal_timeout_sec)
                ):
                    self.get_logger().warning("Frontier goal timed out; canceling it")
                    self.goal_handle.cancel_goal_async()
                    if self.current_goal is not None:
                        self.blacklist.append(
                            (
                                self.current_goal.x,
                                self.current_goal.y,
                                now + float(args.blacklist_timeout_sec),
                            )
                        )
                    self.write_status("goal_timeout_cancel_requested")
                    self.cancel_requested = True
                return
            if self.goal_pending:
                return
            if now < self.next_goal_after:
                return
            if not self.client.wait_for_server(timeout_sec=0.1):
                self.get_logger().info("Waiting for Nav2 navigate_to_pose action")
                return
            selected = self.choose_goal()
            if selected is None:
                self.no_frontier_count += 1
                if self.no_frontier_count >= int(args.no_frontier_cycles):
                    self.get_logger().info(
                        "No reachable frontier currently; waiting for map update and retry cooldown"
                    )
                    self.no_frontier_count = 0
                return
            self.no_frontier_count = 0
            x, y, yaw = selected.x, selected.y, selected.yaw
            goal = NavigateToPose.Goal()
            goal.pose = PoseStamped()
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            goal.pose.header.frame_id = "map"
            goal.pose.pose.position.x = x
            goal.pose.pose.position.y = y
            goal.pose.pose.orientation.z = math.sin(yaw * 0.5)
            goal.pose.pose.orientation.w = math.cos(yaw * 0.5)
            self.current_goal = selected
            self.goals_sent += 1
            self.get_logger().info(
                f"Exploring {selected.kind} goal "
                f"x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}, "
                f"path={selected.path_distance_m:.2f}m"
            )
            self.goal_pending = True
            self.write_status(
                "goal_dispatch_requested",
                selected_goal_xy=[float(x), float(y)],
                selected_goal_yaw=float(yaw),
                selected_goal_kind=str(selected.kind),
                selected_goal_path_distance_m=float(
                    selected.path_distance_m
                ),
            )
            future = self.client.send_goal_async(goal)
            future.add_done_callback(self.on_goal_response)

        def on_goal_response(self, future) -> None:
            self.goal_pending = False
            try:
                handle = future.result()
            except Exception as error:
                failed_goal = self.current_goal
                self.current_goal = None
                self.cancel_requested = False
                self.cancel_when_accepted = False
                self.next_goal_after = time.monotonic() + 1.0
                self.get_logger().error(
                    f"Frontier goal response failed closed: {error}"
                )
                self.write_status(
                    "goal_response_error",
                    error_type=type(error).__name__,
                    completed_goal=(
                        None
                        if failed_goal is None
                        else {
                            "x": float(failed_goal.x),
                            "y": float(failed_goal.y),
                            "yaw": float(failed_goal.yaw),
                            "kind": str(failed_goal.kind),
                            "path_distance_m": float(
                                failed_goal.path_distance_m
                            ),
                        }
                    ),
                )
                return
            if not handle.accepted:
                self.get_logger().warning("Frontier goal rejected")
                rejected_goal = self.current_goal
                if self.current_goal is not None:
                    self.blacklist.append(
                        (
                            self.current_goal.x,
                            self.current_goal.y,
                            time.monotonic()
                            + float(args.blacklist_timeout_sec),
                        )
                    )
                self.current_goal = None
                self.cancel_requested = False
                self.cancel_when_accepted = False
                self.next_goal_after = time.monotonic() + 1.0
                self.write_status(
                    "goal_rejected",
                    completed_goal=(
                        None
                        if rejected_goal is None
                        else {
                            "x": float(rejected_goal.x),
                            "y": float(rejected_goal.y),
                            "yaw": float(rejected_goal.yaw),
                            "kind": str(rejected_goal.kind),
                            "path_distance_m": float(
                                rejected_goal.path_distance_m
                            ),
                        }
                    ),
                )
                return
            self.goal_handle = handle
            self.goal_started_at = time.monotonic()
            self.write_status("goal_accepted")
            if self.cancel_when_accepted:
                self.get_logger().warning(
                    "Canceling a goal accepted after its inputs became stale"
                )
                self.goal_handle.cancel_goal_async()
                self.cancel_requested = True
            handle.get_result_async().add_done_callback(self.on_result)

        def on_result(self, future) -> None:
            completed_goal = self.current_goal
            result_error: Exception | None = None
            try:
                status = int(future.result().status)
            except Exception as error:
                status = -1
                result_error = error
            event = "goal_succeeded"
            if status != GoalStatus.STATUS_SUCCEEDED:
                if self.current_goal is not None:
                    self.blacklist.append(
                        (
                            self.current_goal.x,
                            self.current_goal.y,
                            time.monotonic()
                            + float(args.blacklist_timeout_sec),
                        )
                    )
                self.get_logger().warning(
                    "Frontier navigation failed, "
                    f"status={status}, "
                    f"error={type(result_error).__name__ if result_error else 'none'}"
                )
                event = "goal_failed"
            else:
                self.get_logger().info("Frontier reached; observing surroundings")
            self.goal_handle = None
            self.current_goal = None
            self.cancel_requested = False
            self.cancel_when_accepted = False
            self.next_goal_after = time.monotonic() + float(args.inspection_pause_sec)
            self.write_status(
                event,
                navigation_status=int(status),
                result_error_type=(
                    None
                    if result_error is None
                    else type(result_error).__name__
                ),
                completed_goal=(
                    None
                    if completed_goal is None
                    else {
                        "x": float(completed_goal.x),
                        "y": float(completed_goal.y),
                        "yaw": float(completed_goal.yaw),
                        "kind": str(completed_goal.kind),
                        "path_distance_m": float(
                            completed_goal.path_distance_m
                        ),
                    }
                ),
            )

        def mark_stopped(self) -> None:
            interrupted_goal = self.current_goal
            self.goal_handle = None
            self.goal_pending = False
            self.current_goal = None
            self.cancel_requested = False
            self.cancel_when_accepted = False
            self.write_status(
                "explorer_stopped",
                interrupted_goal=(
                    None
                    if interrupted_goal is None
                    else {
                        "x": float(interrupted_goal.x),
                        "y": float(interrupted_goal.y),
                        "yaw": float(interrupted_goal.yaw),
                        "kind": str(interrupted_goal.kind),
                        "path_distance_m": float(
                            interrupted_goal.path_distance_m
                        ),
                    }
                ),
            )

    rclpy.init()
    node = Explorer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.mark_stopped()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
