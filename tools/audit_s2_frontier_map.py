#!/usr/bin/env python3
"""Audit an exported S2 PGM with the deployed frontier-selection policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = ROOT / "deploy" / "s2_bridge" / "final_20260731"
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from tools.s2_frontier_explorer import (  # noqa: E402
    path_from_tree,
    reachable_free_tree,
    select_frontier_goal,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgm", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--min-frontier-cells", type=int, default=10)
    parser.add_argument("--goal-clearance-m", type=float, default=0.30)
    parser.add_argument("--min-goal-distance-m", type=float, default=0.60)
    parser.add_argument("--max-goal-distance-m", type=float, default=1.50)
    parser.add_argument("--frontier-standoff-m", type=float, default=0.60)
    return parser.parse_args()


def read_p5(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        if handle.readline().strip() != b"P5":
            raise ValueError(f"{path} is not a binary P5 PGM")

        tokens: list[bytes] = []
        while len(tokens) < 3:
            line = handle.readline()
            if not line:
                raise ValueError(f"{path} has a truncated PGM header")
            line = line.split(b"#", 1)[0]
            tokens.extend(line.split())

        width, height, maximum = map(int, tokens[:3])
        if maximum != 255:
            raise ValueError(f"unsupported PGM maximum value: {maximum}")
        payload = handle.read(width * height)
        if len(payload) != width * height:
            raise ValueError(f"{path} has a truncated PGM payload")
    return np.frombuffer(payload, dtype=np.uint8).reshape(height, width)


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    image = np.flipud(read_p5(args.pgm))
    grid = np.full(image.shape, -1, dtype=np.int16)
    grid[image >= 250] = 0
    grid[image <= 10] = 100

    resolution = float(metadata["resolution_m"])
    origin_x, origin_y = map(float, metadata["origin"][:2])
    robot_x, robot_y = map(float, metadata["robot_xyt"][:2])
    selected, stats = select_frontier_goal(
        grid=grid,
        robot_xy=(robot_x, robot_y),
        origin_x=origin_x,
        origin_y=origin_y,
        resolution=resolution,
        min_frontier_cells=int(args.min_frontier_cells),
        goal_clearance_m=float(args.goal_clearance_m),
        min_goal_distance_m=float(args.min_goal_distance_m),
        max_goal_distance_m=float(args.max_goal_distance_m),
        frontier_standoff_m=float(args.frontier_standoff_m),
    )
    selected_audit = None
    if selected is not None:
        selected_col = int(np.floor((selected[0] - origin_x) / resolution))
        selected_row = int(np.floor((selected[1] - origin_y) / resolution))
        robot_cell = (
            (robot_y - origin_y) / resolution - 0.5,
            (robot_x - origin_x) / resolution - 0.5,
        )
        clearance_cells = int(
            np.ceil(float(args.goal_clearance_m) / resolution)
        )
        _, parent_direction = reachable_free_tree(
            grid,
            robot_cell,
            clearance_cells,
        )
        selected_path = path_from_tree(
            parent_direction,
            (selected_row, selected_col),
        )
        row0 = max(0, selected_row - clearance_cells)
        row1 = min(grid.shape[0], selected_row + clearance_cells + 1)
        col0 = max(0, selected_col - clearance_cells)
        col1 = min(grid.shape[1], selected_col + clearance_cells + 1)
        clearance_window = grid[row0:row1, col0:col1]
        selected_audit = {
            "cell": [selected_row, selected_col],
            "kind": str(selected.kind),
            "yaw_rad": float(selected.yaw),
            "selector_path_distance_m": float(selected.path_distance_m),
            "euclidean_distance_m": float(
                np.hypot(selected[0] - robot_x, selected[1] - robot_y)
            ),
            "known_free_path_distance_m": (
                None
                if not selected_path
                else float(len(selected_path) - 1) * resolution
            ),
            "clearance_window_all_known_free": bool(
                clearance_window.size > 0
                and np.all(clearance_window == 0)
            ),
        }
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
    result = {
        "pgm": str(args.pgm.resolve()),
        "metadata": str(args.metadata.resolve()),
        "map_updated_at": metadata.get("map_updated_at"),
        "robot_xy": [robot_x, robot_y],
        "selected_goal": (
            None
            if selected is None
            else {
                "x": float(selected.x),
                "y": float(selected.y),
                "yaw": float(selected.yaw),
                "kind": str(selected.kind),
                "path_distance_m": float(selected.path_distance_m),
            }
        ),
        "selected_goal_audit": selected_audit,
        "stats": stats,
        "accounted_components": accounted,
        "accounting_ok": accounted == stats["components"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
