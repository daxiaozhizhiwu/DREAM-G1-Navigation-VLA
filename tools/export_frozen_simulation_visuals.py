#!/usr/bin/env python3
"""Export paper-ready visuals from one frozen DREAM simulation run.

The exporter is intentionally offline: it consumes only finalized artifacts
already stored in a frozen run and never invokes simulation, perception, VLM,
or ground-truth generation.  It produces:

* a Rerun-style static 3D semantic voxel map;
* a high-resolution LiDAR occupancy panel;
* a deterministic floor -> fixture -> fine-object hierarchy;
* an optional compact hierarchy for use in a multi-panel figure; and
* a Rerun recording containing the same final state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


BACKGROUND_RGB = (24, 29, 38)
BACKGROUND_BGR = tuple(reversed(BACKGROUND_RGB))
GRID_RGB = (60, 75, 88)
CYAN_RGB = (0, 190, 230)
RED_RGB = (235, 55, 55)
YELLOW_RGB = (255, 220, 35)
GREEN_RGB = (65, 205, 115)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--selected-fixtures",
        default="desk_1,table_2",
        help=(
            "Comma-separated fixture IDs retained in the compact relation "
            "subgraph. The full hierarchy is always exported."
        ),
    )
    parser.add_argument("--voxel-dpi", type=int, default=220)
    parser.add_argument("--voxel-point-size", type=float, default=1.35)
    parser.add_argument(
        "--lidar-display-min-hits",
        type=int,
        default=4,
        help=(
            "Minimum repeated scan hits for an occupied cell in the "
            "display-only denoised LiDAR export. The stored planner map is "
            "never modified."
        ),
    )
    parser.add_argument("--rrd-name", default="gates_seed027_final_state.rrd")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def load_ascii_rgb_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    header_lines = 0
    vertex_count: int | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            header_lines += 1
            words = line.strip().split()
            if words[:2] == ["element", "vertex"]:
                vertex_count = int(words[2])
            if line.strip() == "end_header":
                break
        else:
            raise ValueError(f"PLY header has no end_header: {path}")
    values = np.loadtxt(path, skiprows=header_lines, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] < 6:
        raise ValueError(f"Expected XYZRGB PLY, got {values.shape}: {path}")
    if vertex_count is not None and values.shape[0] != vertex_count:
        raise ValueError(
            f"PLY declares {vertex_count} vertices but stores {values.shape[0]}"
        )
    points = values[:, :3].astype(np.float32, copy=False)
    colors = np.clip(values[:, 3:6], 0, 255).astype(np.uint8)
    return points, colors


def load_trajectory(path: Path) -> np.ndarray:
    payload = load_json(path)
    positions = [
        frame.get("base_position")
        for frame in payload.get("frames", [])
        if isinstance(frame, dict) and frame.get("base_position") is not None
    ]
    trajectory = np.asarray(positions, dtype=np.float32)
    if trajectory.ndim != 2 or trajectory.shape[1] < 2:
        raise ValueError(f"Invalid robot trajectory: {path}")
    if trajectory.shape[1] == 2:
        trajectory = np.column_stack(
            [trajectory, np.zeros(trajectory.shape[0], dtype=np.float32)]
        )
    return trajectory[:, :3]


def load_occupancy(
    pgm_path: Path, yaml_path: Path
) -> tuple[np.ndarray, float, np.ndarray]:
    occupancy = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
    if occupancy is None:
        raise FileNotFoundError(f"Unable to read {pgm_path}")
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    resolution = float(metadata["resolution"])
    origin = np.asarray(metadata["origin"][:2], dtype=np.float32)
    return occupancy, resolution, origin


def replay_lidar_evidence(
    run_dir: Path,
    *,
    resolution: float,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int], int]:
    """Replay retained scans to recover per-cell hit/free evidence."""

    from dream.navigation.lidar_occupancy import SparseLidarOccupancy

    frame_paths = sorted(
        (run_dir / "01_capture" / "live_frames").glob("*.json")
    )
    if not frame_paths:
        raise FileNotFoundError(
            f"No retained LiDAR frame records below {run_dir}"
        )
    accumulator = SparseLidarOccupancy(
        resolution_m=resolution,
        min_occupied_hits=2,
        max_range_hit_ratio=0.985,
        ray_stride=1,
    )
    processed = 0
    for frame_path in frame_paths:
        frame = load_json(frame_path)
        if accumulator.update_frame(frame):
            processed += 1
    if processed == 0:
        raise RuntimeError("No retained LiDAR scan could be replayed")
    return (
        dict(accumulator.hit_counts),
        dict(accumulator.free_counts),
        processed,
    )


def persistence_filter_lidar_for_display(
    occupancy: np.ndarray,
    *,
    resolution: float,
    origin: np.ndarray,
    hit_counts: dict[tuple[int, int], int],
    free_counts: dict[tuple[int, int], int],
    minimum_hits: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Suppress low-repeat occupied cells without changing the planner map."""

    filtered = occupancy.copy()
    height, _ = occupancy.shape
    lower_grid = np.rint(origin / resolution).astype(np.int64)
    occupied_rows, occupied_cols = np.nonzero(occupancy <= 10)
    removed = 0
    removed_to_free = 0
    removed_to_unknown = 0
    retained_hits: list[int] = []
    for row, col in zip(occupied_rows.tolist(), occupied_cols.tolist()):
        grid_key = (
            int(lower_grid[0] + col),
            int(lower_grid[1] + height - 1 - row),
        )
        count = int(hit_counts.get(grid_key, 0))
        if count >= int(minimum_hits):
            retained_hits.append(count)
            continue
        removed += 1
        if int(free_counts.get(grid_key, 0)) > 0:
            filtered[row, col] = 254
            removed_to_free += 1
        else:
            filtered[row, col] = 205
            removed_to_unknown += 1
    original_occupied = int(len(occupied_rows))
    retained_occupied = original_occupied - removed
    return filtered, {
        "schema_version": "dream/lidar-display-filter/v1",
        "display_only": True,
        "planner_map_modified": False,
        "method": "retained_scan_replay_repeated_hit_threshold",
        "minimum_repeated_hits": int(minimum_hits),
        "original_occupied_cells": original_occupied,
        "retained_occupied_cells": retained_occupied,
        "removed_low_repeat_cells": int(removed),
        "removed_to_observed_free": int(removed_to_free),
        "removed_to_unknown": int(removed_to_unknown),
        "occupied_retention_ratio": (
            float(retained_occupied / original_occupied)
            if original_occupied
            else 1.0
        ),
        "minimum_retained_hit_count": (
            int(min(retained_hits)) if retained_hits else None
        ),
    }


def map_cells_to_world(
    mask: np.ndarray, resolution: float, origin: np.ndarray, z: float
) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    height = mask.shape[0]
    x = origin[0] + (cols.astype(np.float32) + 0.5) * resolution
    y = origin[1] + (
        (height - 1 - rows).astype(np.float32) + 0.5
    ) * resolution
    return np.column_stack(
        [x, y, np.full(x.shape[0], z, dtype=np.float32)]
    )


def world_to_map_pixels(
    xy: np.ndarray,
    *,
    map_shape: tuple[int, int],
    resolution: float,
    origin: np.ndarray,
    scale: float,
    offset_xy: tuple[int, int],
) -> np.ndarray:
    height = map_shape[0]
    cols = (xy[:, 0] - origin[0]) / resolution
    bottom_rows = (xy[:, 1] - origin[1]) / resolution
    rows = height - 1 - bottom_rows
    x0, y0 = offset_xy
    pixels = np.column_stack(
        [
            x0 + (cols + 0.5) * scale,
            y0 + (rows + 0.5) * scale,
        ]
    )
    return np.round(pixels).astype(np.int32)


def _draw_label(
    image: np.ndarray,
    text: str,
    xy: tuple[int, int],
    *,
    scale: float = 0.72,
    color: tuple[int, int, int] = (235, 240, 245),
    thickness: int = 2,
) -> None:
    cv2.putText(
        image,
        text,
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def render_lidar_panel(
    occupancy: np.ndarray,
    trajectory: np.ndarray,
    *,
    resolution: float,
    origin: np.ndarray,
    output_path: Path,
    target_size: int = 1800,
    show_trajectory: bool = False,
) -> np.ndarray:
    header_h = 96
    footer_h = 96
    margin = 58
    content_w = target_size - 2 * margin
    content_h = target_size - header_h - footer_h - 2 * margin
    map_h, map_w = occupancy.shape
    scale = min(content_w / map_w, content_h / map_h)
    scaled_w = max(1, int(round(map_w * scale)))
    scaled_h = max(1, int(round(map_h * scale)))
    x0 = (target_size - scaled_w) // 2
    y0 = header_h + margin + (content_h - scaled_h) // 2

    map_bgr = np.zeros((map_h, map_w, 3), dtype=np.uint8)
    map_bgr[occupancy == 205] = (184, 188, 194)
    map_bgr[occupancy >= 250] = (248, 248, 246)
    map_bgr[occupancy <= 10] = (16, 20, 27)
    enlarged = cv2.resize(
        map_bgr, (scaled_w, scaled_h), interpolation=cv2.INTER_NEAREST
    )

    panel = np.full(
        (target_size, target_size, 3), BACKGROUND_BGR, dtype=np.uint8
    )
    panel[y0 : y0 + scaled_h, x0 : x0 + scaled_w] = enlarged
    cv2.rectangle(
        panel,
        (x0 - 2, y0 - 2),
        (x0 + scaled_w + 2, y0 + scaled_h + 2),
        (105, 116, 130),
        3,
        cv2.LINE_AA,
    )

    pixels = world_to_map_pixels(
        trajectory[:, :2],
        map_shape=occupancy.shape,
        resolution=resolution,
        origin=origin,
        scale=scale,
        offset_xy=(x0, y0),
    )
    in_bounds = (
        (pixels[:, 0] >= x0)
        & (pixels[:, 0] < x0 + scaled_w)
        & (pixels[:, 1] >= y0)
        & (pixels[:, 1] < y0 + scaled_h)
    )
    valid_pixels = pixels[in_bounds]
    if valid_pixels.shape[0] >= 2 and show_trajectory:
        cv2.polylines(
            panel,
            [valid_pixels.reshape(-1, 1, 2)],
            False,
            tuple(reversed(CYAN_RGB)),
            8,
            cv2.LINE_AA,
        )
    if valid_pixels.shape[0] >= 1:
        cv2.circle(
            panel,
            tuple(valid_pixels[-1]),
            18,
            tuple(reversed(YELLOW_RGB)),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            panel,
            tuple(valid_pixels[-1]),
            22,
            (15, 19, 25),
            4,
            cv2.LINE_AA,
        )

    _draw_label(
        panel,
        "LiDAR navigation occupancy",
        (48, 58),
        scale=1.18,
        thickness=3,
    )
    _draw_label(
        panel,
        (
            f"final map | {resolution:.2f} m/cell"
            + (" | cyan: robot trajectory" if show_trajectory else "")
        ),
        (50, 88),
        scale=0.60,
        color=(168, 179, 193),
        thickness=1,
    )

    legend_y = target_size - 48
    legend_items: list[tuple[tuple[int, int, int], str]] = [
        ((184, 188, 194), "unknown"),
        ((248, 248, 246), "free"),
        ((16, 20, 27), "occupied"),
    ]
    if show_trajectory:
        legend_items.append((tuple(reversed(CYAN_RGB)), "trajectory"))
    legend_items.append((tuple(reversed(YELLOW_RGB)), "robot"))
    cursor_x = 52
    for color, text in legend_items:
        cv2.rectangle(
            panel,
            (cursor_x, legend_y - 21),
            (cursor_x + 28, legend_y + 7),
            color,
            -1,
            cv2.LINE_AA,
        )
        _draw_label(
            panel,
            text,
            (cursor_x + 39, legend_y + 4),
            scale=0.58,
            thickness=1,
        )
        cursor_x += 175 + 11 * len(text)

    cv2.imwrite(str(output_path), panel)
    return panel


def render_lidar_landscape(
    occupancy: np.ndarray,
    trajectory: np.ndarray,
    *,
    resolution: float,
    origin: np.ndarray,
    output_path: Path,
    minimum_repeated_hits: int,
    show_legend: bool,
    target_width: int = 3200,
    target_height: int = 1800,
) -> np.ndarray:
    """Render a crisp 16:9 occupancy panel, rotated to landscape."""

    portrait_bgr = np.zeros((*occupancy.shape, 3), dtype=np.uint8)
    portrait_bgr[occupancy == 205] = (184, 188, 194)
    portrait_bgr[occupancy >= 250] = (248, 248, 246)
    portrait_bgr[occupancy <= 10] = (16, 20, 27)
    rotated_bgr = cv2.rotate(portrait_bgr, cv2.ROTATE_90_CLOCKWISE)

    header_h = 122 if show_legend else 0
    footer_h = 96 if show_legend else 0
    margin_x = 64 if show_legend else 28
    margin_y = 34 if show_legend else 28
    available_w = target_width - 2 * margin_x
    available_h = target_height - header_h - footer_h - 2 * margin_y
    scale = min(
        available_w / rotated_bgr.shape[1],
        available_h / rotated_bgr.shape[0],
    )
    scaled_w = max(1, int(round(rotated_bgr.shape[1] * scale)))
    scaled_h = max(1, int(round(rotated_bgr.shape[0] * scale)))
    enlarged = cv2.resize(
        rotated_bgr,
        (scaled_w, scaled_h),
        interpolation=cv2.INTER_NEAREST,
    )
    x0 = (target_width - scaled_w) // 2
    y0 = header_h + margin_y + (available_h - scaled_h) // 2
    canvas = np.full(
        (target_height, target_width, 3), BACKGROUND_BGR, dtype=np.uint8
    )
    canvas[y0 : y0 + scaled_h, x0 : x0 + scaled_w] = enlarged
    cv2.rectangle(
        canvas,
        (x0 - 3, y0 - 3),
        (x0 + scaled_w + 3, y0 + scaled_h + 3),
        (105, 116, 130),
        4,
        cv2.LINE_AA,
    )

    # PGM coordinates are portrait. A clockwise rotation maps
    # (row, col) -> (col, original_height - 1 - row).
    map_h, _ = occupancy.shape
    final_xy = trajectory[-1, :2]
    original_col = (final_xy[0] - origin[0]) / resolution
    original_row = map_h - 1 - (final_xy[1] - origin[1]) / resolution
    rotated_col = map_h - 1 - original_row
    rotated_row = original_col
    robot_x = int(round(x0 + (rotated_col + 0.5) * scale))
    robot_y = int(round(y0 + (rotated_row + 0.5) * scale))
    if (
        x0 <= robot_x < x0 + scaled_w
        and y0 <= robot_y < y0 + scaled_h
    ):
        cv2.circle(
            canvas,
            (robot_x, robot_y),
            21,
            tuple(reversed(YELLOW_RGB)),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            (robot_x, robot_y),
            27,
            (15, 19, 25),
            5,
            cv2.LINE_AA,
        )

    if show_legend:
        _draw_label(
            canvas,
            "LiDAR navigation occupancy",
            (56, 62),
            scale=1.23,
            thickness=3,
        )
        _draw_label(
            canvas,
            (
                f"16:9 landscape | {resolution:.2f} m/cell | "
                f"display persistence >= {minimum_repeated_hits} scan hits"
            ),
            (58, 101),
            scale=0.64,
            color=(168, 179, 193),
            thickness=1,
        )
        legend_y = target_height - 43
        legend_items = [
            ((184, 188, 194), "unknown"),
            ((248, 248, 246), "free"),
            ((16, 20, 27), "occupied"),
            (tuple(reversed(YELLOW_RGB)), "robot"),
        ]
        cursor_x = 66
        for color, text in legend_items:
            cv2.rectangle(
                canvas,
                (cursor_x, legend_y - 23),
                (cursor_x + 31, legend_y + 8),
                color,
                -1,
                cv2.LINE_AA,
            )
            _draw_label(
                canvas,
                text,
                (cursor_x + 43, legend_y + 5),
                scale=0.62,
                thickness=1,
            )
            cursor_x += 230 + 12 * len(text)

    cv2.imwrite(str(output_path), canvas)
    return canvas


def _node_mapping(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = graph.get("nodes", {})
    if isinstance(nodes, dict):
        return {
            str(node_id): dict(node)
            for node_id, node in nodes.items()
            if isinstance(node, dict)
        }
    if isinstance(nodes, list):
        return {
            str(node.get("node_id")): dict(node)
            for node in nodes
            if isinstance(node, dict) and node.get("node_id")
        }
    raise ValueError("Scene graph nodes must be a dict or list")


def _short_text(value: Any, limit: int) -> str:
    text = str(value or "unknown").replace("_", " ")
    return text if len(text) <= limit else text[: max(1, limit - 3)] + "..."


def _draw_card(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    title: str,
    subtitle: str,
) -> None:
    x0, y0, x1, y1 = bbox
    cv2.rectangle(image, (x0, y0), (x1, y1), fill, -1, cv2.LINE_AA)
    cv2.rectangle(image, (x0, y0), (x1, y1), outline, 3, cv2.LINE_AA)
    _draw_label(
        image,
        _short_text(title, 24),
        (x0 + 15, y0 + 31),
        scale=0.65,
        thickness=2,
    )
    _draw_label(
        image,
        _short_text(subtitle, 31),
        (x0 + 15, y0 + 58),
        scale=0.48,
        color=(180, 191, 205),
        thickness=1,
    )


def _draw_orthogonal_arrow(
    image: np.ndarray,
    points: Iterable[tuple[int, int]],
    *,
    relation: str,
) -> None:
    pts = list(points)
    vertices = np.asarray(pts, dtype=np.int32)
    color = (172, 184, 199)
    cv2.polylines(image, [vertices], False, color, 2, cv2.LINE_AA)
    if len(pts) >= 2:
        end = np.asarray(pts[-1], dtype=np.float32)
        before = np.asarray(pts[-2], dtype=np.float32)
        delta = end - before
        length = float(np.linalg.norm(delta))
        if length > 1e-5:
            direction = delta / length
            normal = np.asarray([-direction[1], direction[0]])
            triangle = np.asarray(
                [
                    end,
                    end - 12 * direction + 6 * normal,
                    end - 12 * direction - 6 * normal,
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(image, triangle, color, cv2.LINE_AA)
    label_x = int(pts[-1][0] + 8)
    label_y = int(pts[-1][1] - 8)
    _draw_label(
        image,
        _short_text(relation, 12),
        (label_x, label_y),
        scale=0.43,
        color=(191, 201, 213),
        thickness=1,
    )


def render_relation_hierarchy(
    graph: dict[str, Any],
    output_path: Path,
    *,
    selected_fixture_ids: set[str] | None = None,
    title: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    nodes = _node_mapping(graph)
    root_id = str(graph.get("root_id") or "floor_0")
    if root_id not in nodes:
        nodes[root_id] = {
            "node_id": root_id,
            "object_id": root_id,
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
        }

    fixture_ids = sorted(
        node_id
        for node_id, node in nodes.items()
        if str(node.get("parent_id") or "") == root_id
        and (
            selected_fixture_ids is None
            or node_id in selected_fixture_ids
        )
    )
    children: dict[str, list[str]] = {node_id: [] for node_id in fixture_ids}
    for node_id, node in nodes.items():
        parent_id = str(node.get("parent_id") or "")
        if parent_id in children:
            children[parent_id].append(node_id)
    for child_ids in children.values():
        child_ids.sort(
            key=lambda node_id: (
                str(nodes[node_id].get("class_name") or ""),
                str(nodes[node_id].get("object_id") or node_id),
            )
        )

    fixture_w, fixture_h = 260, 82
    fine_w, fine_h = 184, 74
    child_gap, group_gap, group_pad = 22, 38, 28
    margin = 55

    def group_width(fixture_id: str) -> int:
        count = max(1, len(children[fixture_id]))
        child_width = count * fine_w + (count - 1) * child_gap
        return max(fixture_w + 2 * group_pad, child_width + 2 * group_pad)

    widths = {fixture_id: group_width(fixture_id) for fixture_id in fixture_ids}
    content_w = sum(widths.values()) + max(0, len(widths) - 1) * group_gap
    width = max(1100, content_w + 2 * margin)
    height = 650
    image = np.full((height, width, 3), BACKGROUND_BGR, dtype=np.uint8)
    selected_subgraph = selected_fixture_ids is not None
    _draw_label(
        image,
        title
        or (
            "SELECTED INSPECTED SUPPORTS"
            if selected_subgraph
            else "FINAL HIERARCHICAL OBJECT RELATION GRAPH"
        ),
        (34, 42),
        scale=0.86,
        thickness=2,
    )
    _draw_label(
        image,
        "LEVEL 1: FLOOR    >    LEVEL 2: LARGE OBJECTS    >    LEVEL 3: FINE OBJECTS",
        (35, 69),
        scale=0.48,
        color=(158, 171, 188),
        thickness=1,
    )

    root_bbox = (width // 2 - 145, 91, width // 2 + 145, 177)
    _draw_card(
        image,
        root_bbox,
        fill=(87, 92, 101),
        outline=(207, 213, 221),
        title=str(nodes[root_id].get("class_name") or "floor"),
        subtitle=root_id + " | root",
    )

    fixture_top = 270
    fine_top = 505
    current_x = (width - content_w) // 2
    fixture_boxes: dict[str, tuple[int, int, int, int]] = {}
    fine_boxes: dict[str, tuple[int, int, int, int]] = {}
    group_boxes: list[tuple[int, int, int, int]] = []
    for fixture_id in fixture_ids:
        local_w = widths[fixture_id]
        group_box = (
            current_x,
            fixture_top - group_pad,
            current_x + local_w,
            fine_top + fine_h + group_pad,
        )
        group_boxes.append(group_box)
        cv2.rectangle(
            image,
            (group_box[0], group_box[1]),
            (group_box[2], group_box[3]),
            (36, 43, 54),
            -1,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            image,
            (group_box[0], group_box[1]),
            (group_box[2], group_box[3]),
            (64, 79, 98),
            1,
            cv2.LINE_AA,
        )
        fixture_left = current_x + (local_w - fixture_w) // 2
        fixture_bbox = (
            fixture_left,
            fixture_top,
            fixture_left + fixture_w,
            fixture_top + fixture_h,
        )
        fixture_boxes[fixture_id] = fixture_bbox
        fixture_node = nodes[fixture_id]
        _draw_card(
            image,
            fixture_bbox,
            fill=(95, 65, 34),
            outline=(235, 173, 77),
            title=str(fixture_node.get("class_name") or "fixture"),
            subtitle=str(fixture_node.get("object_id") or fixture_id)
            + " | verified",
        )
        child_ids = children[fixture_id]
        block_w = (
            len(child_ids) * fine_w
            + max(0, len(child_ids) - 1) * child_gap
        )
        child_x = current_x + (local_w - block_w) // 2
        for index, child_id in enumerate(child_ids):
            left = child_x + index * (fine_w + child_gap)
            bbox = (left, fine_top, left + fine_w, fine_top + fine_h)
            fine_boxes[child_id] = bbox
            node = nodes[child_id]
            _draw_card(
                image,
                bbox,
                fill=(106, 48, 91),
                outline=(231, 115, 205),
                title=str(node.get("class_name") or "fine object"),
                subtitle=str(node.get("object_id") or child_id),
            )
        current_x += local_w + group_gap

    root_center_x = (root_bbox[0] + root_bbox[2]) // 2
    fixture_bus_y = 219
    fixture_centers = [
        (fixture_id, (bbox[0] + bbox[2]) // 2)
        for fixture_id, bbox in fixture_boxes.items()
    ]
    if fixture_centers:
        min_x = min(x for _, x in fixture_centers)
        max_x = max(x for _, x in fixture_centers)
        cv2.line(
            image,
            (root_center_x, root_bbox[3]),
            (root_center_x, fixture_bus_y),
            (172, 184, 199),
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            image,
            (min_x, fixture_bus_y),
            (max_x, fixture_bus_y),
            (172, 184, 199),
            2,
            cv2.LINE_AA,
        )
        for fixture_id, center_x in fixture_centers:
            bbox = fixture_boxes[fixture_id]
            _draw_orthogonal_arrow(
                image,
                [
                    (center_x, fixture_bus_y),
                    (center_x, bbox[1]),
                ],
                relation=str(
                    nodes[fixture_id].get("parent_relation") or "on"
                ),
            )

    for fixture_id, child_ids in children.items():
        fixture_bbox = fixture_boxes[fixture_id]
        fixture_center_x = (fixture_bbox[0] + fixture_bbox[2]) // 2
        fine_bus_y = fixture_bbox[3] + 71
        for child_id in child_ids:
            child_bbox = fine_boxes[child_id]
            child_center_x = (child_bbox[0] + child_bbox[2]) // 2
            _draw_orthogonal_arrow(
                image,
                [
                    (fixture_center_x, fixture_bbox[3]),
                    (fixture_center_x, fine_bus_y),
                    (child_center_x, fine_bus_y),
                    (child_center_x, child_bbox[1]),
                ],
                relation=str(nodes[child_id].get("parent_relation") or "on"),
            )

    cv2.imwrite(str(output_path), image)
    summary = {
        "root_id": root_id,
        "fixture_ids": fixture_ids,
        "fixture_count": len(fixture_ids),
        "fine_count": sum(len(value) for value in children.values()),
        "image_width": width,
        "image_height": height,
        "selected_subgraph": selected_subgraph,
    }
    return image, summary


def _fit_panel(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    *,
    margin: int = 16,
) -> np.ndarray:
    available_w = max(1, target_width - 2 * margin)
    available_h = max(1, target_height - 2 * margin)
    scale = min(available_w / image.shape[1], available_h / image.shape[0])
    new_w = max(1, int(round(image.shape[1] * scale)))
    new_h = max(1, int(round(image.shape[0] * scale)))
    interpolation = (
        cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    )
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    panel = np.full(
        (target_height, target_width, 3), BACKGROUND_BGR, dtype=np.uint8
    )
    x0 = (target_width - new_w) // 2
    y0 = (target_height - new_h) // 2
    panel[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    cv2.rectangle(
        panel,
        (1, 1),
        (target_width - 2, target_height - 2),
        (57, 69, 83),
        2,
        cv2.LINE_AA,
    )
    return panel


def compose_rerun_style_dashboard(
    *,
    voxel_path: Path,
    lidar_panel: np.ndarray,
    relation_panel: np.ndarray,
    output_path: Path,
) -> None:
    voxel = cv2.imread(str(voxel_path), cv2.IMREAD_COLOR)
    if voxel is None:
        raise FileNotFoundError(f"Unable to read rendered voxel map {voxel_path}")
    width, height = 2600, 1500
    left_w = 1660
    right_w = width - left_w
    top_h = 900
    dashboard = np.full(
        (height, width, 3), BACKGROUND_BGR, dtype=np.uint8
    )
    dashboard[:, :left_w] = _fit_panel(voxel, left_w, height, margin=8)
    dashboard[:top_h, left_w:] = _fit_panel(
        lidar_panel, right_w, top_h, margin=12
    )
    dashboard[top_h:, left_w:] = _fit_panel(
        relation_panel, right_w, height - top_h, margin=12
    )
    cv2.imwrite(str(output_path), dashboard)


def _set_3d_pane_style(axis: Any) -> None:
    pane = np.asarray(BACKGROUND_RGB, dtype=np.float32) / 255.0
    for item in (axis.xaxis, axis.yaxis, axis.zaxis):
        item.set_pane_color((*pane, 1.0))
        item._axinfo["grid"]["color"] = (
            GRID_RGB[0] / 255.0,
            GRID_RGB[1] / 255.0,
            GRID_RGB[2] / 255.0,
            0.65,
        )
        item._axinfo["grid"]["linewidth"] = 0.55


def render_voxel_map(
    points: np.ndarray,
    colors: np.ndarray,
    occupancy: np.ndarray,
    trajectory: np.ndarray,
    *,
    resolution: float,
    origin: np.ndarray,
    output_path: Path,
    dpi: int,
    point_size: float,
    show_trajectory: bool = False,
    landscape: bool = False,
    show_legend: bool = True,
) -> None:
    occupied_points = map_cells_to_world(
        occupancy <= 10, resolution, origin, z=0.035
    )
    free_points = map_cells_to_world(
        occupancy >= 250, resolution, origin, z=-0.035
    )

    figure = plt.figure(
        figsize=(16.0, 9.0) if landscape else (12.5, 9.2),
        dpi=dpi,
    )
    figure.patch.set_facecolor(
        np.asarray(BACKGROUND_RGB, dtype=np.float32) / 255.0
    )
    axis = figure.add_subplot(111, projection="3d")
    axis.set_facecolor(
        np.asarray(BACKGROUND_RGB, dtype=np.float32) / 255.0
    )
    _set_3d_pane_style(axis)

    raw_rgb = colors.astype(np.float32) / 255.0
    display_rgb = np.clip(0.25 + 0.78 * raw_rgb, 0.0, 1.0)
    axis.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=display_rgb,
        s=point_size,
        alpha=0.86,
        linewidths=0,
        depthshade=False,
    )
    axis.scatter(
        free_points[:, 0],
        free_points[:, 1],
        free_points[:, 2],
        c=[np.asarray((150, 154, 158)) / 255.0],
        s=1.4,
        alpha=0.50,
        linewidths=0,
        depthshade=False,
    )
    axis.scatter(
        occupied_points[:, 0],
        occupied_points[:, 1],
        occupied_points[:, 2],
        c=[np.asarray(RED_RGB) / 255.0],
        s=5.2,
        alpha=0.92,
        linewidths=0,
        depthshade=False,
    )
    if show_trajectory:
        trajectory_z = 0.12 if landscape else 0.075
        if landscape:
            # A dark under-stroke keeps the blue path legible over both bright
            # RGB voxels and red occupied cells without altering its geometry.
            axis.plot(
                trajectory[:, 0],
                trajectory[:, 1],
                np.full(trajectory.shape[0], trajectory_z),
                color=np.asarray(BACKGROUND_RGB) / 255.0,
                linewidth=4.0,
                alpha=0.82,
            )
        axis.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            np.full(trajectory.shape[0], trajectory_z),
            color=np.asarray(CYAN_RGB) / 255.0,
            linewidth=2.25 if landscape else 1.15,
            alpha=0.96 if landscape else 0.68,
        )
        axis.scatter(
            [trajectory[0, 0]],
            [trajectory[0, 1]],
            [0.09],
            c=[np.asarray(GREEN_RGB) / 255.0],
            s=40,
            depthshade=False,
        )
    axis.scatter(
        [trajectory[-1, 0]],
        [trajectory[-1, 1]],
        [0.10],
        c=[np.asarray(YELLOW_RGB) / 255.0],
        s=72,
        edgecolors=[np.asarray(BACKGROUND_RGB) / 255.0],
        linewidths=1.0,
        depthshade=False,
    )

    all_x = np.concatenate([points[:, 0], occupied_points[:, 0]])
    all_y = np.concatenate([points[:, 1], occupied_points[:, 1]])
    x_mid = float((all_x.min() + all_x.max()) * 0.5)
    y_mid = float((all_y.min() + all_y.max()) * 0.5)
    x_span = float(np.ptp(all_x)) * 1.08
    y_span = float(np.ptp(all_y)) * 1.08
    z_top = max(1.75, float(points[:, 2].max()) + 0.12)
    if landscape:
        axis.set_xlim(x_mid - x_span / 2, x_mid + x_span / 2)
        axis.set_ylim(y_mid - y_span / 2, y_mid + y_span / 2)
        axis.set_zlim(-0.08, z_top)
        axis.set_box_aspect((x_span, y_span, 2.5), zoom=1.25)
        axis.view_init(elev=58, azim=-15)
    else:
        side = max(x_span, y_span)
        axis.set_xlim(x_mid - side / 2, x_mid + side / 2)
        axis.set_ylim(y_mid - side / 2, y_mid + side / 2)
        axis.set_zlim(-0.08, z_top)
        axis.set_box_aspect((side, side, 2.15))
        axis.view_init(elev=59, azim=-58)
    axis.set_xlabel("x [m]", color=(0.72, 0.76, 0.80), labelpad=7)
    axis.set_ylabel("y [m]", color=(0.72, 0.76, 0.80), labelpad=7)
    axis.set_zlabel("z [m]", color=(0.72, 0.76, 0.80), labelpad=5)
    axis.tick_params(colors=(0.63, 0.68, 0.73), labelsize=7, pad=1)
    if landscape:
        figure.suptitle(
            "DREAM 3D semantic voxel map",
            color=(0.94, 0.96, 0.98),
            fontsize=21,
            fontweight="bold",
            y=0.975,
        )
    else:
        axis.set_title(
            "DREAM 3D semantic voxel map",
            color=(0.94, 0.96, 0.98),
            fontsize=17,
            fontweight="bold",
            pad=18,
        )
    legend_items = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=(0.83, 0.84, 0.86),
            markersize=7,
            label="RGB semantic voxels",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=np.asarray(RED_RGB) / 255.0,
            markersize=7,
            label="occupied cells",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=np.asarray(YELLOW_RGB) / 255.0,
            markersize=7,
            label="final robot pose",
        ),
    ]
    if show_trajectory:
        legend_items.insert(
            2,
            Line2D(
                [0],
                [0],
                color=np.asarray(CYAN_RGB) / 255.0,
                linewidth=2.2,
                label="robot trajectory",
            ),
        )
    if show_legend:
        if landscape:
            legend = figure.legend(
                handles=legend_items,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.935),
                ncol=len(legend_items),
                frameon=True,
                fontsize=9.5,
                handlelength=2.2,
                columnspacing=2.2,
            )
        else:
            legend = axis.legend(
                handles=legend_items,
                loc="upper left",
                bbox_to_anchor=(0.015, 0.985),
                frameon=True,
                fontsize=8.5,
            )
        legend.get_frame().set_facecolor((0.10, 0.13, 0.17, 0.92))
        legend.get_frame().set_edgecolor((0.35, 0.40, 0.46, 1.0))
        for text in legend.get_texts():
            text.set_color((0.90, 0.92, 0.95))

    if landscape:
        axis.set_position(
            [-0.065, 0.015, 1.015, 0.88 if show_legend else 0.94]
        )
        figure.savefig(
            output_path,
            dpi=dpi,
            facecolor=figure.get_facecolor(),
        )
    else:
        plt.subplots_adjust(
            left=0.01, right=0.99, bottom=0.01, top=0.94
        )
        figure.savefig(
            output_path,
            dpi=dpi,
            facecolor=figure.get_facecolor(),
            bbox_inches="tight",
            pad_inches=0.05,
        )
    plt.close(figure)


def coarse_nodes(graph: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = _node_mapping(graph)
    root_id = str(graph.get("root_id") or "floor_0")
    return sorted(
        [
            node
            for node in nodes.values()
            if str(node.get("parent_id") or "") == root_id
            and node.get("bbox_min") is not None
            and node.get("bbox_max") is not None
        ],
        key=lambda item: str(item.get("node_id") or ""),
    )


def write_rerun_recording(
    output_path: Path,
    *,
    points: np.ndarray,
    colors: np.ndarray,
    occupancy: np.ndarray,
    resolution: float,
    origin: np.ndarray,
    trajectory: np.ndarray,
    graph: dict[str, Any],
    lidar_panel: np.ndarray,
    relation_panel: np.ndarray,
) -> None:
    import rerun as rr
    import rerun.blueprint as rrb

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="DREAM 3D semantic map",
                origin="/world",
                background=list(BACKGROUND_RGB),
                line_grid=rrb.LineGrid3D(
                    visible=True,
                    spacing=0.5,
                    color=[55, 69, 82],
                    stroke_width=0.7,
                ),
            ),
            rrb.Vertical(
                rrb.Spatial2DView(
                    name="LiDAR navigation occupancy",
                    origin="/panels/lidar",
                ),
                rrb.Spatial2DView(
                    name="Hierarchical relation graph",
                    origin="/panels/relation",
                ),
                row_shares=[1.0, 1.0],
            ),
            column_shares=[1.85, 1.15],
        ),
        collapse_panels=True,
    )
    recording = rr.RecordingStream(
        "PBD_AG_frozen_gates_seed027",
        recording_id="gates_bedroom_seed027_final",
    )
    recording.save(output_path, default_blueprint=blueprint)
    recording.log(
        "/world/semantic_points",
        rr.Points3D(
            positions=points,
            colors=colors,
            radii=0.007,
        ),
        static=True,
    )

    occupied_points = map_cells_to_world(
        occupancy <= 10, resolution, origin, z=0.035
    )
    free_points = map_cells_to_world(
        occupancy >= 250, resolution, origin, z=-0.035
    )
    recording.log(
        "/world/occupancy/observed",
        rr.Points3D(
            positions=free_points,
            colors=[155, 155, 155],
            radii=0.008,
        ),
        static=True,
    )
    recording.log(
        "/world/occupancy/obstacles",
        rr.Points3D(
            positions=occupied_points,
            colors=list(RED_RGB),
            radii=0.018,
        ),
        static=True,
    )
    trajectory_3d = trajectory.copy()
    trajectory_3d[:, 2] = 0.075
    recording.log(
        "/world/lidar/trajectory",
        rr.LineStrips3D(
            [trajectory_3d],
            colors=[*CYAN_RGB, 105],
            radii=0.006,
        ),
        static=True,
    )
    recording.log(
        "/world/robot/start",
        rr.Points3D(
            [[trajectory[0, 0], trajectory[0, 1], 0.09]],
            colors=list(GREEN_RGB),
            radii=0.075,
        ),
        static=True,
    )
    recording.log(
        "/world/robot/final",
        rr.Points3D(
            [[trajectory[-1, 0], trajectory[-1, 1], 0.10]],
            colors=list(YELLOW_RGB),
            radii=0.085,
        ),
        static=True,
    )

    recording.log(
        "/panels/lidar",
        rr.Image(lidar_panel[:, :, ::-1]),
        static=True,
    )
    recording.log(
        "/panels/relation",
        rr.Image(relation_panel[:, :, ::-1]),
        static=True,
    )
    recording.flush()


def metric_summary(run_dir: Path) -> dict[str, Any]:
    coarse_path = (
        run_dir / "06_evaluation" / "scene_graph_metrics_finalized.json"
    )
    fine_path = run_dir / "06_evaluation" / "fine_grained_metrics.json"
    coarse = load_json(coarse_path)
    fine = load_json(fine_path)
    return {
        "coarse": {
            **dict(coarse.get("node_detection") or {}),
            "mean_center_error_m": (
                coarse.get("center_error_m") or {}
            ).get("mean"),
        },
        "fine": {
            **dict(fine.get("node_detection") or {}),
            "mean_center_error_m": (
                fine.get("center_error_m") or {}
            ).get("mean"),
        },
    }


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ply_path = run_dir / "02_mapping" / "semantic_memory_sample.ply"
    trajectory_path = run_dir / "01_capture" / "robot_trajectory.json"
    pgm_path = run_dir / "02_mapping" / "navigation" / "map.pgm"
    yaml_path = run_dir / "02_mapping" / "navigation" / "map.yaml"
    graph_path = (
        run_dir
        / "07_incremental_runs"
        / "fine_inspection"
        / "total_scene_graph"
        / "total_scene_graph.json"
    )

    points, colors = load_ascii_rgb_ply(ply_path)
    trajectory = load_trajectory(trajectory_path)
    occupancy, resolution, origin = load_occupancy(pgm_path, yaml_path)
    graph = load_json(graph_path)
    lidar_hit_counts, lidar_free_counts, lidar_replay_frames = (
        replay_lidar_evidence(run_dir, resolution=resolution)
    )
    display_occupancy, lidar_display_filter = (
        persistence_filter_lidar_for_display(
            occupancy,
            resolution=resolution,
            origin=origin,
            hit_counts=lidar_hit_counts,
            free_counts=lidar_free_counts,
            minimum_hits=args.lidar_display_min_hits,
        )
    )
    lidar_display_filter["replayed_frames"] = int(lidar_replay_frames)

    voxel_path = output_dir / "01_voxel_map_rerun_style.png"
    voxel_trajectory_path = (
        output_dir / "01b_voxel_map_with_trajectory.png"
    )
    voxel_landscape_legend_path = (
        output_dir / "01_landscape_voxel_with_legend.png"
    )
    voxel_landscape_clean_path = (
        output_dir / "01_landscape_voxel_no_legend.png"
    )
    lidar_path = output_dir / "02_lidar_occupancy_rerun_style.png"
    lidar_trajectory_path = (
        output_dir / "02b_lidar_occupancy_with_trajectory.png"
    )
    lidar_landscape_legend_path = (
        output_dir / "02_landscape_lidar_denoised_with_legend.png"
    )
    lidar_landscape_clean_path = (
        output_dir / "02_landscape_lidar_denoised_no_legend.png"
    )
    relation_path = output_dir / "03_relation_graph_full.png"
    selected_path = output_dir / "03b_relation_graph_selected_supports.png"
    dashboard_path = output_dir / "04_rerun_style_dashboard.png"
    rrd_path = output_dir / args.rrd_name

    render_voxel_map(
        points,
        colors,
        occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=voxel_path,
        dpi=args.voxel_dpi,
        point_size=args.voxel_point_size,
        show_trajectory=False,
    )
    render_voxel_map(
        points,
        colors,
        occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=voxel_trajectory_path,
        dpi=args.voxel_dpi,
        point_size=args.voxel_point_size,
        show_trajectory=True,
    )
    render_voxel_map(
        points,
        colors,
        display_occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=voxel_landscape_legend_path,
        dpi=args.voxel_dpi,
        point_size=args.voxel_point_size,
        show_trajectory=True,
        landscape=True,
        show_legend=True,
    )
    render_voxel_map(
        points,
        colors,
        display_occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=voxel_landscape_clean_path,
        dpi=args.voxel_dpi,
        point_size=args.voxel_point_size,
        show_trajectory=True,
        landscape=True,
        show_legend=False,
    )
    lidar_panel = render_lidar_panel(
        occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=lidar_path,
        show_trajectory=False,
    )
    render_lidar_panel(
        occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=lidar_trajectory_path,
        show_trajectory=True,
    )
    render_lidar_landscape(
        display_occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=lidar_landscape_legend_path,
        minimum_repeated_hits=args.lidar_display_min_hits,
        show_legend=True,
    )
    render_lidar_landscape(
        display_occupancy,
        trajectory,
        resolution=resolution,
        origin=origin,
        output_path=lidar_landscape_clean_path,
        minimum_repeated_hits=args.lidar_display_min_hits,
        show_legend=False,
    )
    _, full_graph_summary = render_relation_hierarchy(
        graph, relation_path
    )
    selected_fixture_ids = {
        value.strip()
        for value in args.selected_fixtures.split(",")
        if value.strip()
    }
    selected_panel, selected_graph_summary = render_relation_hierarchy(
        graph,
        selected_path,
        selected_fixture_ids=selected_fixture_ids,
    )
    compose_rerun_style_dashboard(
        voxel_path=voxel_path,
        lidar_panel=lidar_panel,
        relation_panel=selected_panel,
        output_path=dashboard_path,
    )
    write_rerun_recording(
        rrd_path,
        points=points,
        colors=colors,
        occupancy=occupancy,
        resolution=resolution,
        origin=origin,
        trajectory=trajectory,
        graph=graph,
        lidar_panel=lidar_panel,
        relation_panel=selected_panel,
    )

    manifest = {
        "schema_version": "dream/frozen-visual-export/v1",
        "source_run": str(run_dir),
        "selection_reason": (
            "Best complete frozen main-method rollout: coarse F1=1.000 "
            "and fine F1=0.903 with finalized fine-grained graph."
        ),
        "offline_reconstruction": True,
        "historical_rrd_available": False,
        "limitations": [
            (
                "The original online .rrd was not retained, so the output "
                "reconstructs the final state from frozen artifacts."
            ),
            (
                "The exact historical Rerun camera angle and time scrubber "
                "state cannot be recovered; geometry and graph content are "
                "taken from finalized run artifacts."
            ),
        ],
        "source_artifacts": {
            "semantic_voxels": str(ply_path),
            "trajectory": str(trajectory_path),
            "lidar_map": str(pgm_path),
            "lidar_metadata": str(yaml_path),
            "final_scene_graph": str(graph_path),
        },
        "counts": {
            "semantic_voxels": int(points.shape[0]),
            "trajectory_poses": int(trajectory.shape[0]),
            "lidar_occupied_cells": int(np.count_nonzero(occupancy <= 10)),
            "lidar_free_cells": int(np.count_nonzero(occupancy >= 250)),
            "lidar_unknown_cells": int(
                np.count_nonzero((occupancy > 10) & (occupancy < 250))
            ),
            "final_graph_nodes": int(len(_node_mapping(graph))),
            "final_graph_edges": int(len(graph.get("edges", []))),
        },
        "metrics": metric_summary(run_dir),
        "lidar_display_filter": lidar_display_filter,
        "relation_graph_full": full_graph_summary,
        "relation_graph_selected": selected_graph_summary,
        "outputs": {
            "voxel_png": str(voxel_path),
            "voxel_with_trajectory_png": str(voxel_trajectory_path),
            "voxel_landscape_with_legend_png": str(
                voxel_landscape_legend_path
            ),
            "voxel_landscape_no_legend_png": str(
                voxel_landscape_clean_path
            ),
            "lidar_png": str(lidar_path),
            "lidar_with_trajectory_png": str(lidar_trajectory_path),
            "lidar_landscape_denoised_with_legend_png": str(
                lidar_landscape_legend_path
            ),
            "lidar_landscape_denoised_no_legend_png": str(
                lidar_landscape_clean_path
            ),
            "relation_full_png": str(relation_path),
            "relation_selected_png": str(selected_path),
            "rerun_style_dashboard_png": str(dashboard_path),
            "rerun_rrd": str(rrd_path),
        },
    }
    manifest_path = output_dir / "EXPORT_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
