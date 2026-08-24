from __future__ import annotations

import math
import hashlib
import heapq
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .viewpoint import (
    CameraModel,
    fixture_inspection_samples,
    project_surface_for_inspection,
)


# The hard camera contract only requires the predicted support bbox to clear
# the configured image margin.  A plan that clears it by a pixel or two is
# nevertheless brittle to the executor's normal pose projection and arrival
# tolerance.  Keep that contract unchanged, but make a two-percent
# resolution-normalized reserve preferable when one is available.  The
# bounded score penalty is deliberately soft: if every contract-valid view is
# tight, the planner still returns the best of those views.
_INSPECTION_MARGIN_ROBUSTNESS_TARGET_RATIO = 0.02
_INSPECTION_MARGIN_ROBUSTNESS_MAX_PENALTY = 0.50


@dataclass(frozen=True)
class FrontierPolicyConfig:
    min_component_cells: int = 3
    min_distance_m: float = 0.35
    max_distance_m: float = 8.0
    goal_standoff_m: float = 0.30
    goal_max_standoff_m: float = 0.80
    start_snap_radius_m: float = 0.80
    dilate_iterations: int = 1
    unknown_only: bool = True
    distance_weight: float = 0.55
    history_weight: float = 0.45
    selection_policy: str = "dream"
    random_seed: int = 0
    graph_guidance_weight: float = 0.0
    graph_influence_radius_m: float = 2.5


def _normalized_margin_slack(
    framing: dict[str, Any] | None,
    camera: CameraModel,
) -> float | None:
    """Return the weakest bbox margin reserve as a fraction of image size."""

    if not isinstance(framing, dict):
        return None
    raw_clearance = framing.get("predicted_bbox_margin_clearance_px")
    if not isinstance(raw_clearance, (list, tuple)) or len(raw_clearance) != 4:
        return None
    try:
        clearance = np.asarray(raw_clearance, dtype=np.float64).reshape(4)
    except (TypeError, ValueError):
        return None
    normalizer = np.asarray(
        [camera.width, camera.height, camera.width, camera.height],
        dtype=np.float64,
    )
    if (
        not np.all(np.isfinite(clearance))
        or not np.all(np.isfinite(normalizer))
        or np.any(normalizer <= 0.0)
    ):
        return None
    return float(np.min(clearance / normalizer))


def _margin_robustness_penalty(normalized_slack: float | None) -> float:
    """Apply a bounded soft penalty to valid-but-tightly-framed views."""

    if normalized_slack is None or not math.isfinite(normalized_slack):
        return float(_INSPECTION_MARGIN_ROBUSTNESS_MAX_PENALTY)
    deficit_ratio = np.clip(
        (
            _INSPECTION_MARGIN_ROBUSTNESS_TARGET_RATIO
            - float(normalized_slack)
        )
        / _INSPECTION_MARGIN_ROBUSTNESS_TARGET_RATIO,
        0.0,
        1.0,
    )
    return float(_INSPECTION_MARGIN_ROBUSTNESS_MAX_PENALTY * deficit_ratio)


def _nearest_true(mask: np.ndarray, start: tuple[int, int], max_radius: int) -> tuple[int, int] | None:
    row, col = start
    height, width = mask.shape
    if 0 <= row < height and 0 <= col < width and bool(mask[row, col]):
        return row, col
    for radius in range(1, max_radius + 1):
        row0, row1 = max(0, row - radius), min(height, row + radius + 1)
        col0, col1 = max(0, col - radius), min(width, col + radius + 1)
        coordinates = np.argwhere(mask[row0:row1, col0:col1])
        if coordinates.size == 0:
            continue
        coordinates[:, 0] += row0
        coordinates[:, 1] += col0
        distances = np.linalg.norm(coordinates - np.asarray([row, col]), axis=1)
        selected = coordinates[int(np.argmin(distances))]
        return int(selected[0]), int(selected[1])
    return None


def _connected_component(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    # Four-connectivity matches the route planner's no-corner-cut contract.
    # Treating two diagonal free cells as connected can otherwise yield a goal
    # that has no footprint-safe route between inflated obstacle corners.
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    row, col = start
    if count <= 1 or not (0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]):
        return np.zeros_like(mask, dtype=bool)
    label = int(labels[row, col])
    return labels == label if label > 0 else np.zeros_like(mask, dtype=bool)


def _grid_to_xy(cell: np.ndarray, origin: np.ndarray, resolution_m: float) -> np.ndarray:
    return (cell.astype(np.float32) - origin[:2].astype(np.float32)) * float(resolution_m)


def shortest_sensor_grid_route(
    navigable: np.ndarray,
    start: tuple[int, int] | np.ndarray,
    goal: tuple[int, int] | np.ndarray,
) -> np.ndarray:
    """Return an obstacle-respecting A* route in world-x/world-y grid order.

    The route is derived from the same sensor occupancy used to select the
    goal.  Diagonal moves may not cut an occupied corner, which is important
    when this route is later consumed by a simulator or Nav2 execution proxy.
    """

    free = np.asarray(navigable, dtype=bool)
    if free.ndim != 2:
        raise ValueError("navigable must be a 2D array")
    start_cell = tuple(int(value) for value in np.asarray(start).reshape(2))
    goal_cell = tuple(int(value) for value in np.asarray(goal).reshape(2))
    for name, cell in (("start", start_cell), ("goal", goal_cell)):
        if not (
            0 <= cell[0] < free.shape[0]
            and 0 <= cell[1] < free.shape[1]
            and bool(free[cell])
        ):
            raise ValueError(f"{name} cell is not navigable")
    if start_cell == goal_cell:
        return np.asarray([start_cell], dtype=np.int32)

    frontier: list[tuple[float, float, tuple[int, int]]] = []
    heapq.heappush(
        frontier,
        (
            float(math.dist(start_cell, goal_cell)),
            0.0,
            start_cell,
        ),
    )
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    best_cost: dict[tuple[int, int], float] = {start_cell: 0.0}
    steps = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )
    reached = False
    while frontier:
        _estimated_total, cost, cell = heapq.heappop(frontier)
        if cost > best_cost.get(cell, float("inf")) + 1.0e-9:
            continue
        if cell == goal_cell:
            reached = True
            break
        for delta_x, delta_y, step_cost in steps:
            neighbor = (cell[0] + delta_x, cell[1] + delta_y)
            if not (
                0 <= neighbor[0] < free.shape[0]
                and 0 <= neighbor[1] < free.shape[1]
                and bool(free[neighbor])
            ):
                continue
            if delta_x != 0 and delta_y != 0:
                # Both cardinal cells must be free; otherwise the diagonal
                # would cut through an inflated obstacle corner.
                if not (
                    bool(free[cell[0] + delta_x, cell[1]])
                    and bool(free[cell[0], cell[1] + delta_y])
                ):
                    continue
            candidate_cost = cost + float(step_cost)
            if candidate_cost + 1.0e-9 >= best_cost.get(
                neighbor,
                float("inf"),
            ):
                continue
            best_cost[neighbor] = candidate_cost
            previous[neighbor] = cell
            heuristic = float(math.dist(neighbor, goal_cell))
            heapq.heappush(
                frontier,
                (
                    candidate_cost + heuristic,
                    candidate_cost,
                    neighbor,
                ),
            )
    if not reached:
        raise ValueError("goal is not reachable in sensor-derived occupancy")

    route = [goal_cell]
    while route[-1] != start_cell:
        route.append(previous[route[-1]])
    route.reverse()
    return np.asarray(route, dtype=np.int32)


def sensor_route_payload(
    *,
    navigable: np.ndarray,
    start: tuple[int, int] | np.ndarray,
    goal: tuple[int, int] | np.ndarray,
    origin: np.ndarray,
    resolution_m: float,
) -> dict[str, Any]:
    """Serialize a sensor-derived route for the navigation executor."""

    route_grid = shortest_sensor_grid_route(navigable, start, goal)
    route_xy = np.stack(
        [
            _grid_to_xy(cell, np.asarray(origin), resolution_m)
            for cell in route_grid
        ],
        axis=0,
    )
    route_length_m = float(
        np.linalg.norm(np.diff(route_xy, axis=0), axis=1).sum()
    )
    return {
        "navigation_route_xy": route_xy.astype(float).tolist(),
        "navigation_route_grid": route_grid.astype(int).tolist(),
        "navigation_route_length_m": route_length_m,
        "navigation_route_source": "sensor_occupancy_astar",
        "navigation_route_ground_truth_used": False,
    }


def _raster_line(start: np.ndarray, end: np.ndarray) -> list[tuple[int, int]]:
    """Return integer x/y grid cells on a line, including both endpoints."""

    x0, y0 = (int(start[0]), int(start[1]))
    x1, y1 = (int(end[0]), int(end[1]))
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    cells: list[tuple[int, int]] = []
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return cells
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x0 += sx
        if doubled <= dx:
            error += dx
            y0 += sy


def _fixture_line_of_sight(
    candidate_cell: np.ndarray,
    target_xy: np.ndarray,
    *,
    obstacles: np.ndarray,
    origin: np.ndarray,
    resolution_m: float,
    bbox_min: np.ndarray | None,
    bbox_max: np.ndarray | None,
) -> bool:
    """Check that an occupied wall does not sit between a view and a fixture.

    Occupied cells inside the fixture footprint are deliberately ignored: a
    support object is itself a LiDAR obstacle.  Three footprint samples avoid
    accepting a grazing ray through a doorway while most of the support is
    hidden by a wall.
    """

    candidate_xy = _grid_to_xy(candidate_cell, origin, resolution_m)
    if bbox_min is None or bbox_max is None:
        targets = [np.asarray(target_xy, dtype=np.float32)]
    else:
        nearest = np.minimum(np.maximum(candidate_xy, bbox_min), bbox_max)
        center = 0.5 * (bbox_min + bbox_max)
        if candidate_xy[0] < bbox_min[0] or candidate_xy[0] > bbox_max[0]:
            face_x = nearest[0]
            targets = [
                np.asarray([face_x, value], dtype=np.float32)
                for value in np.linspace(bbox_min[1], bbox_max[1], 3)
            ]
        elif candidate_xy[1] < bbox_min[1] or candidate_xy[1] > bbox_max[1]:
            face_y = nearest[1]
            targets = [
                np.asarray([value, face_y], dtype=np.float32)
                for value in np.linspace(bbox_min[0], bbox_max[0], 3)
            ]
        else:
            targets = [nearest, center]

    clear_rays = 0
    required_clear_rays = max(1, int(math.ceil(2.0 * len(targets) / 3.0)))
    for endpoint_xy in targets:
        endpoint_cell = np.rint(
            endpoint_xy / float(resolution_m) + origin[:2]
        ).astype(np.int32)
        blocked = False
        for x_cell, y_cell in _raster_line(candidate_cell, endpoint_cell)[1:]:
            if not (
                0 <= x_cell < obstacles.shape[0]
                and 0 <= y_cell < obstacles.shape[1]
            ):
                blocked = True
                break
            cell_xy = _grid_to_xy(
                np.asarray([x_cell, y_cell]), origin, resolution_m
            )
            inside_fixture = bool(
                bbox_min is not None
                and bbox_max is not None
                and np.all(cell_xy >= bbox_min - 0.5 * float(resolution_m))
                and np.all(cell_xy <= bbox_max + 0.5 * float(resolution_m))
            )
            if obstacles[x_cell, y_cell] and not inside_fixture:
                blocked = True
                break
        if not blocked:
            clear_rays += 1
            if clear_rays >= required_clear_rays:
                return True
    return False


def _inspection_contract_failure_diagnostics(
    *,
    line_of_sight_valid: np.ndarray,
    camera_coverage: np.ndarray,
    camera_projected_area: np.ndarray,
    actual_standoff_m: np.ndarray,
    required_surface_coverage: float,
    min_projected_support_area_ratio: float,
    camera_margin_valid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Describe a failed camera contract using only line-of-sight views.

    This helper is deliberately diagnostic-only.  Successful candidate
    selection continues to use the existing ``contract_valid`` mask and score.
    A camera-valid but occluded viewpoint must never be reported as the best
    failed viewpoint because that makes coverage/area thresholds look like the
    failure when line of sight is the actual missing constraint.
    """

    line_of_sight_valid = np.asarray(line_of_sight_valid, dtype=bool).reshape(-1)
    camera_coverage = np.asarray(camera_coverage, dtype=np.float32).reshape(-1)
    camera_projected_area = np.asarray(
        camera_projected_area, dtype=np.float32
    ).reshape(-1)
    actual_standoff_m = np.asarray(actual_standoff_m, dtype=np.float32).reshape(-1)
    candidate_count = int(line_of_sight_valid.size)
    if camera_margin_valid is None:
        camera_margin_valid = np.ones(candidate_count, dtype=bool)
    camera_margin_valid = np.asarray(camera_margin_valid, dtype=bool).reshape(-1)
    if not (
        camera_coverage.size
        == camera_projected_area.size
        == actual_standoff_m.size
        == camera_margin_valid.size
        == candidate_count
    ):
        raise ValueError("inspection diagnostic arrays must have equal length")
    if candidate_count == 0 or not np.any(line_of_sight_valid):
        raise ValueError(
            "inspection contract diagnostics require a line-of-sight candidate"
        )

    coverage_valid = camera_coverage >= float(required_surface_coverage)
    projected_area_valid = camera_projected_area >= float(
        min_projected_support_area_ratio
    )
    camera_contract_valid = (
        coverage_valid & projected_area_valid & camera_margin_valid
    )
    contract_valid = line_of_sight_valid & camera_contract_valid
    if np.any(contract_valid):
        raise ValueError("inspection contract diagnostics require a failed contract")

    line_of_sight_and_coverage = line_of_sight_valid & coverage_valid
    line_of_sight_and_area = line_of_sight_valid & projected_area_valid
    line_of_sight_camera_except_margin = (
        line_of_sight_valid & coverage_valid & projected_area_valid
    )
    if np.any(line_of_sight_camera_except_margin):
        best_index = int(
            np.argmax(
                np.where(
                    line_of_sight_camera_except_margin,
                    camera_projected_area,
                    -np.inf,
                )
            )
        )
        reason = "no_reachable_camera_view_with_required_image_margin"
    elif np.any(line_of_sight_and_coverage) and float(
        min_projected_support_area_ratio
    ) > 0.0:
        best_index = int(
            np.argmax(
                np.where(
                    line_of_sight_and_coverage,
                    camera_projected_area,
                    -np.inf,
                )
            )
        )
        reason = "no_reachable_camera_view_with_required_projected_area"
    elif np.any(line_of_sight_and_area):
        best_index = int(
            np.argmax(
                np.where(line_of_sight_and_area, camera_coverage, -np.inf)
            )
        )
        reason = "no_reachable_camera_view_with_required_coverage"
    else:
        normalized_coverage = camera_coverage / max(
            float(required_surface_coverage), 1.0e-6
        )
        normalized_area = camera_projected_area / max(
            float(min_projected_support_area_ratio), 1.0e-6
        )
        progress = np.minimum(normalized_coverage, normalized_area)
        best_index = int(
            np.argmax(np.where(line_of_sight_valid, progress, -np.inf))
        )
        reason = "no_reachable_camera_view_with_required_contract"

    counts = {
        "standoff_candidate_count": candidate_count,
        "line_of_sight_valid_count": int(np.count_nonzero(line_of_sight_valid)),
        "coverage_valid_count": int(np.count_nonzero(coverage_valid)),
        "projected_area_valid_count": int(np.count_nonzero(projected_area_valid)),
        "image_margin_valid_count": int(np.count_nonzero(camera_margin_valid)),
        "line_of_sight_and_coverage_valid_count": int(
            np.count_nonzero(line_of_sight_and_coverage)
        ),
        "line_of_sight_and_projected_area_valid_count": int(
            np.count_nonzero(line_of_sight_and_area)
        ),
        "camera_contract_valid_count": int(
            np.count_nonzero(camera_contract_valid)
        ),
        "contract_valid_count": int(np.count_nonzero(contract_valid)),
        "camera_contract_valid_but_line_of_sight_invalid_count": int(
            np.count_nonzero(camera_contract_valid & ~line_of_sight_valid)
        ),
        "line_of_sight_valid_but_camera_contract_invalid_count": int(
            np.count_nonzero(line_of_sight_valid & ~camera_contract_valid)
        ),
    }
    return {
        "reason": reason,
        "best_candidate_index": best_index,
        "best_actual_standoff_m": float(actual_standoff_m[best_index]),
        "best_line_of_sight_valid": bool(line_of_sight_valid[best_index]),
        "best_surface_coverage": float(camera_coverage[best_index]),
        "best_coverage_valid": bool(coverage_valid[best_index]),
        "best_projected_support_area_ratio": float(
            camera_projected_area[best_index]
        ),
        "best_projected_area_valid": bool(projected_area_valid[best_index]),
        "best_image_margin_valid": bool(camera_margin_valid[best_index]),
        "best_camera_contract_valid": bool(camera_contract_valid[best_index]),
        "best_contract_valid": bool(contract_valid[best_index]),
        "candidate_filter_counts": counts,
    }


def validate_projected_inspection_pose(
    *,
    executed_goal_xy: list[float] | tuple[float, float] | np.ndarray,
    obstacles: np.ndarray,
    explored: np.ndarray,
    visibility_obstacles: np.ndarray,
    grid_origin: np.ndarray,
    grid_resolution_m: float,
    object_xy: list[float] | tuple[float, float] | np.ndarray,
    object_bbox_min_xy: list[float] | tuple[float, float] | np.ndarray,
    object_bbox_max_xy: list[float] | tuple[float, float] | np.ndarray,
    fixture: dict[str, Any],
    camera: CameraModel,
    min_standoff_m: float,
    max_standoff_m: float,
    required_surface_coverage: float,
    min_projected_support_area_ratio: float,
    support_focus_classes: Any = None,
    support_focus_height_offsets_m: Any = None,
) -> dict[str, Any]:
    """Revalidate an executor-projected fixture pose against the sensor map.

    A navigation executor may project a requested goal onto its own reachable
    component.  Projection distance alone cannot decide whether the resulting
    pose is useful: a large lateral projection may still preserve a clear,
    correctly framed support view, while a small projection near an image edge
    may invalidate it.  This function applies the same observed-map,
    standoff, line-of-sight, and camera contracts used by fixture planning to
    the *actual executable pose*.  It never consumes simulator semantics or
    ground-truth traversability.
    """

    executed_xy = np.asarray(executed_goal_xy, dtype=np.float32).reshape(2)
    target_xy = np.asarray(object_xy, dtype=np.float32).reshape(2)
    bbox_min = np.asarray(object_bbox_min_xy, dtype=np.float32).reshape(2)
    bbox_max = np.asarray(object_bbox_max_xy, dtype=np.float32).reshape(2)
    origin = np.asarray(grid_origin, dtype=np.float32).reshape(-1)
    planning_obstacles = np.asarray(obstacles, dtype=bool)
    explored_grid = np.asarray(explored, dtype=bool)
    visibility_grid = np.asarray(visibility_obstacles, dtype=bool)
    resolution = float(grid_resolution_m)
    minimum_standoff = float(min_standoff_m)
    maximum_standoff = float(max_standoff_m)
    minimum_coverage = float(required_surface_coverage)
    minimum_area = float(min_projected_support_area_ratio)

    def result(reason: str, **evidence: Any) -> dict[str, Any]:
        return {
            "passed": reason == "projected_fixture_view_valid",
            "reason": reason,
            "executed_goal_xy": executed_xy.astype(float).tolist(),
            "ground_truth_used": False,
            **evidence,
        }

    if (
        planning_obstacles.ndim != 2
        or explored_grid.shape != planning_obstacles.shape
        or visibility_grid.shape != planning_obstacles.shape
    ):
        return result("projection_validation_grid_shape_mismatch")
    if origin.size < 2 or not math.isfinite(resolution) or resolution <= 0.0:
        return result("projection_validation_grid_metadata_invalid")
    if not (
        np.all(np.isfinite(executed_xy))
        and np.all(np.isfinite(target_xy))
        and np.all(np.isfinite(bbox_min))
        and np.all(np.isfinite(bbox_max))
        and np.all(bbox_max >= bbox_min)
    ):
        return result("projection_validation_fixture_geometry_invalid")
    if not (
        math.isfinite(minimum_standoff)
        and math.isfinite(maximum_standoff)
        and 0.0 <= minimum_standoff <= maximum_standoff
        and math.isfinite(minimum_coverage)
        and 0.0 <= minimum_coverage <= 1.0
        and math.isfinite(minimum_area)
        and 0.0 <= minimum_area <= 1.0
    ):
        return result("projection_validation_thresholds_invalid")

    executed_cell = np.rint(
        executed_xy / resolution + origin[:2]
    ).astype(np.int32)
    inside_grid = bool(
        0 <= executed_cell[0] < planning_obstacles.shape[0]
        and 0 <= executed_cell[1] < planning_obstacles.shape[1]
    )
    base_evidence: dict[str, Any] = {
        "executed_goal_grid": executed_cell.astype(int).tolist(),
        "grid_resolution_m": resolution,
        "inside_validation_grid": inside_grid,
        "min_standoff_m": minimum_standoff,
        "max_standoff_m": maximum_standoff,
        "required_surface_coverage": minimum_coverage,
        "min_projected_support_area_ratio": minimum_area,
    }
    if not inside_grid:
        return result("projected_goal_outside_sensor_map", **base_evidence)

    cell = (int(executed_cell[0]), int(executed_cell[1]))
    observed_free = bool(
        explored_grid[cell] and not planning_obstacles[cell]
    )
    base_evidence["observed_free"] = observed_free
    if not observed_free:
        return result("projected_goal_not_observed_free", **base_evidence)

    nearest_on_footprint = np.minimum(np.maximum(executed_xy, bbox_min), bbox_max)
    actual_standoff = float(np.linalg.norm(executed_xy - nearest_on_footprint))
    standoff_valid = bool(
        minimum_standoff - 1.0e-6
        <= actual_standoff
        <= maximum_standoff + 1.0e-6
    )
    base_evidence.update(
        {
            "actual_standoff_m": actual_standoff,
            "standoff_reference": "fixture_bbox_footprint",
            "standoff_valid": standoff_valid,
        }
    )
    if not standoff_valid:
        return result("projected_goal_outside_fixture_standoff_band", **base_evidence)

    line_of_sight_valid = _fixture_line_of_sight(
        executed_cell,
        target_xy,
        obstacles=visibility_grid,
        origin=origin,
        resolution_m=resolution,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
    )
    base_evidence["line_of_sight_valid"] = bool(line_of_sight_valid)
    if not line_of_sight_valid:
        return result("projected_goal_fixture_line_of_sight_blocked", **base_evidence)

    executed_yaw = math.atan2(
        float(target_xy[1] - executed_xy[1]),
        float(target_xy[0] - executed_xy[0]),
    )
    try:
        surface, inspection_surface = fixture_inspection_samples(fixture)
        _visible, _projected, coverage, framing = project_surface_for_inspection(
            surface,
            (float(executed_xy[0]), float(executed_xy[1]), executed_yaw),
            camera,
            fixture,
            support_focus_classes=support_focus_classes,
            support_focus_height_offsets_m=support_focus_height_offsets_m,
        )
    except Exception as exc:
        return result(
            "projected_goal_camera_validation_failed",
            **base_evidence,
            error=repr(exc),
        )

    projected_area = float(
        framing.get("predicted_projected_support_area_ratio", 0.0)
    )
    image_margin_valid = bool(
        framing.get("predicted_bbox_within_required_image_margin", False)
    )
    coverage_valid = bool(float(coverage) + 1.0e-6 >= minimum_coverage)
    projected_area_valid = bool(projected_area + 1.0e-6 >= minimum_area)
    camera_contract_valid = bool(
        coverage_valid and projected_area_valid and image_margin_valid
    )
    base_evidence.update(
        {
            "executed_goal_yaw_rad": float(executed_yaw),
            "inspection_surface": inspection_surface,
            "predicted_surface_coverage": float(coverage),
            "coverage_valid": coverage_valid,
            "predicted_projected_support_area_ratio": projected_area,
            "projected_area_valid": projected_area_valid,
            "image_margin_valid": image_margin_valid,
            "camera_contract_valid": camera_contract_valid,
            "camera_framing": framing,
        }
    )
    if not coverage_valid:
        return result("projected_goal_fixture_coverage_insufficient", **base_evidence)
    if not projected_area_valid:
        return result("projected_goal_fixture_area_insufficient", **base_evidence)
    if not image_margin_valid:
        return result("projected_goal_fixture_image_margin_invalid", **base_evidence)
    return result("projected_fixture_view_valid", **base_evidence)


def recommend_frontier_goal(
    *,
    obstacles: np.ndarray,
    explored: np.ndarray,
    grid_origin: np.ndarray,
    grid_resolution_m: float,
    robot_xyt: list[float] | tuple[float, float, float],
    history: np.ndarray | None = None,
    excluded_goal_xy: list[list[float]] | None = None,
    goal_exclusion_radius_m: float = 0.75,
    candidate_language_values: dict[tuple[int, int], float] | None = None,
    graph_uncertainty_anchors: list[dict[str, Any]] | None = None,
    config: FrontierPolicyConfig | None = None,
) -> dict[str, Any]:
    """Select a reachable explored cell facing an unknown frontier.

    Array axis 0 maps to world x and axis 1 maps to world y, matching
    SparseVoxelMap's grid convention.
    """
    config = config or FrontierPolicyConfig()
    obstacles = np.asarray(obstacles, dtype=bool)
    explored = np.asarray(explored, dtype=bool)
    origin = np.asarray(grid_origin, dtype=np.float32).reshape(-1)
    if obstacles.shape != explored.shape or obstacles.ndim != 2:
        raise ValueError("obstacles and explored must be same-shaped 2D arrays")
    if origin.size < 2:
        raise ValueError("grid_origin must contain x/y offsets")

    selection_policy = str(config.selection_policy or "dream").strip().lower()
    if selection_policy not in {
        "dream",
        "full",
        "frontier",
        "geometry_only",
        "nearest",
        "random",
        "vlfm",
    }:
        raise ValueError(
            f"unsupported frontier selection policy: {selection_policy}"
        )
    graph_weight = float(config.graph_guidance_weight)
    if not math.isfinite(graph_weight) or not 0.0 <= graph_weight <= 1.0:
        raise ValueError("graph_guidance_weight must be finite and in [0, 1]")
    graph_radius_m = float(config.graph_influence_radius_m)

    # Anchor contract: online world-model nodes provide a world-space
    # ``center_xy`` and scalar ``uncertainty``. The aliases below make the
    # boundary tolerant of older graph serialization without introducing any
    # simulator/GT dependency.
    normalized_anchors: list[dict[str, Any]] = []
    for index, raw_anchor in enumerate(graph_uncertainty_anchors or []):
        if not isinstance(raw_anchor, dict):
            continue
        raw_xy = raw_anchor.get("center_xy")
        if raw_xy is None:
            raw_xy = raw_anchor.get("xy")
        if raw_xy is None:
            raw_xy = raw_anchor.get("center")
        raw_uncertainty = raw_anchor.get(
            "uncertainty",
            raw_anchor.get("total_uncertainty"),
        )
        try:
            anchor_xy = np.asarray(raw_xy, dtype=np.float32).reshape(-1)[:2]
            uncertainty = float(raw_uncertainty)
        except (TypeError, ValueError):
            continue
        if (
            anchor_xy.size != 2
            or not np.all(np.isfinite(anchor_xy))
            or not math.isfinite(uncertainty)
        ):
            continue
        breakdown = raw_anchor.get("uncertainty_breakdown")
        normalized_anchors.append(
            {
                "anchor_index": int(index),
                "anchor_id": raw_anchor.get(
                    "anchor_id",
                    raw_anchor.get(
                        "node_id",
                        raw_anchor.get("object_id", raw_anchor.get("id")),
                    ),
                ),
                "class_name": raw_anchor.get(
                    "class_name",
                    raw_anchor.get("label"),
                ),
                "center_xy": anchor_xy.astype(float).tolist(),
                "uncertainty": float(np.clip(uncertainty, 0.0, 1.0)),
                "uncertainty_breakdown": (
                    dict(breakdown) if isinstance(breakdown, dict) else None
                ),
                "ground_truth_used": bool(
                    raw_anchor.get("ground_truth_used", False)
                ),
            }
        )
    graph_guidance_active = bool(
        selection_policy in {"dream", "full"}
        and graph_weight > 0.0
        and normalized_anchors
    )
    if graph_guidance_active and (
        not math.isfinite(graph_radius_m) or graph_radius_m <= 0.0
    ):
        raise ValueError(
            "graph_influence_radius_m must be finite and positive"
        )
    anchor_xy_values = np.asarray(
        [anchor["center_xy"] for anchor in normalized_anchors],
        dtype=np.float32,
    ).reshape(-1, 2)
    anchor_uncertainties = np.asarray(
        [anchor["uncertainty"] for anchor in normalized_anchors],
        dtype=np.float32,
    ).reshape(-1)

    navigable = explored & ~obstacles
    robot = np.asarray(robot_xyt, dtype=np.float32).reshape(3)
    start = (
        int(robot[0] / grid_resolution_m + origin[0] + 0.5),
        int(robot[1] / grid_resolution_m + origin[1] + 0.5),
    )
    snap_radius = max(1, int(config.start_snap_radius_m / grid_resolution_m))
    snapped = _nearest_true(navigable, start, snap_radius)
    if snapped is None:
        return {"ok": False, "reason": "no_navigable_cell_near_robot", "start_grid": list(start)}

    reachable = _connected_component(navigable, snapped)
    kernel = np.ones((3, 3), dtype=np.uint8)
    frontier = cv2.dilate(
        reachable.astype(np.uint8),
        kernel,
        iterations=max(1, int(config.dilate_iterations)),
    ).astype(bool) & ~reachable & ~obstacles
    if config.unknown_only:
        frontier &= ~explored

    count, labels = cv2.connectedComponents(frontier.astype(np.uint8), connectivity=8)
    history_values = (
        np.zeros_like(explored, dtype=np.float32)
        if history is None
        else np.nan_to_num(np.asarray(history, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    )
    robot_cell = np.asarray(snapped, dtype=np.float32)
    min_distance_cells = config.min_distance_m / grid_resolution_m
    max_distance_cells = config.max_distance_m / grid_resolution_m
    candidates: list[dict[str, Any]] = []
    geometry_argmax: dict[str, Any] | None = None
    guided_argmax: dict[str, Any] | None = None
    for label in range(1, count):
        all_coordinates = np.argwhere(labels == label)
        if all_coordinates.shape[0] < max(1, int(config.min_component_cells)):
            continue
        distances = np.linalg.norm(all_coordinates.astype(np.float32) - robot_cell, axis=1)
        valid = (distances >= min_distance_cells) & (distances <= max_distance_cells)
        coordinates = all_coordinates[valid]
        distances = distances[valid]
        if coordinates.shape[0] == 0:
            continue
        history_score = 1.0 - np.clip(history_values[coordinates[:, 0], coordinates[:, 1]], 0.0, 1.0)
        distance_score = distances / max(max_distance_cells, 1.0)
        geometry_scores = (
            config.distance_weight * distance_score
            + config.history_weight * history_score
        )
        # distance_score, history_score, and their configured convex weights
        # already define the legacy normalized geometry score in [0, 1].
        # Do not re-normalize per connected component: doing so would erase
        # meaningful score differences between separate frontier regions.
        normalized_geometry_scores = geometry_scores

        graph_scores = np.zeros_like(geometry_scores, dtype=np.float32)
        dominant_anchor_indices = np.full(
            geometry_scores.shape,
            -1,
            dtype=np.int32,
        )
        if graph_guidance_active:
            coordinate_xy = np.stack(
                [
                    (
                        coordinates[:, 0].astype(np.float32)
                        - float(origin[0])
                    )
                    * float(grid_resolution_m),
                    (
                        coordinates[:, 1].astype(np.float32)
                        - float(origin[1])
                    )
                    * float(grid_resolution_m),
                ],
                axis=1,
            )
            squared_distances = np.sum(
                (
                    coordinate_xy[:, None, :]
                    - anchor_xy_values[None, :, :]
                )
                ** 2,
                axis=2,
            )
            anchor_influences = anchor_uncertainties[None, :] * np.exp(
                -squared_distances
                / (2.0 * graph_radius_m * graph_radius_m)
            )
            dominant_anchor_indices = np.argmax(
                anchor_influences,
                axis=1,
            ).astype(np.int32)
            graph_scores = np.max(anchor_influences, axis=1).astype(
                np.float32
            )
            scores = (
                (1.0 - graph_weight) * normalized_geometry_scores
                + graph_weight * graph_scores
            )
        else:
            # Preserve the exact legacy preselection whenever graph guidance
            # is disabled, has no valid anchors, or the policy is not
            # DREAM/Full.
            scores = geometry_scores

        geometry_best_offset = int(np.argmax(geometry_scores))
        geometry_best_score = float(
            geometry_scores[geometry_best_offset]
        )
        if (
            geometry_argmax is None
            or geometry_best_score > float(geometry_argmax["score"])
        ):
            geometry_argmax = {
                "frontier_grid": coordinates[
                    geometry_best_offset
                ].astype(int).tolist(),
                "score": geometry_best_score,
            }
        guided_best_offset = int(np.argmax(scores))
        guided_best_score = float(scores[guided_best_offset])
        if (
            guided_argmax is None
            or guided_best_score > float(guided_argmax["score"])
        ):
            guided_argmax = {
                "frontier_grid": coordinates[
                    guided_best_offset
                ].astype(int).tolist(),
                "score": guided_best_score,
            }
        # A large connected frontier can wrap around a room. Keep spatially
        # distinct alternatives so excluding one failed goal does not discard
        # the entire component.
        selected_coordinates: list[np.ndarray] = []
        separation_cells = max(2.0, float(goal_exclusion_radius_m) / grid_resolution_m)
        for selected_index in np.argsort(scores)[::-1]:
            coordinate = coordinates[int(selected_index)]
            if any(
                float(np.linalg.norm(coordinate.astype(np.float32) - previous))
                < separation_cells
                for previous in selected_coordinates
            ):
                continue
            selected_coordinates.append(coordinate.astype(np.float32))
            selected_offset = int(selected_index)
            dominant_anchor_index = int(
                dominant_anchor_indices[selected_offset]
            )
            dominant_anchor = None
            if dominant_anchor_index >= 0:
                dominant_anchor = dict(
                    normalized_anchors[dominant_anchor_index]
                )
                dominant_anchor["influence"] = float(
                    graph_scores[selected_offset]
                )
            candidates.append(
                {
                    "label": label,
                    "component_cells": int(all_coordinates.shape[0]),
                    "frontier_grid": coordinate.astype(int).tolist(),
                    "score": float(scores[selected_offset]),
                    "geometry_score": float(
                        geometry_scores[selected_offset]
                    ),
                    "graph_uncertainty_score": float(
                        graph_scores[selected_offset]
                    ),
                    "selection_terms": {
                        "geometry_score": float(
                            geometry_scores[selected_offset]
                        ),
                        "normalized_geometry_score": float(
                            normalized_geometry_scores[selected_offset]
                        ),
                        "geometry_weight": float(
                            1.0 - graph_weight
                            if graph_guidance_active
                            else 1.0
                        ),
                        "graph_uncertainty_score": float(
                            graph_scores[selected_offset]
                        ),
                        "graph_guidance_weight": float(
                            graph_weight if graph_guidance_active else 0.0
                        ),
                        "frontier_fused_score": float(
                            scores[selected_offset]
                        ),
                    },
                    "anchor_count": len(normalized_anchors),
                    "graph_guidance_active": graph_guidance_active,
                    "dominant_anchor": dominant_anchor,
                    "distance_cells": float(distances[selected_offset]),
                }
            )
            if len(selected_coordinates) >= 16:
                break

    if not candidates:
        return {
            "ok": False,
            "reason": "no_valid_frontier_component",
            "start_grid": list(snapped),
            "reachable_cells": int(reachable.sum()),
            "frontier_cells": int(frontier.sum()),
        }

    language_values = candidate_language_values if candidate_language_values is not None else {}
    for candidate in candidates:
        cell = tuple(int(value) for value in candidate["frontier_grid"][:2])
        language_score = language_values.get(cell)
        candidate["language_score"] = float(language_score) if language_score is not None else None
        if selection_policy == "nearest":
            candidate["score"] = -float(candidate["distance_cells"])
        elif selection_policy == "random":
            token = f"{config.random_seed}:{cell[0]}:{cell[1]}".encode()
            candidate["score"] = int.from_bytes(hashlib.sha256(token).digest()[:8], "big") / float(2**64 - 1)
        elif selection_policy == "vlfm":
            candidate["score"] = float(language_score) if language_score is not None else float("-inf")
        candidate["selection_terms"]["policy_score"] = float(
            candidate["score"]
        )

    reachable_coordinates = np.argwhere(reachable)
    excluded = [
        np.asarray(item, dtype=np.float32).reshape(2)
        for item in (excluded_goal_xy or [])
        if np.asarray(item).size >= 2
    ]
    selected: dict[str, Any] | None = None
    frontier_cell: np.ndarray | None = None
    goal_cell: np.ndarray | None = None
    rejected_candidates = 0
    for candidate in sorted(candidates, key=lambda item: float(item["score"]), reverse=True):
        candidate_frontier = np.asarray(candidate["frontier_grid"], dtype=np.int32)
        distances_to_frontier = np.linalg.norm(
            reachable_coordinates.astype(np.float32) - candidate_frontier.astype(np.float32),
            axis=1,
        )
        desired = config.goal_standoff_m / grid_resolution_m
        maximum = max(desired + 1.0, config.goal_max_standoff_m / grid_resolution_m)
        valid = (distances_to_frontier >= max(0.0, desired * 0.5)) & (
            distances_to_frontier <= maximum
        )
        if np.any(valid):
            pool = reachable_coordinates[valid]
            pool_distances = distances_to_frontier[valid]
            candidate_goal = pool[int(np.argmin(np.abs(pool_distances - desired)))]
        else:
            candidate_goal = reachable_coordinates[int(np.argmin(distances_to_frontier))]
        candidate_goal_xy = _grid_to_xy(candidate_goal, origin, grid_resolution_m)
        if any(
            float(np.linalg.norm(candidate_goal_xy - rejected_xy))
            <= float(goal_exclusion_radius_m)
            for rejected_xy in excluded
        ):
            rejected_candidates += 1
            continue
        selected = candidate
        frontier_cell = candidate_frontier
        goal_cell = candidate_goal
        break

    if selected is None or frontier_cell is None or goal_cell is None:
        return {
            "ok": False,
            "reason": "all_frontier_goals_temporarily_excluded",
            "start_grid": list(snapped),
            "reachable_cells": int(reachable.sum()),
            "frontier_cells": int(frontier.sum()),
            "candidate_count": len(candidates),
            "excluded_goal_count": len(excluded),
        }

    frontier_xy = _grid_to_xy(frontier_cell, origin, grid_resolution_m)
    goal_xy = _grid_to_xy(goal_cell, origin, grid_resolution_m)
    goal_yaw = math.atan2(float(frontier_xy[1] - goal_xy[1]), float(frontier_xy[0] - goal_xy[0]))
    route = sensor_route_payload(
        navigable=navigable,
        start=snapped,
        goal=goal_cell,
        origin=origin,
        resolution_m=grid_resolution_m,
    )
    reported_candidates = []
    for candidate in sorted(candidates, key=lambda item: float(item["score"]), reverse=True)[:64]:
        candidate_cell = np.asarray(candidate["frontier_grid"], dtype=np.int32)
        candidate_xy = _grid_to_xy(candidate_cell, origin, grid_resolution_m)
        reported_candidates.append(
            {
                "frontier_grid": candidate_cell.astype(int).tolist(),
                "frontier_point_xy": candidate_xy.astype(float).tolist(),
                "component_cells": int(candidate["component_cells"]),
                "geometry_score": float(candidate["geometry_score"]),
                "graph_uncertainty_score": float(
                    candidate["graph_uncertainty_score"]
                ),
                "selection_terms": dict(candidate["selection_terms"]),
                "anchor_count": int(candidate["anchor_count"]),
                "graph_guidance_active": bool(
                    candidate["graph_guidance_active"]
                ),
                "dominant_anchor": candidate["dominant_anchor"],
                "language_score": candidate.get("language_score"),
                "selection_score": float(candidate["score"]),
            }
        )
    return {
        "ok": True,
        "reason": "frontier_recommendation",
        "policy": "vlfm_language_frontier" if selection_policy == "vlfm" else f"{selection_policy}_occupancy_frontier",
        "robot_xyt": robot.astype(float).tolist(),
        "start_grid": list(snapped),
        "goal_xyt": [float(goal_xy[0]), float(goal_xy[1]), float(goal_yaw)],
        "goal_grid": goal_cell.astype(int).tolist(),
        "frontier_point_xy": frontier_xy.astype(float).tolist(),
        "frontier_grid": frontier_cell.astype(int).tolist(),
        "reachable_cells": int(reachable.sum()),
        "frontier_cells": int(frontier.sum()),
        "selected_frontier_component_cells": int(selected["component_cells"]),
        "score": float(selected["score"]),
        "geometry_score": float(selected["geometry_score"]),
        "graph_uncertainty_score": float(
            selected["graph_uncertainty_score"]
        ),
        "selection_terms": dict(selected["selection_terms"]),
        "anchor_count": len(normalized_anchors),
        "graph_guidance_active": graph_guidance_active,
        "dominant_anchor": selected["dominant_anchor"],
        "geometry_argmax_frontier_grid": (
            geometry_argmax["frontier_grid"]
            if geometry_argmax is not None
            else None
        ),
        "geometry_argmax_score": (
            float(geometry_argmax["score"])
            if geometry_argmax is not None
            else None
        ),
        "guided_argmax_frontier_grid": (
            guided_argmax["frontier_grid"]
            if guided_argmax is not None
            else None
        ),
        "guided_argmax_score": (
            float(guided_argmax["score"])
            if guided_argmax is not None
            else None
        ),
        "argmax_scope": "all_valid_frontier_cells_before_component_top16",
        "candidate_count": len(candidates),
        "frontier_candidates": reported_candidates,
        "excluded_goal_count": len(excluded),
        "excluded_candidate_count": int(rejected_candidates),
        "grid_resolution_m": float(grid_resolution_m),
        **route,
    }


def recommend_inspection_goal(
    *,
    obstacles: np.ndarray,
    explored: np.ndarray,
    grid_origin: np.ndarray,
    grid_resolution_m: float,
    robot_xyt: list[float] | tuple[float, float, float],
    object_xy: list[float] | tuple[float, float],
    object_bbox_min_xy: list[float] | tuple[float, float] | None = None,
    object_bbox_max_xy: list[float] | tuple[float, float] | None = None,
    preferred_standoff_m: float = 0.85,
    min_standoff_m: float = 0.55,
    max_standoff_m: float = 1.30,
    start_snap_radius_m: float = 0.80,
    excluded_goal_xy: list[list[float]] | None = None,
    goal_exclusion_radius_m: float = 0.45,
    max_reported_candidates: int = 8,
    fixture: dict[str, Any] | None = None,
    camera: CameraModel | None = None,
    required_surface_coverage: float = 0.85,
    min_projected_support_area_ratio: float = 0.0,
    visibility_obstacles: np.ndarray | None = None,
    support_focus_classes: Any = None,
    support_focus_height_offsets_m: Any = None,
) -> dict[str, Any]:
    """Choose a reachable observed-free cell that faces a fixture.

    Standoff is measured from the fixture's XY footprint when a bounding box is
    available. Center distance remains the backwards-compatible fallback.
    """
    obstacles = np.asarray(obstacles, dtype=bool)
    explored = np.asarray(explored, dtype=bool)
    origin = np.asarray(grid_origin, dtype=np.float32).reshape(-1)
    robot = np.asarray(robot_xyt, dtype=np.float32).reshape(3)
    object_xy_array = np.asarray(object_xy, dtype=np.float32).reshape(2)
    navigable = explored & ~obstacles
    start = (
        int(robot[0] / grid_resolution_m + origin[0] + 0.5),
        int(robot[1] / grid_resolution_m + origin[1] + 0.5),
    )
    snapped = _nearest_true(
        navigable,
        start,
        max(1, int(start_snap_radius_m / grid_resolution_m)),
    )
    if snapped is None:
        return {"ok": False, "reason": "no_navigable_cell_near_robot"}
    reachable = _connected_component(navigable, snapped)
    coordinates = np.argwhere(reachable)
    if coordinates.size == 0:
        return {"ok": False, "reason": "no_reachable_free_cells"}
    xy = np.stack(
        [
            (coordinates[:, 0].astype(np.float32) - origin[0]) * grid_resolution_m,
            (coordinates[:, 1].astype(np.float32) - origin[1]) * grid_resolution_m,
        ],
        axis=1,
    )
    bbox_min = (
        np.asarray(object_bbox_min_xy, dtype=np.float32).reshape(2)
        if object_bbox_min_xy is not None
        else None
    )
    bbox_max = (
        np.asarray(object_bbox_max_xy, dtype=np.float32).reshape(2)
        if object_bbox_max_xy is not None
        else None
    )
    if bbox_min is not None and bbox_max is not None and np.all(bbox_max >= bbox_min):
        nearest_on_footprint = np.minimum(np.maximum(xy, bbox_min[None, :]), bbox_max[None, :])
        object_distance = np.linalg.norm(xy - nearest_on_footprint, axis=1)
        standoff_reference = "fixture_bbox_footprint"
    else:
        object_distance = np.linalg.norm(xy - object_xy_array[None, :], axis=1)
        standoff_reference = "fixture_center"
    valid = (object_distance >= float(min_standoff_m)) & (object_distance <= float(max_standoff_m))
    excluded = [
        np.asarray(item, dtype=np.float32).reshape(2)
        for item in (excluded_goal_xy or [])
        if np.asarray(item).size >= 2
    ]
    for rejected_xy in excluded:
        valid &= np.linalg.norm(xy - rejected_xy[None, :], axis=1) > float(
            goal_exclusion_radius_m
        )
    if not np.any(valid):
        return {
            "ok": False,
            "reason": "no_reachable_cell_in_fixture_standoff_band",
            "nearest_reachable_distance_m": float(object_distance.min()),
            "standoff_reference": standoff_reference,
            "excluded_goal_count": len(excluded),
        }
    valid_coordinates = coordinates[valid]
    valid_xy = xy[valid]
    valid_object_distance = object_distance[valid]
    visibility_grid = np.asarray(
        obstacles if visibility_obstacles is None else visibility_obstacles,
        dtype=bool,
    )
    if visibility_grid.shape != obstacles.shape:
        raise ValueError("visibility_obstacles must match obstacles shape")
    line_of_sight_valid = np.asarray(
        [
            _fixture_line_of_sight(
                coordinate,
                object_xy_array,
                obstacles=visibility_grid,
                origin=origin,
                resolution_m=grid_resolution_m,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
            )
            for coordinate in valid_coordinates
        ],
        dtype=bool,
    )
    if not np.any(line_of_sight_valid):
        return {
            "ok": False,
            "reason": "no_reachable_fixture_view_with_line_of_sight",
            "standoff_reference": standoff_reference,
            "line_of_sight_checked": True,
            "visibility_candidate_count": int(valid_coordinates.shape[0]),
        }
    robot_distance = np.linalg.norm(valid_xy - robot[:2][None, :], axis=1)
    clearance_cells = cv2.distanceTransform(navigable.astype(np.uint8), cv2.DIST_L2, 5)
    valid_clearance = clearance_cells[valid_coordinates[:, 0], valid_coordinates[:, 1]] * float(
        grid_resolution_m
    )
    camera_coverage = np.ones(valid_xy.shape[0], dtype=np.float32)
    camera_projected_area = np.ones(valid_xy.shape[0], dtype=np.float32)
    camera_margin_valid = np.ones(valid_xy.shape[0], dtype=bool)
    normalized_margin_slack = np.full(valid_xy.shape[0], np.nan, dtype=np.float32)
    camera_framing: list[dict[str, Any] | None] = [None] * valid_xy.shape[0]
    inspection_surface = "not_checked"
    if fixture is not None and camera is not None:
        try:
            surface, inspection_surface = fixture_inspection_samples(fixture)
            for index, candidate_xy in enumerate(valid_xy):
                candidate_yaw = math.atan2(
                    float(object_xy_array[1] - candidate_xy[1]),
                    float(object_xy_array[0] - candidate_xy[0]),
                )
                _visible, _projected, coverage, framing = project_surface_for_inspection(
                    surface,
                    (float(candidate_xy[0]), float(candidate_xy[1]), float(candidate_yaw)),
                    camera,
                    fixture,
                    support_focus_classes=support_focus_classes,
                    support_focus_height_offsets_m=(
                        support_focus_height_offsets_m
                    ),
                )
                camera_coverage[index] = float(coverage)
                camera_projected_area[index] = float(
                    framing["predicted_projected_support_area_ratio"]
                )
                camera_framing[index] = framing
                camera_margin_valid[index] = bool(
                    framing.get(
                        "predicted_bbox_within_required_image_margin", False
                    )
                )
                slack = _normalized_margin_slack(framing, camera)
                if slack is not None:
                    normalized_margin_slack[index] = float(slack)
        except Exception as exc:
            return {
                "ok": False,
                "reason": "fixture_camera_coverage_planning_failed",
                "error": repr(exc),
            }
        coverage_valid = camera_coverage >= float(required_surface_coverage)
        area_valid = camera_projected_area >= float(min_projected_support_area_ratio)
        contract_valid = (
            coverage_valid
            & area_valid
            & camera_margin_valid
            & line_of_sight_valid
        )
        if not np.any(contract_valid):
            failure = _inspection_contract_failure_diagnostics(
                line_of_sight_valid=line_of_sight_valid,
                camera_coverage=camera_coverage,
                camera_projected_area=camera_projected_area,
                actual_standoff_m=valid_object_distance,
                required_surface_coverage=required_surface_coverage,
                min_projected_support_area_ratio=min_projected_support_area_ratio,
                camera_margin_valid=camera_margin_valid,
            )
            best_index = int(failure.pop("best_candidate_index"))
            reason = str(failure.pop("reason"))
            best_candidate_xyt = [
                float(valid_xy[best_index][0]),
                float(valid_xy[best_index][1]),
                float(
                    math.atan2(
                        float(object_xy_array[1] - valid_xy[best_index][1]),
                        float(object_xy_array[0] - valid_xy[best_index][0]),
                    )
                ),
            ]
            return {
                "ok": False,
                "reason": reason,
                "inspection_surface": inspection_surface,
                "standoff_reference": standoff_reference,
                "line_of_sight_checked": True,
                "camera_coverage_checked": True,
                "required_surface_coverage": float(required_surface_coverage),
                "min_projected_support_area_ratio": float(
                    min_projected_support_area_ratio
                ),
                "best_candidate_xyt": best_candidate_xyt,
                "best_candidate": {
                    "goal_xyt": best_candidate_xyt,
                    "actual_standoff_m": failure["best_actual_standoff_m"],
                    "line_of_sight_valid": failure["best_line_of_sight_valid"],
                    "predicted_surface_coverage": failure["best_surface_coverage"],
                    "coverage_valid": failure["best_coverage_valid"],
                    "predicted_projected_support_area_ratio": failure[
                        "best_projected_support_area_ratio"
                    ],
                    "projected_area_valid": failure[
                        "best_projected_area_valid"
                    ],
                    "image_margin_valid": failure[
                        "best_image_margin_valid"
                    ],
                    "camera_contract_valid": failure[
                        "best_camera_contract_valid"
                    ],
                    "contract_valid": failure["best_contract_valid"],
                    "camera_framing": camera_framing[best_index],
                },
                "camera_framing": camera_framing[best_index],
                **failure,
            }
    else:
        contract_valid = line_of_sight_valid
    # Prefer the requested standoff, a short route, and cells with generous
    # obstacle clearance. Exclusions force later attempts to use a genuinely
    # different side of the fixture.
    base_score = (
        np.abs(valid_object_distance - preferred_standoff_m)
        + 0.08 * robot_distance
        - 0.20 * np.minimum(valid_clearance, 1.0)
        + 4.0 * (1.0 - camera_coverage)
    )
    robustness_penalty = np.zeros(valid_xy.shape[0], dtype=np.float32)
    if fixture is not None and camera is not None:
        robustness_penalty = np.asarray(
            [
                _margin_robustness_penalty(
                    float(slack) if np.isfinite(slack) else None
                )
                for slack in normalized_margin_slack
            ],
            dtype=np.float32,
        )
    score = base_score + robustness_penalty
    score[~contract_valid] = np.inf
    selected_index = int(np.argmin(score))
    goal_xy = valid_xy[selected_index]
    goal_grid = valid_coordinates[selected_index]
    yaw = math.atan2(
        float(object_xy_array[1] - goal_xy[1]),
        float(object_xy_array[0] - goal_xy[0]),
    )
    valid_rank_indices = np.flatnonzero(contract_valid)
    ranked = valid_rank_indices[
        np.argsort(score[valid_rank_indices])[: max(1, int(max_reported_candidates))]
    ]
    candidate_viewpoints = [
        {
            "goal_xyt": [
                float(valid_xy[index][0]),
                float(valid_xy[index][1]),
                float(
                    math.atan2(
                        float(object_xy_array[1] - valid_xy[index][1]),
                        float(object_xy_array[0] - valid_xy[index][0]),
                    )
                ),
            ],
            "actual_standoff_m": float(valid_object_distance[index]),
            "robot_distance_to_goal_m": float(robot_distance[index]),
            "clearance_m": float(valid_clearance[index]),
            "predicted_surface_coverage": float(camera_coverage[index]),
            "predicted_projected_support_area_ratio": float(
                camera_projected_area[index]
            ),
            "camera_framing": camera_framing[index],
            "image_margin_valid": bool(camera_margin_valid[index]),
            "normalized_margin_slack": (
                float(normalized_margin_slack[index])
                if np.isfinite(normalized_margin_slack[index])
                else None
            ),
            "robustness_penalty": float(robustness_penalty[index]),
            "base_score": float(base_score[index]),
            "score": float(score[index]),
        }
        for index in ranked
    ]
    route = sensor_route_payload(
        navigable=navigable,
        start=snapped,
        goal=goal_grid,
        origin=origin,
        resolution_m=grid_resolution_m,
    )
    return {
        "ok": True,
        "reason": "reachable_fixture_standoff",
        "policy": "fixture_priority_reachable_standoff",
        "goal_xyt": [float(goal_xy[0]), float(goal_xy[1]), float(yaw)],
        "goal_grid": goal_grid.astype(int).tolist(),
        "object_xy": object_xy_array.astype(float).tolist(),
        "object_bbox_min_xy": bbox_min.astype(float).tolist() if bbox_min is not None else None,
        "object_bbox_max_xy": bbox_max.astype(float).tolist() if bbox_max is not None else None,
        "actual_standoff_m": float(valid_object_distance[selected_index]),
        "standoff_reference": standoff_reference,
        "robot_distance_to_goal_m": float(robot_distance[selected_index]),
        "clearance_m": float(valid_clearance[selected_index]),
        "camera_coverage_checked": fixture is not None and camera is not None,
        "line_of_sight_checked": True,
        "inspection_surface": inspection_surface,
        "required_surface_coverage": float(required_surface_coverage),
        "predicted_surface_coverage": float(camera_coverage[selected_index]),
        "min_projected_support_area_ratio": float(min_projected_support_area_ratio),
        "predicted_projected_support_area_ratio": float(
            camera_projected_area[selected_index]
        ),
        "camera_framing": camera_framing[selected_index],
        "image_margin_valid": bool(camera_margin_valid[selected_index]),
        "normalized_margin_slack": (
            float(normalized_margin_slack[selected_index])
            if np.isfinite(normalized_margin_slack[selected_index])
            else None
        ),
        "robustness_penalty": float(robustness_penalty[selected_index]),
        "margin_robustness_target_ratio": float(
            _INSPECTION_MARGIN_ROBUSTNESS_TARGET_RATIO
        ),
        "margin_robustness_max_penalty": float(
            _INSPECTION_MARGIN_ROBUSTNESS_MAX_PENALTY
        ),
        "base_score": float(base_score[selected_index]),
        "score": float(score[selected_index]),
        "excluded_goal_count": len(excluded),
        "goal_exclusion_radius_m": float(goal_exclusion_radius_m),
        "candidate_viewpoints": candidate_viewpoints,
        "reachable_cells": int(reachable.sum()),
        "grid_resolution_m": float(grid_resolution_m),
        **route,
    }
