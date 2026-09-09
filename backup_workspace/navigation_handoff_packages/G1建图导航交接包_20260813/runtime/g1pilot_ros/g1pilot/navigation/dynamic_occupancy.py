"""G1-specific dynamic 2-D occupancy mapping from registered 3-D scans.

The implementation intentionally contains no ROS dependencies so the exact
algorithm can be unit-tested on the workstation and injected into the NX
perception process.  Input points must already be expressed in the floor-
aligned FAST-LIO ``map`` frame.
"""

from __future__ import annotations

import math

import numpy as np


def bresenham_cells(row0, column0, row1, column1):
    """Return integer grid cells on a line, including both endpoints."""
    cells = []
    delta_column = abs(column1 - column0)
    delta_row = -abs(row1 - row0)
    step_column = 1 if column0 < column1 else -1
    step_row = 1 if row0 < row1 else -1
    error = delta_column + delta_row
    while True:
        cells.append((row0, column0))
        if row0 == row1 and column0 == column1:
            return cells
        doubled = 2 * error
        if doubled >= delta_row:
            error += delta_row
            column0 += step_column
        if doubled <= delta_column:
            error += delta_column
            row0 += step_row


def dilate_mask(mask, radius_cells):
    """Square dilation implemented with NumPy slices only."""
    source = np.asarray(mask, dtype=bool)
    radius = max(0, int(radius_cells))
    if radius == 0:
        return source.copy()
    height, width = source.shape
    output = np.zeros_like(source)
    for row_offset in range(-radius, radius + 1):
        for column_offset in range(-radius, radius + 1):
            source_rows = slice(
                max(0, -row_offset), min(height, height - row_offset)
            )
            source_columns = slice(
                max(0, -column_offset), min(width, width - column_offset)
            )
            target_rows = slice(
                max(0, row_offset), min(height, height + row_offset)
            )
            target_columns = slice(
                max(0, column_offset), min(width, width + column_offset)
            )
            output[target_rows, target_columns] |= source[
                source_rows, source_columns
            ]
    return output


def neighborhood_counts(mask, radius_cells):
    """Count occupied cells in a square neighborhood without SciPy/OpenCV."""
    radius = max(0, int(radius_cells))
    binary = np.asarray(mask, dtype=np.uint8)
    if radius == 0:
        return binary.astype(np.int32)
    padded = np.pad(binary, radius, mode="constant")
    integral = np.pad(
        padded, ((1, 0), (1, 0)), mode="constant"
    ).cumsum(0).cumsum(1)
    kernel = radius * 2 + 1
    return (
        integral[kernel:, kernel:]
        - integral[:-kernel, kernel:]
        - integral[kernel:, :-kernel]
        + integral[:-kernel, :-kernel]
    ).astype(np.int32)


def _small_component_mask(mask, max_cells, protected):
    occupied = np.asarray(mask, dtype=bool)
    protected = np.asarray(protected, dtype=bool)
    result = np.zeros_like(occupied)
    maximum = max(0, int(max_cells))
    if maximum == 0:
        return result
    visited = np.zeros_like(occupied)
    height, width = occupied.shape
    for start_row, start_column in np.argwhere(occupied):
        if visited[start_row, start_column]:
            continue
        component = []
        touches_protected = False
        stack = [(int(start_row), int(start_column))]
        visited[start_row, start_column] = True
        while stack:
            row, column = stack.pop()
            component.append((row, column))
            touches_protected |= bool(protected[row, column])
            for row_offset in (-1, 0, 1):
                for column_offset in (-1, 0, 1):
                    if row_offset == 0 and column_offset == 0:
                        continue
                    neighbor_row = row + row_offset
                    neighbor_column = column + column_offset
                    if not (
                        0 <= neighbor_row < height
                        and 0 <= neighbor_column < width
                    ):
                        continue
                    if (
                        occupied[neighbor_row, neighbor_column]
                        and not visited[neighbor_row, neighbor_column]
                    ):
                        visited[neighbor_row, neighbor_column] = True
                        stack.append((neighbor_row, neighbor_column))
        if len(component) <= maximum and not touches_protected:
            for row, column in component:
                result[row, column] = True
    return result


def filter_occupied_outliers(
    values,
    *,
    radius_cells=2,
    minimum_support_cells=3,
    maximum_component_cells=2,
):
    """Remove sparse evidence only inside observed space.

    Unknown-frontier protection keeps legitimate first returns on a new wall.
    The temporal inverse sensor model remains the primary noise rejection;
    this spatial pass removes isolated diagonal chains and single-cell dust.
    """
    output = np.asarray(values, dtype=np.int8).copy()
    occupied = output == 100
    unknown = output < 0
    near_unknown = dilate_mask(unknown, 1)
    support = neighborhood_counts(occupied, radius_cells)
    sparse = (
        occupied
        & (support < max(1, int(minimum_support_cells)))
        & ~near_unknown
    )
    kept = occupied & ~sparse
    tiny = _small_component_mask(
        kept, maximum_component_cells, near_unknown
    )
    removed = sparse | tiny
    output[removed] = 0
    return output, {
        "removed_sparse_cells": int(np.count_nonzero(sparse)),
        "removed_tiny_component_cells": int(np.count_nonzero(tiny)),
    }


class DynamicOccupancyMap:
    """Inverse-sensor occupancy map with a decaying elevated obstacle layer."""

    def __init__(
        self,
        *,
        resolution=0.05,
        map_size_m=40.0,
        hit_log_odds=0.85,
        miss_log_odds=0.40,
        occupied_log_odds=1.10,
        free_log_odds=-0.70,
        obstacle_min_z=0.10,
        obstacle_max_z=0.80,
        overhang_min_z=0.35,
        overhang_max_z=1.60,
        overhang_inflation_m=0.10,
        overhang_hit_log_odds=0.70,
        overhang_miss_log_odds=0.20,
        overhang_occupied_log_odds=1.10,
        minimum_range_m=0.35,
        maximum_range_m=8.0,
        maximum_rays_per_scan=3000,
        crop_padding_m=0.50,
    ):
        self.resolution = float(resolution)
        self.size = int(math.ceil(float(map_size_m) / self.resolution))
        if self.resolution <= 0.0 or self.size <= 0:
            raise ValueError("resolution and map size must be positive")
        self.hit_log_odds = float(hit_log_odds)
        self.miss_log_odds = float(miss_log_odds)
        self.occupied_log_odds = float(occupied_log_odds)
        self.free_log_odds = float(free_log_odds)
        self.obstacle_min_z = float(obstacle_min_z)
        self.obstacle_max_z = float(obstacle_max_z)
        self.overhang_min_z = float(overhang_min_z)
        self.overhang_max_z = float(overhang_max_z)
        self.overhang_inflation_cells = int(math.ceil(
            float(overhang_inflation_m) / self.resolution
        ))
        self.overhang_hit_log_odds = float(overhang_hit_log_odds)
        self.overhang_miss_log_odds = float(overhang_miss_log_odds)
        self.overhang_occupied_log_odds = float(
            overhang_occupied_log_odds
        )
        self.minimum_range_m = float(minimum_range_m)
        self.maximum_range_m = float(maximum_range_m)
        self.maximum_rays_per_scan = int(maximum_rays_per_scan)
        self.crop_padding_cells = max(
            1, int(math.ceil(float(crop_padding_m) / self.resolution))
        )
        self.origin_x = None
        self.origin_y = None
        self.log_odds = np.zeros((self.size, self.size), dtype=np.float32)
        self.observed = np.zeros((self.size, self.size), dtype=bool)
        self.overhang_log_odds = np.zeros_like(self.log_odds)
        self.overhang_observed = np.zeros_like(self.observed)
        self.scan_count = 0
        self.ray_count = 0
        self.out_of_bounds_points = 0

    def clear(self):
        self.log_odds.fill(0.0)
        self.observed.fill(False)
        self.overhang_log_odds.fill(0.0)
        self.overhang_observed.fill(False)
        self.origin_x = None
        self.origin_y = None
        self.scan_count = 0
        self.ray_count = 0
        self.out_of_bounds_points = 0

    def initialize(self, sensor_xy):
        if self.origin_x is not None:
            return
        half_extent = self.size * self.resolution * 0.5
        self.origin_x = float(sensor_xy[0]) - half_extent
        self.origin_y = float(sensor_xy[1]) - half_extent

    def cell(self, x, y):
        if self.origin_x is None:
            return None
        column = int(math.floor((float(x) - self.origin_x) / self.resolution))
        row = int(math.floor((float(y) - self.origin_y) / self.resolution))
        if 0 <= row < self.size and 0 <= column < self.size:
            return row, column
        return None

    def _endpoint_cells(self, points_xy):
        cells = {
            cell
            for x, y in points_xy
            for cell in [self.cell(x, y)]
            if cell is not None
        }
        self.out_of_bounds_points += max(0, len(points_xy) - len(cells))
        ordered = sorted(cells)
        maximum = max(1, self.maximum_rays_per_scan)
        if len(ordered) > maximum:
            indices = np.linspace(
                0, len(ordered) - 1, maximum, dtype=np.int64
            )
            ordered = [ordered[int(index)] for index in indices]
        return ordered

    def _integrate_base(self, sensor_cell, endpoint_cells):
        for endpoint in endpoint_cells:
            ray = bresenham_cells(
                sensor_cell[0], sensor_cell[1], endpoint[0], endpoint[1]
            )
            if len(ray) > 1:
                rows, columns = zip(*ray[:-1])
                self.observed[rows, columns] = True
                self.log_odds[rows, columns] -= self.miss_log_odds
            row, column = endpoint
            self.observed[row, column] = True
            self.log_odds[row, column] += self.hit_log_odds
        np.clip(self.log_odds, -3.5, 3.5, out=self.log_odds)

    def _integrate_overhang(self, sensor_cell, endpoint_cells):
        hits = np.zeros_like(self.observed)
        if endpoint_cells:
            rows, columns = zip(*endpoint_cells)
            hits[rows, columns] = True
        hits = dilate_mask(hits, self.overhang_inflation_cells)

        range_cells = int(math.ceil(
            self.maximum_range_m / self.resolution
        ))
        row0 = max(0, sensor_cell[0] - range_cells)
        row1 = min(self.size, sensor_cell[0] + range_cells + 1)
        column0 = max(0, sensor_cell[1] - range_cells)
        column1 = min(self.size, sensor_cell[1] + range_cells + 1)
        rows_grid, columns_grid = np.ogrid[row0:row1, column0:column1]
        in_range = (
            (rows_grid - sensor_cell[0]) ** 2
            + (columns_grid - sensor_cell[1]) ** 2
            <= range_cells ** 2
        )
        local_observed = self.overhang_observed[row0:row1, column0:column1]
        local_hits = hits[row0:row1, column0:column1]
        stale = local_observed & in_range & ~local_hits
        local_odds = self.overhang_log_odds[row0:row1, column0:column1]
        local_odds[stale] -= self.overhang_miss_log_odds
        expired = stale & (local_odds <= 0.0)
        local_observed[expired] = False
        local_odds[expired] = 0.0

        self.overhang_observed[hits] = True
        self.overhang_log_odds[hits] += self.overhang_hit_log_odds
        np.clip(
            self.overhang_log_odds, 0.0, 3.5,
            out=self.overhang_log_odds,
        )

    def integrate_scan(self, sensor_xy, world_points_xyz):
        self.initialize(sensor_xy)
        sensor_cell = self.cell(*sensor_xy)
        if sensor_cell is None:
            return {"integrated": False, "reason": "sensor_outside_map"}

        points = np.asarray(world_points_xyz, dtype=np.float64).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        if points.size == 0:
            return {"integrated": False, "reason": "empty_scan"}
        delta = points[:, :2] - np.asarray(sensor_xy, dtype=np.float64)
        ranges = np.linalg.norm(delta, axis=1)
        in_range = (
            (ranges >= self.minimum_range_m)
            & (ranges <= self.maximum_range_m)
        )
        base = points[
            in_range
            & (points[:, 2] >= self.obstacle_min_z)
            & (points[:, 2] <= self.obstacle_max_z)
        ]
        overhang = points[
            in_range
            & (points[:, 2] >= self.overhang_min_z)
            & (points[:, 2] <= self.overhang_max_z)
        ]
        base_cells = self._endpoint_cells(base[:, :2])
        overhang_cells = self._endpoint_cells(overhang[:, :2])
        if not base_cells and not overhang_cells:
            return {"integrated": False, "reason": "no_obstacle_slice"}
        self._integrate_base(sensor_cell, base_cells)
        self._integrate_overhang(sensor_cell, overhang_cells)
        self.scan_count += 1
        self.ray_count += len(base_cells)
        return {
            "integrated": True,
            "base_endpoint_cells": len(base_cells),
            "overhang_endpoint_cells": len(overhang_cells),
        }

    def snapshot(self):
        if self.origin_x is None or not np.any(self.observed):
            return None
        values = np.full(self.observed.shape, -1, dtype=np.int8)
        values[self.observed & (self.log_odds <= self.free_log_odds)] = 0
        values[
            self.observed & (self.log_odds >= self.occupied_log_odds)
        ] = 100
        overhang_occupied = (
            self.overhang_observed
            & (self.overhang_log_odds >= self.overhang_occupied_log_odds)
        )
        values[overhang_occupied] = 100

        rows, columns = np.nonzero(self.observed | self.overhang_observed)
        row0 = max(0, int(rows.min()) - self.crop_padding_cells)
        row1 = min(self.size, int(rows.max()) + self.crop_padding_cells + 1)
        column0 = max(0, int(columns.min()) - self.crop_padding_cells)
        column1 = min(
            self.size, int(columns.max()) + self.crop_padding_cells + 1
        )
        cropped = values[row0:row1, column0:column1]
        filtered, filter_stats = filter_occupied_outliers(cropped)
        stats = {
            "scan_count": self.scan_count,
            "ray_count": self.ray_count,
            "occupied_cells_before_spatial_filter": int(
                np.count_nonzero(cropped == 100)
            ),
            "occupied_cells": int(np.count_nonzero(filtered == 100)),
            "free_cells": int(np.count_nonzero(filtered == 0)),
            "overhang_occupied_cells": int(
                np.count_nonzero(overhang_occupied)
            ),
            **filter_stats,
        }
        return (
            filtered,
            self.origin_x + column0 * self.resolution,
            self.origin_y + row0 * self.resolution,
            stats,
        )
