"""Conservative filters for FAST-LIO point and occupancy maps."""

from collections import defaultdict

import numpy as np


def occupancy_support_mask_from_world_points(
    points_xy,
    width,
    height,
    resolution,
    origin_x=0.0,
    origin_y=0.0,
    origin_yaw=0.0,
):
    """Project world-frame XY evidence into an oriented occupancy grid."""
    width = int(width)
    height = int(height)
    resolution = float(resolution)
    if width <= 0 or height <= 0:
        raise ValueError("occupancy dimensions must be positive")
    if resolution <= 0.0:
        raise ValueError("occupancy resolution must be positive")
    points = np.asarray(points_xy, dtype=np.float64)
    if points.size == 0:
        return np.zeros((height, width), dtype=bool)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("world points must have shape (N, 2)")
    points = points[np.isfinite(points).all(axis=1)]
    support = np.zeros((height, width), dtype=bool)
    if not points.size:
        return support

    cosine = np.cos(float(origin_yaw))
    sine = np.sin(float(origin_yaw))
    delta_x = points[:, 0] - float(origin_x)
    delta_y = points[:, 1] - float(origin_y)
    columns = np.floor((cosine * delta_x + sine * delta_y) / resolution)
    rows = np.floor((-sine * delta_x + cosine * delta_y) / resolution)
    columns = columns.astype(np.int64)
    rows = rows.astype(np.int64)
    valid = (
        (rows >= 0)
        & (rows < height)
        & (columns >= 0)
        & (columns < width)
    )
    support[rows[valid], columns[valid]] = True
    return support


def remove_isolated_occupied_cells(
    data,
    width,
    height,
    occupied_threshold=50,
):
    """Clear occupied cells that have no occupied cell in their 8-neighborhood.

    Unknown and free cells are preserved byte-for-byte.  This deliberately
    removes only single-cell speckles: a two-cell object, a thin wall, and any
    larger connected obstacle remain occupied.
    """
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("occupancy dimensions must be positive")
    grid = np.asarray(data, dtype=np.int16)
    if grid.size != width * height:
        raise ValueError(
            f"occupancy data has {grid.size} cells, expected {width * height}"
        )
    grid = grid.reshape(height, width)
    occupied = grid >= int(occupied_threshold)
    has_neighbor = np.zeros_like(occupied)
    for row_offset in (-1, 0, 1):
        for column_offset in (-1, 0, 1):
            if row_offset == 0 and column_offset == 0:
                continue
            source_rows = slice(max(0, -row_offset), min(height, height - row_offset))
            source_columns = slice(
                max(0, -column_offset), min(width, width - column_offset)
            )
            target_rows = slice(max(0, row_offset), min(height, height + row_offset))
            target_columns = slice(
                max(0, column_offset), min(width, width + column_offset)
            )
            has_neighbor[target_rows, target_columns] |= occupied[
                source_rows, source_columns
            ]
    isolated = occupied & ~has_neighbor
    output = grid.copy()
    output[isolated] = 0
    return output.reshape(-1), int(np.count_nonzero(isolated))


def remove_unsupported_small_occupied_components(
    data,
    width,
    height,
    support_mask,
    max_component_cells=4,
    occupied_threshold=50,
    support_radius_cells=1,
):
    """Clear tiny occupied components only when 3-D obstacle support is absent.

    Components use 8-connectivity. ``support_mask`` marks occupancy cells that
    contain a persistent point above the floor; a small dilation tolerates map
    quantisation. Larger components are always retained, even without support,
    so thin walls cannot disappear if the 3-D preview is temporarily sparse.
    """
    width = int(width)
    height = int(height)
    max_component_cells = int(max_component_cells)
    support_radius_cells = int(support_radius_cells)
    if width <= 0 or height <= 0:
        raise ValueError("occupancy dimensions must be positive")
    if max_component_cells < 1:
        raise ValueError("max_component_cells must be at least 1")
    if support_radius_cells < 0:
        raise ValueError("support_radius_cells cannot be negative")

    grid = np.asarray(data, dtype=np.int16)
    if grid.size != width * height:
        raise ValueError(
            f"occupancy data has {grid.size} cells, expected {width * height}"
        )
    grid = grid.reshape(height, width)
    support = np.asarray(support_mask, dtype=bool)
    if support.shape != (height, width):
        raise ValueError(
            f"support mask has shape {support.shape}, expected {(height, width)}"
        )

    if support_radius_cells:
        dilated_support = np.zeros_like(support)
        radius = support_radius_cells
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
                dilated_support[target_rows, target_columns] |= support[
                    source_rows, source_columns
                ]
    else:
        dilated_support = support

    occupied = grid >= int(occupied_threshold)
    visited = np.zeros_like(occupied)
    output = grid.copy()
    removed_cells = 0
    removed_components = 0
    for start_row, start_column in np.argwhere(occupied):
        if visited[start_row, start_column]:
            continue
        component = []
        stack = [(int(start_row), int(start_column))]
        visited[start_row, start_column] = True
        while stack:
            row, column = stack.pop()
            component.append((row, column))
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
                    if not occupied[neighbor_row, neighbor_column]:
                        continue
                    if visited[neighbor_row, neighbor_column]:
                        continue
                    visited[neighbor_row, neighbor_column] = True
                    stack.append((neighbor_row, neighbor_column))

        if len(component) > max_component_cells:
            continue
        if any(dilated_support[row, column] for row, column in component):
            continue
        for row, column in component:
            output[row, column] = 0
        removed_cells += len(component)
        removed_components += 1

    return output.reshape(-1), removed_cells, removed_components


def persistent_spatial_voxel_points(
    voxels,
    confirmation_scans,
    confirmation_ratio,
    minimum_scan_observations=3,
    floor_max_z=0.12,
    minimum_air_voxels_per_confirmation_cell=3,
):
    """Average persistent voxels and reject unsupported points above the floor.

    ``voxels`` maps a 2-cm voxel key to ``[sum_x, sum_y, sum_z, count]``.
    ``confirmation_scans`` maps a coarser spatial key to the number of distinct
    scans that observed it.  The coarse-cell support check is inexpensive on
    the NX and complements temporal persistence without requiring SciPy.
    """
    confirmation_ratio = int(confirmation_ratio)
    minimum_scan_observations = int(minimum_scan_observations)
    minimum_air_voxels_per_confirmation_cell = int(
        minimum_air_voxels_per_confirmation_cell
    )
    if confirmation_ratio < 1:
        raise ValueError("confirmation_ratio must be at least 1")
    if minimum_scan_observations < 1:
        raise ValueError("minimum_scan_observations must be at least 1")
    if minimum_air_voxels_per_confirmation_cell < 1:
        raise ValueError(
            "minimum_air_voxels_per_confirmation_cell must be at least 1"
        )

    support = defaultdict(int)
    for key in voxels:
        confirmation_key = tuple(
            int(value) // confirmation_ratio for value in key
        )
        scan_observations = int(confirmation_scans.get(confirmation_key, 0))
        if scan_observations < minimum_scan_observations:
            continue
        support[confirmation_key] += 1

    points = []
    rejected_spatial = 0
    for key, values in voxels.items():
        confirmation_key = tuple(
            int(value) // confirmation_ratio for value in key
        )
        scan_observations = int(confirmation_scans.get(confirmation_key, 0))
        if scan_observations < minimum_scan_observations:
            continue
        sum_x, sum_y, sum_z, count = values
        if count <= 0:
            continue
        scale = 1.0 / float(count)
        z = float(sum_z) * scale
        if (
            z > float(floor_max_z)
            and support[confirmation_key]
            < minimum_air_voxels_per_confirmation_cell
        ):
            rejected_spatial += 1
            continue
        points.append((
            float(sum_x) * scale,
            float(sum_y) * scale,
            z,
            float(scan_observations),
        ))
    if not points:
        return np.empty((0, 4), dtype=np.float32), rejected_spatial
    return np.asarray(points, dtype=np.float32), rejected_spatial
