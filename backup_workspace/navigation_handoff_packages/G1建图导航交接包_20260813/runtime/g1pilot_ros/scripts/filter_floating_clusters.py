#!/usr/bin/env python3
"""Remove only small, disconnected airborne clusters from an XYZI PCD."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from filter_saved_pcd import read_binary_xyzi_pcd, write_binary_xyzi_pcd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--removed-output", type=Path)
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--floor-contact-z", type=float, default=0.20)
    parser.add_argument("--maximum-floating-voxels", type=int, default=19)
    parser.add_argument("--maximum-weak-floating-voxels", type=int, default=0)
    parser.add_argument(
        "--weak-component-median-observations", type=float, default=0.0
    )
    parser.add_argument("--minimum-point-observations", type=float, default=0.0)
    args = parser.parse_args()

    _, points = read_binary_xyzi_pcd(args.input)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        raise ValueError("Input contains non-finite points")
    voxel_keys = np.floor(points[:, :3] / args.voxel_size).astype(np.int32)
    unique_keys, point_voxels, voxel_point_counts = np.unique(
        voxel_keys, axis=0, return_inverse=True, return_counts=True
    )
    voxel_count = len(unique_keys)
    parents = np.arange(voxel_count, dtype=np.int32)
    component_sizes = np.ones(voxel_count, dtype=np.int32)

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = int(parents[index])
        return index

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if component_sizes[left_root] < component_sizes[right_root]:
            left_root, right_root = right_root, left_root
        parents[right_root] = left_root
        component_sizes[left_root] += component_sizes[right_root]

    voxel_index = {tuple(key): index for index, key in enumerate(unique_keys)}
    # Only half of the 26-neighborhood is needed for undirected union.
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) > (0, 0, 0)
    ]
    for index, (x, y, z) in enumerate(unique_keys):
        for dx, dy, dz in offsets:
            neighbor = voxel_index.get(
                (int(x + dx), int(y + dy), int(z + dz))
            )
            if neighbor is not None:
                union(index, neighbor)

    voxel_roots = np.fromiter(
        (find(index) for index in range(voxel_count)),
        dtype=np.int32,
        count=voxel_count,
    )
    component_voxels = defaultdict(int)
    component_points = defaultdict(int)
    component_min_z = {}
    for index, root_value in enumerate(voxel_roots):
        root = int(root_value)
        component_voxels[root] += 1
        component_points[root] += int(voxel_point_counts[index])
        voxel_min_z = float(unique_keys[index, 2]) * args.voxel_size
        component_min_z[root] = min(
            component_min_z.get(root, voxel_min_z), voxel_min_z
        )

    point_roots = voxel_roots[point_voxels]
    component_median_observations = {}
    point_order = np.argsort(point_roots, kind="stable")
    sorted_roots = point_roots[point_order]
    boundaries = np.flatnonzero(np.diff(sorted_roots)) + 1
    for indices in np.split(point_order, boundaries):
        root = int(point_roots[indices[0]])
        component_median_observations[root] = float(
            np.median(points[indices, 3])
        )

    removable_roots = set()
    weak_component_roots = set()
    for root, count in component_voxels.items():
        if component_min_z[root] <= args.floor_contact_z:
            continue
        if count <= args.maximum_floating_voxels:
            removable_roots.add(root)
            continue
        weak_component = (
            args.maximum_weak_floating_voxels > 0
            and count <= args.maximum_weak_floating_voxels
            and args.weak_component_median_observations > 0
            and component_median_observations[root]
            <= args.weak_component_median_observations
        )
        if weak_component:
            removable_roots.add(root)
            weak_component_roots.add(root)

    remove_by_component = np.isin(
        point_roots, np.fromiter(removable_roots, dtype=np.int32)
    )
    remove_by_observation = (
        args.minimum_point_observations > 0
    ) & (points[:, 3] < args.minimum_point_observations)
    remove = remove_by_component | remove_by_observation
    kept = points[~remove]
    removed = points[remove]
    write_binary_xyzi_pcd(args.output, kept)
    if args.removed_output:
        write_binary_xyzi_pcd(args.removed_output, removed)

    print(f"input_points={len(points)}")
    print(f"unique_voxels={voxel_count}")
    print(f"components={len(component_voxels)}")
    print(f"removed_components={len(removable_roots)}")
    print(f"removed_weak_components={len(weak_component_roots)}")
    print(f"removed_low_observation_points={int(remove_by_observation.sum())}")
    print(f"kept_points={len(kept)}")
    print(f"removed_points={len(removed)}")
    print(f"removed_percent={100.0 * len(removed) / len(points):.3f}")
    print(f"output={args.output}")
    if args.removed_output:
        print(f"removed_output={args.removed_output}")


if __name__ == "__main__":
    main()
