#!/usr/bin/env python3
"""Conservatively remove sparse airborne points from a saved FAST-LIO PCD."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def read_binary_xyzi_pcd(path: Path):
    header = []
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD header has no DATA line: {path}")
            header.append(line)
            if line.startswith(b"DATA "):
                if line.strip() != b"DATA binary":
                    raise ValueError("Only binary PCD files are supported")
                break
        payload = stream.read()
    points = np.frombuffer(payload, dtype="<f4")
    if points.size % 4:
        raise ValueError("Expected x/y/z/intensity FLOAT32 records")
    return header, points.reshape(-1, 4).copy()


def write_binary_xyzi_pcd(path: Path, points: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {len(points)}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(points)}\n"
        "DATA binary\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(np.asarray(points, dtype="<f4").tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--removed-output", type=Path)
    parser.add_argument("--floor-max-z", type=float, default=0.12)
    parser.add_argument("--radius", type=float, default=0.08)
    parser.add_argument("--isolated-max-neighbors", type=int, default=2)
    parser.add_argument("--weak-max-neighbors", type=int, default=7)
    parser.add_argument("--weak-max-observations", type=float, default=2.0)
    parser.add_argument("--minimum-air-neighbors", type=int, default=0)
    parser.add_argument("--minimum-air-observations", type=float, default=0.0)
    parser.add_argument("--max-passes", type=int, default=1)
    args = parser.parse_args()

    _, points = read_binary_xyzi_pcd(args.input)
    input_count = len(points)
    removed_chunks = []
    kept = points
    for pass_index in range(1, max(1, args.max_passes) + 1):
        finite = np.isfinite(kept).all(axis=1)
        neighbor_count = np.zeros(len(kept), dtype=np.int32)
        if finite.any():
            xyz = kept[finite, :3].astype(np.float64, copy=False)
            neighbor_count[finite] = (
                cKDTree(xyz).query_ball_point(
                    xyz, r=args.radius, return_length=True, workers=-1
                )
                - 1
            )

        airborne = kept[:, 2] > args.floor_max_z
        spatially_isolated = neighbor_count <= args.isolated_max_neighbors
        weak_and_sparse = (
            (kept[:, 3] <= args.weak_max_observations)
            & (neighbor_count <= args.weak_max_neighbors)
        )
        below_air_neighbor_minimum = (
            args.minimum_air_neighbors > 0
        ) & (neighbor_count < args.minimum_air_neighbors)
        below_air_observation_minimum = (
            args.minimum_air_observations > 0
        ) & (kept[:, 3] < args.minimum_air_observations)
        remove = ~finite | (
            airborne
            & (
                spatially_isolated
                | weak_and_sparse
                | below_air_neighbor_minimum
                | below_air_observation_minimum
            )
        )
        pass_removed = int(remove.sum())
        print(f"pass_{pass_index}_removed={pass_removed}")
        if not pass_removed:
            break
        removed_chunks.append(kept[remove])
        kept = kept[~remove]
    removed = (
        np.concatenate(removed_chunks)
        if removed_chunks
        else np.empty((0, 4), dtype=np.float32)
    )

    write_binary_xyzi_pcd(args.output, kept)
    if args.removed_output:
        write_binary_xyzi_pcd(args.removed_output, removed)
    print(f"input_points={input_count}")
    print(f"kept_points={len(kept)}")
    print(f"removed_points={len(removed)}")
    print(f"removed_percent={100.0 * len(removed) / input_count:.3f}")
    print(f"output={args.output}")
    if args.removed_output:
        print(f"removed_output={args.removed_output}")


if __name__ == "__main__":
    main()
