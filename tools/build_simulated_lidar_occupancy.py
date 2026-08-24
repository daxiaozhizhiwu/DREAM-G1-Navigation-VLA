#!/usr/bin/env python3
"""Build a Nav2 occupancy grid from simulated lidar scans and sensor poses."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
from PIL import Image


def bresenham(x0: int, y0: int, x1: int, y1: int) -> Iterable[tuple[int, int]]:
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            return
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x0 += sx
        if doubled <= dx:
            error += dx
            y0 += sy


def load_measurements(capture_dir: Path, ray_stride: int) -> tuple[list[dict], dict]:
    frames_payload = json.loads((capture_dir / "frames.json").read_text(encoding="utf-8"))
    frames = frames_payload.get("frames", frames_payload) if isinstance(frames_payload, dict) else frames_payload
    measurements = []
    lidar_meta: dict = {}
    for frame in frames:
        lidar = frame.get("lidar") if isinstance(frame, dict) else None
        if not isinstance(lidar, dict):
            continue
        scan = np.load(Path(lidar["scan_path"])).astype(np.float64).reshape(-1)
        pose = np.load(Path(lidar["pose_path"])).astype(np.float64)
        if pose.shape != (4, 4) or scan.size < 2:
            continue
        fov_deg = float(lidar.get("horizontal_fov_deg", 360.0))
        # Match OmniGibson ScanSensor.get_local_occupancy_grid exactly.
        angles = np.linspace(-0.5 * math.radians(fov_deg), 0.5 * math.radians(fov_deg), scan.size)
        indices = np.arange(0, scan.size, max(1, int(ray_stride)))
        ranges = scan[indices]
        angles = angles[indices]
        valid = np.isfinite(ranges) & (ranges >= float(lidar["min_range_m"])) & (ranges <= float(lidar["max_range_m"]))
        ranges = ranges[valid]
        angles = angles[valid]
        if not ranges.size:
            continue
        local = np.stack((ranges * np.cos(angles), ranges * np.sin(angles), np.zeros_like(ranges)), axis=1)
        world = (pose[:3, :3] @ local.T).T + pose[:3, 3]
        measurements.append(
            {
                "origin": pose[:2, 3].copy(),
                "endpoints": world[:, :2],
                "ranges": ranges,
                "max_range": float(lidar["max_range_m"]),
            }
        )
        lidar_meta = lidar
    if not measurements:
        raise RuntimeError("no valid lidar measurements were found under the capture directory")
    return measurements, lidar_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--padding-m", type=float, default=1.0)
    parser.add_argument("--ray-stride", type=int, default=1)
    parser.add_argument("--min-occupied-hits", type=int, default=2)
    parser.add_argument("--max-range-hit-ratio", type=float, default=0.985)
    args = parser.parse_args()

    capture_dir = Path(args.capture_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    measurements, lidar_meta = load_measurements(capture_dir, args.ray_stride)
    all_xy = np.concatenate(
        [np.concatenate((item["origin"][None, :], item["endpoints"]), axis=0) for item in measurements], axis=0
    )
    lower = np.floor((all_xy.min(axis=0) - float(args.padding_m)) / args.resolution) * args.resolution
    upper = np.ceil((all_xy.max(axis=0) + float(args.padding_m)) / args.resolution) * args.resolution
    width, height = np.maximum(1, np.ceil((upper - lower) / args.resolution).astype(int)).tolist()
    free_counts = np.zeros((height, width), dtype=np.uint16)
    hit_counts = np.zeros((height, width), dtype=np.uint16)

    def grid(xy: np.ndarray) -> tuple[int, int]:
        return int(math.floor((xy[0] - lower[0]) / args.resolution)), int(
            math.floor((xy[1] - lower[1]) / args.resolution)
        )

    ray_count = 0
    hit_ray_count = 0
    for item in measurements:
        ox, oy = grid(item["origin"])
        for endpoint, distance in zip(item["endpoints"], item["ranges"]):
            ex, ey = grid(endpoint)
            cells = list(bresenham(ox, oy, ex, ey))
            endpoint_is_hit = bool(distance < item["max_range"] * float(args.max_range_hit_ratio))
            free_cells = cells[:-1] if endpoint_is_hit else cells
            for x, y in free_cells:
                if 0 <= x < width and 0 <= y < height:
                    free_counts[y, x] = min(np.iinfo(np.uint16).max, int(free_counts[y, x]) + 1)
            if endpoint_is_hit and 0 <= ex < width and 0 <= ey < height:
                hit_counts[ey, ex] = min(np.iinfo(np.uint16).max, int(hit_counts[ey, ex]) + 1)
                hit_ray_count += 1
            ray_count += 1

    occupied = hit_counts >= max(1, int(args.min_occupied_hits))
    free = (free_counts > 0) & ~occupied
    pgm = np.full((height, width), 205, dtype=np.uint8)
    pgm[free] = 254
    pgm[occupied] = 0
    # ROS maps store row zero at the image top while map origin is bottom-left.
    Image.fromarray(np.flipud(pgm), mode="L").save(output_dir / "map.pgm")
    map_yaml = {
        "image": "map.pgm",
        "mode": "trinary",
        "resolution": float(args.resolution),
        "origin": [float(lower[0]), float(lower[1]), 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
    }
    (output_dir / "map.yaml").write_text(yaml.safe_dump(map_yaml, sort_keys=False), encoding="utf-8")
    metadata = {
        "schema_version": "dream/simulated_lidar_occupancy/v1",
        "source": "omnigibson_scan_sensor_ranges_and_sensor_poses",
        "ground_truth_traversability_used": False,
        "scan_angle_model": "uniform_horizontal_fov_counterclockwise",
        "horizontal_fov_deg": float(lidar_meta.get("horizontal_fov_deg", 360.0)),
        "resolution_m": float(args.resolution),
        "origin_xy": lower.tolist(),
        "width": int(width),
        "height": int(height),
        "frames": len(measurements),
        "rays": int(ray_count),
        "hit_rays": int(hit_ray_count),
        "occupied_cells": int(occupied.sum()),
        "free_cells": int(free.sum()),
        "unknown_cells": int((~occupied & ~free).sum()),
        "parameters": {
            "padding_m": float(args.padding_m),
            "ray_stride": int(args.ray_stride),
            "min_occupied_hits": int(args.min_occupied_hits),
            "max_range_hit_ratio": float(args.max_range_hit_ratio),
        },
        "map_yaml": str(output_dir / "map.yaml"),
        "map_pgm": str(output_dir / "map.pgm"),
    }
    (output_dir / "lidar_occupancy_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
