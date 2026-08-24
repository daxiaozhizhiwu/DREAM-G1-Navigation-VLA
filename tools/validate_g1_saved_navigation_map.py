#!/usr/bin/env python3
"""Validate one operator-saved G1 navigation map triplet without ROS or motion."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-yaml", required=True, type=Path)
    parser.add_argument("--robot-radius-m", type=float, default=0.30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    yaml_path = args.map_yaml.expanduser().resolve()
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    errors: list[str] = []
    try:
        resolution = float(metadata["resolution"])
        origin = [float(value) for value in metadata["origin"]]
        mode = str(metadata.get("mode") or "trinary")
        negate = int(metadata.get("negate", 0))
        occupied_threshold = float(metadata.get("occupied_thresh", 0.65))
        free_threshold = float(metadata.get("free_thresh", 0.196))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid map YAML geometry: {exc}") from exc
    if resolution <= 0.0 or len(origin) != 3 or not all(
        math.isfinite(value) for value in [resolution, *origin]
    ):
        errors.append("resolution/origin is invalid")
    if abs(origin[2]) > 1.0e-6:
        errors.append("rotated map origin is unsupported")
    if mode != "trinary":
        errors.append("mode must be trinary")
    if negate != 0:
        errors.append("negate must be 0 for the reviewed G1 fixed-map flow")
    if not (0.0 <= free_threshold < occupied_threshold <= 1.0):
        errors.append("free/occupied thresholds are invalid")
    image_path = (yaml_path.parent / str(metadata.get("image") or "")).resolve()
    sidecar_path = yaml_path.with_suffix(".g1map.json")
    if not image_path.is_file():
        errors.append(f"PGM is missing: {image_path}")
    if not sidecar_path.is_file():
        errors.append(f"g1map sidecar is missing: {sidecar_path}")
    if errors:
        report = {"status": "FAIL", "errors": errors, "map_yaml": str(yaml_path)}
    else:
        pixels = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
        probability = 1.0 - pixels.astype(np.float32) / 255.0
        occupancy = np.full(pixels.shape, -1, dtype=np.int8)
        occupancy[probability > occupied_threshold] = 100
        occupancy[probability < free_threshold] = 0
        occupancy[pixels == 205] = -1
        free = occupancy == 0
        clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
        clearance_cells = max(1, int(math.ceil(args.robot_radius_m / resolution)))
        safe = free & (clearance >= clearance_cells)
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        anchor = [float(value) for value in (sidecar.get("anchor_pose") or [])]
        if sidecar.get("format") != "g1pilot-editable-map-v1":
            errors.append("g1map format must be g1pilot-editable-map-v1")
        if len(anchor) != 3 or not all(math.isfinite(value) for value in anchor):
            errors.append("g1map anchor_pose must contain three finite values")
            anchor_cell = None
        else:
            column = int(math.floor((anchor[0] - origin[0]) / resolution))
            row_bottom = int(math.floor((anchor[1] - origin[1]) / resolution))
            row = pixels.shape[0] - 1 - row_bottom
            anchor_cell = (row, column)
            if not (0 <= row < pixels.shape[0] and 0 <= column < pixels.shape[1]):
                errors.append("saved anchor pose is outside the map")
            elif not bool(safe[row, column]):
                errors.append(
                    "saved anchor pose is not in robot-radius-inflated known-free space"
                )
        if int(np.count_nonzero(safe)) == 0:
            errors.append("map has no robot-radius-inflated known-free cells")
        report = {
            "status": "PASS" if not errors else "FAIL",
            "errors": errors,
            "map_yaml": str(yaml_path),
            "map_yaml_sha256": sha256(yaml_path),
            "map_pgm": str(image_path),
            "map_pgm_sha256": sha256(image_path),
            "map_sidecar": str(sidecar_path),
            "map_sidecar_sha256": sha256(sidecar_path),
            "width": int(pixels.shape[1]),
            "height": int(pixels.shape[0]),
            "resolution_m": resolution,
            "origin": origin,
            "bounds_xy": [
                origin[0],
                origin[1],
                origin[0] + pixels.shape[1] * resolution,
                origin[1] + pixels.shape[0] * resolution,
            ],
            "occupied_cells": int(np.count_nonzero(occupancy == 100)),
            "unknown_cells": int(np.count_nonzero(occupancy == -1)),
            "known_free_cells": int(np.count_nonzero(free)),
            "inflated_safe_cells": int(np.count_nonzero(safe)),
            "robot_radius_m": float(args.robot_radius_m),
            "g1map_format": sidecar.get("format"),
            "anchor_pose": anchor,
            "anchor_cell": list(anchor_cell) if anchor_cell is not None else None,
        }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        atomic_json(args.output.expanduser().resolve(), report)
    print(rendered, end="")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
