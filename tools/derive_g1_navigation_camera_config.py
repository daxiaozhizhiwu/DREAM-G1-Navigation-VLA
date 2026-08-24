#!/usr/bin/env python3
"""Derive the camera extrinsic for the fixed-map navigation base convention."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import yaml


def derive_navigation_base_to_camera(
    base_to_camera: np.ndarray, yaw_offset_deg: float
) -> np.ndarray:
    source = np.asarray(base_to_camera, dtype=np.float64)
    if source.shape != (4, 4) or not np.isfinite(source).all():
        raise ValueError("base_to_camera must be a finite 4x4 matrix")
    yaw = math.radians(float(yaw_offset_deg))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    navigation_base_to_calibration_base = np.eye(4, dtype=np.float64)
    navigation_base_to_calibration_base[:3, :3] = [
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ]
    return navigation_base_to_calibration_base @ source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--yaw-offset-deg", type=float, default=180.0)
    parser.add_argument("--navigation-pose-topic", default="/lidar_odometry/pose_fixed")
    args = parser.parse_args()

    source_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    payload = yaml.safe_load(source_path.read_text(encoding="utf-8")) or {}
    matrix = (
        ((payload.get("extrinsics") or {}).get("base_to_camera") or {}).get(
            "matrix"
        )
    )
    derived = derive_navigation_base_to_camera(
        np.asarray(matrix, dtype=np.float64), args.yaw_offset_deg
    )
    result = copy.deepcopy(payload)
    result.setdefault("extrinsics", {}).setdefault("base_to_camera", {})[
        "matrix"
    ] = derived.astype(float).tolist()
    result.setdefault("calibration", {})["navigation_base_convention_adapter"] = {
        "source_config": str(source_path),
        "source_pose_convention": "raw_full_fast_lio_calibration_base",
        "target_pose_convention": "fixed_map_navigation_base",
        "navigation_pose_topic": str(args.navigation_pose_topic),
        "yaw_offset_deg": float(args.yaw_offset_deg),
        "application": (
            "camera_pose_only; OmniGibson articulation root remains identity in "
            "the fixed-map navigation base"
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(result, sort_keys=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
