#!/usr/bin/env python3
"""Create a synthetic, explicitly non-robot session map for interface tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    resolution = 0.05
    origin = [-15.0, -4.0, 0.0]
    width, height = 360, 200
    image = np.full((height, width), 254, dtype=np.uint8)
    image[[0, -1], :] = 0
    image[:, [0, -1]] = 0
    # A wall stub forces a non-trivial route while preserving connectivity.
    image[55:145, 185:191] = 0
    cv2.imwrite(str(output / "lidar_nav_map_latest.pgm"), image)
    (output / "lidar_nav_map_latest.yaml").write_text(
        yaml.safe_dump(
            {
                "image": "lidar_nav_map_latest.pgm",
                "mode": "trinary",
                "resolution": resolution,
                "origin": origin,
                "negate": 0,
                "occupied_thresh": 0.65,
                "free_thresh": 0.196,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    metadata = {
        "schema_version": "dream/synthetic-session-navigation-fixture/v1",
        "synthetic": True,
        "not_connected_to_g1": True,
        "frame_id": "map",
        "width": width,
        "height": height,
        "resolution_m": resolution,
        "origin": origin,
        "robot_xyt": [-14.0, -2.5, 0.0],
        "pose_valid": True,
        "pose_validation_reason": "synthetic_fixture",
    }
    (output / "lidar_nav_map_latest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    relocalization = {
        "state": "committed",
        "map_from_odom": np.eye(4, dtype=float).tolist(),
        "verify_successes": 5,
        "verify_attempts": 5,
        "verify_history": [
            {
                "attempt": index,
                "ok": True,
                "evaluation": {
                    "ok": True,
                    "fitness": 0.98,
                    "inlier_rmse": 0.03,
                },
            }
            for index in range(1, 6)
        ],
        "synthetic": True,
        "not_connected_to_g1": True,
    }
    (output / "relocalization_result.json").write_text(
        json.dumps(relocalization, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "keepouts.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "dream/reviewed-session-keepouts/v1",
                "frame_id": "reviewed_map",
                "operator_reviewed": True,
                "fixture_only": True,
                "polygons_reviewed_map": [],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "output_dir": str(output),
                "synthetic": True,
                "not_connected_to_g1": True,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
