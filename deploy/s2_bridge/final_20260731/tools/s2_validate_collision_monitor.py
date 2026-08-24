#!/usr/bin/env python3
"""Fail-closed validation of the live S2 Collision Monitor parameter dump."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, required=True)
    return parser.parse_args()


def get_param(params: dict[str, Any], key: str) -> Any:
    """Read either ROS 2's nested YAML dump or a flat dotted-key mapping."""
    if key in params:
        return params[key]
    value: Any = params
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def require_equal(params: dict[str, Any], key: str, expected: Any) -> None:
    actual = get_param(params, key)
    if actual != expected:
        raise ValueError(f"{key}: expected {expected!r}, got {actual!r}")


def require_float(
    params: dict[str, Any],
    key: str,
    expected: float,
    *,
    tolerance: float = 1.0e-9,
) -> None:
    actual = get_param(params, key)
    if isinstance(actual, bool):
        raise ValueError(f"{key}: expected numeric value, got bool")
    try:
        value = float(actual)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{key}: expected numeric value, got {actual!r}") from error
    if not math.isfinite(value) or abs(value - expected) > tolerance:
        raise ValueError(f"{key}: expected {expected}, got {actual!r}")


def collision_params(document: Any) -> dict[str, Any]:
    if not isinstance(document, dict):
        raise ValueError("parameter dump must be a mapping")
    matches = [
        value
        for name, value in document.items()
        if str(name).rstrip("/").endswith("collision_monitor")
    ]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise ValueError("parameter dump must contain exactly one collision_monitor node")
    params = matches[0].get("ros__parameters")
    if not isinstance(params, dict):
        raise ValueError("collision_monitor ros__parameters is missing")
    return params


def validate_collision_monitor(document: Any) -> dict[str, Any]:
    params = collision_params(document)
    exact = {
        "base_frame_id": "base_link",
        "odom_frame_id": "odom",
        "cmd_vel_in_topic": "/s2_nav2/cmd_vel_smoothed",
        "cmd_vel_out_topic": "/s2_nav2/cmd_vel",
        "base_shift_correction": False,
        "polygons": ["EmergencyStopZone", "CollisionApproach"],
        "EmergencyStopZone.type": "polygon",
        "EmergencyStopZone.action_type": "stop",
        "EmergencyStopZone.max_points": 1,
        "EmergencyStopZone.enabled": True,
        "CollisionApproach.type": "circle",
        "CollisionApproach.action_type": "approach",
        "CollisionApproach.max_points": 1,
        "CollisionApproach.enabled": True,
        "observation_sources": ["pointcloud", "ultrasonic"],
        "pointcloud.type": "pointcloud",
        "pointcloud.topic": "/s2_lidar_slam/point_cloud",
        "pointcloud.enabled": True,
        "ultrasonic.type": "pointcloud",
        "ultrasonic.topic": "/s2_ultrasonic/points",
        "ultrasonic.enabled": True,
    }
    for key, expected in exact.items():
        require_equal(params, key, expected)

    floats = {
        "transform_tolerance": 0.30,
        "source_timeout": 3.00,
        "stop_pub_timeout": 1.0,
        "CollisionApproach.radius": 0.75,
        "CollisionApproach.time_before_collision": 1.5,
        "CollisionApproach.simulation_time_step": 0.05,
        "pointcloud.min_height": 0.05,
        "pointcloud.max_height": 1.80,
        "ultrasonic.min_height": 0.0,
        "ultrasonic.max_height": 0.50,
    }
    for key, expected in floats.items():
        require_float(params, key, expected)

    expected_points = [
        0.56,
        0.46,
        0.56,
        -0.46,
        -0.56,
        -0.46,
        -0.56,
        0.46,
    ]
    points = get_param(params, "EmergencyStopZone.points")
    if not isinstance(points, list) or len(points) != len(expected_points):
        raise ValueError("EmergencyStopZone.points has the wrong shape")
    for index, expected in enumerate(expected_points):
        try:
            actual = float(points[index])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"EmergencyStopZone.points[{index}] is not numeric"
            ) from error
        if not math.isfinite(actual) or abs(actual - expected) > 1.0e-9:
            raise ValueError(
                f"EmergencyStopZone.points[{index}]: "
                f"expected {expected}, got {points[index]!r}"
            )

    return {
        "schema_version": "dream/s2-collision-monitor-validation/v1",
        "valid": True,
        "cmd_vel_chain": [
            params["cmd_vel_in_topic"],
            params["cmd_vel_out_topic"],
        ],
        "emergency_stop_polygon_xy": expected_points,
        "approach_radius_m": float(
            get_param(params, "CollisionApproach.radius")
        ),
        "source_timeout_sec": float(params["source_timeout"]),
        "observation_sources": list(params["observation_sources"]),
    }


def main() -> None:
    args = parse_args()
    try:
        document = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
        result = validate_collision_monitor(document)
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as error:
        raise SystemExit(f"collision monitor validation failed: {error}") from error
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
