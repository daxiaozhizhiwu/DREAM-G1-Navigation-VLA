#!/usr/bin/env python3
"""Regression tests for the live S2 Collision Monitor parameter gate."""

import copy

from tools.s2_validate_collision_monitor import validate_collision_monitor


def frozen_document() -> dict:
    return {
        "/collision_monitor": {
            "ros__parameters": {
                "base_frame_id": "base_link",
                "odom_frame_id": "odom",
                "cmd_vel_in_topic": "/s2_nav2/cmd_vel_smoothed",
                "cmd_vel_out_topic": "/s2_nav2/cmd_vel",
                "transform_tolerance": 0.30,
                "source_timeout": 3.00,
                "base_shift_correction": False,
                "stop_pub_timeout": 1.0,
                "polygons": ["EmergencyStopZone", "CollisionApproach"],
                "EmergencyStopZone.type": "polygon",
                "EmergencyStopZone.points": [
                    0.56,
                    0.46,
                    0.56,
                    -0.46,
                    -0.56,
                    -0.46,
                    -0.56,
                    0.46,
                ],
                "EmergencyStopZone.action_type": "stop",
                "EmergencyStopZone.max_points": 1,
                "EmergencyStopZone.enabled": True,
                "CollisionApproach.type": "circle",
                "CollisionApproach.radius": 0.75,
                "CollisionApproach.action_type": "approach",
                "CollisionApproach.time_before_collision": 1.5,
                "CollisionApproach.simulation_time_step": 0.05,
                "CollisionApproach.max_points": 1,
                "CollisionApproach.enabled": True,
                "observation_sources": ["pointcloud", "ultrasonic"],
                "pointcloud.type": "pointcloud",
                "pointcloud.topic": "/s2_lidar_slam/point_cloud",
                "pointcloud.min_height": 0.05,
                "pointcloud.max_height": 1.80,
                "pointcloud.enabled": True,
                "ultrasonic.type": "pointcloud",
                "ultrasonic.topic": "/s2_ultrasonic/points",
                "ultrasonic.min_height": 0.0,
                "ultrasonic.max_height": 0.50,
                "ultrasonic.enabled": True,
            }
        }
    }


def main() -> None:
    result = validate_collision_monitor(frozen_document())
    assert result["valid"] is True
    assert result["approach_radius_m"] == 0.75

    unsafe = copy.deepcopy(frozen_document())
    unsafe["/collision_monitor"]["ros__parameters"][
        "EmergencyStopZone.enabled"
    ] = False
    try:
        validate_collision_monitor(unsafe)
    except ValueError:
        pass
    else:
        raise AssertionError("disabled emergency zone must be rejected")

    bypass = copy.deepcopy(frozen_document())
    bypass["/collision_monitor"]["ros__parameters"][
        "cmd_vel_out_topic"
    ] = "/move/ManualMoveCmd"
    try:
        validate_collision_monitor(bypass)
    except ValueError:
        pass
    else:
        raise AssertionError("collision output bypass must be rejected")

    print("collision monitor runtime validation: PASS")


if __name__ == "__main__":
    main()
