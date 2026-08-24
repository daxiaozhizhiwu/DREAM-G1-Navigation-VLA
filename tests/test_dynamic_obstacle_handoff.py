from __future__ import annotations

from dream.integration.dynamic_obstacles import build_dynamic_obstacle_snapshot


def graph(x: float, *, include: bool = True) -> dict:
    nodes = {}
    if include:
        nodes["chair_source"] = {
            "node_id": "chair_source",
            "persistent_id": "chair_007",
            "class_name": "office chair",
            "center": [x, 1.0, 0.45],
            "bbox_min": [x - 0.3, 0.7, 0.0],
            "bbox_max": [x + 0.3, 1.3, 0.9],
            "confidence": 0.82,
        }
    return {"nodes": nodes}


def test_moved_chair_keeps_id_and_publishes_velocity_and_footprint() -> None:
    first = build_dynamic_obstacle_snapshot(
        graph(1.0), stamp_sec=100.0, map_frame_validated=True
    )
    second = build_dynamic_obstacle_snapshot(
        graph(1.4), previous=first, stamp_sec=102.0, map_frame_validated=True
    )
    track = second["tracks"][0]
    assert second["ready_for_navigation"] is True
    assert track["object_id"] == "chair_007"
    assert track["moved"] is True
    assert abs(track["velocity_xy_mps"][0] - 0.2) < 1.0e-9
    assert track["footprint_source"] == "scene_graph_bbox_xy"
    assert len(track["footprint_xy_m"]) == 4


def test_missing_chair_is_retained_stale_then_expires() -> None:
    first = build_dynamic_obstacle_snapshot(
        graph(1.0), stamp_sec=100.0, map_frame_validated=True
    )
    stale = build_dynamic_obstacle_snapshot(
        graph(1.0, include=False),
        previous=first,
        stamp_sec=102.0,
        map_frame_validated=True,
    )
    assert stale["tracks"][0]["state"] == "stale"
    assert stale["tracks"][0]["navigation_active"] is True
    expired = build_dynamic_obstacle_snapshot(
        graph(1.0, include=False),
        previous=stale,
        stamp_sec=104.0,
        map_frame_validated=True,
    )
    assert expired["tracks"] == []


def test_unvalidated_map_frame_blocks_navigation_consumption() -> None:
    snapshot = build_dynamic_obstacle_snapshot(
        graph(1.0), stamp_sec=100.0, map_frame_validated=False
    )
    assert snapshot["tracks"]
    assert snapshot["ready_for_navigation"] is False
    assert snapshot["map_frame_validated"] is False
