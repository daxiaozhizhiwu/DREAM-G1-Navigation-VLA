import cv2
import numpy as np

from dream.navigation.viewpoint import CameraModel, OccupancyMap, plan_fixture_viewpoints
from dream.scene_graph.inspection_progress import register_inspection_view
from dream.scene_graph.multiview_fusion import fuse_current_capture_nodes


def large_table_plan():
    resolution = 0.05
    size = 240
    origin = (-6.0, -6.0, 0.0)
    xs = origin[0] + np.arange(size) * resolution
    ys = origin[1] + (size - 1 - np.arange(size)) * resolution
    xx, yy = np.meshgrid(xs, ys)
    free = xx * xx + yy * yy > 2.05**2
    image = np.where(free, 255, 0).astype(np.uint8)
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * resolution
    occupancy = OccupancyMap(image, resolution, origin, clearance)
    transform = np.eye(4)
    transform[:3, 3] = [0.15, 0.0, 1.35]
    camera = CameraModel(
        640,
        360,
        np.asarray([[760.0, 0.0, 320.0], [0.0, 760.0, 180.0], [0.0, 0.0, 1.0]]),
        transform,
        0.25,
        7.0,
        0.04,
    )
    fixture = {
        "node_id": "large_table",
        "class_name": "table",
        "bbox_min": [-2.0, -2.0, 0.68],
        "bbox_max": [2.0, 2.0, 0.78],
        "support_surface_z": 0.78,
        "footprint_shape": "circle",
        "radius_m": 2.0,
    }
    return plan_fixture_viewpoints(
        fixture,
        occupancy,
        camera,
        standoff_m=1.0,
        angle_samples=72,
        robot_radius_m=0.4,
        safety_margin_m=0.1,
        surface_grid_size=31,
        required_coverage=0.90,
        max_views=6,
        allow_partial_views=True,
        minimum_view_coverage=0.05,
        support_focus_classes="table",
    )


def test_large_round_table_requires_and_accepts_three_partial_views():
    result = large_table_plan()
    assert result["ok"] is True
    assert len(result["selected_viewpoints"]) >= 3
    assert max(item["surface_coverage"] for item in result["candidates"]) < 0.90
    assert result["combined_surface_coverage"] >= 0.90
    assert result["inspection_surface"] == "circular_top_surface"


def test_fixture_progress_completes_only_after_covered_union_reaches_gate():
    plan = large_table_plan()
    progress = {"schema_version": "dream/multiview-inspection-progress/v1", "fixtures": {}}
    states = []
    for index, view in enumerate(plan["selected_viewpoints"]):
        progress, state = register_inspection_view(
            progress,
            fixture_id="large_table",
            multiview_contract={
                "viewpoint_id": view["candidate_id"],
                "visible_surface_indices": view["visible_surface_indices"],
                "surface_sample_count": plan["surface_sample_count"],
                "required_combined_coverage": plan["required_coverage"],
                "required_view_count": len(plan["selected_viewpoints"]),
            },
            capture_dir=f"view_{index}",
        )
        states.append(state)
    assert all(state["complete"] is False for state in states[:-1])
    assert states[-1]["complete"] is True


def test_multiview_fusion_matches_across_views_but_not_within_one_view():
    nodes = {
        "old": {
            "class_name": "coke can",
            "parent_id": "table",
            "center": [0.0, 0.0, 0.8],
            "confidence": 0.8,
            "source": "local_fine_grained_image",
            "evidence": {"capture_dir": "view_1"},
        },
        "new_match": {
            "class_name": "coke can",
            "parent_id": "table",
            "center": [0.02, 0.0, 0.8],
            "confidence": 0.9,
            "source": "local_fine_grained_image",
            "evidence": {"capture_dir": "view_2"},
        },
        "new_neighbor": {
            "class_name": "coke can",
            "parent_id": "table",
            "center": [0.06, 0.0, 0.8],
            "confidence": 0.85,
            "source": "local_fine_grained_image",
            "evidence": {"capture_dir": "view_2"},
        },
    }
    edges = [
        {"child_id": node_id, "parent_id": "table", "relation": "on"}
        for node_id in nodes
    ]
    fused_nodes, fused_edges, audit = fuse_current_capture_nodes(
        nodes,
        edges,
        current_node_ids=["new_match", "new_neighbor"],
        maximum_center_distance_m=0.07,
    )
    assert audit["matched_count"] == 1
    assert set(fused_nodes) == {"old", "new_neighbor"}
    assert len(fused_edges) == 2
    assert len(fused_nodes["old"]["evidence"]["observations"]) == 2
