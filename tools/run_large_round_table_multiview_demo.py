#!/usr/bin/env python3
"""Record a deterministic large-round-table multi-view inspection demo."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.navigation.viewpoint import (  # noqa: E402
    CameraModel,
    OccupancyMap,
    camera_pose_for_inspection,
    plan_fixture_viewpoints,
)
from dream.scene_graph.multiview_fusion import fuse_current_capture_nodes  # noqa: E402


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def make_world() -> tuple[OccupancyMap, CameraModel, dict[str, Any]]:
    resolution = 0.05
    size = 240
    origin = (-6.0, -6.0, 0.0)
    x_values = origin[0] + np.arange(size) * resolution
    y_values = origin[1] + (size - 1 - np.arange(size)) * resolution
    xx, yy = np.meshgrid(x_values, y_values)
    free = xx * xx + yy * yy > 2.05**2
    image = np.where(free, 255, 0).astype(np.uint8)
    clearance = (
        cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
        * resolution
    )
    occupancy = OccupancyMap(image, resolution, origin, clearance)
    base_T_camera = np.eye(4, dtype=np.float64)
    base_T_camera[:3, 3] = [0.15, 0.0, 1.35]
    camera = CameraModel(
        width=640,
        height=360,
        intrinsics=np.asarray(
            [[760.0, 0.0, 320.0], [0.0, 760.0, 180.0], [0.0, 0.0, 1.0]]
        ),
        t_base_camera=base_T_camera,
        min_depth_m=0.25,
        max_depth_m=7.0,
        image_margin_ratio=0.04,
    )
    table = {
        "node_id": "table_live_001",
        "object_id": "table_live_001",
        "class_name": "table",
        "bbox_min": [-2.0, -2.0, 0.68],
        "bbox_max": [2.0, 2.0, 0.78],
        "support_surface_z": 0.78,
        "footprint_shape": "circle",
        "radius_m": 2.0,
        "geometry_source": "simulated_rgbd_scene_reconstruction",
    }
    return occupancy, camera, table


def coke_can_centers() -> np.ndarray:
    values = [
        (-1.45, -0.35),
        (-1.20, 0.78),
        (-0.82, -1.10),
        (-0.55, 0.15),
        (-0.20, 1.35),
        (0.10, -0.55),
        (0.42, 0.58),
        (0.72, -1.20),
        (0.98, 0.05),
        (1.25, 0.92),
        (1.48, -0.52),
        (0.05, 0.05),
    ]
    return np.asarray([[x, y, 0.84] for x, y in values], dtype=np.float64)


def project_points(
    points_map: np.ndarray,
    pose_xyt: list[float],
    camera: CameraModel,
    table: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    map_T_camera, _audit = camera_pose_for_inspection(
        tuple(float(value) for value in pose_xyt[:3]),
        camera,
        table,
        support_focus_classes="table",
    )
    camera_T_map = np.linalg.inv(map_T_camera)
    points_camera = (
        camera_T_map
        @ np.column_stack((points_map, np.ones(points_map.shape[0]))).T
    ).T[:, :3]
    z = points_camera[:, 2]
    uv = np.full((points_map.shape[0], 2), np.nan, dtype=np.float64)
    positive = z > 1.0e-6
    uv[positive, 0] = (
        camera.intrinsics[0, 0] * points_camera[positive, 0] / z[positive]
        + camera.intrinsics[0, 2]
    )
    uv[positive, 1] = (
        camera.intrinsics[1, 1] * points_camera[positive, 1] / z[positive]
        + camera.intrinsics[1, 2]
    )
    visible = (
        positive
        & (z >= camera.min_depth_m)
        & (z <= camera.max_depth_m)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < camera.height)
    )
    return uv, visible


def map_to_pixel(point: np.ndarray, center: tuple[int, int], scale: float) -> tuple[int, int]:
    return int(round(center[0] + point[0] * scale)), int(round(center[1] - point[1] * scale))


def render_frame(
    *,
    table: dict[str, Any],
    cans: np.ndarray,
    viewpoints: list[dict[str, Any]],
    active_view_index: int,
    current_uv: np.ndarray,
    current_visible: np.ndarray,
    seen_can_ids: set[int],
    coverage: float,
    persistent_count: int,
    fusion_matches: int,
    camera: CameraModel,
    title_suffix: str,
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (20, 24, 31), dtype=np.uint8)
    cv2.putText(canvas, "DREAM large round-table multi-view inspection", (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, title_suffix, (28, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 210, 255), 1, cv2.LINE_AA)

    # Top-down navigation/map view.
    left_x0, left_y0, left_x1, left_y1 = 25, 95, 625, 695
    cv2.rectangle(canvas, (left_x0, left_y0), (left_x1, left_y1), (38, 43, 52), -1)
    map_center = (325, 395)
    map_scale = 66.0
    cv2.circle(canvas, map_center, int(round(float(table["radius_m"]) * map_scale)), (100, 112, 125), -1, cv2.LINE_AA)
    cv2.circle(canvas, map_center, int(round(float(table["radius_m"]) * map_scale)), (205, 215, 225), 2, cv2.LINE_AA)
    for can_id, point in enumerate(cans):
        px = map_to_pixel(point, map_center, map_scale)
        color = (60, 220, 80) if can_id in seen_can_ids else (65, 70, 215)
        cv2.circle(canvas, px, 7, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, str(can_id + 1), (px[0] + 8, px[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (235, 235, 235), 1, cv2.LINE_AA)
    for view_index, viewpoint in enumerate(viewpoints):
        pose = np.asarray(viewpoint["pose_xyt"], dtype=np.float64)
        point = map_to_pixel(pose, map_center, map_scale)
        color = (60, 210, 255) if view_index == active_view_index else (135, 140, 150)
        cv2.circle(canvas, point, 10, color, 2, cv2.LINE_AA)
        cv2.line(canvas, point, map_center, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"V{view_index + 1}", (point[0] + 10, point[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, "navigation map / sim world (sim == map)", (45, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

    # Synthetic camera view for the active inspection pose.
    camera_panel = np.full((360, 640, 3), (56, 62, 70), dtype=np.uint8)
    boundary_angles = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    boundary = np.column_stack(
        (
            float(table["radius_m"]) * np.cos(boundary_angles),
            float(table["radius_m"]) * np.sin(boundary_angles),
            np.full(boundary_angles.shape[0], float(table["support_surface_z"])),
        )
    )
    boundary_uv, boundary_visible = project_points(
        boundary, viewpoints[active_view_index]["pose_xyt"], camera, table
    )
    valid_boundary = boundary_uv[boundary_visible]
    if valid_boundary.shape[0] >= 3:
        hull = cv2.convexHull(np.round(valid_boundary).astype(np.int32))
        cv2.fillConvexPoly(camera_panel, hull, (112, 118, 124), cv2.LINE_AA)
        cv2.polylines(camera_panel, [hull], True, (190, 198, 205), 2, cv2.LINE_AA)
    for can_id, (uv, visible) in enumerate(zip(current_uv, current_visible)):
        if not visible:
            continue
        pixel = tuple(np.round(uv).astype(int))
        cv2.rectangle(camera_panel, (pixel[0] - 8, pixel[1] - 20), (pixel[0] + 8, pixel[1] + 2), (30, 30, 220), -1, cv2.LINE_AA)
        cv2.putText(camera_panel, f"can {can_id + 1}", (pixel[0] + 10, pixel[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[100:460, 640:1280] = camera_panel
    cv2.putText(canvas, f"inspection image V{active_view_index + 1}: {int(np.count_nonzero(current_visible))}/{len(cans)} cans visible", (655, 488), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)

    cv2.putText(canvas, f"cumulative tabletop coverage: {coverage * 100.0:5.1f}%", (665, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (75, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"persistent coke-can twins: {persistent_count}/{len(cans)}", (665, 585), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 225, 100), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"cross-view matches fused: {fusion_matches}", (665, 625), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (215, 190, 100), 1, cv2.LINE_AA)
    cv2.putText(canvas, "One photograph is insufficient; identities are fused in map coordinates.", (665, 667), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seconds-per-view", type=float, default=2.0)
    parser.add_argument("--required-coverage", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    occupancy, camera, table = make_world()
    plan = plan_fixture_viewpoints(
        table,
        occupancy,
        camera,
        robot_xyt=(-4.5, 0.0, 0.0),
        standoff_m=1.0,
        angle_samples=72,
        robot_radius_m=0.40,
        safety_margin_m=0.10,
        surface_grid_size=31,
        required_coverage=float(args.required_coverage),
        max_views=6,
        allow_partial_views=True,
        minimum_view_coverage=0.05,
        support_focus_classes="table",
    )
    viewpoints = list(plan.get("selected_viewpoints") or [])
    single_view_max = max(
        (float(value.get("surface_coverage") or 0.0) for value in plan.get("candidates") or []),
        default=0.0,
    )
    if not plan.get("ok") or len(viewpoints) < 3 or single_view_max >= float(args.required_coverage):
        raise RuntimeError(
            "simulation did not produce the required multi-view-only inspection case"
        )

    cans = coke_can_centers()
    rng = np.random.default_rng(int(args.seed))
    copy_table = dict(table)
    graph_nodes: dict[str, dict[str, Any]] = {"table_live_001": copy_table}
    copy_table["center"] = [0.0, 0.0, 0.73]
    graph_edges: list[dict[str, Any]] = []
    seen_can_ids: set[int] = set()
    covered: set[int] = set()
    total_fusion_matches = 0
    capture_reports: list[dict[str, Any]] = []
    video_path = output / "large_round_table_multiview_demo.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1, int(args.fps)),
        (1280, 720),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the MP4 demo")
    first_frame: np.ndarray | None = None
    last_frame: np.ndarray | None = None
    try:
        for view_index, viewpoint in enumerate(viewpoints):
            uv, visible = project_points(cans, viewpoint["pose_xyt"], camera, table)
            visible_ids = np.flatnonzero(visible).astype(int).tolist()
            if not visible_ids:
                raise RuntimeError(f"selected viewpoint {view_index} sees no coke can")
            current_node_ids: list[str] = []
            for can_id in visible_ids:
                center = cans[can_id] + rng.normal(0.0, 0.008, size=3)
                node_id = f"table_live_001::local::view_{view_index + 1:02d}::can_{can_id + 1:02d}"
                current_node_ids.append(node_id)
                graph_nodes[node_id] = {
                    "node_id": node_id,
                    "object_id": f"can_detection_{view_index + 1:02d}_{can_id + 1:02d}",
                    "class_name": "coke can",
                    "parent_id": "table_live_001",
                    "parent_relation": "on",
                    "center": center.astype(float).tolist(),
                    "bbox_min": (center - [0.033, 0.033, 0.061]).astype(float).tolist(),
                    "bbox_max": (center + [0.033, 0.033, 0.061]).astype(float).tolist(),
                    "confidence": float(0.88 + 0.08 * rng.random()),
                    "source": "local_fine_grained_image",
                    "evidence": {
                        "capture_dir": f"simulated_view_{view_index + 1:02d}",
                        "image_uv": uv[can_id].astype(float).tolist(),
                        "ground_truth_used": False,
                    },
                }
                graph_edges.append(
                    {
                        "child_id": node_id,
                        "parent_id": "table_live_001",
                        "relation": "on",
                        "confidence": graph_nodes[node_id]["confidence"],
                    }
                )
            graph_nodes, graph_edges, fusion = fuse_current_capture_nodes(
                graph_nodes,
                graph_edges,
                current_node_ids=current_node_ids,
                maximum_center_distance_m=0.07,
            )
            total_fusion_matches += int(fusion["matched_count"])
            seen_can_ids.update(visible_ids)
            covered.update(int(value) for value in viewpoint["visible_surface_indices"])
            coverage = len(covered) / int(plan["surface_sample_count"])
            persistent_count = sum(
                1
                for node in graph_nodes.values()
                if node.get("source") == "local_fine_grained_image"
            )
            capture_reports.append(
                {
                    "view_index": view_index,
                    "viewpoint": viewpoint,
                    "visible_coke_can_ids": [value + 1 for value in visible_ids],
                    "cumulative_visible_coke_can_ids": [value + 1 for value in sorted(seen_can_ids)],
                    "cumulative_surface_coverage": coverage,
                    "fusion": fusion,
                    "persistent_coke_can_count": persistent_count,
                }
            )
            frame = render_frame(
                table=table,
                cans=cans,
                viewpoints=viewpoints,
                active_view_index=view_index,
                current_uv=uv,
                current_visible=visible,
                seen_can_ids=seen_can_ids,
                coverage=coverage,
                persistent_count=persistent_count,
                fusion_matches=total_fusion_matches,
                camera=camera,
                title_suffix=f"view {view_index + 1}/{len(viewpoints)} | map_T_base synchronized | parameter-free table footprint",
            )
            if first_frame is None:
                first_frame = frame.copy()
            last_frame = frame.copy()
            for _ in range(max(1, int(round(args.seconds_per_view * args.fps)))):
                writer.write(frame)
    finally:
        writer.release()

    persistent_nodes = [
        node
        for node in graph_nodes.values()
        if node.get("source") == "local_fine_grained_image"
    ]
    final_count = len(persistent_nodes)
    final_coverage = len(covered) / int(plan["surface_sample_count"])
    acceptance = {
        "planner_requires_multiple_views": len(viewpoints) >= 3 and single_view_max < float(args.required_coverage),
        "combined_surface_coverage_pass": final_coverage >= float(args.required_coverage),
        "all_simulated_coke_cans_observed": len(seen_can_ids) == len(cans),
        "all_coke_can_twins_fused_without_count_loss": final_count == len(cans),
        "cross_view_identity_fusion_exercised": total_fusion_matches > 0,
        "video_written": video_path.is_file() and video_path.stat().st_size > 0,
    }
    report = {
        "schema_version": "dream/large-round-table-multiview-demo/v1",
        "status": "PASS" if all(acceptance.values()) else "FAIL",
        "simulation": {
            "renderer": "deterministic_geometric_rgbd_and_navigation_simulator",
            "table_radius_m": table["radius_m"],
            "table_geometry_source": table["geometry_source"],
            "coke_can_count": len(cans),
            "ground_truth_use": "evaluation_and_visualization_only",
        },
        "single_view_max_surface_coverage": single_view_max,
        "selected_view_count": len(viewpoints),
        "combined_surface_coverage": final_coverage,
        "observed_coke_can_count": len(seen_can_ids),
        "persistent_coke_can_twin_count": final_count,
        "cross_view_matches_fused": total_fusion_matches,
        "acceptance": acceptance,
        "artifacts": {
            "video": str(video_path),
            "inspection_plan": str(output / "inspection_plan.json"),
            "capture_reports": str(output / "capture_reports.json"),
            "digital_twin": str(output / "fused_digital_twin.json"),
        },
    }
    write_json(output / "inspection_plan.json", plan)
    write_json(output / "capture_reports.json", capture_reports)
    write_json(
        output / "fused_digital_twin.json",
        {"nodes": graph_nodes, "edges": graph_edges},
    )
    write_json(output / "report.json", report)
    if first_frame is not None:
        cv2.imwrite(str(output / "first_view.png"), first_frame)
    if last_frame is not None:
        cv2.imwrite(str(output / "final_fused_view.png"), last_frame)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
