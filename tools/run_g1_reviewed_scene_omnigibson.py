#!/usr/bin/env python3
"""Display reviewed G1 map assets in OmniGibson with no robot instance."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_bootstrap import (  # noqa: E402
    table_bbox_center_m,
    table_scene_object_configs,
)


CLASS_COLORS: dict[str, list[float]] = {
    "table": [0.95, 0.62, 0.12, 0.30],
    "chair": [0.20, 0.62, 0.98, 0.28],
    "cabinet": [0.62, 0.38, 0.92, 0.28],
    "fridge": [0.20, 0.88, 0.70, 0.28],
    "fan": [0.92, 0.32, 0.38, 0.28],
    "television": [0.82, 0.82, 0.88, 0.32],
}


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def reviewed_geometry(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Return one coherent reviewed OBB; never mix AABB size with OBB yaw."""

    bbox_min = np.asarray(item["bbox_min"], dtype=np.float64)
    bbox_max = np.asarray(item["bbox_max"], dtype=np.float64)
    geometry = item.get("geometry_stats") or {}
    review = geometry.get("manual_review") or {}
    if (
        str(review.get("review_status") or "").lower() == "accepted"
        and len(review.get("center") or []) == 3
        and len(review.get("size") or []) == 3
    ):
        center = np.asarray(review["center"], dtype=np.float64)
        size = np.asarray(review["size"], dtype=np.float64)
        yaw = math.radians(float(review.get("yaw_deg", 0.0)))
    else:
        center = np.asarray(
            item.get("center", (bbox_min + bbox_max) * 0.5), dtype=np.float64
        )
        size = bbox_max - bbox_min
        yaw = 0.0
    if center.shape != (3,) or size.shape != (3,) or np.any(size <= 0.0):
        raise ValueError(f"invalid reviewed geometry for {item.get('object_id')}")
    return center, np.maximum(size, 0.03), yaw


def look_at_quat_opengl(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack((right, up, -forward))
    return Rotation.from_matrix(rotation).as_quat().astype(np.float32)


def set_usd_triangle_mesh(
    stage: Any,
    prim_path: str,
    vertices_m: np.ndarray,
    triangles: np.ndarray,
    colors_rgba: np.ndarray,
) -> None:
    from pxr import Sdf, UsdGeom, Vt

    vertices = np.ascontiguousarray(vertices_m, dtype=np.float32).reshape((-1, 3))
    faces = np.ascontiguousarray(triangles, dtype=np.int32).reshape((-1, 3))
    colors = np.ascontiguousarray(colors_rgba[:, :3], dtype=np.float32) / 255.0
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * int(faces.shape[0])))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.GetDoubleSidedAttr().Set(True)
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
    )
    primvar.Set(Vt.Vec3fArray.FromNumpy(colors))
    if len(vertices):
        bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0))).astype(np.float32)
        mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
    mesh.GetPrim().SetDocumentation(
        "Final nvblox triangle mesh recovered from the reviewed DREAM run; "
        "visual-only, no collision, no live G1 input"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--scene-objects", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--viewer-width", type=int, default=1280)
    parser.add_argument("--viewer-height", type=int, default=800)
    args = parser.parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES after accepting the NVIDIA EULA")

    preview_path = args.preview.expanduser().resolve()
    mesh_path = args.mesh.expanduser().resolve()
    objects_path = args.scene_objects.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(preview_path) as data:
        points = np.asarray(data["points"], dtype=np.float32)
    with np.load(mesh_path) as data:
        mesh_vertices = np.asarray(data["vertices"], dtype=np.float32)
        mesh_triangles = np.asarray(data["triangles"], dtype=np.int32)
        mesh_colors = np.asarray(data["colors"], dtype=np.uint8)
    if mesh_vertices.ndim != 2 or mesh_vertices.shape[1] != 3:
        raise ValueError(f"mesh vertices must be Nx3, got {mesh_vertices.shape}")
    if mesh_triangles.ndim != 2 or mesh_triangles.shape[1] != 3:
        raise ValueError(f"mesh triangles must be Mx3, got {mesh_triangles.shape}")
    if mesh_colors.shape != (mesh_vertices.shape[0], 4):
        raise ValueError(
            f"mesh colors must be Nx4, got {mesh_colors.shape} for {mesh_vertices.shape[0]} vertices"
        )
    payload = json.loads(objects_path.read_text(encoding="utf-8"))
    objects = payload.get("objects", payload)
    active_objects = [item for item in objects if item.get("state", "active") == "active"]

    reviewed_tables = [
        item for item in active_objects if str(item.get("class_name")) == "table"
    ]
    asset_table = (
        max(
            reviewed_tables,
            key=lambda item: float(
                np.prod(
                    np.maximum(
                        np.asarray(item["bbox_max"], dtype=np.float64)[:2]
                        - np.asarray(item["bbox_min"], dtype=np.float64)[:2],
                        0.0,
                    )
                )
            ),
        )
        if reviewed_tables
        else None
    )
    asset_table_id = None if asset_table is None else str(asset_table["object_id"])
    asset_table_pose: dict[str, Any] | None = None
    object_configs: list[dict[str, Any]] = []
    for item in active_objects:
        bbox_min = np.asarray(item["bbox_min"], dtype=np.float64)
        bbox_max = np.asarray(item["bbox_max"], dtype=np.float64)
        center, size, yaw = reviewed_geometry(item)
        if str(item["object_id"]) == asset_table_id:
            top_z = float(
                (item.get("geometry_stats") or {}).get(
                    "support_surface_z_m",
                    (item.get("geometry_stats") or {}).get(
                        "support_surface_z", bbox_max[2]
                    ),
                )
            )
            object_configs.extend(
                table_scene_object_configs(
                    center_xy_m=center[:2],
                    top_z_m=top_z,
                    size_m=size,
                    include_collision_proxy=False,
                )
            )
            asset_table_pose = {
                "object_id": str(item["object_id"]),
                "center_xy_m": center[:2].astype(float).tolist(),
                "top_z_m": top_z,
                "size_m": size.astype(float).tolist(),
                "yaw_rad": yaw,
            }
            continue
        object_configs.append(
            {
                "type": "PrimitiveObject",
                "name": f"reviewed_{safe_name(str(item['object_id']))}",
                "category": f"reviewed_{safe_name(str(item.get('class_name', 'object')))}",
                "primitive_type": "Cube",
                "scale": size.astype(float).tolist(),
                "rgba": CLASS_COLORS.get(str(item.get("class_name")), [0.7, 0.7, 0.7, 0.25]),
                "visible": True,
                "fixed_base": True,
                "visual_only": True,
                "include_default_states": False,
                "position": center.astype(float).tolist(),
                "orientation": [0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)],
            }
        )

    import torch as th
    import omnigibson as og
    from omnigibson.macros import gm

    gm.HEADLESS = False
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    env = og.Environment(
        configs={
            "render": {
                "viewer_width": args.viewer_width,
                "viewer_height": args.viewer_height,
            },
            "env": {"action_frequency": 30, "physics_frequency": 120},
            "scene": {"type": "Scene"},
            "robots": [],
            "objects": object_configs,
        }
    )
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    try:
        import carb
        import omni.usd

        settings = carb.settings.get_settings()
        settings.set("/rtx/rendermode", "RaytracedLighting")
        settings.set_int("/rtx/post/dlss/execMode", 0)
        for _ in range(8):
            og.sim.step()
        stage = omni.usd.get_context().get_stage()
        if asset_table_pose is not None:
            table_visual = next(
                obj for obj in env.scene.objects if obj.name == "g1_twin_table_visual"
            )
            table_visual.set_bbox_center_position_orientation(
                position=th.tensor(
                    table_bbox_center_m(
                        asset_table_pose["center_xy_m"],
                        asset_table_pose["top_z_m"],
                        asset_table_pose["size_m"],
                    ),
                    dtype=th.float32,
                ),
                orientation=th.tensor(
                    [
                        0.0,
                        0.0,
                        math.sin(float(asset_table_pose["yaw_rad"]) * 0.5),
                        math.cos(float(asset_table_pose["yaw_rad"]) * 0.5),
                    ],
                    dtype=th.float32,
                ),
            )
        with og.sim.editing_usd():
            set_usd_triangle_mesh(
                stage,
                "/World/ReviewedNvbloxMesh",
                mesh_vertices,
                mesh_triangles,
                mesh_colors,
            )
        focus_points = np.asarray(
            [item.get("center", [0.0, 0.0, 0.0]) for item in active_objects],
            dtype=np.float32,
        )
        if not len(focus_points):
            focus_points = points
        lower = np.percentile(focus_points, 2.0, axis=0)
        upper = np.percentile(focus_points, 98.0, axis=0)
        center = (lower + upper) * 0.5
        center[2] = max(0.6, float(center[2]))
        span = max(4.0, float(np.max(upper[:2] - lower[:2])))
        camera = np.asarray(
            [center[0], center[1] - 0.90 * span, max(4.0, 0.68 * span)],
            dtype=np.float32,
        )
        if og.sim.viewer_camera is not None:
            og.sim.viewer_camera.set_position_orientation(
                position=th.tensor(camera),
                orientation=th.tensor(look_at_quat_opengl(camera, center)),
                frame="world",
            )
        report = {
            "schema_version": "dream/g1-reviewed-omnigibson-preview/v1",
            "state": "ready_for_offline_review",
            "map_frame_id": "map",
            "semantic_point_count": int(points.shape[0]),
            "scene_mesh_source": str(mesh_path),
            "scene_mesh_rendering": "UsdGeom.Mesh_triangles",
            "scene_mesh_vertex_count": int(mesh_vertices.shape[0]),
            "scene_mesh_triangle_count": int(mesh_triangles.shape[0]),
            "reviewed_object_count": len(active_objects),
            "reviewed_object_ids": [str(item["object_id"]) for item in active_objects],
            "coarse_object_rendering": "bbox_cubes_except_largest_table",
            "largest_table_asset_object_id": asset_table_id,
            "largest_table_asset": "breakfast_table/nvoqyl",
            "robot_pose_known": False,
            "robot_in_scene": False,
            "robot_prim_path": None,
            "g1_contacted": False,
            "relocalization_started": False,
            "foundationpose_live_updates": False,
            "external_connections": [],
            "physics_purpose": "visual_review_only",
        }
        (output_dir / "runtime_status.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
        print("[reviewed-omnigibson] robot omitted; orbit/zoom with the viewer mouse.", flush=True)
        while not stopped["value"] and (
            args.duration_sec <= 0.0 or time.monotonic() - started < args.duration_sec
        ):
            og.sim.render()
            time.sleep(1.0 / 30.0)
        return 0
    finally:
        og.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
